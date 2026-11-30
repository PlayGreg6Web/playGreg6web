import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const stagingPoolMod = require('../web/workers/wgpu_staging_pool.js');
const presentSurfaceMod = require('../web/workers/wgpu_present_surface.js');
const wgpuWorkerMod = require('../web/workers/wgpu_worker.js');
const { WgpuSwapchain } = require('../web/workers/wgpu_swapchain.js');
const { GpuStagingPool } = require('../web/workers/staging_pool.js');

const {
  WgpuStagingPool,
  createWgpuStagingPool,
  WEBGPU_BUFFER_COPY_ALIGNMENT,
  WEBGPU_TEXTURE_ROW_ALIGNMENT,
  MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES,
  MAX_DIRECT_WRITE_TEXTURE_CHUNK_BYTES,
  alignUp,
  alignBufferSize,
  alignBytesPerRow,
  computeTextureUploadLayout,
  planBufferUploadChunks,
  planTextureUploadChunks,
  planClearTextureCopies,
  estimateTextureBytes,
  getTrimmableStagingBytes,
  trimIdleStagingPool,
} = stagingPoolMod;

const {
  WgpuPresentSurface,
  createWgpuPresentSurface,
  SWAPCHAIN_PROBE_DEFAULT_INTERVAL_MS,
  SWAPCHAIN_PROBE_DEFAULT_TIMEOUT_MS,
  SWAPCHAIN_PROBE_BYTES_PER_ROW,
  SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD,
  SWAPCHAIN_PROBE_MAX_CONSECUTIVE_ERRORS,
  SWAPCHAIN_PROBE_STRIPS,
  SWAPCHAIN_PROBE_BUFFER_SIZE,
  normalizeWgpuDisplayBounds,
  configureCanvasContextWithCopySrc,
  configureCanvasContextWithViewFormats,
  configureSwapchainWithCopySrc,
  buildMergedBinkPresenterOptions,
  decodeReadbackPayload,
  readbackStagingLayout,
  readbackPieces,
  deliverReadback,
  textureFormatBlockHeight,
  resolveSwapchainTelemetry,
} = presentSurfaceMod;

const { WgpuCommandProcessor, OPCODES } = wgpuWorkerMod;

function readWorkerSource(filename) {
  return readFileSync(path.join(WORKERS_DIR, filename), 'utf8');
}

function createWorkerVm({ withImportScripts = true, extraGlobals = {} } = {}) {
  const imported = [];
  const sandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    TextEncoder,
    TextDecoder,
    URL,
    performance,
    setTimeout,
    clearTimeout,
    ...extraGlobals,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;

  if (withImportScripts) {
    ctx.importScripts = (...urls) => {
      for (const rel of urls) {
        imported.push(rel);
        const fullPath = path.resolve(WORKERS_DIR, rel);
        const src = readFileSync(fullPath, 'utf8');
        vm.runInContext(src, ctx, { filename: fullPath });
      }
    };
  }

  return { ctx, imported };
}

function createMockDevice({ maxStorageBufferBindingSize = 128 * 1024 * 1024, features = [] } = {}) {
  let nextId = 1;
  const createdBuffers = [];
  const destroyedBuffers = [];
  const writes = [];
  const submitted = [];
  const device = {
    features: new Set(features),
    limits: { maxStorageBufferBindingSize },
    createBuffer(desc) {
      const buf = {
        id: nextId++,
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        mapAsync: () => Promise.resolve(),
        getMappedRange: () => new ArrayBuffer(desc.size),
        unmap() {},
        destroy() {
          if (!buf.destroyed) {
            buf.destroyed = true;
            destroyedBuffers.push(buf);
          }
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      return {
        id: nextId++,
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        createView: (viewDesc) => ({ kind: 'view', viewDesc: viewDesc || null }),
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createCommandEncoder() {
      const ops = [];
      return {
        ops,
        copyBufferToBuffer(...args) {
          ops.push({ op: 'copyBufferToBuffer', args });
        },
        copyBufferToTexture(...args) {
          ops.push({ op: 'copyBufferToTexture', args });
        },
        copyTextureToBuffer(...args) {
          ops.push({ op: 'copyTextureToBuffer', args });
        },
        beginRenderPass(desc) {
          ops.push({ op: 'beginRenderPass', desc });
          return { end() {} };
        },
        finish() {
          return { ops };
        },
      };
    },
    queue: {
      writeBuffer(buffer, dstOffset, data) {
        writes.push({ op: 'writeBuffer', buffer, dstOffset, byteLength: data.byteLength });
      },
      writeTexture(dst, data, layout, size) {
        writes.push({
          op: 'writeTexture',
          texture: dst.texture,
          originY: dst.origin ? dst.origin.y : 0,
          byteLength: data.byteLength,
          bytesPerRow: layout.bytesPerRow,
          height: size.height,
        });
      },
      submit(cmds) {
        submitted.push(cmds);
      },
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };
  return { device, createdBuffers, destroyedBuffers, writes, submitted };
}

// ---------------------------------------------------------------------------
// 1. Standalone Node CommonJS & classic Web Worker VM dual-loading tests
// ---------------------------------------------------------------------------

test('#2309 wgpu_staging_pool.js: UMD dual export, zero ES module syntax, clean VM load/reload, zero lexical leaks', () => {
  const src = readWorkerSource('wgpu_staging_pool.js');
  assert.equal(/^\s*(?:import|export)\b/m.test(src), false, 'must have zero ES import/export syntax');
  assert.equal(globalThis.PlayGta6WgpuStagingPool, stagingPoolMod);
  assert.equal(Object.isFrozen(stagingPoolMod), true, 'exported staging pool API must be frozen');

  const { ctx } = createWorkerVm({ withImportScripts: false });
  assert.doesNotThrow(() => {
    vm.runInContext(src, ctx, { filename: 'wgpu_staging_pool.js' });
    vm.runInContext(src, ctx, { filename: 'wgpu_staging_pool.js' });
  });

  assert.ok(ctx.PlayGta6WgpuStagingPool, 'must expose globalThis.PlayGta6WgpuStagingPool');
  assert.equal(typeof ctx.PlayGta6WgpuStagingPool.WgpuStagingPool, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuStagingPool.createWgpuStagingPool, 'function');
  assert.equal(ctx.PlayGta6WgpuStagingPool.alignBytesPerRow(300), 512);
  assert.equal(ctx.PlayGta6WgpuStagingPool.alignBufferSize(13), 16);

  // Verify zero top-level lexical declarations leaked into WorkerGlobalScope.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const WgpuStagingPool = null;
      const alignUp = null;
      const planClearTextureCopies = null;
      const exportedApi = {};
      `,
      ctx
    );
  });
});

test('#2309 wgpu_present_surface.js: UMD dual export, zero ES module syntax, clean VM load/reload, zero lexical leaks', () => {
  const src = readWorkerSource('wgpu_present_surface.js');
  assert.equal(/^\s*(?:import|export)\b/m.test(src), false, 'must have zero ES import/export syntax');
  assert.equal(globalThis.PlayGta6WgpuPresentSurface, presentSurfaceMod);
  assert.equal(Object.isFrozen(presentSurfaceMod), true, 'exported present surface API must be frozen');

  const { ctx } = createWorkerVm({ withImportScripts: false });
  assert.doesNotThrow(() => {
    vm.runInContext(src, ctx, { filename: 'wgpu_present_surface.js' });
    vm.runInContext(src, ctx, { filename: 'wgpu_present_surface.js' });
  });

  assert.ok(ctx.PlayGta6WgpuPresentSurface, 'must expose globalThis.PlayGta6WgpuPresentSurface');
  assert.equal(typeof ctx.PlayGta6WgpuPresentSurface.WgpuPresentSurface, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPresentSurface.createWgpuPresentSurface, 'function');
  assert.equal(ctx.PlayGta6WgpuPresentSurface.SWAPCHAIN_PROBE_BUFFER_SIZE, 2048);

  // Verify zero top-level lexical declarations leaked into WorkerGlobalScope.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const WgpuPresentSurface = null;
      const configureCanvasContextWithCopySrc = null;
      const decodeReadbackPayload = null;
      const exportedApi = {};
      `,
      ctx
    );
  });
});

test('#2309 classic WorkerGlobalScope: wgpu_worker.js auto-imports both extracted modules via importScripts with exact identity', () => {
  const { ctx, imported } = createWorkerVm({ withImportScripts: true });
  assert.equal(typeof ctx.module, 'undefined');
  assert.equal(typeof ctx.require, 'undefined');

  const workerSrc = readWorkerSource('wgpu_worker.js');
  vm.runInContext(workerSrc, ctx, { filename: path.join(WORKERS_DIR, 'wgpu_worker.js') });

  assert.ok(imported.includes('./wgpu_staging_pool.js'), 'wgpu_worker.js must import ./wgpu_staging_pool.js');
  assert.ok(imported.includes('./wgpu_present_surface.js'), 'wgpu_worker.js must import ./wgpu_present_surface.js');
  assert.ok(ctx.PlayGta6WgpuStagingPool);
  assert.ok(ctx.PlayGta6WgpuPresentSurface);
  assert.ok(ctx.PlayGta6Wgpu);

  assert.strictEqual(ctx.PlayGta6Wgpu.WgpuStagingPool, ctx.PlayGta6WgpuStagingPool.WgpuStagingPool);
  assert.strictEqual(ctx.PlayGta6Wgpu.WgpuPresentSurface, ctx.PlayGta6WgpuPresentSurface.WgpuPresentSurface);
  assert.strictEqual(ctx.PlayGta6Wgpu.planClearTextureCopies, ctx.PlayGta6WgpuStagingPool.planClearTextureCopies);
  assert.strictEqual(ctx.PlayGta6Wgpu.estimateTextureBytes, ctx.PlayGta6WgpuStagingPool.estimateTextureBytes);
  assert.strictEqual(
    ctx.PlayGta6Wgpu.configureCanvasContextWithCopySrc,
    ctx.PlayGta6WgpuPresentSurface.configureCanvasContextWithCopySrc
  );
  assert.strictEqual(ctx.PlayGta6Wgpu.decodeReadbackPayload, ctx.PlayGta6WgpuPresentSurface.decodeReadbackPayload);
  assert.strictEqual(ctx.PlayGta6Wgpu.resolveWgpuStagingPoolApi(), ctx.PlayGta6WgpuStagingPool);
  assert.strictEqual(ctx.PlayGta6Wgpu.resolveWgpuPresentSurfaceApi(), ctx.PlayGta6WgpuPresentSurface);
});

// ---------------------------------------------------------------------------
// 2. WgpuStagingPool: alignment, chunking, acquire/release/trim/destroy
// ---------------------------------------------------------------------------

test('#2309 wgpu_staging_pool.js: 4-byte & 256-byte alignment, texture layout, chunk planners, and lossless full-mip estimation', () => {
  assert.equal(WEBGPU_BUFFER_COPY_ALIGNMENT, 4);
  assert.equal(WEBGPU_TEXTURE_ROW_ALIGNMENT, 256);
  assert.equal(alignUp(0, 256), 0);
  assert.equal(alignUp(1, 256), 256);
  assert.equal(alignUp(256, 256), 256);
  assert.equal(alignUp(257, 256), 512);
  assert.equal(alignBufferSize(0), 4);
  assert.equal(alignBufferSize(5), 8);
  assert.equal(alignBytesPerRow(0), 256);
  assert.equal(alignBytesPerRow(300), 512);
  assert.throws(() => alignUp(-1, 4), RangeError);
  assert.throws(() => alignUp(4, 0), RangeError);

  // Uncompressed RGBA8 4K texture: exact 256B row alignment, zero downscaling
  const rgba4k = computeTextureUploadLayout({ width: 3840, height: 2160, format: 'rgba8unorm' });
  assert.equal(rgba4k.tightBytesPerRow, 3840 * 4);
  assert.equal(rgba4k.bytesPerRow, 15360);
  assert.equal(rgba4k.bytesPerRow % 256, 0);
  assert.equal(rgba4k.totalBytes, 15360 * 2160);

  // Block-compressed BC7 100x100 (25x25 4x4 blocks * 16B = 400B tight -> 512B aligned)
  const bc7 = computeTextureUploadLayout({ width: 100, height: 100, format: 'bc7-rgba-unorm' });
  assert.equal(bc7.isCompressed, true);
  assert.equal(bc7.blockW, 4);
  assert.equal(bc7.blockH, 4);
  assert.equal(bc7.tightBytesPerRow, 25 * 16);
  assert.equal(bc7.bytesPerRow, 512);
  assert.equal(bc7.rowsPerImage, 25);
  assert.equal(bc7.totalBytes, 512 * 25);

  // Buffer upload chunking (10 MiB + 3B -> 4 MiB, 4 MiB, 2 MiB + 4B aligned)
  const bufChunks = planBufferUploadChunks(10 * 1024 * 1024 + 3, MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES);
  assert.equal(bufChunks.length, 3);
  assert.equal(bufChunks[0].offset, 0);
  assert.equal(bufChunks[0].rawLength, 4 * 1024 * 1024);
  assert.equal(bufChunks[2].rawLength, 2 * 1024 * 1024 + 3);
  assert.equal(bufChunks[2].alignedLength, 2 * 1024 * 1024 + 4);
  assert.equal(bufChunks[2].alignedLength % 4, 0);

  // Texture upload chunking for 4K RGBA8 (> 2 MiB)
  const texChunks = planTextureUploadChunks({
    height: 2160,
    bytesPerRow: 15360,
    totalBytes: 15360 * 2160,
    format: 'rgba8unorm',
    maxChunkBytes: MAX_DIRECT_WRITE_TEXTURE_CHUNK_BYTES,
  });
  assert.ok(texChunks.length > 1, '4K RGBA8 upload must split into <= 2 MiB bands');
  let coveredRows = 0;
  for (const ch of texChunks) {
    assert.ok(ch.byteEnd - ch.byteStart <= MAX_DIRECT_WRITE_TEXTURE_CHUNK_BYTES);
    assert.equal(ch.originY, coveredRows);
    coveredRows += ch.height;
  }
  assert.equal(coveredRows, 2160);

  // Full mip chain accounting (lossless: every mip counted, zero mip capping)
  const fullChain = estimateTextureBytes(256, 256, 1, 9, 'rgba8unorm', '2d', 1);
  let expected = 0;
  for (let m = 0; m < 9; m += 1) {
    const dim = Math.max(1, 256 >> m);
    expected += dim * dim * 4;
  }
  assert.equal(fullChain, expected);

  // ClearTexture copy planning preserves 256B row alignment across mips
  const clearPlan = planClearTextureCopies({
    width: 64,
    height: 64,
    depthOrArrayLayers: 2,
    mipLevelCount: 3,
    dimension: '2d',
    blockW: 1,
    blockH: 1,
    blockBytes: 4,
  });
  assert.equal(clearPlan.copies.length, 3);
  for (const copy of clearPlan.copies) {
    assert.equal(copy.bytesPerRow % 256, 0);
  }
});

test('#2309 WgpuStagingPool: acquire, best-fit reuse, release, bounded eviction, pressure trim, device-loss reset, and destroy', () => {
  const { device, createdBuffers, destroyedBuffers } = createMockDevice();
  const pool = createWgpuStagingPool({
    device,
    maxPoolBytes: 64 * 1024,
    maxIdleSlabs: 2,
  });

  // 1. Acquire aligns up to 4 bytes and allocates on miss.
  const slabA = pool.acquire(1021);
  assert.equal(slabA.size, 1024);
  assert.equal(slabA.inUse, true);
  assert.equal(createdBuffers.length, 1);
  assert.equal(pool.activeBytes, 1024);
  assert.equal(pool.idleBytes, 0);

  // 2. Release moves slab to idle pool; subsequent acquire hits best-fit without creating a new buffer.
  assert.equal(pool.release(slabA), true);
  assert.equal(pool.release(slabA), false, 'double release must be a safe no-op');
  assert.equal(pool.activeBytes, 0);
  assert.equal(pool.idleBytes, 1024);

  const slabAReused = pool.acquire(512);
  assert.strictEqual(slabAReused, slabA, 'expected best-fit reuse of idle slab');
  assert.equal(createdBuffers.length, 1, 'reuse must not allocate a second GPUBuffer');
  assert.equal(pool.getStats().hitCount, 1);

  // 3. Acquire a second active slab, release first + acquire/release third to test bounded maxIdleSlabs=2.
  const slabB = pool.acquire(4096, { alignment: 256 });
  assert.equal(slabB.size, 4096);
  const slabC = pool.acquire(8192);
  pool.release(slabAReused);
  pool.release(slabB);
  pool.release(slabC);
  // maxIdleSlabs=2 -> oldest idle slab (slabA) must be evicted and destroyed!
  assert.equal(pool.getStats().idleSlabs, 2);
  assert.equal(slabA.buffer.destroyed, true);
  assert.equal(pool.getStats().evictionCount, 1);

  // 4. Acquire active slab + direct-write scratch, then trim under pressure:
  //    idle slabs and scratch are reclaimed, active slab stays completely untouched!
  const activeSlab = pool.acquire(2048); // reuses slabB (4096)
  assert.strictEqual(activeSlab, slabB);
  const scratch = pool.acquireDirectWriteScratch(4096);
  assert.equal(scratch.byteLength, 4096);
  const beforeTrim = pool.getTrimmableBytes();
  assert.equal(beforeTrim, 8192 + 4096);

  const trimRes = pool.trim(0, 'critical');
  assert.equal(trimRes.reclaimedBytes, 8192 + 4096);
  assert.equal(slabC.buffer.destroyed, true);
  assert.equal(activeSlab.buffer.destroyed, false, 'pressure trim must NEVER destroy active slabs');
  assert.equal(pool.idleBytes, 0);
  assert.equal(pool.activeBytes, 4096);

  // 5. Device-loss reset destroys remaining GPU buffers & scratch while keeping pool reusable.
  const zeroBuf = pool.acquireClearZeroBuffer(device, 1024);
  const detileBuf = pool.acquireGpuDetileSrcBuffer(device, 4096);
  assert.ok(zeroBuf && detileBuf);
  pool.resetForDeviceLoss();
  assert.equal(activeSlab.buffer.destroyed, true);
  assert.equal(zeroBuf.destroyed, true);
  assert.equal(detileBuf.destroyed, true);
  assert.equal(pool.totalBytes, 0);
  assert.equal(pool.isDestroyed, false);

  // 6. Destroy is idempotent and prevents further acquire().
  const afterReset = pool.acquire(256);
  pool.destroy();
  pool.destroy();
  assert.equal(pool.isDestroyed, true);
  assert.equal(afterReset.buffer.destroyed, true);
  assert.equal(destroyedBuffers.length, createdBuffers.length);
  assert.throws(() => pool.acquire(64), /destroyed/i);
});

test('#2309 wgpu_staging_pool.js: preserves MemoryPressureController staging-pool-idle trim hook in WgpuCommandProcessor', () => {
  const { device } = createMockDevice();
  const ctx = {
    canvas: { width: 1280, height: 720 },
    configure() {},
    getCurrentTexture: () => ({ createView: () => ({}) }),
  };
  const backingPool = new GpuStagingPool({
    device,
    chunkSize: 64 * 1024,
    maxPoolBytes: 4 * 1024 * 1024,
    framesInFlight: 1,
  });

  // Allocate & recycle an oversized 2 MiB slab across a frame boundary so idle staging bytes are trimmable.
  const encoder = device.createCommandEncoder();
  const dstBuf = device.createBuffer({ size: 2 * 1024 * 1024, usage: 0x0008 });
  backingPool.beginFrame(0);
  backingPool.stageBufferUpload(encoder, dstBuf, 0, new Uint8Array(2 * 1024 * 1024));
  backingPool.prepareSubmit();
  backingPool.endFrame();
  backingPool.beginFrame(1);
  backingPool.endFrame();

  assert.ok(getTrimmableStagingBytes(backingPool) >= 2 * 1024 * 1024);

  const processor = new WgpuCommandProcessor(device, ctx, {
    stagingPool: backingPool,
  });

  const beforeStats = processor.getMemoryPressureStats();
  assert.ok(beforeStats.poolBreakdown['staging-pool-idle'].bytes >= 2 * 1024 * 1024);

  const trimReport = processor.applyMemoryPressure('critical');
  assert.equal(trimReport.trimmed, true);
  assert.ok(trimReport.bytesReclaimed >= 2 * 1024 * 1024);
  assert.equal(processor.getMemoryPressureStats().losslessOnly, true);
  assert.equal(processor.getMemoryPressureStats().visualDowngradeAllowed, false);

  processor.destroy();
});

// ---------------------------------------------------------------------------
// 3. WgpuPresentSurface: configure, lossless resize, blit, readback, device loss
// ---------------------------------------------------------------------------

test('#2309 WgpuPresentSurface: configure, lossless 4K resize, acquirePresentTarget, blit fallback, and device-loss cleanup', () => {
  const { device } = createMockDevice({ features: ['rg11b10ufloat-renderable'] });
  const configuredConfigs = [];
  const canvas = { width: 1280, height: 720 };
  const swapTexture = {
    width: 3840,
    height: 2160,
    format: 'bgra8unorm',
    usage: 0x11,
    createView(desc) {
      return { kind: 'canvasView', format: desc ? desc.format : 'bgra8unorm' };
    },
  };
  const ctx = {
    canvas,
    configure(cfg) {
      configuredConfigs.push({ ...cfg });
    },
    getCurrentTexture: () => swapTexture,
  };

  let rtInvalidated = 0;
  const mockRtPool = {
    isDestroyed: false,
    invalidateAll() {
      rtInvalidated += 1;
      return 3;
    },
  };

  const surface = createWgpuPresentSurface({
    device,
    ctx,
    canvas,
    format: 'bgra8unorm',
    width: 1920,
    height: 1080,
  });

  // 1. Configure sets exact native resolution on canvas and configures GPUCanvasContext.
  const cfgRes = surface.configure({ alphaMode: 'opaque', viewFormats: ['bgra8unorm-srgb'] });
  assert.equal(cfgRes.configured, true);
  assert.equal(cfgRes.viewFormatsApplied, true);
  assert.equal(canvas.width, 1920);
  assert.equal(canvas.height, 1080);
  assert.equal(configuredConfigs.length, 1);

  // 2. Lossless full-resolution 4K resize: never downscales, invalidates rtPool.
  const resizeRes = surface.resize(3840, 2160, { rtPool: mockRtPool });
  assert.equal(resizeRes.width, 3840);
  assert.equal(resizeRes.height, 2160);
  assert.equal(resizeRes.resizedCanvas, true);
  assert.equal(resizeRes.invalidatedRenderTargets, 3);
  assert.equal(canvas.width, 3840);
  assert.equal(canvas.height, 2160);
  assert.equal(rtInvalidated, 1);

  // 3. acquirePresentTarget direct path + zero-alloc out scratch reuse.
  const scratchOut = {};
  const directTarget = surface.acquirePresentTarget(ctx, null, scratchOut);
  assert.strictEqual(directTarget, scratchOut);
  assert.equal(directTarget.useSwapchainBlitFallback, false);
  assert.strictEqual(directTarget.swapchainTexture, swapTexture);
  assert.equal(surface.encodeBlitIfNeeded(device.createCommandEncoder(), directTarget.canvasView), false);

  // 4. Blit fallback path via attached swapchain mock.
  const intermediateTex = { kind: 'intermediate', width: 3840, height: 2160 };
  const intermediateView = { kind: 'intermediateView' };
  let blitCalls = 0;
  const mockSwapchain = {
    isDestroyed: false,
    isConfigured: true,
    usesBlitFallback: true,
    format: 'bgra8unorm',
    intermediateTexture: intermediateTex,
    getRenderTargetView: () => intermediateView,
    blitToCanvasIfNeeded(enc, view) {
      assert.ok(enc);
      assert.equal(view.kind, 'canvasView');
      blitCalls += 1;
    },
    destroy() {
      this.isDestroyed = true;
    },
  };
  surface._swapchain = mockSwapchain;
  surface._ownsSwapchain = true;

  const blitTarget = surface.acquirePresentTarget(ctx, null, scratchOut);
  assert.equal(blitTarget.useSwapchainBlitFallback, true);
  assert.strictEqual(blitTarget.swapchainTexture, intermediateTex);
  assert.strictEqual(blitTarget.swapchainView, intermediateView);

  const encoder = device.createCommandEncoder();
  assert.equal(surface.encodeBlitIfNeeded(encoder, blitTarget.canvasView, mockSwapchain), true);
  assert.equal(blitCalls, 1);
  assert.equal(surface.getStats().blitCount, 1);

  // 5. Device-loss cleanup destroys probe buffer + pending readback staging buffers cleanly.
  const probeBuf = surface.ensureSwapchainProbeBuffer(surface);
  assert.ok(probeBuf);
  const pendingStaging = device.createBuffer({ size: 256, usage: 0x0009 });
  surface._recordedReadbacks.push({ req: { kind: 'buffer', size: 16 }, staging: pendingStaging });
  surface.resetForDeviceLoss();
  assert.equal(probeBuf.destroyed, true);
  assert.equal(pendingStaging.destroyed, true);
  assert.equal(surface._recordedReadbacks.length, 0);
  assert.equal(surface._swapchainProbeBuffer, null);
  assert.equal(surface.isDestroyed, false);

  // 6. Idempotent destroy tears down owned swapchain.
  surface.destroy();
  surface.destroy();
  assert.equal(surface.isDestroyed, true);
  assert.equal(mockSwapchain.isDestroyed, true);
  assert.throws(() => surface.configure(), /destroyed/i);
});

test('#2309 wgpu_present_surface.js: readback decode/layout/repack/deliver + swapchain HDR/sRGB format & displayBounds', () => {
  // Readback buffer decode + 4-byte alignment + delivery
  const pkt = new ArrayBuffer(40);
  const dv = new DataView(pkt);
  dv.setUint32(0, 7, true); // seq
  dv.setUint32(4, 99, true); // bufferId
  dv.setBigUint64(8, 2n, true); // unaligned srcOffset
  dv.setBigUint64(16, 6n, true); // size
  dv.setBigUint64(24, 16n, true); // dstAddr
  dv.setBigUint64(32, 64n, true); // doneAddr
  const req = decodeReadbackPayload(OPCODES.READBACK_BUFFER, dv, 0, 40);
  assert.equal(req.kind, 'buffer');
  assert.equal(req.bufferId, 99);
  const layout = readbackStagingLayout(req);
  assert.equal(layout.copyOffset, 0);
  assert.equal(layout.skip, 2);
  assert.equal(layout.stagingSize, 8);

  const mapped = new Uint8Array([0xaa, 0xbb, 1, 2, 3, 4, 5, 6]);
  const pieces = readbackPieces(req, layout, mapped);
  const guestMem = new ArrayBuffer(128);
  assert.equal(deliverReadback(guestMem, req, pieces), true);
  assert.deepEqual([...new Uint8Array(guestMem, 16, 6)], [1, 2, 3, 4, 5, 6]);
  assert.equal(new Uint32Array(guestMem, 64, 1)[0], 1);

  assert.equal(textureFormatBlockHeight('bc7-rgba-unorm'), 4);
  assert.equal(textureFormatBlockHeight('rgba8unorm'), 1);

  // Display bounds normalization preserves lossless physical dimensions
  const bounds = normalizeWgpuDisplayBounds({ screenWidth: 1920, screenHeight: 1080, dpr: 2 });
  assert.equal(bounds.maxDisplayWidth, 3840);
  assert.equal(bounds.maxDisplayHeight, 2160);

  // Swapchain format + tonemap options via real WgpuSwapchain
  const { device } = createMockDevice({ features: ['rg11b10ufloat-renderable'] });
  const canvas = { width: 1280, height: 720 };
  const ctx = {
    canvas,
    configure() {},
    getCurrentTexture: () => ({ width: 1280, height: 720, createView: () => ({}) }),
  };
  const swapchain = new WgpuSwapchain({ canvas, device, context: ctx, format: 'bgra8unorm' });
  swapchain.configure({ width: 1280, height: 720, devicePixelRatio: 1 });
  const surface = new WgpuPresentSurface({ device, ctx, canvas, swapchain, format: 'bgra8unorm', hdrMode: 'sdr-tonemap' });

  assert.equal(surface.setSwapchainFormat(surface, 'rgba16float'), true);
  assert.equal(surface._activeToneMapMode, 'aces');
  assert.equal(surface._activeApplySrgbEncode, true);
  const tm = surface.setSwapchainToneMapOptions(surface, { mode: 'reinhard', exposure: 1.5 });
  assert.equal(tm.toneMapMode, 'reinhard');
  assert.equal(tm.exposure, 1.5);

  const telemetry = resolveSwapchainTelemetry(surface, null);
  assert.equal(telemetry.canvasFormat, 'bgra8unorm');
  assert.equal(telemetry.usesBlitFallback, true);

  swapchain.destroy();
  surface.destroy();
});

// ---------------------------------------------------------------------------
// 4. Exact export & structural modularization parity with wgpu_worker.js
// ---------------------------------------------------------------------------

test('#2309 wgpu_worker.js: exact export identity parity and genuine line-count reduction', () => {
  // Staging pool exports parity
  assert.strictEqual(wgpuWorkerMod.WgpuStagingPool, WgpuStagingPool);
  assert.strictEqual(wgpuWorkerMod.MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES, MAX_DIRECT_WRITE_BUFFER_CHUNK_BYTES);
  assert.strictEqual(wgpuWorkerMod.planClearTextureCopies, planClearTextureCopies);
  assert.strictEqual(wgpuWorkerMod.estimateTextureBytes, estimateTextureBytes);
  assert.strictEqual(wgpuWorkerMod.resolveWgpuStagingPoolApi(), stagingPoolMod);

  // Present surface exports parity
  assert.strictEqual(wgpuWorkerMod.WgpuPresentSurface, WgpuPresentSurface);
  assert.strictEqual(wgpuWorkerMod.configureCanvasContextWithCopySrc, configureCanvasContextWithCopySrc);
  assert.strictEqual(wgpuWorkerMod.buildMergedBinkPresenterOptions, buildMergedBinkPresenterOptions);
  assert.strictEqual(wgpuWorkerMod.SWAPCHAIN_PROBE_DEFAULT_INTERVAL_MS, SWAPCHAIN_PROBE_DEFAULT_INTERVAL_MS);
  assert.strictEqual(wgpuWorkerMod.SWAPCHAIN_PROBE_DEFAULT_TIMEOUT_MS, SWAPCHAIN_PROBE_DEFAULT_TIMEOUT_MS);
  assert.strictEqual(wgpuWorkerMod.SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD, SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD);
  assert.strictEqual(wgpuWorkerMod.SWAPCHAIN_PROBE_MAX_CONSECUTIVE_ERRORS, SWAPCHAIN_PROBE_MAX_CONSECUTIVE_ERRORS);
  assert.strictEqual(wgpuWorkerMod.SWAPCHAIN_PROBE_STRIPS, SWAPCHAIN_PROBE_STRIPS);
  assert.strictEqual(wgpuWorkerMod.SWAPCHAIN_PROBE_BYTES_PER_ROW, SWAPCHAIN_PROBE_BYTES_PER_ROW);
  assert.strictEqual(wgpuWorkerMod.SWAPCHAIN_PROBE_BUFFER_SIZE, SWAPCHAIN_PROBE_BUFFER_SIZE);
  assert.strictEqual(wgpuWorkerMod.decodeReadbackPayload, decodeReadbackPayload);
  assert.strictEqual(wgpuWorkerMod.readbackStagingLayout, readbackStagingLayout);
  assert.strictEqual(wgpuWorkerMod.readbackPieces, readbackPieces);
  assert.strictEqual(wgpuWorkerMod.deliverReadback, deliverReadback);
  assert.strictEqual(wgpuWorkerMod.resolveWgpuPresentSurfaceApi(), presentSurfaceMod);

  // Confirm configureCanvasContextWithViewFormats & configureSwapchainWithCopySrc standalone exports
  assert.equal(typeof configureCanvasContextWithViewFormats, 'function');
  assert.equal(typeof configureSwapchainWithCopySrc, 'function');

  // Verify genuine modularization: wgpu_worker.js shrunk substantially below its 24.6k-line baseline
  const workerLines = readWorkerSource('wgpu_worker.js').split('\n').length;
  const stagingLines = readWorkerSource('wgpu_staging_pool.js').split('\n').length;
  const presentLines = readWorkerSource('wgpu_present_surface.js').split('\n').length;
  assert.ok(workerLines < 22000, `expected wgpu_worker.js to shrink substantially, got ${workerLines} lines`);
  assert.ok(stagingLines > 400, `expected cohesive wgpu_staging_pool.js module, got ${stagingLines} lines`);
  assert.ok(presentLines > 800, `expected cohesive wgpu_present_surface.js module, got ${presentLines} lines`);
});

test('main-window Browser ESM load of run_smoke_demo.js siblings + wgpu_worker.js never throws or hijacks window.onmessage', () => {
  const existingOnMessage = () => 'window-handler';
  const windowGlobal = {
    console,
    setTimeout,
    clearTimeout,
    performance,
    Promise,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    BigUint64Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    Map,
    Set,
    WeakMap,
    Error,
    TypeError,
    TextEncoder,
    TextDecoder,
    postMessage() {},
    onmessage: existingOnMessage,
  };
  windowGlobal.globalThis = windowGlobal;
  windowGlobal.self = windowGlobal;
  windowGlobal.window = windowGlobal;
  const ctx = vm.createContext(windowGlobal);

  // Even without sibling scripts loaded, loading wgpu_worker.js on a browser window must not throw
  // or overwrite window.onmessage (previously threw `ensureRtBvhPreludeLoaded is not a function`).
  const workerSrc = readWorkerSource('wgpu_worker.js');
  assert.doesNotThrow(() => {
    vm.runInContext(workerSrc, ctx, { filename: 'wgpu_worker.js' });
  });
  assert.strictEqual(ctx.onmessage, existingOnMessage, 'window.onmessage must not be overwritten');
  assert.ok(ctx.PlayGta6Wgpu, 'globalThis.PlayGta6Wgpu must be registered');

  // Verify run_smoke_demo.js side-effect-imports all 6 extracted wgpu sibling modules before wgpu_worker.js.
  const smokeSrc = readFileSync(path.join(WORKERS_DIR, '..', 'demo', 'run_smoke_demo.js'), 'utf8');
  const wgpuIdx = smokeSrc.indexOf("import '../workers/wgpu_worker.js'");
  assert.ok(wgpuIdx > 0, 'run_smoke_demo.js must import wgpu_worker.js');
  for (const sibling of [
    'wgpu_staging_pool.js',
    'wgpu_present_surface.js',
    'wgpu_fallback_shaders.js',
    'wgpu_device_recovery.js',
    'wgpu_resource_ops.js',
    'wgpu_pass_dispatch.js',
  ]) {
    const idx = smokeSrc.indexOf(`import '../workers/${sibling}'`);
    assert.ok(idx > 0 && idx < wgpuIdx, `run_smoke_demo.js must import ${sibling} before wgpu_worker.js`);
  }
});
