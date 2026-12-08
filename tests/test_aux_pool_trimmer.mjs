// Unit tests for lossless auxiliary GPU pool trimming, memory-pressure wiring,
// low-RAM profile scaling, and getGpuMemoryStats() accounting (#2419).

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const auxTrimmer = require('../web/workers/wgpu_aux_pool_trimmer.js');
const { WgpuStagingPool } = require('../web/workers/wgpu_staging_pool.js');
const fallbackRes = require('../web/workers/bind_group_fallback_resources.js');
const { PassAliasResolver } = require('../web/workers/wgpu_pass_alias_resolver.js');
const { RenderStatePackets, installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');

const KiB = 1024;
const MiB = 1024 * 1024;

function createMockDevice(limits = {}) {
  let nextId = 1;
  const createdBuffers = [];
  const createdTextures = [];
  const device = {
    features: new Set(),
    limits: {
      maxBufferSize: 512 * MiB,
      maxStorageBufferBindingSize: 512 * MiB,
      minStorageBufferOffsetAlignment: 256,
      minUniformBufferOffsetAlignment: 256,
      ...limits,
    },
    createBuffer(desc) {
      const buf = {
        id: nextId++,
        size: desc.size,
        usage: desc.usage,
        label: desc.label || '',
        destroyed: false,
        destroy() {
          buf.destroyed = true;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const tex = {
        id: nextId++,
        width: desc.size?.width || 1,
        height: desc.size?.height || 1,
        depthOrArrayLayers: desc.size?.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format || 'rgba8unorm',
        dimension: desc.dimension || '2d',
        usage: desc.usage || 0,
        destroyed: false,
        createView() {
          return { id: nextId++, texture: tex };
        },
        destroy() {
          tex.destroyed = true;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createSampler: (desc) => ({ id: nextId++, desc }),
    createShaderModule: (desc) => ({ id: nextId++, code: desc.code }),
    createBindGroupLayout: () => ({ id: nextId++ }),
    createPipelineLayout: () => ({ id: nextId++ }),
    createBindGroup: (desc) => ({ id: nextId++, desc }),
    createComputePipeline: () => ({ id: nextId++, getBindGroupLayout: () => ({ id: nextId++ }) }),
    createRenderPipeline: () => ({ id: nextId++, getBindGroupLayout: () => ({ id: nextId++ }) }),
    createCommandEncoder() {
      return {
        beginRenderPass: () => ({ end() {} }),
        beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToTexture() {},
        finish: () => ({ id: nextId++ }),
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ width: 64, height: 64, format: 'bgra8unorm', createView: () => ({ id: nextId++ }) }),
  };
  return { device, ctx, createdBuffers, createdTextures };
}

function encodePresentPacket() {
  const buf = new ArrayBuffer(8);
  const view = new DataView(buf);
  view.setUint16(0, OPCODES.PRESENT, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, 0, true);
  return new Uint8Array(buf);
}

// =============================================================================
// 1. _gpuDetileSrcBuffer growth cap (>16 MiB 1 MiB-aligned) & 30-frame idle reclaim
// =============================================================================

test('#2419 _gpuDetileSrcBuffer caps doubling above 16 MiB to 1 MiB alignment and reclaims after 30 idle frames', () => {
  // Pure sizing helper checks
  assert.equal(auxTrimmer.computeDetileSrcNextSize(4 * MiB, 0, 4096, 512 * MiB), 4 * MiB);
  assert.equal(auxTrimmer.computeDetileSrcNextSize(5 * MiB, 4 * MiB, 4096, 512 * MiB), 8 * MiB);
  assert.equal(auxTrimmer.computeDetileSrcNextSize(13 * MiB, 12 * MiB, 4096, 512 * MiB), 16 * MiB);
  assert.equal(auxTrimmer.computeDetileSrcNextSize(17 * MiB + 123, 16 * MiB, 4096, 512 * MiB), 18 * MiB);
  assert.equal(auxTrimmer.computeDetileSrcNextSize(128 * MiB + 4096, 128 * MiB, 4096, 512 * MiB), 129 * MiB);

  const { device } = createMockDevice({ maxBufferSize: 512 * MiB, maxStorageBufferBindingSize: 512 * MiB });
  const pool = new WgpuStagingPool({ device, idleShrinkFrames: 120 });

  pool.beginFrame(0);
  const b4 = pool.acquireGpuDetileSrcBuffer(device, 4 * MiB);
  assert.equal(b4.size, 4 * MiB);

  // <= 16 MiB doubles (4 -> 8 MiB)
  const b8 = pool.acquireGpuDetileSrcBuffer(device, 5 * MiB);
  assert.equal(b8.size, 8 * MiB);
  assert.equal(b4.destroyed, true);

  // > 16 MiB rounds up to next 1 MiB (NOT 2x doubling!)
  const b18 = pool.acquireGpuDetileSrcBuffer(device, 17 * MiB + 4096);
  assert.equal(b18.size, 18 * MiB);
  assert.equal(b8.destroyed, true);

  const b129 = pool.acquireGpuDetileSrcBuffer(device, 128 * MiB + 1);
  assert.equal(b129.size, 129 * MiB, 'must round to next 1 MiB instead of doubling to 256 MiB');
  assert.equal(b18.destroyed, true);

  // Still alive at frame 29 (idle for 29 < 30 frames)
  pool.beginFrame(29);
  assert.equal(b129.destroyed, false);
  assert.equal(pool._gpuDetileSrcBufferBytes, 129 * MiB);

  // Still NOT reclaimed at frame 30 if hasPendingGpuDetile is true!
  pool.beginFrame(30, { hasPendingGpuDetile: true });
  assert.equal(b129.destroyed, false, 'must NOT reclaim while hasPendingGpuDetile is true');
  assert.equal(pool._gpuDetileSrcBufferBytes, 129 * MiB);

  // Reclaimed automatically once idle >= 30 frames with no pending detile!
  const bf31 = pool.beginFrame(31, { hasPendingGpuDetile: false });
  assert.equal(b129.destroyed, true, 'must reclaim idle _gpuDetileSrcBuffer after >= 30 frames');
  assert.equal(pool._gpuDetileSrcBuffer, null);
  assert.equal(pool._gpuDetileSrcBufferBytes, 0);
  assert.equal(bf31.reclaimedBytes, 129 * MiB);

  // Moderate pressure also reclaims idle _gpuDetileSrcBuffer (unless hasPendingGpuDetile === true)
  const bMod = pool.acquireGpuDetileSrcBuffer(device, 20 * MiB);
  assert.equal(bMod.size, 20 * MiB);
  const blocked = pool.onMemoryPressure('moderate', { hasPendingGpuDetile: true });
  assert.equal(bMod.destroyed, false, 'moderate pressure must respect hasPendingGpuDetile=true');
  assert.equal(blocked.bytesReclaimed, 0);

  const modRes = pool.onMemoryPressure('moderate', { hasPendingGpuDetile: false });
  assert.equal(bMod.destroyed, true, 'moderate pressure must reclaim idle _gpuDetileSrcBuffer');
  assert.equal(modRes.bytesReclaimed, 20 * MiB);

  pool.destroy();
});

// =============================================================================
// 2. _paddedBufferCache 32 MiB soft cap LRU eviction, idle eviction & totalPaddedBytes
// =============================================================================

test('#2419 _paddedBufferCache enforces 32 MiB LRU cap, preserves current-frame entries, and tracks totalPaddedBytes', () => {
  const { device } = createMockDevice();
  const retired = [];
  const fakeProcessor = {
    device,
    frameCount: 0,
    _retireOrDestroyGpuResource(buf, bytes) {
      retired.push({ buf, bytes });
      buf.destroy();
    },
  };
  const handler = new RenderStatePackets(fakeProcessor, {
    paddedBufferSoftBudgetBytes: 3 * MiB,
  });

  // Add 3 x 1 MiB padded buffers across frames 0, 1, 2
  fakeProcessor.frameCount = 0;
  const p0 = fallbackRes.acquireZeroPaddedBufferCopy(handler, 10, null, 0, 0, 0, 1 * MiB);
  fakeProcessor.frameCount = 1;
  const p1 = fallbackRes.acquireZeroPaddedBufferCopy(handler, 11, null, 0, 0, 0, 1 * MiB);
  fakeProcessor.frameCount = 2;
  const p2 = fallbackRes.acquireZeroPaddedBufferCopy(handler, 12, null, 0, 0, 0, 1 * MiB);
  assert.equal(handler.totalPaddedBytes, 3 * MiB);

  // Cache hit on resource 10 refreshes its LRU order and updates lastUsedFrame to 2
  const p0Hit = fallbackRes.acquireZeroPaddedBufferCopy(handler, 10, null, 0, 0, 0, 1 * MiB);
  assert.strictEqual(p0Hit, p0);
  assert.equal(handler.totalPaddedBytes, 3 * MiB, 'cache hit must not double-count totalPaddedBytes');

  // Frame 3: adding resource 13 pushes total to 4 MiB > 3 MiB soft cap -> evicts LRU (resource 11, frame 1)!
  fakeProcessor.frameCount = 3;
  const p3 = fallbackRes.acquireZeroPaddedBufferCopy(handler, 13, null, 0, 0, 0, 1 * MiB);
  assert.ok(p3);
  assert.equal(p1.destroyed, true, 'LRU entry from earlier frame must be evicted when over soft budget');
  assert.equal(p0.destroyed, false, 'recently hit entry must survive LRU eviction');
  assert.equal(p2.destroyed, false);
  assert.equal(p3.destroyed, false);
  assert.equal(handler.totalPaddedBytes, 3 * MiB);

  // Frame 3 burst: adding 2 more 1 MiB entries in the SAME frame must NOT evict current-frame entries!
  // Only prior-frame entries (p0, p2 from frame 2) can be evicted; current-frame entries (p3, p4, p5) stay alive.
  const p4 = fallbackRes.acquireZeroPaddedBufferCopy(handler, 14, null, 0, 0, 0, 1 * MiB);
  const p5 = fallbackRes.acquireZeroPaddedBufferCopy(handler, 15, null, 0, 0, 0, 1 * MiB);
  const p6 = fallbackRes.acquireZeroPaddedBufferCopy(handler, 16, null, 0, 0, 0, 1 * MiB);
  assert.equal(p0.destroyed, true);
  assert.equal(p2.destroyed, true);
  assert.equal(p3.destroyed, false, 'current-frame entry must NEVER be evicted');
  assert.equal(p4.destroyed, false, 'current-frame entry must NEVER be evicted');
  assert.equal(p5.destroyed, false, 'current-frame entry must NEVER be evicted');
  assert.equal(p6.destroyed, false, 'current-frame entry must NEVER be evicted');
  assert.equal(handler.totalPaddedBytes, 4 * MiB);

  // Source invalidation updates totalPaddedBytes accurately
  assert.equal(handler.invalidatePaddedBuffersForSource(16), 1);
  assert.equal(p6.destroyed, true);
  assert.equal(handler.totalPaddedBytes, 3 * MiB);

  // trimIdlePaddedBuffers at frame 33 (age 30 for p3, p4, p5):
  // First add a fresh entry at frame 33 to prove current-frame entry is preserved!
  fakeProcessor.frameCount = 33;
  const pFresh = fallbackRes.acquireZeroPaddedBufferCopy(handler, 17, null, 0, 0, 0, 512 * KiB);
  // Adding pFresh at frame 33 pushed total to 3.5 MiB > 3 MiB, evicting p3 (frame 3) -> remaining: p4(1M), p5(1M), pFresh(512K) = 2.5 MiB
  assert.equal(p3.destroyed, true);
  assert.equal(handler.totalPaddedBytes, 2 * MiB + 512 * KiB);

  // Now trimIdlePaddedBuffers(33, 30, 0) evicts p4 and p5 (age 30 >= 30), preserving pFresh (age 0)!
  const trimRes = handler.trimIdlePaddedBuffers(33, 30, 0);
  assert.equal(trimRes.reclaimedCount, 2);
  assert.equal(trimRes.reclaimedBytes, 2 * MiB);
  assert.equal(p4.destroyed, true);
  assert.equal(p5.destroyed, true);
  assert.equal(pFresh.destroyed, false, 'current-frame entry must be preserved by trimIdlePaddedBuffers');
  assert.equal(handler.totalPaddedBytes, 512 * KiB);
  assert.ok(retired.length >= 6, 'evicted buffers must retire through processor._retireOrDestroyGpuResource');

  // _clearPaddedBufferCache resets totalPaddedBytes to 0
  handler._clearPaddedBufferCache();
  assert.equal(handler.totalPaddedBytes, 0);
  assert.equal(pFresh.destroyed, true);
});

// =============================================================================
// 3. PassAliasResolver pool trimming, in-use protection, low-RAM scaling & pressure wiring
// =============================================================================

test('#2419 trimPassAliasPools preserves in-use scratch resources, trims idle entries, and scales for low-RAM', () => {
  const { device } = createMockDevice();
  const resolver = new PassAliasResolver(device);

  assert.equal(resolver._bufferPool.softBudgetBytes, 256 * MiB);
  assert.equal(resolver._texturePool.softBudgetBytes, 128 * MiB);

  // Low-RAM profile scales soft budgets to 64 MiB buffer + 32 MiB texture
  assert.equal(auxTrimmer.applyPassAliasPoolProfile(resolver, 'low-ram'), true);
  assert.equal(resolver._bufferPool.softBudgetBytes, 64 * MiB);
  assert.equal(resolver._texturePool.softBudgetBytes, 32 * MiB);
  assert.equal(auxTrimmer.applyPassAliasPoolProfile(resolver, '16gb'), true);
  assert.equal(resolver._bufferPool.softBudgetBytes, 64 * MiB);
  assert.equal(resolver._texturePool.softBudgetBytes, 32 * MiB);

  // Restoring default restores original budgets
  assert.equal(auxTrimmer.applyPassAliasPoolProfile(resolver, 'default'), false);
  assert.equal(resolver._bufferPool.softBudgetBytes, 256 * MiB);
  assert.equal(resolver._texturePool.softBudgetBytes, 128 * MiB);

  // Allocate 2 scratch buffers (1 MiB each) and 2 scratch textures (256x256 rgba8 = 256 KiB each)
  const bufInUse = resolver._bufferPool.acquire(1 * MiB, 0, 512 * MiB, (sz) => device.createBuffer({ size: sz, usage: 0xcc }));
  const bufIdle = resolver._bufferPool.acquire(1 * MiB, 0, 512 * MiB, (sz) => device.createBuffer({ size: sz, usage: 0xcc }));
  const texMeta = { format: 'rgba8unorm', viewFormat: 'rgba8unorm', dimension: '2d', width: 256, height: 256, depthOrArrayLayers: 1, mipLevelCount: 1 };
  const texInUse = resolver._texturePool.acquire(texMeta, 0, (m) => device.createTexture({ size: { width: m.width, height: m.height, depthOrArrayLayers: 1 }, format: m.format, usage: 0x06 }));
  const texIdle = resolver._texturePool.acquire(texMeta, 0, (m) => device.createTexture({ size: { width: m.width, height: m.height, depthOrArrayLayers: 1 }, format: m.format, usage: 0x06 }));

  // Simulate end of pass, then re-borrow ONLY 1 buffer & 1 texture so 1 of each is in-use and 1 of each is idle!
  resolver._bufferPool.endPass();
  resolver._texturePool.endPass();
  const borrowedBuf = resolver._bufferPool.acquire(1 * MiB, 0, 512 * MiB, (sz) => device.createBuffer({ size: sz, usage: 0xcc }));
  const borrowedTex = resolver._texturePool.acquire(texMeta, 0, (m) => device.createTexture({ size: { width: m.width, height: m.height, depthOrArrayLayers: 1 }, format: m.format, usage: 0x06 }));
  assert.strictEqual(borrowedBuf, bufInUse);
  assert.strictEqual(borrowedTex, texInUse);

  resolver._mergeBgCache.set('stale-merge-key', { id: 999 });

  // Trim to 0 bytes while 1 buffer + 1 texture are in-use: ONLY idle entries may be destroyed!
  const midPassTrim = auxTrimmer.trimPassAliasPools(resolver, 0, 'critical');
  assert.equal(bufInUse.destroyed, false, 'in-use scratch buffer must NEVER be destroyed');
  assert.equal(texInUse.destroyed, false, 'in-use scratch texture must NEVER be destroyed');
  assert.equal(bufIdle.destroyed, true, 'idle scratch buffer must be destroyed');
  assert.equal(texIdle.destroyed, true, 'idle scratch texture must be destroyed');
  assert.equal(midPassTrim.evictedBuffers, 1);
  assert.equal(midPassTrim.evictedTextures, 1);
  assert.equal(midPassTrim.reclaimedBytes, 1 * MiB + 256 * KiB);
  assert.equal(resolver._mergeBgCache.size, 0, 'merge bind-group cache must clear on buffer eviction');
  assert.equal(resolver._bufferPool.softBudgetBytes, 256 * MiB, 'softBudgetBytes must be restored after trim');

  // Once pass ends, remaining idle entries can also be reclaimed cleanly
  resolver._bufferPool.endPass();
  resolver._texturePool.endPass();
  const postPassTrim = auxTrimmer.trimPassAliasPools(resolver, 0, 'critical');
  assert.equal(bufInUse.destroyed, true);
  assert.equal(texInUse.destroyed, true);
  assert.equal(postPassTrim.remainingBytes, 0);

  resolver.destroy();
});

// =============================================================================
// 4. End-to-end WgpuCommandProcessor integration: getGpuMemoryStats, memoryPressure,
//    trimTransientMemory, low-RAM profile & 30-frame endFrame idle trim
// =============================================================================

test('#2419 WgpuCommandProcessor integrates aux pools in getGpuMemoryStats, memoryPressure, trimTransientMemory & endFrame', () => {
  const { device, ctx } = createMockDevice();
  const proc = new WgpuCommandProcessor(device, ctx, {
    enableShaderFallback: false,
    memoryProfile: 'low-ram',
  });
  const rsHandler = installRenderStatePackets(proc);
  auxTrimmer.applyAuxPoolProfile(proc, 'low-ram');

  // Verify low-RAM profile scaling applied on PassAliasResolver & padded buffer budget
  assert.equal(proc._passAliasResolver._bufferPool.softBudgetBytes, 64 * MiB);
  assert.equal(proc._passAliasResolver._texturePool.softBudgetBytes, 32 * MiB);
  assert.equal(fallbackRes.resolvePaddedBufferSoftBudgetBytes(rsHandler), 16 * MiB);

  // Verify all 3 aux pools are registered in memoryPressure
  const mpBefore = proc.getMemoryPressureStats();
  assert.ok(Object.prototype.hasOwnProperty.call(mpBefore.poolBreakdown, 'detileSrc'));
  assert.ok(Object.prototype.hasOwnProperty.call(mpBefore.poolBreakdown, 'paddedBuffers'));
  assert.ok(Object.prototype.hasOwnProperty.call(mpBefore.poolBreakdown, 'passAliasScratch'));

  // Populate all 3 aux pools at frame 0 + a regular live buffer to verify liveBufferBytes stays untouched
  proc._liveBufferBytes = 4096;
  proc._liveTextureBytes = 8192;
  const detileBuf = proc._acquireGpuDetileSrcBuffer(2 * MiB);
  const paddedBuf = fallbackRes.acquireZeroPaddedBufferCopy(rsHandler, 77, null, 0, 0, 0, 512 * KiB);
  const aliasBuf = proc._passAliasResolver._bufferPool.acquire(1 * MiB, 0, 512 * MiB, (sz) => device.createBuffer({ size: sz, usage: 0xcc }));
  const aliasTex = proc._passAliasResolver._texturePool.acquire(
    { format: 'rgba8unorm', viewFormat: 'rgba8unorm', dimension: '2d', width: 128, height: 128, depthOrArrayLayers: 1, mipLevelCount: 1 },
    0,
    (m) => device.createTexture({ size: { width: m.width, height: m.height, depthOrArrayLayers: 1 }, format: m.format, usage: 0x06 })
  );
  proc._passAliasResolver._bufferPool.endPass();
  proc._passAliasResolver._texturePool.endPass();
  assert.ok(detileBuf && paddedBuf && aliasBuf && aliasTex);

  const expectedAliasTexBytes = 128 * 128 * 4;
  const expectedAuxTotal = 2 * MiB + 512 * KiB + 1 * MiB + expectedAliasTexBytes;

  // getGpuMemoryStats surfaces auxPoolBytes + auxPoolBreakdown without altering liveBufferBytes/liveTextureBytes!
  const mem = proc.getGpuMemoryStats();
  assert.equal(mem.liveBufferBytes, 4096, 'liveBufferBytes semantics must stay unchanged');
  assert.equal(mem.liveTextureBytes, 8192, 'liveTextureBytes semantics must stay unchanged');
  assert.equal(mem.auxPoolBytes, expectedAuxTotal);
  assert.deepEqual(mem.auxPoolBreakdown, {
    detileSrcBytes: 2 * MiB,
    paddedBufferBytes: 512 * KiB,
    passAliasBufferBytes: 1 * MiB,
    passAliasTextureBytes: expectedAliasTexBytes,
  });

  // Advance to frame 1 so paddedBuf is no longer a current-frame entry, then verify memoryPressure critical trims all 3!
  proc.frameCount = 1;
  const critRes = proc.applyMemoryPressure('critical');
  assert.equal(critRes.trimmed, true);
  assert.equal(detileBuf.destroyed, true);
  assert.equal(paddedBuf.destroyed, true);
  assert.equal(aliasBuf.destroyed, true);
  assert.equal(aliasTex.destroyed, true);
  assert.equal(proc.getGpuMemoryStats().auxPoolBytes, 0);

  // Re-populate at frame 1 and verify trimTransientMemory() reclaims all 3 pools!
  const detile2 = proc._acquireGpuDetileSrcBuffer(3 * MiB);
  const padded2 = fallbackRes.acquireZeroPaddedBufferCopy(rsHandler, 78, null, 0, 0, 0, 256 * KiB);
  const alias2 = proc._passAliasResolver._bufferPool.acquire(512 * KiB, proc._passAliasResolver._frameCount, 512 * MiB, (sz) => device.createBuffer({ size: sz, usage: 0xcc }));
  proc._passAliasResolver._bufferPool.endPass();
  proc.frameCount = 2;
  const trimRes = proc.trimTransientMemory();
  assert.equal(detile2.destroyed, true);
  assert.equal(padded2.destroyed, true);
  assert.equal(alias2.destroyed, true);
  assert.ok(trimRes.reclaimedBytes >= 3 * MiB + 256 * KiB + 512 * KiB);
  assert.equal(proc.getGpuMemoryStats().auxPoolBytes, 0);

  // End-of-frame idle reclaim after 30 presented frames via executeCommandBuffer(PRESENT)
  proc.frameCount = 0;
  proc._stagingHelper._currentFrame = 0;
  const idleDetile = proc._acquireGpuDetileSrcBuffer(4 * MiB);
  const idlePadded = fallbackRes.acquireZeroPaddedBufferCopy(rsHandler, 79, null, 0, 0, 0, 128 * KiB);
  const presentPkt = encodePresentPacket();
  for (let f = 0; f < 30; f += 1) {
    proc.executeCommandBuffer(presentPkt);
  }
  assert.equal(idleDetile.destroyed, false, 'must still be alive before 30 idle frames');
  assert.equal(idlePadded.destroyed, false, 'must still be alive before 30 idle frames');
  proc.executeCommandBuffer(presentPkt); // completes frame 30 (age = 30 - 0 = 30)
  assert.equal(idleDetile.destroyed, true, 'endFrame must reclaim idle _gpuDetileSrcBuffer at age >= 30');
  assert.equal(idlePadded.destroyed, true, 'endFrame must reclaim idle padded buffer at age >= 30');
  assert.equal(proc.getGpuMemoryStats().auxPoolBytes, 0);

  proc.destroy();
});

// =============================================================================
// 5. Classic Web Worker VM importScripts double-load idempotency & zero leaks
// =============================================================================

test('#2419 wgpu_aux_pool_trimmer.js: classic Web Worker VM importScripts double-load idempotent with zero leaks', () => {
  const src = readFileSync(path.join(WORKERS_DIR, 'wgpu_aux_pool_trimmer.js'), 'utf8');
  assert.ok(!/^\s*import\s+/m.test(src), 'must not contain ES module import syntax');
  assert.ok(!/^\s*export\s+/m.test(src), 'must not contain ES module export syntax');

  const sandbox = {
    console,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Float64Array,
    Object,
    Math,
    Number,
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

  const keysBefore = new Set(Object.keys(ctx));
  ctx.importScripts('./wgpu_aux_pool_trimmer.js');
  const firstRef = ctx.PlayGta6WgpuAuxPoolTrimmer;
  ctx.importScripts('./wgpu_aux_pool_trimmer.js');
  assert.strictEqual(ctx.PlayGta6WgpuAuxPoolTrimmer, firstRef, 'double importScripts must preserve === identity');
  assert.equal(Object.isFrozen(firstRef), true);
  assert.equal(typeof firstRef.computeDetileSrcNextSize, 'function');
  assert.equal(typeof firstRef.trimPassAliasPools, 'function');
  assert.equal(typeof firstRef.getAuxPoolStats, 'function');
  assert.equal(typeof firstRef.registerAuxMemoryPressurePools, 'function');
  const addedKeys = Object.keys(ctx).filter((k) => !keysBefore.has(k));
  assert.deepEqual(addedKeys, ['PlayGta6WgpuAuxPoolTrimmer']);
});
