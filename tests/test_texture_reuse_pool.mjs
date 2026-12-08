import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import path from 'node:path';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const WORKERS_DIR = path.resolve(process.cwd(), 'web/workers');
const reuseMod = require('../web/workers/texture_reuse_pool.js');
const auxTrimmer = require('../web/workers/wgpu_aux_pool_trimmer.js');
const { WgpuCommandProcessor, OPCODES, TEXTURE_USAGE, TEXTURE_FORMAT, TEXTURE_DIMENSION } = require('../web/workers/wgpu_worker.js');
const { installTexturePackets } = require('../web/workers/texture_packets.js');
const { GpuResourceRegistry } = require('../web/workers/resource_registry.js');

const {
  TextureReusePool,
  DEFAULT_MAX_POOL_BYTES,
  DEFAULT_MAX_ENTRIES,
  DEFAULT_MAX_SINGLE_TEXTURE_BYTES,
  DEFAULT_MAX_IDLE_FRAMES,
  LOW_RAM_MAX_POOL_BYTES,
  LOW_RAM_MAX_ENTRIES,
  LOW_RAM_MAX_IDLE_FRAMES,
  buildTextureDescriptorKey,
  isEligibleDescriptor,
  tryAcquireForProcessor,
  tryReleaseForProcessor,
} = reuseMod;

const KiB = 1024;
const MiB = 1024 * 1024;

function makeMockTexture(desc = {}) {
  const size = desc.size || { width: 64, height: 64, depthOrArrayLayers: 1 };
  const tex = {
    desc, width: size.width || desc.width || 64, height: size.height || desc.height || 64,
    depthOrArrayLayers: size.depthOrArrayLayers || desc.depthOrArrayLayers || 1,
    mipLevelCount: desc.mipLevelCount || 1, sampleCount: desc.sampleCount || 1,
    format: desc.format || 'rgba8unorm', dimension: desc.dimension || '2d',
    usage: desc.usage !== undefined ? desc.usage : (TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST),
    viewFormats: desc.viewFormats || undefined, label: desc.label || '',
    destroyed: false, destroyCount: 0, viewsCreated: 0,
    createView(viewDesc) { this.viewsCreated += 1; return { owner: tex, viewDesc: viewDesc || null, destroyed: false }; },
    destroy() { this.destroyed = true; this.destroyCount += 1; },
  };
  return tex;
}

function makeMockDeviceAndCtx() {
  const createdTextures = [], createdBuffers = [], copyBufferToTextureCalls = [], writeTextureCalls = [];
  let submitCount = 0;
  const device = {
    features: new Set(),
    limits: { maxBufferSize: 256 * MiB, maxTextureDimension2D: 8192 },
    createBuffer(desc) {
      const buf = { size: desc.size, usage: desc.usage, label: desc.label || '', destroyed: false, destroy() { this.destroyed = true; } };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) { const tex = makeMockTexture(desc); createdTextures.push(tex); return tex; },
    createCommandEncoder() {
      const cmds = [];
      return {
        beginRenderPass(desc) { cmds.push({ kind: 'renderPass', desc }); return { end() {} }; },
        copyBufferToTexture(src, dst, size) { const rec = { src, dst, size }; cmds.push({ kind: 'copyBufferToTexture', ...rec }); copyBufferToTextureCalls.push(rec); },
        copyTextureToTexture(src, dst, size) { cmds.push({ kind: 'copyTextureToTexture', src, dst, size }); },
        finish() { return { cmds }; },
      };
    },
    queue: {
      submit() { submitCount += 1; },
      writeBuffer() {},
      writeTexture(dst, data, layout, size) { writeTextureCalls.push({ dst, dataLen: data ? data.byteLength : 0, layout, size }); },
      onSubmittedWorkDone() { return Promise.resolve(); },
    },
  };
  const swapTex = makeMockTexture({ size: { width: 128, height: 128, depthOrArrayLayers: 1 }, format: 'bgra8unorm', usage: 0x10, label: 'swapchain' });
  swapTex._isSwapchainTexture = true;
  return { device, ctx: { getCurrentTexture() { return swapTex; } }, createdTextures, createdBuffers, copyBufferToTextureCalls, writeTextureCalls, getSubmitCount: () => submitCount };
}

function encodePacket(opcode, payloadBytes, writeFn) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true); view.setUint16(2, 0, true); view.setUint32(4, payloadBytes, true);
  if (writeFn) writeFn(view, 8);
  return new Uint8Array(buf);
}

function concatPackets(parts) {
  let total = 0; for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0; for (const p of parts) { out.set(p, off); off += p.byteLength; }
  return out;
}

const pktBeginFrame = () => encodePacket(OPCODES.BEGIN_FRAME, 0);
const pktPresent = () => encodePacket(OPCODES.PRESENT, 0);
const pktDestroy = (id) => encodePacket(OPCODES.DESTROY_RESOURCE, 4, (v, o) => v.setUint32(o, id, true));
const pktCreateTexture = (id, w, h, d, mips, fmtCode, usage, dimCode = TEXTURE_DIMENSION.DIM_2D) =>
  encodePacket(OPCODES.CREATE_TEXTURE, 32, (v, o) => {
    v.setUint32(o, id, true); v.setUint32(o + 4, w, true); v.setUint32(o + 8, h, true); v.setUint32(o + 12, d, true);
    v.setUint32(o + 16, mips, true); v.setUint32(o + 20, fmtCode, true); v.setUint32(o + 24, usage, true); v.setUint32(o + 28, dimCode, true);
  });
const pktCreateTexture2 = (id, w, h, d, mips, samples, usage, dimCode, fmtCode, viewFormatCodes = []) =>
  encodePacket(OPCODES.CREATE_TEXTURE2, 40, (v, o) => {
    v.setUint32(o, id, true); v.setUint32(o + 4, w, true); v.setUint32(o + 8, h, true); v.setUint32(o + 12, d, true);
    v.setUint32(o + 16, mips, true); v.setUint32(o + 20, samples, true); v.setUint32(o + 24, usage, true);
    v.setUint8(o + 28, dimCode); v.setUint8(o + 29, fmtCode); v.setUint8(o + 30, viewFormatCodes.length);
    for (let i = 0; i < viewFormatCodes.length; i += 1) v.setUint8(o + 32 + i, viewFormatCodes[i]);
  });
const pktWriteTexture = (id, w, h, bytes) =>
  encodePacket(OPCODES.WRITE_TEXTURE, 48 + bytes.byteLength, (v, o) => {
    v.setUint32(o, id, true); v.setUint32(o + 4, 0, true); v.setUint32(o + 8, 0, true); v.setUint32(o + 12, 0, true); v.setUint32(o + 16, 0, true);
    v.setUint32(o + 20, w, true); v.setUint32(o + 24, h, true); v.setUint32(o + 28, 1, true);
    v.setUint32(o + 32, w * 4, true); v.setUint32(o + 36, h, true); v.setUint32(o + 40, bytes.byteLength, true);
    new Uint8Array(v.buffer, o + 48, bytes.byteLength).set(bytes);
  });

// =============================================================================
// 1. Exact 1:1 descriptor key matching & conservative eligibility filter
// =============================================================================

test('#2419 TextureReusePool: exact 1:1 descriptor key matching rejects any single-field mismatch', () => {
  const baseDesc = {
    dimension: '2d',
    format: 'rgba8unorm',
    size: { width: 128, height: 64, depthOrArrayLayers: 2 },
    mipLevelCount: 3,
    sampleCount: 1,
    usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
    viewFormats: ['rgba8unorm-srgb', 'rgba8unorm'],
  };
  const pool = new TextureReusePool();
  const tex = makeMockTexture(baseDesc);
  assert.equal(pool.release(tex, baseDesc), true);
  pool.onFrameSubmitted(1);

  // Sorted viewFormats order must produce identical key
  const reorderedVf = { ...baseDesc, viewFormats: ['rgba8unorm', 'rgba8unorm-srgb', 'rgba8unorm'] };
  assert.equal(buildTextureDescriptorKey(reorderedVf), buildTextureDescriptorKey(baseDesc));

  // Mismatch on EVERY single field must miss and return null
  const mismatches = [
    { ...baseDesc, dimension: '3d' },
    { ...baseDesc, format: 'bgra8unorm' },
    { ...baseDesc, size: { width: 256, height: 64, depthOrArrayLayers: 2 } },
    { ...baseDesc, size: { width: 128, height: 128, depthOrArrayLayers: 2 } },
    { ...baseDesc, size: { width: 128, height: 64, depthOrArrayLayers: 4 } },
    { ...baseDesc, mipLevelCount: 1 },
    { ...baseDesc, sampleCount: 4 },
    { ...baseDesc, usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST | TEXTURE_USAGE.COPY_SRC },
    { ...baseDesc, viewFormats: ['rgba8unorm-srgb'] },
    { ...baseDesc, viewFormats: [] },
  ];
  for (const m of mismatches) {
    assert.equal(pool.acquire(m), null, `mismatch must return null for ${JSON.stringify(m)}`);
  }
  assert.equal(pool.readyCount, 1);

  // Exact match (with reordered viewFormats) hits and returns the exact recycled GPUTexture
  assert.strictEqual(pool.acquire(reorderedVf), tex);
  assert.equal(pool.readyCount, 0);
  assert.equal(pool.getStats().hits, 1);
  assert.equal(pool.getStats().misses, mismatches.length);
  pool.destroy();
});

test('#2419 TextureReusePool: conservative eligibility rejects MSAA, >16MiB, non-COPY_DST, depth/stencil, 1D, 3D-BC, swapchain, destroyed', () => {
  const pool = new TextureReusePool();
  const uCopy = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST;

  assert.equal(isEligibleDescriptor({ dimension: '2d', format: 'rgba8unorm', size: { width: 256, height: 256, depthOrArrayLayers: 1 }, mipLevelCount: 1, sampleCount: 1, usage: uCopy }), true);
  assert.equal(isEligibleDescriptor({ dimension: '2d', format: 'bc7-rgba-unorm', size: { width: 256, height: 256, depthOrArrayLayers: 1 }, mipLevelCount: 1, sampleCount: 1, usage: uCopy }), true);
  assert.equal(isEligibleDescriptor({ dimension: '3d', format: 'rgba16float', size: { width: 32, height: 32, depthOrArrayLayers: 16 }, mipLevelCount: 1, sampleCount: 1, usage: uCopy }), true);

  // Rejected cases
  assert.equal(isEligibleDescriptor({ dimension: '2d', format: 'rgba8unorm', size: { width: 128, height: 128, depthOrArrayLayers: 1 }, sampleCount: 4, usage: uCopy }), false, 'MSAA rejected');
  assert.equal(isEligibleDescriptor({ dimension: '2d', format: 'rgba8unorm', size: { width: 4096, height: 2048, depthOrArrayLayers: 1 }, sampleCount: 1, usage: uCopy }), false, '>16 MiB rejected');
  assert.equal(isEligibleDescriptor({ dimension: '2d', format: 'rgba8unorm', size: { width: 128, height: 128, depthOrArrayLayers: 1 }, sampleCount: 1, usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING }), false, 'missing COPY_DST rejected');
  assert.equal(isEligibleDescriptor({ dimension: '2d', format: 'depth24plus', size: { width: 128, height: 128, depthOrArrayLayers: 1 }, sampleCount: 1, usage: uCopy }), false, 'depth24plus rejected');
  assert.equal(isEligibleDescriptor({ dimension: '2d', format: 'depth32float-stencil8', size: { width: 128, height: 128, depthOrArrayLayers: 1 }, sampleCount: 1, usage: uCopy }), false, 'depth-stencil rejected');
  assert.equal(isEligibleDescriptor({ dimension: '1d', format: 'rgba8unorm', size: { width: 256, height: 1, depthOrArrayLayers: 1 }, sampleCount: 1, usage: uCopy }), false, '1D rejected');
  assert.equal(isEligibleDescriptor({ dimension: '3d', format: 'bc7-rgba-unorm', size: { width: 64, height: 64, depthOrArrayLayers: 4 }, sampleCount: 1, usage: uCopy }), false, '3D BC rejected');
  assert.equal(isEligibleDescriptor({ dimension: '2d', format: 'rgba8unorm', size: { width: 64, height: 64, depthOrArrayLayers: 1 }, sampleCount: 1, usage: uCopy, isSwapchain: true }), false, 'swapchain rejected');

  const destroyedTex = makeMockTexture({ size: { width: 64, height: 64, depthOrArrayLayers: 1 }, format: 'rgba8unorm', usage: uCopy });
  destroyedTex.destroy();
  assert.equal(pool.release(destroyedTex, destroyedTex.desc), false, 'destroyed texture rejected');
  pool.destroy();
});

// =============================================================================
// 2. Post-submit fence safety (never aliases within same frame/submit)
// =============================================================================

test('#2419 TextureReusePool: post-submit fence safety prevents same-frame aliasing and promotes after submit', () => {
  const pool = new TextureReusePool();
  const desc = { dimension: '2d', format: 'rgba8unorm', size: { width: 128, height: 128, depthOrArrayLayers: 1 }, mipLevelCount: 1, sampleCount: 1, usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST };
  const tex1 = makeMockTexture(desc);

  // Release during frame F
  assert.equal(pool.release(tex1, desc), true);
  assert.equal(pool.pendingCount, 1);
  assert.equal(pool.readyCount, 0);
  // Same-frame acquire MUST miss (zero intra-frame aliasing!)
  assert.equal(pool.acquire(desc), null);
  assert.equal(tex1.destroyed, false);

  // Duplicate release of same object must be rejected
  assert.equal(pool.release(tex1, desc), false);

  // After Present / queue.submit -> endFrame promotes pendingFence -> readyByKey
  const ef = pool.endFrame(1);
  assert.equal(ef.promoted, 1);
  assert.equal(pool.pendingCount, 0);
  assert.equal(pool.readyCount, 1);

  // Frame F+1 acquire hits!
  const recycled = pool.acquire(desc);
  assert.strictEqual(recycled, tex1);
  assert.equal(pool.readyCount, 0);
  assert.equal(pool.totalBytes, 0);
  assert.equal(pool.getStats().hits, 1);
  pool.destroy();
});

// =============================================================================
// 3. LRU byte cap, idle eviction, low-RAM profile, trimToBytes, onDeviceLost, destroy
// =============================================================================

test('#2419 TextureReusePool: LRU maxPoolBytes, maxIdleFrames, low-RAM profile, trimToBytes, onDeviceLost & destroy', () => {
  const desc256 = { dimension: '2d', format: 'rgba8unorm', size: { width: 256, height: 256, depthOrArrayLayers: 1 }, mipLevelCount: 1, sampleCount: 1, usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST }; // 256 KiB each
  const pool = new TextureReusePool({ maxPoolBytes: 512 * KiB, maxEntries: 10, maxIdleFrames: 4 });
  const t1 = makeMockTexture(desc256);
  const t2 = makeMockTexture(desc256);
  const t3 = makeMockTexture(desc256);

  assert.equal(pool.release(t1, desc256), true);
  pool.endFrame(1);
  assert.equal(pool.release(t2, desc256), true);
  pool.endFrame(2);
  assert.equal(pool.readyBytes, 512 * KiB);

  // Releasing t3 exceeds 512 KiB -> LRU oldest (t1) evicted and destroyed!
  assert.equal(pool.release(t3, desc256), true);
  assert.equal(t1.destroyed, true, 'LRU oldest texture must be destroyed on cap eviction');
  assert.equal(t2.destroyed, false);
  assert.equal(t3.destroyed, false);
  assert.equal(pool.getStats().evictionsBudget, 1);
  pool.endFrame(3);

  // Idle eviction: t2 idle since frame 2, t3 idle since frame 3. At frame 7 (7 - 2 = 5 > 4), t2 evicted; t3 kept (7 - 3 = 4 <= 4).
  const idleRes = pool.endFrame(7);
  assert.equal(idleRes.evicted, 1);
  assert.equal(t2.destroyed, true, 't2 must be idle-evicted at age > maxIdleFrames');
  assert.equal(t3.destroyed, false, 't3 must remain alive at age === maxIdleFrames');

  // trimToBytes(0) reclaims remaining ready entries
  const reclaimed = pool.trimToBytes(0);
  assert.equal(reclaimed, 256 * KiB);
  assert.equal(t3.destroyed, true);
  assert.equal(pool.totalBytes, 0);

  // Low-RAM profile scaling
  const defaultPool = new TextureReusePool();
  assert.equal(defaultPool.getStats().maxPoolBytes, DEFAULT_MAX_POOL_BYTES);
  assert.equal(defaultPool.getStats().maxEntries, DEFAULT_MAX_ENTRIES);
  assert.equal(defaultPool.getStats().maxIdleFrames, DEFAULT_MAX_IDLE_FRAMES);
  defaultPool.applyProfile('low-ram');
  assert.equal(defaultPool.getStats().maxPoolBytes, LOW_RAM_MAX_POOL_BYTES);
  assert.equal(defaultPool.getStats().maxEntries, LOW_RAM_MAX_ENTRIES);
  assert.equal(defaultPool.getStats().maxIdleFrames, LOW_RAM_MAX_IDLE_FRAMES);

  // onDeviceLost destroys BOTH ready and pending textures and resets bytes to 0
  const tReady = makeMockTexture(desc256);
  const tPending = makeMockTexture(desc256);
  defaultPool.release(tReady, desc256);
  defaultPool.endFrame(1);
  defaultPool.release(tPending, desc256);
  assert.equal(defaultPool.readyCount, 1);
  assert.equal(defaultPool.pendingCount, 1);
  defaultPool.onDeviceLost();
  assert.equal(tReady.destroyed, true);
  assert.equal(tPending.destroyed, true);
  assert.equal(defaultPool.totalBytes, 0);
  assert.equal(defaultPool.pooledCount, 0);
  assert.equal(defaultPool.getStats().deviceLostResets, 1);

  // destroy() destroys all ready + pending textures idempotently
  const t4 = makeMockTexture(desc256);
  const t5 = makeMockTexture(desc256);
  defaultPool.release(t4, desc256);
  defaultPool.endFrame(2);
  defaultPool.release(t5, desc256);
  defaultPool.destroy();
  assert.equal(t4.destroyed, true);
  assert.equal(t5.destroyed, true);
  assert.equal(defaultPool.totalBytes, 0);
  assert.equal(defaultPool.isDestroyed, true);
  pool.destroy();
});

// =============================================================================
// 4. Mandatory zero-init guard when _textureClearTracker is missing
// =============================================================================

test('#2419 TextureReusePool: refuses to pool or hand out textures when _textureClearTracker is absent', () => {
  const { device, ctx } = makeMockDeviceAndCtx();
  const proc = new WgpuCommandProcessor(device, ctx, { textureReusePoolOptions: { maxPoolBytes: 4 * MiB } });
  const desc = { dimension: '2d', format: 'rgba8unorm', size: { width: 64, height: 64, depthOrArrayLayers: 1 }, mipLevelCount: 1, sampleCount: 1, usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST };
  proc._textureClearTracker = null;
  const tex = makeMockTexture(desc);
  assert.equal(tryReleaseForProcessor(proc, 1, tex, desc), false);
  assert.equal(tryAcquireForProcessor(proc, 2, desc), null);
  proc.destroy();
});

// =============================================================================
// 5. End-to-end WgpuCommandProcessor integration (core CreateTexture + zero-init + view cache + pressure)
// =============================================================================

test('#2419 WgpuCommandProcessor end-to-end: create -> present -> destroy -> present -> recreate reuses GPUTexture with zero-init & cache purge', () => {
  const { device, ctx, createdTextures, copyBufferToTextureCalls } = makeMockDeviceAndCtx();
  const proc = new WgpuCommandProcessor(device, ctx);
  const usage = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST;

  // Frame 0: create texture 10, warm view cache, present
  proc.executeCommandBuffer(concatPackets([
    pktBeginFrame(),
    pktCreateTexture(10, 64, 64, 1, 1, TEXTURE_FORMAT.RGBA8_UNORM, usage),
    pktPresent(),
  ]));
  assert.equal(createdTextures.length, 1);
  const origTex = createdTextures[0];
  const staleView = proc._createSafeTextureView(origTex, { dimension: '2d' }, 10);
  assert.ok(staleView);
  assert.equal(proc._textureViewCache.has(origTex), true);

  // Frame 1: destroy texture 10 mid-frame; recreate same descriptor SAME FRAME must NOT alias!
  proc.executeCommandBuffer(concatPackets([
    pktBeginFrame(),
    pktDestroy(10),
    pktCreateTexture(11, 64, 64, 1, 1, TEXTURE_FORMAT.RGBA8_UNORM, usage),
    pktPresent(),
  ]));
  assert.equal(createdTextures.length, 2, 'same-frame recreate must allocate a fresh texture (no intra-frame aliasing)');
  assert.equal(origTex.destroyed, false, 'origTex must be pooled, not destroyed');
  assert.equal(proc._textureViewCache.has(origTex), false, 'stale view cache must be purged on release');
  assert.equal(proc._textureReusePool.readyCount, 1, 'Present promoted origTex from pendingFence -> readyByKey');

  // Frame 2: recreate identical descriptor -> POOL HIT! Zero new device.createTexture calls!
  // Mandatory WebGPU §12.1 zero-init: executeCommandBuffer flushes the scheduled pending zero-clear
  // via copyBufferToTexture from the zero buffer before any subsequent read/present!
  const clearsBeforeRecycle = copyBufferToTextureCalls.length;
  const scheduledBeforeRecycle = proc._textureClearTracker.getStats().clearsScheduled;
  proc.executeCommandBuffer(concatPackets([
    pktBeginFrame(),
    pktCreateTexture(12, 64, 64, 1, 1, TEXTURE_FORMAT.RGBA8_UNORM, usage),
    pktPresent(),
  ]));
  assert.equal(createdTextures.length, 2, 'device.createTexture must NOT be called a second time on pool hit');
  assert.strictEqual(proc.textures.get(12), origTex, 'recreated id 12 must reuse exact origTex');
  assert.equal(proc._textureReusePool.getStats().hits, 1);
  assert.equal(proc._textureClearTracker.getStats().clearsScheduled, scheduledBeforeRecycle + 1, 'recycled texture must schedule mandatory zero-clear in _textureClearTracker');
  assert.ok(copyBufferToTextureCalls.length > clearsBeforeRecycle, 'mandatory zero-clear copyBufferToTexture must execute for unread recycled texture');
  assert.strictEqual(copyBufferToTextureCalls[copyBufferToTextureCalls.length - 1].dst.texture, origTex);
  assert.equal(proc._textureClearTracker.hasPendingClear(12), false);

  // Frame 3: destroy id 12 -> present -> recreate id 13 + full-subresource WriteTexture ELIDES zero-clear!
  proc.executeCommandBuffer(concatPackets([pktBeginFrame(), pktDestroy(12), pktPresent()]));
  const copiesBeforeFullWrite = copyBufferToTextureCalls.length;
  const elidedBefore = proc._textureClearTracker.clearsElidedByWrite;
  const fullPixels = new Uint8Array(64 * 64 * 4);
  proc.executeCommandBuffer(concatPackets([
    pktBeginFrame(),
    pktCreateTexture(13, 64, 64, 1, 1, TEXTURE_FORMAT.RGBA8_UNORM, usage),
    pktWriteTexture(13, 64, 64, fullPixels),
    pktPresent(),
  ]));
  assert.strictEqual(proc.textures.get(13), origTex);
  assert.equal(proc._textureReusePool.getStats().hits, 2);
  assert.equal(proc._textureClearTracker.clearsElidedByWrite, elidedBefore + 1, 'full-subresource WriteTexture must elide recycled zero-clear');
  assert.equal(copyBufferToTextureCalls.length, copiesBeforeFullWrite, 'elided clear must emit zero copyBufferToTexture clear copies');

  // Verify stats, memoryPressure, and trimTransientMemory integration
  proc.executeCommandBuffer(concatPackets([pktBeginFrame(), pktDestroy(13), pktPresent()]));
  const auxStats = auxTrimmer.getAuxPoolStats(proc);
  assert.equal(auxStats.textureReusePoolBytes, 64 * 64 * 4);
  assert.equal(proc.getGpuMemoryStats().auxPoolBytes, 64 * 64 * 4);
  assert.equal(proc.getStats().textureReusePool.pooledCount, 1);

  const mpRes = proc.applyMemoryPressure('critical');
  assert.equal(mpRes.trimmed, true);
  assert.equal(origTex.destroyed, true, 'critical memoryPressure must destroy pooled textures');
  assert.equal(proc._textureReusePool.totalBytes, 0);

  // Verify processor.destroy() destroys all remaining textures cleanly
  proc.destroy();
  for (const t of createdTextures) assert.equal(t.destroyed, true);
});

// =============================================================================
// 6. TexturePackets + ResourceRegistry integration + opt-out flags
// =============================================================================

test('#2419 TexturePackets + ResourceRegistry detach: CreateTexture2 reuses pooled texture with zero-init and exact VRAM accounting', () => {
  const { device, ctx, createdTextures, copyBufferToTextureCalls } = makeMockDeviceAndCtx();
  const registry = new GpuResourceRegistry({ device, framesInFlight: 2 });
  const proc = new WgpuCommandProcessor(device, ctx, { resourceRegistry: registry });
  installTexturePackets(proc);
  const usage = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST;

  // Frame 0: CreateTexture2 id=20 (rgba8unorm = v2 format code 22)
  proc.executeCommandBuffer(concatPackets([
    pktBeginFrame(),
    pktCreateTexture2(20, 32, 32, 1, 1, 1, usage, TEXTURE_DIMENSION.DIM_2D, 22),
    pktPresent(),
  ]));
  assert.equal(createdTextures.length, 1);
  const t20 = createdTextures[0];

  // Frame 1: Destroy id=20 -> detached from ResourceRegistry (NOT destroyed on collect!) -> Present promotes
  proc.executeCommandBuffer(concatPackets([pktBeginFrame(), pktDestroy(20), pktPresent()]));
  registry.collect(true);
  assert.equal(t20.destroyed, false, 'ResourceRegistry.collect must NOT destroy detached pooled texture');
  assert.equal(registry.getStats().activeBytes, 0, 'ResourceRegistry activeBytes must drop to 0 after detach');
  assert.equal(proc._textureReusePool.readyCount, 1);

  // Frame 2: CreateTexture2 id=21 with identical descriptor -> pool HIT & mandatory zero-clear survives reconcileTrackedTextureAfterExternalCreate!
  const clearsBefore = copyBufferToTextureCalls.length;
  proc.executeCommandBuffer(concatPackets([
    pktBeginFrame(),
    pktCreateTexture2(21, 32, 32, 1, 1, 1, usage, TEXTURE_DIMENSION.DIM_2D, 22),
    pktPresent(),
  ]));
  assert.equal(createdTextures.length, 1, 'CreateTexture2 must reuse pooled texture');
  assert.strictEqual(proc.textures.get(21), t20);
  assert.ok(copyBufferToTextureCalls.length > clearsBefore, 'reconcileTrackedTextureAfterExternalCreate must preserve & flush recycled zero-clear');
  assert.strictEqual(copyBufferToTextureCalls[copyBufferToTextureCalls.length - 1].dst.texture, t20);
  proc.destroy();
  assert.equal(t20.destroyed, true);

  // Opt-out via disableTextureReusePool: true
  const env2 = makeMockDeviceAndCtx();
  const procOff = new WgpuCommandProcessor(env2.device, env2.ctx, { disableTextureReusePool: true });
  procOff.executeCommandBuffer(concatPackets([pktBeginFrame(), pktCreateTexture(1, 32, 32, 1, 1, TEXTURE_FORMAT.RGBA8_UNORM, usage), pktPresent()]));
  procOff.executeCommandBuffer(concatPackets([pktBeginFrame(), pktDestroy(1), pktPresent()]));
  assert.equal(procOff._textureReusePool, null);
  procOff.destroy();
});

// =============================================================================
// 7. Classic Web Worker VM importScripts double-load idempotency & zero leaks
// =============================================================================

test('#2419 texture_reuse_pool.js: classic Web Worker VM importScripts double-load idempotent with zero leaks and exact CJS parity', () => {
  const src = readFileSync(path.join(WORKERS_DIR, 'texture_reuse_pool.js'), 'utf8');
  assert.ok(!/^\s*import\s+/m.test(src), 'must not contain ES module import syntax');
  assert.ok(!/^\s*export\s+/m.test(src), 'must not contain ES module export syntax');

  const sandbox = { console, Map, Set, WeakMap, WeakSet, Uint8Array, Object, Math, Number, Array };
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
  ctx.importScripts('./texture_reuse_pool.js');
  const firstRef = ctx.PlayGta6TextureReusePool;
  ctx.importScripts('./texture_reuse_pool.js');
  assert.strictEqual(ctx.PlayGta6TextureReusePool, firstRef, 'double importScripts must preserve === identity');
  assert.equal(Object.isFrozen(firstRef), true);
  assert.deepEqual(Object.keys(ctx).filter((k) => !keysBefore.has(k)), ['PlayGta6TextureReusePool']);
  assert.deepEqual(Object.keys(firstRef).sort(), Object.keys(reuseMod).sort());
});
