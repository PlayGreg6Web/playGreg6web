import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { Worker } from 'node:worker_threads';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');

const rtPoolMod = require('../web/workers/rt_pool.js');
const registryMod = require('../web/workers/resource_registry.js');
const gpuRingMod = require('../web/workers/gpu_ring.js');
const httpfsMod = require('../web/workers/httpfs_mailbox.js');

const {
  RenderTargetPool,
  DEFAULT_MAX_POOL_TEXTURES,
  TEXTURE_USAGE,
} = rtPoolMod;

const {
  GpuResourceRegistry,
  RESOURCE_KIND,
  GPU_BUFFER_USAGE,
  GPU_TEXTURE_USAGE,
  VRAM_PRESSURE_TIER,
  DEFAULT_MAX_TEXTURE_GENERATION_HISTORY,
} = registryMod;

const {
  GpuRingBuffer,
  HEADER_INDEX,
  RING_FLAG_SHUTDOWN,
} = gpuRingMod;

const {
  HttpfsStatus,
  HttpfsOp,
  HttpfsOffsets,
  HttpfsLruChunkCache,
  HttpfsMailboxHost,
  HttpfsMailboxClient,
  HttpfsMailboxSyncPoolClient,
  HttpfsMailboxPoolHost,
  HttpfsMailboxPoolClient,
  createHttpfsMailboxBuffer,
  createHttpfsMailboxPool,
} = httpfsMod;

function createMockGpuDevice(options = {}) {
  let nextTexId = 1;
  let nextViewId = 1;
  let nextBufId = 1;
  const createdTextures = [];
  const createdBuffers = [];
  const writes = [];
  const failCreateViewOn = options.failCreateViewOn || null;

  const device = {
    features: options.features || new Set(['texture-compression-bc']),
    limits: {
      maxTextureDimension1D: 8192,
      maxTextureDimension2D: 8192,
      maxTextureDimension3D: 2048,
      maxTextureArrayLayers: 256,
    },
    queue: {
      writeBuffer(buffer, offset, data) {
        writes.push({ buffer, offset, byteLength: data.byteLength });
      },
    },
    createTexture(desc) {
      const id = nextTexId++;
      const tex = {
        mockId: id,
        label: desc.label || `tex-${id}`,
        width: desc.size.width,
        height: desc.size.height,
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        destroyCount: 0,
        viewCreateCount: 0,
        createView(viewDesc) {
          if (failCreateViewOn && failCreateViewOn(id, viewDesc)) {
            throw new Error(`createView failed for tex-${id}`);
          }
          this.viewCreateCount += 1;
          return {
            mockViewId: nextViewId++,
            textureMockId: id,
            viewDesc: viewDesc ? { ...viewDesc } : null,
          };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createBuffer(desc) {
      const id = nextBufId++;
      const buf = {
        mockId: id,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroyCount: 0,
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
  };

  return { device, createdTextures, createdBuffers, writes };
}

// ---------------------------------------------------------------------------
// 1. RenderTargetPool (rt_pool.js) hardening tests
// ---------------------------------------------------------------------------

test('rt_pool: maxPoolTextures + setMaxPoolTextures bound pooled textures via LRU across resolution/pass churn', () => {
  const { device, createdTextures } = createMockGpuDevice();
  const pool = new RenderTargetPool({
    device,
    maxPoolBytes: 512 * 1024 * 1024, // large VRAM cap so texture count cap drives eviction
    maxPoolTextures: 4,
    idleFrameTtl: 100,
  });

  assert.equal(DEFAULT_MAX_POOL_TEXTURES, 256);
  assert.equal(pool.maxPoolTextures, 4);

  // Churn 12 tiny transient shadow/bloom targets of varying dimensions (resolution scaling).
  for (let i = 0; i < 12; i += 1) {
    const h = pool.acquire({
      width: 16 + i * 4,
      height: 16 + i * 4,
      format: 'rgba16float',
      usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING,
    });
    pool.release(h);
  }

  let stats = pool.getStats();
  assert.equal(stats.totalTargets, 4, 'total pooled textures must stay bounded by maxPoolTextures');
  assert.equal(stats.idleTargets, 4);
  assert.equal(stats.maxPoolTextures, 4);
  assert.equal(stats.budgetEvictions, 8);
  assert.equal(createdTextures.length, 12);
  // First 8 textures must be LRU-evicted & destroyed once; last 4 remain resident.
  for (let i = 0; i < 8; i += 1) {
    assert.equal(createdTextures[i].destroyed, true);
    assert.equal(createdTextures[i].destroyCount, 1);
  }
  for (let i = 8; i < 12; i += 1) {
    assert.equal(createdTextures[i].destroyed, false);
  }

  // Runtime shrink via setMaxPoolTextures never destroys active targets, only idle ones.
  const active = pool.acquire({ width: 16 + 11 * 4, height: 16 + 11 * 4, format: 'rgba16float' });
  const shrink = pool.setMaxPoolTextures(2);
  assert.equal(shrink.evictedCount, 2);
  assert.equal(pool.getStats().activeTargets, 1);
  assert.equal(pool.getStats().idleTargets, 1);
  assert.equal(active.destroyed, false);
  assert.throws(() => pool.setMaxPoolTextures(0), RangeError);

  pool.release(active);
  pool.destroy();
});

test('rt_pool: onDeviceLost() and destroy() are idempotent with zero double-destroy and support recovery', () => {
  const mock1 = createMockGpuDevice();
  const mock2 = createMockGpuDevice();
  const pool = new RenderTargetPool({ device: mock1.device, maxPoolTextures: 16 });

  const gbuf0 = pool.acquire({
    width: 1280,
    height: 720,
    format: 'rgba8unorm',
    includeSrgbSibling: true,
  });
  const depth = pool.acquire({ width: 1280, height: 720, format: 'depth24plus-stencil8' });
  const shadow = pool.acquire({
    width: 512,
    height: 512,
    depthOrArrayLayers: 4,
    format: 'depth32float',
  });

  // Populate cached views (sRGB sibling, depth-only, stencil-only, cascade slice).
  const srgbView = gbuf0.getSrgbView();
  const depthView = depth.getDepthView();
  const stencilView = depth.getStencilView();
  const slice0 = shadow.getSliceView(0, 0, '2d');
  assert.ok(srgbView && depthView && stencilView && slice0);
  // Steady-state cached view hits must not invoke createView() again.
  assert.equal(gbuf0.getSrgbView(), srgbView);
  assert.equal(depth.getDepthView(), depthView);
  assert.equal(shadow.getSliceView(0, 0, '2d'), slice0);

  pool.release(shadow); // 2 active, 1 idle

  // Simulate device.lost twice -> idempotent, destroys all active + idle textures exactly once.
  const lost1 = pool.onDeviceLost();
  assert.equal(lost1, 3);
  assert.equal(pool.getStats().activeTargets, 0);
  assert.equal(pool.getStats().idleTargets, 0);
  assert.equal(pool.getStats().viewsCached, 0);
  assert.equal(pool.getStats().deviceLostCount, 1);
  assert.equal(gbuf0.view, null);
  assert.equal(gbuf0.destroyed, true);
  assert.equal(gbuf0.stale, true);
  assert.equal(gbuf0.getView(), null);
  assert.equal(depth.getDepthView(), null);

  const lost2 = pool.onDeviceLost();
  assert.equal(lost2, 0);
  assert.equal(pool.getStats().deviceLostCount, 2);

  for (const tex of mock1.createdTextures) {
    assert.equal(tex.destroyed, true);
    assert.equal(tex.destroyCount, 1);
  }

  // Rebind to recovered GPUDevice via onDeviceLost({ device: mock2.device }).
  const recovered = pool.onDeviceLost({ device: mock2.device });
  assert.equal(recovered, 0);
  const postRecovery = pool.acquire({ width: 1280, height: 720, format: 'rgba16float' });
  assert.equal(mock2.createdTextures.length, 1);
  assert.equal(postRecovery.destroyed, false);
  assert.equal(postRecovery.stale, false);

  // Stale lease check: release and re-acquire into pass B; pass A handle becomes stale.
  pool.release(postRecovery);
  const passB = pool.acquire({ width: 1280, height: 720, format: 'rgba16float' });
  assert.equal(passB.reused, true);
  assert.equal(postRecovery.stale, true);
  assert.equal(postRecovery.getView(), null);
  assert.equal(pool.release(postRecovery), false, 'stale handle release must not steal pass B lease');
  assert.equal(passB.stale, false);
  assert.ok(passB.getView() !== null);

  // Final destroy() + post-destroy onDeviceLost() are safe no-ops with zero double-destroy.
  pool.destroy();
  assert.equal(pool.onDeviceLost(), 0);
  pool.destroy();
  assert.equal(mock2.createdTextures[0].destroyCount, 1);
});

test('rt_pool: fast packed-key bucket path handles steady-state 3D GBuffer/shadow/post-FX reuse and fallback keys', () => {
  const { device, createdTextures } = createMockGpuDevice();
  const pool = new RenderTargetPool({ device, maxPoolBytes: 256 * 1024 * 1024, maxPoolTextures: 32 });

  const gbufDescs = [
    { width: 1920, height: 1080, format: 'rgba8unorm', includeSrgbSibling: true },
    { width: 1920, height: 1080, format: 'rgba16float' },
    { width: 1920, height: 1080, format: 'rg11b10ufloat' },
    { width: 1920, height: 1080, format: 'depth32float' },
    { width: 2048, height: 2048, depthOrArrayLayers: 4, format: 'depth32float' },
  ];

  // Frame 0 allocates; Frames 1..10 hit 100% via zero-string-alloc packed fast buckets.
  for (let frame = 0; frame < 10; frame += 1) {
    const acquired = gbufDescs.map((d) => pool.acquire(d));
    for (const h of acquired) {
      pool.release(h);
    }
    pool.endFrame();
  }
  assert.equal(createdTextures.length, gbufDescs.length);
  assert.equal(pool.getStats().hits, 9 * gbufDescs.length);
  assert.equal(pool.getStats().misses, gbufDescs.length);

  // Fallback path (usage > 31 or non-packed field) still pools cleanly.
  const fallbackDesc = {
    width: 128,
    height: 128,
    format: 'rgba8unorm',
    usage: 0x3f,
  };
  const fb1 = pool.acquire(fallbackDesc);
  pool.release(fb1);
  const fb2 = pool.acquire(fallbackDesc);
  assert.equal(fb2.reused, true);
  assert.equal(fb2.id, fb1.id);
  pool.destroy();
});

// ---------------------------------------------------------------------------
// 2. GpuResourceRegistry (resource_registry.js) hardening tests
// ---------------------------------------------------------------------------

test('resource_registry: bounded texture generation history prevents unbounded growth while keeping monotonic generations', () => {
  const { device } = createMockGpuDevice();
  assert.equal(DEFAULT_MAX_TEXTURE_GENERATION_HISTORY, 16384);

  const reg = new GpuResourceRegistry({
    device,
    framesInFlight: 1,
    maxTextureGenerationHistory: 8,
    maxStaleHandleHistory: 8,
  });

  // Create handle 1, cache a view, then retire it.
  reg.createTexture(1, {
    width: 64,
    height: 64,
    format: 'rgba8unorm',
    usage: GPU_TEXTURE_USAGE.TEXTURE_BINDING,
  });
  const staleView1 = reg.getTextureView(1);
  assert.equal(reg.isTextureViewValid(staleView1), true);
  const gen1Before = reg.getTextureGeneration(1);
  assert.equal(gen1Before, 1);
  assert.equal(reg.delete(RESOURCE_KIND.TEXTURE, 1), true); // O(1) delete alias

  // Churn 100 distinct texture handles so handle 1 is evicted from inactive generation history.
  for (let h = 2; h <= 101; h += 1) {
    reg.createTexture(h, {
      width: 32,
      height: 32,
      format: 'rgba8unorm',
      usage: GPU_TEXTURE_USAGE.TEXTURE_BINDING,
    });
    reg.retire(RESOURCE_KIND.TEXTURE, h);
  }
  reg.beginFrame(2);

  assert.ok(
    reg.getStats().textureGenerationHistorySize <= 8,
    `inactive generation history must be <= 8, got ${reg.getStats().textureGenerationHistorySize}`
  );

  // Re-create handle 1 after eviction: generation MUST strictly exceed previous gen1Before!
  reg.createTexture(1, {
    width: 64,
    height: 64,
    format: 'rgba8unorm',
    usage: GPU_TEXTURE_USAGE.TEXTURE_BINDING,
  });
  assert.ok(reg.getTextureGeneration(1) > gen1Before);
  assert.equal(reg.isTextureViewValid(staleView1), false);
  assert.equal(reg.isTextureGenerationCurrent(1, gen1Before), false);

  reg.destroy();
});

test('resource_registry: guards destroyed direct buffers in writeBuffer, createView failures, re-entrant collect(), and idempotent onDeviceLost()/destroy()', () => {
  const { device, createdBuffers, createdTextures, writes } = createMockGpuDevice({
    failCreateViewOn: (id) => id === 2,
  });

  let cacheClears = 0;
  const mockBindGroupCache = {
    invalidateResource() {},
    clear() {
      cacheClears += 1;
    },
  };

  const reg = new GpuResourceRegistry({
    device,
    framesInFlight: 1,
    softBudgetBytes: 128,
    bindGroupCache: mockBindGroupCache,
  });

  // 1. writeBuffer rejects externally destroyed direct GPUBuffer without calling queue.writeBuffer.
  const buf = reg.createBuffer(10, { size: 64, usage: GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.UNIFORM });
  assert.equal(reg.writeBuffer(buf, 0, new Uint8Array(16)), true);
  assert.equal(writes.length, 1);
  buf.destroy();
  assert.equal(reg.writeBuffer(buf, 0, new Uint8Array(16)), false);
  assert.equal(writes.length, 1, 'must not issue queue.writeBuffer on destroyed buffer');

  // 2. createTexture cleans up texture if texture.createView() throws (no orphaned live texture).
  reg.createTexture(20, { width: 8, height: 8, format: 'rgba8unorm', usage: GPU_TEXTURE_USAGE.TEXTURE_BINDING });
  assert.throws(
    () =>
      reg.createTexture(21, {
        width: 8,
        height: 8,
        format: 'rgba8unorm',
        usage: GPU_TEXTURE_USAGE.TEXTURE_BINDING,
      }),
    /createView failed/
  );
  assert.equal(reg.has(RESOURCE_KIND.TEXTURE, 21), false);
  assert.equal(createdTextures[1].destroyed, true);
  assert.equal(createdTextures[1].destroyCount, 1);

  // 3. Re-entrancy safety during collect(): a destroy() hook retiring another resource must not be dropped.
  const bSecondary = { destroyCount: 0, destroy() { this.destroyCount += 1; } };
  const bPrimary = {
    destroyCount: 0,
    destroy() {
      this.destroyCount += 1;
      reg.retire(RESOURCE_KIND.BUFFER, 31);
    },
  };
  reg.register(RESOURCE_KIND.BUFFER, 30, bPrimary, { byteSize: 32 });
  reg.register(RESOURCE_KIND.BUFFER, 31, bSecondary, { byteSize: 32 });
  reg.retire(RESOURCE_KIND.BUFFER, 30);
  reg.beginFrame(2); // collects bPrimary, which re-entrantly retires bSecondary at frame 2
  assert.equal(bPrimary.destroyCount, 1);
  assert.equal(bSecondary.destroyCount, 0);
  assert.equal(reg.getStats().pendingRetireCount, 1, 're-entrantly retired entry must not be dropped');
  assert.equal(reg.getStats().pendingRetireBytes, 32);
  reg.beginFrame(3);
  assert.equal(bSecondary.destroyCount, 1);
  assert.equal(reg.getStats().pendingRetireCount, 0);

  // 4. endFrame(fencePromise) with zero retirements is a clean zero-pending no-op.
  const emptyEnd = reg.endFrame(Promise.resolve());
  assert.equal(emptyEnd.sealedCount, 0);
  assert.equal(emptyEnd.pendingCount, 0);

  // 5. Push into HARD pressure, then call onDeviceLost(), clear(), and 0-arg destroy() idempotently.
  reg.createBuffer(40, { size: 256, usage: GPU_BUFFER_USAGE.STORAGE });
  assert.equal(reg.getVramPressure().tier, VRAM_PRESSURE_TIER.HARD);

  const lost1 = reg.onDeviceLost();
  assert.ok(lost1.destroyedCount >= 2);
  assert.equal(lost1.deviceLostCount, 1);
  assert.equal(reg.device, null);
  assert.equal(reg.getVramPressure().tier, VRAM_PRESSURE_TIER.NORMAL);
  assert.equal(cacheClears, 1);

  // Second onDeviceLost, clear(), and 0-arg destroy() are idempotent with zero double-destroys.
  const lost2 = reg.onDeviceLost();
  assert.equal(lost2.destroyedCount, 0);
  assert.equal(lost2.freedBytes, 0);
  const cleared = reg.clear();
  assert.equal(cleared.destroyedCount, 0);
  const destroyed = reg.destroy();
  assert.equal(destroyed.destroyedCount, 0);

  for (const b of createdBuffers) {
    assert.equal(b.destroyCount, 1);
  }
  for (const t of createdTextures) {
    assert.equal(t.destroyCount, 1);
  }
});

// ---------------------------------------------------------------------------
// 3. GpuRingBuffer (gpu_ring.js) hardening tests
// ---------------------------------------------------------------------------

test('gpu_ring: shutdown()/abort()/onDeviceLost() wakes async & cross-thread waits without deadlock and blocks further writes', async () => {
  assert.equal(RING_FLAG_SHUTDOWN, 1);
  const ring = GpuRingBuffer.create(256);
  assert.equal(ring.isShutdown, false);

  // Start async consumer wait with long timeout; shutdown() must wake it immediately with 'shutdown'.
  const consumerWait = ring.waitForDataAsync(30000);
  ring.shutdown();
  assert.equal(await consumerWait, 'shutdown');
  assert.equal(ring.isShutdown, true);
  assert.equal(ring.getStats().shutdown, true);

  // Post-shutdown writes are cleanly rejected without modifying WRITE_POS.
  assert.equal(ring.writeBytes(new Uint8Array(16)), false);
  assert.equal(ring.writePacket(1, 0, new Uint8Array(8)), false);
  assert.equal(ring.writePos, 0);
  assert.equal(ring.waitForData(5000), 'shutdown');
  assert.equal(await ring.waitForSpaceAsync(16, 5000), 'shutdown');

  // reset() clears shutdown flag so ring can be reused after device recovery.
  ring.reset();
  assert.equal(ring.isShutdown, false);
  assert.equal(ring.writePacket(7, 0, new Uint8Array([1, 2, 3, 4])), true);

  // Fill the ring, start async producer waitForSpaceAsync(64, 30000), then onDeviceLost().
  const filler = new Uint8Array(256 - 12);
  assert.equal(ring.writeBytes(filler), true);
  const producerWait = ring.waitForSpaceAsync(64, 30000);
  ring.onDeviceLost();
  assert.equal(await producerWait, 'shutdown');

  // Cross-thread worker_threads verification: blocked sync Atomics.wait wakes immediately on shutdown().
  ring.reset();
  const workerScript = `
    const { parentPort, workerData } = require('node:worker_threads');
    const { GpuRingBuffer } = require(${JSON.stringify(path.join(REPO_ROOT, 'web/workers/gpu_ring.js'))});
    const r = GpuRingBuffer.attach(workerData.sab);
    parentPort.postMessage('ready');
    const status = r.waitForData(30000);
    parentPort.postMessage(status);
  `;
  const worker = new Worker(workerScript, { eval: true, workerData: { sab: ring.sab } });
  const resultPromise = new Promise((resolve, reject) => {
    worker.on('message', (msg) => {
      if (msg === 'ready') {
        setTimeout(() => ring.abort(), 15);
      } else {
        resolve(msg);
      }
    });
    worker.on('error', reject);
  });
  assert.equal(await resultPromise, 'shutdown');
  await worker.terminate();
  ring.destroy();
});

test('gpu_ring: callback reset()/destroy() safety, framed:false stopAtWrap, and throw-safe corrupt header counting', () => {
  const ring = GpuRingBuffer.create(64);

  // 1. framed:false + stopAtWrap:true must not wrap across the end of the ring.
  assert.equal(ring.writeBytes(new Uint8Array(48)), true);
  assert.equal(ring.drainTo(() => {}), 48); // readPos=48, writePos=48
  const wrapPayload = new Uint8Array(32);
  for (let i = 0; i < 32; i += 1) wrapPayload[i] = i + 1;
  assert.equal(ring.writeBytes(wrapPayload), true); // spans [48..64) + [0..16)

  const seen = [];
  const res1 = ring.drainBatchZeroAlloc(
    (view, off, len, span) => {
      assert.equal(span.wrapped, false);
      assert.equal(span.zeroCopy, true);
      seen.push(...view.subarray(off, off + len));
    },
    { framed: false, stopAtWrap: true, directView: true }
  );
  assert.equal(res1.bytes, 16);
  assert.equal(res1.remainingBytes, 16);

  const res2 = ring.drainBatchZeroAlloc(
    (view, off, len, span) => {
      assert.equal(span.wrapped, false);
      seen.push(...view.subarray(off, off + len));
    },
    { framed: false, stopAtWrap: true, directView: true }
  );
  assert.equal(res2.bytes, 16);
  assert.deepEqual(seen, Array.from(wrapPayload));

  // 2. Throwing handler in drainBatchZeroAlloc must NOT double-count trailing corrupt header.
  ring.reset();
  assert.equal(ring.writePacket(1, 0, new Uint8Array([9, 8, 7, 6])), true); // 12 bytes valid
  const corrupt = new Uint8Array(8);
  new DataView(corrupt.buffer).setUint32(4, 0xffffffff, true); // invalid oversized payload length
  assert.equal(ring.writeBytes(corrupt), true);

  assert.throws(
    () =>
      ring.drainBatchZeroAlloc(() => {
        throw new Error('transient consumer failure');
      }),
    /transient consumer failure/
  );
  assert.equal(ring.corruptHeaders, 0, 'corruptHeaders must not increment when handler throws');
  assert.equal(ring.droppedPackets, 0, 'droppedPackets must not increment when handler throws');

  // Retry succeeds and counts the corrupt trailing header strictly once.
  const okRes = ring.drainBatchZeroAlloc((_v, _o, len, span) => {
    assert.equal(span.packets, 1);
    assert.equal(len, 12);
  });
  assert.equal(okRes.packets, 1);
  assert.equal(okRes.remainingBytes, 0);
  assert.equal(ring.corruptHeaders, 1);
  assert.equal(ring.droppedPackets, 1);

  // 3. Calling ring.reset() inside drainTo/drainBatch/drainInto must not corrupt READ_POS.
  ring.reset();
  assert.equal(ring.writePacket(2, 0, new Uint8Array([1, 2, 3, 4])), true);
  ring.drainBatch(() => {
    ring.reset();
  });
  assert.equal(ring.readPos, 0);
  assert.equal(ring.writePos, 0);
  assert.equal(ring.availableBytes(), 0);

  ring.destroy();
});

// ---------------------------------------------------------------------------
// 4. HttpfsMailbox (httpfs_mailbox.js) hardening tests
// ---------------------------------------------------------------------------

test('httpfs_mailbox: completeResponse never clobbers Shutdown; invalid handles/offsets are rejected cleanly', async () => {
  const sab = createHttpfsMailboxBuffer(4096);
  let resolveFetch = null;
  const host = new HttpfsMailboxHost(sab, {
    open: () => 5,
    read: () =>
      new Promise((resolve) => {
        resolveFetch = resolve;
      }),
    close: () => true,
  });
  const client = new HttpfsMailboxClient(sab, { timeoutMs: 500 });

  // Open handle 5 synchronously via direct processOnce.
  const openPromise = client.openAsync('game/world.rpf');
  await host.processOnce();
  assert.equal(await openPromise, 5);

  // Invalid non-integer / NaN / negative handles must NEVER coerce via | 0 to handle 0.
  const dst = new Uint8Array(16);
  assert.equal(client.read(NaN, 0, dst), -1);
  assert.equal(client.read(Infinity, 0, dst), -1);
  assert.equal(client.read(null, 0, dst), -1);
  assert.equal(client.read('0', 0, dst), -1);
  assert.equal(client.read(-1, 0, dst), -1);
  assert.equal(client.read(0x80000000, 0, dst), -1);
  assert.equal(client.close(NaN), false);
  assert.equal(await client.readAsync(NaN, 0, dst), -1);
  assert.equal(await client.closeAsync(NaN), false);

  // Start an async read, dispatch it on host, then trigger host.stop()/shutdown() before fetch resolves.
  const readPromise = client.readAsync(5, 0, dst, 16);
  const dispatchPromise = host.processOnce();
  assert.ok(typeof resolveFetch === 'function');

  host.shutdown();
  assert.equal(await readPromise, -1);

  // Now resolve the late in-flight fetch; completeResponse MUST NOT overwrite HttpfsStatus.Shutdown!
  resolveFetch(new Uint8Array(16).fill(0xab));
  await dispatchPromise;

  const statusView = new Int32Array(sab, 0, 1);
  assert.equal(Atomics.load(statusView, 0), HttpfsStatus.Shutdown);

  await host.destroy();
  await host.destroy(); // idempotent
  client.destroy();
  client.destroy(); // idempotent
  assert.equal(client.open('game/world.rpf'), -1, 'destroyed client must refuse operations');
  assert.equal(client.stat('game/world.rpf'), -1);
});

test('httpfs_mailbox: guards offset+length overflow, fallback waitAsync deadline, and cache retry abort on destroy', async () => {
  // 1. Malformed offset + reqLen > Number.MAX_SAFE_INTEGER returns -22 (EINVAL) cleanly.
  const sab = createHttpfsMailboxBuffer(4096);
  const host = new HttpfsMailboxHost(sab, {
    open: () => 1,
    read: () => new Uint8Array(16),
    close: () => true,
  });
  const header = new DataView(sab, 0, 40);
  const statusView = new Int32Array(sab, 0, 1);
  header.setUint32(HttpfsOffsets.OP, HttpfsOp.Read, true);
  header.setInt32(HttpfsOffsets.HANDLE, 1, true);
  header.setBigUint64(HttpfsOffsets.OFFSET, BigInt(Number.MAX_SAFE_INTEGER), true);
  header.setBigUint64(HttpfsOffsets.LENGTH, 64n, true);
  Atomics.store(statusView, 0, HttpfsStatus.RequestReady);

  await host.processOnce();
  assert.equal(Atomics.load(statusView, 0), HttpfsStatus.Error);
  assert.equal(header.getBigInt64(HttpfsOffsets.RESULT, true), -22n);
  await host.destroy();

  // 2. Fallback async wait without Atomics.waitAsync obeys timeoutMs deadline instead of deadlocking.
  const sab2 = createHttpfsMailboxBuffer(4096);
  const client2 = new HttpfsMailboxClient(sab2, { timeoutMs: 25 });
  const origWaitAsync = Atomics.waitAsync;
  try {
    Atomics.waitAsync = undefined;
    const t0 = Date.now();
    const res = await client2.statAsync('game/silent.rpf');
    const elapsed = Date.now() - t0;
    assert.equal(res, -110);
    assert.ok(elapsed < 2000, `fallback waitAsync must time out promptly, took ${elapsed}ms`);
  } finally {
    Atomics.waitAsync = origWaitAsync;
    client2.destroy();
  }

  // 3. HttpfsLruChunkCache.destroy() aborts retry backoff cleanly without post-destroy fetches.
  let fetchCalls = 0;
  const cache = new HttpfsLruChunkCache({
    cacheMaxBytes: 1024 * 1024,
    chunkSize: 4096,
    maxRetries: 5,
    retryBackoffMs: 50,
    fetchImpl: async () => {
      fetchCalls += 1;
      const err = new Error('transient 503');
      err.status = 503;
      throw err;
    },
  });
  const readErrPromise = cache.read('/game/test.rpf', 0, 64);
  setTimeout(() => cache.destroy(), 15);
  await assert.rejects(readErrPromise);
  assert.equal(fetchCalls, 1, 'destroy() must abort subsequent retry attempts');
});

test('httpfs_mailbox: pool client/host shutdown() wakes contended sync/async lanes cleanly', async () => {
  const sabs = createHttpfsMailboxPool(2, 4096);
  const poolHost = new HttpfsMailboxPoolHost(sabs, {
    open: () => 1,
    read: () => new Uint8Array(64),
    close: () => true,
  });
  const syncPool = new HttpfsMailboxSyncPoolClient(sabs, { timeoutMs: 5000 });
  const asyncPool = new HttpfsMailboxPoolClient(sabs, { timeoutMs: 5000 });

  assert.equal(syncPool.read(NaN, 0, new Uint8Array(8)), -1);
  assert.equal(syncPool.close(Infinity), false);

  syncPool.shutdown();
  for (const sab of sabs) {
    assert.equal(Atomics.load(new Int32Array(sab, 0, 1), 0), HttpfsStatus.Shutdown);
  }
  assert.equal(await syncPool.openAsync('game/a.rpf'), -1);

  syncPool.destroy();
  asyncPool.abort();
  await poolHost.onDeviceLost();
  await poolHost.destroy();
  assert.equal(poolHost.pollOnce(), 0);
});

// ---------------------------------------------------------------------------
// 5. Dual Browser Worker (classic importScripts VM) + Node CJS parity
// ---------------------------------------------------------------------------

test('classic Web Worker VM loads all 4 hardened modules cleanly (including double importScripts) with zero leaks', () => {
  const files = [
    'web/workers/httpfs_mailbox.js',
    'web/workers/gpu_ring.js',
    'web/workers/resource_registry.js',
    'web/workers/rt_pool.js',
  ];

  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    TextEncoder,
    TextDecoder,
    URL,
    SharedArrayBuffer,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Int32Array,
    Uint32Array,
    Atomics,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Math,
    Number,
    BigInt,
    Object,
    Array,
    String,
    Boolean,
    Symbol,
    Error,
    TypeError,
    RangeError,
    performance,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);

  for (let pass = 0; pass < 2; pass += 1) {
    for (const rel of files) {
      const code = fs.readFileSync(path.join(REPO_ROOT, rel), 'utf8');
      vm.runInContext(code, ctx, { filename: rel });
    }
  }

  assert.equal(typeof sandbox.PlayGta6HttpfsMailbox.HttpfsMailboxHost, 'function');
  assert.equal(typeof sandbox.PlayGta6GpuRing.GpuRingBuffer, 'function');
  assert.equal(sandbox.PlayGta6GpuRing.RING_FLAG_SHUTDOWN, 1);
  assert.equal(typeof sandbox.PlayGta6ResourceRegistry.GpuResourceRegistry, 'function');
  assert.equal(sandbox.PlayGta6ResourceRegistry.DEFAULT_MAX_TEXTURE_GENERATION_HISTORY, 16384);
  assert.equal(typeof sandbox.PlayGta6RenderTargetPool.RenderTargetPool, 'function');
  assert.equal(sandbox.PlayGta6RenderTargetPool.DEFAULT_MAX_POOL_TEXTURES, 256);
});
