import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const workersDir = path.join(repoRoot, 'web/workers');
const require = createRequire(import.meta.url);

const registryMod = require('../web/workers/resource_registry.js');
const codecMod = require('../web/workers/resource_table_codec.js');
const lruMod = require('../web/workers/resource_table_lru.js');
const stagingPoolMod = require('../web/workers/wgpu_staging_pool.js');
const replayShadowsMod = require('../web/workers/wgpu_replay_shadows.js');
const memoryPressureMod = require('../web/workers/memory_pressure.js');
const perfProfileMod = require('../web/workers/perf_profile.js');

const TARGET_MODULES = [
  { file: 'resource_registry.js', globalKey: 'PlayGta6ResourceRegistry', mod: registryMod },
  { file: 'resource_table_codec.js', globalKey: 'PlayGta6ResourceTableCodec', mod: codecMod },
  { file: 'resource_table_lru.js', globalKey: 'PlayGta6ResourceTableLru', mod: lruMod },
  { file: 'wgpu_staging_pool.js', globalKey: 'PlayGta6WgpuStagingPool', mod: stagingPoolMod },
  { file: 'wgpu_replay_shadows.js', globalKey: 'PlayGta6WgpuReplayShadows', mod: replayShadowsMod },
  { file: 'memory_pressure.js', globalKey: 'PlayGta6MemoryPressure', mod: memoryPressureMod },
  { file: 'perf_profile.js', globalKey: 'PlayGta6PerfProfile', mod: perfProfileMod },
];

function createClassicWorkerVm() {
  const imported = [];
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Date,
    Float32Array,
    Float64Array,
    Uint32Array,
    Uint16Array,
    Uint8Array,
    Int32Array,
    BigUint64Array,
    ArrayBuffer,
    DataView,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Symbol,
    URLSearchParams,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    RegExp,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const fullPath = path.resolve(workersDir, rel);
      const src = fs.readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };
  return { ctx, imported };
}

function createMockDevice({ supportsBc = true } = {}) {
  let nextId = 1;
  const createdBuffers = [];
  const destroyedBuffers = [];
  const createdViews = [];
  const submitted = [];
  const device = {
    features: new Set(supportsBc ? ['texture-compression-bc'] : []),
    limits: { maxStorageBufferBindingSize: 64 * 1024 * 1024 },
    createBuffer(desc) {
      const buf = {
        id: nextId++,
        kind: 'GPUBuffer',
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroyCount: 0,
        destroy() {
          if (!buf.destroyed) {
            buf.destroyed = true;
            destroyedBuffers.push(buf);
          }
          buf.destroyCount += 1;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const tex = {
        id: nextId++,
        kind: 'GPUTexture',
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        dimension: desc.dimension || '2d',
        format: desc.format,
        usage: desc.usage,
        viewFormats: desc.viewFormats || [],
        destroyed: false,
        destroyCount: 0,
        createView(viewDesc) {
          const v = {
            id: nextId++,
            kind: 'GPUTextureView',
            textureId: tex.id,
            viewDesc: viewDesc ? { ...viewDesc } : null,
            destroyed: false,
          };
          createdViews.push(v);
          return v;
        },
        destroy() {
          tex.destroyed = true;
          tex.destroyCount += 1;
        },
      };
      return tex;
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
        beginRenderPass(desc) {
          ops.push({ op: 'beginRenderPass', desc });
          return { end() {} };
        },
        finish() {
          return { ops };
        },
      };
    },
    createBindGroup(desc) {
      return {
        id: nextId++,
        kind: 'GPUBindGroup',
        layout: desc.layout,
        entries: desc.entries,
        label: desc.label,
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit(cmds) {
        submitted.push(cmds);
      },
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };
  return { device, createdBuffers, destroyedBuffers, createdViews, submitted };
}

// ---------------------------------------------------------------------------
// 1. GpuResourceRegistry: view-cache O(1) default fast path, LRU, collect(), reset()
// ---------------------------------------------------------------------------

test('GpuResourceRegistry: default & non-default view cache LRU eviction, generation invalidation, in-place collect, and reset()', () => {
  const { device } = createMockDevice();
  const pressureTransitions = [];
  const reg = new registryMod.GpuResourceRegistry({
    device,
    framesInFlight: 2,
    softBudgetBytes: 1024 * 1024,
    vramReclaimTriggerRatio: 0.75,
    vramReclaimTargetRatio: 0.5,
    maxCachedViewsPerTexture: 2,
    includeSrgbSiblingViewFormat: true,
    onPressureChange: (ev) => pressureTransitions.push(ev),
  });

  reg.createTexture(10, {
    size: { width: 256, height: 256, depthOrArrayLayers: 1 },
    mipLevelCount: 4,
    format: 'rgba8unorm',
    usage: registryMod.GPU_TEXTURE_USAGE.TEXTURE_BINDING | registryMod.GPU_TEXTURE_USAGE.COPY_DST,
  });

  // Repeated default view lookups hit the O(1) default fast path and skip extra createView calls.
  const def1 = reg.getDefaultTextureView(10);
  const def2 = reg.getTextureView(10);
  const def3 = reg.getTextureView(10, {});
  assert.strictEqual(def1, def2);
  assert.strictEqual(def1, def3);
  assert.equal(reg.isTextureViewValid(def1), true);
  assert.equal(reg.getStats().viewCacheHits, 2);
  assert.equal(reg.getStats().viewCacheMisses, 1);

  // Add sRGB sibling view (slot 2 of 2) then mip-1 view -> LRU evicts default view cleanly!
  const srgbView = reg.getTextureView(10, { format: 'rgba8unorm-srgb' });
  assert.notStrictEqual(srgbView, def1);
  // Touch srgbView twice (MRU no-op skip) -> def1 remains oldest.
  assert.strictEqual(reg.getTextureView(10, { format: 'rgba8unorm-srgb' }), srgbView);
  assert.strictEqual(reg.getTextureView(10, { format: 'rgba8unorm-srgb' }), srgbView);

  const mip1View = reg.getTextureView(10, { baseMipLevel: 1, mipLevelCount: 1 });
  assert.notStrictEqual(mip1View, srgbView);
  assert.equal(reg.getStats().viewCacheEvictions, 1);

  // Because def1 was evicted from the bounded cache, requesting default view recreates it cleanly!
  const defAfterEvict = reg.getDefaultTextureView(10);
  assert.notStrictEqual(defAfterEvict, def1);
  assert.equal(reg.getStats().viewCacheEvictions, 2);

  // Recreating texture handle 10 bumps generation and invalidates all prior views.
  const gen1 = reg.getTextureGeneration(10);
  reg.createTexture(10, {
    size: { width: 512, height: 512, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    format: 'rgba8unorm',
    usage: registryMod.GPU_TEXTURE_USAGE.TEXTURE_BINDING,
  });
  assert.equal(reg.getTextureGeneration(10), gen1 + 1);
  assert.equal(reg.isTextureViewValid(defAfterEvict), false);
  assert.equal(reg.isTextureViewValid(mip1View), false);

  // In-place collect() compaction across mixed epoch + unresolved fence retirements.
  const b1 = device.createBuffer({ size: 256 * 1024, usage: registryMod.GPU_BUFFER_USAGE.VERTEX });
  const b2 = device.createBuffer({ size: 256 * 1024, usage: registryMod.GPU_BUFFER_USAGE.VERTEX });
  const b3 = device.createBuffer({ size: 256 * 1024, usage: registryMod.GPU_BUFFER_USAGE.VERTEX });

  reg.beginFrame(1);
  reg.register(registryMod.RESOURCE_KIND.BUFFER, 1, b1, { byteSize: 256 * 1024 });
  reg.register(registryMod.RESOURCE_KIND.BUFFER, 2, b2, { byteSize: 256 * 1024 });
  reg.register(registryMod.RESOURCE_KIND.BUFFER, 3, b3, { byteSize: 256 * 1024 });
  assert.ok(pressureTransitions.length >= 1, 'pressure tier transitions still fire accurately');

  reg.retire(registryMod.RESOURCE_KIND.BUFFER, 1); // epoch-based frame 1
  reg.endFrame();

  let resolveFence;
  const fence = new Promise((r) => {
    resolveFence = r;
  });
  reg.beginFrame(2);
  reg.retire(registryMod.RESOURCE_KIND.BUFFER, 2); // fence-gated frame 2
  reg.endFrame(fence);

  // Frame 3: b1 (3 - 1 >= 2) destroyed in-place, b2 remains pending behind unresolved fence.
  const f3 = reg.beginFrame(3);
  assert.equal(f3.destroyedCount, 1);
  assert.equal(b1.destroyed, true);
  assert.equal(b2.destroyed, false);
  assert.equal(f3.remainingCount, 1);

  // Externally destroyed buffer b3 is swept cleanly by evictStale().
  b3.destroyed = true;
  const swept = reg.evictStale();
  assert.equal(swept.evictedCount, 1);
  assert.equal(swept.evictedBytes, 256 * 1024);

  // reset() clears everything while preserving monotonic texture generation.
  const resetRes = reg.reset();
  assert.ok(resetRes.destroyedCount >= 1);
  assert.equal(reg.getStats().activeCount, 0);
  assert.equal(reg.getStats().pendingRetireCount, 0);
  assert.equal(reg.getTextureGeneration(10), 0);

  reg.createTexture(10, {
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    format: 'r8unorm',
    usage: registryMod.GPU_TEXTURE_USAGE.TEXTURE_BINDING,
  });
  assert.equal(reg.getTextureGeneration(10), gen1 + 2);
  resolveFence();
  reg.destroyAll();
});

test('GpuResourceRegistry & codec: lossless iterative estimateTextureBytes parity across BCn and 1D/2D/3D mip chains', () => {
  // 256x256 BC7 9-mip chain: 256..1
  const regBc7 = registryMod.estimateTextureBytes(256, 256, 1, 9, 'bc7-rgba-unorm', '2d', 1);
  const codecBc7 = codecMod.estimateTextureByteSize(256, 256, 1, 9, 'bc7-rgba-unorm', '2d', 1);
  const stagingBc7 = stagingPoolMod.estimateTextureBytes(256, 256, 1, 9, 'bc7-rgba-unorm', '2d', 1);
  assert.equal(regBc7, codecBc7);
  assert.equal(regBc7, stagingBc7);

  // 3D rgba16float 64x32x16 4-mip chain
  const reg3d = registryMod.estimateTextureBytes(64, 32, 16, 4, 'rgba16float', '3d', 1);
  const codec3d = codecMod.estimateTextureByteSize(64, 32, 16, 4, 'rgba16float', '3d', 1);
  const staging3d = stagingPoolMod.estimateTextureBytes(64, 32, 16, 4, 'rgba16float', '3d', 1);
  assert.equal(reg3d, codec3d);
  assert.equal(reg3d, staging3d);

  // 1D r8unorm
  assert.equal(
    codecMod.estimateTextureByteSize(128, 999, 99, 1, 'r8unorm', '1d', 1),
    128
  );
  // BC1 8-byte blocks vs BC3 16-byte blocks
  assert.equal(
    codecMod.estimateTextureByteSize(16, 16, 1, 1, 'BC1-RGBA-UNORM', '2d', 1),
    4 * 4 * 8
  );
  assert.equal(
    codecMod.estimateTextureByteSize(16, 16, 1, 1, 'bc3-rgba-unorm-srgb', '2d', 1),
    4 * 4 * 16
  );
});

// ---------------------------------------------------------------------------
// 2. ResourceTableCodec & ResourceTableLru: keying parity, O(1) LRU, numeric reverse index, tombstones, reset/destroy
// ---------------------------------------------------------------------------

test('ResourceTableCodec: null-prototype kind lookup, BC prefix guard, extra-key canonicalization (0..3+ extras), and zero JSON.stringify', () => {
  const origStringify = JSON.stringify;
  JSON.stringify = () => {
    throw new Error('JSON.stringify must not be called');
  };
  try {
    // Prototype-safe kind normalization.
    assert.equal(codecMod.normalizeSlotKind('buffer', null), 'buffer');
    assert.equal(codecMod.normalizeSlotKind('textureView', null), 'textureView');
    assert.equal(codecMod.normalizeSlotKind('GPUBuffer', null), 'buffer');
    assert.equal(codecMod.normalizeSlotKind('toString', null), 'tostring');
    assert.equal(codecMod.normalizeSlotKind('constructor', null), 'constructor');

    // BC format prefix fast-guard parity.
    assert.equal(codecMod.isBcFormat('rgba8unorm'), false);
    assert.equal(codecMod.isBcFormat('r8unorm'), false);
    assert.equal(codecMod.isBcFormat('bc7-rgba-unorm'), true);
    assert.equal(codecMod.isBcFormat('BC1-RGBA-UNORM-SRGB'), true);
    assert.equal(codecMod.isBcFormat('bc'), false);

    // 0, 1, 2, 3 extra keys in canonicalizeTextureViewDescriptorKey are order-independent.
    assert.equal(codecMod.canonicalizeTextureViewDescriptorKey({}), 'tv:default');
    const k1a = codecMod.canonicalizeTextureViewDescriptorKey({ format: 'rgba8unorm', swizzle: 'rgba' });
    const k1b = codecMod.canonicalizeTextureViewDescriptorKey({ swizzle: 'rgba', format: 'RGBA8UNORM' });
    assert.equal(k1a, k1b);

    const k2a = codecMod.canonicalizeTextureViewDescriptorKey({ z: 2, a: 1, baseMipLevel: 1 });
    const k2b = codecMod.canonicalizeTextureViewDescriptorKey({ baseMipLevel: 1, a: 1, z: 2 });
    assert.equal(k2a, k2b);

    const k3a = codecMod.canonicalizeTextureViewDescriptorKey({ c: 3, a: 1, b: 2 });
    const k3b = codecMod.canonicalizeTextureViewDescriptorKey({ b: 2, c: 3, a: 1 });
    assert.equal(k3a, k3b);

    // parseGetOrCreateBindGroupArgsInto reuses frozen EMPTY_VIEW_FORMATS when refs omitted.
    const scratch = codecMod.createBindGroupArgsScratch();
    codecMod.parseGetOrCreateBindGroupArgsInto(scratch, 'k1', () => ({}));
    assert.strictEqual(scratch.explicitResourceRefs, codecMod.EMPTY_VIEW_FORMATS);

    // sanitizeTextureDescriptor single & duplicate viewFormats.
    const singleVf = codecMod.sanitizeTextureDescriptor({
      size: { width: 64, height: 64 },
      format: 'rgba8unorm',
      viewFormats: ['rgba8unorm-srgb'],
    });
    assert.deepEqual(singleVf.descriptor.viewFormats, ['rgba8unorm-srgb']);

    const dupVf = codecMod.sanitizeTextureDescriptor({
      size: { width: 64, height: 64 },
      format: 'rgba8unorm',
      viewFormats: ['rgba8unorm-srgb', 'RGBA8UNORM-SRGB'],
    });
    assert.deepEqual(dupVf.descriptor.viewFormats, ['rgba8unorm-srgb']);
  } finally {
    JSON.stringify = origStringify;
  }
});

test('ResourceTableLru: numeric reverse-index invalidation, MRU touch skip + LRU eviction, O(1) tombstones, deferred destroy, reset/destroy', async () => {
  const { device } = createMockDevice();
  const state = lruMod.createStandaloneLruState({
    device,
    maxBindGroups: 3,
    deferDestroys: true,
  });

  // Register live buffers & texture + child view lineage.
  for (let id = 1; id <= 4; id += 1) {
    const buf = device.createBuffer({ size: 64, usage: codecMod.GPU_BUFFER_USAGE.UNIFORM });
    state.buffers.set(id, buf);
    const gen = lruMod.advanceResourceGenerationOnTable(state, 'buffer', id, true);
    lruMod.trackObjectOriginOnTable(state, buf, 'buffer', id, gen);
  }
  const tex = device.createTexture({
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: codecMod.GPU_TEXTURE_USAGE.TEXTURE_BINDING,
  });
  const texView = tex.createView();
  state.textures.set(50, tex);
  state.textureViews.set(51, texView);
  const texGen = lruMod.advanceResourceGenerationOnTable(state, 'texture', 50, true);
  const viewGen = lruMod.advanceResourceGenerationOnTable(state, 'textureView', 51, true);
  lruMod.linkTextureViewParentOnTable(state, 51, 50);
  lruMod.trackObjectOriginOnTable(state, tex, 'texture', 50, texGen);
  lruMod.trackObjectOriginOnTable(state, texView, 'textureView', 51, viewGen, 50, texGen);

  // Populate 3 bind groups (at capacity = 3).
  const bg1 = { id: 'bg1' };
  const bg2 = { id: 'bg2' };
  const bg3 = { id: 'bg3' };
  const bg4 = { id: 'bg4' };
  lruMod.setBindGroupOnTable(state, 'k1', bg1, [['buffer', 1]]);
  lruMod.setBindGroupOnTable(state, 'k2', bg2, [['buffer', 2]]);
  lruMod.setBindGroupOnTable(state, 'k3', bg3, [['textureView', 51]]);

  // Touch k1 (becomes MRU), then touch k1 again (MRU no-op skip). Order: k2 (oldest), k3, k1 (MRU).
  assert.strictEqual(lruMod.getBindGroupOnTable(state, 'k1'), bg1);
  assert.strictEqual(lruMod.getBindGroupOnTable(state, 'k1'), bg1);

  // Inserting k4 evicts k2 (LRU oldest), keeping k3, k1, k4.
  lruMod.setBindGroupOnTable(state, 'k4', bg4, [['buffer', 4]]);
  assert.equal(lruMod.hasBindGroupOnTable(state, 'k2'), false);
  assert.equal(lruMod.hasBindGroupOnTable(state, 'k3'), true);
  assert.equal(lruMod.hasBindGroupOnTable(state, 'k1'), true);
  assert.equal(lruMod.hasBindGroupOnTable(state, 'k4'), true);
  assert.equal(state._lruBindGroupEvictions, 1);

  // Invalidating parent texture 50 automatically evicts k3 referencing child textureView 51!
  lruMod.advanceResourceGenerationOnTable(state, 'texture', 50, false);
  const evictedTex = lruMod.invalidateBindGroupsForResourceOnTable(state, 'texture', 50);
  assert.equal(evictedTex, 1);
  assert.equal(lruMod.hasBindGroupOnTable(state, 'k3'), false);

  // Deferred destroy during frame & flush on reset() / destroy().
  lruMod.beginFrameOnTable(state);
  const b1 = state.buffers.get(1);
  assert.equal(lruMod.destroyOrDeferOnTable(state, b1, 'buffer'), false);
  assert.equal(b1.destroyed, false);
  assert.equal(lruMod.getPendingDeferredDestroyCountOnTable(state), 1);

  const resetSummary = state.reset();
  assert.equal(resetSummary.destroyedDeferred, 1);
  assert.equal(b1.destroyed, true);
  assert.equal(state._bindGroupCache.size, 0);
  assert.equal(state._bindGroupMruKey, null);

  // Tombstone tracking keeps dead handles bounded without removing live handles.
  const liveBufGen = lruMod.advanceResourceGenerationOnTable(state, 'buffer', 999999, true);
  assert.equal(lruMod.isResourceGenerationCurrentOnTable(state, 'buffer', 999999, liveBufGen), true);
  lruMod.advanceResourceGenerationOnTable(state, 'buffer', 1001, false);
  assert.equal(state._generationTombstones.buffer.has(1001), true);
  assert.equal(state._generationTombstones.buffer.has(999999), false);

  // Clean destroy() releases maps and device ref.
  state.destroy();
  assert.equal(state.device, null);
  assert.equal(state.buffers.size, 0);
  assert.equal(state._generationTombstones.buffer.size, 0);
});

// ---------------------------------------------------------------------------
// 3. WgpuStagingPool: best-fit, dead-slab purge, O(N) critical trim, reset(), destroy()
// ---------------------------------------------------------------------------

test('WgpuStagingPool: best-fit reuse, dead-slab purge, largest-first & critical trim, clearTextureById retire ctx, reset() & destroy()', () => {
  const { device } = createMockDevice();
  const pool = stagingPoolMod.createWgpuStagingPool({
    device,
    maxPoolBytes: 64 * 1024,
    maxIdleSlabs: 4,
  });

  // Acquire & release slabs of 4 KiB, 16 KiB, 8 KiB.
  const s4 = pool.acquire(4096);
  const s16 = pool.acquire(16384);
  const s8 = pool.acquire(8192);
  pool.release(s4);
  pool.release(s16);
  pool.release(s8);
  assert.equal(pool.idleBytes, 28672);

  // Externally destroy s4 -> next acquire(4096) purges dead s4 from idleBytes and best-fits s8!
  s4.buffer.destroyed = true;
  const hit = pool.acquire(4096);
  assert.strictEqual(hit, s8);
  assert.equal(pool.idleBytes, 16384);
  pool.release(hit);
  assert.equal(pool.idleBytes, 24576);

  // Partial trimIdleSlabs(10000) evicts largest idle slab (16 KiB) first, keeping 8 KiB.
  const partialTrim = pool.trimIdleSlabs(10000);
  assert.equal(partialTrim.slabsTrimmed, 1);
  assert.equal(partialTrim.bytesReclaimed, 16384);
  assert.equal(s16.buffer.destroyed, true);
  assert.equal(s8.buffer.destroyed, false);
  assert.equal(pool.idleBytes, 8192);

  // Active slab marked destroyOnRelease under critical pressure is NOT destroyed early, then destroyed on release.
  const active = pool.acquire(4096); // reuses s8
  const critRes = pool.onMemoryPressure('critical');
  assert.equal(critRes.level, 'critical');
  assert.equal(critRes.activeMarkedForDestroy, 1);
  assert.equal(active.buffer.destroyed, false);
  pool.release(active);
  assert.equal(active.buffer.destroyed, true);
  assert.equal(pool.totalBytes, 0);

  // Restore normal pressure and verify clearTextureById invokes host._retireOrDestroyGpuResource with `this === host`.
  pool.onMemoryPressure('normal');
  const retiredWithHostThis = [];
  const host = {
    device,
    textures: new Map(),
    _textureMeta: new Map(),
    _pendingEncoder: null,
    _hasPendingUploadCommands: false,
    _clearTextureStats: {
      cleared: 0,
      missing: 0,
      invalid: 0,
      renderPassClears: 0,
      copyClears: 0,
      writeTextureClears: 0,
      copies: 0,
    },
    _retireOrDestroyGpuResource(res, bytes) {
      assert.strictEqual(this, host);
      retiredWithHostThis.push({ res, bytes });
      res.destroy();
    },
  };
  const texSmall = device.createTexture({
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x0002, // COPY_DST only -> forces copyBufferToTexture zero-buffer path
  });
  const texBig = device.createTexture({
    size: { width: 512, height: 512, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x0002,
  });
  host.textures.set(1, texSmall);
  host.textures.set(2, texBig);

  assert.equal(pool.clearTextureById(host, 1).mode, 'copyBufferToTexture');
  assert.equal(pool.clearTextureById(host, 2).mode, 'copyBufferToTexture');
  assert.equal(retiredWithHostThis.length, 1, 'grown clear-zero buffer retires prior buffer via host context');

  // reset() releases device-bound buffers while allowing reuse after setDevice(newDevice).
  const { device: device2 } = createMockDevice();
  pool.reset();
  assert.equal(pool.getStats().clearZeroBufferBytes, 0);
  pool.setDevice(device2);
  const newSlab = pool.acquire(1024);
  assert.equal(pool.activeBytes, 1024);
  pool.release(newSlab);

  // Idempotent destroy().
  pool.destroy();
  pool.destroy();
  assert.equal(pool.isDestroyed, true);
  assert.equal(pool.totalBytes, 0);
  assert.throws(() => pool.acquire(1024), /destroyed/);
});

// ---------------------------------------------------------------------------
// 4. WgpuReplayShadows: MRU write coalescing, LRU eviction, trimToBytes(0), reset(), destroy()
// ---------------------------------------------------------------------------

test('WgpuReplayShadows: coalescing MRU writes without corrupting LRU order, trimToBytes(0), reset(), and destroy()', () => {
  const byteEvents = [];
  const shadows = replayShadowsMod.createWgpuReplayShadows({
    maxEntryBytes: 64,
    maxTotalBytes: 128,
    onBytesChanged: (delta, total) => byteEvents.push({ delta, total }),
  });

  // Repeated coalescing writes to buffer 1 (MRU fast path) isolate source bytes and advance dirtyEnd.
  const src1 = new Uint8Array([1, 2, 3, 4]);
  assert.equal(shadows.recordWrite(1, 0, src1, 64), true);
  src1.fill(0);
  assert.equal(shadows.recordWrite(1, 4, new Uint8Array([5, 6, 7, 8]), 64), true);
  assert.equal(shadows.recordWrite(1, 0, new Uint8Array([9, 10, 11, 12]), 64), true);
  assert.deepEqual(Array.from(shadows.get(1).data.subarray(0, 8)), [9, 10, 11, 12, 5, 6, 7, 8]);
  assert.equal(shadows.get(1).dirtyEnd, 8);
  assert.equal(shadows.getWriteLength(1), 8);
  assert.equal(byteEvents.length, 1, 'coalesced writes inside existing buffer emit no extra delta');

  // Add buffer 2 (at 128B cap), then touch buffer 1 again so LRU order becomes [2, 1].
  assert.equal(shadows.recordWrite(2, 0, new Uint8Array(16).fill(2), 64), true);
  assert.equal(shadows.recordWrite(1, 8, new Uint8Array([13, 14, 15, 16]), 64), true);
  assert.deepEqual(Array.from(shadows.keys()), [2, 1]);

  // Add buffer 3 via recordWriteView -> evicts oldest (2), keeps [1, 3].
  const rawBuf = new ArrayBuffer(32);
  new Uint8Array(rawBuf).fill(0x33);
  assert.equal(shadows.recordWriteView(3, 0, 64, rawBuf, 8, 16), true);
  assert.equal(shadows.has(2), false);
  assert.deepEqual(Array.from(shadows.keys()), [1, 3]);
  assert.equal(shadows.evictions, 1);

  // trimToBytes(0) fast-clears all entries and updates stats accurately.
  const trimZero = shadows.trimToBytes(0);
  assert.equal(trimZero.evictedCount, 2);
  assert.equal(trimZero.reclaimedBytes, 128);
  assert.equal(trimZero.remainingCount, 0);
  assert.equal(trimZero.remainingBytes, 0);

  // reset({ resetStats: true }) keeps store usable for post-device-loss recording.
  shadows.recordWrite(7, 0, new Uint8Array(16).fill(7), 32);
  const resetInfo = shadows.reset({ resetStats: true });
  assert.equal(resetInfo.clearedCount, 1);
  assert.equal(resetInfo.clearedBytes, 32);
  assert.equal(shadows.getStats().writes, 0);
  assert.equal(shadows.recordWrite(8, 0, new Uint8Array(8).fill(8), 32), true);
  assert.equal(shadows.size, 1);

  // destroy() clears entries idempotently and rejects subsequent writes cleanly.
  const d1 = shadows.destroy();
  const d2 = shadows.destroy();
  assert.equal(d1.clearedCount, 1);
  assert.equal(d2.clearedCount, 0);
  assert.equal(shadows.destroyed, true);
  assert.equal(shadows.recordWrite(9, 0, new Uint8Array(8), 32), false);
  assert.equal(shadows.recordWriteView(9, 0, 32, rawBuf, 0, 8), false);
});

// ---------------------------------------------------------------------------
// 5. MemoryPressureController & PerfProfile: 60 Hz ticks, exact thresholds, frozen tables
// ---------------------------------------------------------------------------

test('MemoryPressureController: 60 Hz steady-state ticks, single post-trim scan in enforceBudget/applyPressure, and clean teardown', () => {
  let poolA = 1000;
  let poolB = 1000;
  let getBytesCallsA = 0;
  const mp = memoryPressureMod.createMemoryPressureController({
    softLimitBytes: 3000,
    hardLimitBytes: 5000,
    moderateTargetBytes: 1500,
    criticalTargetBytes: 0,
  });

  mp.registerPool({
    name: 'pool-a',
    priority: 100,
    getBytes() {
      getBytesCallsA += 1;
      return poolA;
    },
    trimToBytes(target) {
      const reclaimed = Math.max(0, poolA - target);
      poolA = Math.min(poolA, target);
      return reclaimed;
    },
  });
  mp.registerPool({
    name: 'pool-b',
    priority: 50,
    getBytes: () => poolB,
    trimToBytes(target) {
      const reclaimed = Math.max(0, poolB - target);
      poolB = Math.min(poolB, target);
      return reclaimed;
    },
  });

  // 120 simulated 60 Hz steady-state ticks under softLimitBytes: zero trims, exact NORMAL level.
  for (let i = 0; i < 120; i += 1) {
    assert.equal(mp.notifyAllocation(0), 0);
    assert.equal(mp.level, memoryPressureMod.PRESSURE_LEVEL.NORMAL);
  }
  assert.equal(mp.getStats().trimPasses, 0);

  // Spike above hard limit and run enforceBudget(): verify exact bytesAfter & poolsTrimmed
  // without redundant post-trim getTotalBytes() call.
  poolA = 4000;
  poolB = 2000;
  getBytesCallsA = 0;
  const enf = mp.enforceBudget();
  assert.equal(enf.trimmed, true);
  assert.equal(enf.bytesBefore, 6000);
  assert.equal(enf.bytesAfter, 3000);
  assert.equal(enf.bytesReclaimed, 3000);
  assert.equal(enf.poolsTrimmed, 1);
  // 1 initial total read + 1 before-trim read + 1 after-trim read + 1 final total read = 4 (was 5 before optimization).
  assert.equal(getBytesCallsA, 4);

  // applyPressure('critical') drains remaining bytes to 0.
  const crit = mp.applyPressure('critical');
  assert.equal(crit.trimmed, true);
  assert.equal(crit.bytesAfter, 0);
  assert.equal(crit.poolsTrimmed, 2);

  mp.reset({ resetCounters: true });
  assert.equal(mp.getStats().trimPasses, 0);
  mp.destroy();
  assert.equal(mp.destroyed, true);
});

test('PerfProfile: deeply frozen tables, WeakSet O(1) coercePerfProfile identity pass-through, and query fast-skip parity', () => {
  assert.equal(Object.isFrozen(perfProfileMod.PERF_PROFILES), true);
  assert.equal(Object.isFrozen(perfProfileMod.AUTO_THRESHOLDS), true);
  assert.equal(Object.isFrozen(perfProfileMod.PERF_PROFILE_NAMES), true);

  // Already-resolved profile returns exact same frozen object reference on coercePerfProfile (zero alloc).
  const resolved = perfProfileMod.resolvePerfProfile({
    preset: 'balanced',
    vramBudgetBytes: 2048 * perfProfileMod.MiB,
    screenWidth: 1920,
    screenHeight: 1080,
    devicePixelRatio: 1,
  });
  assert.equal(Object.isFrozen(resolved), true);
  assert.equal(Object.isFrozen(resolved.reasons), true);
  assert.equal(Object.isFrozen(resolved.overridesApplied), true);
  assert.strictEqual(perfProfileMod.coercePerfProfile(resolved), resolved);

  // Repeated 60 Hz coercePerfProfile ticks return identical frozen instance.
  for (let i = 0; i < 120; i += 1) {
    assert.strictEqual(perfProfileMod.coercePerfProfile(resolved), resolved);
  }

  // Query fast-skip on unrelated query params and percent-encoded fallback parity.
  assert.equal(perfProfileMod.parsePerfProfileFromQuery('?foo=1&bar=2&session=abc'), null);
  assert.equal(perfProfileMod.parsePerfProfileFromQuery('?%71uality=low'), 'low');
  assert.equal(perfProfileMod.parsePerfProfileFromQuery('?perf_profile=HIGH'), 'high');

  // Empty/non-override explicit preset reuses frozen empty overridesApplied and static reasons.
  const lowA = perfProfileMod.resolvePerfProfile('low');
  const lowB = perfProfileMod.resolvePerfProfile('low');
  assert.strictEqual(lowA.reasons, lowB.reasons);
  assert.strictEqual(lowA.overridesApplied, lowB.overridesApplied);
  assert.equal(lowA.displayNativeBounds, null);
});

// ---------------------------------------------------------------------------
// 6. Dual compatibility: classic Web Worker VM (double importScripts) + Node CJS + ESM
// ---------------------------------------------------------------------------

test('All 7 target worker modules are 100% dual-compatible with classic Web Worker VM (double importScripts) and Node CJS', async () => {
  for (const entry of TARGET_MODULES) {
    const filePath = path.join(workersDir, entry.file);
    const src = fs.readFileSync(filePath, 'utf8');
    assert.equal(
      /^\s*(?:import|export)\b/m.test(src),
      false,
      `${entry.file} must not contain ES module import/export syntax`
    );
    assert.ok(globalThis[entry.globalKey], `${entry.file} must attach globalThis.${entry.globalKey}`);
    assert.equal(
      Object.isFrozen(globalThis[entry.globalKey]),
      true,
      `globalThis.${entry.globalKey} must be frozen`
    );

    // Classic Worker VM standalone load + double importScripts with zero lexical collisions.
    const { ctx } = createClassicWorkerVm();
    assert.equal(typeof ctx.module, 'undefined');
    assert.equal(typeof ctx.require, 'undefined');
    assert.doesNotThrow(() => {
      ctx.importScripts(`./${entry.file}`);
      ctx.importScripts(`./${entry.file}`);
    }, `${entry.file} must survive double importScripts in classic WorkerGlobalScope`);

    const vmApi = ctx[entry.globalKey];
    assert.ok(vmApi, `${entry.file} must expose ${entry.globalKey} in classic Worker VM`);
    assert.equal(Object.isFrozen(vmApi), true, `${entry.globalKey} must be frozen in classic Worker VM`);

    // Every exported key from Node CJS must exist in the classic Worker VM global.
    for (const exportKey of Object.keys(entry.mod)) {
      assert.ok(
        exportKey in vmApi,
        `${entry.file}: VM global ${entry.globalKey} missing CJS export "${exportKey}"`
      );
    }
  }

  // ESM named-export interop verification for resource_registry, resource_table_codec, and resource_table_lru.
  const esmRegistry = await import('../web/workers/resource_registry.js');
  const esmCodec = await import('../web/workers/resource_table_codec.js');
  const esmLru = await import('../web/workers/resource_table_lru.js');
  assert.strictEqual(esmRegistry.GpuResourceRegistry, registryMod.GpuResourceRegistry);
  assert.strictEqual(esmCodec.computeBindGroupHashFast, codecMod.computeBindGroupHashFast);
  assert.strictEqual(esmLru.resetLruAndLifecycleStateOnTable, lruMod.resetLruAndLifecycleStateOnTable);
  assert.strictEqual(esmLru.destroyLruAndLifecycleStateOnTable, lruMod.destroyLruAndLifecycleStateOnTable);
});
