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

const codecMod = require('../web/workers/resource_table_codec.js');
const lruMod = require('../web/workers/resource_table_lru.js');
const rtMod = require('../web/workers/resource_table.js');

const { ResourceTable, GPU_BUFFER_USAGE, GPU_TEXTURE_USAGE } = rtMod;

function createMockDevice({ supportsBc = true, throwOnDestroy = false } = {}) {
  let nextId = 1;
  const calls = {
    createBuffer: 0,
    createTexture: 0,
    createSampler: 0,
    createShaderModule: 0,
    createBindGroup: 0,
    writeBuffer: 0,
  };
  const device = {
    features: new Set(supportsBc ? ['texture-compression-bc'] : []),
    queue: {
      writeBuffer(_buffer, _offset, _data) {
        calls.writeBuffer += 1;
      },
    },
    createBuffer(desc) {
      calls.createBuffer += 1;
      return {
        id: nextId++,
        kind: 'GPUBuffer',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroyCount: 0,
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
          if (throwOnDestroy) {
            throw new Error('device already lost');
          }
        },
      };
    },
    createTexture(desc) {
      calls.createTexture += 1;
      const tex = {
        id: nextId++,
        kind: 'GPUTexture',
        dimension: desc.dimension || '2d',
        format: desc.format,
        size: desc.size,
        desc,
        destroyed: false,
        destroyCount: 0,
        createView(viewDesc) {
          return {
            id: nextId++,
            kind: 'GPUTextureView',
            texture: tex,
            textureId: tex.id,
            viewDesc: viewDesc || null,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
          if (throwOnDestroy) {
            throw new Error('device already lost');
          }
        },
      };
      return tex;
    },
    createSampler(desc) {
      calls.createSampler += 1;
      return { id: nextId++, kind: 'GPUSampler', desc, destroyed: false };
    },
    createShaderModule(desc) {
      calls.createShaderModule += 1;
      return { id: nextId++, kind: 'GPUShaderModule', desc, destroyed: false };
    },
    createBindGroup(desc) {
      calls.createBindGroup += 1;
      return {
        id: nextId++,
        kind: 'GPUBindGroup',
        layout: desc.layout,
        entries: desc.entries,
        label: desc.label,
        destroyed: false,
      };
    },
  };
  return { device, calls };
}

function buildCreateTexture2Packet({
  id = 1,
  width = 256,
  height = 256,
  depth = 1,
  mips = 4,
  samples = 1,
  usage = GPU_TEXTURE_USAGE.TEXTURE_BINDING | GPU_TEXTURE_USAGE.COPY_DST,
  dimensionCode = 1,
  formatCode = 22, // rgba8unorm
  viewFormatCodes = [],
} = {}) {
  const buf = new ArrayBuffer(40);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, width, true);
  dv.setUint32(8, height, true);
  dv.setUint32(12, depth, true);
  dv.setUint32(16, mips, true);
  dv.setUint32(20, samples, true);
  dv.setUint32(24, usage, true);
  dv.setUint8(28, dimensionCode);
  dv.setUint8(29, formatCode);
  dv.setUint8(30, viewFormatCodes.length);
  for (let i = 0; i < viewFormatCodes.length; i += 1) {
    dv.setUint8(32 + i, viewFormatCodes[i]);
  }
  return dv;
}

function createClassicWorkerVm() {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Date,
    Float32Array,
    Float64Array,
    Uint32Array,
    Uint16Array,
    Uint8Array,
    Int32Array,
    ArrayBuffer,
    DataView,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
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
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  return sandbox;
}

function runScriptInVm(sandbox, filePath) {
  const src = fs.readFileSync(filePath, 'utf8');
  vm.runInContext(src, sandbox, { filename: filePath });
}

// =============================================================================
// 1. Heavy 3D-world descriptor-heap churn & zero-alloc hot paths
// =============================================================================

test('#2419/#663 3D-world streaming churn enforces zero JSON.stringify / Object.keys / Object.entries on decode & LRU hot paths', () => {
  const { device, calls } = createMockDevice();
  const table = new ResourceTable(device, {
    maxBindGroups: 64,
    fastBindGroupBuckets: 128,
    fastSlotCapacity: 32,
    maxOverflowSlotTombstones: 16,
  });
  const layout = { kind: 'GPUBindGroupLayout', id: 'world-gbuffer' };

  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  const origValues = Object.values;

  JSON.stringify = () => {
    throw new Error('JSON.stringify forbidden on hot path');
  };
  Object.keys = () => {
    throw new Error('Object.keys forbidden on hot path');
  };
  Object.entries = () => {
    throw new Error('Object.entries forbidden on hot path');
  };
  Object.values = () => {
    throw new Error('Object.values forbidden on hot path');
  };

  try {
    table.createBuffer(1, { size: 4096, usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST });
    table.createSampler(10, { magFilter: 'linear', minFilter: 'linear' });
    table.setSlot(0, { kind: 'buffer', handle: 1, offset: 0, size: 256 });
    table.setSlot(1, { kind: 'sampler', handle: 10 });

    // Stream 20 frames with rotating world textures (via binary CreateTexture2 packets) & descriptor slots.
    const scratchDecode = codecMod.createCreateTexture2DecodeScratch();
    for (let frame = 0; frame < 20; frame += 1) {
      table.beginFrame();
      const baseTexId = 1000 + frame * 8;
      for (let i = 0; i < 8; i += 1) {
        const texId = baseTexId + i;
        const pkt = buildCreateTexture2Packet({
          id: texId,
          width: 512,
          height: 512,
          mips: 6,
          formatCode: 22,
        });
        // Direct zero-alloc scratch decode parity.
        const decoded = codecMod.decodeCreateTexture2Into(scratchDecode, pkt, 0, 40);
        assert.equal(decoded.error, undefined);
        assert.equal(decoded.id, texId);
        assert.equal(decoded.descriptor.viewFormats, undefined);

        const created = table.createTexture2FromPacket(pkt, 0, 40);
        assert.equal(created.error, undefined);
        assert.ok(created.texture);

        const slotIdx = 2 + i;
        table.setSlot(slotIdx, { kind: 'texture', handle: texId, dimension: '2d', aspect: 'all' });

        // Warm + repeated steady-state draws against the same bindless slot triple.
        const bg = table.getOrCreateBindGroup({ layout, slots: [0, 1, slotIdx] });
        assert.ok(bg);
        for (let draw = 0; draw < 4; draw += 1) {
          const hit = table.getOrCreateBindGroup({ layout, slots: [0, 1, slotIdx] });
          assert.strictEqual(hit, bg);
        }
      }

      // Evict textures from 2 frames ago to simulate world streaming ring.
      if (frame >= 2) {
        const oldBase = 1000 + (frame - 2) * 8;
        for (let i = 0; i < 8; i += 1) {
          assert.equal(table.destroyTexture(oldBase + i), true);
        }
      }

      // Canonical key computation with 1-2 extra view params must not allocate Object.keys / JSON.
      const k1 = codecMod.canonicalizeSlotDescriptorKey({
        kind: 'texture',
        handle: baseTexId,
        format: 'rgba8unorm',
        dimension: '2d',
        aspect: 'all',
        swizzle: 'rgba',
        lodBias: 0.5,
      });
      const k2 = codecMod.canonicalizeSlotDescriptorKey({
        kind: 'texture',
        handle: baseTexId,
        format: 'RGBA8UNORM',
        dimension: '2D',
        aspect: 'ALL',
        lodBias: 0.5,
        swizzle: 'rgba',
      });
      assert.equal(k1, k2);

      // Zero-alloc full-slice Uint8Array pass-through in normalizeBufferUploadView.
      const uploadBytes = new Uint8Array(64);
      assert.strictEqual(codecMod.normalizeBufferUploadView(uploadBytes), uploadBytes);
      assert.strictEqual(codecMod.normalizeBufferUploadView(uploadBytes, 0, 64), uploadBytes);
      assert.strictEqual(
        codecMod.padBufferUploadData(new Uint8Array(0)).bytes,
        codecMod.EMPTY_UINT8_ARRAY
      );

      table.evictStaleBindGroups();
      table.endFrame();
      assert.ok(
        table.getStats().cachedBindGroups <= 64,
        `LRU cache exceeded cap: ${table.getStats().cachedBindGroups}`
      );
    }

    const stats = table.getStats();
    assert.ok(stats.zeroAllocKeyHits >= 640, `expected >= 640 zero-alloc hits, got ${stats.zeroAllocKeyHits}`);
    assert.ok(stats.cachedBindGroups <= 64);
    assert.equal(calls.createBindGroup, 160);
    assert.equal(stats.pendingDeferredDestroys, 0);
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
    Object.values = origValues;
  }
});

// =============================================================================
// 2. Bounded LRU, bounded overflow-slot tombstones, and bounded layout IDs
// =============================================================================

test('#2419/#663 strict upper bounds on bind-group LRU, overflow-slot tombstones, and primitive layout IDs', () => {
  const { device } = createMockDevice();
  const table = new ResourceTable(device, {
    maxBindGroups: 8,
    fastBindGroupBuckets: 16,
    fastSlotCapacity: 4,
    maxOverflowSlotTombstones: 10,
  });

  table.createBuffer(1, { size: 256, usage: GPU_BUFFER_USAGE.UNIFORM });

  // 1) Churn 100 sparse overflow slots (> fastSlotCapacity=4), setting and clearing each.
  const firstOverflowSnap = table.captureSlotVersions([100]);
  for (let s = 100; s < 200; s += 1) {
    table.setSlot(s, { kind: 'buffer', handle: 1, offset: 0, size: 64 });
    assert.equal(table.clearSlot(s), true);
    assert.ok(
      table._overflowSlots.size <= 10,
      `overflow slot tombstones must stay bounded <= 10, got ${table._overflowSlots.size}`
    );
  }
  assert.equal(table.getStats().activeSlots, 0);
  // Evicted overflow slot version floor must stay strictly monotonic (never regress to pre-eviction 0).
  assert.ok(table.getSlotVersion(100) > 0);
  assert.equal(table.isSlotSnapshotValid(firstOverflowSnap), false);

  // Re-binding a previously pruned overflow slot starts strictly above the monotonic version floor.
  const verBeforeRebind = table.getSlotVersion(100);
  table.setSlot(100, { kind: 'buffer', handle: 1, offset: 0, size: 64 });
  assert.ok(table.getSlotVersion(100) > verBeforeRebind);

  // 2) Churn 50 distinct bind groups with cap=8; verify strict cap + exact LRU eviction count.
  const layout = { kind: 'GPUBindGroupLayout', id: 'bounded-lru' };
  for (let i = 1; i <= 50; i += 1) {
    table.createBuffer(100 + i, { size: 64, usage: GPU_BUFFER_USAGE.UNIFORM });
    const bg = table.getOrCreateBindGroup(layout, [{ binding: 0, kind: 'buffer', handle: 100 + i }]);
    assert.ok(bg);
    assert.ok(table.getStats().cachedBindGroups <= 8);
  }
  assert.equal(table.getStats().cachedBindGroups, 8);
  assert.equal(table.getStats().lruBindGroupEvictions, 42);

  // 3) Primitive layout IDs stay strictly bounded <= MAX_PRIMITIVE_LAYOUT_IDS.
  const maxPrim = codecMod.MAX_PRIMITIVE_LAYOUT_IDS;
  for (let i = 0; i < maxPrim + 25; i += 1) {
    lruMod.getNumericLayoutIdOnTable(table, `dyn-layout-${i}`);
  }
  assert.ok(
    table._primitiveLayoutIds.size <= maxPrim,
    `primitiveLayoutIds exceeded cap: ${table._primitiveLayoutIds.size} > ${maxPrim}`
  );
});

// =============================================================================
// 3. Immediate invalidation & reference-clearing on destroy / overwrite / slot mutation
// =============================================================================

test('#2419/#663 immediate bind-group invalidation & reference-clearing on resource destroy, overwrite, generic slot, and slot mutation', () => {
  const { device, calls } = createMockDevice();
  const table = new ResourceTable(device, { maxBindGroups: 16 });
  const layout = { kind: 'GPUBindGroupLayout', id: 'inval-layout' };

  const buf1 = table.createBuffer(1, { size: 256, usage: GPU_BUFFER_USAGE.UNIFORM });
  const buf2 = table.createBuffer(2, { size: 256, usage: GPU_BUFFER_USAGE.UNIFORM });
  table.createTexture(10, { size: { width: 64, height: 64 }, format: 'rgba8unorm' });
  table.createSampler(20, { magFilter: 'linear' });

  // 1) Direct-resource slot mutation immediately evicts slot-backed cached bind group & clears entry refs!
  table.setSlot(0, buf1, { offset: 0, size: 64 });
  const bgDirectSlot = table.getOrCreateBindGroup(layout, [{ binding: 0, slot: 0 }]);
  assert.ok(bgDirectSlot);
  assert.equal(table.getStats().cachedBindGroups, 1);
  // Capture internal cache entry to verify reference clearing on eviction.
  const cachedRecord = table._bindGroupCache.values().next().value;
  assert.strictEqual(cachedRecord.bindGroup, bgDirectSlot);

  // Rebinding slot 0 to buf2 must proactively evict bgDirectSlot and clear all GPU refs on the record.
  table.setSlot(0, buf2, { offset: 0, size: 64 });
  assert.equal(table.getStats().cachedBindGroups, 0);
  assert.equal(table._bindGroupRefsBySlot.size, 0);
  assert.equal(cachedRecord.evicted, true);
  assert.equal(cachedRecord.bindGroup, null);
  assert.equal(cachedRecord.directResources, null);
  assert.equal(cachedRecord.slotSnapshot, null);
  assert.equal(cachedRecord.stamps, null);

  // 2) Generic-kind slot (setSlot(slot, handle) with no kind) still tracks resource origin and evicts immediately on destroy!
  table.setSlot(1, 10); // generic kind -> resolves to texture 10's view
  const bgGeneric = table.getOrCreateBindGroup(layout, [{ binding: 0, slot: 1 }]);
  assert.ok(bgGeneric);
  assert.equal(table.getStats().cachedBindGroups, 1);
  assert.equal(table.destroyTexture(10), true);
  assert.equal(table.getStats().cachedBindGroups, 0, 'destroying texture behind generic slot must immediately evict bind group');
  assert.equal(table.getOrCreateBindGroup(layout, [{ binding: 0, slot: 1 }]), null);

  // 3) clearSlot() & clearSlots() immediately evict slot-backed bind groups.
  table.setSlot(2, { kind: 'sampler', handle: 20 });
  const bgSamp = table.getOrCreateBindGroup({ layout, slots: [2] });
  assert.ok(bgSamp);
  assert.equal(table.getStats().cachedBindGroups, 1);
  assert.equal(table.clearSlot(2), true);
  assert.equal(table.getStats().cachedBindGroups, 0);
  assert.equal(table._bindGroupRefsBySlot.size, 0);

  table.setSlot(3, { kind: 'sampler', handle: 20 });
  const bgSamp2 = table.getOrCreateBindGroup({ layout, slots: [3] });
  assert.ok(bgSamp2);
  assert.equal(table.clearSlots(), 3); // slot 0 (buf2) + slot 1 (generic 10) + slot 3 (sampler 20)
  assert.equal(table.getStats().cachedBindGroups, 0);
  assert.equal(table._bindGroupRefsBySlot.size, 0);

  // 4) Overwriting sampler immediately evicts bind group referencing it.
  const bgSampHandle = table.getOrCreateBindGroup(layout, [{ binding: 0, kind: 'sampler', handle: 20 }]);
  assert.ok(bgSampHandle);
  table.createSampler(20, { magFilter: 'nearest' });
  assert.equal(table.getStats().cachedBindGroups, 0);
  const bgSampNew = table.getOrCreateBindGroup(layout, [{ binding: 0, kind: 'sampler', handle: 20 }]);
  assert.ok(bgSampNew);
  assert.notStrictEqual(bgSampNew, bgSampHandle);

  // 5) Throwing createView() in setTexture() / createTextureView() rolls back cleanly without corrupting live state.
  table.createTexture(30, { size: { width: 16, height: 16 }, format: 'rgba8unorm' });
  const goodTex30 = table.getTexture(30);
  const goodView30 = table.getTextureView(30);
  const brokenTex = {
    kind: 'GPUTexture',
    dimension: '2d',
    format: 'rgba8unorm',
    width: 16,
    height: 16,
    createView() {
      throw new Error('simulated view creation failure');
    },
    destroy() {},
  };
  assert.throws(() => table.setTexture(30, brokenTex), /simulated view creation failure/);
  assert.strictEqual(table.getTexture(30), goodTex30, 'failed setTexture must not corrupt existing texture');
  assert.strictEqual(table.getTextureView(30), goodView30);

  const origCreateView = goodTex30.createView;
  goodTex30.createView = () => {
    throw new Error('view fail');
  };
  assert.throws(() => table.createTextureView(30, 30, { mipLevelCount: 1 }), /view fail/);
  assert.strictEqual(table.getTextureView(30), goodView30, 'failed createTextureView must keep existing view intact');
  assert.equal(
    table.isResourceGenerationCurrent('textureView', 30, table.getResourceGeneration('textureView', 30)),
    true
  );
  goodTex30.createView = origCreateView;
  assert.ok(calls.createBindGroup >= 5);
});

// =============================================================================
// 4. 100% lossless descriptor slot ordering & out-of-range offset bounds checks
// =============================================================================

test('#2419/#663 preserves exact descriptor slot ordering and enforces bounds checks on out-of-range offsets', () => {
  const { device, calls } = createMockDevice();
  const table = new ResourceTable(device, {
    fastSlotCapacity: 8,
    maxSlots: 32,
    maxBindGroups: 32,
  });
  assert.equal(table.maxSlots, 32);

  const layout = { kind: 'GPUBindGroupLayout', id: 'order-bgl' };
  const b1 = table.createBuffer(1, { size: 128, usage: GPU_BUFFER_USAGE.UNIFORM });
  const b2 = table.createBuffer(2, { size: 128, usage: GPU_BUFFER_USAGE.UNIFORM });
  const b3 = table.createBuffer(3, { size: 128, usage: GPU_BUFFER_USAGE.UNIFORM });

  table.setSlot(0, { kind: 'buffer', handle: 1, offset: 0, size: 64 });
  table.setSlot(1, { kind: 'buffer', handle: 2, offset: 0, size: 64 });
  table.setSlot(2, { kind: 'buffer', handle: 3, offset: 0, size: 64 });

  // Exact positional ordering for slots: [0, 1, 2] vs [1, 0, 2] vs [2, 1, 0] MUST produce distinct bind groups!
  const bg012 = table.getOrCreateBindGroup({ layout, slots: [0, 1, 2] });
  const bg102 = table.getOrCreateBindGroup({ layout, slots: [1, 0, 2] });
  const bg210 = table.getOrCreateBindGroup({ layout, slots: [2, 1, 0] });
  assert.ok(bg012 && bg102 && bg210);
  assert.notStrictEqual(bg012, bg102);
  assert.notStrictEqual(bg012, bg210);
  assert.notStrictEqual(bg102, bg210);
  assert.strictEqual(bg012.entries[0].resource.buffer, b1);
  assert.strictEqual(bg012.entries[1].resource.buffer, b2);
  assert.strictEqual(bg012.entries[2].resource.buffer, b3);
  assert.strictEqual(bg102.entries[0].resource.buffer, b2);
  assert.strictEqual(bg102.entries[1].resource.buffer, b1);
  assert.strictEqual(bg210.entries[0].resource.buffer, b3);
  assert.strictEqual(bg210.entries[2].resource.buffer, b1);

  // Repeated probes hit their exact ordered bind groups via zero-alloc fast path.
  assert.strictEqual(table.getOrCreateBindGroup({ layout, slots: [0, 1, 2] }), bg012);
  assert.strictEqual(table.getOrCreateBindGroup({ layout, slots: [1, 0, 2] }), bg102);
  assert.strictEqual(table.getOrCreateBindGroup({ layout, slots: [2, 1, 0] }), bg210);
  assert.equal(calls.createBindGroup, 3);

  // Out-of-range slot indices (negative, float, NaN, Infinity, >= maxSlots, > uint32 max).
  for (const badSlot of [-1, -100, 1.5, NaN, Infinity, 32, 33, 0x100000000]) {
    assert.throws(
      () => table.setSlot(badSlot, { kind: 'buffer', handle: 1 }),
      RangeError,
      `setSlot(${String(badSlot)}) must throw RangeError`
    );
    assert.equal(table.getSlot(badSlot), undefined);
    assert.equal(table.hasSlot(badSlot), false);
    assert.equal(table.clearSlot(badSlot), false);
    assert.equal(table.getSlotVersion(badSlot), 0);
    assert.equal(table.getBindGroupEntry(0, badSlot), null);
    assert.equal(table.getOrCreateBindGroup({ layout, slots: [badSlot] }), null);
  }

  // Invalid binding indices (negative, NaN, float, > uint32) must be rejected cleanly instead of coerced to 0!
  for (const badBinding of [-1, NaN, 1.5, Infinity, 0x100000000]) {
    assert.equal(
      table.getOrCreateBindGroup(layout, [{ binding: badBinding, kind: 'buffer', handle: 1 }]),
      null,
      `binding ${String(badBinding)} must be rejected`
    );
  }

  // Out-of-range offsets & payloadBytes in decodeCreateTexture2 & decodeCreateTexture2Into.
  const pkt = buildCreateTexture2Packet({ id: 7, width: 64, height: 64 });
  const scratch = codecMod.createCreateTexture2DecodeScratch();
  for (const [off, len] of [
    [-4, undefined],
    [1.5, undefined],
    [NaN, undefined],
    [Infinity, undefined],
    [41, undefined],
    [4, undefined], // only 36 bytes left < 40
    [0, -1],
    [0, NaN],
    [0, Infinity],
    [0, 39],
    [0, 41], // exceeds remaining view.byteLength
  ]) {
    const r1 = codecMod.decodeCreateTexture2(pkt, off, len);
    assert.ok(r1.error, `decodeCreateTexture2(${String(off)}, ${String(len)}) must return error`);
    const r2 = codecMod.decodeCreateTexture2Into(scratch, pkt, off, len);
    assert.ok(r2.error, `decodeCreateTexture2Into(${String(off)}, ${String(len)}) must return error`);
  }

  // normalizeBufferUploadView safely handles NaN / negative / Infinity offsets & sizes.
  const bytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  assert.equal(codecMod.normalizeBufferUploadView(bytes, NaN, 4).byteLength, 4);
  assert.equal(codecMod.normalizeBufferUploadView(bytes, -5, 4).byteLength, 4);
  assert.equal(codecMod.normalizeBufferUploadView(bytes, 0, NaN).byteLength, 0);
  assert.equal(codecMod.normalizeBufferUploadView(bytes, 0, -2).byteLength, 0);
  assert.equal(codecMod.normalizeBufferUploadView(bytes, 100, 4).byteLength, 0);
});

// =============================================================================
// 5. onDeviceLost(), reset(), destroy(), and late async in-flight batch race safety
// =============================================================================

test('#2419/#663 onDeviceLost(), reset(newDevice), 0-arg destroy(), and late onSubmittedWorkDone batch-pool race safety', async () => {
  const env1 = createMockDevice({ throwOnDestroy: true });
  const table = new ResourceTable(env1.device, { maxBindGroups: 16, deferDestroys: true });
  const layout1 = { kind: 'GPUBindGroupLayout', id: 'dev1-layout' };

  const b1 = table.createBuffer(1, { size: 256, usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST });
  const t1 = table.createTexture(2, { size: { width: 64, height: 64 }, format: 'rgba8unorm' });
  const tv20 = table.createTextureView(20, 2, { mipLevelCount: 1 });
  table.createSampler(3, { magFilter: 'linear' });
  table.createShaderModule(4, { code: '@vertex fn main() {}' });
  assert.ok(b1 && t1 && tv20);

  table.setSlot(0, { kind: 'buffer', handle: 1, offset: 0, size: 64 });
  table.setSlot(1, { kind: 'textureView', handle: 20 });
  const snapBeforeLoss = table.captureSlotVersions([0, 1]);
  const bufGenBeforeLoss = table.getResourceGeneration('buffer', 1);
  const slotVerBeforeLoss = table.getSlotVersion(0);

  const bg1 = table.getOrCreateBindGroup({ layout: layout1, slots: [0, 1] });
  assert.ok(bg1);
  const entryBeforeLoss = table._bindGroupCache.values().next().value;

  // Queue an async deferred destroy batch that has NOT resolved yet when device is lost!
  let resolveOldWork;
  const oldWorkPromise = new Promise((resolve) => {
    resolveOldWork = resolve;
  });
  table.beginFrame();
  const bTemp = table.createBuffer(99, { size: 64, usage: GPU_BUFFER_USAGE.UNIFORM });
  table.destroyBuffer(99);
  const endPromise = table.endFrame({
    onSubmittedWorkDone() {
      return oldWorkPromise;
    },
  });
  assert.equal(bTemp.destroyed, false);
  assert.equal(table.getStats().pendingDeferredDestroys, 1);

  // Trigger onDeviceLost() even though GPU object .destroy() throws on lost device!
  assert.doesNotThrow(() => table.onDeviceLost({ reason: 'destroyed', message: 'GPU reset' }));
  assert.equal(table.deviceLost, true);
  assert.equal(table.getStats().deviceLostCount, 1);
  assert.equal(table.getStats().liveHandles, 0);
  assert.equal(table.getStats().activeSlots, 0);
  assert.equal(table.getStats().cachedBindGroups, 0);
  assert.equal(table.getStats().pendingDeferredDestroys, 0);
  assert.equal(table.getStats().liveBufferBytes, 0);
  assert.equal(table.getStats().liveTextureBytes, 0);
  assert.equal(entryBeforeLoss.bindGroup, null);
  assert.equal(entryBeforeLoss.directResources, null);
  assert.equal(table.isResourceGenerationCurrent('buffer', 1, bufGenBeforeLoss), false);
  assert.equal(table.isSlotSnapshotValid(snapBeforeLoss), false);
  assert.ok(table.getSlotVersion(0) > slotVerBeforeLoss);
  assert.equal(table._fastBgSlots.every((s) => s === null), true);

  // Idempotent repeat onDeviceLost() call.
  assert.doesNotThrow(() => table.onDeviceLost('unknown'));
  assert.equal(table.getStats().deviceLostCount, 2);

  // Recover onto a brand-new WebGPU device via reset(newDevice).
  const env2 = createMockDevice();
  table.reset(env2.device);
  assert.equal(table.deviceLost, false);
  assert.equal(table.isDestroyed, false);
  assert.strictEqual(table.device, env2.device);

  // Allocate new resources on device 2 with identical IDs + start a new async deferred frame.
  const b1New = table.createBuffer(1, { size: 128, usage: GPU_BUFFER_USAGE.UNIFORM });
  assert.ok(table.getResourceGeneration('buffer', 1) > bufGenBeforeLoss);
  table.setSlot(0, { kind: 'buffer', handle: 1, offset: 0, size: 64 });
  assert.ok(table.getSlotVersion(0) > slotVerBeforeLoss);

  // Start a new deferred destroy batch on device 2 (which may reuse a pooled batch object).
  let resolveNewWork;
  const newWorkPromise = new Promise((resolve) => {
    resolveNewWork = resolve;
  });
  table.beginFrame();
  const b2Deferred = table.createBuffer(200, { size: 64, usage: GPU_BUFFER_USAGE.UNIFORM });
  table.destroyBuffer(200);
  const newEndPromise = table.endFrame({
    onSubmittedWorkDone() {
      return newWorkPromise;
    },
  });
  assert.equal(b2Deferred.destroyed, false);

  // Now resolve the STALE promise from device 1 -> MUST NOT touch device 2's in-flight batch!
  resolveOldWork();
  const staleRes = await endPromise;
  assert.equal(staleRes, 0);
  assert.equal(b2Deferred.destroyed, false, 'stale promise from pre-loss frame must NOT destroy new frame batch');
  assert.equal(b1New.destroyed, false);

  resolveNewWork();
  const newRes = await newEndPromise;
  assert.equal(newRes, 1);
  assert.equal(b2Deferred.destroyed, true);

  // 1-arg destroy(id) still destroys single resource handle (deferred while deferDestroys=true); 0-arg destroy() tears down entire table immediately.
  assert.equal(table.destroy(1), 1);
  assert.equal(b1New.destroyed, false);
  assert.equal(table.flushDeferredDestroys(), 1);
  assert.equal(b1New.destroyed, true);

  table.createBuffer(5, { size: 64, usage: GPU_BUFFER_USAGE.UNIFORM });
  table.destroy();
  assert.equal(table.isDestroyed, true);
  assert.equal(table.device, null);
  assert.equal(table.getStats().liveHandles, 0);
  assert.equal(table.getStats().cachedBindGroups, 0);
  // Idempotent 0-arg destroy().
  assert.doesNotThrow(() => table.destroy());

  // Standalone LRU state onDeviceLost() & reset() & destroy() parity.
  const standalone = lruMod.createStandaloneLruState({ maxBindGroups: 4 });
  standalone.buffers.set(1, { kind: 'GPUBuffer', destroyed: false });
  lruMod.advanceResourceGenerationOnTable(standalone, 'buffer', 1, true);
  lruMod.setBindGroupOnTable(standalone, 'bg-s', { id: 1 }, [['buffer', 1]]);
  assert.equal(standalone._bindGroupCache.size, 1);
  standalone.onDeviceLost('lost');
  assert.equal(standalone._deviceLost, true);
  assert.equal(standalone._bindGroupCache.size, 0);
  assert.equal(standalone.buffers.size, 0);
  standalone.destroy();
  assert.equal(standalone._destroyed, true);
});

// =============================================================================
// 6. Classic Web Worker (importScripts + globalThis.PlayGta6*) & Node CJS parity
// =============================================================================

test('#2419/#663 classic Web Worker VM importScripts & Node CommonJS export parity for hardened resource table modules', () => {
  // Node CommonJS frozen exports check.
  assert.equal(Object.isFrozen(codecMod), true);
  assert.equal(Object.isFrozen(lruMod), true);
  assert.equal(Object.isFrozen(rtMod), true);
  assert.equal(typeof codecMod.decodeCreateTexture2Into, 'function');
  assert.equal(typeof codecMod.createCreateTexture2DecodeScratch, 'function');
  assert.equal(typeof codecMod.extractExtraViewKeyOnly, 'function');
  assert.equal(typeof lruMod.onDeviceLostOnTable, 'function');
  assert.equal(typeof lruMod.invalidateBindGroupsForSlotOnTable, 'function');
  assert.equal(typeof lruMod.recordOverflowSlotTombstoneOnTable, 'function');
  assert.equal(typeof ResourceTable.prototype.reset, 'function');
  assert.equal(typeof ResourceTable.prototype.onDeviceLost, 'function');

  // Classic Web Worker VM loading via importScripts (including double-load idempotency).
  const imported = [];
  const workerVm = createClassicWorkerVm();
  workerVm.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      runScriptInVm(workerVm, path.resolve(workersDir, rel));
    }
  };

  runScriptInVm(workerVm, path.join(workersDir, 'resource_table.js'));
  assert.ok(imported.includes('./resource_table_codec.js'));
  assert.ok(imported.includes('./resource_table_lru.js'));
  assert.ok(workerVm.PlayGta6ResourceTableCodec);
  assert.ok(workerVm.PlayGta6ResourceTableLru);
  assert.ok(workerVm.PlayGta6ResourceTable);

  // Double importScripts safety.
  assert.doesNotThrow(() => {
    workerVm.importScripts(
      './resource_table_codec.js',
      './resource_table_lru.js',
      './resource_table.js'
    );
  });

  // Exercise 3D-world churn, bounds checking, and onDeviceLost/reset inside the classic Worker VM.
  const { device } = createMockDevice();
  const { device: device2 } = createMockDevice();
  const WorkerRT = workerVm.PlayGta6ResourceTable.ResourceTable;
  const vmTable = new WorkerRT(device, { maxBindGroups: 4, maxSlots: 16 });
  const vmLayout = { kind: 'GPUBindGroupLayout', id: 'vm-3d' };

  vmTable.createBuffer(1, { size: 64, usage: workerVm.PlayGta6ResourceTable.GPU_BUFFER_USAGE.UNIFORM });
  vmTable.setSlot(0, { kind: 'buffer', handle: 1, offset: 0, size: 64 });
  assert.throws(() => vmTable.setSlot(16, { kind: 'buffer', handle: 1 }), workerVm.RangeError);

  const vmBg = vmTable.getOrCreateBindGroup({ layout: vmLayout, slots: [0] });
  assert.ok(vmBg);
  assert.strictEqual(vmTable.getOrCreateBindGroup({ layout: vmLayout, slots: [0] }), vmBg);
  assert.equal(vmTable.getStats().zeroAllocKeyHits, 1);

  vmTable.onDeviceLost('worker-device-lost');
  assert.equal(vmTable.deviceLost, true);
  assert.equal(vmTable.getStats().cachedBindGroups, 0);
  assert.equal(vmTable.getStats().activeSlots, 0);

  vmTable.reset(device2);
  assert.equal(vmTable.deviceLost, false);
  vmTable.destroy();
  assert.equal(vmTable.isDestroyed, true);
});
