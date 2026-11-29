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

const CODEC_PATH = path.join(workersDir, 'resource_table_codec.js');
const LRU_PATH = path.join(workersDir, 'resource_table_lru.js');
const RESOURCE_TABLE_PATH = path.join(workersDir, 'resource_table.js');

function createClassicWorkerVm(extraGlobals = {}) {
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
    ...extraGlobals,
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

function createMockDevice({ supportsBc = true } = {}) {
  let nextId = 1;
  const calls = {
    createBuffer: [],
    writeBuffer: [],
    createTexture: [],
    createSampler: [],
    createShaderModule: [],
    createBindGroup: [],
  };
  const device = {
    features: new Set(supportsBc ? ['texture-compression-bc'] : []),
    queue: {
      writeBuffer(buffer, bufferOffset, data) {
        calls.writeBuffer.push({ buffer, bufferOffset, byteLength: data.byteLength });
      },
    },
    createBuffer(desc) {
      calls.createBuffer.push(desc);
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
        },
      };
    },
    createTexture(desc) {
      calls.createTexture.push(desc);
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
            textureId: tex.id,
            viewDesc: viewDesc || null,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
        },
      };
      return tex;
    },
    createSampler(desc) {
      calls.createSampler.push(desc);
      return { id: nextId++, kind: 'GPUSampler', desc, destroyed: false };
    },
    createShaderModule(desc) {
      calls.createShaderModule.push(desc);
      return { id: nextId++, kind: 'GPUShaderModule', desc, destroyed: false };
    },
    createBindGroup(desc) {
      calls.createBindGroup.push(desc);
      return {
        id: nextId++,
        kind: 'GPUBindGroup',
        layout: desc.layout,
        entries: desc.entries,
        label: desc.label,
      };
    },
  };
  return { device, calls };
}

test('UMD dual loading: codec, lru, and resource_table load standalone in Node, ESM, and classic Worker VMs with double importScripts safety and zero global leaks', async () => {
  assert.strictEqual(globalThis.PlayGta6ResourceTableCodec, codecMod);
  assert.strictEqual(globalThis.PlayGta6ResourceTableLru, lruMod);
  assert.strictEqual(globalThis.PlayGta6ResourceTable, rtMod);
  assert.equal(Object.isFrozen(codecMod), true);
  assert.equal(Object.isFrozen(lruMod), true);
  assert.equal(Object.isFrozen(rtMod), true);

  // ESM named-export interop preserves exact === identity across all three modules.
  const esmCodec = await import('../web/workers/resource_table_codec.js');
  const esmLru = await import('../web/workers/resource_table_lru.js');
  const esmRt = await import('../web/workers/resource_table.js');
  assert.strictEqual(esmCodec.computeBindGroupHashFast, codecMod.computeBindGroupHashFast);
  assert.strictEqual(esmCodec.canonicalizeTextureViewDescriptorKey, codecMod.canonicalizeTextureViewDescriptorKey);
  assert.strictEqual(esmLru.initLruAndLifecycleState, lruMod.initLruAndLifecycleState);
  assert.strictEqual(esmLru.getOrCreateBindGroupOnTable, lruMod.getOrCreateBindGroupOnTable);
  assert.strictEqual(esmRt.ResourceTable, rtMod.ResourceTable);
  assert.strictEqual(esmRt.GpuResourceTable, rtMod.ResourceTable);
  assert.strictEqual(esmRt.computeBindGroupHashFast, codecMod.computeBindGroupHashFast);

  // Zero ES module syntax in all three classic-worker scripts.
  for (const filePath of [CODEC_PATH, LRU_PATH, RESOURCE_TABLE_PATH]) {
    const src = fs.readFileSync(filePath, 'utf8');
    assert.ok(
      !/^\s*(import|export)\b/m.test(src),
      `${path.basename(filePath)} must not use ES module syntax`
    );
  }

  // 1. Standalone classic Worker VM for resource_table_codec.js (no require, no importScripts).
  const codecVm = createClassicWorkerVm();
  runScriptInVm(codecVm, CODEC_PATH);
  assert.ok(codecVm.PlayGta6ResourceTableCodec);
  assert.equal(typeof codecVm.PlayGta6ResourceTableCodec.computeBindGroupHashFast, 'function');
  assert.equal(typeof codecVm.PlayGta6ResourceTableCodec.canonicalizeTextureViewDescriptorKey, 'function');
  assert.equal(typeof codecVm.PlayGta6ResourceTableCodec.canonicalizeSlotDescriptorKey, 'function');
  assert.equal(typeof codecVm.PlayGta6ResourceTableCodec.sanitizeTextureDescriptor, 'function');
  // Zero leaked internal identifiers.
  assert.equal(codecVm.CREATE_TEXTURE2_OPCODE, undefined);
  assert.equal(codecVm.computeBindGroupHashFast, undefined);
  assert.equal(codecVm.GPU_BUFFER_USAGE, undefined);
  // Double-load safety and no top-level const collisions.
  assert.doesNotThrow(() => runScriptInVm(codecVm, CODEC_PATH));
  assert.doesNotThrow(() => {
    vm.runInContext(
      'const CREATE_TEXTURE2_OPCODE = 1; function computeBindGroupHashFast() {}',
      codecVm
    );
  });

  // 2. Standalone classic Worker VM for resource_table_lru.js (with importScripts auto-loading codec).
  const lruImported = [];
  const lruVm = createClassicWorkerVm();
  lruVm.importScripts = (...urls) => {
    for (const rel of urls) {
      lruImported.push(rel);
      runScriptInVm(lruVm, path.resolve(workersDir, rel));
    }
  };
  runScriptInVm(lruVm, LRU_PATH);
  assert.ok(lruImported.includes('./resource_table_codec.js'));
  assert.ok(lruVm.PlayGta6ResourceTableCodec);
  assert.ok(lruVm.PlayGta6ResourceTableLru);
  assert.equal(typeof lruVm.PlayGta6ResourceTableLru.createStandaloneLruState, 'function');
  assert.equal(typeof lruVm.PlayGta6ResourceTableLru.getOrCreateBindGroupOnTable, 'function');
  assert.equal(lruVm.DEFAULT_MAX_BIND_GROUPS, undefined);
  assert.equal(lruVm.initLruAndLifecycleState, undefined);
  assert.doesNotThrow(() => runScriptInVm(lruVm, LRU_PATH));

  // 3. Combined classic Worker VM loading resource_table.js via real importScripts + double importScripts.
  const imported = [];
  const combinedVm = createClassicWorkerVm();
  combinedVm.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      runScriptInVm(combinedVm, path.resolve(workersDir, rel));
    }
  };
  runScriptInVm(combinedVm, RESOURCE_TABLE_PATH);

  assert.ok(
    imported.includes('./resource_table_codec.js'),
    'resource_table.js must auto-load ./resource_table_codec.js'
  );
  assert.ok(
    imported.includes('./resource_table_lru.js'),
    'resource_table.js must auto-load ./resource_table_lru.js'
  );
  assert.ok(combinedVm.PlayGta6ResourceTableCodec);
  assert.ok(combinedVm.PlayGta6ResourceTableLru);
  assert.ok(combinedVm.PlayGta6ResourceTable);

  // Exact === identity inside classic Worker VM.
  for (const key of [
    'CREATE_TEXTURE2_OPCODE',
    'GPU_BUFFER_USAGE',
    'GPU_TEXTURE_USAGE',
    'TEXTURE_FORMAT_NAMES',
    'BC_TEXTURE_FORMATS',
    'isBcFormat',
    'estimateTextureByteSize',
    'isViewDimensionCompatible',
    'computeBindGroupHashFast',
    'canonicalizeTextureViewDescriptorKey',
    'canonicalizeSlotDescriptorKey',
    'sanitizeTextureDescriptor',
    'decodeCreateTexture2',
    'alignBufferSize',
    'padBufferUploadData',
  ]) {
    assert.strictEqual(
      combinedVm.PlayGta6ResourceTable[key],
      combinedVm.PlayGta6ResourceTableCodec[key],
      `VM export ${key} must preserve exact === identity`
    );
  }

  // Double importScripts of all three modules must succeed cleanly without re-declaration errors.
  const countBefore = imported.length;
  assert.doesNotThrow(() => {
    combinedVm.importScripts(
      './resource_table_codec.js',
      './resource_table_lru.js',
      './resource_table.js'
    );
  });
  assert.equal(imported.length, countBefore + 3);
  assert.strictEqual(
    combinedVm.PlayGta6ResourceTable.computeBindGroupHashFast,
    combinedVm.PlayGta6ResourceTableCodec.computeBindGroupHashFast
  );

  // Live ResourceTable instantiation and usage inside the classic Worker VM.
  const { device } = createMockDevice();
  const vmTable = new combinedVm.PlayGta6ResourceTable.ResourceTable(device, { maxBindGroups: 4 });
  const vmLayout = { id: 'L0' };
  vmTable.createBuffer(1, { size: 30, usage: combinedVm.PlayGta6ResourceTable.GPU_BUFFER_USAGE.UNIFORM });
  assert.equal(vmTable.getBufferMeta(1).alignedSize, 32);
  const bg = vmTable.getOrCreateBindGroup(vmLayout, [{ binding: 0, kind: 'buffer', handle: 1 }]);
  assert.ok(bg);
  assert.strictEqual(
    vmTable.getOrCreateBindGroup(vmLayout, [{ binding: 0, kind: 'buffer', handle: 1 }]),
    bg
  );
  assert.equal(vmTable.getStats().zeroAllocKeyHits, 1);
});

test('Exact === export identity across resource_table.js, resource_table_codec.js, resource_table_lru.js, and ResourceTable statics', () => {
  const sharedCodecKeys = [
    'CREATE_TEXTURE2_OPCODE',
    'CREATE_TEXTURE2_PAYLOAD_BYTES',
    'MAX_TEXTURE_VIEW_FORMATS',
    'GPU_BUFFER_USAGE',
    'GPU_TEXTURE_USAGE',
    'V1_TEXTURE_FORMAT_NAMES',
    'TEXTURE_FORMAT_NAMES',
    'TEXTURE_DIMENSION_NAMES',
    'BC_TEXTURE_FORMATS',
    'BC_FALLBACK_FORMAT',
    'TEXTURE_COMPRESSION_BC_FEATURE',
    'BUFFER_ALIGNMENT_BYTES',
    'UNIFORM_BUFFER_MIN_BYTES',
    'DEFAULT_MAX_WRITE_CHUNK_BYTES',
    'DEFAULT_FAST_SLOT_CAPACITY',
    'DEFAULT_MAX_BIND_GROUPS',
    'DEFAULT_FAST_BIND_GROUP_BUCKETS',
    'isBcFormat',
    'estimateTextureByteSize',
    'isViewDimensionCompatible',
    'deviceSupportsBc',
    'computeMaxMipLevels',
    'clampMipLevelCount',
    'clampSampleCount',
    'alignBcDimension',
    'alignBufferSize',
    'padBufferUploadData',
    'decodeCreateTexture2',
    'sanitizeTextureDescriptor',
    'computeBindGroupHashFast',
    'canonicalizeTextureViewDescriptorKey',
    'canonicalizeSlotDescriptorKey',
  ];

  for (const key of sharedCodecKeys) {
    assert.ok(Object.prototype.hasOwnProperty.call(rtMod, key), `resource_table.js missing export ${key}`);
    assert.ok(Object.prototype.hasOwnProperty.call(codecMod, key), `resource_table_codec.js missing export ${key}`);
    assert.strictEqual(rtMod[key], codecMod[key], `export ${key} must be === identical`);
  }

  // LRU defaults match across all three modules.
  assert.strictEqual(rtMod.DEFAULT_MAX_BIND_GROUPS, lruMod.DEFAULT_MAX_BIND_GROUPS);
  assert.strictEqual(rtMod.DEFAULT_FAST_BIND_GROUP_BUCKETS, lruMod.DEFAULT_FAST_BIND_GROUP_BUCKETS);

  // ResourceTable static aliases preserve exact === identity.
  assert.strictEqual(rtMod.GpuResourceTable, rtMod.ResourceTable);
  assert.strictEqual(
    rtMod.ResourceTable.isViewDimensionCompatible,
    codecMod.isViewDimensionCompatible
  );
  assert.strictEqual(
    rtMod.ResourceTable.canonicalizeTextureViewDescriptorKey,
    codecMod.canonicalizeTextureViewDescriptorKey
  );
  assert.strictEqual(
    rtMod.ResourceTable.canonicalizeSlotDescriptorKey,
    codecMod.canonicalizeSlotDescriptorKey
  );
});

test('resource_table_codec.js descriptor keying, hashing, and normalization run with ZERO JSON.stringify calls', () => {
  const origStringify = JSON.stringify;
  JSON.stringify = () => {
    throw new Error('JSON.stringify must NEVER be called on resource_table_codec hot paths');
  };

  try {
    // Texture view descriptor canonicalization: order-independent, case-insensitive, collision-free.
    assert.equal(codecMod.canonicalizeTextureViewDescriptorKey(null), 'tv:default');
    assert.equal(codecMod.canonicalizeTextureViewDescriptorKey({}), 'tv:default');
    assert.equal(
      codecMod.canonicalizeTextureViewDescriptorKey({ baseMipLevel: 0, baseArrayLayer: 0 }),
      'tv:default'
    );

    const tvKeyA = codecMod.canonicalizeTextureViewDescriptorKey({
      format: 'RGBA8UNORM',
      dimension: '2D-Array',
      aspect: 'ALL',
      baseMipLevel: 1,
      mipLevelCount: 4,
      baseArrayLayer: 2,
      arrayLayerCount: 6,
      usage: 0x04,
      extraB: 'x|y:z',
      extraA: [-0, 0, 12n, new Uint8Array(4)],
    });
    const tvKeyB = codecMod.canonicalizeTextureViewDescriptorKey({
      extraA: [-0, 0, 12n, new Uint8Array(4)],
      extraB: 'x|y:z',
      usage: 4,
      arrayLayerCount: 6,
      baseArrayLayer: 2,
      mipLevelCount: 4,
      baseMipLevel: 1,
      aspect: 'all',
      dimension: '2d-array',
      format: 'rgba8unorm',
    });
    assert.equal(tvKeyA, tvKeyB);

    // Delimiter / sign collision resistance.
    const negZeroKey = codecMod.canonicalizeTextureViewDescriptorKey({ tag: -0 });
    const posZeroKey = codecMod.canonicalizeTextureViewDescriptorKey({ tag: 0 });
    assert.notEqual(negZeroKey, posZeroKey);

    const splitA = codecMod.canonicalizeTextureViewDescriptorKey({ a: '1,k1:b=s1:2' });
    const splitB = codecMod.canonicalizeTextureViewDescriptorKey({ a: '1', b: '2' });
    assert.notEqual(splitA, splitB);

    // Slot descriptor canonicalization: flat vs nested viewParams produce identical keys.
    const flatSlot = codecMod.canonicalizeSlotDescriptorKey({
      kind: 'Texture',
      handle: 42,
      format: 'RGBA16FLOAT',
      baseMipLevel: 2,
      mipLevelCount: 3,
      swizzle: 'rgba',
    });
    const nestedSlot = codecMod.canonicalizeSlotDescriptorKey(
      { kind: 'texture', id: 42, view: { format: 'rgba16float', mipLevelCount: 3, baseMipLevel: 2, swizzle: 'rgba' } }
    );
    const argSlot = codecMod.canonicalizeSlotDescriptorKey(42, {
      kind: 'gputexture',
      viewParams: { format: 'rgba16float', baseMipLevel: 2, mipLevelCount: 3, swizzle: 'rgba' },
    });
    assert.equal(flatSlot, nestedSlot);
    assert.equal(flatSlot, argSlot);

    // Fast 64-bit bind-group hashing determinism & sensitivity.
    const pair1 = new Uint32Array(2);
    const pair2 = new Uint32Array(2);
    const h1 = codecMod.computeBindGroupHashFast(
      7,
      2,
      new Uint32Array([0, 1]),
      new Uint32Array([10, 20]),
      new Uint32Array([3, 5]),
      pair1,
      new Uint8Array([1, 2]),
      new Float64Array([256, 0]),
      new Float64Array([512, -1])
    );
    const h2 = codecMod.computeBindGroupHashFast(
      7,
      2,
      [0, 1],
      [10, 20],
      [3, 5],
      pair2,
      [1, 2],
      [256, 0],
      [512, -1]
    );
    assert.equal(h1, h2);
    assert.deepEqual([...pair1], [...pair2]);

    const hDiffGen = codecMod.computeBindGroupHashFast(
      7,
      2,
      [0, 1],
      [10, 20],
      [4, 5],
      pair2,
      [1, 2],
      [256, 0],
      [512, -1]
    );
    assert.notEqual(h1, hDiffGen);

    // Format / usage / alignment / descriptor sanitization helpers.
    const uniformAligned = codecMod.alignBufferSize(3, codecMod.GPU_BUFFER_USAGE.UNIFORM);
    assert.equal(uniformAligned.alignedSize, 16);
    assert.equal(uniformAligned.padded, true);
    assert.equal(uniformAligned.isUniform, true);

    const largeAligned = codecMod.alignBufferSize(3 * 1024 * 1024 * 1024 + 1, codecMod.GPU_BUFFER_USAGE.STORAGE);
    assert.equal(largeAligned.alignedSize, 3 * 1024 * 1024 * 1024 + 4);

    const noBcDevice = { features: new Set() };
    const sanitized = codecMod.sanitizeTextureDescriptor(
      {
        size: { width: 5, height: 7, depthOrArrayLayers: 1 },
        format: 'bc7-rgba-unorm',
        mipLevelCount: 99,
        sampleCount: 4,
        viewFormats: ['bc7-rgba-unorm-srgb'],
      },
      noBcDevice
    );
    assert.equal(sanitized.bcFormatFallback, true);
    assert.equal(sanitized.effectiveFormat, 'rgba8unorm');
    assert.equal(sanitized.mipClamped, true);
    assert.equal(sanitized.descriptor.mipLevelCount, 3);
    assert.equal(sanitized.sampleClamped, true);
    assert.equal(sanitized.descriptor.sampleCount, 1);
    assert.deepEqual(sanitized.descriptor.viewFormats, ['rgba8unorm-srgb']);

    // Scratch parsers write every field cleanly without allocating containers.
    const slotScratch = codecMod.createSlotDescriptorScratch();
    codecMod.parseSlotDescriptorInto(slotScratch, {
      kind: 'buffer',
      handle: 9,
      offset: 64,
      size: 128,
    });
    assert.equal(slotScratch.kind, 'buffer');
    assert.equal(slotScratch.handle, 9);
    assert.equal(slotScratch.offset, 64);
    assert.equal(slotScratch.size, 128);
    // Subsequent parse overwrites previous fields cleanly (no stale leak).
    codecMod.parseSlotDescriptorInto(slotScratch, { kind: 'sampler', handle: 3 });
    assert.equal(slotScratch.kind, 'sampler');
    assert.equal(slotScratch.handle, 3);
    assert.equal(slotScratch.offset, 0);
    assert.equal(slotScratch.size, undefined);
  } finally {
    JSON.stringify = origStringify;
  }
});

test('resource_table_lru.js standalone generation tracking, bounded LRU eviction, and deferred destruction parity', async () => {
  const state = lruMod.createStandaloneLruState({ maxBindGroups: 2, deferDestroys: false });

  // 1. Monotonic generation tracking & parent-child textureView lineage.
  const b1 = { kind: 'GPUBuffer', destroyed: false, destroy() { this.destroyed = true; } };
  const t1 = { kind: 'GPUTexture', destroyed: false, destroy() { this.destroyed = true; } };
  const tv10 = { kind: 'GPUTextureView', destroyed: false };
  state.buffers.set(1, b1);
  state.textures.set(2, t1);
  state.textureViews.set(10, tv10);

  const gBuf = lruMod.advanceResourceGenerationOnTable(state, 'buffer', 1, true);
  const gTex = lruMod.advanceResourceGenerationOnTable(state, 'texture', 2, true);
  lruMod.linkTextureViewParentOnTable(state, 10, 2);
  const gView = lruMod.advanceResourceGenerationOnTable(state, 'textureView', 10, true);
  lruMod.trackObjectOriginOnTable(state, b1, 'buffer', 1, gBuf);
  lruMod.trackObjectOriginOnTable(state, tv10, 'textureView', 10, gView, 2, gTex);

  assert.equal(lruMod.getResourceGenerationOnTable(state, 'buffer', 1), gBuf);
  assert.equal(lruMod.isResourceGenerationCurrentOnTable(state, 'buffer', 1, gBuf), true);
  assert.equal(lruMod.isResourceGenerationCurrentOnTable(state, 'buffer', 1, gBuf + 1), false);

  // 2. Bounded LRU cache with recency refresh and exact victim eviction.
  const bgA = { id: 'bgA' };
  const bgB = { id: 'bgB' };
  const bgC = { id: 'bgC' };

  assert.equal(lruMod.setBindGroupOnTable(state, 'kA', bgA, [['buffer', 1]]), true);
  assert.equal(lruMod.setBindGroupOnTable(state, 'kB', bgB, [['textureView', 10]]), true);
  // Touch kA so kB becomes LRU victim.
  assert.strictEqual(lruMod.getBindGroupOnTable(state, 'kA'), bgA);
  assert.equal(lruMod.setBindGroupOnTable(state, 'kC', bgC, [['buffer', 1]]), true);

  assert.equal(lruMod.hasBindGroupOnTable(state, 'kB'), false);
  assert.equal(lruMod.hasBindGroupOnTable(state, 'kA'), true);
  assert.equal(lruMod.hasBindGroupOnTable(state, 'kC'), true);
  assert.equal(state._lruBindGroupEvictions, 1);

  // 3. Stale invalidation when buffer generation advances.
  const gBuf2 = lruMod.advanceResourceGenerationOnTable(state, 'buffer', 1, false);
  assert.ok(gBuf2 > gBuf);
  assert.equal(lruMod.isResourceGenerationCurrentOnTable(state, 'buffer', 1, gBuf), false);
  const evicted = lruMod.invalidateBindGroupsForResourceOnTable(state, 'buffer', 1);
  assert.equal(evicted, 2);
  assert.equal(state._staleBindGroupEvictions, 2);
  assert.equal(state._bindGroupCache.size, 0);

  // 4. Parent texture invalidation cascades to child textureView bind groups.
  lruMod.setBindGroupOnTable(state, 'kView', bgB, [['textureView', 10]]);
  const meta = lruMod.getBindGroupMetaOnTable(state, 'kView');
  assert.equal(meta.valid, true);
  assert.equal(meta.stamps.length, 2); // textureView:10 + parent texture:2
  const parentEvicted = lruMod.invalidateBindGroupsForResourceOnTable(state, 'texture', 2);
  assert.equal(parentEvicted, 1);
  assert.equal(lruMod.hasBindGroupOnTable(state, 'kView'), false);

  // 5. Mid-frame deferred destruction with async onSubmittedWorkDone() & byte accounting.
  state._deferredResourceBytes.set(b1, 2048);
  state._deferredResourceBytes.set(t1, 8192);
  lruMod.beginFrameOnTable(state);
  assert.equal(lruMod.destroyOrDeferOnTable(state, b1, 'buffer'), false);
  assert.equal(lruMod.destroyOrDeferOnTable(state, t1, 'texture'), false);
  // Duplicate defer is a no-op.
  assert.equal(lruMod.destroyOrDeferOnTable(state, b1, 'buffer'), false);
  assert.equal(b1.destroyed, false);
  assert.equal(t1.destroyed, false);
  assert.equal(lruMod.getPendingDeferredDestroyCountOnTable(state), 2);
  assert.equal(lruMod.getMemoryStatsOnTable(state).pendingDeferredDestroyBytes, 10240);

  let resolveWork;
  const workDonePromise = new Promise((resolve) => {
    resolveWork = resolve;
  });
  const endPromise = lruMod.endFrameOnTable(state, {
    onSubmittedWorkDone() {
      return workDonePromise;
    },
  });
  assert.equal(b1.destroyed, false);
  assert.equal(lruMod.getPendingDeferredDestroyCountOnTable(state), 2);
  resolveWork();
  const destroyedCount = await endPromise;
  assert.equal(destroyedCount, 2);
  assert.equal(b1.destroyed, true);
  assert.equal(t1.destroyed, true);
  assert.equal(state._destroyedBuffers, 1);
  assert.equal(state._destroyedTextures, 1);
  assert.equal(lruMod.getPendingDeferredDestroyCountOnTable(state), 0);
  assert.equal(lruMod.getMemoryStatsOnTable(state).pendingDeferredDestroyBytes, 0);
});

test('ResourceTable end-to-end parity: fast-probe bind groups, LRU eviction, slot elision, and deferred destroy without JSON.stringify', () => {
  const { device, calls } = createMockDevice();
  const table = new rtMod.ResourceTable(device, { maxBindGroups: 3 });
  const layout = { kind: 'GPUBindGroupLayout', id: 'main' };

  const origStringify = JSON.stringify;
  JSON.stringify = () => {
    throw new Error('JSON.stringify must not run on ResourceTable hot paths');
  };

  try {
    table.createBuffer(1, { size: 64, usage: rtMod.GPU_BUFFER_USAGE.UNIFORM });
    table.createBuffer(2, { size: 64, usage: rtMod.GPU_BUFFER_USAGE.UNIFORM });
    table.createBuffer(3, { size: 64, usage: rtMod.GPU_BUFFER_USAGE.UNIFORM });
    table.createBuffer(4, { size: 64, usage: rtMod.GPU_BUFFER_USAGE.UNIFORM });
    table.createTexture(10, { size: { width: 32, height: 32 }, format: 'rgba8unorm' });
    table.createSampler(20, {});

    // Slot no-op write elision.
    assert.equal(table.setSlot(0, { kind: 'buffer', handle: 1, offset: 0, size: 64 }), true);
    assert.equal(table.setSlot(0, { kind: 'buffer', handle: 1, offset: 0, size: 64 }), false);
    assert.equal(table.getStats().elidedNoOpWrites, 1);

    // Fill LRU cache (cap 3) and verify zero-alloc steady-state hits.
    const e1 = [{ binding: 0, kind: 'buffer', handle: 1 }, { binding: 1, kind: 'texture', handle: 10 }];
    const e2 = [{ binding: 0, kind: 'buffer', handle: 2 }, { binding: 1, kind: 'sampler', handle: 20 }];
    const e3 = [{ binding: 0, kind: 'buffer', handle: 3 }];
    const e4 = [{ binding: 0, kind: 'buffer', handle: 4 }];

    const bg1 = table.getOrCreateBindGroup(layout, e1);
    const bg2 = table.getOrCreateBindGroup(layout, e2);
    const bg3 = table.getOrCreateBindGroup(layout, e3);
    assert.strictEqual(table.getOrCreateBindGroup(layout, e1), bg1);
    assert.equal(table.getStats().zeroAllocKeyHits, 1);

    // Inserting 4th evicts bg2 (LRU since bg1 was touched).
    const bg4 = table.getOrCreateBindGroup(layout, e4);
    assert.ok(bg4);
    assert.equal(table.getStats().lruBindGroupEvictions, 1);
    assert.equal(table.getStats().cachedBindGroups, 3);
    assert.strictEqual(table.getOrCreateBindGroup(layout, e1), bg1);
    assert.strictEqual(table.getOrCreateBindGroup(layout, e3), bg3);
    assert.equal(calls.createBindGroup.length, 4);

    // Replacing buffer 1 during a frame defers old buffer destroy and invalidates bg1.
    const oldBuf1 = table.getBuffer(1);
    table.beginFrame();
    table.createBuffer(1, { size: 128, usage: rtMod.GPU_BUFFER_USAGE.UNIFORM });
    assert.equal(oldBuf1.destroyed, false);
    assert.equal(table.getStats().staleBindGroupEvictions, 1);
    const bg1New = table.getOrCreateBindGroup(layout, e1);
    assert.notStrictEqual(bg1New, bg1);

    // End frame synchronously destroys oldBuf1.
    assert.equal(table.endFrame(), 1);
    assert.equal(oldBuf1.destroyed, true);
  } finally {
    JSON.stringify = origStringify;
  }
});

test('Architecture guardrail: resource_table.js is substantially reduced and delegates to codec & lru modules', () => {
  const rtLines = fs.readFileSync(RESOURCE_TABLE_PATH, 'utf8').split('\n').length;
  const codecLines = fs.readFileSync(CODEC_PATH, 'utf8').split('\n').length;
  const lruLines = fs.readFileSync(LRU_PATH, 'utf8').split('\n').length;

  assert.ok(
    rtLines < 2500,
    `expected resource_table.js to be slimmed below 2,500 lines, got ${rtLines}`
  );
  assert.ok(
    codecLines > 500,
    `expected cohesive resource_table_codec.js extraction, got ${codecLines} lines`
  );
  assert.ok(
    lruLines > 500,
    `expected cohesive resource_table_lru.js extraction, got ${lruLines} lines`
  );
});
