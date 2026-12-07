// Unit & fast-path verification tests for web/workers/bind_group_packet_codec.js and
// web/workers/bind_group_remap_picker.js (Builder F4 — SetBindGroup2 & auto-remap hot paths).

import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKERS_DIR = path.resolve(__dirname, '..', 'web', 'workers');
const require = createRequire(import.meta.url);

const enums = require(path.join(WORKERS_DIR, 'wgpu_enum_tables.js'));
const codec = require(path.join(WORKERS_DIR, 'bind_group_packet_codec.js'));
const remapPicker = require(path.join(WORKERS_DIR, 'bind_group_remap_picker.js'));

const {
  GPU_BUFFER_USAGE_UNIFORM,
  GPU_BUFFER_USAGE_STORAGE,
  GPU_TEXTURE_USAGE_TEXTURE_BINDING,
  GPU_TEXTURE_USAGE_STORAGE_BINDING,
} = enums;

function makeSetBindGroup2View(groupIndex, bindGroupId, dynOffsets = []) {
  const bytes = 16 + dynOffsets.length * 4;
  const buf = new ArrayBuffer(bytes);
  const view = new DataView(buf);
  view.setUint32(0, groupIndex >>> 0, true);
  view.setUint32(4, bindGroupId >>> 0, true);
  view.setUint32(8, dynOffsets.length >>> 0, true);
  view.setUint32(12, 0, true);
  for (let i = 0; i < dynOffsets.length; i += 1) {
    view.setUint32(16 + i * 4, dynOffsets[i] >>> 0, true);
  }
  return view;
}

function createMockHandler(opts = {}) {
  const minUniformAlign = opts.minUniformAlign ?? 256;
  const minStorageAlign = opts.minStorageAlign ?? 32;
  const maxUniformBindingSize = opts.maxUniformBindingSize ?? 65536;
  const maxStorageBindingSize = opts.maxStorageBindingSize ?? 134217728;
  const dynPool = [];
  let dynPoolUsed = 0;
  let createdBgSeq = 0;
  const device = {
    limits: {
      minUniformBufferOffsetAlignment: minUniformAlign,
      minStorageBufferOffsetAlignment: minStorageAlign,
      maxUniformBufferBindingSize: maxUniformBindingSize,
      maxStorageBufferBindingSize: maxStorageBindingSize,
    },
    createBindGroup(desc) {
      createdBgSeq += 1;
      return {
        id: createdBgSeq,
        destroyed: false,
        layout: desc.layout,
        entries: desc.entries.map((e) => ({ binding: e.binding, resource: e.resource })),
      };
    },
    createBuffer(desc) {
      return { size: desc.size, usage: desc.usage, destroyed: false };
    },
    createTexture(desc) {
      const tex = {
        ...desc,
        destroyed: false,
        createView(vd = {}) {
          return { texture: tex, viewDesc: vd, destroyed: false };
        },
      };
      return tex;
    },
    createSampler(desc = {}) {
      return { desc, destroyed: false, isSampler: true };
    },
  };
  const proc = {
    bindGroups: new Map(),
    buffers: new Map(),
    textures: new Map(),
    samplers: new Map(),
    _bufferMeta: new Map(),
    _textureMeta: new Map(),
    _passCommands: [],
    _resourceMutationEpochTracked: opts.trackEpoch === true,
    _resourceMutationEpoch: 1,
  };
  const warnings = [];
  const handler = {
    device,
    processor: proc,
    _cachedDeviceGeneration: 1,
    _destroyedDummyObjects: new WeakSet(),
    bindGroupLayouts: new Map(),
    bindGroupDescriptors: new Map(),
    remappedBindGroups: new Map(),
    _remappedBgKeysByBindGroupId: new Map(),
    dummies: new Map(),
    telemetry: {
      dynamicOffsetClamps: 0,
      dynamicOffsetRemaps: 0,
      staleBindGroupRebuilds: 0,
      unknownBindGroupErrors: 0,
      fallbackSamplersBound: 0,
      rtArenaGroup3Binds: 0,
      undersizedBufferZeroPads: 0,
    },
    _warnings: warnings,
    _recordTelemetryWarningOnce(key, msg) {
      warnings.push({ key, msg });
    },
    _invalidateRemappedBindGroupsForBindGroup() {},
    _acquireDynamicOffsetsArray(count) {
      const idx = dynPoolUsed;
      dynPoolUsed += 1;
      let arr;
      if (idx < dynPool.length) {
        arr = dynPool[idx];
        arr.length = count;
      } else {
        arr = new Array(count);
        dynPool.push(arr);
      }
      return arr;
    },
    _resetFramePool() {
      dynPoolUsed = 0;
    },
    _getDynPoolStats() {
      return { allocated: dynPool.length, used: dynPoolUsed };
    },
    _acquireSetBindGroup2Command(index, bindGroupId, bindGroup, bindGroupDesc, offsets) {
      return { index, bindGroupId, bindGroup, bindGroupDesc, offsets };
    },
    _textureView(texId, viewDesc) {
      const tex = proc.textures.get(texId);
      if (!tex || tex.destroyed) return null;
      return tex.createView(viewDesc || {});
    },
    _resolveStorageFormat(fmt) {
      return { supportsStorageBinding: true, storageFormat: fmt || 'rgba8unorm' };
    },
    _resolveDefaultSamplerFromCache(kind) {
      return { isDefaultSampler: true, kind, destroyed: false };
    },
    _dummyResource(le, ownerKey) {
      return codec.dummyResource(handler, le, ownerKey);
    },
    _fallbackResourceForLayoutEntry(le, countSampler, ownerKey) {
      return codec.fallbackResourceForLayoutEntry(handler, le, countSampler, ownerKey);
    },
    _remapBufferResourceWithDynamicOffset(r, b, dynOffsets, effectiveBgId) {
      return remapPicker.remapBufferResourceWithDynamicOffset(handler, r, b, dynOffsets, effectiveBgId);
    },
  };
  return { handler, proc, device };
}

test('SetBindGroup2 performs a single bindGroupLayouts.get lookup and validates inline bounds', () => {
  const { handler, proc, device } = createMockHandler();
  const layout = { id: 'bgl-1', destroyed: false };
  const layoutRec = {
    layout,
    entries: [{ binding: 0, buffer: { type: 'uniform', hasDynamicOffset: true } }],
    dynamicOffsetIndices: new Set([0]),
  };
  let layoutGets = 0;
  const origGet = handler.bindGroupLayouts.get.bind(handler.bindGroupLayouts);
  handler.bindGroupLayouts.set(10, layoutRec);
  handler.bindGroupLayouts.get = (id) => {
    layoutGets += 1;
    return origGet(id);
  };

  const gpuBuf = device.createBuffer({ size: 1024, usage: GPU_BUFFER_USAGE_UNIFORM });
  proc.buffers.set(7, gpuBuf);
  const boundBuf = { buffer: gpuBuf, offset: 0, size: 256 };
  const bg = { id: 'bg-1', destroyed: false };
  const desc = {
    layoutId: 10,
    layout,
    device,
    deviceGen: 1,
    resources: [
      {
        binding: 0,
        kind: 'uniform',
        bufferId: 7,
        bufferObj: gpuBuf,
        resource: boundBuf,
        boundResource: boundBuf,
        entryUsedDummy: false,
      },
    ],
  };
  proc.bindGroups.set(100, bg);
  handler.bindGroupDescriptors.set(100, desc);

  const pkt = makeSetBindGroup2View(0, 100, [256]);
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  assert.equal(layoutGets, 1, 'SetBindGroup2 must look up bindGroupLayouts exactly once on live hot path');
  assert.equal(proc._passCommands.length, 1);
  assert.deepEqual(proc._passCommands[0].offsets, [256]);

  // Inline bounds rejections (null view, negative/float offset, short payload, OOB, missing getUint32, >MAX_INDEX/COUNT)
  assert.equal(codec.setBindGroup(handler, null, 0, 16), false);
  assert.equal(codec.setBindGroup(handler, pkt, -4, 16), false);
  assert.equal(codec.setBindGroup(handler, pkt, 1.5, 16), false);
  assert.equal(codec.setBindGroup(handler, pkt, 0, 12), false);
  assert.equal(codec.setBindGroup(handler, pkt, 4, pkt.byteLength), false);
  assert.equal(codec.setBindGroup(handler, { getUint32() { return 0; } }, 0, 16), false);
  assert.equal(codec.setBindGroup(handler, { byteLength: 64 }, 0, 16), false);
  const badIdx = makeSetBindGroup2View(32, 100, []);
  assert.equal(codec.setBindGroup(handler, badIdx, 0, badIdx.byteLength), false);
  const badCount = new DataView(new ArrayBuffer(16));
  badCount.setUint32(0, 0, true);
  badCount.setUint32(4, 100, true);
  badCount.setUint32(8, 2, true); // claims 2 offsets (24B) in 16B payload
  assert.equal(codec.setBindGroup(handler, badCount, 0, 16), false);
});

test('SetBindGroup2 lazy _livenessPlan caches across scans and catches destroyed buffer/texture/sampler/layout + remat', () => {
  const { handler, proc, device } = createMockHandler({ trackEpoch: false });
  const layout = { id: 'bgl-20', destroyed: false };
  const layoutRec = {
    layout,
    entries: [
      { binding: 0, buffer: { type: 'uniform' } },
      { binding: 1, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, sampler: { type: 'filtering' } },
    ],
    dynamicOffsetIndices: new Set(),
  };
  handler.bindGroupLayouts.set(20, layoutRec);

  const makeLiveState = () => {
    const buf = device.createBuffer({ size: 512, usage: GPU_BUFFER_USAGE_UNIFORM });
    const tex = device.createTexture({ size: { width: 4, height: 4 }, format: 'rgba8unorm', usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING });
    const view = tex.createView({});
    const smp = device.createSampler({});
    proc.buffers.set(1, buf);
    proc.textures.set(2, tex);
    proc.samplers.set(3, smp);
    const boundBuf = { buffer: buf, offset: 0, size: 512 };
    const bg = { id: 'bg-live', destroyed: false };
    const desc = {
      layoutId: 20,
      layout,
      device,
      deviceGen: 1,
      resources: [
        { binding: 0, kind: 'uniform', bufferId: 1, bufferObj: buf, resource: boundBuf, boundResource: boundBuf, entryUsedDummy: false },
        { binding: 1, kind: 'texture', planeTextureId: 2, textureObj: tex, resource: view, boundResource: view, entryUsedDummy: false },
        { binding: 2, kind: 'sampler', samplerId: 3, resource: smp, boundResource: smp, entryUsedDummy: false },
      ],
    };
    proc.bindGroups.set(200, bg);
    handler.bindGroupDescriptors.set(200, desc);
    return { buf, tex, view, smp, bg, desc };
  };

  // 1. Live bind group caches _livenessPlan and reuses it across repeat SetBindGroup2 calls
  const s1 = makeLiveState();
  const pkt = makeSetBindGroup2View(0, 200);
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  const cachedPlan = s1.desc._livenessPlan;
  assert.ok(cachedPlan && cachedPlan.mapKinds instanceof Uint8Array);
  assert.equal(cachedPlan.mapKinds.length, 3);
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  assert.strictEqual(s1.desc._livenessPlan, cachedPlan, 'repeat live scans must reuse cached _livenessPlan');

  // 2. Destroyed buffer triggers rebuild (via _destroyedDummyObjects without .destroyed prop)
  const rebuildsBefore = handler.telemetry.staleBindGroupRebuilds;
  handler._destroyedDummyObjects.add(s1.buf);
  const replacementBuf = device.createBuffer({ size: 512, usage: GPU_BUFFER_USAGE_UNIFORM });
  proc.buffers.set(1, replacementBuf);
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  assert.equal(handler.telemetry.staleBindGroupRebuilds, rebuildsBefore + 1);
  assert.strictEqual(s1.desc.resources[0].bufferObj, replacementBuf);
  assert.equal(s1.desc._livenessPlan, null, 'direct rebuild must invalidate stale _livenessPlan');

  // Next call builds fresh plan pointing at replacementBuf
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  assert.ok(s1.desc._livenessPlan && s1.desc._livenessPlan !== cachedPlan);

  // 3. Destroyed texture triggers rebuild
  const s2 = makeLiveState();
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  const plan2 = s2.desc._livenessPlan;
  s2.tex.destroyed = true;
  proc.textures.delete(2);
  const rbTex = handler.telemetry.staleBindGroupRebuilds;
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  assert.equal(handler.telemetry.staleBindGroupRebuilds, rbTex + 1);
  assert.equal(s2.desc.resources[1].entryUsedDummy, true);
  assert.equal(s2.desc.resources[1].textureObj, null);
  assert.notStrictEqual(s2.desc._livenessPlan, plan2);

  // 4. Dummy texture rematerialization is detected via LIVENESS_KIND_DUMMY_TEX -> rebuilds back to real texture
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  assert.ok(s2.desc._livenessPlan);
  const rematTex = device.createTexture({ size: { width: 4, height: 4 }, format: 'rgba8unorm', usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING });
  proc.textures.set(2, rematTex);
  const rbRemat = handler.telemetry.staleBindGroupRebuilds;
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  assert.equal(handler.telemetry.staleBindGroupRebuilds, rbRemat + 1);
  assert.strictEqual(s2.desc.resources[1].textureObj, rematTex);
  assert.equal(s2.desc.resources[1].entryUsedDummy, false);

  // 5. Destroyed sampler triggers rebuild
  const s3 = makeLiveState();
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  s3.smp.destroyed = true;
  proc.samplers.delete(3);
  const rbSmp = handler.telemetry.staleBindGroupRebuilds;
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  assert.equal(handler.telemetry.staleBindGroupRebuilds, rbSmp + 1);
  assert.equal(s3.desc.resources[2].entryUsedDummy, true);

  // 6. Destroyed layout deletes stale bind group and returns false
  const s4 = makeLiveState();
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  layout.destroyed = true;
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), false);
  assert.equal(proc.bindGroups.has(200), false);
  assert.equal(s4.desc._livenessPlan, null);
});

test('sanitizeExplicitDynamicOffsets: pow2 bitmask, non-pow2 modulo, clamping, and zero-alloc pooled reuse', () => {
  // Power-of-2 alignments: uniform 256B, storage 32B
  const { handler } = createMockHandler({ minUniformAlign: 256, minStorageAlign: 32 });
  const desc = {
    layoutId: 42,
    dynamicSlotMeta: [
      { type: 'uniform', baseOffset: 0, bindingSize: 256, bufferSize: 4096, isDummy: false },
      { type: 'storage', baseOffset: 0, bindingSize: 64, bufferSize: 1024, isDummy: false },
      { type: 'uniform', baseOffset: 0, bindingSize: 256, bufferSize: 256, isDummy: true },
    ],
  };

  // Valid offsets -> exact same reference (zero allocations)
  const valid = [512, 96, 0];
  assert.strictEqual(codec.sanitizeExplicitDynamicOffsets(handler, 1, desc, valid), valid);

  // Unaligned, OOB, dummy non-zero, float, negative, NaN
  const raw1 = [300, 70, 256];
  const out1 = codec.sanitizeExplicitDynamicOffsets(handler, 1, desc, raw1);
  assert.notStrictEqual(out1, raw1, 'must not mutate caller input');
  assert.deepEqual(raw1, [300, 70, 256]);
  assert.deepEqual(out1, [256, 64, 0]);

  const raw2 = [5000, -16, 0];
  const out2 = codec.sanitizeExplicitDynamicOffsets(handler, 1, desc, raw2);
  assert.notStrictEqual(out2, out1, 'distinct calls within the same frame must not alias');
  assert.deepEqual(out1, [256, 64, 0], 'earlier frame result must remain intact');
  assert.deepEqual(out2, [3840, 0, 0]);

  // Fractional float & NaN fall back cleanly to floor/0
  const raw3 = [256.5, Number.NaN, 0];
  const out3 = codec.sanitizeExplicitDynamicOffsets(handler, 1, desc, raw3);
  assert.deepEqual(out3, [256, 0, 0]);

  // Large u32 (> 2^31) power-of-2 alignment preserves unsigned value without sign-bit corruption
  const bigDesc = {
    layoutId: 43,
    dynamicSlotMeta: [{ type: 'uniform', baseOffset: 0, bindingSize: 256, bufferSize: null, isDummy: false }],
  };
  const bigAligned = [0x80000100];
  assert.strictEqual(codec.sanitizeExplicitDynamicOffsets(handler, 2, bigDesc, bigAligned), bigAligned);
  const bigUnaligned = codec.sanitizeExplicitDynamicOffsets(handler, 2, bigDesc, [0x80000105]);
  assert.deepEqual(bigUnaligned, [0x80000100]);

  // Frame pool reuse: after resetting frame pool, zero new arrays are allocated
  const statsBefore = handler._getDynPoolStats();
  handler._resetFramePool();
  const reused = codec.sanitizeExplicitDynamicOffsets(handler, 1, desc, [300, 70, 256]);
  assert.strictEqual(reused, out1, 'next frame must reuse frame-pooled array with zero allocations');
  assert.equal(handler._getDynPoolStats().allocated, statsBefore.allocated);

  // Non-power-of-2 alignment (e.g. 48B uniform, 96B storage)
  const { handler: np2Handler } = createMockHandler({ minUniformAlign: 48, minStorageAlign: 96 });
  const np2Desc = {
    layoutId: 44,
    dynamicSlotMeta: [
      { type: 'uniform', baseOffset: 0, bindingSize: 48, bufferSize: 500, isDummy: false },
      { type: 'storage', baseOffset: 0, bindingSize: 96, bufferSize: 500, isDummy: false },
    ],
  };
  assert.deepEqual(codec.sanitizeExplicitDynamicOffsets(np2Handler, 3, np2Desc, [100, 200]), [96, 192]);
  // OOB clamp: maxAllowed uniform = 452 -> floor(452/48)*48 = 432; storage = 404 -> floor(404/96)*96 = 384
  assert.deepEqual(codec.sanitizeExplicitDynamicOffsets(np2Handler, 3, np2Desc, [900, 900]), [432, 384]);

  // Fallback ring pool when handler lacks _acquireDynamicOffsetsArray (and anti-aliasing when feeding output back)
  const bareHandler = {
    device: { limits: { minUniformBufferOffsetAlignment: 256, minStorageBufferOffsetAlignment: 32 } },
    telemetry: { dynamicOffsetClamps: 0 },
    _recordTelemetryWarningOnce() {},
  };
  const firstRingOut = codec.sanitizeExplicitDynamicOffsets(bareHandler, 4, desc, [300, 70, 0]);
  assert.deepEqual(firstRingOut, [256, 64, 0]);
  // Wrap the 16-slot ring 15 more times so slot 0 is next, then feed firstRingOut as input
  for (let i = 0; i < 15; i += 1) {
    codec.sanitizeExplicitDynamicOffsets(bareHandler, 4, desc, [300, 70, 0]);
  }
  firstRingOut[0] = 300;
  const antiAliasOut = codec.sanitizeExplicitDynamicOffsets(bareHandler, 4, desc, firstRingOut);
  assert.notStrictEqual(antiAliasOut, firstRingOut, 'fallback ring must never alias rawOffsets input');
  assert.equal(firstRingOut[0], 300);
  assert.deepEqual(antiAliasOut, [256, 64, 0]);
});

test('rebuildStaleBindGroupForSetBindGroup reuses _rebuildResultScratch and SetBindGroup2 clears refs', () => {
  const { handler, proc, device } = createMockHandler();
  const layout = { id: 'bgl-rebuild', destroyed: false };
  handler.bindGroupLayouts.set(30, {
    layout,
    entries: [{ binding: 0, buffer: { type: 'uniform' } }],
    dynamicOffsetIndices: new Set(),
  });
  const buf1 = device.createBuffer({ size: 256, usage: GPU_BUFFER_USAGE_UNIFORM });
  proc.buffers.set(11, buf1);
  const desc = {
    layoutId: 30,
    layout,
    device,
    deviceGen: 1,
    resources: [
      {
        binding: 0,
        kind: 'uniform',
        bufferId: 11,
        bufferObj: { destroyed: true },
        resource: { buffer: { destroyed: true }, offset: 0, size: 256 },
        boundResource: { buffer: { destroyed: true }, offset: 0, size: 256 },
        entryUsedDummy: false,
      },
    ],
  };
  handler.bindGroupDescriptors.set(300, desc);
  const r1 = codec.rebuildStaleBindGroupForSetBindGroup(handler, 300, desc);
  assert.ok(r1 && r1.bindGroup && r1.bindGroupDesc === desc);
  const scratchRef = handler._rebuildResultScratch;
  assert.strictEqual(r1, scratchRef);

  // Second direct rebuild reuses the exact same scratch object
  const buf2 = device.createBuffer({ size: 256, usage: GPU_BUFFER_USAGE_UNIFORM });
  proc.buffers.set(11, buf2);
  const r2 = codec.rebuildStaleBindGroupForSetBindGroup(handler, 300, desc);
  assert.strictEqual(r2, scratchRef, 'consecutive rebuilds must reuse _rebuildResultScratch');
  assert.notStrictEqual(r2.bindGroup, null);
  assert.strictEqual(desc.resources[0].bufferObj, buf2);

  // When invoked through setBindGroup, scratch refs are cleared immediately after synchronous read
  buf2.destroyed = true;
  const buf3 = device.createBuffer({ size: 256, usage: GPU_BUFFER_USAGE_UNIFORM });
  proc.buffers.set(11, buf3);
  const pkt = makeSetBindGroup2View(0, 300);
  assert.equal(codec.setBindGroup(handler, pkt, 0, pkt.byteLength), true);
  assert.strictEqual(desc.resources[0].bufferObj, buf3);
  assert.strictEqual(handler._rebuildResultScratch.bindGroup, null);
  assert.strictEqual(handler._rebuildResultScratch.bindGroupDesc, null);
});

test('bind_group_remap_picker: merged buffer branch, single-pass tex/sampler, destroyedSet, deferred _bufferMeta, cached synth templates', () => {
  const { handler, proc, device } = createMockHandler();

  // 1. Uniform & storage buffer selection (pass 0 exact kind + pass 1 cross-kind with matching usage bits)
  const dualBuf = device.createBuffer({
    size: 1024,
    usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_STORAGE,
  });
  const deadBuf = device.createBuffer({ size: 1024, usage: GPU_BUFFER_USAGE_UNIFORM });
  handler._destroyedDummyObjects.add(deadBuf); // destroyed via WeakSet only (no .destroyed flag)
  proc.buffers.set(1, deadBuf);
  proc.buffers.set(2, dualBuf);

  const availableBufs = [
    {
      binding: 0,
      kind: 'uniform',
      bufferId: 1,
      bufferObj: deadBuf,
      bufferUsage: GPU_BUFFER_USAGE_UNIFORM,
      resource: { buffer: deadBuf, offset: 0, size: 256 },
    },
    {
      binding: 1,
      kind: 'storage',
      bufferId: 2,
      bufferObj: dualBuf,
      bufferUsage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_STORAGE,
      resource: { buffer: dualBuf, offset: 0, size: 512 },
    },
  ];
  const usedBufs = new Set();
  const pickedUniform = remapPicker.remapPickResourceForBinding(
    handler,
    { binding: 0, kind: 'uniform' },
    availableBufs,
    usedBufs,
    [],
    50,
    true
  );
  assert.strictEqual(pickedUniform.buffer, dualBuf, 'must skip destroyedSet buffer and match dual-usage storage buffer on pass 1');
  assert.equal(usedBufs.has(1), true);

  // Storage & read-only-storage selection
  const usedStorage = new Set();
  const pickedRoStorage = remapPicker.remapPickResourceForBinding(
    handler,
    { binding: 1, kind: 'read-only-storage' },
    availableBufs,
    usedStorage,
    [],
    50,
    true
  );
  assert.strictEqual(pickedRoStorage.buffer, dualBuf);
  assert.equal(usedStorage.has(1), true);

  // 2. Texture, storage-texture, and sampler skip pass 1 (strictly 1 scan of available on miss!)
  const tex = device.createTexture({ size: { width: 4, height: 4 }, format: 'rgba8unorm', usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING });
  const texView = tex.createView({ dimension: '2d' });
  const deadTexView = tex.createView({ dimension: '2d' });
  handler._destroyedDummyObjects.add(deadTexView);
  const smp = device.createSampler({});
  proc.textures.set(5, tex);
  proc.samplers.set(6, smp);

  const availMixed = [
    { binding: 0, kind: 'texture', planeTextureId: 5, textureObj: tex, textureUsage: GPU_TEXTURE_USAGE_TEXTURE_BINDING, textureFormat: 'rgba8unorm', viewDimension: '2d', resource: deadTexView },
    { binding: 1, kind: 'texture', planeTextureId: 5, textureObj: tex, textureUsage: GPU_TEXTURE_USAGE_TEXTURE_BINDING, textureFormat: 'rgba8unorm', viewDimension: '2d', resource: texView },
    { binding: 2, kind: 'sampler', samplerId: 6, comparison: false, resource: smp },
  ];
  const usedTex = new Set();
  const pickedTex = remapPicker.remapPickResourceForBinding(
    handler,
    { binding: 0, kind: 'texture', sampleType: 'float', viewDimension: '2d' },
    availMixed,
    usedTex,
    [],
    51,
    true
  );
  assert.strictEqual(pickedTex, texView, 'must skip destroyedSet texture view and pick live view');

  const usedSmp = new Set();
  const pickedSmp = remapPicker.remapPickResourceForBinding(
    handler,
    { binding: 2, kind: 'sampler', comparison: false },
    availMixed,
    usedSmp,
    [],
    51,
    true
  );
  assert.strictEqual(pickedSmp, smp);

  // Miss scan-count proof: texture & sampler must scan available ONLY ONCE (pass 0), not twice!
  for (const missBinding of [
    { binding: 9, kind: 'texture', sampleType: 'float', viewDimension: '3d' },
    { binding: 9, kind: 'storage-texture', storageFormat: 'rgba8unorm', viewDimension: '2d' },
    { binding: 9, kind: 'sampler', comparison: true },
  ]) {
    let hasCalls = 0;
    const countingSet = {
      has() {
        hasCalls += 1;
        return false;
      },
      add() {},
    };
    remapPicker.remapPickResourceForBinding(handler, missBinding, availMixed, countingSet, [], 52, false);
    assert.equal(
      hasCalls,
      availMixed.length,
      `${missBinding.kind} miss must skip pass 1 (expected ${availMixed.length} checks, got ${hasCalls})`
    );
  }

  // 3. Deferred _bufferMeta.get: skipped when base.buffer.size or r.bufferSize is known, used when absent
  let metaGets = 0;
  const origMetaGet = proc._bufferMeta.get.bind(proc._bufferMeta);
  proc._bufferMeta.set(77, { byteSize: 512 });
  proc._bufferMeta.get = (id) => {
    metaGets += 1;
    return origMetaGet(id);
  };
  const sizedBuf = { size: 1024, usage: GPU_BUFFER_USAGE_UNIFORM, destroyed: false };
  remapPicker.remapBufferResourceWithDynamicOffset(
    handler,
    { binding: 0, bufferId: 77, resource: { buffer: sizedBuf, offset: 0, size: 256 } },
    { binding: 0, kind: 'uniform' },
    [],
    60
  );
  assert.equal(metaGets, 0, '_bufferMeta.get must be deferred when base.buffer.size is present');

  const unsizedBuf = { usage: GPU_BUFFER_USAGE_UNIFORM, destroyed: false };
  const clampedFromMeta = remapPicker.remapBufferResourceWithDynamicOffset(
    handler,
    { binding: 0, bufferId: 77, hasDynamicOffset: true, dynamicOffsetIndex: 0, resource: { buffer: unsizedBuf, offset: 0, size: 512 } },
    { binding: 0, kind: 'uniform' },
    [256],
    60
  );
  assert.equal(metaGets, 1, '_bufferMeta.get must run when base.buffer.size and r.bufferSize are absent');
  assert.equal(clampedFromMeta.offset, 256);
  assert.equal(clampedFromMeta.size, 256);

  // 4. Cached _synthLayoutEntry scratch templates: zero per-probe allocation across dummy fallbacks
  const seenEntries = [];
  const origDummy = handler._dummyResource;
  handler._dummyResource = (le, ownerKey) => {
    seenEntries.push({ ref: le, snapshot: JSON.parse(JSON.stringify(le)), ownerKey });
    return { dummy: true };
  };
  try {
    remapPicker.remapPickResourceForBinding(handler, { binding: 1, kind: 'uniform', minBindingSize: 8192 }, [], new Set(), [], 70);
    remapPicker.remapPickResourceForBinding(handler, { binding: 2, kind: 'storage', minBindingSize: 5000 }, [], new Set(), [], 70);
    remapPicker.remapPickResourceForBinding(handler, { binding: 3, kind: 'texture', sampleType: 'uint', viewDimension: '2d-array', multisampled: false }, [], new Set(), [], 70);
    remapPicker.remapPickResourceForBinding(handler, { binding: 4, kind: 'texture', sampleType: 'depth', viewDimension: 'cube', multisampled: false }, [], new Set(), [], 70);
    remapPicker.remapPickResourceForBinding(handler, { binding: 5, kind: 'storage-texture', storageFormat: 'rgba16float', viewDimension: '3d', access: 'read-write' }, [], new Set(), [], 70);
  } finally {
    handler._dummyResource = origDummy;
  }
  assert.strictEqual(seenEntries[0].ref, seenEntries[1].ref, 'buffer dummy probes must reuse cached scratch template');
  assert.deepEqual(seenEntries[0].snapshot, { binding: 1, buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 8192 } });
  assert.deepEqual(seenEntries[1].snapshot, { binding: 2, buffer: { type: 'storage', hasDynamicOffset: false, minBindingSize: 5000 } });
  assert.strictEqual(seenEntries[2].ref, seenEntries[3].ref, 'texture dummy probes must reuse cached scratch template');
  assert.deepEqual(seenEntries[2].snapshot, { binding: 3, texture: { sampleType: 'uint', viewDimension: '2d-array', multisampled: false } });
  assert.deepEqual(seenEntries[3].snapshot, { binding: 4, texture: { sampleType: 'depth', viewDimension: 'cube', multisampled: false } });
  assert.deepEqual(seenEntries[4].snapshot, { binding: 5, storageTexture: { access: 'read-write', format: 'rgba16float', viewDimension: '3d' } });
});

test('Classic Web Worker importScripts double-load compatibility for both fast-path modules', () => {
  const sandbox = {
    console,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    BigInt,
    DataView,
    ArrayBuffer,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Error,
    TypeError,
    RangeError,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const base = path.basename(String(rel));
      vm.runInContext(readFileSync(path.join(WORKERS_DIR, base), 'utf8'), ctx, { filename: base });
    }
  };
  assert.doesNotThrow(() => {
    ctx.importScripts('./bind_group_packet_codec.js');
    ctx.importScripts('./bind_group_packet_codec.js');
  });
  assert.equal(Object.isFrozen(ctx.PlayGta6BindGroupPacketCodec), true);
  assert.equal(Object.isFrozen(ctx.PlayGta6BindGroupRemapPicker), true);
});
