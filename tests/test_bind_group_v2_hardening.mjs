import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const bgCacheMod = require('../web/workers/bind_group_cache.js');
const guardsMod = require('../web/workers/bind_group_layout_guards.js');
const fastpathMod = require('../web/workers/bind_group_v2_fastpath.js');
const codecMod = require('../web/workers/bind_group_packet_codec.js');
const rsMod = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES: V1_OPCODES } = require('../web/workers/wgpu_worker.js');

const OPCODES = { ...V1_OPCODES, ...rsMod.V2_OPCODES };
const { TEXTURE_FORMAT_NAMES } = rsMod;

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx >= 0, `unknown texture format ${name}`);
  return idx;
}

function concat(...chunks) {
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

function packet(opcode, payloadBytes) {
  const payload =
    payloadBytes instanceof Uint8Array
      ? payloadBytes
      : new Uint8Array(payloadBytes.buffer, payloadBytes.byteOffset, payloadBytes.byteLength);
  const out = new Uint8Array(8 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, opcode, true);
  dv.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function u32Packet(opcode, words) {
  const buf = new Uint8Array(words.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < words.length; i += 1) dv.setUint32(i * 4, words[i] >>> 0, true);
  return packet(opcode, buf);
}

function bufferPacket(id, usage, size) {
  const buf = new Uint8Array(16);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, usage, true);
  dv.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, buf);
}

function createTexture2Packet({
  id,
  width = 32,
  height = 32,
  layers = 1,
  mips = 1,
  samples = 1,
  usage = 0x04,
  dim = 1,
  format = formatCodeOf('rgba8unorm'),
}) {
  const buf = new Uint8Array(40);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, width, true);
  dv.setUint32(8, height, true);
  dv.setUint32(12, layers, true);
  dv.setUint32(16, mips, true);
  dv.setUint32(20, samples, true);
  dv.setUint32(24, usage, true);
  dv.setUint8(28, dim);
  dv.setUint8(29, format);
  return packet(OPCODES.CREATE_TEXTURE2, buf);
}

function bindGroupLayoutPacket(id, entries, { flags = 0, contentId = 0n } = {}) {
  const buf = new Uint8Array(24 + entries.length * 24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
  dv.setUint32(8, flags, true);
  dv.setBigUint64(16, contentId, true);
  entries.forEach((e, i) => {
    const o = 24 + i * 24;
    dv.setUint32(o, e.binding, true);
    dv.setUint32(o + 4, e.visibility ?? 0x7, true);
    dv.setUint8(o + 8, e.type);
    dv.setUint8(o + 9, e.subtype || 0);
    dv.setUint8(o + 10, e.dimension || 0);
    dv.setUint8(o + 11, e.flags || 0);
    dv.setUint8(o + 12, e.storageFormat || 0);
    dv.setUint16(o + 14, e.bindingArraySize || 0, true);
    dv.setBigUint64(o + 16, BigInt(e.minBindingSize || 0), true);
  });
  return packet(OPCODES.CREATE_BIND_GROUP_LAYOUT, buf);
}

function bindGroup2Packet(id, layoutId, entries, flags = 0) {
  const buf = new Uint8Array(16 + entries.length * 48);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, layoutId, true);
  dv.setUint32(8, entries.length, true);
  dv.setUint32(12, flags, true);
  entries.forEach((e, i) => {
    const o = 16 + i * 48;
    dv.setUint32(o, e.binding, true);
    dv.setUint32(o + 4, e.type, true);
    dv.setUint32(o + 8, e.id || 0, true);
    dv.setUint16(o + 12, e.arrayIndex || 0, true);
    dv.setBigUint64(o + 16, BigInt(e.offset || 0), true);
    dv.setBigUint64(o + 24, BigInt(e.size || 0), true);
  });
  return packet(OPCODES.CREATE_BIND_GROUP2, buf);
}

function setBindGroup2Packet(index, id, offsets = []) {
  const buf = new Uint8Array(16 + offsets.length * 4);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, index, true);
  dv.setUint32(4, id, true);
  dv.setUint32(8, offsets.length, true);
  offsets.forEach((v, i) => dv.setUint32(16 + i * 4, v >>> 0, true));
  return packet(OPCODES.SET_BIND_GROUP2, buf);
}

function createStrictMockGpu({ retainBindGroupDesc = false } = {}) {
  let nextHandle = 1;
  const destroyedHandles = new Set();
  const bindGroupRefs = new WeakMap();
  const validationErrors = [];
  const createBindGroupDescs = [];
  let createBindGroupCalls = 0;

  let resolveLost;
  const lost = new Promise((r) => {
    resolveLost = r;
  });

  const device = {
    features: new Set(),
    lost,
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      maxBindGroups: 4,
      maxSampledTexturesPerShaderStage: 16,
      maxStorageBuffersPerShaderStage: 8,
      maxStorageTexturesPerShaderStage: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxSamplersPerShaderStage: 16,
    },
    createBuffer(desc) {
      const handle = nextHandle++;
      const buf = {
        kind: 'GPUBuffer',
        handle,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          buf.destroyed = true;
          destroyedHandles.add(handle);
        },
      };
      return buf;
    },
    createTexture(desc) {
      const handle = nextHandle++;
      const tex = {
        kind: 'GPUTexture',
        handle,
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        dimension: desc.dimension || '2d',
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        createView(vd) {
          return {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            textureHandle: handle,
            viewDesc: vd || {},
            destroyed: false,
          };
        },
        destroy() {
          tex.destroyed = true;
          destroyedHandles.add(handle);
        },
      };
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc: desc || {}, destroyed: false };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      const handle = nextHandle++;
      return {
        kind: 'GPUBindGroupLayout',
        handle,
        desc,
        destroyed: false,
        destroy() {
          this.destroyed = true;
          destroyedHandles.add(handle);
        },
      };
    },
    createPipelineLayout(desc) {
      if (desc && Array.isArray(desc.bindGroupLayouts)) {
        for (const bgl of desc.bindGroupLayouts) {
          if (!bgl || bgl.destroyed === true || destroyedHandles.has(bgl.handle)) {
            validationErrors.push('createPipelineLayout: destroyed GPUBindGroupLayout');
          }
        }
      }
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createComputePipeline(desc) {
      const autoLayout = device.createBindGroupLayout({ entries: [] });
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        _autoLayout: autoLayout,
        getBindGroupLayout() {
          return autoLayout;
        },
      };
    },
    createBindGroup(desc) {
      createBindGroupCalls += 1;
      createBindGroupDescs.push(desc);
      if (!desc || !desc.layout || desc.layout.destroyed === true || destroyedHandles.has(desc.layout.handle)) {
        validationErrors.push('createBindGroup: destroyed or null GPUBindGroupLayout');
      }
      const refs = [];
      if (desc && desc.layout && desc.layout.handle) refs.push(desc.layout.handle);
      for (const e of (desc && desc.entries) || []) {
        const r = e.resource;
        if (r && r.buffer) {
          if (r.buffer.destroyed === true || destroyedHandles.has(r.buffer.handle)) {
            validationErrors.push(`createBindGroup: destroyed GPUBuffer at binding ${e.binding}`);
          }
          if (r.buffer.handle) refs.push(r.buffer.handle);
        } else if (r) {
          if (r.destroyed === true || destroyedHandles.has(r.handle) || destroyedHandles.has(r.textureHandle)) {
            validationErrors.push(`createBindGroup: destroyed resource at binding ${e.binding}`);
          }
          if (r.handle) refs.push(r.handle);
          if (r.textureHandle) refs.push(r.textureHandle);
        }
      }
      const bg = { kind: 'GPUBindGroup', handle: nextHandle++, destroyed: false };
      if (retainBindGroupDesc) bg.desc = desc;
      bindGroupRefs.set(bg, refs);
      return bg;
    },
    createCommandEncoder() {
      const boundBgs = [];
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup(_idx, bg) {
              if (bg) boundBgs.push(bg);
            },
            dispatchWorkgroups() {},
            end() {},
          };
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup(_idx, bg) {
              if (bg) boundBgs.push(bg);
            },
            draw() {},
            end() {},
          };
        },
        copyBufferToBuffer() {},
        finish() {
          return { _boundBgs: boundBgs };
        },
      };
    },
    queue: {
      writeBuffer() {},
      submit(cmds) {
        for (const cmd of cmds || []) {
          for (const bg of (cmd && cmd._boundBgs) || []) {
            const refs = bindGroupRefs.get(bg) || [];
            for (const h of refs) {
              if (destroyedHandles.has(h)) {
                validationErrors.push(`queue.submit: submitted bindGroup referencing destroyed handle ${h}`);
              }
            }
          }
        }
      },
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture() {
      return device.createTexture({
        size: { width: 64, height: 64, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage: 0x10,
      });
    },
  };

  return {
    device,
    ctx,
    validationErrors,
    createBindGroupDescs,
    getCreateBindGroupCalls: () => createBindGroupCalls,
    triggerLost: (info = { reason: 'unknown', message: 'lost' }) => resolveLost(info),
  };
}

// =============================================================================
// 1. bind_group_v2_fastpath.js Hardening
// =============================================================================

test('#2419/#663 internTextureViewDesc has bijective keys (no presenceMask collision) and rejects NaN fields', () => {
  const { internTextureViewDesc, packTextureViewKey, getTextureFormatCode } = fastpathMod;

  // Seed enough format codes so a format with id >= 17 exists; previously key=17 (presenceMask=0)
  // collided with packed=1, presenceMask=1 (1*16 + 1 = 17)!
  const fmts = [
    'r8unorm', 'r8snorm', 'r8uint', 'r8sint',
    'r16uint', 'r16sint', 'r16float', 'rg8unorm',
    'rg8snorm', 'rg8uint', 'rg8sint', 'r32uint',
    'r32sint', 'r32float', 'rg16uint', 'rg16sint',
    'rg16float', 'rgba8unorm', 'rgba8unorm-srgb', 'bgra8unorm',
  ];
  let fmt1 = null;
  let fmt17 = null;
  for (const f of fmts) {
    const code = getTextureFormatCode(f);
    if (code === 1) fmt1 = f;
    if (code === 17) fmt17 = f;
  }
  assert.ok(fmt1 && fmt17, 'must resolve format codes 1 and 17');

  const descNoMask = internTextureViewDesc({ format: fmt17 });
  const descWithMask = internTextureViewDesc({ format: fmt1, baseMipLevel: 0 });
  assert.notStrictEqual(descNoMask, descWithMask, 'presenceMask=0 must never collide with presenceMask=1');
  assert.equal(descNoMask.format, fmt17);
  assert.equal(descNoMask.baseMipLevel, undefined);
  assert.equal(descWithMask.format, fmt1);
  assert.equal(descWithMask.baseMipLevel, 0);

  // Non-integer / NaN mip/layer values must return -1 from packTextureViewKey and not poison interning.
  assert.equal(packTextureViewKey('rgba8unorm', '2d', 'all', 1.5, 1, 0, 1), -1);
  assert.equal(packTextureViewKey('rgba8unorm', '2d', 'all', Number.NaN, 1, 0, 1), -1);
  const nanCleaned = internTextureViewDesc({ format: 'rgba8unorm', baseMipLevel: Number.NaN });
  assert.equal(nanCleaned.format, 'rgba8unorm');
  assert.equal(nanCleaned.baseMipLevel, undefined);
});

test('#2419/#663 readU64Offset / readU64SizeClamped bounds safety, BindGroupEntryPool & RemapFastIndex teardown', () => {
  const { readU64Offset, readU64SizeClamped, BindGroupEntryPool, RemapFastIndex } = fastpathMod;

  const shortView = new DataView(new ArrayBuffer(4));
  assert.equal(readU64Offset(null, 0), 0);
  assert.equal(readU64Offset(shortView, 0), 0);
  assert.equal(readU64Offset(shortView, -4), 0);
  assert.equal(readU64SizeClamped(null, 0), 0);
  assert.equal(readU64SizeClamped(shortView, 0), 0);
  assert.equal(readU64SizeClamped(shortView, 2), 0);

  // BindGroupEntryPool detaches on desc === batch.desc, clears label, and handles onDeviceLost/destroy idempotently
  const pool = new BindGroupEntryPool(2);
  const b1 = pool.acquire(2);
  b1.desc.label = 'temp';
  assert.equal(pool.release(b1, { desc: b1.desc }), false, 'must detach when mock retains batch.desc');
  const b2 = pool.acquire(2);
  assert.notStrictEqual(b2, b1);
  b2.desc.label = 'clear-me';
  assert.equal(pool.release(b2, { kind: 'GPUBindGroup' }), true);
  assert.equal(b2.desc.label, undefined);
  pool.onDeviceLost();
  pool.onDeviceLost();
  pool.destroy();
  pool.destroy();

  // RemapFastIndex rejects malformed trailing colon key 'r:10:' without deleting bindGroupId=0
  const idx = new RemapFastIndex();
  idx.set(false, 10, 0, { id: 'bg0' }, 'r:10:0');
  assert.equal(idx.deleteByCacheKey('r:10:'), false);
  assert.ok(idx.get(false, 10, 0), 'malformed key must not delete bindGroupId=0');
  idx.onDeviceLost();
  assert.equal(idx.get(false, 10, 0), undefined);
  idx.destroy();
});

test('#2419/#663 BindGroupV2DedupCache: zero-alloc lookupParallel, layout invalidation, size:0 vs omitted, pruneDestroyed & teardown', () => {
  const { BindGroupV2DedupCache } = fastpathMod;
  const dedup = new BindGroupV2DedupCache(16);
  const dev = { id: 'dev' };
  const layout = { kind: 'GPUBindGroupLayout', destroyed: false };
  const buf = { kind: 'GPUBuffer', destroyed: false };
  const tex = { kind: 'GPUTexture', destroyed: false };
  const view = { kind: 'GPUTextureView', destroyed: false };
  const bgWhole = { kind: 'GPUBindGroup', tag: 'whole', destroyed: false };
  const bgZero = { kind: 'GPUBindGroup', tag: 'zero', destroyed: false };

  const bindings = [0, 1];
  const resWhole = [{ buffer: buf, offset: 0 }, view];
  const resZero = [{ buffer: buf, offset: 0, size: 0 }, view];

  dedup.storeParallel(layout, bindings, resWhole, 2, bgWhole, dev, 0, [10, 20], [tex]);
  dedup.storeParallel(layout, bindings, resZero, 2, bgZero, dev, 0, [10, 20], [tex]);
  assert.equal(dedup.size, 2, 'omitted size and explicit size=0 must not collide');

  // Verify zero JSON.stringify / Object.keys / Object.entries across 2,000 steady-state parallel lookups
  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let forbidden = 0;
  JSON.stringify = () => { forbidden += 1; return ''; };
  Object.keys = () => { forbidden += 1; return []; };
  Object.entries = () => { forbidden += 1; return []; };
  try {
    for (let i = 0; i < 2000; i += 1) {
      assert.strictEqual(dedup.lookupParallel(layout, bindings, resWhole, 2, dev, 0), bgWhole);
      assert.strictEqual(dedup.lookupParallel(layout, bindings, resZero, 2, dev, 0), bgZero);
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }
  assert.equal(forbidden, 0);
  assert.equal(dedup.hits, 4000);

  // NaN offset/size must never match or corrupt hash buckets
  assert.equal(dedup.lookupParallel(layout, [0], [{ buffer: buf, offset: Number.NaN }], 1, dev, 0), null);

  // invalidateObject(layout) MUST evict all entries referencing that GPUBindGroupLayout in O(k)
  assert.equal(dedup.invalidateObject(layout), 2);
  assert.equal(dedup.size, 0);
  assert.equal(dedup._hashBuckets.size, 0, '_hashBuckets must have zero leaked buckets');

  // layout.destroyed === true must be rejected by lookupParallel AND pruned by pruneDestroyed()
  const layout2 = { kind: 'GPUBindGroupLayout', destroyed: false };
  const bg2 = { kind: 'GPUBindGroup', tag: 'bg2', destroyed: false };
  dedup.storeParallel(layout2, bindings, resWhole, 2, bg2, dev, 0, [30], [tex]);
  assert.strictEqual(dedup.lookupParallel(layout2, bindings, resWhole, 2, dev, 0), bg2);
  layout2.destroyed = true;
  assert.equal(dedup.lookupParallel(layout2, bindings, resWhole, 2, dev, 0), null);
  assert.equal(dedup.pruneDestroyed(), 1);
  assert.equal(dedup.size, 0);
  assert.equal(dedup._hashBuckets.size, 0);

  // onDeviceLost() clears cleanly and remains usable; destroy() is idempotent and blocks new writes
  const layout3 = { kind: 'GPUBindGroupLayout', destroyed: false };
  const bg3 = { kind: 'GPUBindGroup', tag: 'bg3', destroyed: false };
  dedup.storeParallel(layout3, bindings, resWhole, 2, bg3, dev, 1, [40], [tex]);
  dedup.onDeviceLost();
  dedup.onDeviceLost();
  assert.equal(dedup.size, 0);
  dedup.storeParallel(layout3, bindings, resWhole, 2, bg3, dev, 2, [40], [tex]);
  assert.equal(dedup.size, 1);
  dedup.destroy();
  dedup.destroy();
  assert.equal(dedup.size, 0);
  dedup.storeParallel(layout3, bindings, resWhole, 2, bg3, dev, 2, [40], [tex]);
  assert.equal(dedup.size, 0, 'destroyed dedup cache must not retain new entries');
});

// =============================================================================
// 2. bind_group_cache.js Hardening
// =============================================================================

test('#2419/#663 BindGroupCache: 32-entry 3D-world zero-alloc hits, pipeline layout invalidation, NaN guard & 4096 LRU cap', () => {
  const gpu = createStrictMockGpu({ retainBindGroupDesc: false });
  const cache = new bgCacheMod.BindGroupCache({ device: gpu.device, maxEntries: 4096 });

  // 1. 32-entry 3D-world bind group grows scratch cleanly and hits with zero allocations
  const layout = gpu.device.createBindGroupLayout({ entries: [] });
  const entries32 = [];
  for (let i = 0; i < 32; i += 1) {
    entries32.push({
      binding: i,
      resource: { buffer: gpu.device.createBuffer({ size: 256, usage: 0x40 }), offset: 0, size: 256 },
    });
  }
  const bg32 = cache.getOrCreate(layout, entries32);
  assert.ok(bg32);
  assert.equal(cache._scratchCap, 32, 'scratch capacity should grow to power-of-two 32');
  const firstDescRef = gpu.createBindGroupDescs[0];
  assert.strictEqual(firstDescRef.layout, null, 'scratch createBindGroup desc must clear layout ref after create');
  assert.strictEqual(firstDescRef.entries, null, 'scratch createBindGroup desc must clear entries ref after create');

  for (let i = 0; i < 500; i += 1) {
    const hit = cache.getOrCreate(layout, entries32);
    assert.strictEqual(hit, bg32);
    assert.equal(cache.lastLookupHit, true);
  }
  assert.equal(gpu.getCreateBindGroupCalls(), 1);

  // 2. Pipeline-owned bind group MUST invalidate in O(1) when its resolved GPUBindGroupLayout is invalidated/destroyed!
  let layoutVersion = 1;
  let currentPipeLayout = gpu.device.createBindGroupLayout({ entries: [{ binding: 0 }] });
  const pipeline = {
    kind: 'GPURenderPipeline',
    getBindGroupLayout() {
      return currentPipeLayout;
    },
  };
  const buf0 = gpu.device.createBuffer({ size: 256, usage: 0x40 });
  const bgPipe1 = cache.getOrCreateForPipeline(pipeline, 0, [{ binding: 0, resource: { buffer: buf0 } }]);
  assert.ok(bgPipe1);
  assert.equal(cache.isBindGroupValid(bgPipe1), true);

  // Invalidate the resolved GPUBindGroupLayout (not the pipeline!) -> MUST evict bgPipe1 AND drop _pipelineLayoutCache!
  const oldLayout = currentPipeLayout;
  layoutVersion += 1;
  currentPipeLayout = gpu.device.createBindGroupLayout({ entries: [{ binding: 0, v: layoutVersion }] });
  assert.equal(cache.invalidateResource(oldLayout), 1, 'invalidateResource(layout) must evict pipeline-owned bind group');
  assert.equal(cache.isBindGroupValid(bgPipe1), false);

  const bgPipe2 = cache.getOrCreateForPipeline(pipeline, 0, [{ binding: 0, resource: { buffer: buf0 } }]);
  assert.ok(bgPipe2);
  assert.notStrictEqual(bgPipe2, bgPipe1);

  // Destroyed resolved layout must be rejected cleanly without calling createBindGroup
  const createsBefore = gpu.getCreateBindGroupCalls();
  currentPipeLayout.destroy();
  cache.invalidateResource(currentPipeLayout);
  assert.equal(cache.getOrCreateForPipeline(pipeline, 0, [{ binding: 0, resource: { buffer: buf0 } }]), null);
  assert.equal(gpu.getCreateBindGroupCalls(), createsBefore);

  // 3. NaN / negative buffer offsets & sizes rejected cleanly (no hash-bucket poisoning)
  assert.equal(cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf0, offset: Number.NaN } }]), null);
  assert.equal(cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf0, offset: -16 } }]), null);
  assert.equal(cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf0, offset: 0, size: Number.NaN } }]), null);

  // 4. invalidateResource(bindGroup) directly unlinks and invalidates a tracked bindGroup
  const bgDirect = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf0, offset: 0, size: 64 } }]);
  assert.ok(bgDirect);
  assert.equal(cache.isBindGroupValid(bgDirect), true);
  assert.equal(cache.invalidateResource(bgDirect), 1);
  assert.equal(cache.isBindGroupValid(bgDirect), false);

  // 5. High-draw-count churn strictly respects 4,096 bounded LRU cap
  for (let i = 0; i < 4500; i += 1) {
    const bg = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf0, offset: i * 16, size: 16 } }]);
    assert.ok(bg);
    assert.ok(cache.size <= 4096);
  }
  assert.equal(cache.size, 4096);

  // 6. Idempotent onDeviceLost(), clear(), destroy() release all grown scratch slots (32 slots)
  cache.onDeviceLost();
  cache.onDeviceLost();
  assert.equal(cache.size, 0);
  assert.equal(cache._scratchResA.every((v) => v === null), true);
  cache.destroy();
  cache.destroy();
  assert.equal(cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf0 } }]), null);
  assert.deepEqual(gpu.validationErrors, []);
});

// =============================================================================
// 3. bind_group_layout_guards.js Hardening
// =============================================================================

test('#2419/#663 bind_group_layout_guards: buffer binding types, dynamic offsets, texMeta.multisampled & zero-alloc dummy cache', () => {
  const {
    evaluateBufferBindingCompatibility,
    evaluateDynamicOffsetsCompatibility,
    isTextureViewCompatibleWithEntry,
    DummyTextureViewCache,
    VIEW_FIT,
  } = guardsMod;

  const device = {
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 128,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 1048576,
    },
  };

  // --- Buffer binding type guard (0 false positives + catches every WebGPU mismatch) ---
  const bufOut = {};
  const uniformLayout = { binding: 0, buffer: { type: 'uniform', minBindingSize: 64 } };
  const storageLayout = { binding: 1, buffer: { type: 'storage', minBindingSize: 16 } };
  const roStorageLayout = { binding: 2, buffer: { type: 'read-only-storage', minBindingSize: 16 } };

  // Valid uniform & storage & read-only-storage (0 false positives!)
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x40, size: 256, offset: 0, bufferSize: 512 }, uniformLayout, device, bufOut).compatible,
    true
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x80, size: 128, offset: 128, bufferSize: 512 }, storageLayout, device, bufOut).compatible,
    true
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x80, size: 64, offset: 0, bufferSize: 512 }, roStorageLayout, device, bufOut).compatible,
    true
  );
  // Omitted optional metadata must NOT false-positive
  assert.equal(
    evaluateBufferBindingCompatibility({ buffer: { destroyed: false }, offset: 0 }, uniformLayout, device, bufOut).compatible,
    true
  );

  // Mismatches caught cleanly:
  assert.equal(
    evaluateBufferBindingCompatibility({ destroyed: true, usage: 0x40, bufferSize: 256 }, uniformLayout, device, bufOut).mismatchKind,
    'destroyed-buffer'
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x80, bufferSize: 256 }, uniformLayout, device, bufOut).mismatchKind,
    'usage-mismatch'
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x40, bufferSize: 256 }, storageLayout, device, bufOut).mismatchKind,
    'usage-mismatch'
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x40, offset: 64, bufferSize: 512 }, uniformLayout, device, bufOut).mismatchKind,
    'unaligned-offset'
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x40, offset: 512, bufferSize: 512 }, uniformLayout, device, bufOut).mismatchKind,
    'oob-range'
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x40, offset: 0, bufferSize: 131072 }, uniformLayout, device, bufOut).mismatchKind,
    'exceeds-max-binding-size'
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x80, offset: 0, bufferSize: 2 }, { binding: 1, buffer: { type: 'storage' } }, device, bufOut).mismatchKind,
    'storage-size-too-small'
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x80, offset: 0, bufferSize: 18 }, { binding: 1, buffer: { type: 'storage' } }, device, bufOut).mismatchKind,
    'storage-size-unaligned'
  );
  assert.equal(
    evaluateBufferBindingCompatibility({ usage: 0x40, offset: 0, bufferSize: 32 }, uniformLayout, device, bufOut).mismatchKind,
    'below-min-binding-size'
  );

  // --- Dynamic offset guard (0 false positives + catches count/alignment/OOB/dummy/NaN) ---
  const dynOut = {};
  const layoutWithDyn = [
    { binding: 5, buffer: { type: 'storage', hasDynamicOffset: true } }, // sorted second (128B align)
    { binding: 1, buffer: { type: 'uniform', hasDynamicOffset: true } }, // sorted first (256B align)
    { binding: 2, buffer: { type: 'uniform', hasDynamicOffset: false } },
  ];
  assert.equal(evaluateDynamicOffsetsCompatibility([256, 128], layoutWithDyn, device, dynOut).ok, true);
  assert.equal(evaluateDynamicOffsetsCompatibility(new Uint32Array([512, 256]), layoutWithDyn, device, dynOut).ok, true);
  assert.equal(evaluateDynamicOffsetsCompatibility([256], layoutWithDyn, device, dynOut).mismatchKind, 'count-mismatch');
  assert.equal(evaluateDynamicOffsetsCompatibility([128, 128], layoutWithDyn, device, dynOut).mismatchKind, 'unaligned-offset');
  assert.equal(dynOut.failingIndex, 0);
  assert.equal(evaluateDynamicOffsetsCompatibility([256, 64], layoutWithDyn, device, dynOut).mismatchKind, 'unaligned-offset');
  assert.equal(dynOut.failingIndex, 1);

  const slotMeta = [
    { type: 'uniform', baseOffset: 0, bindingSize: 64, bufferSize: 512, isDummy: false },
    { type: 'storage', baseOffset: 0, bindingSize: 0, bufferSize: null, isDummy: true },
  ];
  assert.equal(evaluateDynamicOffsetsCompatibility([256, 0], slotMeta, device, dynOut).ok, true);
  assert.equal(evaluateDynamicOffsetsCompatibility([512, 0], slotMeta, device, dynOut).mismatchKind, 'oob-offset');
  assert.equal(evaluateDynamicOffsetsCompatibility([256, 128], slotMeta, device, dynOut).mismatchKind, 'dummy-nonzero-offset');
  assert.equal(evaluateDynamicOffsetsCompatibility([Number.NaN, 0], slotMeta, device, dynOut).mismatchKind, 'invalid-offset');

  // --- texMeta.multisampled without sampleCount caught + coercedDimension cleared ---
  const texOut = {};
  const msRes = isTextureViewCompatibleWithEntry(
    { texMeta: { dimension: '2d', depthOrArrayLayers: 4, multisampled: true } },
    { dimension: '2d-array' },
    { binding: 0, texture: { sampleType: 'float', viewDimension: '2d', multisampled: false } },
    texOut
  );
  assert.equal(msRes.compatible, false);
  assert.equal(msRes.fit, VIEW_FIT.UNFIXABLE);
  assert.equal(msRes.coercedDimension, null, 'coercedDimension must be cleared when multisample check fails');
  assert.equal(msRes.mismatchKind, 'ms->1x');

  // --- DummyTextureViewCache zero-alloc integer-keyed hot hits & idempotent teardown ---
  const gpu = createStrictMockGpu();
  const dummyCache = new DummyTextureViewCache({ device: gpu.device, maxEntries: 8 });
  const v2d = dummyCache.getOrCreateView('2d', 'float', false, false);
  const vStorage = dummyCache.getOrCreateView('2d', 'storage', false, true, 'rgba8unorm');
  const vStorage2 = dummyCache.getOrCreateView('2d', 'storage', false, true, 'r32uint');
  assert.ok(v2d && vStorage && vStorage2);
  assert.notStrictEqual(vStorage, vStorage2);
  for (let i = 0; i < 100; i += 1) {
    assert.strictEqual(dummyCache.getOrCreateView('2d', 'float', false, false), v2d);
    assert.strictEqual(dummyCache.getOrCreateView('2d', 'storage', false, true, 'rgba8unorm'), vStorage);
  }
  assert.equal(dummyCache.getStats().hits, 200);
  dummyCache.onDeviceLost();
  dummyCache.onDeviceLost();
  dummyCache.destroy();
  dummyCache.destroy();
  assert.equal(dummyCache.size, 0);
});

// =============================================================================
// 4. bind_group_packet_codec.js Packet Bounds, Stale Layout & High-Churn 3D Stability
// =============================================================================

test('#2419/#663 bind_group_packet_codec: rejects truncated/huge-count/corrupt packets cleanly and clears scratch refs', () => {
  const gpu = createStrictMockGpu({ retainBindGroupDesc: false });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = rsMod.installRenderStatePackets(processor);

  const emptyDv = new DataView(new ArrayBuffer(8));
  assert.equal(codecMod.createBindGroupLayout(handler, emptyDv, 0, 8), false);
  assert.equal(codecMod.createBindGroupLayout(handler, emptyDv, -4, 24), false);
  assert.equal(codecMod.createBindGroupLayout(handler, emptyDv, 0, 1024), false, 'payloadBytes > byteLength must fail cleanly');
  assert.equal(codecMod.createPipelineLayout(handler, emptyDv, 0, 8), false);
  assert.equal(codecMod.createPipelineLayout(handler, emptyDv, 0, 1024), false);
  assert.equal(codecMod.createBindGroup(handler, emptyDv, 0, 8), false);
  assert.equal(codecMod.createBindGroup(handler, emptyDv, 0, 1024), false);
  assert.equal(codecMod.setBindGroup(handler, emptyDv, 0, 8), false);
  assert.equal(codecMod.setBindGroup(handler, emptyDv, 0, 1024), false);
  assert.equal(codecMod.createSampler(handler, emptyDv, 0, 8), false);
  assert.equal(codecMod.createSampler(handler, null, 0), false);

  // Huge count > MAX_BIND_GROUP_ENTRIES / MAX_PIPELINE_LAYOUT_GROUPS / MAX_DYNAMIC_OFFSETS rejected cleanly
  const hugeBg = new DataView(new ArrayBuffer(16));
  hugeBg.setUint32(0, 1, true);
  hugeBg.setUint32(4, 1, true);
  hugeBg.setUint32(8, 0xffffffff, true);
  assert.equal(codecMod.decodeCreateBindGroup2Header(hugeBg, 0, 16), null);
  assert.equal(codecMod.createBindGroup(handler, hugeBg, 0, 16), false);

  // SetBindGroup2 invalid group index > 31 rejected cleanly
  const badGroupIdx = new DataView(new ArrayBuffer(16));
  badGroupIdx.setUint32(0, 99, true);
  badGroupIdx.setUint32(4, 1, true);
  badGroupIdx.setUint32(8, 0, true);
  assert.equal(codecMod.setBindGroup(handler, badGroupIdx, 0, 16), false);

  // Invalid BIND_RESOURCE_TYPE (99) in CreateBindGroup2 must fail cleanly AND clear scratch arrays!
  processor.executeCommandBuffer(
    concat(
      bufferPacket(10, 0x40, 256),
      bindGroupLayoutPacket(20, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 0, subtype: 0, minBindingSize: 64 },
      ])
    )
  );
  const corruptBg = new Uint8Array(16 + 2 * 48);
  const cdv = new DataView(corruptBg.buffer);
  cdv.setUint32(0, 30, true);
  cdv.setUint32(4, 20, true);
  cdv.setUint32(8, 2, true);
  // entry 0: valid buffer 10
  cdv.setUint32(16, 0, true);
  cdv.setUint32(20, 0, true);
  cdv.setUint32(24, 10, true);
  // entry 1: corrupt type 99
  cdv.setUint32(64, 1, true);
  cdv.setUint32(68, 99, true);
  cdv.setUint32(72, 10, true);
  assert.equal(codecMod.createBindGroup(handler, cdv, 0, corruptBg.byteLength), false);
  assert.equal(handler._scratchDedupResIds.length, 0, 'scratch dedupResIds cleared on error');
  assert.equal(handler._scratchDedupExtraObjs.length, 0, 'scratch dedupExtraObjs cleared on error');
  assert.equal(handler._scratchSeenBindings.size, 0, 'scratch seenBindings cleared on error');
  assert.equal(handler._scratchCreateBgResources[0], null, 'scratch bgResources[0] nulled on error');

  // Destroyed GPUBindGroupLayout in layoutsByContent / bindGroupLayouts / remapDeps rejected cleanly
  const bglRec = handler.bindGroupLayouts.get(20);
  bglRec.layout.destroy();
  const validBgPkt = bindGroup2Packet(31, 20, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }]);
  const validPayload = new DataView(validBgPkt.buffer, 8, validBgPkt.byteLength - 8);
  assert.equal(codecMod.createBindGroup(handler, validPayload, 0, validPayload.byteLength), false);
  assert.deepEqual(gpu.validationErrors, []);

  // sanitizeExplicitDynamicOffsets clamps NaN/negative safely and stays zero-alloc on valid offsets
  const validOffsets = [256, 0];
  const slotMeta = [
    { type: 'uniform', baseOffset: 0, bindingSize: 64, bufferSize: 512, isDummy: false },
    { type: 'uniform', baseOffset: 0, bindingSize: 64, bufferSize: 512, isDummy: false },
  ];
  assert.strictEqual(
    codecMod.sanitizeExplicitDynamicOffsets(handler, 1, { layoutId: 1, dynamicSlotMeta: slotMeta }, validOffsets),
    validOffsets,
    'valid offsets must return same array reference (zero-alloc)'
  );
  const clamped = codecMod.sanitizeExplicitDynamicOffsets(
    handler,
    1,
    { layoutId: 1, dynamicSlotMeta: slotMeta },
    [Number.NaN, -256]
  );
  assert.deepEqual(clamped, [0, 0]);
});

test('#2419/#663 High draw-count 3D-world frame: dynamic offsets, texture/buffer destroy & reuse, dedup hits, zero validation errors', () => {
  const gpu = createStrictMockGpu({ retainBindGroupDesc: false });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = rsMod.installRenderStatePackets(processor);

  const csCode = `
    @group(0) @binding(0) var<uniform> ubo: vec4<f32>;
    @group(0) @binding(1) var tex: texture_2d<f32>;
    @compute @workgroup_size(1) fn main() { _ = ubo; _ = tex; }
  `;
  const csBytes = new TextEncoder().encode(csCode);
  const csPayload = new Uint8Array(16 + csBytes.byteLength);
  const csDv = new DataView(csPayload.buffer);
  csDv.setUint32(0, 1, true);
  csDv.setUint32(4, 2, true);
  csDv.setUint32(8, csBytes.byteLength, true);
  csPayload.set(csBytes, 16);

  const plBuf = new Uint8Array(28);
  const plDv = new DataView(plBuf.buffer);
  plDv.setUint32(0, 30, true);
  plDv.setUint32(4, 1, true);
  plDv.setUint32(24, 20, true);

  const pipeBuf = new Uint8Array(32);
  const pipeDv = new DataView(pipeBuf.buffer);
  pipeDv.setUint32(0, 40, true);
  pipeDv.setUint32(4, 1, true);
  pipeDv.setUint32(8, 30, true);

  processor.executeCommandBuffer(
    concat(
      packet(OPCODES.CREATE_SHADER_MODULE, csPayload),
      bufferPacket(10, 0x40 | 0x08, 65536),
      createTexture2Packet({ id: 11, width: 32, height: 32, usage: 0x04 }),
      // binding 0: uniform with hasDynamicOffset (flags=1), binding 1: texture_2d float
      bindGroupLayoutPacket(20, [
        { binding: 0, visibility: 4, type: 0, subtype: 0, flags: 1, minBindingSize: 16 },
        { binding: 1, visibility: 4, type: 2, subtype: 0, dimension: 2 },
      ]),
      packet(OPCODES.CREATE_PIPELINE_LAYOUT, plBuf),
      packet(OPCODES.CREATE_COMPUTE_PIPELINE2, pipeBuf)
    )
  );

  // Issue 200 duplicate CreateBindGroup2 packets + 1,000 draws with dynamic offsets
  const chunks = [u32Packet(OPCODES.BEGIN_FRAME, []), u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [40])];
  for (let i = 0; i < 200; i += 1) {
    chunks.push(
      bindGroup2Packet(100 + i, 20, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 11 },
      ])
    );
  }
  for (let d = 0; d < 1000; d += 1) {
    chunks.push(setBindGroup2Packet(0, 100 + (d % 200), [(d % 64) * 256]));
    chunks.push(u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]));
  }
  chunks.push(u32Packet(OPCODES.PRESENT, []));
  processor.executeCommandBuffer(concat(...chunks));

  assert.equal(gpu.getCreateBindGroupCalls(), 1, '200 identical CreateBindGroup2 packets must dedup to 1 GPU bind group');
  assert.equal(handler._v2BindGroupDedupCache.hits, 199);
  assert.deepEqual(gpu.validationErrors, []);

  // Destroy texture 11, recreate texture 11 at same ID, and immediately dispatch again -> zero stale validation errors!
  processor.executeCommandBuffer(
    concat(
      u32Packet(OPCODES.DESTROY_RESOURCE, [11]),
      createTexture2Packet({ id: 11, width: 64, height: 64, usage: 0x04 }),
      u32Packet(OPCODES.BEGIN_FRAME, []),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [40]),
      setBindGroup2Packet(0, 100, [512]),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.PRESENT, [])
    )
  );
  assert.deepEqual(gpu.validationErrors, [], 'texture destroy + same-ID recreate must submit zero stale bind groups');
});

// =============================================================================
// 5. Classic Web Worker + Node Dual Compatibility (Double-Load Safe)
// =============================================================================

test('#2419/#663 All 4 hardened bind-group modules load twice cleanly in classic Web Worker VM', () => {
  const modules = [
    ['wgpu_enum_tables.js', 'PlayGta6WgpuEnumTables'],
    ['render_pass_packet_codec.js', 'PlayGta6RenderPassPacketCodec'],
    ['bind_group_cache.js', 'PlayGta6BindGroupCache'],
    ['bind_group_layout_guards.js', 'PlayGta6BindGroupLayoutGuards'],
    ['bind_group_v2_fastpath.js', 'PlayGta6BindGroupV2Fastpath'],
    ['bind_group_packet_codec.js', 'PlayGta6BindGroupPacketCodec'],
  ];
  const ctx = vm.createContext({
    console,
    performance,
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
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Promise,
  });
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...rels) => {
    for (const rel of rels) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const code = readFileSync(fullPath, 'utf8');
      assert.equal(/^\s*(?:import|export)\b/m.test(code), false, `${rel} must contain no ES import/export syntax`);
      vm.runInContext(code, ctx, { filename: fullPath });
    }
  };
  for (const [filename, globalName] of modules) {
    assert.doesNotThrow(() => {
      ctx.importScripts(`./${filename}`);
      ctx.importScripts(`./${filename}`);
    });
    assert.ok(ctx[globalName]);
    assert.equal(Object.isFrozen(ctx[globalName]), true);
  }
  assert.equal(typeof ctx.PlayGta6BindGroupLayoutGuards.evaluateBufferBindingCompatibility, 'function');
  assert.equal(typeof ctx.PlayGta6BindGroupLayoutGuards.evaluateDynamicOffsetsCompatibility, 'function');
  assert.equal(typeof ctx.PlayGta6BindGroupV2Fastpath.BindGroupV2DedupCache.prototype.lookupParallel, 'function');
});
