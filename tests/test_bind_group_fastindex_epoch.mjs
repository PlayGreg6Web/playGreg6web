// Unit & integration tests for #2419 zero-alloc bind-group cache optimizations:
//   1. O(1) resource mutation epoch fast-path + fallback soundness in isBindGroupDescriptorLive & isRemappedBgLive
//   2. Zero-string RemapFastIndex for groups 0-3 + dynamic offsets
//   3. Second-chance clock LRU for remappedBindGroups (zero Map delete+set churn on hit)
//   4. Packed numeric view key + zero-string PresentX fast path
//   5. Dual classic Web Worker (importScripts) + Node CommonJS compatibility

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

const fastIdxMod = require('../web/workers/bind_group_remap_fast_index.js');
const fastpathMod = require('../web/workers/bind_group_v2_fastpath.js');
const layoutCodecMod = require('../web/workers/bind_group_layout_codec.js');
const autoRemapMod = require('../web/workers/bind_group_auto_remap.js');
const bgCodecMod = require('../web/workers/bind_group_packet_codec.js');
const fallbackResMod = require('../web/workers/bind_group_fallback_resources.js');
const passCodecMod = require('../web/workers/render_pass_packet_codec.js');
const rsMod = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');

const { V2_OPCODES, TEXTURE_FORMAT_NAMES } = rsMod;

function formatCodeOf(name) {
  for (let i = 1; i < TEXTURE_FORMAT_NAMES.length; i += 1) {
    if (TEXTURE_FORMAT_NAMES[i] === name) return i;
  }
  throw new Error(`unknown format ${name}`);
}

function packet(opcode, payloadBytes) {
  const payload =
    payloadBytes instanceof Uint8Array
      ? payloadBytes
      : new Uint8Array(payloadBytes.buffer, payloadBytes.byteOffset, payloadBytes.byteLength);
  const out = new Uint8Array(8 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, 0, true);
  dv.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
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

function u32Packet(opcode, values) {
  const buf = new Uint8Array(values.length * 4);
  const dv = new DataView(buf.buffer);
  values.forEach((v, i) => dv.setUint32(i * 4, v >>> 0, true));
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
  width = 64,
  height = 64,
  layers = 1,
  mips = 1,
  samples = 1,
  usage = 0x14,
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
  dv.setUint8(30, 0);
  return packet(V2_OPCODES.CREATE_TEXTURE2, buf);
}

function createSampler2Packet(id, { filter = 1 } = {}) {
  const buf = new Uint8Array(24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint8(7, filter);
  dv.setUint8(8, filter);
  dv.setUint8(9, filter);
  dv.setUint16(12, 1, true);
  dv.setFloat32(20, 32, true);
  return packet(V2_OPCODES.CREATE_SAMPLER2, buf);
}

function bindGroupLayoutPacket(id, entries, flags = 0) {
  const buf = new Uint8Array(24 + entries.length * 24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
  dv.setUint32(8, flags, true);
  dv.setBigUint64(16, 0n, true);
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
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, buf);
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
    if (e.view) {
      dv.setUint8(o + 32, e.view.format || 0);
      dv.setUint8(o + 33, e.view.dimension || 0);
      dv.setUint8(o + 34, e.view.aspect || 0);
      dv.setUint16(o + 36, e.view.baseMip || 0, true);
      dv.setUint16(o + 38, e.view.mipCount || 0, true);
      dv.setUint32(o + 40, e.view.baseLayer || 0, true);
      dv.setUint32(o + 44, e.view.layerCount || 0, true);
    }
  });
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, buf);
}

function setBindGroup2Packet(index, id, offsets = []) {
  const buf = new Uint8Array(16 + offsets.length * 4);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, index, true);
  dv.setUint32(4, id, true);
  dv.setUint32(8, offsets.length, true);
  offsets.forEach((v, i) => dv.setUint32(16 + i * 4, v >>> 0, true));
  return packet(V2_OPCODES.SET_BIND_GROUP2, buf);
}

function createMockWebGpu() {
  let nextHandle = 1;
  const calls = { createBindGroup: [], createView: [] };
  const device = {
    features: new Set(),
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
    },
    createBuffer(desc) {
      const b = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          b.destroyed = true;
        },
      };
      return b;
    },
    createTexture(desc) {
      const t = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        destroyed: false,
        createView(viewDesc) {
          const v = {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            texture: t,
            viewDesc,
            destroyed: false,
          };
          calls.createView.push({ texture: t, desc: viewDesc, result: v });
          return v;
        },
        destroy() {
          t.destroyed = true;
        },
      };
      return t;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc, destroyed: false };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc, destroyed: false };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc, destroyed: false };
    },
    createBindGroup(desc) {
      const bg = {
        kind: 'GPUBindGroup',
        handle: nextHandle++,
        layout: desc.layout,
        entries: desc.entries.map((e) => ({ binding: e.binding, resource: e.resource })),
        destroyed: false,
      };
      calls.createBindGroup.push({ layout: desc.layout, entries: bg.entries, result: bg });
      return bg;
    },
    createComputePipeline(desc) {
      const bgls = [
        { kind: 'GPUBindGroupLayout', group: 0, handle: nextHandle++, destroyed: false },
        { kind: 'GPUBindGroupLayout', group: 1, handle: nextHandle++, destroyed: false },
        { kind: 'GPUBindGroupLayout', group: 2, handle: nextHandle++, destroyed: false },
        { kind: 'GPUBindGroupLayout', group: 3, handle: nextHandle++, destroyed: false },
      ];
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        layout: 'auto',
        getBindGroupLayout(g) {
          if (g < 0 || g >= bgls.length) throw new Error(`bad group ${g}`);
          return bgls[g];
        },
      };
    },
    createRenderPipeline(desc) {
      const bgls = [
        { kind: 'GPUBindGroupLayout', group: 0, handle: nextHandle++, destroyed: false },
        { kind: 'GPUBindGroupLayout', group: 1, handle: nextHandle++, destroyed: false },
        { kind: 'GPUBindGroupLayout', group: 2, handle: nextHandle++, destroyed: false },
        { kind: 'GPUBindGroupLayout', group: 3, handle: nextHandle++, destroyed: false },
      ];
      return {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        layout: 'auto',
        getBindGroupLayout(g) {
          if (g < 0 || g >= bgls.length) throw new Error(`bad group ${g}`);
          return bgls[g];
        },
      };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            draw() {},
            end() {},
          };
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = {
    canvas: { width: 1280, height: 720 },
    getCurrentTexture() {
      return {
        kind: 'swapchainTexture',
        width: 1280,
        height: 720,
        format: 'rgba8unorm',
        createView: () => ({ kind: 'swapchainView', handle: nextHandle++ }),
      };
    },
  };
  return { device, ctx, calls };
}

// =============================================================================
// 1. O(1) Resource Mutation Epoch (isBindGroupDescriptorLive & isRemappedBgLive)
// =============================================================================

test('#2419 O(1) resource mutation epoch skips O(K) scans when tracked and catches every mutation soundly', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { enableResourceReplay: false });
  const handler = rsMod.installRenderStatePackets(processor);

  // Opt in to tracked resource mutation epochs.
  processor._resourceMutationEpoch = 1;
  processor._resourceMutationEpochTracked = true;

  processor.executeCommandBuffer(
    concat(
      bufferPacket(10, 0x0040 | 0x0008, 256),
      createTexture2Packet({ id: 20, width: 32, height: 32, usage: 0x04 }),
      createSampler2Packet(30),
      bindGroupLayoutPacket(40, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 2, subtype: 0, dimension: 2 },
        { binding: 2, type: 1, subtype: 0 },
      ]),
      bindGroup2Packet(50, 40, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 20 },
        { binding: 2, type: 2, id: 30 },
      ])
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);
  // CreateBuffer + CreateTexture2 + CreateSampler2 + CreateBindGroupLayout each bumped _resourceMutationEpoch.
  const epochAfterSetup = processor._resourceMutationEpoch;
  assert.ok(
    epochAfterSetup >= 5,
    `createBuffer, createTexture2, createSampler2, and createBindGroupLayout must bump resource epoch (got ${epochAfterSetup})`
  );
  const desc50 = handler.bindGroupDescriptors.get(50);
  assert.equal(desc50._verifiedEpoch, epochAfterSetup, 'newly created bind group must be stamped at current epoch');

  // Creating another unrelated bind group MUST NOT thrash _resourceMutationEpoch.
  processor.executeCommandBuffer(
    bindGroup2Packet(51, 40, [
      { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
      { binding: 1, type: 1, id: 20 },
      { binding: 2, type: 2, id: 30 },
    ])
  );
  assert.equal(processor._resourceMutationEpoch, epochAfterSetup, 'CreateBindGroup2 must not bump resource epoch');

  // Spy on resource map .get() calls to prove steady-state SetBindGroup2 is strictly O(1).
  let texGets = 0;
  let bufGets = 0;
  let smpGets = 0;
  const origTexGet = processor.textures.get.bind(processor.textures);
  const origBufGet = processor.buffers.get.bind(processor.buffers);
  const origSmpGet = processor.samplers.get.bind(processor.samplers);
  processor.textures.get = (k) => {
    texGets += 1;
    return origTexGet(k);
  };
  processor.buffers.get = (k) => {
    bufGets += 1;
    return origBufGet(k);
  };
  processor.samplers.get = (k) => {
    smpGets += 1;
    return origSmpGet(k);
  };

  // 100 SetBindGroup2 calls at same epoch -> ZERO resource map lookups!
  for (let i = 0; i < 100; i += 1) {
    processor.executeCommandBuffer(setBindGroup2Packet(0, 50));
  }
  assert.equal(texGets, 0, 'O(1) epoch fast-path must skip proc.textures.get');
  assert.equal(bufGets, 0, 'O(1) epoch fast-path must skip proc.buffers.get');
  assert.equal(smpGets, 0, 'O(1) epoch fast-path must skip proc.samplers.get');

  // Unrelated epoch bump -> re-verifies ONCE (1 get each), re-stamps new epoch, then O(1) again!
  const nextEpoch = fastIdxMod.bumpResourceMutationEpoch(processor);
  assert.equal(nextEpoch, epochAfterSetup + 1);
  processor.executeCommandBuffer(setBindGroup2Packet(0, 50));
  assert.equal(texGets, 1);
  assert.equal(bufGets, 1);
  assert.equal(smpGets, 1);
  assert.equal(desc50._verifiedEpoch, nextEpoch);

  for (let i = 0; i < 20; i += 1) {
    processor.executeCommandBuffer(setBindGroup2Packet(0, 50));
  }
  assert.equal(texGets, 1, 'subsequent binds after re-stamp must return to O(1)');

  // Destroying texture 20 via DestroyResource automatically bumps epoch (even when remappedBindGroups is empty!)
  const epochBeforeDestroy = processor._resourceMutationEpoch;
  processor.executeCommandBuffer(u32Packet(OPCODES.DESTROY_RESOURCE, [20]));
  assert.ok(
    processor._resourceMutationEpoch > epochBeforeDestroy,
    'DestroyResource must bump _resourceMutationEpoch even with empty remappedBindGroups'
  );

  // Next SetBindGroup2 detects stale texture 20 and rebuilds bind group 50 cleanly!
  const bgsBeforeRebuild = gpu.calls.createBindGroup.length;
  processor.executeCommandBuffer(setBindGroup2Packet(0, 50));
  assert.ok(
    gpu.calls.createBindGroup.length > bgsBeforeRebuild,
    'stale bind group must rebuild after backing texture destroy'
  );
  assert.equal(handler.telemetry.staleBindGroupRebuilds, 1);

  // markDestroyedDummyObject also bumps both _dummyMutationEpoch and _resourceMutationEpoch!
  const dummyObj = { kind: 'GPUBuffer', destroyed: false };
  const epochBeforeDummy = processor._resourceMutationEpoch;
  fallbackResMod.markDestroyedDummyObject(handler, dummyObj);
  assert.ok(handler._dummyMutationEpoch > 0);
  assert.equal(processor._resourceMutationEpoch, epochBeforeDummy + 1);
});

test('#2419 O(1) epoch fast-path falls back to O(K) scan whenever untracked or epoch === undefined', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { enableResourceReplay: false });
  const handler = rsMod.installRenderStatePackets(processor);

  // Untracked mock processor: _resourceMutationEpoch is undefined (default).
  assert.equal(processor._resourceMutationEpoch, undefined);

  const tex = gpu.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const view = tex.createView();
  processor.textures.set(77, tex);
  const deps = {
    device: gpu.device,
    deviceGen: 0,
    layout: { destroyed: false },
    texIds: [77],
    texObjs: [tex],
    bufIds: null,
    bufObjs: null,
    smpIds: null,
    smpObjs: null,
    extraObjs: [view],
  };
  const bg = { kind: 'GPUBindGroup', destroyed: false };

  assert.equal(layoutCodecMod.isRemappedBgLive(handler, bg, deps), true);
  assert.equal(deps._verifiedEpoch, undefined, 'untracked processor must not stamp _verifiedEpoch');

  // Silent overwrite in proc.textures WITHOUT bumping any epoch -> MUST still detect staleness!
  const tex2 = gpu.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  processor.textures.set(77, tex2);
  assert.equal(
    layoutCodecMod.isRemappedBgLive(handler, bg, deps),
    false,
    'untracked O(K) fallback must detect silent texture replacement immediately'
  );

  // Now test tracked mode on isRemappedBgLive: O(1) hit + immediate detection on bumpResourceMutationEpoch!
  processor._resourceMutationEpoch = 10;
  processor._resourceMutationEpochTracked = true;
  deps.texObjs[0] = tex2;
  deps.extraObjs[0] = tex2.createView();

  let getCount = 0;
  const origGet = processor.textures.get.bind(processor.textures);
  processor.textures.get = (k) => {
    getCount += 1;
    return origGet(k);
  };

  assert.equal(layoutCodecMod.isRemappedBgLive(handler, bg, deps), true);
  assert.equal(getCount, 1);
  assert.equal(deps._verifiedEpoch, 10);

  for (let i = 0; i < 50; i += 1) {
    assert.equal(layoutCodecMod.isRemappedBgLive(handler, bg, deps), true);
  }
  assert.equal(getCount, 1, 'tracked isRemappedBgLive must be strictly O(1) at same epoch');

  tex2.destroyed = true;
  layoutCodecMod.bumpResourceMutationEpoch(processor);
  assert.equal(layoutCodecMod.isRemappedBgLive(handler, bg, deps), false);
  assert.equal(deps._verifiedEpoch, -1);
});

// =============================================================================
// 2. Zero-String RemapFastIndex for Groups 0-3 + Dynamic Offsets
// =============================================================================

test('#2419 RemapFastIndex supports groups 0-3, dynamic offsets, bounded buckets, and O(1) key/pipeline invalidation', () => {
  const idx = new fastIdxMod.RemapFastIndex();
  assert.strictEqual(fastpathMod.RemapFastIndex, fastIdxMod.RemapFastIndex);

  const bgG0 = { id: 'g0' };
  const bgG1 = { id: 'g1' };
  const bgG2 = { id: 'g2' };
  const bgG3 = { id: 'g3' };
  const bgDyn0 = { id: 'dyn0' };
  const bgDyn3 = { id: 'dyn3' };

  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'r:10:100', bgG0, 100), true);
  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'r:10:g1:101', bgG1, 101), true);
  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'c:20:g2:102', bgG2, 102), true);
  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'c:20:g3:103', bgG3, 103), true);
  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'r:10:100@0=256,2=512', bgDyn0, 100), true);
  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'c:20:g3:103@5=1024', bgDyn3, 103), true);

  // Rejects variant pipelines, group >= 4, and malformed keys cleanly.
  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'r:10:pv9:100', { id: 'pv' }, 100), false);
  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'r:10:g4:100', { id: 'g4' }, 100), false);
  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'r:10:', { id: 'bad1' }), false);
  assert.equal(fastIdxMod.indexRemappedCacheKey(idx, 'r:10:100@', { id: 'bad2' }), false);

  assert.strictEqual(idx.get(false, 10, 100).value, bgG0);
  assert.strictEqual(idx.getGroup(false, 1, 10, 101).value, bgG1);
  assert.strictEqual(idx.getGroup(true, 2, 20, 102).value, bgG2);
  assert.strictEqual(idx.getGroup(true, 3, 20, 103).value, bgG3);

  const b2 = new Int32Array([0, 2]);
  const o2 = new Uint32Array([256, 512]);
  assert.strictEqual(idx.getDyn(false, 0, 10, 100, b2, o2, 2).value, bgDyn0);

  const b1 = new Int32Array([5]);
  const o1 = new Uint32Array([1024]);
  assert.strictEqual(idx.getDyn(true, 3, 20, 103, b1, o1, 1).value, bgDyn3);

  // Exact O(1) deleteByCacheKey for dynamic and higher-group keys.
  assert.equal(idx.deleteByCacheKey('r:10:100@0=256,2=512'), true);
  assert.equal(idx.getDyn(false, 0, 10, 100, b2, o2, 2), undefined);
  assert.strictEqual(idx.get(false, 10, 100).value, bgG0, 'deleting dyn key must not affect zero-dyn key');

  // deletePipeline removes all groups 0-3 and dynamic buckets for that pipeline only.
  assert.equal(idx.deletePipeline(true, 20), true);
  assert.equal(idx.getGroup(true, 2, 20, 102), undefined);
  assert.equal(idx.getGroup(true, 3, 20, 103), undefined);
  assert.equal(idx.getDyn(true, 3, 20, 103, b1, o1, 1), undefined);
  assert.strictEqual(idx.getGroup(false, 1, 10, 101).value, bgG1);

  // Dynamic bucket size stays strictly bounded at MAX_DYN_ENTRIES_PER_BUCKET (32).
  const sb = new Int32Array([0]);
  const so = new Uint32Array([0]);
  for (let i = 1; i <= 80; i += 1) {
    so[0] = i * 256;
    idx.setDyn(false, 0, 99, 500, sb, so, 1, { id: i }, `r:99:500@0=${so[0]}`);
  }
  const bucket = idx.renderDynGroups[0].get(99).get(500);
  assert.equal(bucket.entries.length, fastIdxMod.MAX_DYN_ENTRIES_PER_BUCKET);
  idx.clear();
  assert.equal(idx.totalSize, 0);
});

test('#2419 remapBindGroupForAutoLayout hits RemapFastIndex across groups 0-3 & dynamic offsets with zero Map LRU churn', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { enableResourceReplay: false });
  const handler = rsMod.installRenderStatePackets(processor, { remappedBindGroupCacheLimit: 64 });
  processor._resourceMutationEpoch = 1;
  processor._resourceMutationEpochTracked = true;

  const buf = gpu.device.createBuffer({ size: 4096, usage: 0x0040 | 0x0080 | 0x0008 });
  const tex = gpu.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const view = tex.createView();
  processor.buffers.set(300, buf);
  processor.textures.set(301, tex);

  const desc = {
    id: 400,
    layoutId: 10,
    resources: [
      {
        binding: 0,
        kind: 'uniform',
        resource: { buffer: buf, offset: 0, size: 256 },
        boundResource: { buffer: buf, offset: 0, size: 256 },
        buffer: buf,
        bufferObj: buf,
        bufferId: 300,
        bufferSize: 4096,
        bufferUsage: 0x0040 | 0x0080 | 0x0008,
        offset: 0,
        size: 256,
        hasDynamicOffset: true,
        dynamicOffsetIndex: 0,
        isDummy: false,
      },
      {
        binding: 1,
        kind: 'texture',
        resource: view,
        boundResource: view,
        planeTextureId: 301,
        textureObj: tex,
        textureDimension: '2d',
        viewDimension: '2d',
        textureUsage: 0x04,
        textureFormat: 'rgba8unorm',
        isDummy: false,
      },
    ],
  };
  handler.bindGroupDescriptors.set(400, desc);

  const renderPipe = gpu.device.createRenderPipeline({});
  const computePipe = gpu.device.createComputePipeline({});
  processor.pipelines.set(70, renderPipe);
  processor.computePipelines.set(71, computePipe);

  const wgslBindings = [
    { binding: 0, kind: 'uniform', minBindingSize: 64 },
    { binding: 1, kind: 'texture', viewDimension: '2d', sampleType: 'float' },
  ];

  // Warm cache across group 0, group 1, group 2, group 3 (render & compute) + dynamic offsets.
  const out = { status: '', bindGroup: null };
  const rG0Zero = autoRemapMod.remapBindGroupForAutoLayout(handler, false, 70, renderPipe, 0, wgslBindings, 400, desc, [0], out).bindGroup;
  const rG0Dyn = autoRemapMod.remapBindGroupForAutoLayout(handler, false, 70, renderPipe, 0, wgslBindings, 400, desc, [512], out).bindGroup;
  const rG2Zero = autoRemapMod.remapBindGroupForAutoLayout(handler, false, 70, renderPipe, 2, wgslBindings, 400, desc, [0], out).bindGroup;
  const cG3Zero = autoRemapMod.remapBindGroupForAutoLayout(handler, true, 71, computePipe, 3, wgslBindings, 400, desc, [0], out).bindGroup;
  const cG3Dyn = autoRemapMod.remapBindGroupForAutoLayout(handler, true, 71, computePipe, 3, wgslBindings, 400, desc, [1024], out).bindGroup;

  assert.ok(rG0Zero && rG0Dyn && rG2Zero && cG3Zero && cG3Dyn);
  assert.notStrictEqual(rG0Zero, rG0Dyn);
  assert.notStrictEqual(cG3Zero, cG3Dyn);
  assert.equal(handler._remapFastIndex.totalSize, 5);

  // Spy on remappedBindGroups.delete & .set to prove ZERO LRU churn across 500 hot hits!
  let mapDeletes = 0;
  let mapSets = 0;
  const origDel = handler.remappedBindGroups.delete.bind(handler.remappedBindGroups);
  const origSet = handler.remappedBindGroups.set.bind(handler.remappedBindGroups);
  handler.remappedBindGroups.delete = (k) => {
    mapDeletes += 1;
    return origDel(k);
  };
  handler.remappedBindGroups.set = (k, v) => {
    mapSets += 1;
    return origSet(k, v);
  };

  const bgsBefore = gpu.calls.createBindGroup.length;
  for (let i = 0; i < 100; i += 1) {
    assert.strictEqual(autoRemapMod.remapBindGroupForAutoLayout(handler, false, 70, renderPipe, 0, wgslBindings, 400, desc, [0], out).bindGroup, rG0Zero);
    assert.strictEqual(autoRemapMod.remapBindGroupForAutoLayout(handler, false, 70, renderPipe, 0, wgslBindings, 400, desc, [512], out).bindGroup, rG0Dyn);
    assert.strictEqual(autoRemapMod.remapBindGroupForAutoLayout(handler, false, 70, renderPipe, 2, wgslBindings, 400, desc, [0], out).bindGroup, rG2Zero);
    assert.strictEqual(autoRemapMod.remapBindGroupForAutoLayout(handler, true, 71, computePipe, 3, wgslBindings, 400, desc, [0], out).bindGroup, cG3Zero);
    assert.strictEqual(autoRemapMod.remapBindGroupForAutoLayout(handler, true, 71, computePipe, 3, wgslBindings, 400, desc, [1024], out).bindGroup, cG3Dyn);
  }
  assert.equal(gpu.calls.createBindGroup.length, bgsBefore, 'all 500 lookups must hit cache');
  assert.equal(mapDeletes, 0, 'second-chance clock LRU must perform zero Map.delete on cache hits');
  assert.equal(mapSets, 0, 'second-chance clock LRU must perform zero Map.set on cache hits');

  // Destroying texture 301 invalidates ALL 5 entries across groups 0-3 & dynamic offsets!
  handler.remappedBindGroups.delete = origDel;
  handler.remappedBindGroups.set = origSet;
  handler.destroyResource(301);
  assert.equal(handler.remappedBindGroups.size, 0);
  assert.equal(handler._remapFastIndex.totalSize, 0);
  assert.equal(handler._remappedBgClockRef.size, 0);
});

// =============================================================================
// 3. Second-Chance Clock LRU Eviction Semantics
// =============================================================================

test('#2419 second-chance clock LRU spares referenced entries once and stays strictly bounded', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { enableResourceReplay: false });
  const handler = rsMod.installRenderStatePackets(processor, { remappedBindGroupCacheLimit: 4 });

  handler._cacheRemappedBindGroup('r:1:1', { id: 1 }, 'r:1', 1);
  handler._cacheRemappedBindGroup('r:1:2', { id: 2 }, 'r:1', 2);
  handler._cacheRemappedBindGroup('r:1:3', { id: 3 }, 'r:1', 3);
  handler._cacheRemappedBindGroup('r:1:4', { id: 4 }, 'r:1', 4);
  assert.equal(handler.remappedBindGroups.size, 4);

  // Reference oldest entry 'r:1:1' (no Map delete/set!).
  let deletes = 0;
  const origDel = handler.remappedBindGroups.delete.bind(handler.remappedBindGroups);
  handler.remappedBindGroups.delete = (k) => {
    deletes += 1;
    return origDel(k);
  };
  fastIdxMod.touchRemappedBgClockRef(handler, 'r:1:1', handler._remapFastIndex.get(false, 1, 1));
  assert.equal(deletes, 0, 'touchRemappedBgClockRef must not delete from Map');
  assert.equal(handler._remapFastIndex.get(false, 1, 1).ref, true);
  handler.remappedBindGroups.delete = origDel;

  // Inserting 'r:1:5' gives 'r:1:1' a second chance (clearing its ref bit) and evicts 'r:1:2'!
  handler._cacheRemappedBindGroup('r:1:5', { id: 5 }, 'r:1', 5);
  assert.equal(handler.remappedBindGroups.size, 4);
  assert.equal(handler.remappedBindGroups.has('r:1:1'), true, 'referenced oldest entry must survive one sweep');
  assert.equal(handler.remappedBindGroups.has('r:1:2'), false, 'unreferenced entry 2 must be evicted');
  assert.equal(handler._remapFastIndex.get(false, 1, 1).ref, false, 'second-chance sweep clears ref bit');
  assert.equal(handler._remapFastIndex.get(false, 1, 2), undefined);

  // Reference ALL 4 surviving entries -> inserting 'r:1:6' still terminates cleanly and evicts 1 entry!
  for (const key of handler.remappedBindGroups.keys()) {
    fastIdxMod.touchRemappedBgClockRef(handler, key);
  }
  handler._cacheRemappedBindGroup('r:1:6', { id: 6 }, 'r:1', 6);
  assert.equal(handler.remappedBindGroups.size, 4);
  assert.equal(handler._remapFastIndex.totalSize, 4);
  assert.ok(handler._remappedBgClockRef.size <= 4);
});

// =============================================================================
// 4. Packed Numeric View Key & Zero-String PresentX Fast Path
// =============================================================================

test('#2419 packPresentXViewDescKey packs standard descriptors to integers and falls back on extended descriptors', () => {
  const { packTextureViewKey } = fastpathMod;
  const { buildTextureViewKey } = passCodecMod;
  const { packPresentXViewDescKey } = fastIdxMod;

  assert.equal(packPresentXViewDescKey(null, packTextureViewKey, buildTextureViewKey), 0);
  assert.equal(packPresentXViewDescKey({}, packTextureViewKey, buildTextureViewKey), 0);

  const k1 = packPresentXViewDescKey(
    { format: 'rgba8unorm', dimension: '2d', aspect: 'all', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
    packTextureViewKey,
    buildTextureViewKey
  );
  const k2 = packPresentXViewDescKey(
    { format: 'rgba8unorm', dimension: '2d', aspect: 'all', baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
    packTextureViewKey,
    buildTextureViewKey
  );
  const k3 = packPresentXViewDescKey(
    { format: 'bgra8unorm', dimension: '2d', aspect: 'all', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 },
    packTextureViewKey,
    buildTextureViewKey
  );
  assert.equal(typeof k1, 'number');
  assert.equal(typeof k2, 'number');
  assert.equal(typeof k3, 'number');
  assert.ok(k1 > 0 && k2 > 0 && k3 > 0);
  assert.notEqual(k1, k2);
  assert.notEqual(k1, k3);

  // Out-of-range mipLevel (>= 32) falls back cleanly to exact buildTextureViewKey string.
  const extendedDesc = {
    format: 'rgba8unorm',
    dimension: '2d',
    aspect: 'all',
    baseMipLevel: 35,
    mipLevelCount: 1,
    baseArrayLayer: 0,
    arrayLayerCount: 1,
  };
  const kExt = packPresentXViewDescKey(extendedDesc, packTextureViewKey, buildTextureViewKey);
  assert.equal(kExt, buildTextureViewKey(extendedDesc));
});

test('#2419 PresentX fast paths (layout_codec & v2_builder) reuse packed view keys and handle invalidation cleanly', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { enableResourceReplay: false });
  const handler = rsMod.installRenderStatePackets(processor);

  const rgbaCode = formatCodeOf('rgba8unorm');
  processor.executeCommandBuffer(
    concat(
      createTexture2Packet({ id: 10, width: 128, height: 128, mips: 4, usage: 0x14, format: rgbaCode }),
      createSampler2Packet(20, { filter: 1 }),
      bindGroupLayoutPacket(30, [
        { binding: 0, type: 2, subtype: 0, dimension: 2 },
        { binding: 1, type: 1, subtype: 0 },
      ]),
      bindGroup2Packet(40, 30, [
        { binding: 0, type: 1, id: 10, view: { dimension: 2, baseMip: 0, mipCount: 1, layerCount: 1 } },
        { binding: 1, type: 2, id: 20 },
      ]),
      // Identical second PresentX bind group hits packed fast path in bind_group_v2_builder.js!
      bindGroup2Packet(41, 30, [
        { binding: 0, type: 1, id: 10, view: { dimension: 2, baseMip: 0, mipCount: 1, layerCount: 1 } },
        { binding: 1, type: 2, id: 20 },
      ]),
      // Different mip level MUST miss (packed view key differs)!
      bindGroup2Packet(42, 30, [
        { binding: 0, type: 1, id: 10, view: { dimension: 2, baseMip: 1, mipCount: 1, layerCount: 1 } },
        { binding: 1, type: 2, id: 20 },
      ])
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(handler.telemetry.presentxBindGroupCacheMisses, 2);
  assert.equal(handler.telemetry.presentxBindGroupCacheHits, 1);
  assert.strictEqual(processor.bindGroups.get(40), processor.bindGroups.get(41));
  assert.notStrictEqual(processor.bindGroups.get(40), processor.bindGroups.get(42));

  // Verify stored entries carry numeric packed viewDescKey and fast plane index.
  for (const entry of handler.presentxBindGroupCache.values()) {
    assert.equal(typeof entry.viewDescKey, 'number', 'PresentX entry viewDescKey must be packed number');
  }
  assert.equal(handler._presentxFastByPlane.get(10).length, 2);

  // Direct getOrCreatePresentXPlaneBindGroup fast path hit (matching viewDesc without override format).
  const layout30 = handler.bindGroupLayouts.get(30).layout;
  const smp20 = processor.samplers.get(20);
  const out = { view: null, bindGroup: null, hit: false, cacheKey: '' };
  const pxA = handler.getOrCreatePresentXPlaneBindGroup(
    {
      planeTextureId: 10,
      viewDesc: { dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, arrayLayerCount: 1 },
      sampler: smp20,
      samplerId: 20,
      layout: layout30,
      layoutId: 30,
      textureBinding: 0,
      samplerBinding: 1,
    },
    out
  );
  assert.equal(pxA.hit, true, 'direct PresentX lookup must hit cached entry from v2 builder');
  assert.strictEqual(pxA.bindGroup, processor.bindGroups.get(40));

  // External direct Map eviction (as done by MemoryPressureController trimToBytes) is safely detected!
  handler.presentxBindGroupCache.delete(pxA.cacheKey);
  const pxAfterTrim = handler.getOrCreatePresentXPlaneBindGroup(
    {
      planeTextureId: 10,
      viewDesc: { dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, arrayLayerCount: 1 },
      sampler: smp20,
      samplerId: 20,
      layout: layout30,
      layoutId: 30,
      textureBinding: 0,
      samplerBinding: 1,
    },
    out
  );
  assert.equal(pxAfterTrim.hit, false, 'externally evicted PresentX entry must miss and rebuild cleanly');

  handler.invalidatePresentXCache();
  assert.equal(handler.presentxBindGroupCache.size, 0);
  assert.equal(handler._presentxFastByPlane.size, 0);
});

// =============================================================================
// 5. Dual Classic Web Worker + Node CommonJS Compatibility & Line Budget
// =============================================================================

test('#2419 bind_group_remap_fast_index.js stays <= 1,500 lines and loads twice in classic Web Worker VM cleanly', () => {
  const srcPath = path.join(WORKERS_DIR, 'bind_group_remap_fast_index.js');
  const src = readFileSync(srcPath, 'utf8');
  const lines = src.split('\n').length;
  assert.ok(lines <= 1500, `bind_group_remap_fast_index.js must stay <= 1,500 lines, got ${lines}`);

  const esSyntaxRe = /^\s*(import\s+[\s{*]|export\s+(default|const|let|var|function|class|\{))/m;
  assert.equal(esSyntaxRe.test(src), false, 'must contain zero ES module syntax');

  const sandbox = {
    console,
    Map,
    Set,
    Int32Array,
    Uint32Array,
    ArrayBuffer,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);

  assert.doesNotThrow(() => {
    vm.runInContext(src, ctx, { filename: 'bind_group_remap_fast_index.js' });
    vm.runInContext(src, ctx, { filename: 'bind_group_remap_fast_index.js' });
  });

  const api = ctx.PlayGta6BindGroupRemapFastIndex;
  assert.ok(api && Object.isFrozen(api));
  assert.equal(typeof api.RemapFastIndex, 'function');
  assert.equal(typeof api.bumpResourceMutationEpoch, 'function');
  assert.equal(typeof api.packPresentXViewDescKey, 'function');
  assert.equal(typeof api.touchRemappedBgClockRef, 'function');

  // Zero leaked top-level lexical bindings.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const RemapFastIndex = 1;
      const bumpResourceMutationEpoch = 2;
      const packPresentXViewDescKey = 3;
      const touchRemappedBgClockRef = 4;
      `,
      ctx
    );
  });
});
