import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const fastpath = require('../web/workers/bind_group_v2_fastpath.js');
const passCodec = require('../web/workers/render_pass_packet_codec.js');
const rs = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');

const { V2_OPCODES, SWAPCHAIN_TEXTURE_ID, TEXTURE_FORMAT_NAMES } = rs;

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

function shaderPacket(id, stage, code) {
  const bytes = new TextEncoder().encode(code);
  const buf = new Uint8Array(16 + bytes.byteLength);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, stage, true);
  dv.setUint32(8, bytes.byteLength, true);
  buf.set(bytes, 16);
  return packet(OPCODES.CREATE_SHADER_MODULE, buf);
}

function createTexture2Packet({ id, width = 64, height = 64, layers = 1, mips = 1, samples = 1, usage = 0x14, dim = 1, format = formatCodeOf('rgba8unorm') }) {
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
  dv.setUint8(4, 0);
  dv.setUint8(5, 0);
  dv.setUint8(6, 0);
  dv.setUint8(7, filter);
  dv.setUint8(8, filter);
  dv.setUint8(9, filter);
  dv.setUint8(10, 0);
  dv.setUint16(12, 1, true);
  dv.setFloat32(16, 0, true);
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

function pipelineLayoutPacket(id, groupLayoutIds) {
  const buf = new Uint8Array(24 + groupLayoutIds.length * 4);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, groupLayoutIds.length, true);
  dv.setUint32(8, 0, true);
  dv.setBigUint64(16, 0n, true);
  groupLayoutIds.forEach((gid, i) => dv.setUint32(24 + i * 4, gid, true));
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, buf);
}

function createComputePipeline2Packet(id, csId, layoutId = 0) {
  const buf = new Uint8Array(32);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, csId, true);
  dv.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, buf);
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

function beginRenderPassPacket({ colors = [], depthStencil = null } = {}) {
  const buf = new Uint8Array(368);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, colors.length, true);
  colors.forEach((c, i) => {
    if (!c) return;
    const o = 8 + i * 40;
    dv.setUint32(o, c.textureId, true);
    dv.setUint8(o + 4, c.loadOp ?? 2);
    dv.setUint8(o + 5, c.storeOp ?? 1);
    const cv = c.clearValue || [0, 0, 0, 1];
    dv.setFloat32(o + 24, cv[0], true);
    dv.setFloat32(o + 28, cv[1], true);
    dv.setFloat32(o + 32, cv[2], true);
    dv.setFloat32(o + 36, cv[3], true);
  });
  if (depthStencil) {
    const d = 328;
    dv.setUint32(d, depthStencil.textureId, true);
    dv.setUint8(d + 4, depthStencil.depthLoadOp ?? 2);
    dv.setUint8(d + 5, depthStencil.depthStoreOp ?? 1);
    dv.setUint8(d + 6, depthStencil.stencilLoadOp ?? 0);
    dv.setUint8(d + 7, depthStencil.stencilStoreOp ?? 0);
    dv.setFloat32(d + 24, depthStencil.depthClearValue ?? 1.0, true);
    dv.setUint32(d + 28, depthStencil.stencilClearValue ?? 0, true);
    dv.setUint8(d + 32, depthStencil.depthReadOnly ? 1 : 0);
    dv.setUint8(d + 33, depthStencil.stencilReadOnly ? 1 : 0);
  }
  return packet(V2_OPCODES.BEGIN_RENDER_PASS, buf);
}

function createMockWebGpu({ retainBindGroupDesc = true, noRetainPassDescriptor = false } = {}) {
  let nextHandle = 1;
  const calls = {
    createBuffer: [],
    createTexture: [],
    createView: [],
    createSampler: [],
    createBindGroupLayout: [],
    createPipelineLayout: [],
    createBindGroup: [],
    createComputePipeline: [],
    beginRenderPass: [],
    beginComputePass: [],
    passOps: [],
    getCurrentTexture: 0,
    submit: 0,
  };

  const device = {
    features: new Set(),
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
    },
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          buf.destroyed = true;
        },
        mapAsync() {
          return Promise.resolve();
        },
        getMappedRange() {
          return new ArrayBuffer(desc.size);
        },
        unmap() {},
      };
      calls.createBuffer.push({ desc, result: buf });
      return buf;
    },
    createTexture(desc) {
      const tex = {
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
          const view = {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            textureHandle: tex.handle,
            viewDesc,
            destroyed: false,
          };
          calls.createView.push({ texture: tex, desc: viewDesc, result: view });
          return view;
        },
        destroy() {
          tex.destroyed = true;
        },
      };
      calls.createTexture.push({ desc, result: tex });
      return tex;
    },
    createSampler(desc) {
      const s = { kind: 'GPUSampler', handle: nextHandle++, desc, destroyed: false };
      calls.createSampler.push({ desc, result: s });
      return s;
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      const bgl = { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
      calls.createBindGroupLayout.push({ desc, result: bgl });
      return bgl;
    },
    createPipelineLayout(desc) {
      const pl = { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
      calls.createPipelineLayout.push({ desc, result: pl });
      return pl;
    },
    createBindGroup(desc) {
      const bg = retainBindGroupDesc
        ? { kind: 'GPUBindGroup', handle: nextHandle++, desc, destroyed: false }
        : { kind: 'GPUBindGroup', handle: nextHandle++, destroyed: false };
      calls.createBindGroup.push({
        layout: desc.layout,
        entryCount: desc.entries.length,
        entriesRef: desc.entries,
        result: bg,
      });
      return bg;
    },
    createComputePipeline(desc) {
      const autoBgl = { kind: 'GPUBindGroupLayout', autoFor: nextHandle };
      const cp = {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout(i) {
          if (i !== 0) throw new Error(`bad group ${i}`);
          return autoBgl;
        },
      };
      calls.createComputePipeline.push({ desc, result: cp, autoBgl });
      return cp;
    },
    createCommandEncoder() {
      const enc = {
        _noRetainPassDescriptor: noRetainPassDescriptor,
        beginRenderPass(desc) {
          calls.beginRenderPass.push({
            descRef: desc,
            colorAttachmentsRef: desc.colorAttachments,
            color0Ref: desc.colorAttachments[0],
            clearValueRef: desc.colorAttachments[0] && desc.colorAttachments[0].clearValue,
            clearR: desc.colorAttachments[0] && desc.colorAttachments[0].clearValue
              ? desc.colorAttachments[0].clearValue.r
              : undefined,
            depthRef: desc.depthStencilAttachment,
            timestampWrites: desc.timestampWrites,
          });
          return {
            kind: 'renderPass',
            handle: nextHandle++,
            setPipeline(p) {
              calls.passOps.push({ pass: 'render', op: 'setPipeline', args: [p] });
            },
            setBindGroup(...args) {
              calls.passOps.push({ pass: 'render', op: 'setBindGroup', args });
            },
            setBlendConstant(c) {
              calls.passOps.push({
                pass: 'render',
                op: 'setBlendConstant',
                ref: c,
                r: c.r,
                g: c.g,
                b: c.b,
                a: c.a,
              });
            },
            setViewport(...args) {
              calls.passOps.push({ pass: 'render', op: 'setViewport', args });
            },
            setScissorRect(...args) {
              calls.passOps.push({ pass: 'render', op: 'setScissorRect', args });
            },
            setStencilReference(r) {
              calls.passOps.push({ pass: 'render', op: 'setStencilReference', args: [r] });
            },
            draw(...args) {
              calls.passOps.push({ pass: 'render', op: 'draw', args });
            },
            end() {
              calls.passOps.push({ pass: 'render', op: 'end', args: [] });
            },
          };
        },
        beginComputePass(desc) {
          calls.beginComputePass.push(desc || null);
          return {
            kind: 'computePass',
            handle: nextHandle++,
            setPipeline(p) {
              calls.passOps.push({ pass: 'compute', op: 'setPipeline', args: [p] });
            },
            setBindGroup(...args) {
              calls.passOps.push({ pass: 'compute', op: 'setBindGroup', args });
            },
            dispatchWorkgroups(...args) {
              calls.passOps.push({ pass: 'compute', op: 'dispatchWorkgroups', args });
            },
            end() {
              calls.passOps.push({ pass: 'compute', op: 'end', args: [] });
            },
          };
        },
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToBuffer() {},
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
      return enc;
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {
        calls.submit += 1;
      },
    },
  };

  const ctx = {
    canvas: { width: 1280, height: 720 },
    getCurrentTexture() {
      calls.getCurrentTexture += 1;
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

test('bind_group_v2_fastpath: zero-BigInt u64 offset & size readers match getBigUint64 exactly', () => {
  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);

  const offsetCases = [
    0n,
    256n,
    0xffffffffn,
    0x100000000n,
    0x12345_6789abcdfn,
    BigInt(Number.MAX_SAFE_INTEGER),
  ];
  for (const v of offsetCases) {
    dv.setBigUint64(0, v, true);
    assert.equal(fastpath.readU64Offset(dv, 0), Number(v));
  }

  const sizeCases = [
    [0n, 0],
    [1024n, 1024],
    [0xffffffffn, 0xffffffff],
    [0x100000000n, 0x100000000],
    [BigInt(Number.MAX_SAFE_INTEGER - 1), Number.MAX_SAFE_INTEGER - 1],
    [BigInt(Number.MAX_SAFE_INTEGER), 0],
    [BigInt(Number.MAX_SAFE_INTEGER) + 1n, 0],
    [0xffffffffffffffffn, 0],
  ];
  for (const [raw, expected] of sizeCases) {
    dv.setBigUint64(8, raw, true);
    assert.equal(fastpath.readU64SizeClamped(dv, 8), expected);
  }
});

test('bind_group_v2_fastpath: packed texture-view key + flat per-texture view list promotes cleanly', () => {
  const k1 = fastpath.packTextureViewKey('rgba8unorm', '2d', 'all', 0, 1, 0, 1);
  const k2 = fastpath.packTextureViewKey('rgba8unorm', '2d', 'all', 1, 1, 0, 1);
  const k3 = fastpath.packTextureViewKey('rgba8unorm-srgb', '2d-array', 'all', 0, 4, 2, 6);
  const kOob = fastpath.packTextureViewKey('rgba8unorm', '2d', 'all', 32, 1, 0, 1);
  assert.ok(k1 >= 0 && Number.isSafeInteger(k1));
  assert.ok(k2 >= 0 && k2 !== k1);
  assert.ok(k3 >= 0 && k3 !== k1 && k3 !== k2);
  assert.equal(kOob, -1);

  const rec = fastpath.createTextureViewCacheRecord(null);
  const views = [];
  for (let i = 0; i < 8; i += 1) {
    const key = fastpath.packTextureViewKey('rgba8unorm', '2d', 'all', i, 1, 0, 1);
    const v = { id: i, destroyed: false };
    views.push({ key, v });
    fastpath.storeTextureViewRecord(rec, key, '', v, 12);
  }
  assert.equal(rec.overflow, null, 'up to 8 views must stay in flat list without allocating a Map');
  assert.equal(rec.flatLen, 8);
  assert.equal(fastpath.lookupTextureViewRecord(rec, views[3].key, ''), views[3].v);

  // Destroyed view is swap-removed from flat list cleanly.
  views[3].v.destroyed = true;
  assert.equal(fastpath.lookupTextureViewRecord(rec, views[3].key, ''), null);
  assert.equal(rec.flatLen, 7);

  // Adding 2 more distinct views exceeds 8 -> promotes cleanly to overflow Map.
  const k8 = fastpath.packTextureViewKey('rgba8unorm', '2d', 'all', 8, 1, 0, 1);
  const k9 = fastpath.packTextureViewKey('rgba8unorm', '2d', 'all', 9, 1, 0, 1);
  const v8 = { id: 8, destroyed: false };
  const v9 = { id: 9, destroyed: false };
  fastpath.storeTextureViewRecord(rec, k8, '', v8, 12);
  assert.equal(rec.overflow, null);
  fastpath.storeTextureViewRecord(rec, k9, '', v9, 12);
  assert.ok(rec.overflow instanceof Map, '9th live view promotes to overflow Map');
  assert.equal(rec.flatKeys, null);
  assert.equal(fastpath.lookupTextureViewRecord(rec, k9, ''), v9);
  assert.equal(fastpath.lookupTextureViewRecord(rec, views[0].key, ''), views[0].v);
});

test('bind_group_v2_fastpath: BindGroupEntryPool recycles on real devices and detaches on retaining mocks', () => {
  const pool = new fastpath.BindGroupEntryPool(2);
  const b1 = pool.acquire(3);
  assert.equal(b1.entries.length, 3);
  b1.entries[0].binding = 0;
  b1.entries[0].resource = { id: 'buf' };

  // Non-retaining (real WebGPU-like) bind group allows recycling.
  assert.equal(pool.release(b1, { kind: 'GPUBindGroup' }), true);
  assert.equal(b1.entries[0].resource, null);
  const b2 = pool.acquire(3);
  assert.strictEqual(b2, b1, 'pooled batch must be reused');

  // Retaining mock bind group (bg.desc.entries === batch.entries) must detach without aliasing.
  const retainingBg = { kind: 'GPUBindGroup', desc: { entries: b2.entries } };
  assert.equal(pool.release(b2, retainingBg), false);
  const b3 = pool.acquire(3);
  assert.notStrictEqual(b3, b2);
});

test('bind_group_v2_fastpath: RemapFastIndex 2-level integer map syncs with cache, eviction, and invalidation', () => {
  const idx = new fastpath.RemapFastIndex();
  const bgA = { id: 'bgA' };
  const bgB = { id: 'bgB' };
  idx.set(false, 100, 400, bgA, 'r:100:400');
  idx.set(true, 100, 400, bgB, 'c:100:400');

  assert.equal(idx.get(false, 100, 400).value, bgA);
  assert.equal(idx.get(true, 100, 400).value, bgB);
  assert.equal(idx.deleteByCacheKey('r:100:400@0=256'), false);
  assert.equal(idx.deleteByCacheKey('r:100:400'), true);
  assert.equal(idx.get(false, 100, 400), undefined);
  assert.equal(idx.get(true, 100, 400).value, bgB);
  idx.deletePipeline(true, 100);
  assert.equal(idx.get(true, 100, 400), undefined);
});

test('bind_group_v2_fastpath: getCachedDeviceBufferLimits refreshes on device/generation/limits change', () => {
  const dev1 = { limits: { minUniformBufferOffsetAlignment: 256, minStorageBufferOffsetAlignment: 128 } };
  const dev2 = { limits: { minUniformBufferOffsetAlignment: 512, minStorageBufferOffsetAlignment: 64 } };
  const handler = { device: dev1, _cachedDeviceGeneration: 0 };

  const lim1 = fastpath.getCachedDeviceBufferLimits(handler);
  assert.equal(lim1.minUniformAlign, 256);
  assert.equal(lim1.minStorageAlign, 128);
  assert.strictEqual(fastpath.getCachedDeviceBufferLimits(handler), lim1);

  handler.device = dev2;
  handler._cachedDeviceGeneration = 1;
  const lim2 = fastpath.getCachedDeviceBufferLimits(handler);
  assert.equal(lim2.minUniformAlign, 512);
  assert.equal(lim2.minStorageAlign, 64);

  dev2.limits = { minUniformBufferOffsetAlignment: 1024, minStorageBufferOffsetAlignment: 32 };
  const lim3 = fastpath.getCachedDeviceBufferLimits(handler);
  assert.equal(lim3.minUniformAlign, 1024);
  assert.equal(lim3.minStorageAlign, 32);
});

test('bind_group_packet_codec: storage dummies key by (format, viewDimension, slotOrdinal) and destroy on eviction & reset', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx);
  const handler = rs.installRenderStatePackets(processor);

  const storageEntry = {
    binding: 0,
    storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' },
  };
  const bufEntry = { buffer: { type: 'uniform', minBindingSize: 256 } };

  // 20 different layouts sharing slot ordinal 0 must create ONLY 1 dummy storage texture!
  const v0 = handler._dummyResource(storageEntry, '100:0');
  for (let lid = 101; lid < 120; lid += 1) {
    assert.strictEqual(handler._dummyResource(storageEntry, `${lid}:0`), v0);
  }
  assert.equal(gpu.calls.createTexture.length, 1);

  // Distinct slot ordinal 1 gets a distinct dummy texture so 2 null UAVs in one pass never alias!
  const v1 = handler._dummyResource(storageEntry, 1);
  assert.notStrictEqual(v1, v0);
  assert.equal(gpu.calls.createTexture.length, 2);

  // Buffer dummy + LRU eviction explicitly destroys evicted textures/buffers.
  handler._maxDummies = 3;
  handler._dummyResource(bufEntry);
  assert.equal(handler.dummies.size, 3);
  const evictedTex = gpu.calls.createTexture[0].result;
  assert.equal(evictedTex.destroyed, false);
  // Adding a 4th dummy evicts the oldest (slot 0 storage texture) and destroys it!
  handler._dummyResource(storageEntry, 2);
  assert.equal(handler.dummies.size, 3);
  assert.equal(evictedTex.destroyed, true, 'evicted dummy GPUTexture must be destroyed');

  // reset() explicitly destroys every remaining dummy texture and buffer!
  const tex1 = gpu.calls.createTexture[1].result;
  const tex2 = gpu.calls.createTexture[2].result;
  const dummyBuf = gpu.calls.createBuffer[0].result;
  handler.reset();
  assert.equal(handler.dummies.size, 0);
  assert.equal(tex1.destroyed, true);
  assert.equal(tex2.destroyed, true);
  assert.equal(dummyBuf.destroyed, true);
});

test('render_pass_packet_codec: monomorphic decodeTextureViewDesc keeps fixed shape with zero delete', () => {
  const mono = passCodec.createMonomorphicTextureViewDesc();
  assert.equal(passCodec.isMonomorphicTextureViewDesc(mono), true);
  const initialKeys = Object.keys(mono);
  assert.equal(initialKeys.length, 7);

  const buf = new ArrayBuffer(16);
  const dv = new DataView(buf);
  dv.setUint8(0, formatCodeOf('rgba8unorm'));
  dv.setUint8(1, 2); // 2d
  dv.setUint8(2, 1); // all
  dv.setUint16(4, 1, true);
  dv.setUint16(6, 2, true);
  dv.setUint32(8, 0, true);
  dv.setUint32(12, 1, true);

  assert.strictEqual(passCodec.decodeTextureViewDesc(dv, 0, mono), mono);
  assert.equal(mono.format, 'rgba8unorm');
  assert.equal(mono.dimension, '2d');
  assert.equal(mono.baseMipLevel, 1);
  assert.equal(mono.mipLevelCount, 2);
  assert.equal(mono.baseArrayLayer, undefined);
  assert.equal(mono.arrayLayerCount, 1);
  assert.deepEqual(Object.keys(mono), initialKeys);

  // All-zero clears every field to undefined without deleting keys.
  new Uint8Array(buf).fill(0);
  assert.strictEqual(passCodec.decodeTextureViewDesc(dv, 0, mono), mono);
  assert.deepEqual(Object.keys(mono), initialKeys);
  for (const k of initialKeys) {
    assert.equal(mono[k], undefined);
  }
});

test('BindGroupV2DedupCache deduplicates identical CreateBindGroup2 packets and invalidates on destroy/reset', () => {
  const gpu = createMockWebGpu({ retainBindGroupDesc: false });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx);
  const handler = rs.installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      bufferPacket(10, 0x0040 | 0x0008, 256),
      createTexture2Packet({ id: 20, width: 32, height: 32, mips: 4, usage: 0x04 }),
      createSampler2Packet(30),
      bindGroupLayoutPacket(40, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 2, subtype: 0, dimension: 2 },
        { binding: 2, type: 1, subtype: 0 },
      ]),
      bindGroup2Packet(50, 40, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 20, view: { dimension: 2, baseMip: 1, mipCount: 2 } },
        { binding: 2, type: 2, id: 30 },
      ]),
      bindGroup2Packet(51, 40, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 20, view: { dimension: 2, baseMip: 1, mipCount: 2 } },
        { binding: 2, type: 2, id: 30 },
      ])
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(gpu.calls.createBindGroup.length, 1, 'identical CreateBindGroup2 must dedup');
  assert.strictEqual(processor.bindGroups.get(50), processor.bindGroups.get(51));
  assert.equal(handler._v2BindGroupDedupCache.hits, 1);

  // Verify _bindGroupMeta was populated directly without second packet walk.
  const meta51 = processor._bindGroupMeta.get(51);
  assert.equal(meta51.hasCbv, true);
  assert.equal(meta51.hasTexture, true);
  assert.equal(meta51.hasSampler, true);

  // Verify interned viewDesc did not alias the reusable monomorphic scratch.
  const desc50 = handler.bindGroupDescriptors.get(50);
  assert.equal(desc50.resources[1].viewDesc.baseMipLevel, 1);
  assert.equal(desc50.resources[1].viewDesc.mipLevelCount, 2);
  assert.equal(passCodec.isMonomorphicTextureViewDesc(desc50.resources[1].viewDesc), false);

  // Destroying texture 20 invalidates dedup cache entries referencing it.
  handler.destroyResource(20);
  assert.equal(handler._v2BindGroupDedupCache.size, 0);
});

test('render_state_packets: elideRemappedBindGroups default-on, compute pass SetBindGroup2 elision, and layout-change reset', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx);
  const handler = rs.installRenderStatePackets(processor);
  assert.equal(handler.elideRemappedBindGroups, true, 'elideRemappedBindGroups must default to true');

  const csCode = `
    @group(0) @binding(0) var<storage, read_write> outBuf: array<u32>;
    @compute @workgroup_size(1) fn cs_main() { outBuf[0] = 1u; }
  `;
  processor.executeCommandBuffer(
    concat(
      shaderPacket(1, 2, csCode),
      bufferPacket(10, 0x0080 | 0x0008, 256),
      bindGroupLayoutPacket(20, [{ binding: 0, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 }]),
      bindGroupLayoutPacket(21, [{ binding: 0, visibility: 4, type: 0, subtype: 1, minBindingSize: 32 }]),
      pipelineLayoutPacket(30, [20]),
      pipelineLayoutPacket(31, [21]),
      createComputePipeline2Packet(40, 1, 30),
      createComputePipeline2Packet(41, 1, 30), // same explicit layout 30
      createComputePipeline2Packet(42, 1, 31), // different explicit layout 31
      bindGroup2Packet(50, 20, [{ binding: 0, type: 0, id: 10, offset: 0, size: 256 }]),
      u32Packet(OPCODES.BEGIN_FRAME, []),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [40]),
      setBindGroup2Packet(0, 50),
      setBindGroup2Packet(0, 50), // redundant in compute pass -> elided!
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [41]), // same layout 30 -> still elided!
      setBindGroup2Packet(0, 50),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [42]), // different layout 31 -> reset pass bind groups!
      setBindGroup2Packet(0, 50), // MUST re-bind after pipeline layout change!
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.PRESENT, [])
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);
  const computeSetBgs = gpu.calls.passOps.filter((o) => o.pass === 'compute' && o.op === 'setBindGroup');
  assert.equal(computeSetBgs.length, 2, 'elides duplicate + same-layout, re-binds on layout change');
  assert.equal(handler.getTelemetry().elidedBindGroupSets, 2);
});

test('render_state_packets & wgpu_pass_dispatch: scratch pass descriptor reuse & timestampWrites without spread', () => {
  const gpu = createMockWebGpu({ noRetainPassDescriptor: true });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx);
  let tsCounter = 0;
  processor.passTimer = {
    supported: true,
    getPassTimestampWrites(label) {
      tsCounter += 1;
      return { querySet: { id: tsCounter }, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1, label };
    },
    resolveFrame() {
      return true;
    },
  };
  const handler = rs.installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      createTexture2Packet({ id: 10, width: 128, height: 128, usage: 0x10 }),
      createTexture2Packet({ id: 11, width: 128, height: 128, format: formatCodeOf('depth24plus'), usage: 0x10 }),
      u32Packet(OPCODES.BEGIN_FRAME, []),
      beginRenderPassPacket({
        colors: [{ textureId: 10, loadOp: 2, storeOp: 1, clearValue: [0.25, 0, 0, 1] }],
        depthStencil: { textureId: 11, depthLoadOp: 2, depthStoreOp: 1, depthClearValue: 1.0 },
      }),
      packet(V2_OPCODES.END_RENDER_PASS, new Uint8Array(0)),
      beginRenderPassPacket({
        colors: [{ textureId: 10, loadOp: 1, storeOp: 1 }],
      }),
      packet(V2_OPCODES.END_RENDER_PASS, new Uint8Array(0)),
      u32Packet(OPCODES.PRESENT, [])
    )
  );

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(gpu.calls.beginRenderPass.length, 2);
  const [p0, p1] = gpu.calls.beginRenderPass;
  assert.strictEqual(p0.descRef, p1.descRef, 'scratch render pass descriptor must be reused');
  assert.strictEqual(p0.colorAttachmentsRef, p1.colorAttachmentsRef);
  assert.strictEqual(p0.color0Ref, p1.color0Ref);
  assert.equal(p0.clearR, 0.25);
  assert.equal(p1.clearValueRef, undefined, 'loadOp: load must clear scratch clearValue');
  assert.equal(p1.depthRef, undefined, 'second pass without depth must clear depthStencilAttachment');
  assert.ok(p0.timestampWrites && p1.timestampWrites);
  assert.equal(
    handler._scratchRpDescriptor.timestampWrites,
    undefined,
    'timestampWrites must be cleared after beginRenderPass on scratch descriptor'
  );
});

test('wgpu_pass_dispatch: readbackOnly flush skips acquirePresentTarget when no swapchain command precedes readback', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx);
  processor.attachGuestMemory(new SharedArrayBuffer(4096));
  const handler = rs.installRenderStatePackets(processor);

  const readbackPayload = new Uint8Array(40);
  const rdv = new DataView(readbackPayload.buffer);
  rdv.setUint32(0, 1, true); // seq
  rdv.setUint32(4, 10, true); // bufferId
  rdv.setBigUint64(8, 0n, true); // srcOffset
  rdv.setBigUint64(16, 16n, true); // size
  rdv.setBigUint64(24, 64n, true); // dstAddr
  rdv.setBigUint64(32, 32n, true); // doneAddr

  // Pure buffer + readback (no swapchain render pass): must NOT call ctx.getCurrentTexture()!
  processor.executeCommandBuffer(
    concat(
      bufferPacket(10, 0x0080 | 0x0004 | 0x0008, 256),
      packet(OPCODES.READBACK_BUFFER, readbackPayload)
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(gpu.calls.submit, 1, 'readback flush submitted');
  assert.equal(gpu.calls.getCurrentTexture, 0, 'non-swapchain readback flush must skip getCurrentTexture()');

  // Swapchain draw preceding readback MUST acquire swapchain texture.
  processor.executeCommandBuffer(
    concat(
      beginRenderPassPacket({ colors: [{ textureId: SWAPCHAIN_TEXTURE_ID, loadOp: 2, storeOp: 1 }] }),
      packet(V2_OPCODES.END_RENDER_PASS, new Uint8Array(0)),
      packet(OPCODES.READBACK_BUFFER, readbackPayload)
    )
  );
  assert.equal(gpu.calls.getCurrentTexture, 1, 'swapchain pass before readback must acquire present target');
});

test('bind_group_v2_fastpath: classic Web Worker importScripts double-load with zero lexical leaks', () => {
  const vmCtx = vm.createContext({ console });
  vmCtx.self = vmCtx;
  const fullPath = path.resolve(WORKERS_DIR, './bind_group_v2_fastpath.js');
  const source = readFileSync(fullPath, 'utf8');

  assert.doesNotThrow(() => {
    vm.runInContext(source, vmCtx, { filename: fullPath });
    vm.runInContext(source, vmCtx, { filename: fullPath });
  });
  assert.ok(vmCtx.PlayGta6BindGroupV2Fastpath);
  assert.equal(typeof vmCtx.PlayGta6BindGroupV2Fastpath.readU64Offset, 'function');
  assert.equal(typeof vmCtx.PlayGta6BindGroupV2Fastpath.packTextureViewKey, 'function');
  assert.equal(typeof vmCtx.PlayGta6BindGroupV2Fastpath.RemapFastIndex, 'function');
  assert.equal(typeof vmCtx.PlayGta6BindGroupV2Fastpath.BindGroupV2DedupCache, 'function');

  // Zero leaked top-level lexical declarations.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const readU64Offset = 1;
      const packTextureViewKey = 2;
      const RemapFastIndex = 3;
      const BindGroupV2DedupCache = 4;
      `,
      vmCtx
    );
  });
});
