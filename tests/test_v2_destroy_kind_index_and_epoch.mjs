// Dedicated unit & integration tests for PR O1 (#2419):
//   1. ResourceKindIndex marking for all ABI v2 resource creations
//      (CreateBindGroup2, CreateBindGroupLayout, CreatePipelineLayout,
//      CreateRenderPipeline2, CreateComputePipeline2, CreateSampler2, CreateTexture2)
//      + deferred compute2 pending ranged pipeline kind tracking.
//   2. Kind-masked O(1) DestroyResource routing in v2_resource_destroy_router.js +
//      wgpu_resource_ops.js + render_state_packets.js (zero unrelated Map probes,
//      full fallback for direct/untracked callers, handle-reuse bitmask union).
//   3. Zero _resourceMutationEpoch thrashing on GPUBindGroup / Pipeline / PipelineLayout /
//      ShaderModule destroys, while preserving 100% sound epoch bumps and cache
//      invalidation on Buffer / Texture / Sampler / BindGroupLayout / unknown destroys.
//   4. Classic Web Worker VM (double importScripts, zero ES syntax, zero leaks) + Node CJS.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKERS_DIR = path.resolve(__dirname, '..', 'web', 'workers');
const require = createRequire(import.meta.url);

const kindMod = require('../web/workers/resource_kind_index.js');
const routerMod = require('../web/workers/v2_resource_destroy_router.js');
const rsMod = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');

const { V2_OPCODES, TEXTURE_FORMAT_NAMES } = rsMod;
const {
  KIND_BUFFER,
  KIND_TEXTURE,
  KIND_SAMPLER,
  KIND_BIND_GROUP,
  KIND_BIND_GROUP_LAYOUT,
  KIND_RENDER_PIPELINE,
  KIND_SHADER_MODULE,
  KIND_VIEW,
  KIND_ANY_TEXTURE,
  KIND_COMPUTE_PIPELINE,
  KIND_PIPELINE_LAYOUT,
  KIND_PENDING_RANGED_PIPELINE,
  KIND_ALL,
} = kindMod;

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `unknown texture format ${name}`);
  return idx;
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

function destroyPacket(id) {
  const buf = new Uint8Array(4);
  new DataView(buf.buffer).setUint32(0, id >>> 0, true);
  return packet(OPCODES.DESTROY_RESOURCE, buf);
}

function createBufferPacket(id, usage = 0x0040 | 0x0008, size = 256) {
  const buf = new Uint8Array(16);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, usage, true);
  dv.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, buf);
}

function createShaderPacket(id, stage, wgsl) {
  const code = new TextEncoder().encode(wgsl);
  const buf = new Uint8Array(16 + code.byteLength);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, stage, true);
  dv.setUint32(8, code.byteLength, true);
  buf.set(code, 16);
  return packet(OPCODES.CREATE_SHADER_MODULE, buf);
}

function createTexture2Packet(id, { width = 32, height = 32, usage = 0x04 | 0x10, format = 'rgba8unorm' } = {}) {
  const buf = new Uint8Array(40);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, width, true);
  dv.setUint32(8, height, true);
  dv.setUint32(12, 1, true);
  dv.setUint32(16, 1, true);
  dv.setUint32(20, 1, true);
  dv.setUint32(24, usage, true);
  dv.setUint8(28, 1); // 2d
  dv.setUint8(29, formatCodeOf(format));
  dv.setUint8(30, 0);
  return packet(V2_OPCODES.CREATE_TEXTURE2, buf);
}

function createSampler2Packet(id) {
  const buf = new Uint8Array(24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint8(7, 1);
  dv.setUint8(8, 1);
  dv.setUint8(9, 1);
  dv.setUint16(12, 1, true);
  dv.setFloat32(20, 32, true);
  return packet(V2_OPCODES.CREATE_SAMPLER2, buf);
}

function bindGroupLayoutPacket(id, entries) {
  const buf = new Uint8Array(24 + entries.length * 24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
  dv.setUint32(8, 0, true);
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

function pipelineLayoutPacket(id, groupLayoutIds = []) {
  const buf = new Uint8Array(24 + groupLayoutIds.length * 4);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, groupLayoutIds.length, true);
  dv.setUint32(8, 0, true);
  dv.setBigUint64(16, 0n, true);
  groupLayoutIds.forEach((bglId, i) => dv.setUint32(24 + i * 4, bglId, true));
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, buf);
}

function createRenderPipeline2Packet(id, vsId, fsId, layoutId = 0) {
  const buf = new Uint8Array(16 + 376);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, vsId, true);
  dv.setUint32(8, fsId, true);
  dv.setUint32(12, layoutId, true);
  // Render pipeline key at offset 16: topology=3 (triangle-list), colorTargetCount=1, format=rgba8unorm
  const kb = 16;
  dv.setUint8(kb + 0, 3); // triangle-list
  dv.setUint8(kb + 4, 1); // sampleCount=1
  dv.setUint8(kb + 5, 1); // colorTargetCount=1
  dv.setUint8(kb + 8, formatCodeOf('rgba8unorm'));
  dv.setUint8(kb + 9, 0x0f); // writeMask all
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, buf);
}

function createComputePipeline2Packet(id, csId, layoutId = 0) {
  const buf = new Uint8Array(32);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, csId, true);
  dv.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, buf);
}

function bindGroup2Packet(id, layoutId, entries) {
  const buf = new Uint8Array(16 + entries.length * 48);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, layoutId, true);
  dv.setUint32(8, entries.length, true);
  dv.setUint32(12, 0, true);
  entries.forEach((e, i) => {
    const o = 16 + i * 48;
    dv.setUint32(o, e.binding, true);
    dv.setUint32(o + 4, e.type, true);
    dv.setUint32(o + 8, e.id || 0, true);
    dv.setBigUint64(o + 16, BigInt(e.offset || 0), true);
    dv.setBigUint64(o + 24, BigInt(e.size || 0), true);
  });
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, buf);
}

function setBindGroup2Packet(index, id) {
  const buf = new Uint8Array(16);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, index, true);
  dv.setUint32(4, id, true);
  dv.setUint32(8, 0, true);
  return packet(V2_OPCODES.SET_BIND_GROUP2, buf);
}

function createMockGpu() {
  let nextHandle = 1;
  const createdBindGroups = [];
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
        destroy() { b.destroyed = true; },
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
          return { kind: 'GPUTextureView', handle: nextHandle++, texture: t, viewDesc, destroyed: false };
        },
        destroy() { t.destroyed = true; },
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
    createRenderPipeline(desc) {
      const bgl = { kind: 'GPUBindGroupLayout', handle: nextHandle++, destroyed: false };
      return { kind: 'GPURenderPipeline', handle: nextHandle++, desc, getBindGroupLayout: () => bgl };
    },
    createComputePipeline(desc) {
      const bgl = { kind: 'GPUBindGroupLayout', handle: nextHandle++, destroyed: false };
      return { kind: 'GPUComputePipeline', handle: nextHandle++, desc, getBindGroupLayout: () => bgl };
    },
    createBindGroup(desc) {
      const bg = {
        kind: 'GPUBindGroup',
        handle: nextHandle++,
        layout: desc.layout,
        entries: desc.entries.slice(),
        destroyed: false,
      };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return {
        beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }),
        beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = {
    canvas: { width: 1280, height: 720 },
    getCurrentTexture: () => ({
      width: 1280,
      height: 720,
      format: 'rgba8unorm',
      createView: () => ({ kind: 'swapchainView', handle: nextHandle++ }),
    }),
  };
  return { device, ctx, createdBindGroups };
}

function spyMethod(obj, methodName, hits, label) {
  const orig = obj[methodName].bind(obj);
  obj[methodName] = (...args) => {
    hits.push(label);
    return orig(...args);
  };
  return () => {
    obj[methodName] = orig;
  };
}

const VS_WGSL = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
const FS_WGSL = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
const CS_WGSL = '@compute @workgroup_size(1) fn cs_main() {}';

// =============================================================================
// 1. All 7 ABI v2 Resource Creation Sites Mark ResourceKindIndex
// =============================================================================

test('All ABI v2 resource creators mark ResourceKindIndex accurately (including compute2 pending ranged pipelines)', () => {
  const gpu = createMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableResourceReplay: false,
    enableShaderFallback: false,
  });
  const handler = rsMod.installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      createBufferPacket(10, 0x0040 | 0x0008, 256),
      createTexture2Packet(20),
      createSampler2Packet(30),
      createShaderPacket(1, 0, VS_WGSL),
      createShaderPacket(2, 1, FS_WGSL),
      createShaderPacket(3, 2, CS_WGSL),
      bindGroupLayoutPacket(40, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 2, subtype: 0, dimension: 2 },
        { binding: 2, type: 1, subtype: 0 },
      ]),
      pipelineLayoutPacket(41, [40]),
      createRenderPipeline2Packet(50, 1, 2, 41),
      createComputePipeline2Packet(51, 3, 41),
      bindGroup2Packet(60, 40, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 20 },
        { binding: 2, type: 2, id: 30 },
      ])
    )
  );

  assert.equal(handler.stats.errors, 0, handler.lastError || '');
  const idx = processor._resourceKindIndex;
  assert.ok(idx, 'processor._resourceKindIndex must be created automatically');
  assert.equal(idx.get(10), KIND_BUFFER);
  assert.equal(idx.get(20), KIND_ANY_TEXTURE);
  assert.equal(idx.get(30), KIND_SAMPLER);
  assert.equal(idx.get(1), KIND_SHADER_MODULE);
  assert.equal(idx.get(40), KIND_BIND_GROUP_LAYOUT);
  assert.equal(idx.get(41), KIND_PIPELINE_LAYOUT);
  assert.equal(idx.get(50), KIND_RENDER_PIPELINE);
  assert.equal(idx.get(51), KIND_COMPUTE_PIPELINE);
  assert.equal(idx.get(60), KIND_BIND_GROUP);

  // Verify deferred compute2 pending ranged pipeline marks KIND_COMPUTE_PIPELINE (not KIND_RENDER_PIPELINE).
  processor._inFlightRangedShaders.set(3, { promise: Promise.resolve() });
  const cp2Pkt = createComputePipeline2Packet(52, 3, 41);
  const cp2View = new DataView(cp2Pkt.buffer, 8, cp2Pkt.byteLength - 8);
  const res = processor._registerPendingRangedPipeline(52, 'compute2', OPCODES.CREATE_COMPUTE_PIPELINE2, [3], cp2View, 0, cp2View.byteLength);
  assert.equal(res.pending, true);
  assert.equal(idx.get(52), KIND_COMPUTE_PIPELINE | KIND_PENDING_RANGED_PIPELINE);
});

// =============================================================================
// 2. Kind-Masked DestroyResource Skips All Unrelated Maps on Handler & Processor
// =============================================================================

test('DestroyResource(v2 BindGroup) skips ALL unrelated handler & processor maps and leaves zero leaks', () => {
  const gpu = createMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableResourceReplay: false,
    enableShaderFallback: false,
  });
  const handler = rsMod.installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      createBufferPacket(10, 0x0040 | 0x0008, 256),
      createTexture2Packet(20),
      createSampler2Packet(30),
      bindGroupLayoutPacket(40, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 2, subtype: 0, dimension: 2 },
        { binding: 2, type: 1, subtype: 0 },
      ]),
      bindGroup2Packet(60, 40, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 20 },
        { binding: 2, type: 2, id: 30 },
      ])
    )
  );
  assert.equal(processor.bindGroups.has(60), true);
  assert.equal(handler.bindGroupDescriptors.has(60), true);
  assert.equal(processor._resourceKindIndex.get(60), KIND_BIND_GROUP);

  // Instrument EVERY unrelated map & invalidation helper on both handler and processor.
  const touched = [];
  const restores = [
    spyMethod(handler.bindGroupLayouts, 'delete', touched, 'rs.bindGroupLayouts.delete'),
    spyMethod(handler.pipelineLayouts, 'delete', touched, 'rs.pipelineLayouts.delete'),
    spyMethod(handler.pipelineLayoutMeta, 'delete', touched, 'rs.pipelineLayoutMeta.delete'),
    spyMethod(handler.computePipelineMeta, 'delete', touched, 'rs.computePipelineMeta.delete'),
    spyMethod(handler.renderPipelineAutoLayoutMeta, 'delete', touched, 'rs.renderPipelineAutoLayoutMeta.delete'),
    spyMethod(handler.pendingAsyncRenderPipelines, 'get', touched, 'rs.pendingAsyncRenderPipelines.get'),
    spyMethod(handler.pendingAsyncComputePipelines, 'get', touched, 'rs.pendingAsyncComputePipelines.get'),
    spyMethod(handler.samplerMeta, 'delete', touched, 'rs.samplerMeta.delete'),
    spyMethod(handler.textureMeta, 'has', touched, 'rs.textureMeta.has'),
    spyMethod(handler.textureMeta, 'delete', touched, 'rs.textureMeta.delete'),
    spyMethod(handler.textureViews, 'has', touched, 'rs.textureViews.has'),
    spyMethod(handler.textureViews, 'delete', touched, 'rs.textureViews.delete'),
    spyMethod(handler._textureViewOwners, 'has', touched, 'rs._textureViewOwners.has'),
    spyMethod(handler._textureViewOwners, 'get', touched, 'rs._textureViewOwners.get'),
    spyMethod(handler._textureGenerations, 'has', touched, 'rs._textureGenerations.has'),
    spyMethod(handler, '_invalidateRemappedBindGroupsForPipeline', touched, 'rs._invalidateRemappedBindGroupsForPipeline'),
    spyMethod(handler, 'invalidatePaddedBuffersForSource', touched, 'rs.invalidatePaddedBuffersForSource'),
    spyMethod(handler, '_invalidatePresentXCacheForResource', touched, 'rs._invalidatePresentXCacheForResource'),
    spyMethod(handler._v2BindGroupDedupCache, 'invalidateResource', touched, 'rs._v2BindGroupDedupCache.invalidateResource'),
    spyMethod(processor.buffers, 'get', touched, 'proc.buffers.get'),
    spyMethod(processor.textures, 'get', touched, 'proc.textures.get'),
    spyMethod(processor.textureViews, 'get', touched, 'proc.textureViews.get'),
    spyMethod(processor.samplers, 'get', touched, 'proc.samplers.get'),
    spyMethod(processor.pipelines, 'get', touched, 'proc.pipelines.get'),
    spyMethod(processor.computePipelines, 'get', touched, 'proc.computePipelines.get'),
    spyMethod(processor.shaderModules, 'get', touched, 'proc.shaderModules.get'),
    spyMethod(processor._v2BindGroupLayouts, 'delete', touched, 'proc._v2BindGroupLayouts.delete'),
    spyMethod(processor._v2PipelineLayouts, 'delete', touched, 'proc._v2PipelineLayouts.delete'),
  ];

  processor.executeCommandBuffer(destroyPacket(60));
  for (const r of restores) r();

  assert.deepEqual(touched, [], 'tracked v2 BindGroup destroy must not probe any unrelated map or helper');
  assert.equal(processor.bindGroups.has(60), false);
  assert.equal(processor._bindGroupMeta.has(60), false);
  assert.equal(handler.bindGroupDescriptors.has(60), false);
  assert.equal(processor._resourceKindIndex.get(60), 0);
});

// =============================================================================
// 3. Zero Epoch-Thrashing on BindGroup / Pipeline / Layout / Shader Destroys
//    + 100% Sound Epoch Bumps & Rebuilds on Buffer / Texture / Sampler / BGL / Unknown
// =============================================================================

test('BindGroup / Pipeline / PipelineLayout / Shader destroys do NOT thrash _resourceMutationEpoch; backing resource destroys DO', () => {
  const gpu = createMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableResourceReplay: false,
    enableShaderFallback: false,
  });
  const handler = rsMod.installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      createBufferPacket(10, 0x0040 | 0x0008, 256),
      createTexture2Packet(20),
      createSampler2Packet(30),
      createShaderPacket(1, 0, VS_WGSL),
      createShaderPacket(2, 1, FS_WGSL),
      createShaderPacket(3, 2, CS_WGSL),
      bindGroupLayoutPacket(40, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 2, subtype: 0, dimension: 2 },
        { binding: 2, type: 1, subtype: 0 },
      ]),
      pipelineLayoutPacket(41, [40]),
      createRenderPipeline2Packet(50, 1, 2, 41),
      createComputePipeline2Packet(51, 3, 41),
      // Persistent bind group 60 (must remain O(1) verified across transient destroys!)
      bindGroup2Packet(60, 40, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 20 },
        { binding: 2, type: 2, id: 30 },
      ]),
      // Transient bind group 61
      bindGroup2Packet(61, 40, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 20 },
        { binding: 2, type: 2, id: 30 },
      ])
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError || '');
  assert.equal(processor._resourceMutationEpochTracked, true);

  const steadyEpoch = processor._resourceMutationEpoch;
  assert.equal(handler.bindGroupDescriptors.get(60)._verifiedEpoch, steadyEpoch);

  // Destroy transient BindGroup 61, RenderPipeline 50, ComputePipeline 51, PipelineLayout 41, Shader 3!
  processor.executeCommandBuffer(
    concat(
      destroyPacket(61),
      destroyPacket(50),
      destroyPacket(51),
      destroyPacket(41),
      destroyPacket(3)
    )
  );

  assert.equal(
    processor._resourceMutationEpoch,
    steadyEpoch,
    'Destroying BindGroup / RenderPipeline / ComputePipeline / PipelineLayout / ShaderModule must NOT bump _resourceMutationEpoch'
  );
  assert.equal(processor.bindGroups.has(61), false);
  assert.equal(handler.bindGroupDescriptors.has(61), false);
  assert.equal(processor.pipelines.has(50), false);
  assert.equal(processor.computePipelines.has(51), false);
  assert.equal(handler.pipelineLayouts.has(41), false);
  assert.equal(processor._v2PipelineLayouts.has(41), false);
  assert.equal(processor.shaderModules.has(3), false);

  // Persistent BG 60 must STILL hit O(1) epoch fast-path with ZERO buffer/texture/sampler Map lookups!
  let bufGets = 0;
  let texGets = 0;
  let smpGets = 0;
  const origBufGet = processor.buffers.get.bind(processor.buffers);
  const origTexGet = processor.textures.get.bind(processor.textures);
  const origSmpGet = processor.samplers.get.bind(processor.samplers);
  processor.buffers.get = (k) => { bufGets += 1; return origBufGet(k); };
  processor.textures.get = (k) => { texGets += 1; return origTexGet(k); };
  processor.samplers.get = (k) => { smpGets += 1; return origSmpGet(k); };

  for (let i = 0; i < 25; i += 1) {
    processor.executeCommandBuffer(setBindGroup2Packet(0, 60));
  }
  assert.equal(bufGets, 0, 'SetBindGroup2 on persistent BG must stay O(1) after unrelated destroys');
  assert.equal(texGets, 0);
  assert.equal(smpGets, 0);

  processor.buffers.get = origBufGet;
  processor.textures.get = origTexGet;
  processor.samplers.get = origSmpGet;

  // Destroying Sampler 30 MUST bump epoch & trigger rebuild of BG 60 on next SetBindGroup2!
  const epochBeforeSmp = processor._resourceMutationEpoch;
  const bgsBeforeSmp = gpu.createdBindGroups.length;
  processor.executeCommandBuffer(destroyPacket(30));
  assert.ok(processor._resourceMutationEpoch > epochBeforeSmp, 'DestroyResource(Sampler2) must bump epoch');
  assert.equal(processor.samplers.has(30), false);
  assert.equal(handler.samplerMeta.has(30), false);
  processor.executeCommandBuffer(setBindGroup2Packet(0, 60));
  assert.ok(gpu.createdBindGroups.length > bgsBeforeSmp, 'BG 60 must rebuild after Sampler 30 destroy');

  // Destroying Texture 20 MUST bump epoch & trigger rebuild of BG 60!
  const epochBeforeTex = processor._resourceMutationEpoch;
  const bgsBeforeTex = gpu.createdBindGroups.length;
  processor.executeCommandBuffer(destroyPacket(20));
  assert.ok(processor._resourceMutationEpoch > epochBeforeTex, 'DestroyResource(Texture2) must bump epoch');
  assert.equal(processor.textures.has(20), false);
  assert.equal(handler.textureMeta.has(20), false);
  processor.executeCommandBuffer(setBindGroup2Packet(0, 60));
  assert.ok(gpu.createdBindGroups.length > bgsBeforeTex, 'BG 60 must rebuild after Texture 20 destroy');

  // Destroying Buffer 10 MUST bump epoch & trigger rebuild of BG 60!
  const epochBeforeBuf = processor._resourceMutationEpoch;
  const bgsBeforeBuf = gpu.createdBindGroups.length;
  processor.executeCommandBuffer(destroyPacket(10));
  assert.ok(processor._resourceMutationEpoch > epochBeforeBuf, 'DestroyResource(Buffer) must bump epoch');
  assert.equal(processor.buffers.has(10), false);
  processor.executeCommandBuffer(setBindGroup2Packet(0, 60));
  assert.ok(gpu.createdBindGroups.length > bgsBeforeBuf, 'BG 60 must rebuild after Buffer 10 destroy');

  // Destroying BindGroupLayout 40 MUST bump epoch & clean up both BGL maps!
  const epochBeforeBgl = processor._resourceMutationEpoch;
  processor.executeCommandBuffer(destroyPacket(40));
  assert.ok(processor._resourceMutationEpoch > epochBeforeBgl, 'DestroyResource(BindGroupLayout) must bump epoch');
  assert.equal(handler.bindGroupLayouts.has(40), false);
  assert.equal(processor._v2BindGroupLayouts.has(40), false);

  // Destroying an unknown/untracked ID MUST fall back to KIND_ALL and bump epoch!
  const epochBeforeUnknown = processor._resourceMutationEpoch;
  processor.executeCommandBuffer(destroyPacket(999999));
  assert.ok(processor._resourceMutationEpoch > epochBeforeUnknown, 'DestroyResource(unknown) must bump epoch');
});

// =============================================================================
// 4. Direct destroyResource(id) Fallback + Handle-ID Reuse Bitmask Union
// =============================================================================

test('Direct handler.destroyResource(id) defaults to KIND_ALL and handle-ID reuse cleans up all overlaid kinds', () => {
  const gpu = createMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableResourceReplay: false,
    enableShaderFallback: false,
  });
  const handler = rsMod.installRenderStatePackets(processor);

  // Direct handler.destroyResource(id) without kindMask cleans up everything cleanly.
  processor.executeCommandBuffer(
    concat(
      createBufferPacket(70, 0x0040 | 0x0008, 256),
      createTexture2Packet(71),
      createSampler2Packet(72),
      bindGroupLayoutPacket(73, [{ binding: 0, type: 0, subtype: 0, minBindingSize: 64 }]),
      pipelineLayoutPacket(74, [73]),
      bindGroup2Packet(75, 73, [{ binding: 0, type: 0, id: 70, offset: 0, size: 256 }])
    )
  );
  handler.destroyResource(71);
  assert.equal(handler.textureMeta.has(71), false);
  assert.equal(handler._textureViewOwners.has(71), false);
  handler.destroyResource(72);
  assert.equal(handler.samplerMeta.has(72), false);
  handler.destroyResource(73);
  assert.equal(handler.bindGroupLayouts.has(73), false);
  handler.destroyResource(74);
  assert.equal(handler.pipelineLayouts.has(74), false);
  handler.destroyResource(75);
  assert.equal(handler.bindGroupDescriptors.has(75), false);

  // Handle-ID reuse without intermediate destroy: ID 88 created as Buffer, then overlaid as BindGroup2!
  processor.executeCommandBuffer(
    concat(
      createBufferPacket(88, 0x0040 | 0x0008, 256),
      bindGroupLayoutPacket(89, [{ binding: 0, type: 0, subtype: 0, minBindingSize: 64 }]),
      bindGroup2Packet(88, 89, [{ binding: 0, type: 0, id: 88, offset: 0, size: 256 }])
    )
  );
  assert.equal(processor._resourceKindIndex.get(88), KIND_BUFFER | KIND_BIND_GROUP);
  const epochBefore = processor._resourceMutationEpoch;
  processor.executeCommandBuffer(destroyPacket(88));
  assert.equal(processor.buffers.has(88), false, 'reused ID buffer must be destroyed');
  assert.equal(processor.bindGroups.has(88), false, 'reused ID bind group must be destroyed');
  assert.equal(handler.bindGroupDescriptors.has(88), false);
  assert.ok(processor._resourceMutationEpoch > epochBefore, 'reused Buffer|BindGroup destroy must bump epoch');
});

// =============================================================================
// 5. 4,400 Transient v2 BindGroup Churn Stress Test (#2419 Chrome Profile)
// =============================================================================

test('#2419 stress: 4,400 transient v2 BindGroup creates/destroys produce 0 epoch bumps, 0 leaks, and O(1) persistent binds', () => {
  const gpu = createMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    enableResourceReplay: false,
    enableShaderFallback: false,
  });
  const handler = rsMod.installRenderStatePackets(processor);

  processor.executeCommandBuffer(
    concat(
      createBufferPacket(10, 0x0040 | 0x0008, 256),
      createTexture2Packet(20),
      createSampler2Packet(30),
      bindGroupLayoutPacket(40, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 2, subtype: 0, dimension: 2 },
        { binding: 2, type: 1, subtype: 0 },
      ])
    )
  );

  // Create 10 persistent bind groups (IDs 100..109)
  const persistentChunks = [];
  for (let i = 0; i < 10; i += 1) {
    persistentChunks.push(
      bindGroup2Packet(100 + i, 40, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 20 },
        { binding: 2, type: 2, id: 30 },
      ])
    );
  }
  processor.executeCommandBuffer(concat(...persistentChunks));

  const steadyEpoch = processor._resourceMutationEpoch;
  assert.equal(processor._resourceMutationEpochTracked, true);

  // Churn 4,400 transient bind groups (create + destroy)
  const CHURN_COUNT = 4400;
  const createPkt = bindGroup2Packet(0, 40, [
    { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
    { binding: 1, type: 1, id: 20 },
    { binding: 2, type: 2, id: 30 },
  ]);
  const createDv = new DataView(createPkt.buffer, 8);
  const destroyPkt = destroyPacket(0);
  const destroyDv = new DataView(destroyPkt.buffer, 8);

  for (let i = 0; i < CHURN_COUNT; i += 1) {
    const id = 1000 + i;
    createDv.setUint32(0, id, true);
    destroyDv.setUint32(0, id, true);
    processor.executeCommandBuffer(createPkt);
    processor.executeCommandBuffer(destroyPkt);
  }

  assert.equal(
    processor._resourceMutationEpoch,
    steadyEpoch,
    '4,400 transient v2 BindGroup destroys must produce 0 _resourceMutationEpoch bumps'
  );
  assert.equal(processor.bindGroups.size, 10, 'only the 10 persistent bind groups remain live');
  assert.equal(handler.bindGroupDescriptors.size, 10);

  // All 10 persistent bind groups still bind in O(1) with ZERO resource Map lookups!
  let resourceGets = 0;
  const origBufGet = processor.buffers.get.bind(processor.buffers);
  const origTexGet = processor.textures.get.bind(processor.textures);
  const origSmpGet = processor.samplers.get.bind(processor.samplers);
  processor.buffers.get = (k) => { resourceGets += 1; return origBufGet(k); };
  processor.textures.get = (k) => { resourceGets += 1; return origTexGet(k); };
  processor.samplers.get = (k) => { resourceGets += 1; return origSmpGet(k); };

  for (let i = 0; i < 10; i += 1) {
    processor.executeCommandBuffer(setBindGroup2Packet(0, 100 + i));
  }
  assert.equal(resourceGets, 0, 'all 10 persistent bind groups must stay O(1) verified');
});

// =============================================================================
// 6. Classic Web Worker VM Dual Compatibility + Line Budget Guard
// =============================================================================

test('v2_resource_destroy_router.js: <= 250 lines, zero ES syntax, double importScripts, zero lexical leaks, CJS parity', () => {
  const filePath = path.join(WORKERS_DIR, 'v2_resource_destroy_router.js');
  const src = fs.readFileSync(filePath, 'utf8');
  const lineCount = src.split(/\r?\n/).length;
  assert.ok(lineCount <= 250, `v2_resource_destroy_router.js must stay <= 250 lines (got ${lineCount})`);
  assert.equal(/^\s*(?:import|export)\b/m.test(src), false, 'must contain zero ES import/export syntax');

  const sandbox = {
    console,
    Object,
    Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Uint16Array,
    Number,
    Boolean,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(fs.readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };

  const keysBefore = new Set(Object.keys(ctx));
  assert.doesNotThrow(() => {
    ctx.importScripts('./v2_resource_destroy_router.js');
    ctx.importScripts('./v2_resource_destroy_router.js');
  });

  const addedKeys = Object.keys(ctx).filter((k) => !keysBefore.has(k));
  assert.deepEqual(addedKeys, ['PlayGta6V2ResourceDestroyRouter']);
  assert.equal(Object.isFrozen(ctx.PlayGta6V2ResourceDestroyRouter), true);
  assert.deepEqual(
    Object.keys(ctx.PlayGta6V2ResourceDestroyRouter).sort(),
    Object.keys(routerMod).sort()
  );

  // Unit-check router helper semantics directly inside classic worker VM.
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_BIND_GROUP, false), false);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_RENDER_PIPELINE, false), false);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_COMPUTE_PIPELINE, false), false);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_PIPELINE_LAYOUT, false), false);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_SHADER_MODULE, false), false);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_BUFFER, false), true);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_TEXTURE, false), true);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_VIEW, false), true);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_SAMPLER, false), true);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(KIND_BIND_GROUP_LAYOUT, false), true);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.shouldBumpEpochOnDestroy(0, true), true);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.normalizeDestroyKindMask(undefined), KIND_ALL);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.normalizeDestroyKindMask(0), KIND_ALL);
  assert.equal(ctx.PlayGta6V2ResourceDestroyRouter.normalizeDestroyKindMask(KIND_BIND_GROUP), KIND_BIND_GROUP);
});
