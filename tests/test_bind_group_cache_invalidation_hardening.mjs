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
const fastpathMod = require('../web/workers/bind_group_v2_fastpath.js');
const guardsMod = require('../web/workers/bind_group_layout_guards.js');
const codecMod = require('../web/workers/bind_group_packet_codec.js');
const resourceTableMod = require('../web/workers/resource_table.js');
const resourceTableLruMod = require('../web/workers/resource_table_lru.js');
const budgetMod = require('../web/workers/wgpu_bind_group_budget.js');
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

function createSampler2Packet(id, { filter = 1 } = {}) {
  const buf = new Uint8Array(24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint8(7, filter);
  dv.setUint8(8, filter);
  dv.setUint8(9, filter);
  dv.setUint16(12, 1, true);
  dv.setFloat32(16, 0, true);
  dv.setFloat32(20, 32, true);
  return packet(OPCODES.CREATE_SAMPLER2, buf);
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
  return packet(OPCODES.CREATE_BIND_GROUP_LAYOUT, buf);
}

function pipelineLayoutPacket(id, groupLayoutIds) {
  const buf = new Uint8Array(24 + groupLayoutIds.length * 4);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, groupLayoutIds.length, true);
  groupLayoutIds.forEach((gid, i) => dv.setUint32(24 + i * 4, gid, true));
  return packet(OPCODES.CREATE_PIPELINE_LAYOUT, buf);
}

function createComputePipeline2Packet(id, csId, layoutId = 0) {
  const buf = new Uint8Array(32);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, csId, true);
  dv.setUint32(8, layoutId, true);
  return packet(OPCODES.CREATE_COMPUTE_PIPELINE2, buf);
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

function destroyResourcePacket(id) {
  return u32Packet(OPCODES.DESTROY_RESOURCE, [id]);
}

/**
 * Strict Chrome-like WebGPU mock that:
 * 1. Optionally omits `.destroyed` and `view.texture` (mirroring real Chrome WebIDL objects!),
 *    tracking destroyed native handles internally in a Set.
 * 2. Validates EVERY GPUBindGroup at `queue.submit()` time and records a GPUValidationError if
 *    ANY texture, buffer, or sampler referenced by ANY bound GPUBindGroup was destroyed!
 */
function createChromeSubmitValidatingMock({ webIdlStrict = true } = {}) {
  let nextHandle = 1;
  const destroyedNativeHandles = new Set();
  const bindGroupRefs = new WeakMap(); // GPUBindGroup -> Array<{ kind, nativeHandle, resource }>
  const pendingPassBindGroups = [];
  const validationErrors = [];
  const submittedBindGroups = [];
  const calls = {
    createBindGroup: [],
    dispatches: [],
    submits: 0,
  };

  let resolveLost;
  const lostPromise = new Promise((res) => {
    resolveLost = res;
  });

  const device = {
    features: new Set(),
    lost: lostPromise,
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
      const nativeHandle = nextHandle++;
      const buf = {
        kind: 'GPUBuffer',
        handle: nativeHandle,
        size: desc.size,
        usage: desc.usage,
        destroy() {
          destroyedNativeHandles.add(nativeHandle);
          if (!webIdlStrict) buf.destroyed = true;
        },
        mapAsync: () => Promise.resolve(),
        getMappedRange: () => new ArrayBuffer(desc.size),
        unmap() {},
      };
      if (!webIdlStrict) buf.destroyed = false;
      return buf;
    },
    createTexture(desc) {
      const nativeHandle = nextHandle++;
      const dim = desc.dimension || '2d';
      const layers = (desc.size && desc.size.depthOrArrayLayers) || 1;
      const tex = {
        kind: 'GPUTexture',
        handle: nativeHandle,
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: layers,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format,
        usage: desc.usage,
        dimension: dim,
        createView(vd) {
          const viewHandle = nextHandle++;
          const view = {
            kind: 'GPUTextureView',
            handle: viewHandle,
            textureHandle: nativeHandle,
            viewDesc: vd || {},
          };
          if (!webIdlStrict) {
            view.destroyed = false;
          }
          return view;
        },
        destroy() {
          destroyedNativeHandles.add(nativeHandle);
          if (!webIdlStrict) tex.destroyed = true;
        },
      };
      if (!webIdlStrict) tex.destroyed = false;
      return tex;
    },
    createSampler(desc) {
      const nativeHandle = nextHandle++;
      const s = { kind: 'GPUSampler', handle: nativeHandle, desc: desc || {} };
      if (!webIdlStrict) s.destroyed = false;
      return s;
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      const refs = [];
      for (const e of desc.entries || []) {
        const r = e.resource;
        if (r && r.buffer) {
          refs.push({ kind: 'Buffer', nativeHandle: r.buffer.handle, resource: r.buffer });
        } else if (r && r.kind === 'GPUTextureView') {
          refs.push({ kind: 'Texture', nativeHandle: r.textureHandle, resource: r });
        } else if (r && r.kind === 'GPUSampler') {
          refs.push({ kind: 'Sampler', nativeHandle: r.handle, resource: r });
        }
      }
      const bg = { kind: 'GPUBindGroup', handle: nextHandle++ };
      bindGroupRefs.set(bg, refs);
      calls.createBindGroup.push({ layout: desc.layout, entries: desc.entries.slice(), result: bg });
      return bg;
    },
    createComputePipeline(desc) {
      const autoBgl = { kind: 'GPUBindGroupLayout', auto: true, handle: nextHandle++ };
      return {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout(i) {
          if (i !== 0) throw new Error(`bad group ${i}`);
          return autoBgl;
        },
      };
    },
    createCommandEncoder() {
      const encoderBgs = [];
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup(idx, bg) {
              if (bg) encoderBgs.push({ idx, bg });
            },
            dispatchWorkgroups(x, y, z) {
              calls.dispatches.push([x, y, z]);
            },
            end() {},
          };
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup(idx, bg) {
              if (bg) encoderBgs.push({ idx, bg });
            },
            setViewport() {},
            setScissorRect() {},
            draw() {},
            end() {},
          };
        },
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToBuffer() {},
        finish() {
          pendingPassBindGroups.push(...encoderBgs);
          return { kind: 'GPUCommandBuffer', bound: encoderBgs };
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit(cmdBufs) {
        calls.submits += 1;
        for (const cb of cmdBufs || []) {
          for (const item of cb.bound || []) {
            submittedBindGroups.push(item);
            const refs = bindGroupRefs.get(item.bg) || [];
            for (const ref of refs) {
              if (destroyedNativeHandles.has(ref.nativeHandle)) {
                validationErrors.push(
                  `GPUValidationError: [${ref.kind} #${ref.nativeHandle}] used in submit while destroyed`
                );
              }
            }
          }
        }
        pendingPassBindGroups.length = 0;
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
    calls,
    validationErrors,
    submittedBindGroups,
    destroyedNativeHandles,
    bindGroupRefs,
    triggerDeviceLost(reason = 'destroyed') {
      resolveLost({ reason, message: 'mock device lost' });
    },
  };
}

// =============================================================================
// 1. PR #2767 Placed-Texture Destroy + Same-ID Recreation (Explicit Layouts & Group 3 ro_pack/st_spill)
// =============================================================================

test('#2419/#663 SetBindGroup2 never submits destroyed texture/buffer across @group(0) & @group(3) ro_pack/st_spill (WebIDL strict, no .destroyed prop)', () => {
  for (const replayEnabled of [true, false]) {
    const gpu = createChromeSubmitValidatingMock({ webIdlStrict: true });
    const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'rgba8unorm',
      resourceReplay: replayEnabled,
    });
    const handler = rsMod.installRenderStatePackets(processor);

    const csCode = `
      @group(0) @binding(0) var t0: texture_2d<f32>;
      @group(0) @binding(1) var s0: sampler;
      @group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;
      @group(3) @binding(6) var<storage, read_write> pg6_st_spill: array<u32>;
      @compute @workgroup_size(1) fn cs_main() {
        _ = textureDimensions(t0);
        pg6_st_spill[0] = pg6_ro_pack[0];
      }
    `;

    // Frame 1: create live texture 500 (T1), sampler 700, ro_pack buffer 600 (B1), st_spill buffer 601 (B2)
    processor.executeCommandBuffer(
      concat(
        shaderPacket(1, 2, csCode),
        createTexture2Packet({ id: 500, width: 64, height: 64, usage: 0x04 }),
        createSampler2Packet(700),
        bufferPacket(600, 0x0080 | 0x0008, 256),
        bufferPacket(601, 0x0080 | 0x0008, 256),
        bindGroupLayoutPacket(10, [
          { binding: 0, visibility: 4, type: 2, subtype: 0, dimension: 2 },
          { binding: 1, visibility: 4, type: 1, subtype: 0 },
        ]),
        bindGroupLayoutPacket(13, [
          { binding: 5, visibility: 4, type: 0, subtype: 2, minBindingSize: 16 }, // ro_pack read-only-storage
          { binding: 6, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 }, // st_spill storage
        ]),
        pipelineLayoutPacket(20, [10, 0, 0, 13]),
        createComputePipeline2Packet(30, 1, 20),
        bindGroup2Packet(100, 10, [
          { binding: 0, type: 1, id: 500 },
          { binding: 1, type: 2, id: 700 },
        ]),
        bindGroup2Packet(103, 13, [
          { binding: 5, type: 0, id: 600, offset: 0, size: 256 },
          { binding: 6, type: 0, id: 601, offset: 0, size: 256 },
        ]),
        u32Packet(OPCODES.BEGIN_FRAME, []),
        u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [30]),
        setBindGroup2Packet(0, 100),
        setBindGroup2Packet(3, 103),
        u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
        u32Packet(OPCODES.PRESENT, [])
      )
    );
    assert.deepEqual(gpu.validationErrors, [], `Frame 1 (replay=${replayEnabled}) must have zero validation errors`);
    const t1Handle = processor.textures.get(500).handle;
    const b1Handle = processor.buffers.get(600).handle;
    assert.equal(gpu.calls.dispatches.length, 1);

    // Simulate PR #2767 placed-texture LRU eviction + buffer destroy (WITHOUT destroying bind groups 100 or 103!)
    processor.executeCommandBuffer(
      concat(
        destroyResourcePacket(500),
        destroyResourcePacket(600)
      )
    );
    // Flush deferred destroys so native handles are truly destroyed before Frame 2 submit.
    if (processor.resourceRegistry && typeof processor.resourceRegistry.collect === 'function') {
      processor.resourceRegistry.collect(true);
    }
    if (typeof processor._flushDeferredGpuDestroys === 'function') {
      processor._flushDeferredGpuDestroys();
    }
    assert.equal(gpu.destroyedNativeHandles.has(t1Handle), true, 'T1 native handle must be destroyed');
    assert.equal(gpu.destroyedNativeHandles.has(b1Handle), true, 'B1 native handle must be destroyed');

    // Frame 2: guest binds the SAME bind group IDs 100 & 103 after T1 & B1 were evicted!
    processor.executeCommandBuffer(
      concat(
        u32Packet(OPCODES.BEGIN_FRAME, []),
        u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [30]),
        setBindGroup2Packet(0, 100),
        setBindGroup2Packet(3, 103),
        u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
        u32Packet(OPCODES.PRESENT, [])
      )
    );
    assert.deepEqual(
      gpu.validationErrors,
      [],
      `Frame 2 (replay=${replayEnabled}) must NEVER submit destroyed T1/B1`
    );
    assert.equal(gpu.calls.dispatches.length, 2);

    // Frame 3: guest re-materializes placed texture 500 (T2) and buffer 600 (B3) with the SAME guest IDs!
    processor.executeCommandBuffer(
      concat(
        createTexture2Packet({ id: 500, width: 64, height: 64, usage: 0x04 }),
        bufferPacket(600, 0x0080 | 0x0008, 256),
        u32Packet(OPCODES.BEGIN_FRAME, []),
        u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [30]),
        setBindGroup2Packet(0, 100),
        setBindGroup2Packet(3, 103),
        u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
        u32Packet(OPCODES.PRESENT, [])
      )
    );
    assert.deepEqual(
      gpu.validationErrors,
      [],
      `Frame 3 (replay=${replayEnabled}) must cleanly rebind re-materialized T2/B3`
    );
    const t2Handle = processor.textures.get(500).handle;
    const b3Handle = processor.buffers.get(600).handle;
    assert.notEqual(t2Handle, t1Handle);
    // Verify the last submitted group-0 bind group actually references live T2,
    // and the last submitted group-3 (ro_pack/st_spill) bind group references live B3!
    const lastGroup0 = gpu.submittedBindGroups.filter((b) => b.idx === 0).pop();
    const refs0 = gpu.bindGroupRefs.get(lastGroup0.bg);
    assert.ok(
      refs0.some((r) => r.kind === 'Texture' && r.nativeHandle === t2Handle),
      `Frame 3 (replay=${replayEnabled}) must bind newly re-materialized T2 (#${t2Handle})`
    );
    const lastGroup3 = gpu.submittedBindGroups.filter((b) => b.idx === 3).pop();
    const refs3 = gpu.bindGroupRefs.get(lastGroup3.bg);
    assert.ok(
      refs3.some((r) => r.kind === 'Buffer' && r.nativeHandle === b3Handle),
      `Frame 3 (replay=${replayEnabled}) must bind newly re-materialized ro_pack buffer B3 (#${b3Handle})`
    );
    assert.ok((handler.telemetry.staleBindGroupRebuilds || 0) >= 2);
  }
});

// =============================================================================
// 2. Auto-Layout Remap (remappedBindGroups + RemapFastIndex) Destroy & Same-ID Overwrite
// =============================================================================

test('#2419/#663 Auto-layout remap + RemapFastIndex invalidate on DestroyResource(texId) and same-ID CreateTexture2 overwrite', () => {
  const gpu = createChromeSubmitValidatingMock({ webIdlStrict: true });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = rsMod.installRenderStatePackets(processor);

  // WGSL uses 1 texture + 1 buffer, explicit layout has extra binding -> forces layout:'auto' remap!
  const csCode = `
    @group(0) @binding(0) var t0: texture_2d<f32>;
    @group(0) @binding(1) var<storage, read_write> outBuf: array<u32>;
    @compute @workgroup_size(1) fn cs_main() {
      let d = textureDimensions(t0);
      outBuf[0] = d.x;
    }
  `;

  processor.executeCommandBuffer(
    concat(
      shaderPacket(1, 2, csCode),
      createTexture2Packet({ id: 500, width: 32, height: 32, usage: 0x04 }),
      bufferPacket(600, 0x0080 | 0x0008, 256),
      // Incompatible explicit layout (binding 5 texture) triggers autoLayoutRemap
      bindGroupLayoutPacket(10, [
        { binding: 5, visibility: 4, type: 2, subtype: 0, dimension: 2 },
        { binding: 6, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 },
      ]),
      pipelineLayoutPacket(20, [10]),
      createComputePipeline2Packet(42, 1, 20),
      bindGroup2Packet(100, 10, [
        { binding: 5, type: 1, id: 500 },
        { binding: 6, type: 0, id: 600, offset: 0, size: 256 },
      ]),
      u32Packet(OPCODES.BEGIN_FRAME, []),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [42]),
      setBindGroup2Packet(0, 100),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.PRESENT, [])
    )
  );
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(handler.remappedBindGroups.size, 1);
  assert.ok(handler._remapFastIndex.get(true, 42, 100), 'RemapFastIndex must cache c:42:100');
  const t1Handle = processor.textures.get(500).handle;

  // DestroyResource(500) must eagerly evict c:42:100 from BOTH remappedBindGroups AND _remapFastIndex!
  processor.executeCommandBuffer(destroyResourcePacket(500));
  if (processor.resourceRegistry && typeof processor.resourceRegistry.collect === 'function') {
    processor.resourceRegistry.collect(true);
  }
  assert.equal(handler.remappedBindGroups.size, 0, 'remappedBindGroups must evict on backing texture destroy');
  assert.equal(handler._remapFastIndex.get(true, 42, 100), undefined, '_remapFastIndex must evict on backing texture destroy');
  assert.equal(handler._remappedBgByResourceId.size, 0, '_remappedBgByResourceId must have zero leftover keys');
  assert.equal(handler._remappedBgDepsByKey.size, 0, '_remappedBgDepsByKey must have zero leftover keys');

  // Frame 2: dispatch again with bg 100 while texture 500 is destroyed -> MUST substitute 2D dummy, zero GPUValidationError!
  processor.executeCommandBuffer(
    concat(
      u32Packet(OPCODES.BEGIN_FRAME, []),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [42]),
      setBindGroup2Packet(0, 100),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.PRESENT, [])
    )
  );
  assert.deepEqual(gpu.validationErrors, [], 'Frame 2 remapped dispatch must NOT submit destroyed T1');

  // Recreate texture 500 (T2) and bind group 100 -> then OVERWRITE texture 500 (T3) WITHOUT DestroyResource!
  processor.executeCommandBuffer(
    concat(
      createTexture2Packet({ id: 500, width: 64, height: 64, usage: 0x04 }),
      bindGroup2Packet(100, 10, [
        { binding: 5, type: 1, id: 500 },
        { binding: 6, type: 0, id: 600, offset: 0, size: 256 },
      ]),
      u32Packet(OPCODES.BEGIN_FRAME, []),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [42]),
      setBindGroup2Packet(0, 100),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.PRESENT, [])
    )
  );
  const t2Handle = processor.textures.get(500).handle;
  assert.notEqual(t2Handle, t1Handle);

  // Overwrite texture 500 directly with T3 (no DestroyResource packet!)
  processor.executeCommandBuffer(
    concat(
      createTexture2Packet({ id: 500, width: 128, height: 128, usage: 0x04 }),
      u32Packet(OPCODES.BEGIN_FRAME, []),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [42]),
      setBindGroup2Packet(0, 100),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.PRESENT, [])
    )
  );
  if (processor.resourceRegistry && typeof processor.resourceRegistry.collect === 'function') {
    processor.resourceRegistry.collect(true);
  }
  assert.deepEqual(gpu.validationErrors, [], 'Overwrite without DestroyResource must NOT submit stale T2');
  const t3Handle = processor.textures.get(500).handle;
  assert.notEqual(t3Handle, t2Handle);
  const lastBound = gpu.submittedBindGroups[gpu.submittedBindGroups.length - 1];
  const lastRefs = gpu.bindGroupRefs.get(lastBound.bg);
  assert.ok(
    lastRefs.some((r) => r.kind === 'Texture' && r.nativeHandle === t3Handle),
    'Must bind fresh T3 after same-ID overwrite'
  );
});

// =============================================================================
// 3. Reverse-Index Cleanup on LRU Eviction & Memory-Pressure Trimming (Zero Leaks!)
// =============================================================================

test('#2419 BindGroupV2DedupCache & remappedBindGroups reverse indexes stay strictly bounded under churn', () => {
  // Part A: BindGroupV2DedupCache LRU + invalidateObject + parent texture checks
  const dedup = new fastpathMod.BindGroupV2DedupCache(8);
  const dev = { id: 'dev1' };
  const layout = { id: 'layout1' };
  const objIds = new WeakMap();
  let nextId = 1;
  const getId = (o) => {
    let id = objIds.get(o);
    if (!id) {
      id = nextId++;
      objIds.set(o, id);
    }
    return id;
  };

  for (let i = 1; i <= 100; i += 1) {
    const tex = { kind: 'GPUTexture', id: i, destroyed: false };
    const view = { kind: 'GPUTextureView', id: i, destroyed: false }; // no .texture prop (Chrome-like!)
    const bg = { kind: 'GPUBindGroup', id: i, destroyed: false };
    const entries = [{ binding: 0, resource: view }];
    const key = dedup.buildKey(getId(layout), entries, getId);
    // Include duplicate resource IDs to verify deduplication in trackedIds
    dedup.set(key, bg, dev, 0, layout, entries, [10, i, i, 10], [tex]);
  }
  assert.equal(dedup.size, 8, 'dedup cache must stay bounded at maxEntries=8');
  assert.equal(dedup.evictions, 92);
  // Only the 8 retained texture IDs + shared layoutId 10 should remain in _byResourceId!
  assert.equal(dedup._byResourceId.size, 9, '_byResourceId must clean up all evicted keys (zero leaks)');

  // Test parent texture destruction detection via extraResources (even while view.destroyed === false!)
  const liveTex = { kind: 'GPUTexture', id: 999, destroyed: false };
  const liveView = { kind: 'GPUTextureView', id: 999, destroyed: false };
  const liveBg = { kind: 'GPUBindGroup', id: 999, destroyed: false };
  const entries999 = [{ binding: 0, resource: liveView }];
  const key999 = dedup.buildKey(getId(layout), entries999, getId);
  dedup.set(key999, liveBg, dev, 0, layout, entries999, [999], [liveTex]);
  assert.equal(dedup.get(key999, dev, 0, layout), liveBg);
  liveTex.destroyed = true;
  assert.equal(dedup.get(key999, dev, 0, layout), null, 'destroyed parent texture in extraResources must invalidate hit');
  assert.equal(dedup._byResourceId.has(999), false, 'stale rejection must clean _byResourceId');

  // Test invalidateObject (for evicted dummy textures / zero-padded buffers without guest resourceId)
  const dummyTex = { kind: 'GPUTexture', id: 'dummy' };
  const dummyView = { kind: 'GPUTextureView', id: 'dummyView' };
  const dummyBg = { kind: 'GPUBindGroup', id: 'dummyBg' };
  const dEntries = [{ binding: 0, resource: dummyView }];
  const dKey = dedup.buildKey(getId(layout), dEntries, getId);
  dedup.set(dKey, dummyBg, dev, 0, layout, dEntries, [50], [dummyTex]);
  assert.equal(dedup.invalidateObject(dummyTex), 1);
  assert.equal(dedup.get(dKey, dev, 0, layout), null);
  assert.equal(dedup._keyByBindGroup.has(dummyBg), false);

  // Part B: remappedBindGroups LRU eviction cleans _remappedBgByResourceId, _remappedBgDepsByKey, _remapFastIndex
  const gpu = createChromeSubmitValidatingMock({ webIdlStrict: false });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = rsMod.installRenderStatePackets(processor, { remappedBindGroupCacheLimit: 8 });
  const wgslBindings = [{ binding: 0, kind: 'texture', viewDimension: '2d', sampleType: 'float' }];

  for (let i = 1; i <= 60; i += 1) {
    const tex = gpu.device.createTexture({
      size: { width: 8, height: 8, depthOrArrayLayers: 1 },
      format: 'rgba8unorm',
      usage: 0x04,
    });
    const view = tex.createView();
    processor.textures.set(i, tex);
    const desc = {
      id: 1000 + i,
      layoutId: 5,
      resources: [
        {
          binding: 0,
          kind: 'texture',
          resource: view,
          planeTextureId: i,
          textureObj: tex,
          textureDimension: '2d',
          viewDimension: '2d',
          textureUsage: 0x04,
          textureFormat: 'rgba8unorm',
          isDummy: false,
        },
      ],
    };
    handler.bindGroupDescriptors.set(1000 + i, desc);
    const pipe = gpu.device.createComputePipeline({});
    const res = codecMod.getOrCreateRemappedBindGroup(handler, true, 200 + i, pipe, wgslBindings, 1000 + i, desc, []);
    assert.equal(res.status, 'ok');
  }
  assert.equal(handler.remappedBindGroups.size, 8);
  assert.equal(handler._remappedBgDepsByKey.size, 8, '_remappedBgDepsByKey must match LRU cap');
  assert.equal(handler._remappedBgByBindGroupId.size, 8);
  assert.equal(handler._remappedBgByPipelineKey.size, 8);
  // 8 live texture IDs + 1 shared layoutId (5) = 9
  assert.equal(handler._remappedBgByResourceId.size, 9, '_remappedBgByResourceId must not leak evicted keys');
  assert.equal(handler._remapFastIndex.compute.size, 8, '_remapFastIndex must stay strictly bounded');

  // Part C: MemoryPressureController trimToBytes cleans _remapFastIndex, _remappedBgByResourceId, _remappedBgDepsByKey!
  const pools = new Map();
  const mockMp = {
    registerPool(p) {
      pools.set(p.name, p);
    },
  };
  budgetMod.registerBindGroupMemoryPressurePools(processor, mockMp);
  const remappedPool = pools.get('remapped-bind-groups');
  assert.ok(remappedPool);

  // Partial trim to 3 entries
  remappedPool.trimToBytes(3 * budgetMod.REMAPPED_BIND_GROUP_ESTIMATED_BYTES);
  assert.equal(handler.remappedBindGroups.size, 3);
  assert.equal(handler._remapFastIndex.compute.size, 3, 'partial trimToBytes must prune _remapFastIndex');
  assert.equal(handler._remappedBgDepsByKey.size, 3, 'partial trimToBytes must prune _remappedBgDepsByKey');
  assert.equal(handler._remappedBgByResourceId.size, 4, 'partial trimToBytes must prune _remappedBgByResourceId');

  // Full trim to 0 entries
  remappedPool.trimToBytes(0);
  assert.equal(handler.remappedBindGroups.size, 0);
  assert.equal(handler._remapFastIndex.compute.size, 0, 'trimToBytes(0) must clear _remapFastIndex');
  assert.equal(handler._remappedBgDepsByKey.size, 0);
  assert.equal(handler._remappedBgByResourceId.size, 0);
});

test('#2419 WgpuBindGroupBudget bounds _evictedIds under sustained churn and resets cleanly on device-lost', () => {
  const budget = new budgetMod.WgpuBindGroupBudget({
    maxLiveBindGroups: 4,
    minIdleFrames: 0,
    maxEvictedIds: 10,
  });
  for (let i = 1; i <= 50; i += 1) {
    budget.recordCreate(i, 1, 1);
  }
  const ev = budget.evictOverBudget(5, { canEvict: () => true });
  assert.equal(ev.evictedCount, 46);
  assert.equal(budget.live, 4);
  assert.equal(budget.evictedPendingCount, 10, '_evictedIds must be strictly bounded at maxEvictedIds');

  // Device-lost reset clears live & evictedIds cleanly
  budget.reset();
  assert.equal(budget.live, 0);
  assert.equal(budget.evictedPendingCount, 0);
});

// =============================================================================
// 4. BindGroupCache: extraTrackedResources, Cross-Device Isolation, and Device-Lost clear()
// =============================================================================

test('#2419 BindGroupCache forwards extraTrackedResources, isolates devices, and invalidates isBindGroupValid on clear()/reset()', () => {
  const gpuA = createChromeSubmitValidatingMock({ webIdlStrict: true });
  const gpuB = createChromeSubmitValidatingMock({ webIdlStrict: true });
  const cache = new bgCacheMod.BindGroupCache({ device: gpuA.device, maxEntries: 8 });

  const layout = gpuA.device.createBindGroupLayout({ entries: [] });
  const tex = gpuA.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const view = tex.createView(); // strict WebIDL mock: view.texture is undefined!
  assert.equal(view.texture, undefined);

  // getOrCreate forwards extraTrackedResources: [tex]
  const bg1 = cache.getOrCreate(layout, [{ binding: 0, resource: view }], {
    extraTrackedResources: [tex],
  });
  assert.ok(bg1);
  assert.equal(cache.isBindGroupValid(bg1), true);

  // Invalidating parent `tex` eagerly evicts `bg1` even though `view` had no `.texture` back-pointer!
  assert.equal(cache.invalidateResource(tex), 1);
  assert.equal(cache.isBindGroupValid(bg1), false);
  assert.equal(cache.size, 0);

  // getOrCreateForPipeline also forwards extraTrackedResources: [tex]
  const pipe = gpuA.device.createComputePipeline({});
  const bgPipe = cache.getOrCreateForPipeline(pipe, 0, [{ binding: 0, resource: view }], {
    extraTrackedResources: [tex],
  });
  assert.ok(bgPipe);
  assert.equal(cache.isBindGroupValid(bgPipe), true);
  assert.equal(cache.invalidateResource(tex), 1);
  assert.equal(cache.isBindGroupValid(bgPipe), false);

  // Cross-device isolation: explicit deviceB must never hit a bindGroup cached for deviceA
  const buf = gpuA.device.createBuffer({ size: 256, usage: 0x40 });
  const bgDevA = cache.getOrCreate(gpuA.device, layout, [{ binding: 0, resource: { buffer: buf } }]);
  const bgDevB = cache.getOrCreate(gpuB.device, layout, [{ binding: 0, resource: { buffer: buf } }]);
  assert.ok(bgDevA && bgDevB);
  assert.notEqual(bgDevA, bgDevB, 'different GPUDevice must never share a cached GPUBindGroup');

  // clear() / device-lost MUST mark previously managed bind groups invalid via deviceEpoch bump!
  assert.equal(cache.isBindGroupValid(bgDevA), true);
  cache.clear();
  assert.equal(cache.size, 0);
  assert.equal(cache.isBindGroupValid(bgDevA), false, 'isBindGroupValid must return false after clear()/device-lost');
  assert.equal(cache.isBindGroupValid(bgDevB), false);

  // reset(newDevice) restores cache cleanly for newDevice
  cache.reset(gpuB.device);
  const bgFresh = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf } }]);
  assert.ok(bgFresh);
  assert.equal(cache.isBindGroupValid(bgFresh), true);
  assert.equal(cache.isBindGroupValid(bgDevA), false);
});

// =============================================================================
// 5. ResourceTable & ResourceTableLru: Child Texture View Slot Invalidation, Lazy Buffer, Device-Lost
// =============================================================================

test('#2419 ResourceTable invalidates child textureView slots on parent destroyTexture and supports lazy buffer binding', () => {
  const gpu = createChromeSubmitValidatingMock({ webIdlStrict: false });
  const table = new resourceTableMod.ResourceTable(gpu.device, {
    maxBindGroups: 8,
    maxEagerBufferBytes: 128,
  });

  // Create texture 10 + child view 20 -> bind slot 3 to child view 20
  table.createTexture(10, {
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const childView = table.createTextureView(20, 10, { dimension: '2d' });
  assert.ok(childView);
  table.setSlot(3, { kind: 'textureView', handle: 20 });
  const slotVerBefore = table.getSlotVersion(3);

  const layout = gpu.device.createBindGroupLayout({ entries: [] });
  const bg1 = table.getOrCreateBindGroup(layout, [{ binding: 0, slot: 3 }]);
  assert.ok(bg1);
  // Steady-state fast-probe hit
  assert.equal(table.getOrCreateBindGroup(layout, [{ binding: 0, slot: 3 }]), bg1);

  // Destroy parent texture 10 -> MUST invalidate slot 3 version AND evict cached bind group (and fast slot)!
  table.destroyTexture(10);
  assert.ok(table.getSlotVersion(3) > slotVerBefore, 'destroyTexture must bump child textureView slot version');
  assert.equal(table.getStats().cachedBindGroups, 0, 'cached bind group referencing child view must be evicted');
  assert.equal(
    table.getOrCreateBindGroup(layout, [{ binding: 0, slot: 3 }]),
    null,
    'must reject bind-group creation for destroyed parent texture child view'
  );

  // Lazy buffer (> maxEagerBufferBytes=128) must materialize transparently in getOrCreateBindGroup!
  table.createBuffer(77, { size: 512, usage: 0x40 });
  assert.equal(table.buffers.has(77), false, 'buffer 77 should be deferred initially');
  const bgLazy = table.getOrCreateBindGroup(layout, [{ binding: 0, kind: 'buffer', handle: 77 }]);
  assert.ok(bgLazy, 'getOrCreateBindGroup must materialize deferred buffer cleanly');
  assert.equal(table.buffers.has(77), true);

  // Destroyed bindGroup object itself must be rejected on lookup
  bgLazy.destroyed = true;
  const bgLazy2 = table.getOrCreateBindGroup(layout, [{ binding: 0, kind: 'buffer', handle: 77 }]);
  assert.ok(bgLazy2);
  assert.notEqual(bgLazy2, bgLazy, 'destroyed GPUBindGroup must be evicted and recreated');

  // External parent texture destruction on direct view must be rejected
  const extTex = gpu.device.createTexture({
    size: { width: 8, height: 8, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const extView = { kind: 'GPUTextureView', texture: extTex, destroyed: false };
  const bgExt = table.getOrCreateBindGroup(layout, [{ binding: 0, resource: extView }]);
  assert.ok(bgExt);
  extTex.destroy();
  assert.equal(
    table.getOrCreateBindGroup(layout, [{ binding: 0, resource: extView }]),
    null,
    'direct view with destroyed .texture must be rejected'
  );

  // clear() and resetLruAndLifecycleStateOnTable clear all reverse/slot/primitive maps cleanly
  table.setSlot(5, { kind: 'buffer', handle: 77 });
  table.clear();
  assert.equal(table._boundFastSlotIndices.length, 0);
  assert.equal(table._primitiveLayoutIds.size, 0);
  assert.equal(table._bindGroupRefsByBucket.buffer.size, 0);
  assert.equal(table._bindGroupRefsByBucket.texture.size, 0);
  assert.equal(table._bindGroupRefsByBucket.textureView.size, 0);

  // Verify standalone reset clears _boundFastSlotIndices too
  table.createBuffer(88, { size: 64, usage: 0x40 });
  table.setSlot(2, { kind: 'buffer', handle: 88 });
  assert.equal(table._boundFastSlotIndices.length, 1);
  resourceTableLruMod.resetLruAndLifecycleStateOnTable(table);
  assert.equal(table._boundFastSlotIndices.length, 0);
});

// =============================================================================
// 6. Bind-Group Layout Guard Parity: ro_pack, st_spill, & 3D/cube/cube-array/2d-array Views
// =============================================================================

test('#2419/#663 bind_group_layout_guards accepts ro_pack (@group(3) @binding(5)), st_spill (@group(3) @binding(6)), and 3D/cube/cube-array/2d-array views without false rejections', () => {
  const {
    classifyBindingCategory,
    checkPerStageBindingLimits,
    evaluateViewDimensionCompatibility,
    DummyTextureViewCache,
    VIEW_FIT,
    SHADER_STAGE,
  } = guardsMod;

  // 1. ro_pack & st_spill in ALL canonical + reflection sidecar shapes
  assert.equal(
    classifyBindingCategory({ binding: 5, buffer: { type: 'read-only-storage' } }),
    'storageBuffers'
  );
  assert.equal(
    classifyBindingCategory({ binding: 6, buffer: { type: 'storage' } }),
    'storageBuffers'
  );
  assert.equal(
    classifyBindingCategory({ group: 3, binding: 5, kind: 'read_only_storage', source: { kind: 'ro_pack' } }),
    'storageBuffers'
  );
  assert.equal(
    classifyBindingCategory({ group: 3, binding: 5, source: { ro_pack: true } }),
    'storageBuffers'
  );
  assert.equal(
    classifyBindingCategory({ group: 3, binding: 6, source: { kind: 'st_spill' } }),
    'storageBuffers'
  );
  assert.equal(
    classifyBindingCategory({ group: 3, binding: 6, source: { st_spill: true } }),
    'storageBuffers'
  );
  assert.equal(classifyBindingCategory({ binding: 5, kind: 'ro_pack' }), 'storageBuffers');
  assert.equal(classifyBindingCategory({ binding: 6, kind: 'st_spill' }), 'storageBuffers');
  assert.equal(
    classifyBindingCategory({
      binding: 5,
      layoutEntry: { binding: 5, buffer: { type: 'read-only-storage' } },
    }),
    'storageBuffers'
  );
  assert.equal(classifyBindingCategory({ binding: 0, kind: 'storage_texture' }), 'storageTextures');
  assert.equal(classifyBindingCategory({ binding: 0, kind: 'external_texture' }), 'sampledTextures');

  // 2. Per-stage limit check with group 0..3 including ro_pack (@binding 5) & st_spill (@binding 6)
  // Vertex has 6 storage + ro_pack (7 <= 8), Fragment has 6 storage + ro_pack + st_spill (8 <= 8) -> MUST PASS!
  const vsEntries = Array.from({ length: 6 }, (_, i) => ({
    binding: i,
    visibility: 'vertex',
    kind: 'read_only_storage',
  }));
  const fsEntries = Array.from({ length: 6 }, (_, i) => ({
    binding: i,
    visibility: 'fragment',
    kind: 'read_only_storage',
  }));
  const group3Entries = [
    { group: 3, binding: 5, visibility: ['vertex', 'fragment'], source: { kind: 'ro_pack' } },
    { group: 3, binding: 6, visibility: 'fragment', source: { kind: 'st_spill' } },
  ];
  const passCheck = checkPerStageBindingLimits(
    [{ entries: vsEntries }, { entries: [] }, { entries: fsEntries }, { entries: group3Entries }],
    null
  );
  assert.equal(passCheck.ok, true, `expected pass, got ${passCheck.reason}`);

  // Adding 1 more fragment storage buffer pushes fragment to 9 > 8 -> MUST REJECT cleanly!
  const failCheck = checkPerStageBindingLimits(
    [
      { entries: vsEntries },
      { entries: fsEntries },
      { entries: [{ binding: 9, visibility: 'fragment', buffer: { type: 'storage' } }] },
      { entries: group3Entries },
    ],
    null
  );
  assert.equal(failCheck.ok, false);
  assert.equal(failCheck.stage, 'fragment');
  assert.equal(failCheck.category, 'storageBuffers');
  assert.equal(failCheck.count, 9);

  // 3. 3D / cube / cube-array / 2d-array view-dimension compatibility (no false rejections!)
  // 12-layer 2D texture with explicit cube view & omitted arrayLayerCount (0) -> coerced to 6 layers!
  const cube12 = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 12,
    width: 64,
    height: 64,
    viewDimension: 'cube',
    baseArrayLayer: 0,
    arrayLayerCount: 0,
    entryViewDimension: 'cube',
  });
  assert.equal(cube12.compatible, true, '12-layer cube texture with omitted layerCount must coerce to 6, not reject');
  assert.equal(cube12.fit, VIEW_FIT.COERCED);
  assert.equal(cube12.useDummy, false);
  assert.equal(cube12.coercedDimension, 'cube');
  assert.equal(cube12.coercedArrayLayerCount, 6);

  // 12-layer 2D texture with cube-array view -> SAME
  const cubeArr12 = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 12,
    width: 64,
    height: 64,
    viewDimension: 'cube-array',
    entryViewDimension: 'cube-array',
  });
  assert.equal(cubeArr12.compatible, true);
  assert.equal(cubeArr12.fit, VIEW_FIT.SAME);

  // 2d-array (12 layers) -> cube-array -> COERCED (12)
  const arrToCubeArr = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 12,
    width: 64,
    height: 64,
    viewDimension: '2d-array',
    entryViewDimension: 'cube-array',
  });
  assert.equal(arrToCubeArr.compatible, true);
  assert.equal(arrToCubeArr.fit, VIEW_FIT.COERCED);
  assert.equal(arrToCubeArr.coercedArrayLayerCount, 12);

  // 2d-array -> 2d-array -> SAME
  const arrExact = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 8,
    viewDimension: '2d-array',
    entryViewDimension: '2d-array',
  });
  assert.equal(arrExact.compatible, true);
  assert.equal(arrExact.fit, VIEW_FIT.SAME);

  // 3d -> 3d with stray baseArrayLayer/arrayLayerCount -> coerced to 0 / 1 (no WebGPU createView error!)
  const tex3dCoerce = evaluateViewDimensionCompatibility({
    textureDimension: '3d',
    depthOrArrayLayers: 16,
    viewDimension: '3d',
    baseArrayLayer: 2,
    arrayLayerCount: 4,
    entryViewDimension: '3d',
  });
  assert.equal(tex3dCoerce.compatible, true);
  assert.equal(tex3dCoerce.fit, VIEW_FIT.COERCED);
  assert.equal(tex3dCoerce.coercedBaseArrayLayer, 0);
  assert.equal(tex3dCoerce.coercedArrayLayerCount, 1);

  // 2d -> 2d with arrayLayerCount > 1 -> coerced to 1
  const tex2dLayerClamp = evaluateViewDimensionCompatibility({
    textureDimension: '2d',
    depthOrArrayLayers: 4,
    viewDimension: '2d',
    arrayLayerCount: 4,
    entryViewDimension: '2d',
  });
  assert.equal(tex2dLayerClamp.compatible, true);
  assert.equal(tex2dLayerClamp.fit, VIEW_FIT.COERCED);
  assert.equal(tex2dLayerClamp.coercedArrayLayerCount, 1);

  // 4. DummyTextureViewCache onTextureDestroyed callback & O(1) getTextureForView + device.lost
  const gpu = createChromeSubmitValidatingMock({ webIdlStrict: false });
  const destroyedDummyTextures = [];
  const dummyCache = new DummyTextureViewCache({
    device: gpu.device,
    maxEntries: 2,
    onTextureDestroyed: (tex) => destroyedDummyTextures.push(tex),
  });
  const v2d = dummyCache.getOrCreateView('2d', 'float');
  const v3d = dummyCache.getOrCreateView('3d', 'float');
  assert.ok(dummyCache.getTextureForView(v2d));
  assert.ok(dummyCache.getTextureForView(v3d));
  // 3rd entry evicts v2d -> invokes onTextureDestroyed
  const vCube = dummyCache.getOrCreateView('cube', 'float');
  assert.ok(vCube);
  assert.equal(destroyedDummyTextures.length, 1);
  assert.equal(dummyCache.size, 2);

  // Clear destroys remaining 2 and invokes callback
  dummyCache.clear();
  assert.equal(dummyCache.size, 0);
  assert.equal(destroyedDummyTextures.length, 3);
  assert.equal(SHADER_STAGE.COMPUTE, 4);
});

// =============================================================================
// 7. Zero-Alloc Steady-State Hot Paths + Classic Web Worker VM Dual Compatibility
// =============================================================================

test('#2419 Zero JSON.stringify / Object.keys / Object.entries on steady-state hot paths', () => {
  const gpu = createChromeSubmitValidatingMock({ webIdlStrict: false });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = rsMod.installRenderStatePackets(processor);

  const tex = gpu.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const smp = gpu.device.createSampler({});
  processor.textures.set(10, tex);
  processor.samplers.set(11, smp);
  const pipe = gpu.device.createComputePipeline({});
  const pxParams = {
    planeTextureId: 10,
    viewDesc: { dimension: '2d' },
    viewFormat: 'rgba8unorm',
    sampler: smp,
    samplerId: 11,
    pipeline: pipe,
    pipelineId: 5,
    textureBinding: 0,
    samplerBinding: 1,
  };
  const pxOut = { view: null, bindGroup: null, hit: false, cacheKey: null };
  // Prime PresentX cache
  assert.ok(codecMod.getOrCreatePresentXPlaneBindGroup(handler, pxParams, pxOut));

  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let forbidden = 0;
  JSON.stringify = () => {
    forbidden += 1;
    return '';
  };
  Object.keys = () => {
    forbidden += 1;
    return [];
  };
  Object.entries = () => {
    forbidden += 1;
    return [];
  };

  try {
    const scratchView = {};
    const scratchLimit = {};
    const entries = [
      { binding: 5, visibility: 0x3, source: { kind: 'ro_pack' } },
      { binding: 6, visibility: 0x2, source: { kind: 'st_spill' } },
    ];
    for (let i = 0; i < 32; i += 1) {
      codecMod.getOrCreatePresentXPlaneBindGroup(handler, pxParams, pxOut);
      assert.equal(pxOut.hit, true);
      guardsMod.evaluateViewDimensionCompatibility(
        {
          textureDimension: '2d',
          depthOrArrayLayers: 12,
          width: 32,
          height: 32,
          viewDimension: 'cube',
          entryViewDimension: 'cube',
        },
        scratchView
      );
      guardsMod.checkPerStageBindingLimits(entries, gpu.device, null, scratchLimit);
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }
  assert.equal(forbidden, 0, 'steady-state hot paths must execute zero JSON.stringify/Object.keys/Object.entries');
});

test('#2419 All 7 hardened worker modules load cleanly in classic Web Worker VM via importScripts (double-load safe, frozen exports)', () => {
  const modules = [
    ['wgpu_enum_tables.js', 'PlayGta6WgpuEnumTables'],
    ['render_pass_packet_codec.js', 'PlayGta6RenderPassPacketCodec'],
    ['resource_table_codec.js', 'PlayGta6ResourceTableCodec'],
    ['bind_group_cache.js', 'PlayGta6BindGroupCache'],
    ['bind_group_v2_fastpath.js', 'PlayGta6BindGroupV2Fastpath'],
    ['bind_group_layout_guards.js', 'PlayGta6BindGroupLayoutGuards'],
    ['bind_group_packet_codec.js', 'PlayGta6BindGroupPacketCodec'],
    ['resource_table_lru.js', 'PlayGta6ResourceTableLru'],
    ['resource_table.js', 'PlayGta6ResourceTable'],
    ['wgpu_bind_group_budget.js', 'PlayGta6WgpuBindGroupBudget'],
  ];

  const sandbox = {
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
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...rels) => {
    for (const rel of rels) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const code = readFileSync(fullPath, 'utf8');
      assert.equal(/^\s*(?:import|export)\b/m.test(code), false, `${rel} must have zero ES import/export syntax`);
      vm.runInContext(code, ctx, { filename: fullPath });
    }
  };

  for (const [filename, globalName] of modules) {
    assert.doesNotThrow(() => {
      ctx.importScripts(`./${filename}`);
      ctx.importScripts(`./${filename}`); // double-load safe!
    }, `${filename} must load twice cleanly via importScripts`);
    assert.ok(ctx[globalName], `globalThis.${globalName} must be defined`);
    assert.equal(Object.isFrozen(ctx[globalName]), true, `globalThis.${globalName} must be frozen`);
  }
});
