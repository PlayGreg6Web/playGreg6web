import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const {
  installRenderStatePackets,
  V2_OPCODES,
} = require('../web/workers/render_state_packets.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');

const BUF_USAGE = {
  COPY_SRC: 0x04,
  COPY_DST: 0x08,
  UNIFORM: 0x40,
  STORAGE: 0x80,
};

function concat(...arrays) {
  let total = 0;
  for (const a of arrays) total += a.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.byteLength;
  }
  return out;
}

function packet(opcode, payload = new Uint8Array(0)) {
  const p = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const buf = new Uint8Array(8 + p.byteLength);
  const v = new DataView(buf.buffer);
  v.setUint16(0, opcode, true);
  v.setUint16(2, 0, true);
  v.setUint32(4, p.byteLength, true);
  buf.set(p, 8);
  return buf;
}

function createBufferPacket(id, usage, size) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, usage, true);
  v.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
}

function createShaderPacket(id, stage, code) {
  const enc = new TextEncoder().encode(code);
  const buf = new ArrayBuffer(16 + enc.byteLength);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, enc.byteLength, true);
  v.setUint32(12, 0, true);
  new Uint8Array(buf, 16).set(enc);
  return packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
}

function createBindGroupLayoutPacket(id, entries) {
  const buf = new ArrayBuffer(24 + entries.length * 24);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, entries.length, true);
  v.setUint32(8, 0, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const o = 24 + i * 24;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.visibility ?? 4, true);
    v.setUint8(o + 8, e.type ?? 0);
    v.setUint8(o + 9, e.subtype ?? 0);
    v.setUint8(o + 10, e.dimension ?? 0);
    v.setUint8(o + 11, e.flags ?? 0);
    v.setUint32(o + 12, e.storageFormat ?? 0, true);
    v.setBigUint64(o + 16, BigInt(e.minBindingSize ?? 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
}

function createPipelineLayoutPacket(id, bglIds) {
  const buf = new ArrayBuffer(24 + bglIds.length * 4);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, bglIds.length, true);
  v.setUint32(8, 0, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, 0n, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    v.setUint32(24 + i * 4, bglIds[i], true);
  }
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, new Uint8Array(buf));
}

function createBindGroup2Packet(id, layoutId, entries) {
  const buf = new ArrayBuffer(16 + entries.length * 48);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, entries.length, true);
  v.setUint32(12, 0, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const o = 16 + i * 48;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.type ?? 0, true);
    v.setUint32(o + 8, e.id ?? 0, true);
    v.setBigUint64(o + 16, BigInt(e.offset ?? 0), true);
    v.setBigUint64(o + 24, BigInt(e.size ?? 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, new Uint8Array(buf));
}

function createComputePipeline2Packet(id, csId, layoutId) {
  const buf = new ArrayBuffer(32);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, BigInt(id), true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, new Uint8Array(buf));
}

function setComputePipelinePacket(id) {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setUint32(0, id, true);
  return packet(OPCODES.SET_COMPUTE_PIPELINE, new Uint8Array(buf));
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynOffsets = []) {
  const buf = new ArrayBuffer(16 + dynOffsets.length * 4);
  const v = new DataView(buf);
  v.setUint32(0, groupIndex, true);
  v.setUint32(4, bindGroupId, true);
  v.setUint32(8, dynOffsets.length, true);
  for (let i = 0; i < dynOffsets.length; i += 1) {
    v.setUint32(16 + i * 4, dynOffsets[i], true);
  }
  return packet(V2_OPCODES.SET_BIND_GROUP2, new Uint8Array(buf));
}

function dispatchComputePacket(x, y, z) {
  const buf = new ArrayBuffer(12);
  const v = new DataView(buf);
  v.setUint32(0, x, true);
  v.setUint32(4, y, true);
  v.setUint32(8, z, true);
  return packet(OPCODES.DISPATCH_COMPUTE, new Uint8Array(buf));
}

/**
 * Strict Dawn-like WebGPU mock that validates:
 *  - Every GPUBindGroup entry binding index exists in the BGL (exact Iter 23 Error #2 check).
 *  - Every BGL entry has a matching entry in the GPUBindGroup.
 *  - Every buffer binding satisfies `boundSize >= minBindingSize` and `offset + boundSize <= buffer.size`
 *    (exact Iter 23 Error #1 check).
 *  - Auto BGLs are opaque (no `.entries` property exposed on the object, matching real Chrome WebGPU!)
 *    while Dawn internally tracks expected entries in a WeakMap.
 */
function createDawnIter23MockGpu(opts = {}) {
  const validationErrors = [];
  const createdBindGroups = [];
  const createdBuffers = [];
  const dispatches = [];
  const internalBglEntries = new WeakMap();
  let nextId = 1;

  const swapchainTex = {
    kind: 'GPUTexture',
    format: 'bgra8unorm',
    width: 1280,
    height: 720,
    sampleCount: 1,
    createView() {
      return { kind: 'GPUTextureView', texture: swapchainTex, format: 'bgra8unorm' };
    },
  };

  function validateBindGroupAgainstBgl(desc) {
    const bgl = desc && desc.layout;
    const expected = bgl ? internalBglEntries.get(bgl) : null;
    if (!expected) return;
    const entries = Array.isArray(desc.entries) ? desc.entries : [];
    const expectedByBinding = new Map();
    for (const le of expected) expectedByBinding.set(le.binding, le);
    const seen = new Set();
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const le = expectedByBinding.get(e.binding);
      if (!le) {
        const expectedList = expected.map((x) => x.binding).join(', ');
        validationErrors.push(
          `In entries[${i}], binding index ${e.binding} not present in the bind group layout. Expected layout: [${expectedList}]`
        );
        continue;
      }
      seen.add(e.binding);
      if (le.buffer) {
        const res = e.resource;
        if (!res || !res.buffer) {
          validationErrors.push(`entries[${i}] binding ${e.binding}: expected buffer resource`);
          continue;
        }
        const offset = typeof res.offset === 'number' ? res.offset : 0;
        const boundSize =
          typeof res.size === 'number' ? res.size : Math.max(0, res.buffer.size - offset);
        const minSize = le.buffer.minBindingSize || 0;
        if (offset + boundSize > res.buffer.size) {
          validationErrors.push(
            `entries[${i}] binding ${e.binding}: range [${offset}, ${offset + boundSize}) exceeds buffer size ${res.buffer.size}`
          );
        }
        if (minSize > 0 && boundSize < minSize) {
          validationErrors.push(
            `Binding size (${boundSize}) of [Buffer (unlabeled)] is smaller than the minimum binding size (${minSize}). - While validating entries[${i}] against { binding: ${e.binding} }`
          );
        }
      }
    }
    for (const le of expected) {
      if (!seen.has(le.binding)) {
        validationErrors.push(`Missing binding ${le.binding} required by bind group layout`);
      }
    }
  }

  const device = {
    limits: {
      maxBindGroups: 4,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: opts.maxUniformBufferBindingSize ?? 65536,
      maxStorageBufferBindingSize: opts.maxStorageBufferBindingSize ?? 134217728,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    features: new Set(),
    createBuffer(desc) {
      if (opts.failZeroPadCreate && desc.size === 1328 && opts.failZeroPadCreate()) {
        throw new Error('simulated zero-pad allocation failure');
      }
      const buf = {
        kind: 'GPUBuffer',
        id: nextId++,
        size: desc.size,
        usage: desc.usage,
        desc: { ...desc },
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        id: nextId++,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        sampleCount: desc.sampleCount || 1,
        destroyed: false,
        createView(vd = {}) {
          return { kind: 'GPUTextureView', id: nextId++, texture: tex, format: vd.format || tex.format };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc = {}) {
      return { kind: 'GPUSampler', id: nextId++, desc: { ...desc } };
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', id: nextId++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      const bgl = {
        kind: 'GPUBindGroupLayout',
        id: nextId++,
        isAuto: false,
        entries: Array.isArray(desc.entries) ? desc.entries.map((e) => ({ ...e })) : [],
      };
      internalBglEntries.set(bgl, bgl.entries);
      return bgl;
    },
    createPipelineLayout(desc) {
      return {
        kind: 'GPUPipelineLayout',
        id: nextId++,
        bindGroupLayouts: Array.isArray(desc.bindGroupLayouts) ? desc.bindGroupLayouts.slice() : [],
      };
    },
    createBindGroup(desc) {
      validateBindGroupAgainstBgl(desc);
      const bg = {
        kind: 'GPUBindGroup',
        id: nextId++,
        layout: desc.layout,
        entries: Array.isArray(desc.entries) ? desc.entries.map((e) => ({ ...e })) : [],
        desc: { ...desc },
      };
      createdBindGroups.push(bg);
      return bg;
    },
    createComputePipeline(desc) {
      const isAuto = desc.layout === 'auto' || !desc.layout;
      const csCode = desc.compute && desc.compute.module ? desc.compute.module.code || '' : '';
      const ep = (desc.compute && desc.compute.entryPoint) || 'cs_main';
      // Dawn's real auto-layout only includes bindings statically reachable from the entry point.
      const parsed = bindGroupCodec.parseWgslStaticReachableBindings(csCode, 'compute', ep);
      const autoBgls = new Map();
      const pipe = {
        kind: 'GPUComputePipeline',
        id: nextId++,
        layout: isAuto ? 'auto' : desc.layout,
        getBindGroupLayout(g) {
          if (!isAuto && desc.layout && Array.isArray(desc.layout.bindGroupLayouts)) {
            return desc.layout.bindGroupLayouts[g];
          }
          if (!autoBgls.has(g)) {
            const bgl = { kind: 'GPUBindGroupLayout', id: nextId++, isAuto: true, groupIndex: g };
            // Opaque BGL (no `.entries` property, matching real Chrome WebGPU!)
            const groupBindings = parsed.byGroup.get(g) || [];
            const expectedEntries = groupBindings.map((b) => {
              if (b.kind === 'uniform' || b.kind === 'storage' || b.kind === 'read-only-storage') {
                return {
                  binding: b.binding,
                  buffer: {
                    type: b.kind,
                    minBindingSize: b.minBindingSize || 0,
                    hasDynamicOffset: false,
                  },
                };
              }
              if (b.kind === 'sampler') return { binding: b.binding, sampler: { type: b.comparison ? 'comparison' : 'filtering' } };
              if (b.kind === 'storage-texture') {
                return { binding: b.binding, storageTexture: { format: b.storageFormat || 'rgba8unorm' } };
              }
              return { binding: b.binding, texture: { sampleType: b.sampleType || 'float' } };
            });
            internalBglEntries.set(bgl, expectedEntries);
            autoBgls.set(g, bgl);
          }
          return autoBgls.get(g);
        },
      };
      return pipe;
    },
    createCommandEncoder() {
      return {
        copyBufferToBuffer() {},
        beginComputePass() {
          const boundGroups = new Map();
          return {
            setPipeline() {},
            setBindGroup(slot, bg) {
              boundGroups.set(slot, bg);
            },
            dispatchWorkgroups(x, y, z) {
              dispatches.push({ x, y, z, boundGroups: new Map(boundGroups) });
            },
            end() {},
          };
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            draw() {},
            end() {},
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
    queue: {
      submit() {},
      writeBuffer() {},
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture() {
      return swapchainTex;
    },
  };

  return { device, ctx, validationErrors, createdBindGroups, createdBuffers, dispatches, internalBglEntries };
}

test('1. dummyResource pools sized zero-filled buffers >= minBindingSize (16B aligned uniform, 4B aligned storage, capped, LRU-evicted & destroyed on reset)', () => {
  const gpu = createDawnIter23MockGpu({ maxUniformBufferBindingSize: 8192, maxStorageBufferBindingSize: 16384 });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false });
  const handler = installRenderStatePackets(proc);
  handler._maxDummies = 3;

  // Exact Iter 23 uniform minBindingSize = 1328
  const d1 = bindGroupCodec.dummyResource(handler, {
    binding: 4,
    buffer: { type: 'uniform', minBindingSize: 1328, hasDynamicOffset: false },
  }, 4);
  assert.equal(d1.buffer.size, 1328, 'dummy uniform buffer must be >= 1328 bytes (never 16B)');

  // Pooled reuse for identical size
  const d1Reuse = bindGroupCodec.dummyResource(handler, {
    binding: 2,
    buffer: { type: 'uniform', min_binding_size_bytes: 1328 },
  }, 2);
  assert.strictEqual(d1Reuse.buffer, d1.buffer, 'read-only/uniform dummies of identical size must reuse pooled buffer');

  // Non-16-aligned uniform minBindingSize rounds UP to 16-byte alignment
  const dUniformAlign = bindGroupCodec.dummyResource(handler, {
    binding: 4,
    buffer: { type: 'uniform', minBindingSize: 1332 },
  }, 4);
  assert.equal(dUniformAlign.buffer.size, 1344, 'uniform dummy size must align up to 16 bytes');

  // Storage minBindingSize aligns up to 4 bytes & keys by writable slot
  const dStorageAlign = bindGroupCodec.dummyResource(handler, {
    binding: 6,
    buffer: { type: 'storage', minBindingSize: 1330 },
  }, 6);
  assert.equal(dStorageAlign.buffer.size, 1332, 'storage dummy size must align up to 4 bytes');

  // Capped at maxUniformBufferBindingSize (8192) and evicts oldest entry (d1, since maxDummies=3)
  const dCapped = bindGroupCodec.dummyResource(handler, {
    binding: 0,
    buffer: { type: 'uniform', minBindingSize: 99999 },
  }, 0);
  assert.equal(dCapped.buffer.size, 8192, 'uniform dummy size must cap at maxUniformBufferBindingSize');
  assert.equal(d1.buffer.destroyed, true, 'evicted dummy buffer must be destroyed');
  assert.ok(handler.dummies.size <= 3, 'dummy pool must stay bounded');

  // Reset/destroy destroys all remaining pooled dummy buffers
  handler.destroy();
  assert.equal(dUniformAlign.buffer.destroyed, true, 'handler.destroy() must destroy pooled uniform dummy');
  assert.equal(dStorageAlign.buffer.destroyed, true, 'handler.destroy() must destroy pooled storage dummy');
  assert.equal(dCapped.buffer.destroyed, true, 'handler.destroy() must destroy capped dummy');
  proc.destroy();
});

test('2. Chrome Iter 23 Error #1: 16B buffer & dummy fallback on compute @group(0) @binding(4) uniform (minBindingSize=1328) across auto-layout remap and CreateBindGroup2', () => {
  const gpu = createDawnIter23MockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  // Exact Iter 23 shape: 4 group-0 bindings (0, 1, 2, 4 -> entries[3] is binding 4!),
  // with binding 4 using const + alias + struct array = 83 * 16 = 1328 bytes.
  const csWgsl = `
    const CB4_VECS: u32 = 0x53u;
    alias Cb4Array = array<vec4<u32>, CB4_VECS>;
    struct Cb4Struct {
      data: Cb4Array,
    };
    @group(0) @binding(0) var<uniform> cb0: vec4<f32>;
    @group(0) @binding(1) var<uniform> cb1: vec4<f32>;
    @group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;
    @group(0) @binding(4) var<uniform> cb4: Cb4Struct;
    @compute @workgroup_size(1) fn cs_main() {
      out_buf[0] = cb4.data[82].x + bitcast<u32>(cb0.x + cb1.x);
    }
  `;

  // Also test explicit CreateBindGroup2 with minBindingSize=1328 + null binding (resourceId=0) AND 16B buffer
  const stream = concat(
    createBufferPacket(10, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, 16), // 16B uniform buffer (no COPY_SRC!)
    createBufferPacket(11, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST | BUF_USAGE.COPY_SRC, 64),
    createShaderPacket(20, 2, csWgsl),
    // Explicit BGL 30 with minBindingSize=1328 at binding 4 (used for CreateBindGroup2 null & 16B tests)
    createBindGroupLayoutPacket(30, [
      { binding: 4, visibility: 4, type: 0, subtype: 0, minBindingSize: 1328 },
    ]),
    // Explicit CreateBindGroup2 #31 with null buffer (resourceId=0) -> sized dummy >= 1328B
    createBindGroup2Packet(31, 30, [{ binding: 4, type: 0, id: 0, offset: 0, size: 0 }]),
    // Explicit CreateBindGroup2 #32 with 16B buffer -> zero-padded 1328B buffer
    createBindGroup2Packet(32, 30, [{ binding: 4, type: 0, id: 10, offset: 0, size: 16 }]),
    // Mismatched explicit BGL 40 (binding 9 instead of 0..4) -> forces layout:'auto' on compute pipeline 50
    createBindGroupLayoutPacket(40, [
      { binding: 0, visibility: 4, type: 0, subtype: 0, minBindingSize: 16 },
      { binding: 1, visibility: 4, type: 0, subtype: 0, minBindingSize: 16 },
      { binding: 2, visibility: 4, type: 0, subtype: 1, minBindingSize: 4 },
      { binding: 9, visibility: 4, type: 0, subtype: 0, minBindingSize: 16 },
    ]),
    createPipelineLayoutPacket(41, [40]),
    createBindGroup2Packet(42, 40, [
      { binding: 0, type: 0, id: 10, offset: 0, size: 16 },
      { binding: 1, type: 0, id: 10, offset: 0, size: 16 },
      { binding: 2, type: 0, id: 11, offset: 0, size: 64 },
      { binding: 9, type: 0, id: 10, offset: 0, size: 16 }, // 16B buffer remapped to binding 4 (minBindingSize 1328)!
    ]),
    createComputePipeline2Packet(50, 20, 41),
    packet(OPCODES.BEGIN_FRAME),
    setComputePipelinePacket(50),
    setBindGroup2Packet(0, 42),
    dispatchComputePacket(1, 1, 1),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors, got: ${gpu.validationErrors.join('; ')}`);
  assert.equal(gpu.dispatches.length, 1, 'compute dispatch must execute cleanly');

  // Verify explicit CreateBindGroup2 #31 bound a >=1328B dummy buffer
  const bg31 = proc.bindGroups.get(31);
  assert.ok(bg31 && bg31.entries[0].resource.buffer.size >= 1328);

  // Verify explicit CreateBindGroup2 #32 zero-padded 16B -> 1328B
  const bg32 = proc.bindGroups.get(32);
  assert.ok(bg32 && bg32.entries[0].resource.size === 1328);

  // Verify auto-layout remapped bind group entries[3] (binding 4) has size >= 1328 (never 16B!)
  const autoBg = gpu.dispatches[0].boundGroups.get(0);
  assert.ok(autoBg && autoBg.layout.isAuto, 'auto-layout group 0 bind group must be bound');
  const e4 = autoBg.entries.find((e) => e.binding === 4);
  assert.ok(e4, 'binding 4 must be present');
  const bound4Size = typeof e4.resource.size === 'number' ? e4.resource.size : e4.resource.buffer.size;
  assert.ok(bound4Size >= 1328, `entries[3] binding 4 must be >= 1328B, got ${bound4Size}B`);

  // Also test stale r.bufferSize > actual base.buffer.size (16B) in remapBufferResourceWithDynamicOffset
  const tinyBuf = gpu.device.createBuffer({ size: 16, usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST });
  const remappedTiny = bindGroupCodec.remapBufferResourceWithDynamicOffset(
    handler,
    {
      binding: 4,
      kind: 'uniform',
      resource: { buffer: tinyBuf, offset: 0 },
      bufferSize: 4096, // stale metadata claiming 4096B while actual GPUBuffer.size is 16B!
      bufferUsage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
    },
    { binding: 4, kind: 'uniform', min_binding_size_bytes: 1328 },
    [],
    99
  );
  const tinyResolvedSize =
    typeof remappedTiny.size === 'number' ? remappedTiny.size : remappedTiny.buffer.size;
  assert.ok(
    tinyResolvedSize >= 1328 && remappedTiny.buffer.size >= 1328,
    `stale r.bufferSize must not allow 16B GPUBuffer through; got size=${tinyResolvedSize}, bufSize=${remappedTiny.buffer.size}`
  );

  handler.destroy();
  proc.destroy();
});

test('3. WGSL struct/array/matrix/alias/const layout sizing computes exact minBindingSize across groups 0..3', () => {
  const wgsl = `
    const COUNT: u32 = 80u + 3u;
    alias Vec4Arr = array<vec4<u32>, COUNT>;
    struct Inner {
      pos: vec3<f32>,
      pad: f32,
      uv: vec2<f32>,
    };
    struct NestedUniform {
      header: vec4<f32>,
      items: array<Inner, 4>,
      mats: array<mat4x4<f32>, 2>,
    };
    struct Group3Cb {
      data: Vec4Arr,
    };
    @group(0) @binding(4) var<uniform> cb4: NestedUniform;
    @group(0) @binding(5) var<storage, read> vec3_arr: array<vec3<f32>, 10>;
    @group(3) @binding(5) var<uniform> g3_cb: Group3Cb;
    @compute @workgroup_size(1) fn cs_main() {
      let _a = cb4.header;
      let _b = vec3_arr[0];
      let _c = g3_cb.data[0];
    }
  `;
  const g0Sizes = bindGroupCodec.parseWgslGroupBufferMinBindingSizes(wgsl, 0);
  // Inner: pos(12, align 16) + pad(4) + uv(8, align 8) = 24 -> roundUp(24, 16) = 32
  // NestedUniform: header(16) + 4*32(128) + 2*64(128) = 272
  assert.equal(g0Sizes.get(4), 272, 'nested struct + array<Struct> + array<mat4x4> must compute 272B');
  // array<vec3<f32>, 10>: vec3 align=16 -> stride=16 -> 160B (NOT 120B!)
  assert.equal(g0Sizes.get(5), 160, 'array<vec3<f32>, 10> must use 16B stride -> 160B');

  const g3Sizes = bindGroupCodec.parseWgslGroupBufferMinBindingSizes(wgsl, 3);
  // Group3Cb on group 3: struct containing array<vec4<u32>, 83> (comma inside array<>!) -> 1328B
  assert.equal(g3Sizes.get(5), 1328, 'group 3 struct with array<vec4<u32>, COUNT> must compute 1328B');
});

test('4. Static reachability filtering excludes dead helpers, comments, strings, field accesses, shadowed locals, and other stages while keeping transitive calls', () => {
  const wgsl = `
    @group(0) @binding(0) var<uniform> active_direct: vec4<f32>;
    @group(0) @binding(1) var<uniform> active_transitive: array<vec4<u32>, 83>;
    @group(0) @binding(5) var<storage, read> dead_helper_only: array<u32>;
    @group(0) @binding(6) var<uniform> dead_comment_only: vec4<f32>;
    @group(0) @binding(7) var<uniform> dead_field_only: vec4<f32>;
    @group(0) @binding(8) var<uniform> dead_shadowed_local: vec4<f32>;
    @group(0) @binding(9) var<uniform> dead_other_stage: vec4<f32>;

    struct Dummy { dead_field_only: u32, };

    fn leaf_helper() -> u32 {
      return active_transitive[0].x;
    }

    fn mid_helper() -> u32 {
      return leaf_helper();
    }

    fn unused_dead_helper() -> u32 {
      return dead_helper_only[0];
    }

    @vertex fn vs_main() -> @builtin(position) vec4<f32> {
      return dead_other_stage;
    }

    @compute @workgroup_size(1) fn cs_main() {
      // dead_comment_only
      /* outer /* dead_comment_only */ still comment dead_helper_only */
      let dead_shadowed_local = 42u;
      let s = Dummy(dead_shadowed_local);
      let _f = s.dead_field_only;
      let _x = active_direct.x + f32(mid_helper()) + f32(_f);
    }
  `;

  const res = bindGroupCodec.parseWgslStaticReachableBindings(wgsl, 'compute', 'cs_main');
  const g0 = res.byGroup.get(0) || [];
  assert.deepEqual(
    g0.map((b) => b.binding),
    [0, 1],
    'only direct (0) and transitively reachable (1) bindings may survive for cs_main'
  );
  assert.equal(g0[1].minBindingSize, 1328, 'transitive uniform binding 1 must preserve minBindingSize=1328');
  assert.equal(res.hadDeadDeclsByGroup.has(0), true);

  // For vertex stage, only binding 9 is reachable
  const vsRes = bindGroupCodec.parseWgslStaticReachableBindings(wgsl, 'vertex', 'vs_main');
  const vsG0 = vsRes.byGroup.get(0) || [];
  assert.deepEqual(
    vsG0.map((b) => b.binding),
    [9],
    'vertex stage reachability must include only binding 9'
  );
});

test('5. Chrome Iter 23 Error #2: dead @binding(5) against Expected layout: [] creates an empty bind group (entries: []) cleanly across group 0 and group 3', () => {
  const gpu = createDawnIter23MockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  // Compute shader declares @group(0) @binding(5) used ONLY in a dead helper function ->
  // Dawn's auto layout for group 0 is `Expected layout: []`!
  const csDeadBinding5Wgsl = `
    @group(0) @binding(5) var<storage, read> dead_ro5: array<u32>;
    fn unused_dead_fn() -> u32 { return dead_ro5[0]; }
    @compute @workgroup_size(1) fn cs_main() {
      let _ok = 1u;
    }
  `;

  const stream = concat(
    createBufferPacket(100, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, 256),
    createShaderPacket(110, 2, csDeadBinding5Wgsl),
    createBindGroupLayoutPacket(120, [
      { binding: 5, visibility: 4, type: 0, subtype: 2, minBindingSize: 16 },
    ]),
    createPipelineLayoutPacket(121, [120]),
    createBindGroup2Packet(130, 120, [{ binding: 5, type: 0, id: 100, offset: 0, size: 256 }]),
    // Explicit layout 121 has binding 5 -> mismatch or auto-layout (test layoutId=0 directly as layout:'auto')
    createComputePipeline2Packet(140, 110, 0),
    packet(OPCODES.BEGIN_FRAME),
    setComputePipelinePacket(140),
    setBindGroup2Packet(0, 130),
    dispatchComputePacket(1, 1, 1),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);
  assert.deepEqual(
    gpu.validationErrors,
    [],
    `Dead @binding(5) must NOT be passed to empty auto BGL; got: ${gpu.validationErrors.join('; ')}`
  );
  assert.equal(gpu.dispatches.length, 1, 'dispatch must succeed with empty bind group');
  const boundG0 = gpu.dispatches[0].boundGroups.get(0);
  assert.ok(boundG0 && boundG0.layout.isAuto, 'empty auto-layout bind group must be created');
  assert.deepEqual(boundG0.entries, [], 'empty auto-layout bind group must have entries: []');

  // Also test group 3 opaque auto BGL (`Expected layout: []`) when shader source is evicted
  // and guest attempts to bind group 3 containing binding 5 (`ro_pack`):
  const pipe140 = proc.computePipelines.get(140);
  const opaqueEmptyG3Bgl = pipe140.getBindGroupLayout(3); // Expected layout: [] (opaque, no .entries)
  assert.equal(opaqueEmptyG3Bgl.entries, undefined, 'mock autoBgl must be opaque like real Chrome');
  const evictedRes = bindGroupCodec.remapBindGroupForAutoLayout(
    handler,
    true,
    9999, // unknown pipeline ID -> no WGSL source / no reflection
    pipe140,
    3,
    undefined,
    130,
    handler.bindGroupDescriptors.get(130),
    null
  );
  assert.equal(evictedRes.status, 'ok');
  assert.ok(evictedRes.bindGroup);
  assert.deepEqual(evictedRes.bindGroup.entries, [], 'evicted group 3 against empty opaque autoBgl must create entries: []');
  assert.deepEqual(gpu.validationErrors, [], `Expected 0 Dawn errors after group 3 empty remap, got: ${gpu.validationErrors.join('; ')}`);

  // Verify synthesizeWgslBindingsFromAutoBgl respects explicit empty autoBgl.entries: []
  const synthEmpty = bindGroupCodec.synthesizeWgslBindingsFromAutoBgl(
    { entries: [] },
    [{ binding: 5, kind: 'read-only-storage' }]
  );
  assert.deepEqual(synthEmpty, [], 'explicit empty autoBgl.entries must NEVER fall back to available bindings');

  handler.destroy();
  proc.destroy();
});

test('6. Evicted cs.code recovers minBindingSize=1328 from wgslPackCache & reflectionRegistry during auto-layout remap', () => {
  const gpu = createDawnIter23MockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  const hashHex = '0xdeadbeef00001328';
  proc.reflectionRegistry = {
    getStageReflection(h) {
      if (h !== hashHex) return null;
      return {
        bindings: [
          { group: 0, binding: 4, kind: 'uniform', min_binding_size_bytes: 1328 },
        ],
      };
    },
  };

  // Simulate shader module whose `.code` was evicted post-compile, leaving only hash + reflection
  proc.shaderModules.set(700, {
    module: { kind: 'GPUShaderModule' },
    code: null,
    resolvedHash: hashHex,
  });
  handler.computePipelineMeta.set(701, {
    id: 701,
    csId: 700,
    layoutId: 0,
    entryPoint: 'cs_main',
    autoLayoutRemap: true,
    wgslBindings: [],
  });

  const resolved = bindGroupCodec.resolvePipelineWgslBindingsForGroup(handler, true, 701, 0);
  assert.equal(resolved.length, 1);
  assert.equal(resolved[0].binding, 4);
  assert.equal(resolved[0].minBindingSize, 1328, 'reflectionRegistry min_binding_size_bytes must populate minBindingSize');

  handler.destroy();
  proc.destroy();
});

test('7. Classic Web Worker importScripts compatibility: bind_group_packet_codec.js loads cleanly with frozen exports', () => {
  const workersDir = path.resolve(process.cwd(), 'web/workers');
  const sandbox = {
    console,
    Math,
    Number,
    BigInt,
    Object,
    Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    ArrayBuffer,
    DataView,
    TextDecoder,
    TextEncoder,
    Error,
    TypeError,
    RangeError,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const abs = path.resolve(workersDir, rel);
      const src = fs.readFileSync(abs, 'utf8');
      vm.runInContext(src, ctx, { filename: abs });
    }
  };
  const ctx = vm.createContext(sandbox);
  sandbox.importScripts(
    './wgpu_enum_tables.js',
    './render_pass_packet_codec.js',
    './bind_group_layout_guards.js',
    './bind_group_v2_fastpath.js',
    './sample_type_hints.js',
    './bind_group_packet_codec.js'
  );
  const api = sandbox.PlayGta6BindGroupPacketCodec;
  assert.ok(api && Object.isFrozen(api));
  assert.equal(typeof api.parseWgslStaticReachableBindings, 'function');
  assert.equal(typeof api.extractBindingMinSize, 'function');
  assert.equal(typeof api.synthesizeWgslBindingsFromAutoBgl, 'function');
  assert.equal(typeof api.refineBindingsAgainstAutoBgl, 'function');
});

test('8. Evicted fragment shader on auto-layout render pipeline preserves @binding(128+) from meta.wgslBindings & reflection (Iter 25 regression)', () => {
  const gpu = createDawnIter23MockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm', enableShaderFallback: false });
  const handler = installRenderStatePackets(proc);

  const vsId = 9001;
  const fsId = 9002;
  const pipeId = 118336;

  // VS is live in shaderModules with zero @group(0) bindings.
  proc.shaderModules.set(vsId, {
    id: vsId,
    stage: 0,
    code: '@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }',
    module: { kind: 'GPUShaderModule' },
  });
  // FS was evicted by ShaderModuleLru: code=null, module=null, only hash metadata remains.
  proc.shaderModules.set(fsId, {
    id: fsId,
    stage: 1,
    code: null,
    module: null,
    resolvedHash: '0x76d08765a154af19',
  });

  proc._pipelineMeta.set(pipeId, { id: pipeId, vsShaderId: vsId, fsShaderId: fsId });
  handler.renderPipelineAutoLayoutMeta.set(pipeId, {
    id: pipeId,
    vsId,
    fsId,
    layoutId: 50,
    autoLayoutRemap: true,
    wgslBindings: [
      { binding: 128, kind: 'uniform', minBindingSize: 560 },
      { binding: 129, kind: 'texture', sampleType: 'float', viewDimension: '2d' },
      { binding: 130, kind: 'sampler' },
    ],
  });

  const resolved0 = bindGroupCodec.resolvePipelineWgslBindingsForGroup(handler, false, pipeId, 0);
  assert.ok(Array.isArray(resolved0), 'group 0 bindings must be an array');
  assert.equal(resolved0.length, 3, 'evicted FS must NOT drop group-0 fragment bindings to []');
  assert.deepEqual(
    resolved0.map((b) => b.binding),
    [128, 129, 130]
  );
  assert.equal(resolved0[0].minBindingSize, 560);

  // Also test when FS is completely deleted from shaderModules and only reflection + meta exist.
  const pipeId2 = 118337;
  proc._pipelineMeta.set(pipeId2, { id: pipeId2, vsShaderId: vsId, fsShaderId: 99999 });
  handler.renderPipelineAutoLayoutMeta.set(pipeId2, {
    id: pipeId2,
    vsId,
    fsId: 99999,
    layoutId: 50,
    autoLayoutRemap: true,
    wgslBindings: [{ binding: 128, kind: 'uniform', minBindingSize: 48 }],
  });
  const resolvedDestroyed = bindGroupCodec.resolvePipelineWgslBindingsForGroup(handler, false, pipeId2, 0);
  assert.equal(resolvedDestroyed.length, 1);
  assert.equal(resolvedDestroyed[0].binding, 128);
  assert.equal(resolvedDestroyed[0].minBindingSize, 48);

  // Also test when FS is evicted with empty meta.wgslBindings but stage reflection exists on proc.reflectionRegistry.
  const pipeId3 = 118338;
  const fsId3 = 9003;
  proc.shaderModules.set(fsId3, {
    id: fsId3,
    stage: 1,
    code: null,
    module: null,
    resolvedHash: '0x506caf14b6e87ffe',
  });
  proc.reflectionRegistry = {
    getStageReflection(hash) {
      if (hash === '0x506caf14b6e87ffe') {
        return {
          bindings: [
            { group: 0, binding: 128, kind: 'uniform', min_binding_size_bytes: 560 },
            { group: 0, binding: 129, kind: 'texture', sample_type: 'float', view_dimension: '2d' },
          ],
        };
      }
      return null;
    },
  };
  proc._pipelineMeta.set(pipeId3, { id: pipeId3, vsShaderId: vsId, fsShaderId: fsId3 });
  handler.renderPipelineAutoLayoutMeta.set(pipeId3, {
    id: pipeId3,
    vsId,
    fsId: fsId3,
    layoutId: 50,
    autoLayoutRemap: true,
    wgslBindings: [],
  });
  const resolvedRefl = bindGroupCodec.resolvePipelineWgslBindingsForGroup(handler, false, pipeId3, 0);
  assert.equal(resolvedRefl.length, 2, 'evicted FS must fall back to stage reflection');
  assert.equal(resolvedRefl[0].binding, 128);
  assert.equal(resolvedRefl[0].minBindingSize, 560);
  assert.equal(resolvedRefl[1].binding, 129);
});

test('8. Chrome Iter 30: >2 KiB compacted compute shaders preserve struct minBindingSize (1328/2016) and @group(3) bindings (5/6)', () => {
  const gpu = createDawnIter23MockGpu();
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(proc);

  // Pad >3 KiB so _compileShaderModuleEntry triggers _compactWgslForMetadata(entry.code),
  // stripping struct definitions and function bodies exactly as in live Chrome Iter 30.
  const filler = Array.from({ length: 120 }, (_, i) => `  acc = acc + ${i}u;`).join('\n');
  const bigComputeWgsl = `
    struct Cb3 { data: array<vec4<u32>, 126>, };
    struct Cb4 { data: array<vec4<u32>, 83>, };
    @group(0) @binding(3) var<uniform> cb3: Cb3;
    @group(0) @binding(4) var<uniform> cb4: Cb4;
    @group(3) @binding(5) var<storage, read> rt_ro5: array<u32>;
    @group(3) @binding(6) var<storage, read_write> rt_rw6: array<u32>;
    @compute @workgroup_size(1) fn cs_main() {
      var acc: u32 = cb3.data[0].x + cb4.data[0].x + rt_ro5[0];
${filler}
      rt_rw6[0] = acc;
    }
  `;
  assert.ok(bigComputeWgsl.length > 2048, 'test shader must exceed COMPACT_WGSL_THRESHOLD_CHARS');

  const stream = concat(
    createBufferPacket(200, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, 1360),
    createBufferPacket(201, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, 16),
    createBufferPacket(202, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, 256),
    createBufferPacket(203, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, 256),
    createShaderPacket(210, 2, bigComputeWgsl),
    createBindGroupLayoutPacket(220, [
      { binding: 3, visibility: 4, type: 0, subtype: 0, minBindingSize: 0 },
      { binding: 4, visibility: 4, type: 0, subtype: 0, minBindingSize: 0 },
    ]),
    createBindGroupLayoutPacket(221, [
      { binding: 5, visibility: 4, type: 0, subtype: 2, minBindingSize: 4 },
      { binding: 6, visibility: 4, type: 0, subtype: 1, minBindingSize: 4 },
    ]),
    createBindGroup2Packet(230, 220, [
      { binding: 3, type: 0, id: 200, offset: 0, size: 1360 },
      { binding: 4, type: 0, id: 201, offset: 0, size: 16 },
    ]),
    createBindGroup2Packet(231, 221, [
      { binding: 5, type: 0, id: 202, offset: 0, size: 256 },
      { binding: 6, type: 0, id: 203, offset: 0, size: 256 },
    ]),
    // layoutId=0 -> layout:'auto' (matching Dawn's auto-layout compute pipelines in Iter 30)
    createComputePipeline2Packet(240, 210, 0),
    packet(OPCODES.BEGIN_FRAME),
    setComputePipelinePacket(240),
    setBindGroup2Packet(0, 230),
    setBindGroup2Packet(3, 231),
    dispatchComputePacket(1, 1, 1),
    packet(OPCODES.PRESENT)
  );

  proc.executeCommandBuffer(stream);

  const csMod = proc.shaderModules.get(210);
  assert.equal(csMod._wasCompacted, true, 'shader entry must have been compacted');
  assert.ok(csMod._parsedWgslBindings && csMod._parsedWgslBindings.byGroup instanceof Map);
  const g0 = bindGroupCodec.resolvePipelineWgslBindingsForGroup(handler, true, 240, 0);
  const g3 = bindGroupCodec.resolvePipelineWgslBindingsForGroup(handler, true, 240, 3);
  assert.deepEqual(
    g0.map((b) => ({ binding: b.binding, min: b.minBindingSize })),
    [
      { binding: 3, min: 2016 },
      { binding: 4, min: 1328 },
    ],
    'compacted compute shader must preserve exact struct minBindingSize (2016 and 1328)'
  );
  assert.deepEqual(
    g3.map((b) => ({ binding: b.binding, kind: b.kind })),
    [
      { binding: 5, kind: 'read-only-storage' },
      { binding: 6, kind: 'storage' },
    ],
    'compacted compute shader must preserve @group(3) bindings 5 and 6'
  );
  assert.deepEqual(
    gpu.validationErrors,
    [],
    `zero Dawn validation errors expected after compaction: ${gpu.validationErrors.join(' | ')}`
  );
  assert.ok(
    handler.telemetry.undersizedBufferZeroPads >= 2,
    `expected both undersized CBVs (1360<2016 and 16<1328) to zero-pad, got ${handler.telemetry.undersizedBufferZeroPads}`
  );

  // Even if the shader module is deleted after pipeline creation, pipeline metadata preserves group 0 & group 3.
  const meta = handler.computePipelineMeta.get(240);
  delete meta._wgslBindingsByGroup;
  proc.shaderModules.delete(210);
  const g0AfterDelete = bindGroupCodec.resolvePipelineWgslBindingsForGroup(handler, true, 240, 0);
  const g3AfterDelete = bindGroupCodec.resolvePipelineWgslBindingsForGroup(handler, true, 240, 3);
  assert.equal(g0AfterDelete.length, 2);
  assert.equal(g0AfterDelete[0].minBindingSize, 2016);
  assert.equal(g0AfterDelete[1].minBindingSize, 1328);
  assert.equal(g3AfterDelete.length, 2);
  assert.deepEqual(g3AfterDelete.map((b) => b.binding), [5, 6]);
  proc.destroy();
});
