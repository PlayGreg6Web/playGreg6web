import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const resourceOps = require('../web/workers/wgpu_resource_ops.js');
const { normalizeGuestBufferUsage, BUFFER_USAGE } = resourceOps;
const rs = require('../web/workers/render_state_packets.js');
const { installRenderStatePackets, V2_OPCODES } = rs;

function header(opcode, payload) {
  const out = new Uint8Array(8 + payload.byteLength);
  const v = new DataView(out.buffer);
  v.setUint32(0, opcode, true);
  v.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function concat(...parts) {
  const total = parts.reduce((n, p) => n + p.byteLength, 0);
  const out = new Uint8Array(total);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.byteLength;
  }
  return out;
}

class Stream {
  constructor() {
    this.chunks = [];
  }
  packet(opcode, bytes = new Uint8Array(0)) {
    this.chunks.push(header(opcode, bytes));
    return this;
  }
  u32s(opcode, values) {
    const b = new Uint8Array(values.length * 4);
    const v = new DataView(b.buffer);
    values.forEach((n, i) => v.setUint32(i * 4, n >>> 0, true));
    return this.packet(opcode, b);
  }
  buffer(id, usage, size) {
    const b = new Uint8Array(16);
    const v = new DataView(b.buffer);
    v.setUint32(0, id, true);
    v.setUint32(4, usage >>> 0, true);
    v.setBigUint64(8, BigInt(size), true);
    return this.packet(OPCODES.CREATE_BUFFER, b);
  }
  shader(id, stage, code) {
    const enc = new TextEncoder().encode(code);
    const b = new Uint8Array(16 + enc.byteLength);
    const v = new DataView(b.buffer);
    v.setUint32(0, id, true);
    v.setUint32(4, stage, true);
    v.setUint32(8, enc.byteLength, true);
    b.set(enc, 16);
    return this.packet(OPCODES.CREATE_SHADER_MODULE, b);
  }
  bytes() {
    return concat(...this.chunks);
  }
}

function bindGroupLayoutPacket(id, entries, { contentId = 0n, flags = 0 } = {}) {
  const b = new Uint8Array(24 + entries.length * 24);
  const v = new DataView(b.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, entries.length, true);
  v.setUint32(8, flags, true);
  v.setBigUint64(16, contentId, true);
  entries.forEach((e, i) => {
    const o = 24 + i * 24;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.visibility ?? 7, true);
    b[o + 8] = e.type; // 0=buffer, 1=sampler, 2=texture, 3=storageTexture
    b[o + 9] = e.subtype ?? 0; // buffer: 0=uniform, 1=storage, 2=read-only-storage
    b[o + 10] = e.dimension ?? 0;
    b[o + 11] = e.flags ?? 0;
    v.setUint32(o + 12, e.storageFormat ?? 0, true);
    v.setBigUint64(o + 16, BigInt(e.minBindingSize ?? 0), true);
  });
  return header(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, b);
}

function pipelineLayoutPacket(id, bglIds, { contentId = 0n, flags = 0 } = {}) {
  const b = new Uint8Array(24 + bglIds.length * 4);
  const v = new DataView(b.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, bglIds.length, true);
  v.setUint32(8, flags, true);
  v.setBigUint64(16, contentId, true);
  bglIds.forEach((bglId, i) => v.setUint32(24 + i * 4, bglId, true));
  return header(V2_OPCODES.CREATE_PIPELINE_LAYOUT, b);
}

function createComputePipeline2Packet(id, csId, layoutId = 0, csShaderHash = 0n, rootSigId = 0) {
  const b = new Uint8Array(32);
  const v = new DataView(b.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  v.setBigUint64(16, csShaderHash, true);
  v.setUint32(24, rootSigId, true);
  return header(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, b);
}

function bindGroup2Packet(id, layoutId, entries, { flags = 0 } = {}) {
  const b = new Uint8Array(16 + entries.length * 48);
  const v = new DataView(b.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, entries.length, true);
  v.setUint32(12, flags, true);
  entries.forEach((e, i) => {
    const o = 16 + i * 48;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.type, true);
    v.setUint32(o + 8, e.id ?? 0, true);
    v.setBigUint64(o + 16, BigInt(e.offset ?? 0), true);
    v.setBigUint64(o + 24, typeof e.size === 'bigint' ? e.size : BigInt(e.size ?? 0), true);
  });
  return header(V2_OPCODES.CREATE_BIND_GROUP2, b);
}

function setBindGroup2Packet(index, bgId, dynOffsets = []) {
  const b = new Uint8Array(16 + dynOffsets.length * 4);
  const v = new DataView(b.buffer);
  v.setUint32(0, index, true);
  v.setUint32(4, bgId, true);
  v.setUint32(8, dynOffsets.length, true);
  dynOffsets.forEach((off, i) => v.setUint32(16 + i * 4, off, true));
  return header(V2_OPCODES.SET_BIND_GROUP2, b);
}

function createStrictWebGpuMock({
  maxUniformBufferBindingSize = 65536,
  maxStorageBufferBindingSize = 134217728,
  minUniformBufferOffsetAlignment = 256,
  minStorageBufferOffsetAlignment = 256,
} = {}) {
  const calls = [];
  const validationErrors = [];
  const autoBglMap = new Map();
  let nextHandle = 1;
  const record = (op, desc, result) => {
    calls.push({ op, desc, result });
    return result;
  };

  const device = {
    features: new Set(),
    limits: {
      maxUniformBufferBindingSize,
      maxStorageBufferBindingSize,
      minUniformBufferOffsetAlignment,
      minStorageBufferOffsetAlignment,
    },
    createBuffer(desc) {
      const usage = desc.usage >>> 0;
      const hasMapRead = (usage & BUFFER_USAGE.MAP_READ) !== 0;
      const hasMapWrite = (usage & BUFFER_USAGE.MAP_WRITE) !== 0;
      if (hasMapRead && (usage & ~(BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST)) !== 0) {
        validationErrors.push(`createBuffer: invalid MAP_READ usage 0x${usage.toString(16)}`);
      }
      if (hasMapWrite && (usage & ~(BUFFER_USAGE.MAP_WRITE | BUFFER_USAGE.COPY_SRC)) !== 0) {
        validationErrors.push(`createBuffer: invalid MAP_WRITE usage 0x${usage.toString(16)}`);
      }
      const buf = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage,
        desc,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      return record('createBuffer', desc, buf);
    },
    createShaderModule(desc) {
      return record('createShaderModule', desc, {
        kind: 'GPUShaderModule',
        handle: nextHandle++,
        desc,
      });
    },
    createBindGroupLayout(desc) {
      return record('createBindGroupLayout', desc, {
        kind: 'GPUBindGroupLayout',
        handle: nextHandle++,
        desc,
      });
    },
    createPipelineLayout(desc) {
      return record('createPipelineLayout', desc, {
        kind: 'GPUPipelineLayout',
        handle: nextHandle++,
        desc,
      });
    },
    createComputePipeline(desc) {
      const pipe = {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
      };
      const autoBgl = {
        kind: 'GPUBindGroupLayout',
        handle: nextHandle++,
        autoFor: pipe.handle,
        desc: { entries: [] },
      };
      autoBglMap.set(pipe, autoBgl);
      pipe.getBindGroupLayout = (groupIndex) => {
        if (groupIndex !== 0) throw new Error(`invalid group ${groupIndex}`);
        return autoBgl;
      };
      return record('createComputePipeline', desc, pipe);
    },
    createBindGroup(desc) {
      const layoutEntries = (desc.layout && desc.layout.desc && desc.layout.desc.entries) || [];
      const leByBinding = new Map(layoutEntries.map((e) => [e.binding, e]));
      for (const entry of desc.entries) {
        const le = leByBinding.get(entry.binding);
        if (!le || !le.buffer) continue;
        const res = entry.resource;
        if (!res || !res.buffer) {
          validationErrors.push(`binding ${entry.binding}: missing buffer resource`);
          continue;
        }
        const buf = res.buffer;
        const isUniform = (le.buffer.type || 'uniform') === 'uniform';
        const reqUsage = isUniform ? BUFFER_USAGE.UNIFORM : BUFFER_USAGE.STORAGE;
        if ((buf.usage & reqUsage) === 0) {
          validationErrors.push(
            `binding ${entry.binding}: buffer usage 0x${buf.usage.toString(16)} lacks 0x${reqUsage.toString(16)}`
          );
        }
        const offset = res.offset || 0;
        const boundSize = res.size !== undefined ? res.size : buf.size - offset;
        const maxSize = isUniform ? maxUniformBufferBindingSize : maxStorageBufferBindingSize;
        if (boundSize > maxSize) {
          validationErrors.push(
            `binding ${entry.binding}: binding size ${boundSize} exceeds max ${maxSize}`
          );
        }
        if (offset + boundSize > buf.size) {
          validationErrors.push(
            `binding ${entry.binding}: range [${offset}, ${offset + boundSize}) exceeds buffer size ${buf.size}`
          );
        }
      }
      return record('createBindGroup', desc, {
        kind: 'GPUBindGroup',
        handle: nextHandle++,
        desc,
      });
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            draw() {},
            drawIndexed() {},
            end() {},
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer', handle: nextHandle++ };
        },
      };
    },
    queue: {
      writeBuffer() {},
      submit() {},
    },
  };

  const ctx = {
    getCurrentTexture() {
      return {
        kind: 'GPUTexture',
        handle: 999999,
        width: 1280,
        height: 720,
        format: 'bgra8unorm',
        createView() {
          return { kind: 'GPUTextureView', handle: 999998 };
        },
      };
    },
  };

  return {
    device,
    ctx,
    calls,
    validationErrors,
    autoBglMap,
    results(op) {
      return calls.filter((c) => c.op === op);
    },
  };
}

test('normalizeGuestBufferUsage adds UNIFORM (0x40) and COPY_SRC (0x04) for STORAGE buffers and never corrupts MAP_READ/MAP_WRITE', () => {
  // STORAGE | COPY_DST (0x88) -> STORAGE | UNIFORM | COPY_DST | COPY_SRC (0xCC)
  assert.equal(normalizeGuestBufferUsage(0x88), 0xcc);
  // STORAGE alone (0x80) -> STORAGE | UNIFORM | COPY_SRC (0xC4)
  assert.equal(normalizeGuestBufferUsage(0x80), 0xc4);
  // STORAGE | UNIFORM | COPY_DST (0xC8) -> 0xCC (adds COPY_SRC)
  assert.equal(normalizeGuestBufferUsage(0xc8), 0xcc);
  // Already 0xCC -> idempotent
  assert.equal(normalizeGuestBufferUsage(0xcc), 0xcc);

  // MAP_READ | COPY_DST (0x09) and MAP_WRITE | COPY_SRC (0x06) must NEVER get UNIFORM or COPY_SRC added
  assert.equal(normalizeGuestBufferUsage(0x09), 0x09);
  assert.equal(normalizeGuestBufferUsage(0x06), 0x06);
  // Even invalid guest flags combining MAP_READ/MAP_WRITE with STORAGE must never add UNIFORM/COPY_SRC
  assert.equal(normalizeGuestBufferUsage(BUFFER_USAGE.STORAGE | BUFFER_USAGE.MAP_READ), 0x81);
  assert.equal(normalizeGuestBufferUsage(BUFFER_USAGE.STORAGE | BUFFER_USAGE.MAP_WRITE), 0x82);

  // Non-storage buffers stay exact
  assert.equal(normalizeGuestBufferUsage(BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST), 0x48);
  assert.equal(normalizeGuestBufferUsage(BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST), 0x28);
  assert.equal(normalizeGuestBufferUsage(BUFFER_USAGE.INDEX | BUFFER_USAGE.COPY_DST), 0x18);
  assert.equal(normalizeGuestBufferUsage(BUFFER_USAGE.INDIRECT | BUFFER_USAGE.COPY_DST), 0x108);
});

test('handleCreateBuffer promotes 0x88 -> 0xCC, preserves MAP_READ/MAP_WRITE, and records effective + requested usage in _bufferMeta', () => {
  const gpu = createStrictWebGpuMock();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });

  const stream = new Stream()
    .buffer(1, 0x88, 1024) // STORAGE | COPY_DST -> 0xCC
    .buffer(2, 0x09, 512) // MAP_READ | COPY_DST -> 0x09
    .buffer(3, 0x06, 512) // MAP_WRITE | COPY_SRC -> 0x06
    .buffer(4, 0x28, 256) // VERTEX | COPY_DST -> 0x28
    .bytes();

  processor.executeCommandBuffer(stream);
  assert.deepEqual(gpu.validationErrors, [], 'zero createBuffer validation errors');

  const b1 = processor.buffers.get(1);
  const b2 = processor.buffers.get(2);
  const b3 = processor.buffers.get(3);
  const b4 = processor.buffers.get(4);

  assert.equal(b1.usage, 0xcc, '0x88 STORAGE|COPY_DST must receive UNIFORM|COPY_SRC (0xCC)');
  assert.equal(b2.usage, 0x09, 'MAP_READ|COPY_DST must never receive UNIFORM');
  assert.equal(b3.usage, 0x06, 'MAP_WRITE|COPY_SRC must never receive UNIFORM');
  assert.equal(b4.usage, 0x28, 'VERTEX|COPY_DST must stay unchanged');

  assert.deepEqual(processor._bufferMeta.get(1), {
    usage: 0xcc,
    requestedUsage: 0x88,
    byteSize: 1024,
  });
  assert.deepEqual(processor._bufferMeta.get(2), {
    usage: 0x09,
    requestedUsage: 0x09,
    byteSize: 512,
  });
  assert.deepEqual(processor._bufferMeta.get(3), {
    usage: 0x06,
    requestedUsage: 0x06,
    byteSize: 512,
  });
});

test('CreateBindGroup2 binds 0x88-created buffers directly to uniform slots 0 and 3 with zero dummy fallbacks', () => {
  const gpu = createStrictWebGpuMock();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  const handler = installRenderStatePackets(processor);

  const bglEntries = [
    { binding: 0, visibility: 3, type: 0, subtype: 0, minBindingSize: 256 }, // uniform CBV at slot 0
    { binding: 3, visibility: 3, type: 0, subtype: 0, minBindingSize: 256 }, // uniform CBV at slot 3
  ];

  const stream = concat(
    new Stream()
      .buffer(10, 0x88, 4096) // guest created STORAGE | COPY_DST (0x88)
      .buffer(11, 0x88, 4096) // guest created STORAGE | COPY_DST (0x88)
      .bytes(),
    bindGroupLayoutPacket(20, bglEntries),
    bindGroup2Packet(30, 20, [
      { binding: 0, type: 0, id: 10, offset: 0, size: 1024 },
      { binding: 3, type: 0, id: 11, offset: 256, size: 512 },
    ])
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], 'zero WebGPU validation errors');
  assert.equal(
    handler.telemetry.bindGroupValidationFallbacks,
    0,
    'binding 0x88 buffers to uniform slots must produce 0 bindGroupValidationFallbacks'
  );
  assert.equal(
    handler.getTelemetry().warnings.length,
    0,
    'binding 0x88 buffers to uniform slots must emit 0 warnings'
  );

  const [bgCall] = gpu.results('createBindGroup');
  assert.ok(bgCall, 'expected createBindGroup call');
  assert.equal(bgCall.desc.entries[0].binding, 0);
  assert.equal(bgCall.desc.entries[0].resource.buffer, processor.buffers.get(10));
  assert.equal(bgCall.desc.entries[0].resource.offset, 0);
  assert.equal(bgCall.desc.entries[0].resource.size, 1024);
  assert.equal(bgCall.desc.entries[1].binding, 3);
  assert.equal(bgCall.desc.entries[1].resource.buffer, processor.buffers.get(11));
  assert.equal(bgCall.desc.entries[1].resource.offset, 256);
  assert.equal(bgCall.desc.entries[1].resource.size, 512);
});

test('large (256 KiB / 1 MiB) 0x88 buffer bound to uniform slot clamps range to maxUniformBufferBindingSize (65536) with 0 validation errors', () => {
  const gpu = createStrictWebGpuMock({ maxUniformBufferBindingSize: 65536 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  const handler = installRenderStatePackets(processor);

  const bglEntries = [
    { binding: 0, visibility: 7, type: 0, subtype: 0, minBindingSize: 256 }, // whole-buffer size=0
    { binding: 1, visibility: 7, type: 0, subtype: 0, minBindingSize: 256 }, // kWholeSize (0xffffffffffffffffn)
    { binding: 2, visibility: 7, type: 0, subtype: 0, minBindingSize: 256 }, // explicit 256 KiB > 65536
    { binding: 3, visibility: 7, type: 0, subtype: 0, minBindingSize: 256 }, // non-zero offset + whole-buffer
  ];

  const stream = concat(
    new Stream()
      .buffer(100, 0x88, 256 * 1024) // 256 KiB STORAGE | COPY_DST -> 0xCC
      .buffer(101, 0x88, 1024 * 1024) // 1 MiB STORAGE | COPY_DST -> 0xCC
      .bytes(),
    bindGroupLayoutPacket(200, bglEntries),
    bindGroup2Packet(300, 200, [
      { binding: 0, type: 0, id: 100, offset: 0, size: 0 },
      { binding: 1, type: 0, id: 100, offset: 0, size: 0xffffffffffffffffn },
      { binding: 2, type: 0, id: 101, offset: 0, size: 256 * 1024 },
      { binding: 3, type: 0, id: 101, offset: 256, size: 0 },
    ])
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(
    gpu.validationErrors,
    [],
    'clamped uniform ranges on large 0x88 buffers must have 0 WebGPU validation errors'
  );
  assert.equal(
    handler.telemetry.bindGroupValidationFallbacks,
    0,
    'large 0x88 buffers bound as uniform must bind REAL buffers (no dummy fallback)'
  );

  const [bgCall] = gpu.results('createBindGroup');
  assert.equal(bgCall.desc.entries[0].resource.buffer, processor.buffers.get(100));
  assert.equal(bgCall.desc.entries[0].resource.offset, 0);
  assert.equal(bgCall.desc.entries[0].resource.size, 65536);

  assert.equal(bgCall.desc.entries[1].resource.buffer, processor.buffers.get(100));
  assert.equal(bgCall.desc.entries[1].resource.offset, 0);
  assert.equal(bgCall.desc.entries[1].resource.size, 65536);

  assert.equal(bgCall.desc.entries[2].resource.buffer, processor.buffers.get(101));
  assert.equal(bgCall.desc.entries[2].resource.offset, 0);
  assert.equal(bgCall.desc.entries[2].resource.size, 65536);

  assert.equal(bgCall.desc.entries[3].resource.buffer, processor.buffers.get(101));
  assert.equal(bgCall.desc.entries[3].resource.offset, 256);
  assert.equal(bgCall.desc.entries[3].resource.size, 65536);
});

test('auto-layout remap binds large 0x88 buffer to var<uniform> clamped to 65536 and preserves pass-0 storage preference', () => {
  const gpu = createStrictWebGpuMock({ maxUniformBufferBindingSize: 65536 });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  const handler = installRenderStatePackets(processor);

  const csUniformFromStorage = [
    '@group(0) @binding(0) var<uniform> cb0: vec4<f32>;',
    '@compute @workgroup_size(1, 1, 1) fn cs_main() { let v = cb0; _ = v; }',
  ].join('\n');

  const stream = concat(
    new Stream()
      .shader(1, 2, csUniformFromStorage)
      .buffer(10, 0x88, 256 * 1024) // 256 KiB STORAGE | COPY_DST -> 0xCC
      .bytes(),
    bindGroupLayoutPacket(20, [{ binding: 0, visibility: 4, type: 0, subtype: 1, minBindingSize: 16 }]),
    pipelineLayoutPacket(21, [20]),
    createComputePipeline2Packet(30, 1, 21),
    bindGroup2Packet(40, 20, [{ binding: 0, type: 0, id: 10, offset: 0, size: 256 * 1024 }]),
    new Stream().packet(OPCODES.BEGIN_FRAME).u32s(OPCODES.SET_COMPUTE_PIPELINE, [30]).bytes(),
    setBindGroup2Packet(0, 40, []),
    new Stream().u32s(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]).packet(OPCODES.PRESENT).bytes()
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], 'zero validation errors on remapped large 0x88 uniform');

  const bgs = gpu.results('createBindGroup');
  assert.equal(bgs.length, 2);
  const remapped = bgs[1];
  assert.equal(
    remapped.desc.entries[0].resource.buffer,
    processor.buffers.get(10),
    'auto-layout remap must bind real 0x88 buffer (now 0xCC) to var<uniform>'
  );
  assert.equal(
    remapped.desc.entries[0].resource.size,
    65536,
    'auto-layout remap must clamp oversized 0x88 uniform binding to 65536'
  );
});

test('device-lost replay recreates 0x88 buffer with normalized 0xCC usage and preserves MAP_READ 0x09', () => {
  const gpu1 = createStrictWebGpuMock();
  const processor = new WgpuCommandProcessor(gpu1.device, gpu1.ctx, { format: 'bgra8unorm' });

  const initStream = new Stream()
    .buffer(7, 0x88, 4096)
    .buffer(8, 0x09, 256)
    .bytes();
  processor.executeCommandBuffer(initStream);
  assert.equal(processor.buffers.get(7).usage, 0xcc);
  assert.equal(processor.buffers.get(8).usage, 0x09);

  const gpu2 = createStrictWebGpuMock();
  processor.rebindDevice(gpu2.device, gpu2.ctx, { format: 'bgra8unorm' });
  const summary = processor.replayRecordedResources();
  assert.equal(summary.replayedResources, 2);
  assert.equal(summary.failedResources, 0);

  assert.deepEqual(gpu2.validationErrors, [], 'zero validation errors during device-lost replay');
  assert.equal(
    processor.buffers.get(7).usage,
    0xcc,
    'replayed 0x88 buffer must still receive 0xCC usage'
  );
  assert.equal(
    processor.buffers.get(8).usage,
    0x09,
    'replayed 0x09 MAP_READ buffer must remain 0x09'
  );
  assert.deepEqual(processor._bufferMeta.get(7), {
    usage: 0xcc,
    requestedUsage: 0x88,
    byteSize: 4096,
  });
});

test('classic Web Worker importScripts exposes normalizeGuestBufferUsage on globalThis.PlayGta6WgpuResourceOps', () => {
  const srcPath = path.resolve(
    path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
    '../web/workers/wgpu_resource_ops.js'
  );
  const src = fs.readFileSync(srcPath, 'utf8');
  const sandbox = {};
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.runInNewContext(src, sandbox, { filename: 'wgpu_resource_ops.js' });

  assert.ok(sandbox.PlayGta6WgpuResourceOps);
  assert.equal(typeof sandbox.PlayGta6WgpuResourceOps.normalizeGuestBufferUsage, 'function');
  assert.equal(sandbox.PlayGta6WgpuResourceOps.normalizeGuestBufferUsage(0x88), 0xcc);
  assert.equal(sandbox.PlayGta6WgpuResourceOps.normalizeGuestBufferUsage(0x09), 0x09);
  assert.equal(sandbox.PlayGta6WgpuResourceOps.normalizeGuestBufferUsage(0x06), 0x06);
});

test('promoteStorageBufferUniform promotes VERTEX|INDEX|COPY_DST (0x38), VERTEX|COPY_DST (0x28), UNIFORM|COPY_DST (0x48), and INDIRECT|COPY_DST (0x108) to STORAGE|UNIFORM|COPY_SRC while never corrupting MAP_READ/MAP_WRITE (#2419, #663)', () => {
  const gpu = createStrictWebGpuMock();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    promoteStorageBufferUniform: true,
  });
  const handler = installRenderStatePackets(processor);

  const stream = new Stream()
    .buffer(1, 0x38, 4096) // VERTEX | INDEX | COPY_DST -> 0xFC
    .buffer(2, 0x28, 2048) // VERTEX | COPY_DST -> 0xEC
    .buffer(3, 0x48, 1024) // UNIFORM | COPY_DST -> 0xCC
    .buffer(4, 0x108, 1024) // INDIRECT | COPY_DST -> 0x1CC
    .buffer(5, 0x88, 1024) // STORAGE | COPY_DST -> 0xCC
    .buffer(6, 0x09, 512) // MAP_READ | COPY_DST -> 0x09 (must never change)
    .buffer(7, 0x06, 512) // MAP_WRITE | COPY_SRC -> 0x06 (must never change)
    .buffer(8, 0x204, 256) // QUERY_RESOLVE | COPY_SRC -> 0x204 (no shader/geometry bit)
    .bytes();

  processor.executeCommandBuffer(stream);
  assert.deepEqual(gpu.validationErrors, [], 'zero createBuffer validation errors');

  assert.equal(processor.buffers.get(1).usage, 0xfc, '0x38 VERTEX|INDEX|COPY_DST must gain STORAGE|UNIFORM|COPY_SRC (0xFC)');
  assert.equal(processor.buffers.get(2).usage, 0xec, '0x28 VERTEX|COPY_DST must gain STORAGE|UNIFORM|COPY_SRC (0xEC)');
  assert.equal(processor.buffers.get(3).usage, 0xcc, '0x48 UNIFORM|COPY_DST must gain STORAGE|COPY_SRC (0xCC)');
  assert.equal(processor.buffers.get(4).usage, 0x1cc, '0x108 INDIRECT|COPY_DST must gain STORAGE|UNIFORM|COPY_SRC (0x1CC)');
  assert.equal(processor.buffers.get(5).usage, 0xcc, '0x88 STORAGE|COPY_DST must be 0xCC');
  assert.equal(processor.buffers.get(6).usage, 0x09, 'MAP_READ|COPY_DST must NEVER be corrupted');
  assert.equal(processor.buffers.get(7).usage, 0x06, 'MAP_WRITE|COPY_SRC must NEVER be corrupted');
  assert.equal(processor.buffers.get(8).usage, 0x204, 'QUERY_RESOLVE|COPY_SRC must stay untouched');

  assert.deepEqual(processor._bufferMeta.get(1), { usage: 0xfc, requestedUsage: 0x38, byteSize: 4096 });
  assert.deepEqual(processor._bufferMeta.get(3), { usage: 0xcc, requestedUsage: 0x48, byteSize: 1024 });
  assert.deepEqual(processor._bufferMeta.get(6), { usage: 0x09, requestedUsage: 0x09, byteSize: 512 });

  // Bind 0x38 (VB/IB), 0x28 (VB), and 0x48 (relocation/CBV) buffers as read-only-storage, storage, and uniform
  // in CreateBindGroup2 -> zero buffer_usage_mismatch fallbacks and real buffers bound directly!
  const bglEntries = [
    { binding: 0, visibility: 7, type: 0, subtype: 2, minBindingSize: 256 }, // read-only-storage (vertex pulling)
    { binding: 1, visibility: 7, type: 0, subtype: 1, minBindingSize: 256 }, // storage (skinning)
    { binding: 2, visibility: 7, type: 0, subtype: 2, minBindingSize: 256 }, // read-only-storage (relocation buffer)
    { binding: 3, visibility: 7, type: 0, subtype: 0, minBindingSize: 256 }, // uniform (VB bound as CBV)
  ];
  const bgStream = concat(
    bindGroupLayoutPacket(50, bglEntries),
    bindGroup2Packet(51, 50, [
      { binding: 0, type: 0, id: 1, offset: 0, size: 1024 },
      { binding: 1, type: 0, id: 2, offset: 0, size: 1024 },
      { binding: 2, type: 0, id: 3, offset: 0, size: 512 },
      { binding: 3, type: 0, id: 1, offset: 256, size: 512 },
    ])
  );
  processor.executeCommandBuffer(bgStream);

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], 'zero WebGPU validation errors binding promoted buffers');
  assert.equal(
    handler.telemetry.bindGroupValidationFallbacks,
    0,
    'promoted 0x38/0x28/0x48 buffers must incur 0 buffer_usage_mismatch fallbacks'
  );
  const [bgCall] = gpu.results('createBindGroup');
  assert.ok(bgCall, 'expected createBindGroup call');
  assert.equal(bgCall.desc.entries[0].resource.buffer, processor.buffers.get(1));
  assert.equal(bgCall.desc.entries[1].resource.buffer, processor.buffers.get(2));
  assert.equal(bgCall.desc.entries[2].resource.buffer, processor.buffers.get(3));
  assert.equal(bgCall.desc.entries[3].resource.buffer, processor.buffers.get(1));

  // Verify device-lost replay under promoteStorageBufferUniform: true preserves promoted usages and keeps MAP_READ/MAP_WRITE untouched.
  const gpuReplay1 = createStrictWebGpuMock();
  const replayProc = new WgpuCommandProcessor(gpuReplay1.device, gpuReplay1.ctx, {
    format: 'bgra8unorm',
    promoteStorageBufferUniform: true,
  });
  replayProc.executeCommandBuffer(stream);
  assert.deepEqual(gpuReplay1.validationErrors, []);

  const gpuReplay2 = createStrictWebGpuMock();
  replayProc.rebindDevice(gpuReplay2.device, gpuReplay2.ctx, { format: 'bgra8unorm' });
  const summary = replayProc.replayRecordedResources();
  assert.equal(summary.replayedResources, 8);
  assert.equal(summary.failedResources, 0);
  assert.deepEqual(gpuReplay2.validationErrors, []);
  assert.equal(replayProc.buffers.get(1).usage, 0xfc);
  assert.equal(replayProc.buffers.get(2).usage, 0xec);
  assert.equal(replayProc.buffers.get(3).usage, 0xcc);
  assert.equal(replayProc.buffers.get(4).usage, 0x1cc);
  assert.equal(replayProc.buffers.get(6).usage, 0x09);
  assert.equal(replayProc.buffers.get(7).usage, 0x06);
  assert.equal(replayProc.buffers.get(8).usage, 0x204);
});
