import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const {
  parseWgslGroup0Bindings,
  mergeWgslGroup0Bindings,
  isExplicitLayoutCompatibleWithWgsl,
} = require('../web/workers/pipeline_packet_codec.js');

function packet(opcode, payloadBytes) {
  const payload = payloadBytes instanceof Uint8Array ? payloadBytes : new Uint8Array(payloadBytes || 0);
  const paddedLen = (payload.byteLength + 3) & ~3;
  const out = new Uint8Array(8 + paddedLen);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, 0, true);
  dv.setUint32(4, paddedLen, true);
  out.set(payload, 8);
  return out;
}

function concatBytes(...chunks) {
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out.buffer;
}

function createShaderModulePacket(id, stage, code) {
  const enc = new TextEncoder().encode(code);
  const buf = new Uint8Array(16 + enc.byteLength);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, stage, true);
  dv.setUint32(8, enc.byteLength, true);
  dv.setUint32(12, 0, true);
  buf.set(enc, 16);
  return packet(OPCODES.CREATE_SHADER_MODULE, buf);
}

function createBindGroupLayoutPacket(id, entries) {
  const buf = new Uint8Array(24 + entries.length * 24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
  dv.setUint32(8, 0, true);
  dv.setUint32(12, 0, true);
  dv.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const base = 24 + i * 24;
    dv.setUint32(base, e.binding, true);
    dv.setUint32(base + 4, e.visibility ?? 0x3, true);
    dv.setUint8(base + 8, e.type ?? 0); // 0=buffer, 1=sampler, 2=texture, 3=storageTexture
    dv.setUint8(base + 9, e.subtype ?? 0); // buffer: 0=uniform, 1=storage, 2=read-only-storage
    dv.setUint8(base + 10, e.dimension ?? 0); // 2=2d
    dv.setUint8(base + 11, e.flags ?? 0);
    dv.setUint8(base + 12, e.storageFormat ?? 0);
    dv.setUint16(base + 14, e.bindingArraySize ?? 0, true);
    dv.setBigUint64(base + 16, BigInt(e.minBindingSize ?? 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, buf);
}

function createPipelineLayoutPacket(id, bglIds) {
  const buf = new Uint8Array(24 + bglIds.length * 4);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, bglIds.length, true);
  dv.setUint32(8, 0, true);
  dv.setUint32(12, 0, true);
  dv.setBigUint64(16, 0n, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    dv.setUint32(24 + i * 4, bglIds[i], true);
  }
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, buf);
}

function createRenderPipeline2Packet(id, vsId, fsId, layoutId) {
  // KEY_OFFSET = 16, KEY_SIZE = 376 (matches wgpu_enum_tables.js)
  const buf = new Uint8Array(16 + 376);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, vsId, true);
  dv.setUint32(8, fsId, true);
  dv.setUint32(12, layoutId, true);
  const k = 16;
  dv.setUint32(k + 20, 1, true); // colorTargetCount = 1
  buf.set([16, 0, 0x0f, 0], k + 24); // target 0 format + writeMask
  dv.setUint32(k + 160, 1, true); // sampleCount = 1
  dv.setUint32(k + 164, 0xffffffff, true); // sampleMask
  return packet(V2_OPCODES.CREATE_RENDER_PIPELINE2, buf);
}

function createComputePipeline2Packet(id, csId, layoutId) {
  const buf = new Uint8Array(32);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, csId, true);
  dv.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, buf);
}

function createMockWebGpu() {
  const createdRenderPipelines = [];
  const createdComputePipelines = [];
  const createdPipelineLayouts = [];
  const createdBindGroupLayouts = [];

  const device = {
    features: new Set(),
    limits: {
      maxBindGroups: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxStorageBuffersPerShaderStage: 8,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
      maxStorageTexturesPerShaderStage: 4,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    createShaderModule(desc) {
      return { __kind: 'GPUShaderModule', code: desc.code || '' };
    },
    createBindGroupLayout(desc) {
      const bgl = { __kind: 'GPUBindGroupLayout', desc };
      createdBindGroupLayouts.push(bgl);
      return bgl;
    },
    createPipelineLayout(desc) {
      const pl = { __kind: 'GPUPipelineLayout', desc };
      createdPipelineLayouts.push(pl);
      return pl;
    },
    createRenderPipeline(desc) {
      const pipe = {
        __kind: 'GPURenderPipeline',
        desc,
        getBindGroupLayout() {
          return { __kind: 'autoBgl' };
        },
      };
      createdRenderPipelines.push(pipe);
      return pipe;
    },
    createComputePipeline(desc) {
      const pipe = {
        __kind: 'GPUComputePipeline',
        desc,
        getBindGroupLayout() {
          return { __kind: 'autoBgl' };
        },
      };
      createdComputePipelines.push(pipe);
      return pipe;
    },
    createBuffer(desc) {
      return { __kind: 'GPUBuffer', size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      return {
        __kind: 'GPUTexture',
        desc,
        createView() {
          return { __kind: 'GPUTextureView' };
        },
        destroy() {},
      };
    },
    createSampler(desc) {
      return { __kind: 'GPUSampler', desc };
    },
    createBindGroup(desc) {
      return { __kind: 'GPUBindGroup', desc };
    },
    createCommandEncoder() {
      return {
        finish() {
          return { __kind: 'GPUCommandBuffer' };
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
      return {
        createView() {
          return { __kind: 'GPUTextureView' };
        },
      };
    },
  };

  return {
    device,
    ctx,
    createdRenderPipelines,
    createdComputePipelines,
    createdPipelineLayouts,
    createdBindGroupLayouts,
  };
}

test('parseWgslGroup0Bindings treats bare var<storage> as read-only-storage per WGSL spec', () => {
  const wgsl = [
    '@group(0) @binding(0) var<uniform> cb0: vec4<f32>;',
    '@group(0) @binding(3) var<storage> ro_implicit: array<u32>;',
    '@group(0) @binding(4) var< storage > ro_spaced: array<u32>;',
    '@group(0) @binding(5) var<storage, read> ro_explicit: array<u32>;',
    '@group(0) @binding(6) var<storage, read_write> rw_buf: array<u32>;',
    '@group(0) @binding(7) var<storage, write> wo_buf: array<u32>;',
    '@group(0) @binding(8) var<STORAGE, READ_WRITE> rw_upper: array<u32>;',
    '@compute @workgroup_size(1)',
    'fn cs_main() {',
    '  let v = cb0.x + f32(ro_implicit[0] + ro_spaced[0] + ro_explicit[0]);',
    '  rw_buf[0] = u32(v);',
    '  wo_buf[0] = u32(v);',
    '  rw_upper[0] = u32(v);',
    '}',
  ].join('\n');

  assert.deepEqual(parseWgslGroup0Bindings(wgsl), [
    { binding: 0, kind: 'uniform' },
    { binding: 3, kind: 'read-only-storage' },
    { binding: 4, kind: 'read-only-storage' },
    { binding: 5, kind: 'read-only-storage' },
    { binding: 6, kind: 'storage' },
    { binding: 7, kind: 'storage' },
    { binding: 8, kind: 'storage' },
  ]);
});

test('isExplicitLayoutCompatibleWithWgsl accepts bare var<storage> patterns with read-only-storage explicit layouts', () => {
  // Pattern 1 (15690-style): VS bare var<storage>@3 + empty PS
  const vs15690 = [
    '@group(0) @binding(3) var<storage> verts: array<vec4<f32>>;',
    '@vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {',
    '  return verts[idx];',
    '}',
  ].join('\n');
  const psEmpty = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';

  const merged15690 = mergeWgslGroup0Bindings(
    parseWgslGroup0Bindings(vs15690),
    parseWgslGroup0Bindings(psEmpty)
  );
  assert.deepEqual(merged15690, [{ binding: 3, kind: 'read-only-storage' }]);
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 3, visibility: 0x1, buffer: { type: 'read-only-storage' } }],
      merged15690
    ),
    true
  );

  // Pattern 2 (25875-style): VS bare var<storage>@3 + PS texture@129, sampler@130
  const ps25875 = [
    '@group(0) @binding(129) var tex0: texture_2d<f32>;',
    '@group(0) @binding(130) var smp0: sampler;',
    '@fragment fn fs_main() -> @location(0) vec4<f32> {',
    '  return textureSample(tex0, smp0, vec2<f32>(0.5));',
    '}',
  ].join('\n');
  const merged25875 = mergeWgslGroup0Bindings(
    parseWgslGroup0Bindings(vs15690),
    parseWgslGroup0Bindings(ps25875)
  );
  assert.deepEqual(merged25875, [
    { binding: 3, kind: 'read-only-storage' },
    { binding: 129, kind: 'texture', viewDimension: '2d' },
    { binding: 130, kind: 'sampler' },
  ]);
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [
        { binding: 3, visibility: 0x1, buffer: { type: 'read-only-storage' } },
        { binding: 129, visibility: 0x2, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 130, visibility: 0x2, sampler: { type: 'filtering' } },
      ],
      merged25875
    ),
    true
  );

  // Pattern 3 (25869-style): VS uniform@0 + bare var<storage>@3 + empty PS
  const vs25869 = [
    'struct Cb0 { scale: vec4<f32> };',
    '@group(0) @binding(0) var<uniform> cb0: Cb0;',
    '@group(0) @binding(3) var<storage> verts: array<vec4<f32>>;',
    '@vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {',
    '  return verts[idx] * cb0.scale;',
    '}',
  ].join('\n');
  const merged25869 = mergeWgslGroup0Bindings(
    parseWgslGroup0Bindings(vs25869),
    parseWgslGroup0Bindings(psEmpty)
  );
  assert.deepEqual(merged25869, [
    { binding: 0, kind: 'uniform' },
    { binding: 3, kind: 'read-only-storage' },
  ]);
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [
        { binding: 0, visibility: 0x1, buffer: { type: 'uniform', minBindingSize: 16 } },
        { binding: 3, visibility: 0x1, buffer: { type: 'read-only-storage' } },
      ],
      merged25869
    ),
    true
  );

  // Negative check: writable var<storage, read_write> must still be rejected by a read-only-storage layout.
  const fsWritable = [
    '@group(0) @binding(3) var<storage, read_write> out_buf: array<u32>;',
    '@fragment fn fs_main() -> @location(0) vec4<f32> { out_buf[0] = 1u; return vec4<f32>(1.0); }',
  ].join('\n');
  const mergedUpgraded = mergeWgslGroup0Bindings(
    parseWgslGroup0Bindings(vs15690),
    parseWgslGroup0Bindings(fsWritable)
  );
  assert.deepEqual(mergedUpgraded, [{ binding: 3, kind: 'storage' }]);
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 3, visibility: 0x3, buffer: { type: 'read-only-storage' } }],
      mergedUpgraded
    ),
    false
  );
});

test('CreateRenderPipeline2 and CreateComputePipeline2 keep explicit layouts for bare var<storage> without layout:auto fallback', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  const vsRo3 = [
    '@group(0) @binding(3) var<storage> verts: array<vec4<f32>>;',
    '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {',
    '  return verts[i];',
    '}',
  ].join('\n');
  const vsCb0Ro3 = [
    'struct Cb0 { m: vec4<f32> };',
    '@group(0) @binding(0) var<uniform> cb0: Cb0;',
    '@group(0) @binding(3) var<storage> verts: array<vec4<f32>>;',
    '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {',
    '  return verts[i] * cb0.m;',
    '}',
  ].join('\n');
  const psEmpty = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  const psTexSmp = [
    '@group(0) @binding(129) var tex0: texture_2d<f32>;',
    '@group(0) @binding(130) var smp0: sampler;',
    '@fragment fn fs_main() -> @location(0) vec4<f32> {',
    '  return textureSample(tex0, smp0, vec2<f32>(0.5));',
    '}',
  ].join('\n');
  const csRo3 = [
    '@group(0) @binding(3) var<storage> src_data: array<u32>;',
    '@group(0) @binding(4) var<storage, read_write> dst_data: array<u32>;',
    '@compute @workgroup_size(1)',
    'fn cs_main() { dst_data[0] = src_data[0]; }',
  ].join('\n');

  const stream = concatBytes(
    createShaderModulePacket(1, 0, vsRo3),
    createShaderModulePacket(2, 1, psEmpty),
    createShaderModulePacket(3, 1, psTexSmp),
    createShaderModulePacket(4, 0, vsCb0Ro3),
    createShaderModulePacket(5, 2, csRo3),
    // BGL 100 / PL 161: binding 3 read-only-storage (15690 pattern)
    createBindGroupLayoutPacket(100, [{ binding: 3, visibility: 0x1, type: 0, subtype: 2 }]),
    createPipelineLayoutPacket(161, [100]),
    createRenderPipeline2Packet(15690, 1, 2, 161),
    // BGL 101 / PL 157: binding 3 read-only-storage + 129 texture + 130 sampler (25875 pattern)
    createBindGroupLayoutPacket(101, [
      { binding: 3, visibility: 0x1, type: 0, subtype: 2 },
      { binding: 129, visibility: 0x2, type: 2, subtype: 0, dimension: 2 },
      { binding: 130, visibility: 0x2, type: 1, subtype: 0 },
    ]),
    createPipelineLayoutPacket(157, [101]),
    createRenderPipeline2Packet(25875, 1, 3, 157),
    // BGL 102 / PL 13: binding 0 uniform + binding 3 read-only-storage (25869 pattern)
    createBindGroupLayoutPacket(102, [
      { binding: 0, visibility: 0x1, type: 0, subtype: 0, minBindingSize: 16 },
      { binding: 3, visibility: 0x1, type: 0, subtype: 2 },
    ]),
    createPipelineLayoutPacket(13, [102]),
    createRenderPipeline2Packet(25869, 4, 2, 13),
    // BGL 103 / PL 14: compute binding 3 read-only-storage + binding 4 writable storage
    createBindGroupLayoutPacket(103, [
      { binding: 3, visibility: 0x4, type: 0, subtype: 2 },
      { binding: 4, visibility: 0x4, type: 0, subtype: 1 },
    ]),
    createPipelineLayoutPacket(14, [103]),
    createComputePipeline2Packet(26000, 5, 14)
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);

  assert.equal(gpu.createdRenderPipelines.length, 3);
  assert.equal(gpu.createdRenderPipelines[0].desc.layout, handler.pipelineLayouts.get(161));
  assert.equal(gpu.createdRenderPipelines[1].desc.layout, handler.pipelineLayouts.get(157));
  assert.equal(gpu.createdRenderPipelines[2].desc.layout, handler.pipelineLayouts.get(13));
  assert.equal(gpu.createdComputePipelines.length, 1);
  assert.equal(gpu.createdComputePipelines[0].desc.layout, handler.pipelineLayouts.get(14));

  assert.equal(handler.telemetry.autoLayoutFallbacks, 0);
  assert.equal(handler.telemetry.rootSigGroup0Layouts, 4);
  assert.equal(handler.renderPipelineAutoLayoutMeta.size, 0);
  assert.equal(handler.computePipelineMeta.get(26000).autoLayoutRemap, false);
  assert.equal(
    handler.getTelemetry().warnings.some((w) => /incompatible with WGSL @group\(0\)/.test(w)),
    false
  );
});
