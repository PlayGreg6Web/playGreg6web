import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const WORKERS_DIR = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../web/workers');

const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { TEXTURE_FORMAT_NAMES } = require('../web/workers/wgpu_enum_tables.js');
function formatCodeOf(name) {
  const code = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(code >= 0, `unknown texture format: ${name}`);
  return code;
}
const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');
const wgslCompat = require('../web/workers/pipeline_wgsl_compat.js');
const pipelineCacheMod = require('../web/workers/pipeline_cache.js');

const {
  stripWgslComments,
  wgslDeclaresGroup0,
  findWgslStageEntryPoints,
  parseWgslFragmentOutputLocations,
  parseWgslBindingsByGroup,
  parseWgslGroupBindings,
  parseWgslGroup0Bindings,
  parseWgslBufferMinBindingSizes,
  mergeWgslGroup0Bindings,
  mergeWgslBindingsByGroup,
  isExplicitLayoutCompatibleWithWgsl,
  isExplicitPipelineLayoutCompatibleWithWgsl,
} = pipelineCodec;

const {
  parseInterstageInterface,
  analyzeInterstageCompatibility,
  patchInterstageWgsl,
  getColorTargetExpectedOutput,
  parseFragmentOutputs,
  analyzeFragmentTargetCompatibility,
  patchFragmentTargetsWgsl,
} = wgslCompat;

const { WebGpuPipelineCache } = pipelineCacheMod;

function assertBalancedWgsl(code, label = 'wgsl') {
  const stack = [];
  const pairs = { '(': ')', '{': '}', '[': ']' };
  for (let i = 0; i < code.length; i += 1) {
    const ch = code[i];
    if (pairs[ch]) {
      stack.push(pairs[ch]);
    } else if (ch === ')' || ch === '}' || ch === ']') {
      assert.equal(stack.pop(), ch, `${label}: unmatched closing ${ch} at offset ${i}`);
    }
  }
  assert.equal(stack.length, 0, `${label}: unclosed delimiters: ${stack.join('')}`);
}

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
    dv.setUint32(base + 4, e.visibility ?? 0x4, true);
    dv.setUint8(base + 8, e.type ?? 0); // 0=buffer, 1=sampler, 2=texture, 3=storageTexture
    dv.setUint8(base + 9, e.subtype ?? 0);
    dv.setUint8(base + 10, e.dimension ?? 0); // 1=1d, 2=2d, 3=2d-array, 4=cube, 5=cube-array, 6=3d
    dv.setUint8(base + 11, e.flags ?? 0); // bit 0=dynamic, bit 1=multisampled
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

function createRenderPipeline2Packet(id, vsId, fsId, layoutId, targetSpecs = [{ format: 'rgba8unorm', writeMask: 0x0f }]) {
  const buf = new Uint8Array(16 + 376);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, vsId, true);
  dv.setUint32(8, fsId, true);
  dv.setUint32(12, layoutId, true);
  const k = 16;
  dv.setUint32(k + 20, targetSpecs.length, true);
  for (let i = 0; i < targetSpecs.length; i += 1) {
    const spec = targetSpecs[i];
    if (!spec) {
      buf.set([0, 0, 0, 0], k + 24 + i * 12);
      continue;
    }
    const fmtCode = typeof spec.format === 'number' ? spec.format : formatCodeOf(spec.format);
    buf.set([fmtCode, 0, spec.writeMask !== undefined ? spec.writeMask : 0x0f, 0], k + 24 + i * 12);
  }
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
  const createdShaderModules = [];
  const device = {
    features: new Set(['rg11b10ufloat-renderable', 'bgra8unorm-storage', 'float32-filterable']),
    limits: {
      maxBindGroups: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxStorageBuffersPerShaderStage: 16,
      maxSampledTexturesPerShaderStage: 32,
      maxSamplersPerShaderStage: 16,
      maxStorageTexturesPerShaderStage: 8,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    createShaderModule(desc) {
      const mod = { __kind: 'GPUShaderModule', label: desc.label || '', code: desc.code || '' };
      createdShaderModules.push(mod);
      return mod;
    },
    createBindGroupLayout(desc) {
      return { __kind: 'GPUBindGroupLayout', desc };
    },
    createPipelineLayout(desc) {
      return { __kind: 'GPUPipelineLayout', desc };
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
    queue: { submit() {}, writeBuffer() {} },
  };
  const ctx = {
    configure() {},
    getCurrentTexture() {
      return { createView() { return { __kind: 'GPUTextureView' }; } };
    },
  };
  return { device, ctx, createdRenderPipelines, createdComputePipelines, createdShaderModules };
}

// ============================================================================
// 1. All 3D WGSL texture, storage texture, depth, sampler, buffer & group-3 types
// ============================================================================

test('3D WGSL parser extracts all 3D texture/depth/multisampled/storage/sampler types and group-3 ro_pack/st_spill/rt_arena accurately', () => {
  const wgsl3d = [
    '// @group(0) @binding(99) var<uniform> fake_commented: vec4<f32>;',
    '/* outer /* nested @group(0) @binding(98) var t_nested: texture_cube<f32>; */ end */',
    'struct Params { m: mat4x4<f32>, v: vec4<f32> };',
    '@group(0u,) @binding(0u,) var<uniform> u_params: Params;',
    '@group(0) @binding(1) var<storage> ro_implicit: array<u32>;',
    '@group(0) @binding(2) var<storage, read,> ro_explicit: array<u32>;',
    '@group(0) @binding(3) var<storage, read_write> rw_buf: array<atomic<u32>>;',
    '@group(0) @binding(4) var t_cube: texture_cube<f32>;',
    '@group(0) @binding(5) var t_cube_arr: texture_cube_array<f32>;',
    '@group(0) @binding(6) var t_3d: texture_3d<f32>;',
    '@group(0) @binding(7) var t_2d_arr: texture_2d_array<f32>;',
    '@group(0) @binding(8) var t_depth_2d: texture_depth_2d;',
    '@group(0) @binding(9) var t_depth_arr: texture_depth_2d_array;',
    '@group(0) @binding(10) var t_depth_cube: texture_depth_cube;',
    '@group(0) @binding(11) var t_depth_cube_arr: texture_depth_cube_array;',
    '@group(0) @binding(12) var t_msaa: texture_multisampled_2d<f32>;',
    '@group(0) @binding(13) var t_depth_msaa: texture_depth_multisampled_2d;',
    '@group(0) @binding(14) var t_uint_3d: texture_3d<u32>;',
    '@group(0) @binding(15) var t_sint_2d: texture_2d<i32>;',
    '@group(0) @binding(16) var st_2d_w: texture_storage_2d<rgba16float, write>;',
    '@group(0) @binding(17) var st_2d_rw: texture_storage_2d<r32uint, read_write>;',
    '@group(0) @binding(18) var st_2d_r: texture_storage_2d<rgba8unorm, read>;',
    '@group(0) @binding(19) var st_3d_w: texture_storage_3d<rgba16float, write>;',
    '@group(0) @binding(20) var st_3d_rw: texture_storage_3d<r32uint, read_write>;',
    '@group(0) @binding(21) var smp_lin: sampler;',
    '@binding(22u) @group(0u) var smp_cmp: sampler_comparison;',
    '@group(0) @binding(23) var dead_cube: texture_cube<f32>;',
    '@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;',
    '@group(3) @binding(6) var<storage, read_write> pg6_st_spill: array<atomic<u32>>;',
    '@group(3) @binding(16) var<storage, read_write> pg6_arena0: array<u32>;',
    '@group(3) @binding(20) var<storage> pg6_arena_dir: array<u32>;',
    '',
    'fn pg6_ro_pack_u32(slot: u32, idx: u32) -> u32 { return pg6_ro_pack[slot * 2u + idx]; }',
    '',
    '@compute @workgroup_size(8, 8, 1)',
    'fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {',
    '  let p = u_params.v.x + f32(ro_implicit[0] + ro_explicit[0] + pg6_ro_pack_u32(0u, 0u));',
    '  atomicStore(&rw_buf[0], u32(p));',
    '  atomicStore(&pg6_st_spill[0], pg6_arena_dir[0]);',
    '  pg6_arena0[0] = 1u;',
    '  let c0 = textureSampleLevel(t_cube, smp_lin, vec3<f32>(1.0), 0.0);',
    '  let c1 = textureSampleLevel(t_cube_arr, smp_lin, vec3<f32>(1.0), 0, 0.0);',
    '  let c2 = textureSampleLevel(t_3d, smp_lin, vec3<f32>(0.5), 0.0);',
    '  let c3 = textureSampleLevel(t_2d_arr, smp_lin, vec2<f32>(0.5), 0, 0.0);',
    '  let d0 = textureSampleCompareLevel(t_depth_2d, smp_cmp, vec2<f32>(0.5), 0.5);',
    '  let d1 = textureSampleCompareLevel(t_depth_arr, smp_cmp, vec2<f32>(0.5), 0, 0.5);',
    '  let d2 = textureSampleCompareLevel(t_depth_cube, smp_cmp, vec3<f32>(1.0), 0.5);',
    '  let d3 = textureSampleCompareLevel(t_depth_cube_arr, smp_cmp, vec3<f32>(1.0), 0, 0.5);',
    '  let m0 = textureLoad(t_msaa, vec2<i32>(0), 0);',
    '  let m1 = textureLoad(t_depth_msaa, vec2<i32>(0), 0);',
    '  let u0 = textureLoad(t_uint_3d, vec3<i32>(0), 0);',
    '  let i0 = textureLoad(t_sint_2d, vec2<i32>(0), 0);',
    '  let r0 = textureLoad(st_2d_r, vec2<i32>(0));',
    '  let rw0 = textureLoad(st_2d_rw, vec2<i32>(0));',
    '  let rw3 = textureLoad(st_3d_rw, vec3<i32>(0));',
    '  textureStore(st_2d_w, vec2<i32>(0), c0 + c1 + c2 + c3 + m0 + r0 + vec4<f32>(d0 + d1 + d2 + d3 + m1));',
    '  textureStore(st_2d_rw, vec2<i32>(0), rw0 + u0 + vec4<u32>(u32(i0.x)));',
    '  textureStore(st_3d_w, vec3<i32>(0), c2);',
    '  textureStore(st_3d_rw, vec3<i32>(0), rw3);',
    '}',
  ].join('\n');

  assert.equal(wgslDeclaresGroup0(wgsl3d), true);
  assert.equal(wgslDeclaresGroup0('// @group(0) @binding(0) var<uniform> x: vec4<f32>;'), false);
  assert.equal(wgslDeclaresGroup0('@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;'), false);

  const g0 = parseWgslGroup0Bindings(wgsl3d);
  assert.deepEqual(g0, [
    { binding: 0, kind: 'uniform' },
    { binding: 1, kind: 'read-only-storage' },
    { binding: 2, kind: 'read-only-storage' },
    { binding: 3, kind: 'storage' },
    { binding: 4, kind: 'texture', viewDimension: 'cube' },
    { binding: 5, kind: 'texture', viewDimension: 'cube-array' },
    { binding: 6, kind: 'texture', viewDimension: '3d' },
    { binding: 7, kind: 'texture', viewDimension: '2d-array' },
    { binding: 8, kind: 'texture', viewDimension: '2d', sampleType: 'depth' },
    { binding: 9, kind: 'texture', viewDimension: '2d-array', sampleType: 'depth' },
    { binding: 10, kind: 'texture', viewDimension: 'cube', sampleType: 'depth' },
    { binding: 11, kind: 'texture', viewDimension: 'cube-array', sampleType: 'depth' },
    { binding: 12, kind: 'texture', viewDimension: '2d', multisampled: true },
    { binding: 13, kind: 'texture', viewDimension: '2d', multisampled: true, sampleType: 'depth' },
    { binding: 14, kind: 'texture', viewDimension: '3d', sampleType: 'uint' },
    { binding: 15, kind: 'texture', viewDimension: '2d', sampleType: 'sint' },
    { binding: 16, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'rgba16float' },
    { binding: 17, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'r32uint', storageAccess: 'read-write' },
    { binding: 18, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'rgba8unorm', storageAccess: 'read-only' },
    { binding: 19, kind: 'storage-texture', viewDimension: '3d', storageFormat: 'rgba16float' },
    { binding: 20, kind: 'storage-texture', viewDimension: '3d', storageFormat: 'r32uint', storageAccess: 'read-write' },
    { binding: 21, kind: 'sampler' },
    { binding: 22, kind: 'sampler', comparison: true },
  ]);

  const g3 = parseWgslGroupBindings(wgsl3d, 3);
  assert.deepEqual(g3, [
    { binding: 5, kind: 'read-only-storage' },
    { binding: 6, kind: 'storage' },
    { binding: 16, kind: 'storage' },
    { binding: 20, kind: 'read-only-storage' },
  ]);

  const minSizes = parseWgslBufferMinBindingSizes(wgsl3d);
  assert.equal(minSizes.get(0), 80, 'Params = mat4x4<f32>(64) + vec4<f32>(16) = 80B');
  assert.equal(minSizes.get(1), 4, 'array<u32> min binding size = 4B');
  assert.equal(minSizes.get(3), 4, 'array<atomic<u32>> min binding size = 4B');
});

// ============================================================================
// 2. Explicit-layout compatibility: zero false layout:'auto' + exact 3D checks
// ============================================================================

test('isExplicitLayoutCompatibleWithWgsl enforces 3D viewDimension, multisampled, storageTexture access/format/dim, and sampler_comparison', () => {
  const full3dEntries = [
    { binding: 4, texture: { sampleType: 'float', viewDimension: 'cube' } },
    { binding: 5, texture: { sampleType: 'float', viewDimension: 'cube-array' } },
    { binding: 6, texture: { sampleType: 'float', viewDimension: '3d' } },
    { binding: 7, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 9, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
    { binding: 12, texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: true } },
    { binding: 13, texture: { sampleType: 'depth', viewDimension: '2d', multisampled: true } },
    { binding: 16, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } },
    { binding: 17, storageTexture: { access: 'read-write', format: 'r32uint', viewDimension: '2d' } },
    { binding: 18, storageTexture: { access: 'read-only', format: 'rgba8unorm', viewDimension: '2d' } },
    { binding: 19, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } },
    { binding: 20, storageTexture: { access: 'read-write', format: 'r32uint', viewDimension: '3d' } },
    { binding: 21, sampler: { type: 'filtering' } },
    { binding: 22, sampler: { type: 'comparison' } },
  ];

  const matchingWgsl = [
    { binding: 4, kind: 'texture', viewDimension: 'cube' },
    { binding: 5, kind: 'texture', viewDimension: 'cube-array' },
    { binding: 6, kind: 'texture', viewDimension: '3d' },
    { binding: 7, kind: 'texture', viewDimension: '2d-array' },
    { binding: 9, kind: 'texture', viewDimension: '2d-array', sampleType: 'depth' },
    { binding: 12, kind: 'texture', viewDimension: '2d', multisampled: true },
    { binding: 13, kind: 'texture', viewDimension: '2d', multisampled: true, sampleType: 'depth' },
    { binding: 16, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'rgba16float' },
    { binding: 17, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'r32uint', storageAccess: 'read-write' },
    { binding: 18, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'rgba8unorm', storageAccess: 'read-only' },
    { binding: 19, kind: 'storage-texture', viewDimension: '3d', storageFormat: 'rgba16float' },
    { binding: 20, kind: 'storage-texture', viewDimension: '3d', storageFormat: 'r32uint', storageAccess: 'read-write' },
    { binding: 21, kind: 'sampler' },
    { binding: 22, kind: 'sampler', comparison: true },
  ];

  assert.equal(isExplicitLayoutCompatibleWithWgsl(full3dEntries, matchingWgsl), true);

  // Regular sampler must also accept non-filtering layout (zero false layout:'auto').
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, sampler: { type: 'non-filtering' } }],
      [{ binding: 0, kind: 'sampler' }]
    ),
    true
  );

  // Texture viewDimension mismatches must be rejected.
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, texture: { sampleType: 'float', viewDimension: '2d' } }],
      [{ binding: 0, kind: 'texture', viewDimension: 'cube' }]
    ),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, texture: { sampleType: 'float', viewDimension: 'cube' } }],
      [{ binding: 0, kind: 'texture', viewDimension: 'cube-array' }]
    ),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, texture: { sampleType: 'float', viewDimension: '2d' } }],
      [{ binding: 0, kind: 'texture', viewDimension: '3d' }]
    ),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, texture: { sampleType: 'depth', viewDimension: '2d' } }],
      [{ binding: 0, kind: 'texture', viewDimension: '2d-array', sampleType: 'depth' }]
    ),
    false
  );

  // Multisampled mismatches must be rejected in both directions.
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false } }],
      [{ binding: 0, kind: 'texture', viewDimension: '2d', multisampled: true }]
    ),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: true } }],
      [{ binding: 0, kind: 'texture', viewDimension: '2d' }]
    ),
    false
  );

  // Storage texture viewDimension, format, and access mismatches must be rejected.
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } }],
      [{ binding: 0, kind: 'storage-texture', viewDimension: '3d', storageFormat: 'rgba16float' }]
    ),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '3d' } }],
      [{ binding: 0, kind: 'storage-texture', viewDimension: '3d', storageFormat: 'rgba16float' }]
    ),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, storageTexture: { access: 'write-only', format: 'r32uint', viewDimension: '3d' } }],
      [{ binding: 0, kind: 'storage-texture', viewDimension: '3d', storageFormat: 'r32uint', storageAccess: 'read-write' }]
    ),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } }],
      [{ binding: 0, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'rgba8unorm', storageAccess: 'read-only' }]
    ),
    false
  );

  // Sampler comparison mismatches must be rejected in both directions.
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, sampler: { type: 'filtering' } }],
      [{ binding: 0, kind: 'sampler', comparison: true }]
    ),
    false
  );
  assert.equal(
    isExplicitLayoutCompatibleWithWgsl(
      [{ binding: 0, sampler: { type: 'comparison' } }],
      [{ binding: 0, kind: 'sampler' }]
    ),
    false
  );
});

test('End-to-end CreateComputePipeline2 preserves explicit 4-group layout for 3D textures, depth-comparison sampler, 3D storage texture, ro_pack, and st_spill', () => {
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  const cs3dCode = [
    '@group(0) @binding(0) var t_cube_arr: texture_cube_array<f32>;',
    '@group(0) @binding(1) var t_depth_arr: texture_depth_2d_array;',
    '@group(0) @binding(2) var smp_cmp: sampler_comparison;',
    '@group(0) @binding(3) var st_3d: texture_storage_3d<rgba16float, write>;',
    '@group(0) @binding(4) var st_rw: texture_storage_3d<r32uint, read_write>;',
    '@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;',
    '@group(3) @binding(6) var<storage, read_write> pg6_st_spill: array<atomic<u32>>;',
    '@compute @workgroup_size(4, 4, 4)',
    'fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {',
    '  let s = textureSampleCompareLevel(t_depth_arr, smp_cmp, vec2<f32>(0.5), 0, 0.5);',
    '  let c = textureLoad(t_cube_arr, vec2<i32>(0), 0, 0);',
    '  let w = pg6_ro_pack[0u];',
    '  atomicStore(&pg6_st_spill[0u], w);',
    '  textureStore(st_3d, vec3<i32>(gid), c + vec4<f32>(s));',
    '  textureStore(st_rw, vec3<i32>(gid), vec4<u32>(w));',
    '}',
  ].join('\n');

  // Matching group 0 + group 3 explicit layouts (zero layout:'auto' fallbacks!)
  const stream = concatBytes(
    createShaderModulePacket(10, 2, cs3dCode),
    createBindGroupLayoutPacket(100, [
      { binding: 0, visibility: 0x4, type: 2, subtype: 0, dimension: 5 }, // texture cube-array float
      { binding: 1, visibility: 0x4, type: 2, subtype: 2, dimension: 3 }, // texture 2d-array depth
      { binding: 2, visibility: 0x4, type: 1, subtype: 2 }, // sampler comparison
      { binding: 3, visibility: 0x4, type: 3, subtype: 0, dimension: 6, storageFormat: formatCodeOf('rgba16float') }, // write-only 3d
      { binding: 4, visibility: 0x4, type: 3, subtype: 2, dimension: 6, storageFormat: formatCodeOf('r32uint') }, // read-write 3d
    ]),
    createBindGroupLayoutPacket(103, [
      { binding: 5, visibility: 0x4, type: 0, subtype: 2 }, // ro_pack read-only-storage
      { binding: 6, visibility: 0x4, type: 0, subtype: 1 }, // st_spill storage
    ]),
    createPipelineLayoutPacket(200, [100, 0, 0, 103]),
    createComputePipeline2Packet(300, 10, 200),
    // Also test a layout MISSING group 3 -> must detect incompatibility cleanly and fall back to layout:'auto'
    createPipelineLayoutPacket(201, [100]),
    createComputePipeline2Packet(301, 10, 201),
    // Also test a layout with WRONG st_spill buffer type (read-only-storage at @binding(6)) -> must detect cleanly
    createBindGroupLayoutPacket(104, [
      { binding: 5, visibility: 0x4, type: 0, subtype: 2 },
      { binding: 6, visibility: 0x4, type: 0, subtype: 2 }, // WRONG: read-only instead of writable storage
    ]),
    createPipelineLayoutPacket(202, [100, 0, 0, 104]),
    createComputePipeline2Packet(302, 10, 202)
  );

  processor.executeCommandBuffer(stream);
  assert.equal(handler.stats.errors, 0, handler.lastError);

  assert.equal(gpu.createdComputePipelines.length, 3);
  assert.equal(
    gpu.createdComputePipelines[0].desc.layout,
    handler.pipelineLayouts.get(200),
    'valid 3D compute + group-3 ro_pack/st_spill must keep explicit GPUPipelineLayout'
  );
  assert.equal(handler.computePipelineMeta.get(300).autoLayoutRemap, false);

  assert.equal(gpu.createdComputePipelines[1].desc.layout, 'auto', 'missing group-3 layout must fall back cleanly');
  assert.equal(handler.computePipelineMeta.get(301).autoLayoutRemap, true);

  assert.equal(gpu.createdComputePipelines[2].desc.layout, 'auto', 'read-only st_spill@6 mismatch must fall back cleanly');
  assert.equal(handler.computePipelineMeta.get(302).autoLayoutRemap, true);
  assert.equal(handler.telemetry.autoLayoutFallbacks, 2);
});

// ============================================================================
// 3. Linear-time performance on 1.5 MiB un-collapsed WGSL compute & fragment shaders
// ============================================================================

test('Un-collapsed 1.5 MiB 3D WGSL compute shader parses bindings, entry points, and min sizes in linear time with zero regex backtracking', () => {
  const header = [
    '// Auto-translated 1.5 MiB 3D compute shader fixture (#2419, #663)',
    '/* @group(0) @binding(99) var<uniform> commented_out: vec4<f32>; */',
    'struct SceneConstants { view_proj: mat4x4<f32>, inv_view_proj: mat4x4<f32>, sun_dir: vec4<f32> };',
    '@group(0) @binding(0) var<uniform> cb0: SceneConstants;',
    '@group(0) @binding(1) var<storage> ro_clusters: array<vec4<u32>>;',
    '@group(0) @binding(2) var t_env_cube: texture_cube_array<f32>;',
    '@group(0) @binding(3) var t_shadow_arr: texture_depth_2d_array;',
    '@group(0) @binding(4) var s_shadow_cmp: sampler_comparison;',
    '@group(0) @binding(5) var st_vol_fog: texture_storage_3d<rgba16float, write>;',
    '@group(0) @binding(6) var st_hi_z: texture_storage_2d<r32uint, read_write>;',
    '@group(0) @binding(7) var unused_tex_0: texture_3d<f32>;',
    '@group(0) @binding(8) var unused_tex_1: texture_cube<f32>;',
    '@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;',
    '@group(3) @binding(6) var<storage, read_write> pg6_st_spill: array<atomic<u32>>;',
    '',
    'fn pg6_ro_pack_u32(slot: u32, idx: u32) -> u32 { return pg6_ro_pack[slot * 2u + idx]; }',
    '',
    '@compute @workgroup_size(8, 8, 1)',
    'fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {',
    '  var acc: vec4<f32> = cb0.sun_dir;',
    '  let c0 = ro_clusters[gid.x];',
    '  let p0 = pg6_ro_pack_u32(0u, gid.x);',
    '  // Member access `.unused_tex_0` must NOT count as a static reference!',
    '  // @group(0) @binding(77) var<uniform> in_body_comment: vec4<f32>;',
  ].join('\n');

  // Repeat ~20,000 lines (~1.5 MiB) of realistic Naga SSA arithmetic + nested blocks.
  const blockLine = '  { let _v = fma(acc.x, 1.0001, f32(c0.x ^ p0)); acc = vec4<f32>(_v, acc.y + 0.5, acc.z, 1.0); }\n';
  const targetBodyBytes = 1536 * 1024;
  const repeatCount = Math.ceil(targetBodyBytes / blockLine.length);
  const footer = [
    '  let env = textureLoad(t_env_cube, vec2<i32>(0), 0, 0);',
    '  let sh = textureSampleCompareLevel(t_shadow_arr, s_shadow_cmp, vec2<f32>(0.5), 0, 0.5);',
    '  textureStore(st_vol_fog, vec3<i32>(gid), acc + env + vec4<f32>(sh));',
    '  textureStore(st_hi_z, vec2<i32>(gid.xy), vec4<u32>(c0.x));',
    '  atomicStore(&pg6_st_spill[0u], p0);',
    '}',
  ].join('\n');

  const bigComputeWgsl = `${header}\n${blockLine.repeat(repeatCount)}${footer}\n`;
  assert.ok(bigComputeWgsl.length >= 1.5 * 1024 * 1024, `expected >= 1.5 MiB WGSL, got ${bigComputeWgsl.length}`);

  const t0 = performance.now();
  const byGroup = parseWgslBindingsByGroup(bigComputeWgsl);
  const eps = findWgslStageEntryPoints(bigComputeWgsl, 'compute');
  const minSizes = parseWgslBufferMinBindingSizes(bigComputeWgsl);
  const elapsedMs = performance.now() - t0;

  assert.deepEqual([...eps], ['cs_main']);
  assert.deepEqual(byGroup.get(0), [
    { binding: 0, kind: 'uniform' },
    { binding: 1, kind: 'read-only-storage' },
    { binding: 2, kind: 'texture', viewDimension: 'cube-array' },
    { binding: 3, kind: 'texture', viewDimension: '2d-array', sampleType: 'depth' },
    { binding: 4, kind: 'sampler', comparison: true },
    { binding: 5, kind: 'storage-texture', viewDimension: '3d', storageFormat: 'rgba16float' },
    { binding: 6, kind: 'storage-texture', viewDimension: '2d', storageFormat: 'r32uint', storageAccess: 'read-write' },
  ]);
  assert.deepEqual(byGroup.get(3), [
    { binding: 5, kind: 'read-only-storage' },
    { binding: 6, kind: 'storage' },
  ]);
  assert.equal(minSizes.get(0), 144, 'SceneConstants = 64 + 64 + 16 = 144B');
  assert.equal(minSizes.get(1), 16, 'array<vec4<u32>> stride = 16B');
  assert.ok(
    elapsedMs < 500,
    `1.5 MiB compute WGSL scan took ${elapsedMs.toFixed(1)} ms (expected fast linear-time scan < 500 ms)`
  );

  // Also verify 1.5 MiB fragment shader interstage + MRT output parsing runs fast via indexOf delimiter jumping.
  const bigFragWgsl = [
    'struct FragIn { @location(0) uv: vec4<f32>, @location(1) @interpolate(flat) mat_id: u32 }',
    'struct PsOut { @location(0) color: vec4<f32>, @location(2) mat: vec4<u32> }',
    '@fragment fn fs_main(in_v: FragIn) -> PsOut {',
    '  var acc: vec4<f32> = in_v.uv;',
    '  let c0 = vec4<u32>(in_v.mat_id);',
    '  let p0 = in_v.mat_id;',
    blockLine.repeat(repeatCount),
    '  return PsOut(acc, vec4<u32>(in_v.mat_id));',
    '}',
  ].join('\n');
  const tf0 = performance.now();
  const fragIface = parseInterstageInterface(bigFragWgsl, 'fragment', 'fs_main');
  const fragOuts = parseFragmentOutputs(bigFragWgsl, 'fs_main');
  const fragLocs = parseWgslFragmentOutputLocations(bigFragWgsl, 'fs_main');
  const fragElapsedMs = performance.now() - tf0;

  assert.ok(fragIface && fragIface.locations.size === 2);
  assert.ok(fragOuts && fragOuts.locations.size === 2);
  assert.deepEqual([...fragLocs].sort((a, b) => a - b), [0, 2]);
  assert.ok(
    fragElapsedMs < 500,
    `1.5 MiB fragment WGSL parse took ${fragElapsedMs.toFixed(1)} ms (expected fast linear-time scan < 500 ms)`
  );
});

// ============================================================================
// 4. Interstage VS->FS integer @interpolate(flat), rect_list_expanded, & MRT targets
// ============================================================================

test('Interstage compat detects and patches missing @interpolate(flat) on integer PS inputs (and combined VS+PS) cleanly', () => {
  const vsValidFlat = [
    'struct VsOut {',
    '    @builtin(position) pos: vec4<f32>,',
    '    @location(0) uv: vec4<f32>,',
    '    @location(1) @interpolate(flat) mat_id: vec4<u32>,',
    '}',
    '@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {',
    '    var o: VsOut;',
    '    o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);',
    '    o.uv = vec4<f32>(0.5);',
    '    o.mat_id = vec4<u32>(vid);',
    '    return o;',
    '}',
  ].join('\n');

  const psIntMissingFlat = [
    'struct FragIn {',
    '    @location(0) uv: vec4<f32>,',
    '    @location(1) mat_id: vec4<u32>,',
    '}',
    '@fragment fn fs_main(inp: FragIn) -> @location(0) vec4<f32> {',
    '    return inp.uv + vec4<f32>(f32(inp.mat_id.x));',
    '}',
  ].join('\n');

  // Case A: VS already has @interpolate(flat), PS integer input is missing @interpolate(flat).
  const analysisA = analyzeInterstageCompatibility(vsValidFlat, psIntMissingFlat);
  assert.equal(analysisA.compatible, false);
  assert.equal(analysisA.needsPatch, true);
  assert.equal(analysisA.psIntegerFlatFixes.length, 1);
  assert.equal(analysisA.psIntegerFlatFixes[0].location, 1);

  const patchA = patchInterstageWgsl(vsValidFlat, psIntMissingFlat);
  assert.equal(patchA.patched, true);
  assert.equal(patchA.patchedStage, 'fragment');
  assert.equal(patchA.vsCode, vsValidFlat, 'already-valid VS must not be touched when only PS lacks flat');
  assert.equal(patchA.psIntegerFlatFixes, 1);
  assertBalancedWgsl(patchA.psCode, 'patched ps integer flat');
  assert.match(patchA.psCode, /@location\(1\)\s+@interpolate\(flat\)\s+mat_id:\s*vec4<u32>/);
  assert.equal(analyzeInterstageCompatibility(patchA.vsCode, patchA.psCode).compatible, true);

  // Case B: BOTH VS and PS integer @location(1) lack @interpolate(flat).
  const vsIntMissingFlat = vsValidFlat.replace('@location(1) @interpolate(flat) mat_id', '@location(1) mat_id');
  const patchB = patchInterstageWgsl(vsIntMissingFlat, psIntMissingFlat);
  assert.equal(patchB.patched, true);
  assert.equal(patchB.patchedStage, 'both');
  assert.equal(patchB.psIntegerFlatFixes, 1);
  assertBalancedWgsl(patchB.vsCode, 'patched both vs');
  assertBalancedWgsl(patchB.psCode, 'patched both ps');
  assert.equal(analyzeInterstageCompatibility(patchB.vsCode, patchB.psCode).compatible, true);

  // Case C: WebGpuPipelineCache end-to-end compiles and caches the patched PS module.
  const gpu = createMockWebGpu();
  const cache = new WebGpuPipelineCache({ device: gpu.device });
  const vsMod = { label: 'wgpk:vertex:0x000000000000a001' };
  const psMod = { label: 'wgpk:fragment:0x000000000000b001' };
  cache.registerShaderModule(vsMod, '0x000000000000a001', vsValidFlat);
  cache.registerShaderModule(psMod, '0x000000000000b001', psIntMissingFlat);
  const pipe = cache.getOrCreateRenderPipeline({
    layout: 'auto',
    vertex: { module: vsMod, entryPoint: 'vs_main' },
    fragment: { module: psMod, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm' }] },
  });
  assert.ok(pipe);
  assert.equal(gpu.createdShaderModules.length, 1);
  assert.match(gpu.createdShaderModules[0].code, /@location\(1\)\s+@interpolate\(flat\)\s+mat_id:\s*vec4<u32>/);
});

test('rect_list_expanded vertex shaders (positional VsOut ctor + BarePosition) patch cleanly across flat, missing locations, and type mismatches', () => {
  const rectListStructVs = [
    'struct VsOut {',
    '    @builtin(position) position: vec4<f32>,',
    '    @location(0) uv: vec4<f32>,',
    '}',
    'fn pg6_rectlist_vertex(pg6_rect_vid: u32) -> VsOut {',
    '    return VsOut(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(f32(pg6_rect_vid)));',
    '}',
    '@vertex',
    'fn vs_main(@builtin(vertex_index) pg6_rect_vid: u32) -> VsOut {',
    '    let rect_base: u32 = (pg6_rect_vid / 6u) * 3u;',
    '    let corner: u32 = pg6_rect_vid % 6u;',
    '    if (corner < 3u) { return pg6_rectlist_vertex(rect_base + corner); }',
    '    let v0 = pg6_rectlist_vertex(rect_base);',
    '    let v1 = pg6_rectlist_vertex(rect_base + 1u);',
    '    let v2 = pg6_rectlist_vertex(rect_base + 2u);',
    '    return VsOut(v1.position + v2.position - v0.position, v1.uv + v2.uv - v0.uv);',
    '}',
  ].join('\n');

  const psNeedsExtraAndFlat = [
    'struct FragIn {',
    '    @location(0) @interpolate(flat) uv: vec4<f32>,',
    '    @location(2) @interpolate(flat) extra_u: vec4<u32>,',
    '}',
    '@fragment fn fs_main(i: FragIn) -> @location(0) vec4<f32> { return i.uv + vec4<f32>(f32(i.extra_u.x)); }',
  ].join('\n');

  // Missing location + positional VsOut(...) ctor -> MUST use wrapper entry point so positional ctor stays valid!
  const resStruct = patchInterstageWgsl(rectListStructVs, psNeedsExtraAndFlat);
  assert.equal(resStruct.patched, true);
  assert.equal(resStruct.missingLocationFixes, 1);
  assert.equal(resStruct.flatFixes, 1);
  assertBalancedWgsl(resStruct.vsCode, 'rect_list_expanded struct wrapper');
  assert.match(resStruct.vsCode, /fn _pg6_orig_vs_main\(pg6_rect_vid: u32\) -> VsOut/);
  assert.match(resStruct.vsCode, /struct _Pg6LinkVsOut/);
  assert.match(resStruct.vsCode, /@location\(0\) @interpolate\(flat\) uv: vec4<f32>/);
  assert.match(resStruct.vsCode, /@location\(2\) @interpolate\(flat\) _pg6_link_loc_2: vec4<u32>/);
  assert.equal(analyzeInterstageCompatibility(resStruct.vsCode, psNeedsExtraAndFlat).compatible, true);

  // BarePosition rect_list_expanded VS paired with PS reading @location(0)
  const rectListBareVs = [
    'fn pg6_rectlist_vertex(pg6_rect_vid: u32) -> vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }',
    '@vertex fn vs_main(@builtin(vertex_index) pg6_rect_vid: u32) -> @builtin(position) vec4<f32> {',
    '    return pg6_rectlist_vertex(pg6_rect_vid);',
    '}',
  ].join('\n');
  const resBare = patchInterstageWgsl(rectListBareVs, psNeedsExtraAndFlat);
  assert.equal(resBare.patched, true);
  assert.equal(resBare.missingLocationFixes, 2);
  assertBalancedWgsl(resBare.vsCode, 'rect_list_expanded bare wrapper');
  assert.equal(analyzeInterstageCompatibility(resBare.vsCode, psNeedsExtraAndFlat).compatible, true);
});

test('MRT target compatibility validates vec4<u32>/vec4<i32>/vec4<f32> against uint/sint/float/sparse targets and losslessly bitcasts mismatches', () => {
  assert.deepEqual(getColorTargetExpectedOutput('rgba8uint'), { scalar: 'u32', minComponents: 4 });
  assert.deepEqual(getColorTargetExpectedOutput('r32uint'), { scalar: 'u32', minComponents: 1 });
  assert.deepEqual(getColorTargetExpectedOutput('rg16sint'), { scalar: 'i32', minComponents: 2 });
  assert.deepEqual(getColorTargetExpectedOutput('rgba16sint'), { scalar: 'i32', minComponents: 4 });
  assert.deepEqual(getColorTargetExpectedOutput('rg11b10ufloat'), { scalar: 'f32', minComponents: 3 });
  assert.deepEqual(getColorTargetExpectedOutput('rgb10a2uint'), { scalar: 'u32', minComponents: 4 });

  // 1. Exact matching sparse MRT with uint + sint + float -> zero-overhead passthrough!
  const fsExactMrt = [
    'struct PsOut {',
    '    @location(0) albedo: vec4<f32>,',
    '    @location(2) mat_ids: vec4<u32>,',
    '    @location(3) signed_vel: vec4<i32>,',
    '    @builtin(frag_depth) depth: f32,',
    '}',
    '@fragment fn fs_main() -> PsOut {',
    '    return PsOut(vec4<f32>(1.0), vec4<u32>(7u), vec4<i32>(-2i), 0.5);',
    '}',
  ].join('\n');
  const sparseTargets = [
    { format: 'rgba16float', writeMask: 0x0f },
    null, // sparse hole at slot 1
    { format: 'rgba8uint', writeMask: 0x0f },
    { format: 'rgba16sint', writeMask: 0x0f },
  ];
  const exactCheck = analyzeFragmentTargetCompatibility(fsExactMrt, sparseTargets);
  assert.equal(exactCheck.compatible, true);
  assert.equal(exactCheck.needsPatch, false);
  assert.equal(patchFragmentTargetsWgsl(fsExactMrt, sparseTargets).patched, false);

  // 2. Unwritten non-null MRT slot (slot 1 has writeMask=0xf while shader only writes 0, 2, 3) is flagged.
  const targetsWithUnwritten = [
    { format: 'rgba16float', writeMask: 0x0f },
    { format: 'rgba8unorm', writeMask: 0x0f },
    { format: 'rgba8uint', writeMask: 0x0f },
    { format: 'rgba16sint', writeMask: 0x0f },
  ];
  const unwrittenCheck = analyzeFragmentTargetCompatibility(fsExactMrt, targetsWithUnwritten);
  assert.equal(unwrittenCheck.compatible, false);
  assert.equal(unwrittenCheck.unwrittenTargets.length, 1);
  assert.equal(unwrittenCheck.unwrittenTargets[0].location, 1);

  // 3. Mismatched MRT scalar types (vec4<f32> -> rgba8uint + rgba16sint) + @early_depth_test(force)
  const fsFloatMrt = [
    'struct PsOut {',
    '    @location(0) mrt0: vec4<f32>,',
    '    @location(1) mrt1: vec4<f32>,',
    '    @location(2) mrt2: vec2<f32>,',
    '    @builtin(frag_depth) z: f32,',
    '}',
    '@fragment',
    '@early_depth_test(force)',
    'fn fs_main(@location(0) uv: vec4<f32>) -> PsOut {',
    '    return PsOut(uv, uv, uv.xy, 0.25);',
    '}',
  ].join('\n');
  const mixedTargets = [
    { format: 'rgba8uint', writeMask: 0x0f },
    { format: 'rgba16sint', writeMask: 0x0f },
    { format: 'rgba8unorm', writeMask: 0x0f }, // vec2<f32> needs widening to vec4<f32>!
  ];
  const mrtPatch = patchFragmentTargetsWgsl(fsFloatMrt, mixedTargets);
  assert.equal(mrtPatch.patched, true);
  assert.equal(mrtPatch.targetTypeFixes, 3);
  assertBalancedWgsl(mrtPatch.psCode, 'patched MRT fragment');
  assert.match(mrtPatch.psCode, /bitcast<vec4<u32>>/);
  assert.match(mrtPatch.psCode, /bitcast<vec4<i32>>/);
  assert.match(mrtPatch.psCode, /vec4<f32>\([^)]*, 0\.0, 0\.0\)/);
  assert.match(mrtPatch.psCode, /@early_depth_test\(force\)/);
  assert.match(mrtPatch.psCode, /@builtin\(frag_depth\)/);
  assert.equal(analyzeFragmentTargetCompatibility(mrtPatch.psCode, mixedTargets).compatible, true);

  // 4. End-to-end CreateRenderPipeline2 adapts mismatched integer MRT AND clears sparse unwritten writeMask!
  const gpu = createMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);
  const vsSimple = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const fsSparseDirect = '@fragment fn fs_main() -> @location(2) vec4<f32> { return vec4<f32>(1.0); }';

  processor.executeCommandBuffer(
    concatBytes(
      createShaderModulePacket(1, 0, vsSimple),
      createShaderModulePacket(2, 1, fsSparseDirect),
      createRenderPipeline2Packet(500, 1, 2, 0, [
        { format: 'rgba8unorm', writeMask: 0x0f }, // unwritten -> writeMask must become 0!
        null, // sparse hole
        { format: 'rgba8uint', writeMask: 0x0f }, // written as vec4<f32> -> must be bitcast to vec4<u32>!
      ])
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(gpu.createdRenderPipelines.length, 1);
  const builtTargets = gpu.createdRenderPipelines[0].desc.fragment.targets;
  assert.equal(builtTargets[0].writeMask, 0, 'unwritten slot 0 must have writeMask cleared to 0');
  assert.equal(builtTargets[1], null, 'sparse slot 1 must stay null');
  assert.equal(builtTargets[2].writeMask, 0x0f, 'written slot 2 must preserve writeMask');
  const mrtPatchedMod = gpu.createdShaderModules.find((m) => m.label.includes(':mrt-target-compat'));
  assert.ok(mrtPatchedMod, 'CreateRenderPipeline2 must compile lossless bitcast MRT adapter module');
  assert.match(mrtPatchedMod.code, /-> @location\(2\) vec4<u32>/);
  assert.match(mrtPatchedMod.code, /bitcast<vec4<u32>>/);
});

// ============================================================================
// 5. Classic Web Worker VM (importScripts + globalThis.PlayGta6*) dual compat
// ============================================================================

test('Classic Web Worker VM loads pipeline_wgsl_compat.js, pipeline_packet_codec.js, and pipeline_cache.js cleanly with identical 3D APIs', () => {
  const loaded = [];
  const ctx = vm.createContext({
    console,
    Math,
    Date,
    performance,
    TextDecoder,
    TextEncoder,
    DataView,
    ArrayBuffer,
    Uint8Array,
    Int32Array,
    Uint32Array,
    Float32Array,
    BigUint64Array,
    Map,
    Set,
    WeakMap,
    Promise,
    Error,
    TypeError,
    RangeError,
  });
  ctx.globalThis = ctx;
  ctx.self = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const abs = path.resolve(WORKERS_DIR, rel);
      loaded.push(path.basename(abs));
      const src = fs.readFileSync(abs, 'utf8');
      vm.runInContext(src, ctx, { filename: path.basename(abs) });
    }
  };

  ctx.importScripts(
    './wgpu_enum_tables.js',
    './render_pass_packet_codec.js',
    './pipeline_wgsl_compat.js',
    './pipeline_packet_codec.js',
    './pipeline_key_codec.js',
    './pipeline_cache.js'
  );

  // Verify UMD globals exist with all new exports and zero top-level leakage.
  assert.ok(ctx.PlayGta6PipelineWgslCompat);
  assert.ok(ctx.PlayGta6PipelinePacketCodec);
  assert.ok(ctx.PlayGta6PipelineCache);
  assert.equal(ctx.parseWgslBindingsByGroup, undefined, 'must not leak top-level bindings');
  assert.equal(ctx.patchFragmentTargetsWgsl, undefined, 'must not leak top-level bindings');

  // Strict export identity between PlayGta6PipelineCache and PlayGta6PipelineWgslCompat in Worker VM.
  for (const fnName of [
    'getColorTargetExpectedOutput',
    'parseFragmentOutputs',
    'analyzeFragmentTargetCompatibility',
    'patchFragmentTargetsWgsl',
  ]) {
    assert.equal(typeof ctx.PlayGta6PipelineWgslCompat[fnName], 'function');
    assert.strictEqual(
      ctx.PlayGta6PipelineCache[fnName],
      ctx.PlayGta6PipelineWgslCompat[fnName],
      `Worker VM PlayGta6PipelineCache.${fnName} must === PlayGta6PipelineWgslCompat.${fnName}`
    );
  }

  for (const fnName of [
    'parseWgslBindingsByGroup',
    'parseWgslGroupBindings',
    'parseWgslGroup0Bindings',
    'mergeWgslBindingsByGroup',
    'isExplicitLayoutCompatibleWithWgsl',
    'isExplicitPipelineLayoutCompatibleWithWgsl',
  ]) {
    assert.equal(typeof ctx.PlayGta6PipelinePacketCodec[fnName], 'function');
  }

  // Functional parity check inside the Worker VM.
  const vmCheck = vm.runInContext(
    `(() => {
      const wgsl = \`
        @group(0) @binding(0) var t: texture_storage_3d<r32uint, read_write>;
        @group(0) @binding(1) var s: sampler_comparison;
        @group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;
        @compute @workgroup_size(1) fn cs_main() {
          textureStore(t, vec3<i32>(0), vec4<u32>(pg6_ro_pack[0u]));
          _ = s;
        }
      \`;
      const g0 = PlayGta6PipelinePacketCodec.parseWgslGroup0Bindings(wgsl);
      const g3 = PlayGta6PipelinePacketCodec.parseWgslGroupBindings(wgsl, 3);
      const ok = PlayGta6PipelinePacketCodec.isExplicitLayoutCompatibleWithWgsl(
        [
          { binding: 0, storageTexture: { access: 'read-write', format: 'r32uint', viewDimension: '3d' } },
          { binding: 1, sampler: { type: 'comparison' } },
        ],
        g0
      );
      const bad = PlayGta6PipelinePacketCodec.isExplicitLayoutCompatibleWithWgsl(
        [
          { binding: 0, storageTexture: { access: 'write-only', format: 'r32uint', viewDimension: '3d' } },
          { binding: 1, sampler: { type: 'comparison' } },
        ],
        g0
      );
      const fs = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
      const mrt = PlayGta6PipelineWgslCompat.patchFragmentTargetsWgsl(fs, [{ format: 'rgba8uint', writeMask: 15 }]);
      return { g0Len: g0.length, g3Len: g3.length, ok, bad, mrtPatched: mrt.patched, hasBitcast: mrt.psCode.includes('bitcast<vec4<u32>>') };
    })()`,
    ctx
  );

  assert.deepEqual({ ...vmCheck }, {
    g0Len: 2,
    g3Len: 1,
    ok: true,
    bad: false,
    mrtPatched: true,
    hasBitcast: true,
  });
});
