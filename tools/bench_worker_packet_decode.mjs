#!/usr/bin/env node
// #2419: off-browser micro-benchmark of the WebGPU worker's per-packet ring drain (decode,
// dispatch, pass-command replay) with every WebGPU call stubbed as a no-op. Synthetic data only.
//
// One "present" mirrors the in-game packet mix (~72k packets): 5.6k DispatchCompute, 35.6k
// SetBindGroup2, 13k WriteBuffer, 10k SetComputePipeline, 5.6k CopyBuffer, and a render pass with
// 2k draws. Prints the median ms per present and µs per packet as JSON, plus the layout:'auto'
// remap misses per present (worker createBindGroup calls at the auto_remap_* sites; explicit layouts
// should show 0, `--auto-layout` shows the cost of folding dynamic offsets into the remap key).
//
//   node tools/bench_worker_packet_decode.mjs [--presents N] [--warmup N] [--scale F] [--auto-layout]
//     [--remap-cache N]   (layout:'auto' remap cache size, as `?remapCache=N`; default 4096)
//   node --cpu-prof --cpu-prof-dir <dir> tools/bench_worker_packet_decode.mjs
//
// `--bg-churn` replaces the frame with the in-game bind-group churn instead: ~4.2k CreateBindGroup2
// and ~5.4k DestroyResource per present (each frame's bind groups replace the previous frame's, plus
// 1.2k transient uniform buffers created and destroyed), over 4 layouts mixing uniform / dynamic /
// storage buffers, sampled textures and samplers. Reports µs per create (create + destroy time over
// the creates; `minUsPerCreate` from the fastest present is steadier on a loaded machine).
import { createRequire } from 'node:module';
import { performance } from 'node:perf_hooks';

const require = createRequire(import.meta.url);
const { WgpuCommandProcessor, OPCODES, BUFFER_USAGE, SHADER_STAGE } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');
let OPCODE_COPY_BUFFER = null;
try {
  ({ OPCODE_COPY_BUFFER } = require('../web/workers/wgpu_pass_buffer_copy_ops.js'));
} catch {
  // Optional until CopyBuffer (opcode 57) lands on main.
}
const bgCounters = require('../web/workers/bind_group_create_counters.js');

function argValue(name, fallback) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? Number(process.argv[i + 1]) : fallback;
}
const PRESENTS = argValue('--presents', 8);
const WARMUP = argValue('--warmup', 3);
const SCALE = argValue('--scale', 1);
const AUTO_LAYOUT = process.argv.includes('--auto-layout');
const REMAP_CACHE = argValue('--remap-cache', 0);
const BG_CHURN = process.argv.includes('--bg-churn');

// --- packet writer -----------------------------------------------------------------------------
class PacketWriter {
  constructor(capacity) {
    this.bytes = new Uint8Array(capacity);
    this.view = new DataView(this.bytes.buffer);
    this.len = 0;
    this.packets = 0;
  }
  begin(opcode, payloadBytes) {
    const o = this.len;
    this.view.setUint16(o, opcode, true);
    this.view.setUint16(o + 2, 0, true);
    this.view.setUint32(o + 4, payloadBytes, true);
    this.len = o + 8 + payloadBytes;
    this.packets += 1;
    return o + 8;
  }
  u32(o, v) { this.view.setUint32(o, v >>> 0, true); }
  u64(o, v) { this.view.setBigUint64(o, BigInt(v), true); }
  finish() { return this.bytes.subarray(0, this.len); }
}

// --- WebGPU no-op stubs ------------------------------------------------------------------------
function noop() {}
const gpuCalls = { createBindGroup: 0, dispatch: 0, setBindGroup: 0, copy: 0, draw: 0, writeBuffer: 0 };
function createStubGpu() {
  let nextId = 1;
  const passEncoder = {
    setPipeline: noop, setBindGroup: () => { gpuCalls.setBindGroup += 1; }, dispatchWorkgroups: () => { gpuCalls.dispatch += 1; }, dispatchWorkgroupsIndirect: noop,
    setVertexBuffer: noop, setIndexBuffer: noop, draw: () => { gpuCalls.draw += 1; }, drawIndexed: noop, drawIndirect: noop,
    drawIndexedIndirect: noop, setViewport: noop, setScissorRect: noop, setBlendConstant: noop,
    setStencilReference: noop, end: noop, pushDebugGroup: noop, popDebugGroup: noop, insertDebugMarker: noop,
    writeTimestamp: noop,
  };
  const commandBuffer = { kind: 'GPUCommandBuffer' };
  const encoder = {
    beginComputePass: () => passEncoder, beginRenderPass: () => passEncoder,
    copyBufferToBuffer: () => { gpuCalls.copy += 1; }, copyBufferToTexture: noop, copyTextureToBuffer: noop, copyTextureToTexture: noop,
    clearBuffer: noop, resolveQuerySet: noop, writeTimestamp: noop, pushDebugGroup: noop, popDebugGroup: noop,
    insertDebugMarker: noop, finish: () => commandBuffer,
  };
  function makeTexture(desc) {
    const tex = {
      kind: 'GPUTexture', id: nextId++, format: desc.format, usage: desc.usage, dimension: desc.dimension || '2d',
      sampleCount: desc.sampleCount || 1, width: (desc.size && desc.size.width) || 1,
      height: (desc.size && desc.size.height) || 1, depthOrArrayLayers: (desc.size && desc.size.depthOrArrayLayers) || 1,
      mipLevelCount: desc.mipLevelCount || 1,
      createView(vd = {}) { return { kind: 'GPUTextureView', id: nextId++, texture: tex, format: vd.format || tex.format }; },
      destroy: noop,
    };
    return tex;
  }
  const swapchainTex = makeTexture({ format: 'bgra8unorm', usage: 0x10, size: { width: 1280, height: 720 } });
  const device = {
    label: 'bench',
    lost: new Promise(() => {}),
    features: new Set(),
    limits: {
      maxBindGroups: 4, minUniformBufferOffsetAlignment: 256, minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536, maxStorageBufferBindingSize: 134217728,
      maxComputeWorkgroupsPerDimension: 65535, maxBufferSize: 268435456, maxStorageBuffersPerShaderStage: 10,
      maxDynamicUniformBuffersPerPipelineLayout: 8, maxDynamicStorageBuffersPerPipelineLayout: 4,
    },
    createBuffer(desc) {
      return { kind: 'GPUBuffer', id: nextId++, size: desc.size, usage: desc.usage, mapState: 'unmapped', destroy: noop, unmap: noop };
    },
    createTexture: makeTexture,
    createSampler: () => ({ kind: 'GPUSampler', id: nextId++ }),
    createShaderModule: (desc) => ({ kind: 'GPUShaderModule', id: nextId++, code: desc.code, getCompilationInfo: async () => ({ messages: [] }) }),
    createBindGroupLayout: (desc) => ({ kind: 'GPUBindGroupLayout', id: nextId++, entries: desc.entries || [] }),
    createPipelineLayout: (desc) => ({ kind: 'GPUPipelineLayout', id: nextId++, bindGroupLayouts: desc.bindGroupLayouts || [] }),
    createBindGroup(desc) {
      gpuCalls.createBindGroup += 1;
      return { kind: 'GPUBindGroup', id: nextId++, layout: desc.layout };
    },
    createComputePipeline(desc) {
      return { kind: 'GPUComputePipeline', id: nextId++, layout: desc.layout, getBindGroupLayout: (g) => ({ kind: 'GPUBindGroupLayout', id: 1000000 + g }) };
    },
    createRenderPipeline(desc) {
      return { kind: 'GPURenderPipeline', id: nextId++, layout: desc.layout, getBindGroupLayout: (g) => ({ kind: 'GPUBindGroupLayout', id: 2000000 + g }) };
    },
    createComputePipelineAsync(desc) { return Promise.resolve(this.createComputePipeline(desc)); },
    createRenderPipelineAsync(desc) { return Promise.resolve(this.createRenderPipeline(desc)); },
    createCommandEncoder: () => encoder,
    createQuerySet: () => ({ destroy: noop }),
    pushErrorScope: noop,
    popErrorScope: () => Promise.resolve(null),
    addEventListener: noop,
    queue: { writeBuffer: () => { gpuCalls.writeBuffer += 1; }, writeTexture: noop, submit: noop, onSubmittedWorkDone: () => Promise.resolve(), copyExternalImageToTexture: noop },
    destroy: noop,
  };
  const ctx = { configure: noop, unconfigure: noop, getCurrentTexture: () => swapchainTex };
  return { device, ctx };
}

// --- synthetic resources -----------------------------------------------------------------------
const BUF_UNIFORM = 100; // 8 uniform buffers 100..107 (dynamic-offset constants)
const BUF_STORAGE = 200; // 16 storage buffers 200..215
const BGL = 300;
const PL = 301;
const RPL = 302;
const CS_SHADER = 400; // 16 compute shaders 400..415
const CPIPE = 500; // 16 compute pipelines 500..515
const VS_SHADER = 600;
const FS_SHADER = 601;
const RPIPE = 602;
const BG = 1000; // 64 bind groups 1000..1063
const N_CPIPES = 16;
const N_BGS = 64;

const CS_WGSL = (i) => `
@group(0) @binding(0) var<uniform> c0 : vec4<f32>;
@group(0) @binding(1) var<storage, read_write> s0 : array<u32>;
@group(1) @binding(0) var<uniform> c1 : vec4<f32>;
@group(1) @binding(1) var<storage, read_write> s1 : array<u32>;
@group(2) @binding(0) var<uniform> c2 : vec4<f32>;
@group(2) @binding(1) var<storage, read_write> s2 : array<u32>;
@group(3) @binding(0) var<uniform> c3 : vec4<f32>;
@group(3) @binding(1) var<storage, read_write> s3 : array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id : vec3<u32>) {
  s0[id.x] = u32(c0.x + c1.x + c2.x + c3.x) + s1[id.x] + s2[id.x] + s3[id.x] + ${i}u;
}`;
const VS_WGSL = `
@group(0) @binding(0) var<uniform> c0 : vec4<f32>;
@vertex fn main(@builtin(vertex_index) v : u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32(v) * c0.x, 0.0, 0.0, 1.0);
}`;
const FS_WGSL = `@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }`;

function shaderPacket(w, id, stage, code) {
  const enc = new TextEncoder().encode(code);
  const o = w.begin(OPCODES.CREATE_SHADER_MODULE, 16 + enc.byteLength);
  w.u32(o, id); w.u32(o + 4, stage); w.u32(o + 8, enc.byteLength);
  w.bytes.set(enc, o + 16);
}

function setupPackets() {
  const w = new PacketWriter(1 << 20);
  for (let i = 0; i < 8; i += 1) {
    const o = w.begin(OPCODES.CREATE_BUFFER, 16);
    w.u32(o, BUF_UNIFORM + i); w.u32(o + 4, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST | BUFFER_USAGE.COPY_SRC); w.u64(o + 8, 65536);
  }
  for (let i = 0; i < 16; i += 1) {
    const o = w.begin(OPCODES.CREATE_BUFFER, 16);
    w.u32(o, BUF_STORAGE + i); w.u32(o + 4, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST | BUFFER_USAGE.COPY_SRC); w.u64(o + 8, 1 << 20);
  }
  {
    // BGL: binding 0 dynamic uniform, binding 1 storage. --auto-layout declares binding 1 read-only so
    // the WGSL (read_write) mismatches and every pipeline takes the layout:'auto' bind-group remap path.
    const o = w.begin(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + 2 * 24);
    w.u32(o, BGL); w.u32(o + 4, 2);
    const e0 = o + 24;
    w.u32(e0, 0); w.u32(e0 + 4, 7); w.bytes[e0 + 8] = 0; w.bytes[e0 + 9] = 0; w.bytes[e0 + 11] = 1; w.u64(e0 + 16, 16);
    const e1 = o + 48;
    w.u32(e1, 1); w.u32(e1 + 4, 4); w.bytes[e1 + 8] = 0; w.bytes[e1 + 9] = AUTO_LAYOUT ? 2 : 1; w.u64(e1 + 16, 0);
  }
  for (const [id, groups] of [[PL, 4], [RPL, 1]]) {
    const o = w.begin(V2_OPCODES.CREATE_PIPELINE_LAYOUT, 24 + groups * 4);
    w.u32(o, id); w.u32(o + 4, groups);
    for (let g = 0; g < groups; g += 1) w.u32(o + 24 + g * 4, BGL);
  }
  for (let i = 0; i < N_CPIPES; i += 1) shaderPacket(w, CS_SHADER + i, SHADER_STAGE.COMPUTE, CS_WGSL(i));
  for (let i = 0; i < N_CPIPES; i += 1) {
    const o = w.begin(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, 32);
    w.u32(o, CPIPE + i); w.u32(o + 4, CS_SHADER + i); w.u32(o + 8, PL); w.u64(o + 16, CPIPE + i);
  }
  shaderPacket(w, VS_SHADER, SHADER_STAGE.VERTEX, VS_WGSL);
  shaderPacket(w, FS_SHADER, SHADER_STAGE.FRAGMENT, FS_WGSL);
  {
    const key = new Uint8Array(376);
    const kv = new DataView(key.buffer);
    kv.setUint32(20, 1, true);
    key[24] = 2; key[26] = 0x0f; // one bgra8unorm colour target, write mask all
    kv.setUint32(160, 1, true);
    kv.setUint32(164, 0xffffffff, true);
    const o = w.begin(V2_OPCODES.CREATE_RENDER_PIPELINE2, 24 + key.byteLength);
    w.u32(o, RPIPE); w.u32(o + 4, VS_SHADER); w.u32(o + 8, FS_SHADER); w.u32(o + 12, RPL); w.u32(o + 20, key.byteLength);
    w.bytes.set(key, o + 24);
  }
  for (let i = 0; i < N_BGS; i += 1) {
    const o = w.begin(V2_OPCODES.CREATE_BIND_GROUP2, 16 + 2 * 48);
    w.u32(o, BG + i); w.u32(o + 4, BGL); w.u32(o + 8, 2);
    const e0 = o + 16;
    w.u32(e0, 0); w.u32(e0 + 4, 0); w.u32(e0 + 8, BUF_UNIFORM + (i & 7)); w.u64(e0 + 16, 0); w.u64(e0 + 24, 256);
    const e1 = o + 64;
    w.u32(e1, 1); w.u32(e1 + 4, 0); w.u32(e1 + 8, BUF_STORAGE + (i & 15)); w.u64(e1 + 16, 0); w.u64(e1 + 24, 65536);
  }
  return w.finish().slice();
}

// Deterministic LCG so every run sees the same stream.
let seed = 0x2419;
function rnd(n) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed % n;
}

function framePackets() {
  const units = Math.max(1, Math.round(5600 * SCALE));
  const w = new PacketWriter(16 << 20);
  w.begin(OPCODES.BEGIN_FRAME, 0);
  const counts = { dispatch: 0, sbg2: 0, wb: 0, scp: 0, copy: 0, draw: 0 };
  const writeBuffer = (bytes) => {
    const o = w.begin(OPCODES.WRITE_BUFFER, 16 + bytes);
    w.u32(o, BUF_UNIFORM + rnd(8)); w.u32(o + 4, rnd(200) * 256); w.u32(o + 8, bytes);
    counts.wb += 1;
  };
  const sbg2 = (group) => {
    const o = w.begin(V2_OPCODES.SET_BIND_GROUP2, 16 + 4);
    w.u32(o, group); w.u32(o + 4, BG + rnd(N_BGS)); w.u32(o + 8, 1); w.u32(o + 16, rnd(200) * 256);
    counts.sbg2 += 1;
  };
  const scp = () => {
    const o = w.begin(OPCODES.SET_COMPUTE_PIPELINE, 4);
    w.u32(o, CPIPE + rnd(N_CPIPES));
    counts.scp += 1;
  };
  for (let i = 0; i < units; i += 1) {
    scp();
    writeBuffer(64);
    for (let g = 0; g < 4; g += 1) sbg2(g);
    writeBuffer(256);
    if (i % 3 === 0) writeBuffer(128);
    if (i % 5 !== 4) scp();
    sbg2(0);
    sbg2(1);
    {
      const o = w.begin(OPCODES.DISPATCH_COMPUTE, 12);
      w.u32(o, 1 + rnd(64)); w.u32(o + 4, 1); w.u32(o + 8, 1);
      counts.dispatch += 1;
    }
    if (OPCODE_COPY_BUFFER !== null) {
      const o = w.begin(OPCODE_COPY_BUFFER, 32);
      const dst = BUF_STORAGE + rnd(16);
      let src = BUF_STORAGE + rnd(16);
      if (src === dst) src = BUF_STORAGE + ((src - BUF_STORAGE + 1) & 15);
      w.u32(o, dst); w.u32(o + 4, src); w.u64(o + 8, rnd(1024) * 256); w.u64(o + 16, rnd(1024) * 256); w.u64(o + 24, 256);
      counts.copy += 1;
    }
  }
  // One render pass onto the swapchain with draws.
  {
    const o = w.begin(V2_OPCODES.BEGIN_RENDER_PASS, 368);
    w.u32(o, 1);
    w.u32(o + 8, 0xffffffff); w.bytes[o + 12] = 2; w.bytes[o + 13] = 1;
  }
  {
    const o = w.begin(OPCODES.SET_PIPELINE, 4);
    w.u32(o, RPIPE);
  }
  const draws = Math.max(1, Math.round(2000 * SCALE));
  for (let i = 0; i < draws; i += 1) {
    sbg2(0);
    const o = w.begin(OPCODES.DRAW, 16);
    w.u32(o, 3); w.u32(o + 4, 1);
    counts.draw += 1;
  }
  w.begin(V2_OPCODES.END_RENDER_PASS, 0);
  w.begin(OPCODES.PRESENT, 0);
  return { bytes: w.finish().slice(), packets: w.packets, counts };
}

// --- bind-group churn (--bg-churn) --------------------------------------------------------------
const CHURN_TEX = 3000; // 32 rgba8unorm 2D textures 3000..3031
const CHURN_SAMPLER = 3100; // 4 samplers 3100..3103
const CHURN_BGL = 3200; // 4 layouts 3200..3203
const CHURN_TRANSIENT_BUF = 4000; // per-frame transient uniform buffers, 2 id banks of 4096
const CHURN_BG = 20000; // per-frame bind groups, 2 id banks of 8192
const CHURN_CREATES = Math.max(1, Math.round(4200 * SCALE));
const CHURN_TRANSIENTS = Math.max(1, Math.round(1200 * SCALE));
// [type, binding_type, flags] per binding: 0 buffer (0 uniform, 1 storage), 1 sampler, 2 texture.
const CHURN_LAYOUTS = [
  [[0, 0, 0], [2, 0, 0], [1, 0, 0]],
  [[0, 1, 0], [0, 1, 0], [2, 0, 0]],
  [[0, 0, 0], [2, 0, 0], [2, 0, 0], [1, 0, 0], [1, 0, 0]],
  [[0, 0, 1], [0, 1, 0]],
];

function churnSetupPackets(w) {
  for (let i = 0; i < 32; i += 1) {
    const o = w.begin(V2_OPCODES.CREATE_TEXTURE2, 40);
    w.u32(o, CHURN_TEX + i); w.u32(o + 4, 256 >> (i & 3)); w.u32(o + 8, 256 >> (i & 3)); w.u32(o + 12, 1);
    w.u32(o + 16, 1); w.u32(o + 20, 1); w.u32(o + 24, 0x04 | 0x02); // TEXTURE_BINDING | COPY_DST
    w.bytes[o + 28] = 1; w.bytes[o + 29] = 22; // 2d, rgba8unorm
  }
  for (let i = 0; i < 4; i += 1) {
    const o = w.begin(V2_OPCODES.CREATE_SAMPLER2, 24);
    w.u32(o, CHURN_SAMPLER + i); w.bytes[o + 4] = i & 1; w.bytes[o + 7] = 1; w.bytes[o + 8] = 1;
    w.view.setFloat32(o + 16, 0, true); w.view.setFloat32(o + 20, 32, true);
  }
  CHURN_LAYOUTS.forEach((entries, l) => {
    const o = w.begin(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + entries.length * 24);
    w.u32(o, CHURN_BGL + l); w.u32(o + 4, entries.length);
    entries.forEach(([type, bindingType, flags], b) => {
      const e = o + 24 + b * 24;
      w.u32(e, b); w.u32(e + 4, 0x2 | 0x4); w.bytes[e + 8] = type; w.bytes[e + 9] = bindingType; w.bytes[e + 11] = flags;
    });
  });
}

// High LCG bits: `rnd`'s low bits repeat with a short period, which would make churn creates dedup.
let churnSeed = 0x6a09e667;
function crnd(n) {
  churnSeed = (Math.imul(churnSeed, 1664525) + 1013904223) >>> 0;
  return (churnSeed >>> 8) % n;
}

let churnFrameIndex = 0;
function churnFramePackets() {
  const bank = churnFrameIndex & 1;
  churnFrameIndex += 1;
  const w = new PacketWriter(16 << 20);
  w.begin(OPCODES.BEGIN_FRAME, 0);
  const counts = { createBuffer: 0, createBindGroup: 0, destroy: 0 };
  const transientBase = CHURN_TRANSIENT_BUF + bank * 4096;
  const prevTransientBase = CHURN_TRANSIENT_BUF + (bank ^ 1) * 4096;
  const bgBase = CHURN_BG + bank * 8192;
  const prevBgBase = CHURN_BG + (bank ^ 1) * 8192;
  const destroy = (id) => {
    const o = w.begin(OPCODES.DESTROY_RESOURCE, 4);
    w.u32(o, id);
    counts.destroy += 1;
  };
  for (let i = 0; i < CHURN_TRANSIENTS; i += 1) {
    const o = w.begin(OPCODES.CREATE_BUFFER, 16);
    w.u32(o, transientBase + i); w.u32(o + 4, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST); w.u64(o + 8, 4096);
    counts.createBuffer += 1;
  }
  for (let i = 0; i < CHURN_CREATES; i += 1) {
    const layout = crnd(CHURN_LAYOUTS.length);
    const entries = CHURN_LAYOUTS[layout];
    const o = w.begin(V2_OPCODES.CREATE_BIND_GROUP2, 16 + entries.length * 48);
    w.u32(o, bgBase + i); w.u32(o + 4, CHURN_BGL + layout); w.u32(o + 8, entries.length);
    entries.forEach(([type, bindingType], b) => {
      const e = o + 16 + b * 48;
      w.u32(e, b);
      if (type === 0) {
        // Uniforms bind this frame's transient buffers, so (like in game) almost no create repeats.
        w.u32(e + 4, 0);
        w.u32(e + 8, bindingType === 0 ? transientBase + crnd(CHURN_TRANSIENTS) : BUF_STORAGE + crnd(16));
        w.u64(e + 16, crnd(16) * 256); w.u64(e + 24, 256);
      } else if (type === 2) {
        w.u32(e + 4, 1); w.u32(e + 8, CHURN_TEX + crnd(32));
      } else {
        w.u32(e + 4, 2); w.u32(e + 8, CHURN_SAMPLER + crnd(4));
      }
    });
    counts.createBindGroup += 1;
    // Interleave the previous frame's bind-group destroys with this frame's creates.
    if (churnFrameIndex > 1) destroy(prevBgBase + i);
  }
  if (churnFrameIndex > 1) for (let i = 0; i < CHURN_TRANSIENTS; i += 1) destroy(prevTransientBase + i);
  w.begin(OPCODES.PRESENT, 0);
  return { bytes: w.finish().slice(), packets: w.packets, counts };
}

// --- run ---------------------------------------------------------------------------------------
const { device, ctx } = createStubGpu();
const proc = new WgpuCommandProcessor(device, ctx, {
  format: 'bgra8unorm',
  enableShaderFallback: false,
  enableAsyncPipelines: false,
  logger: null,
});
installRenderStatePackets(proc, REMAP_CACHE > 0 ? { remappedBindGroupCacheLimit: REMAP_CACHE } : {});
const setup = setupPackets();
proc.executeCommandBuffer(setup);
if (BG_CHURN) {
  const w = new PacketWriter(1 << 20);
  churnSetupPackets(w);
  proc.executeCommandBuffer(w.finish().slice());
}

// Churn frames alternate id banks so each frame destroys the previous frame's bind groups.
const churnFrames = BG_CHURN ? [churnFramePackets(), churnFramePackets(), churnFramePackets()] : null;
let frame = BG_CHURN ? churnFrames[0] : framePackets();
let presentIndex = 0;
const ringBytes = 1 << 25;
const ring = new GpuRingBuffer(new SharedArrayBuffer(ringBytes + 64), { initialize: true });
proc.attachRing(ring);

// Remap misses: every createBindGroup the worker makes on a layout:'auto' remap path (a hit makes none).
function isRemapSite(name) {
  return name.startsWith('auto_remap_');
}
// The worker resets the per-window counts itself at each present, so diff the running totals.
const remapMisses = { total: 0, dynamic: 0, sites: {} };
let lastSiteTotals = {};
function takeRemapMisses(record) {
  const { sites } = bgCounters.getForDevice(device).snapshotTotals();
  for (const [name, n] of Object.entries(sites)) {
    const delta = n - (lastSiteTotals[name] || 0);
    if (!record || !isRemapSite(name) || delta === 0) continue;
    remapMisses.total += delta;
    if (name.endsWith('_dyn')) remapMisses.dynamic += delta;
    remapMisses.sites[name] = (remapMisses.sites[name] || 0) + delta;
  }
  lastSiteTotals = sites;
}

const DRAIN_OPTS = { reuseResult: true };
function runPresent() {
  if (BG_CHURN) frame = churnFrames[presentIndex === 0 ? 0 : 1 + ((presentIndex - 1) & 1)];
  presentIndex += 1;
  if (!ring.writeBytes(frame.bytes)) throw new Error('ring full');
  const t0 = performance.now();
  // drainRing stops after a bounded number of batches; the worker calls it again while bytes remain.
  let presents = 0;
  while (ring.availableBytes() > 0) presents += proc.drainRing(DRAIN_OPTS).presents;
  const ms = performance.now() - t0;
  if (presents !== 1) throw new Error(`expected 1 present, got ${presents}`);
  return ms;
}

takeRemapMisses(false);
for (let i = 0; i < WARMUP; i += 1) runPresent();
takeRemapMisses(false);
const samples = [];
for (let i = 0; i < PRESENTS; i += 1) samples.push(runPresent());
takeRemapMisses(true);
samples.sort((a, b) => a - b);
const median = samples[samples.length >> 1];
const ext = proc.extension;
const report = {
  packetsPerPresent: frame.packets,
  bytesPerPresent: frame.bytes.byteLength,
  mix: frame.counts,
  presents: PRESENTS,
  medianMsPerPresent: Number(median.toFixed(2)),
  minMsPerPresent: Number(samples[0].toFixed(2)),
  usPerPacket: Number(((median * 1000) / frame.packets).toFixed(3)),
  ...(BG_CHURN
    ? {
      usPerCreate: Number(((median * 1000) / frame.counts.createBindGroup).toFixed(2)),
      minUsPerCreate: Number(((samples[0] * 1000) / frame.counts.createBindGroup).toFixed(2)),
    }
    : {}),
  v2Errors: ext && ext.stats ? ext.stats.errors : null,
  lastV2Error: ext ? ext.lastError || null : null,
  gpuCallsPerPresent: Object.fromEntries(Object.entries(gpuCalls).map(([k, v]) => [k, Math.round(v / (WARMUP + PRESENTS))])),
  // Measured presents only (warm-up excluded), so a cache that fills during warm-up shows as 0.
  remapCacheLimit: ext ? ext.remappedBindGroupCacheLimit : null,
  remapMissesPerPresent: {
    total: Math.round(remapMisses.total / PRESENTS),
    dynamic: Math.round(remapMisses.dynamic / PRESENTS),
    sites: Object.fromEntries(Object.entries(remapMisses.sites).map(([k, v]) => [k, Math.round(v / PRESENTS)])),
  },
};
console.log(JSON.stringify(report, null, 2));
