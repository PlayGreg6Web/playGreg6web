import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

const {
  WgpuCommandProcessor,
  OPCODES,
  SHADER_STAGE,
  BUFFER_USAGE,
} = require('../web/workers/wgpu_worker.js');
const {
  DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS,
  ASYNC_DEFERRED_DESTROY_FLUSH_BYTES,
} = require('../web/workers/wgpu_resource_ops.js');
const {
  installRenderStatePackets,
} = require('../web/workers/render_state_packets.js');
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const { fnv1a64: wgpkFnv1a64, formatHashHex: wgpkFormatHashHex } = require('../web/workers/wgsl_pack_loader.js');
const EXT_OPCODES = OPCODES;

const MiB = 1024 * 1024;
const enc = new TextEncoder();

// ---------------------------------------------------------------------------
// Binary command builders
// ---------------------------------------------------------------------------

function concat(...arrays) {
  let total = 0;
  for (const a of arrays) total += a.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a instanceof Uint8Array ? a : new Uint8Array(a), off);
    off += a.byteLength;
  }
  return out;
}

function makePacket(opcode, payloadBytes) {
  const out = new Uint8Array(8 + payloadBytes.byteLength);
  const v = new DataView(out.buffer);
  v.setUint16(0, opcode, true);
  v.setUint32(4, payloadBytes.byteLength, true);
  out.set(payloadBytes, 8);
  return out;
}

function createShaderModulePacket(id, stage, code) {
  const bytes = enc.encode(code);
  const p = new Uint8Array(16 + bytes.byteLength);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, bytes.byteLength, true);
  p.set(bytes, 16);
  return makePacket(OPCODES.CREATE_SHADER_MODULE, p);
}

function createBufferPacket(id, usage, size) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, usage, true);
  v.setBigUint64(8, BigInt(size), true);
  return makePacket(OPCODES.CREATE_BUFFER, p);
}

function destroyResourcePacket(id) {
  const p = new Uint8Array(8);
  new DataView(p.buffer).setUint32(0, id, true);
  return makePacket(OPCODES.DESTROY_RESOURCE, p);
}

function createRenderPipeline2Packet(id, vsId, fsId, layoutId = 0, formatCode = 27) {
  const p = new Uint8Array(16 + 376);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, vsId, true);
  v.setUint32(8, fsId, true);
  v.setUint32(12, layoutId, true);
  // Render pipeline key at offset 16
  v.setUint32(16 + 20, 1, true); // colorCount = 1
  v.setUint8(16 + 24, formatCode); // bgra8unorm = 27
  v.setUint8(16 + 26, 0x0f); // writeMask = ALL
  v.setUint32(16 + 164, 1, true); // sampleCount = 1
  v.setUint32(16 + 168, 0xffffffff, true); // sampleMask
  return makePacket(EXT_OPCODES.CREATE_RENDER_PIPELINE2, p);
}

function createComputePipeline2Packet(id, csId, layoutId = 0) {
  const p = new Uint8Array(32);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  return makePacket(EXT_OPCODES.CREATE_COMPUTE_PIPELINE2, p);
}

function createTexture2Packet(id, { width = 16, height = 16, depth = 1, mips = 1, sampleCount = 1, dim = 1, formatCode = 22, usage = 0x04 } = {}) {
  const p = new Uint8Array(40);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, width, true);
  v.setUint32(8, height, true);
  v.setUint32(12, depth, true);
  v.setUint32(16, mips, true);
  v.setUint32(20, sampleCount, true);
  v.setUint32(24, usage, true);
  v.setUint8(28, dim);
  v.setUint8(29, formatCode);
  v.setUint8(30, 0);
  v.setUint8(31, 0);
  return makePacket(EXT_OPCODES.CREATE_TEXTURE2, p);
}

function createBindGroupLayoutPacket(id, entries) {
  const p = new Uint8Array(24 + entries.length * 24);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, entries.length, true);
  v.setUint32(8, 0, true);
  v.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const o = 24 + i * 24;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.visibility ?? 0x7, true);
    v.setUint8(o + 8, e.type ?? 0); // 0=buffer, 1=texture, 2=sampler, 3=storageTexture
    v.setUint8(o + 9, e.subtype ?? 0);
    v.setUint8(o + 10, e.dimension ?? 2);
    v.setUint8(o + 11, e.flags ?? 0);
    v.setUint8(o + 12, e.storageFormat ?? 0);
    v.setUint16(o + 14, e.bindingArraySize ?? 0, true);
    v.setBigUint64(o + 16, BigInt(e.minBindingSize ?? 0), true);
  }
  return makePacket(EXT_OPCODES.CREATE_BIND_GROUP_LAYOUT, p);
}

function createPipelineLayoutPacket(id, bglIds) {
  const p = new Uint8Array(8 + bglIds.length * 4);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, bglIds.length, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    v.setUint32(8 + i * 4, bglIds[i], true);
  }
  return makePacket(EXT_OPCODES.CREATE_PIPELINE_LAYOUT, p);
}

function createBindGroup2Packet(id, layoutId, entries) {
  const p = new Uint8Array(16 + entries.length * 48);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const o = 16 + i * 48;
    v.setUint32(o, e.binding, true);
    v.setUint32(o + 4, e.type, true); // 0=buffer, 1=textureView, 2=sampler
    v.setUint32(o + 8, e.id, true);
    v.setUint32(o + 12, e.arrayIndex ?? 0, true);
    v.setBigUint64(o + 16, BigInt(e.offset ?? 0), true);
    v.setBigUint64(o + 24, BigInt(e.size ?? 0), true);
  }
  return makePacket(EXT_OPCODES.CREATE_BIND_GROUP2, p);
}

function createSamplerPacket(id) {
  const p = new Uint8Array(24);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  return makePacket(OPCODES.CREATE_SAMPLER, p);
}

function beginFramePacket() {
  return makePacket(OPCODES.BEGIN_FRAME, new Uint8Array(0));
}

function presentPacket() {
  return makePacket(OPCODES.PRESENT, new Uint8Array(0));
}

function setPipelinePacket(id) {
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, id, true);
  return makePacket(OPCODES.SET_PIPELINE, p);
}

function drawPacket(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
  const p = new Uint8Array(16);
  const v = new DataView(p.buffer);
  v.setUint32(0, vertexCount, true);
  v.setUint32(4, instanceCount, true);
  v.setUint32(8, firstVertex, true);
  v.setUint32(12, firstInstance, true);
  return makePacket(OPCODES.DRAW, p);
}

function setComputePipelinePacket(id) {
  const p = new Uint8Array(4);
  new DataView(p.buffer).setUint32(0, id, true);
  return makePacket(OPCODES.SET_COMPUTE_PIPELINE, p);
}

function dispatchComputePacket(x, y = 1, z = 1) {
  const p = new Uint8Array(12);
  const v = new DataView(p.buffer);
  v.setUint32(0, x, true);
  v.setUint32(4, y, true);
  v.setUint32(8, z, true);
  return makePacket(OPCODES.DISPATCH_COMPUTE, p);
}

function createMockWebGpu(options = {}) {
  let nextId = 1;
  const createdBuffers = [];
  const createdTextures = [];
  const createdBindGroups = [];
  const createdRenderPipelines = [];
  const createdShaderModules = [];
  const workDoneFences = [];
  let getCompilationInfoCalls = 0;

  const device = {
    features: new Set(options.features || []),
    limits: {
      maxBindGroups: 4,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone() {
        if (typeof options.onSubmittedWorkDone === 'function') {
          return options.onSubmittedWorkDone();
        }
        return new Promise((resolve, reject) => {
          workDoneFences.push({ resolve, reject });
        });
      },
    },
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        id: nextId++,
        size: desc.size,
        usage: desc.usage,
        desc,
        destroyCount: 0,
        destroyed: false,
        destroy() {
          this.destroyCount += 1;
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
        width: desc.size?.width || desc.size?.[0] || 1,
        height: desc.size?.height || desc.size?.[1] || 1,
        depthOrArrayLayers: desc.size?.depthOrArrayLayers || desc.size?.[2] || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        desc,
        destroyCount: 0,
        destroyed: false,
        createView(viewDesc = {}) {
          return {
            kind: 'GPUTextureView',
            id: nextId++,
            texture: tex,
            textureId: tex.id,
            format: viewDesc.format || tex.format,
            viewDesc: { ...viewDesc },
            destroyed: false,
          };
        },
        destroy() {
          this.destroyCount += 1;
          this.destroyed = true;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createSampler(desc = {}) {
      return { kind: 'GPUSampler', id: nextId++, desc, destroyed: false };
    },
    createShaderModule(desc) {
      const mod = {
        kind: 'GPUShaderModule',
        id: nextId++,
        code: desc.code,
        getCompilationInfo() {
          getCompilationInfoCalls += 1;
          if (typeof options.onGetCompilationInfo === 'function') {
            return options.onGetCompilationInfo(desc, mod);
          }
          return Promise.resolve({ messages: [] });
        },
      };
      createdShaderModules.push(mod);
      return mod;
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', id: nextId++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', id: nextId++, desc };
    },
    createBindGroup(desc) {
      const bg = { kind: 'GPUBindGroup', id: nextId++, desc };
      createdBindGroups.push(bg);
      return bg;
    },
    createRenderPipeline(desc) {
      const pipe = {
        kind: 'GPURenderPipeline',
        id: nextId++,
        desc,
        getBindGroupLayout(index) {
          return { kind: 'GPUBindGroupLayout', pipelineId: pipe.id, index };
        },
      };
      createdRenderPipelines.push(pipe);
      return pipe;
    },
    async createRenderPipelineAsync(desc) {
      if (typeof options.createRenderPipelineAsync === 'function') {
        return options.createRenderPipelineAsync(desc);
      }
      return device.createRenderPipeline(desc);
    },
    createComputePipeline(desc) {
      const pipe = {
        kind: 'GPUComputePipeline',
        id: nextId++,
        desc,
        getBindGroupLayout(index) {
          return { kind: 'GPUBindGroupLayout', pipelineId: pipe.id, index };
        },
      };
      return pipe;
    },
    async createComputePipelineAsync(desc) {
      if (typeof options.createComputePipelineAsync === 'function') {
        return options.createComputePipelineAsync(desc);
      }
      return device.createComputePipeline(desc);
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            draw() {},
            drawIndexed() {},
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
        copyBufferToBuffer() {},
        copyTextureToTexture() {},
        finish() {
          return { kind: 'GPUCommandBuffer', id: nextId++ };
        },
      };
    },
  };

  const ctx = {
    getCurrentTexture: () => ({
      createView: () => ({ kind: 'GPUTextureView', swapchain: true }),
    }),
  };

  return {
    device,
    ctx,
    createdBuffers,
    createdTextures,
    createdBindGroups,
    createdRenderPipelines,
    createdShaderModules,
    workDoneFences,
    getCompilationInfoCalls: () => getCompilationInfoCalls,
  };
}

// ---------------------------------------------------------------------------
// 1. Validated pack shaders do NOT block on getCompilationInfo() by default
// ---------------------------------------------------------------------------

test('#2419/#663 ranged pack shaders finalize & unblock CreateRenderPipeline2 immediately without awaiting hung getCompilationInfo()', async () => {
  const vsWgsl = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const fsWgsl = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }';
  const vsHash = wgpkFormatHashHex(wgpkFnv1a64(vsWgsl));
  const fsHash = wgpkFormatHashHex(wgpkFnv1a64(fsWgsl));

  // Simulate Dawn's GPU-process IPC wire stalling getCompilationInfo() forever!
  const mock = createMockWebGpu({
    onGetCompilationInfo() {
      return new Promise(() => {}); // never resolves!
    },
  });

  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    lazyRangedShaderCompile: false,
    shaderCompileInfoTimeoutMs: 5000, // huge timeout to prove we never wait on it
  });
  installRenderStatePackets(proc);

  proc.wgslPackCache = {
    mode: 'ranged',
    has: (h) => h === vsHash || h === fsHash,
    async getWgslAsync(h) {
      if (h === vsHash) return { wgsl: vsWgsl, entryPoint: 'vs_main' };
      if (h === fsHash) return { wgsl: fsWgsl, entryPoint: 'fs_main' };
      return null;
    },
  };

  const startMs = Date.now();
  proc.executeCommandBuffer(
    concat(
      createShaderModulePacket(1, SHADER_STAGE.VERTEX, vsHash),
      createShaderModulePacket(2, SHADER_STAGE.FRAGMENT, fsHash),
      createRenderPipeline2Packet(10, 1, 2, 0)
    )
  );

  await proc.flushPendingRangedShaders();
  await proc.asyncPipelineCache.whenIdle();
  const elapsedMs = Date.now() - startMs;

  assert.ok(elapsedMs < 1000, `Pack shaders must not stall on getCompilationInfo() (elapsed=${elapsedMs}ms)`);
  assert.equal(mock.getCompilationInfoCalls(), 0, 'Validated pack shaders skip getCompilationInfo() IPC by default');
  assert.equal(proc.getStats().activeRangedShaderCompiles, 0, 'Compile slot released immediately');
  assert.equal(proc.getStats().rangedShaderCompileTimeouts, 0, 'Zero getCompilationInfo timeouts');
  assert.equal(proc.getStats().rangedShaderReady, 2, 'Both ranged pack shaders finalized');
  assert.ok(proc.pipelines.get(10), 'Pending CreateRenderPipeline2 unblocked and built immediately');

  // Fire-and-forget diagnostic inspection: calls getCompilationInfo() without blocking finalization!
  proc._inspectPackShaderCompilationInfo = true;
  const fs2Wgsl = '@fragment fn fs_diag() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }';
  const fs2Hash = wgpkFormatHashHex(wgpkFnv1a64(fs2Wgsl));
  proc.wgslPackCache = {
    mode: 'ranged',
    has: (h) => h === fs2Hash,
    async getWgslAsync() {
      return { wgsl: fs2Wgsl, entryPoint: 'fs_diag' };
    },
  };
  proc.executeCommandBuffer(createShaderModulePacket(3, SHADER_STAGE.FRAGMENT, fs2Hash));
  await proc.flushPendingRangedShaders();
  assert.equal(mock.getCompilationInfoCalls(), 1, 'Fire-and-forget diagnostic inspection calls getCompilationInfo()');
  assert.equal(proc.getStats().activeRangedShaderCompiles, 0, 'Fire-and-forget inspection still releases slot immediately');
  assert.ok(proc.shaderModules.get(3)?.module, 'Shader finalized without awaiting hung diagnostic getCompilationInfo()');

  // Non-pack inline shaders MUST still inspect getCompilationInfo() for WGSL error reporting.
  let inlineInfoChecked = false;
  const inlineMock = createMockWebGpu({
    onGetCompilationInfo() {
      inlineInfoChecked = true;
      return Promise.resolve({
        messages: [{ type: 'error', lineNum: 2, message: 'syntax error in inline shader' }],
      });
    },
  });
  const inlineProc = new WgpuCommandProcessor(inlineMock.device, inlineMock.ctx, {
    format: 'bgra8unorm',
    captureValidationErrors: true,
  });
  inlineProc.executeCommandBuffer(createShaderModulePacket(99, SHADER_STAGE.VERTEX, 'BROKEN_INLINE'));
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(inlineInfoChecked, true, 'Inline non-pack shaders still run getCompilationInfo()');

  proc.destroy();
  inlineProc.destroy();
});

// ---------------------------------------------------------------------------
// 2. DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS reduced from 250ms to 16ms
// ---------------------------------------------------------------------------

test('#2419/#663 DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS is 16ms so saturated AsyncPipelineCache cannot starve ranged shaders for 250ms', async () => {
  assert.equal(DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS, 16);

  const mock = createMockWebGpu({
    createRenderPipelineAsync() {
      return new Promise(() => {}); // permanently stalled pipelines
    },
  });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    lazyRangedShaderCompile: false,
  });
  installRenderStatePackets(proc);

  const vsCode = '@vertex fn vs_a() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const fsCode = '@fragment fn fs_a() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  const rangedCode = '@vertex fn vs_fast() -> @builtin(position) vec4<f32> { return vec4<f32>(0.25); }';
  const rangedHash = wgpkFormatHashHex(wgpkFnv1a64(rangedCode));

  proc.executeCommandBuffer(
    concat(
      createShaderModulePacket(1, SHADER_STAGE.VERTEX, vsCode),
      createShaderModulePacket(2, SHADER_STAGE.FRAGMENT, fsCode),
      createRenderPipeline2Packet(101, 1, 2, 0),
      createRenderPipeline2Packet(102, 1, 2, 0)
    )
  );
  assert.equal(proc._isAsyncPipelineCacheAtCapacity(), true);

  proc.wgslPackCache = {
    mode: 'ranged',
    has: (h) => h === rangedHash,
    async getWgslAsync() {
      return { wgsl: rangedCode, entryPoint: 'vs_fast' };
    },
  };

  const t0 = Date.now();
  proc.executeCommandBuffer(createShaderModulePacket(3, SHADER_STAGE.VERTEX, rangedHash));
  await proc.flushPendingRangedShaders();
  const elapsedMs = Date.now() - t0;

  assert.equal(proc.shaderModules.get(3)?.entryPoint, 'vs_fast');
  assert.ok(elapsedMs < 200, `Expected ranged shader to unblock well under 250ms (got ${elapsedMs}ms)`);

  proc.destroy();
});

// ---------------------------------------------------------------------------
// 3. Proactive async queue.onSubmittedWorkDone() flush > 128 MiB deferred destroys
// ---------------------------------------------------------------------------

test('#2419/#663 pendingDeferredDestroyBytes > 128 MiB triggers guarded async queue.onSubmittedWorkDone() flush even with active passCommands', async () => {
  assert.equal(ASYNC_DEFERRED_DESTROY_FLUSH_BYTES, 128 * MiB);

  const mock = createMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
  });

  // Begin a frame AND record pass commands (like 3D scene entry awaiting a slow Present).
  proc.executeCommandBuffer(concat(beginFramePacket(), drawPacket(3, 1, 0, 0)));
  assert.ok(proc._passCommands.length > 0, 'Frame has active pass commands pending Present');

  // Retire 4 x 32 MiB = 128 MiB (at threshold, NOT strictly > 128 MiB yet).
  for (let i = 0; i < 4; i += 1) {
    proc.executeCommandBuffer(
      concat(
        createBufferPacket(10 + i, BUFFER_USAGE.STORAGE, 32 * MiB),
        destroyResourcePacket(10 + i)
      )
    );
  }
  assert.equal(mock.workDoneFences.length, 0, 'At exactly 128 MiB, no async flush yet');

  // Retire 5th 32 MiB buffer -> 160 MiB > 128 MiB -> triggers ONE async onSubmittedWorkDone() flush!
  proc.executeCommandBuffer(
    concat(createBufferPacket(14, BUFFER_USAGE.STORAGE, 32 * MiB), destroyResourcePacket(14))
  );
  assert.equal(mock.workDoneFences.length, 1, 'Crossing 128 MiB triggers async onSubmittedWorkDone() flush');
  assert.equal(proc._asyncDeferredDestroyFlushInFlight, true);

  // While the first flush is in flight, retire another 5 x 32 MiB = 160 MiB -> must NOT spawn duplicate flushes!
  for (let i = 0; i < 5; i += 1) {
    proc.executeCommandBuffer(
      concat(
        createBufferPacket(20 + i, BUFFER_USAGE.STORAGE, 32 * MiB),
        destroyResourcePacket(20 + i)
      )
    );
  }
  assert.equal(mock.workDoneFences.length, 1, 'In-flight guard prevents concurrent duplicate onSubmittedWorkDone() flushes');
  assert.equal(mock.createdBuffers.filter((b) => b.destroyCount > 0).length, 0, 'Not destroyed before GPU fence settles');

  // Resolve first fence -> first 5 buffers destroyed immediately & follow-up flush automatically chained for remaining 160 MiB!
  mock.workDoneFences.shift().resolve();
  await Promise.resolve();
  await Promise.resolve();

  assert.equal(mock.createdBuffers.slice(0, 5).every((b) => b.destroyCount === 1), true, 'First 5 buffers destroyed on fence completion');
  assert.equal(mock.workDoneFences.length, 1, 'Chained exactly one follow-up flush for remaining >128 MiB backlog');

  // Resolve second fence -> all 10 buffers destroyed BEFORE Present!
  mock.workDoneFences.shift().resolve();
  await Promise.resolve();
  await Promise.resolve();

  assert.equal(mock.createdBuffers.every((b) => b.destroyCount === 1), true, 'All 10 buffers destroyed cleanly once each');
  assert.equal(proc._pendingDeferredDestroyBytes, 0, 'Pending deferred destroy bytes drained to 0 before Present');
  assert.equal(proc._asyncDeferredDestroyFlushInFlight, false);

  // Device loss / generation guard: no flush when deviceLost, and stale fence settlement never double-destroys!
  proc.executeCommandBuffer(
    concat(createBufferPacket(30, BUFFER_USAGE.STORAGE, 140 * MiB), destroyResourcePacket(30))
  );
  assert.equal(mock.workDoneFences.length, 1);
  const staleFence = mock.workDoneFences.shift();
  const buf30 = mock.createdBuffers.at(-1);

  // Simulate device loss + immediate teardown + recovery bump
  proc._deviceLost = true;
  proc._deviceGeneration += 1;
  proc._flushAllDeferredGpuDestroysImmediate();
  assert.equal(buf30.destroyCount, 1, 'Immediate device-loss flush destroyed buffer once');
  assert.equal(proc._asyncDeferredDestroyFlushInFlight, false);

  // Further retires while deviceLost must NOT invoke onSubmittedWorkDone()
  proc.executeCommandBuffer(
    concat(createBufferPacket(31, BUFFER_USAGE.STORAGE, 140 * MiB), destroyResourcePacket(31))
  );
  assert.equal(mock.workDoneFences.length, 0, 'Must not schedule async flush while deviceLost');

  // Settling old fence must NOT double-destroy buf30
  staleFence.resolve();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(buf30.destroyCount, 1, 'Stale fence settlement never double-destroys');

  proc.destroy();
});

// ---------------------------------------------------------------------------
// 4. Skipped active-draw pending pipelines promoted to CRITICAL/DEMAND priority
// ---------------------------------------------------------------------------

test('#2419/#663 executePresentRenderDraw promotes skipped pending render pipelines to CRITICAL/DEMAND ahead of queued compiles', async () => {
  const startedOrder = [];
  const resolvers = [];
  const mock = createMockWebGpu({
    createRenderPipelineAsync(desc) {
      const tag = desc.vertex?.module?.code || 'unknown';
      startedOrder.push(tag);
      return new Promise((resolve) => {
        resolvers.push(() =>
          resolve({
            kind: 'GPURenderPipeline',
            desc,
            getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
          })
        );
      });
    },
  });

  const asyncCache = new AsyncPipelineCache({ device: mock.device, maxConcurrentCompiles: 2 });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    asyncPipelineCache: asyncCache,
  });
  installRenderStatePackets(proc);

  // Create 5 distinct VS shaders so each pipeline is uniquely identifiable in startedOrder.
  const fs = '@fragment fn fs_m() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  const shaderPkts = [createShaderModulePacket(100, SHADER_STAGE.FRAGMENT, fs)];
  for (let i = 1; i <= 5; i += 1) {
    shaderPkts.push(
      createShaderModulePacket(
        i,
        SHADER_STAGE.VERTEX,
        `@vertex fn vs_${i}() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); } // P${i}`
      )
    );
  }
  // Enqueue 5 render pipelines: P1 & P2 start immediately (cap=2); P3, P4, P5 sit queued FIFO at NORMAL(10).
  proc.executeCommandBuffer(
    concat(
      ...shaderPkts,
      createRenderPipeline2Packet(201, 1, 100, 0),
      createRenderPipeline2Packet(202, 2, 100, 0),
      createRenderPipeline2Packet(203, 3, 100, 0),
      createRenderPipeline2Packet(204, 4, 100, 0),
      createRenderPipeline2Packet(205, 5, 100, 0)
    )
  );
  assert.equal(startedOrder.length, 2, 'Cap=2 starts P1 and P2 first');
  assert.equal(asyncCache.getStats().drawPreemptions, 0);

  // Issue an active draw using pipeline 205 (last in FIFO queue!).
  proc.executeCommandBuffer(
    concat(beginFramePacket(), setPipelinePacket(205), drawPacket(3, 1, 0, 0), presentPacket())
  );
  assert.ok(proc.getAsyncPipelineStats().pendingAsyncPipelineSkips >= 1, 'Draw skipped while pipeline 205 is pending');
  assert.equal(asyncCache.getStats().drawPreemptions, 1, 'Pipeline 205 immediately promoted via promoteOnDraw');

  // Complete one in-flight compile -> pipeline 205 MUST start next (ahead of P3 & P4)!
  resolvers.shift()();
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(startedOrder.length, 3);
  assert.ok(startedOrder[2].includes('// P5'), `Expected P5 to jump ahead of P3/P4, got: ${startedOrder[2]}`);

  // Drain remaining compiles cleanly.
  while (resolvers.length > 0) {
    resolvers.shift()();
    await new Promise((r) => setTimeout(r, 0));
  }
  await asyncCache.whenIdle();
  proc.destroy();
});

test('#2419/#663 render draw fallback calls promote(id, "critical", "render") and compute dispatch calls promote(id, 20, "compute")', () => {
  const promoteCalls = [];
  const mock = createMockWebGpu();
  const customCache = {
    compileRenderPipeline: () => new Promise(() => {}),
    compileComputePipeline: () => new Promise(() => {}),
    promote(id, priority, kind) {
      promoteCalls.push({ id, priority, kind });
      return true;
    },
    isPending: () => true,
    delete() {},
    whenIdle: () => Promise.resolve(),
    getStats: () => ({ pending: 2, activeCompiles: 0 }),
  };

  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    asyncPipelineCache: customCache,
  });
  installRenderStatePackets(proc);

  proc.executeCommandBuffer(
    concat(
      createShaderModulePacket(1, SHADER_STAGE.VERTEX, '@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }'),
      createShaderModulePacket(2, SHADER_STAGE.FRAGMENT, '@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }'),
      createShaderModulePacket(3, SHADER_STAGE.COMPUTE, '@compute @workgroup_size(1) fn cs() {}'),
      createRenderPipeline2Packet(301, 1, 2, 0),
      createComputePipeline2Packet(302, 3, 0),
      beginFramePacket(),
      setPipelinePacket(301),
      drawPacket(3, 1, 0, 0),
      setComputePipelinePacket(302),
      dispatchComputePacket(1, 1, 1),
      presentPacket()
    )
  );

  assert.deepEqual(promoteCalls, [
    { id: 301, priority: 'critical', kind: 'render' },
    { id: 302, priority: 20, kind: 'compute' },
  ]);

  // Also verify direct wgpu_pass_dispatch.executePresentRenderDraw path (without render_state_packets pre-pass).
  const directPromoteCalls = [];
  const directProc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    asyncPipelineCache: {
      promote(id, priority, kind) {
        directPromoteCalls.push({ id, priority, kind });
        return true;
      },
      isPending: (id) => id === 401 || id === 402,
      delete() {},
      whenIdle: () => Promise.resolve(),
      getStats: () => ({ pending: 2, activeCompiles: 1 }),
    },
  });
  directProc._passCommands.push(
    { type: 'setPipeline', pipelineId: 401, pipeline: null },
    { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
    { type: 'setComputePipeline', pipelineId: 402 },
    { type: 'dispatchCompute', workgroupX: 1, workgroupY: 1, workgroupZ: 1 }
  );
  directProc._flushPresent();
  assert.equal(directProc._pendingAsyncPipelineSkips, 2, 'Direct pass dispatch increments _pendingAsyncPipelineSkips');
  assert.deepEqual(directPromoteCalls, [
    { id: 401, priority: 'critical', kind: 'render' },
    { id: 402, priority: 20, kind: 'compute' },
  ]);

  directProc.destroy();
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 5. bind_group_packet_codec preserves real texture metadata on sampleType fallback
// ---------------------------------------------------------------------------

test('#2419/#663 sampleType dummy fallback preserves planeTextureId, textureObj, viewDesc, and textureFormat for layout:auto remapping', () => {
  // Device WITHOUT float32-filterable so r32float also hits unfilterable-float fallback.
  const mock = createMockWebGpu({ features: [] });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
  });
  // Disable twins on processor so depth32float cannot use a twin (and MSAA depth never can).
  proc._textureTwins = null;
  const handler = installRenderStatePackets(proc);
  handler._textureTwins = null;

  // Format codes (TEXTURE_FORMAT_NAMES_V2):
  // 48 = 'depth32float', 14 = 'r32uint', 16 = 'r32float'
  proc.executeCommandBuffer(
    concat(
      // Tex 10: multisampled 4x depth32float (cannot use twin!)
      createTexture2Packet(10, { width: 32, height: 32, sampleCount: 4, formatCode: 48, usage: 0x04 | 0x10 }),
      // Tex 11: 1x depth32float (twins unavailable)
      createTexture2Packet(11, { width: 32, height: 32, sampleCount: 1, formatCode: 48, usage: 0x04 | 0x10 }),
      // Tex 12: 1x r32float (unfilterable without float32-filterable)
      createTexture2Packet(12, { width: 32, height: 32, sampleCount: 1, formatCode: 16, usage: 0x04 }),
      // Tex 13: 1x r32uint (integer texture)
      createTexture2Packet(13, { width: 32, height: 32, sampleCount: 1, formatCode: 14, usage: 0x04 }),
      createSamplerPacket(50),
      // Explicit BGL expecting sampleType:'float' on slots 0..3 (type=2 -> texture, subtype=0 -> float, flags=1 -> multisampled for slot 0)
      createBindGroupLayoutPacket(20, [
        { binding: 0, visibility: 0x2, type: 2, subtype: 0, dimension: 2, flags: 1 }, // float multisampled
        { binding: 1, visibility: 0x2, type: 2, subtype: 0, dimension: 2, flags: 0 }, // float 2d
        { binding: 2, visibility: 0x2, type: 2, subtype: 0, dimension: 2, flags: 0 }, // float 2d
        { binding: 3, visibility: 0x2, type: 2, subtype: 0, dimension: 2, flags: 0 }, // float 2d
        { binding: 4, visibility: 0x2, type: 1, subtype: 0, dimension: 0, flags: 0 }, // filtering sampler
      ]),
      createBindGroup2Packet(30, 20, [
        { binding: 0, type: 1, id: 10 },
        { binding: 1, type: 1, id: 11 },
        { binding: 2, type: 1, id: 12 },
        { binding: 3, type: 1, id: 13 },
        { binding: 4, type: 2, id: 50 },
      ])
    )
  );

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(handler.telemetry.bindGroupValidationFallbacks, 3, 'MS depth, 1x depth, and r32uint fell back to dummy on explicit BGL');
  assert.equal(handler.telemetry.unfilterableFloatFallbacks, 1, 'r32float hit unfilterable-float fallback on explicit BGL');

  const tex10 = proc.textures.get(10);
  const tex11 = proc.textures.get(11);
  const tex12 = proc.textures.get(12);
  const tex13 = proc.textures.get(13);

  // Explicit BGL itself must have received dummy views (NOT the incompatible real textures).
  const explicitBg = proc.bindGroups.get(30);
  assert.ok(explicitBg);
  for (let b = 0; b < 4; b += 1) {
    const entry = explicitBg.desc.entries.find((e) => e.binding === b);
    assert.ok(entry && entry.resource);
    assert.notEqual(entry.resource.texture, proc.textures.get(10 + b), `explicit BGL binding ${b} uses safe dummy`);
  }

  // Descriptor resources MUST preserve real planeTextureId, textureObj, viewDesc, and textureFormat!
  const bgDesc = handler.bindGroupDescriptors.get(30);
  assert.ok(bgDesc);
  const byBinding = new Map(bgDesc.resources.map((r) => [r.binding, r]));

  assert.equal(byBinding.get(0).planeTextureId, 10);
  assert.equal(byBinding.get(0).textureObj, tex10);
  assert.equal(byBinding.get(0).textureFormat, 'depth32float');
  assert.equal(byBinding.get(0).multisampled, true);
  assert.ok(byBinding.get(0).viewDesc);
  assert.equal(byBinding.get(0).entryUsedDummy, true);
  assert.equal(byBinding.get(0).isDummy, false);

  assert.equal(byBinding.get(1).planeTextureId, 11);
  assert.equal(byBinding.get(1).textureObj, tex11);
  assert.equal(byBinding.get(1).textureFormat, 'depth32float');
  assert.ok(byBinding.get(1).viewDesc);
  assert.equal(byBinding.get(1).entryUsedDummy, true);
  assert.equal(byBinding.get(1).isDummy, false);

  assert.equal(byBinding.get(2).planeTextureId, 12);
  assert.equal(byBinding.get(2).textureObj, tex12);
  assert.equal(byBinding.get(2).textureFormat, 'r32float');
  assert.ok(byBinding.get(2).viewDesc);
  assert.equal(byBinding.get(2).entryUsedDummy, true);
  assert.equal(byBinding.get(2).isDummy, false);

  assert.equal(byBinding.get(3).planeTextureId, 13);
  assert.equal(byBinding.get(3).textureObj, tex13);
  assert.equal(byBinding.get(3).textureFormat, 'r32uint');
  assert.ok(byBinding.get(3).viewDesc);
  assert.equal(byBinding.get(3).entryUsedDummy, true);
  assert.equal(byBinding.get(3).isDummy, false);

  // Remap into a layout:'auto' pipeline that actually declares matching WGSL texture types:
  // binding 0: texture_depth_multisampled_2d
  // binding 1: texture_depth_2d
  // binding 2: unfilterable-float texture_2d<f32>
  // binding 3: texture_2d<u32>
  const autoPipe = mock.device.createRenderPipeline({ layout: 'auto' });
  const autoPipeMeta = {
    autoLayoutRemap: true,
    wgslBindings: [
      { binding: 0, kind: 'texture', viewDimension: '2d', sampleType: 'depth', multisampled: true },
      { binding: 1, kind: 'texture', viewDimension: '2d', sampleType: 'depth', multisampled: false },
      { binding: 2, kind: 'texture', viewDimension: '2d', sampleType: 'unfilterable-float', multisampled: false },
      { binding: 3, kind: 'texture', viewDimension: '2d', sampleType: 'uint', multisampled: false },
    ],
  };

  const remappedRes = handler._getOrCreateRemappedBindGroup(
    false,
    700,
    autoPipe,
    autoPipeMeta.wgslBindings,
    30,
    bgDesc,
    null
  );
  assert.equal(remappedRes.status, 'ok');
  const remapped = remappedRes.bindGroup;
  assert.ok(remapped && remapped.desc && Array.isArray(remapped.desc.entries));
  const remappedByBinding = new Map(remapped.desc.entries.map((e) => [e.binding, e.resource]));
  assert.equal(remappedByBinding.get(0).texture, tex10, 'layout:auto binds REAL multisampled depth32float texture');
  assert.equal(remappedByBinding.get(1).texture, tex11, 'layout:auto binds REAL 1x depth32float texture');
  assert.equal(remappedByBinding.get(2).texture, tex12, 'layout:auto binds REAL r32float unfilterable-float texture');
  assert.equal(remappedByBinding.get(3).texture, tex13, 'layout:auto binds REAL r32uint integer texture');

  // Verify 2-binding float+sampler PresentX fast path does NOT mistakenly bind incompatible depth/uint textures!
  const pxPipe = mock.device.createRenderPipeline({ layout: 'auto' });
  const pxPipeMeta = {
    autoLayoutRemap: true,
    wgslBindings: [
      { binding: 0, kind: 'texture', viewDimension: '2d', sampleType: 'float', multisampled: false },
      { binding: 1, kind: 'sampler', comparison: false },
    ],
  };
  const remappedFloatRes = handler._getOrCreateRemappedBindGroup(
    false,
    701,
    pxPipe,
    pxPipeMeta.wgslBindings,
    30,
    bgDesc,
    null
  );
  assert.equal(remappedFloatRes.status, 'ok');
  const remappedFloat = remappedFloatRes.bindGroup;
  assert.ok(remappedFloat && remappedFloat.desc);
  const floatTexEntry = remappedFloat.desc.entries.find((e) => e.binding === 0);
  assert.notEqual(floatTexEntry.resource.texture, tex10, 'float slot must not bind MS depth texture');
  assert.notEqual(floatTexEntry.resource.texture, tex11, 'float slot must not bind 1x depth texture without twin');
  assert.notEqual(floatTexEntry.resource.texture, tex12, 'float slot must not bind unfilterable r32float');
  assert.notEqual(floatTexEntry.resource.texture, tex13, 'float slot must not bind r32uint');

  proc.destroy();
});
