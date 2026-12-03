import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

import {
  SHADER_STAGE,
  WGPK_HEADER_BYTES,
  WGPK_ENTRY_BYTES,
  fnv1a64,
  formatHashHex,
  buildWgslPackBuffer,
  WgslPackCache,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const shaderModuleLruMod = require('../web/workers/shader_module_lru.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const { WebGpuPipelineCache } = require('../web/workers/pipeline_cache.js');
const { ReflectionRegistry } = require('../web/workers/reflection_loader.js');
const { MemoryPressureController } = require('../web/workers/memory_pressure.js');
const guards = require('../web/workers/bind_group_layout_guards.js');

const {
  DEFAULT_MAX_LIVE_SHADER_MODULES,
  ESTIMATED_SHADER_MODULE_AST_BYTES,
  ShaderModuleLru,
  createShaderModuleLru,
} = shaderModuleLruMod;

function concat(...arrays) {
  const total = arrays.reduce((sum, a) => sum + a.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.byteLength;
  }
  return out;
}

function packet(opcode, payload) {
  const p = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const buf = new Uint8Array(8 + p.byteLength);
  const v = new DataView(buf.buffer);
  v.setUint16(0, opcode, true);
  v.setUint16(2, 0, true);
  v.setUint32(4, p.byteLength, true);
  buf.set(p, 8);
  return buf;
}

function u32Packet(opcode, words) {
  const buf = new ArrayBuffer(words.length * 4);
  const v = new DataView(buf);
  for (let i = 0; i < words.length; i += 1) {
    v.setUint32(i * 4, words[i], true);
  }
  return packet(opcode, new Uint8Array(buf));
}

function createShaderPacket(id, stage, text) {
  const enc = new TextEncoder().encode(text);
  const buf = new ArrayBuffer(16 + enc.byteLength);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, enc.byteLength, true);
  v.setUint32(12, 0, true);
  new Uint8Array(buf, 16).set(enc);
  return packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
}

function createBufferPacket(id, usage, byteSize) {
  const buf = new ArrayBuffer(16);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, usage, true);
  v.setBigUint64(8, BigInt(byteSize), true);
  return packet(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
}

function bindGroupLayoutPacket(id, entries, flags = 0, contentId = 0n) {
  const buf = new ArrayBuffer(24 + entries.length * 24);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, entries.length, true);
  v.setUint32(8, flags, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, contentId, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const base = 24 + i * 24;
    v.setUint32(base, e.binding, true);
    v.setUint32(base + 4, e.visibility, true);
    v.setUint8(base + 8, e.type);
    v.setUint8(base + 9, e.subtype || 0);
    v.setUint8(base + 10, e.dimension || 0);
    v.setUint8(base + 11, e.flags || 0);
    v.setUint32(base + 12, e.storageFormat || 0, true);
    v.setBigUint64(base + 16, BigInt(e.minBindingSize || 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
}

function pipelineLayoutPacket(id, bglIds, flags = 0, contentId = 0n) {
  const buf = new ArrayBuffer(24 + bglIds.length * 4);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, bglIds.length, true);
  v.setUint32(8, flags, true);
  v.setUint32(12, 0, true);
  v.setBigUint64(16, contentId, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    v.setUint32(24 + i * 4, bglIds[i], true);
  }
  return packet(V2_OPCODES.CREATE_PIPELINE_LAYOUT, new Uint8Array(buf));
}

function bindGroup2Packet(id, layoutId, entries) {
  const buf = new ArrayBuffer(16 + entries.length * 48);
  const v = new DataView(buf);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, entries.length, true);
  v.setUint32(12, 0, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const base = 16 + i * 48;
    v.setUint32(base, e.binding, true);
    v.setUint32(base + 4, e.type, true);
    v.setUint32(base + 8, e.id, true);
    v.setUint16(base + 12, e.arrayIndex || 0, true);
    v.setUint16(base + 14, 0, true);
    v.setBigUint64(base + 16, BigInt(e.offset || 0), true);
    v.setBigUint64(base + 24, BigInt(e.size || 0), true);
  }
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, new Uint8Array(buf));
}

function setBindGroup2Packet(groupIndex, bindGroupId, dynOffsets = []) {
  const buf = new ArrayBuffer(16 + dynOffsets.length * 4);
  const v = new DataView(buf);
  v.setUint32(0, groupIndex, true);
  v.setUint32(4, bindGroupId, true);
  v.setUint32(8, dynOffsets.length, true);
  v.setUint32(12, 0, true);
  for (let i = 0; i < dynOffsets.length; i += 1) {
    v.setUint32(16 + i * 4, dynOffsets[i], true);
  }
  return packet(V2_OPCODES.SET_BIND_GROUP2, new Uint8Array(buf));
}

function createComputePipeline2Packet(id, csId, layoutId) {
  const p = new Uint8Array(32);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  v.setUint32(8, layoutId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, p);
}

function createRenderPipelineV1Packet(id, vsId, fsId, stride = 0, topology = 0) {
  return u32Packet(OPCODES.CREATE_RENDER_PIPELINE, [id, vsId, fsId, stride, topology, 0]);
}

function createStrictMockWebGpu({ limits = {}, asyncControlled = false } = {}) {
  const calls = {
    createBuffer: [],
    createShaderModule: [],
    createBindGroupLayout: [],
    createPipelineLayout: [],
    createBindGroup: [],
    createComputePipeline: [],
    createComputePipelineAsync: [],
    createRenderPipeline: [],
    createRenderPipelineAsync: [],
    dispatches: [],
    draws: [],
    submits: 0,
  };
  const validationErrors = [];
  const pendingAsyncResolvers = [];
  let nextHandle = 1;

  const effectiveLimits = {
    maxBindGroups: 4,
    maxSampledTexturesPerShaderStage: 16,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 4,
    maxUniformBuffersPerShaderStage: 12,
    maxSamplersPerShaderStage: 16,
    ...limits,
  };

  const device = {
    features: new Set(),
    limits: effectiveLimits,
    createBuffer(desc) {
      const b = { kind: 'GPUBuffer', handle: nextHandle++, size: desc.size, usage: desc.usage, destroy() {} };
      calls.createBuffer.push({ desc, result: b });
      return b;
    },
    createTexture(desc) {
      const t = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        format: desc.format,
        dimension: desc.dimension || '2d',
        createView(vd) {
          return { kind: 'GPUTextureView', textureHandle: t.handle, viewDesc: vd };
        },
        destroy() {},
      };
      return t;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc };
    },
    createShaderModule(desc) {
      const m = {
        kind: 'GPUShaderModule',
        handle: nextHandle++,
        label: desc.label || `mod-${nextHandle}`,
        code: desc.code,
        getCompilationInfo: async () => ({ messages: [] }),
      };
      calls.createShaderModule.push({ desc, result: m });
      return m;
    },
    createBindGroupLayout(desc) {
      const check = guards.checkPerStageBindingLimits(desc && desc.entries, device);
      if (!check.ok) {
        validationErrors.push(`createBindGroupLayout over limit: ${check.reason}`);
      }
      const bgl = { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
      calls.createBindGroupLayout.push({ desc, result: bgl });
      return bgl;
    },
    createPipelineLayout(desc) {
      const bgls = (desc && desc.bindGroupLayouts) || [];
      if (bgls.some((g) => !g)) {
        validationErrors.push('createPipelineLayout received null bindGroupLayout');
      } else {
        const bglDescs = bgls.map((g) => g.desc).filter(Boolean);
        const check = guards.checkPerStageBindingLimits(bglDescs, device);
        if (!check.ok) {
          validationErrors.push(`createPipelineLayout over limit: ${check.reason}`);
        }
      }
      const pl = { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
      calls.createPipelineLayout.push({ desc, result: pl });
      return pl;
    },
    createBindGroup(desc) {
      const bg = { kind: 'GPUBindGroup', handle: nextHandle++, desc };
      calls.createBindGroup.push({ desc, result: bg });
      return bg;
    },
    createComputePipeline(desc) {
      const cp = {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: (i) => ({ kind: 'autoBgl', index: i }),
      };
      calls.createComputePipeline.push({ desc, result: cp });
      return cp;
    },
    createComputePipelineAsync(desc) {
      const cp = {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: (i) => ({ kind: 'autoBgl', index: i }),
      };
      calls.createComputePipelineAsync.push({ desc, result: cp });
      if (!asyncControlled) {
        return Promise.resolve(cp);
      }
      return new Promise((resolve, reject) => {
        pendingAsyncResolvers.push({ kind: 'compute', desc, pipeline: cp, resolve, reject });
      });
    },
    createRenderPipeline(desc) {
      const rp = {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: (i) => ({ kind: 'autoBgl', index: i }),
      };
      calls.createRenderPipeline.push({ desc, result: rp });
      return rp;
    },
    createRenderPipelineAsync(desc) {
      const rp = {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: (i) => ({ kind: 'autoBgl', index: i }),
      };
      calls.createRenderPipelineAsync.push({ desc, result: rp });
      if (!asyncControlled) {
        return Promise.resolve(rp);
      }
      return new Promise((resolve, reject) => {
        pendingAsyncResolvers.push({ kind: 'render', desc, pipeline: rp, resolve, reject });
      });
    },
    createCommandEncoder() {
      return {
        beginRenderPass: () => ({
          setPipeline() {},
          setVertexBuffer() {},
          setIndexBuffer() {},
          setBindGroup() {},
          setViewport() {},
          setScissorRect() {},
          setBlendConstant() {},
          setStencilReference() {},
          draw(...args) {
            calls.draws.push(args);
          },
          drawIndexed() {},
          end() {},
        }),
        beginComputePass: () => ({
          setPipeline() {},
          setBindGroup() {},
          dispatchWorkgroups(...args) {
            calls.dispatches.push(args);
          },
          end() {},
        }),
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {
        calls.submits += 1;
      },
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ createView: () => ({ kind: 'swapchainView' }) }),
  };

  return { device, ctx, calls, validationErrors, pendingAsyncResolvers };
}

function createRangeMockFetch(filesByUrl) {
  const requests = [];
  const fetchImpl = async (url, init = {}) => {
    const raw = filesByUrl[url];
    if (!raw) {
      return { ok: false, status: 404, statusText: 'Not Found', headers: new Headers() };
    }
    const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
    const headersIn = init.headers || {};
    const rangeHeader =
      typeof headersIn.get === 'function'
        ? headersIn.get('Range') || headersIn.get('range')
        : headersIn.Range || headersIn.range || null;
    if (rangeHeader) {
      const m = /^bytes=(\d+)-(\d+)$/i.exec(String(rangeHeader).trim());
      assert.ok(m, `unexpected Range header: ${rangeHeader}`);
      const start = Number(m[1]);
      const end = Math.min(Number(m[2]), bytes.byteLength - 1);
      const slice = bytes.slice(start, end + 1);
      requests.push({ url, range: rangeHeader, start, end, bytesSent: slice.byteLength });
      return {
        ok: true,
        status: 206,
        statusText: 'Partial Content',
        headers: new Headers({
          'Content-Range': `bytes ${start}-${end}/${bytes.byteLength}`,
          'Content-Length': String(slice.byteLength),
          'Accept-Ranges': 'bytes',
        }),
        async arrayBuffer() {
          return slice.buffer.slice(slice.byteOffset, slice.byteOffset + slice.byteLength);
        },
      };
    }
    requests.push({ url, range: null, bytesSent: bytes.byteLength });
    return {
      ok: true,
      status: 200,
      statusText: 'OK',
      headers: new Headers({ 'Content-Length': String(bytes.byteLength), 'Accept-Ranges': 'bytes' }),
      async arrayBuffer() {
        return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      },
    };
  };
  return { fetch: fetchImpl, requests };
}

// =============================================================================
// 1. UMD Dual-Compatibility & Classic Web Worker Isolation
// =============================================================================

test('#2419/#663 shader_module_lru.js: Node CJS + classic Web Worker VM dual export, double importScripts safety, zero lexical leaks', () => {
  assert.strictEqual(globalThis.PlayGta6ShaderModuleLru, shaderModuleLruMod);
  assert.equal(Object.isFrozen(shaderModuleLruMod), true);
  assert.equal(DEFAULT_MAX_LIVE_SHADER_MODULES, 256);
  assert.equal(shaderModuleLruMod.DEFAULT_MAX_WGSL_BYTES, 64 * 1024 * 1024);
  assert.equal(typeof ShaderModuleLru, 'function');
  assert.equal(typeof createShaderModuleLru, 'function');

  const sandbox = {
    console,
    Map,
    Set,
    WeakMap,
    BigInt,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
  };
  const vmCtx = vm.createContext(sandbox);
  vmCtx.self = vmCtx;
  vmCtx.globalThis = vmCtx;
  const src = readFileSync(path.join(WORKERS_DIR, 'shader_module_lru.js'), 'utf8');

  vmCtx.importScripts = (rel) => {
    const full = path.resolve(WORKERS_DIR, rel);
    vm.runInContext(readFileSync(full, 'utf8'), vmCtx, { filename: full });
  };

  assert.doesNotThrow(() => vmCtx.importScripts('./shader_module_lru.js'));
  assert.doesNotThrow(() => vmCtx.importScripts('./shader_module_lru.js'), 'double importScripts must not throw');
  assert.ok(vmCtx.PlayGta6ShaderModuleLru, 'globalThis.PlayGta6ShaderModuleLru must be defined');
  assert.equal(vmCtx.PlayGta6ShaderModuleLru.DEFAULT_MAX_LIVE_SHADER_MODULES, 256);
  assert.equal(vmCtx.PlayGta6ShaderModuleLru.DEFAULT_MAX_WGSL_BYTES, 64 * 1024 * 1024);

  // Zero leaked top-level lexical declarations
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const DEFAULT_MAX_LIVE_SHADER_MODULES = 0;
      const ESTIMATED_SHADER_MODULE_AST_BYTES = 0;
      class ShaderModuleLru {}
      const exportedApi = null;
      `,
      vmCtx
    );
  });

  // Functional smoke check inside the VM
  const stats = vm.runInContext(
    `(() => {
      const lru = new PlayGta6ShaderModuleLru.ShaderModuleLru({ maxLive: 2 });
      lru.touch(1); lru.touch(2); lru.touch(3);
      lru.evictIfNeeded();
      return lru.getStats();
    })()`,
    vmCtx
  );
  assert.equal(stats.liveCount, 2);
  assert.equal(stats.evictions, 1);
  assert.ok(src.includes('PlayGta6ShaderModuleLru'));
});

// =============================================================================
// 2. ShaderModuleLru Core Data Structure Unit Tests (PR #2709 parity)
// =============================================================================

test('#2419/#663 ShaderModuleLru: O(1) touch ordering, ref-counted pin/unpin, predicate skipping, delete/clear, and telemetry', () => {
  const lru = createShaderModuleLru({ maxLive: 2 });
  assert.equal(lru.empty, true);
  assert.equal(lru.size, 0);
  assert.equal(lru.liveCount, 0);
  assert.equal(lru.contains(10), false);
  assert.equal(lru.delete(10), false);

  // Insert 1 (oldest), 2, 3, 4 (newest)
  lru.touch(1);
  lru.touch(2);
  lru.touch(3);
  lru.touch(4);
  assert.equal(lru.liveCount, 4);
  assert.equal(lru.peakLiveCount, 4);

  // Touch 1 -> MRU; order oldest->newest is [2, 3, 4, 1].
  lru.touch(1);
  // Repeat tail touch (fast path: no order change).
  lru.touch(1);

  const evicted = [];
  const n1 = lru.evictIfNeeded(
    2,
    () => true,
    (id) => {
      assert.equal(lru.contains(id), false, 'id must be removed from LRU before onEvict callback');
      evicted.push(id);
    }
  );
  assert.equal(n1, 2);
  assert.deepEqual(evicted, [2, 3]);
  assert.equal(lru.liveCount, 2);
  assert.equal(lru.contains(1), true);
  assert.equal(lru.contains(4), true);
  assert.equal(lru.wasEvicted(2), true);
  assert.equal(lru.wasEvicted(3), true);

  // Re-materializing evicted id 2 updates telemetry and clears evicted flag.
  lru.recordRematerialization(2);
  assert.equal(lru.rematerializations, 1);
  assert.equal(lru.wasEvicted(2), false);
  assert.equal(lru.contains(2), true);

  // Order oldest->newest: [4, 1, 2]. Add 5, 6 -> [4, 1, 2, 5, 6].
  lru.touch(5);
  lru.touch(6);

  // Ref-counted pin: double-pin 4, single-pin 5, and predicate-skip 2.
  assert.equal(lru.pin(4), 1);
  assert.equal(lru.pin(4), 2);
  assert.equal(lru.pin(5), 1);
  assert.equal(lru.isPinned(4), true);
  assert.equal(lru.pinnedCount, 2);

  // Unpinning 4 once keeps it pinned (refcount 1)!
  assert.equal(lru.unpin(4), 1);
  assert.equal(lru.isPinned(4), true);

  // Evict down to 3: skips pinned 4, evicts 1, skips predicate-blocked 2, skips pinned 5, evicts 6.
  evicted.length = 0;
  const n2 = lru.evictIfNeeded(
    3,
    (id) => id !== 2,
    (id) => evicted.push(id)
  );
  assert.equal(n2, 2);
  assert.deepEqual(evicted, [1, 6]);
  assert.equal(lru.liveCount, 3);
  assert.equal(lru.contains(4), true);
  assert.equal(lru.contains(2), true);
  assert.equal(lru.contains(5), true);

  // When all remaining entries are un-evictable, evictIfNeeded stops cleanly with 0 evictions.
  evicted.length = 0;
  assert.equal(lru.evictIfNeeded(0, () => false, (id) => evicted.push(id)), 0);
  assert.deepEqual(evicted, []);
  assert.equal(lru.liveCount, 3);

  // Unpin 4 (refcount -> 0) and 5 -> now evictable.
  assert.equal(lru.unpin(4), 0);
  assert.equal(lru.unpin(4), 0); // idempotent at 0
  assert.equal(lru.unpin(5), 0);
  assert.equal(lru.pinnedCount, 0);

  // Delete & clear
  assert.equal(lru.delete(4), true);
  assert.equal(lru.delete(4), false);
  const st = lru.getStats();
  assert.equal(st.liveCount, 2);
  assert.equal(st.evictions, 4);
  assert.equal(st.rematerializations, 1);
  assert.equal(st.peakLiveCount, 5);

  lru.clear({ resetCounters: true });
  assert.equal(lru.empty, true);
  assert.deepEqual(lru.getStats(), {
    maxLive: 2,
    liveCount: 0,
    peakLiveCount: 0,
    pinnedCount: 0,
    evictions: 0,
    rematerializations: 0,
    evictedPendingCount: 0,
  });
});

// =============================================================================
// 3. WgpuCommandProcessor End-to-End Eviction & Transparent Re-Materialization
// =============================================================================

test('#2419/#663 WgpuCommandProcessor: bounds live pack GPUShaderModules to 32, preserves metadata, and transparently re-materializes evicted shaders', async () => {
  const SHADER_COUNT = 42;
  const packEntries = [];
  for (let i = 0; i < SHADER_COUNT; i += 1) {
    const hash = 0x00a1b2c3d4000000n + BigInt(i + 1);
    // Pad > 4 KiB to exercise post-compile compaction + pack re-decode!
    const pad = `// ${'A'.repeat(4200)}\n`;
    const wgsl =
      `${pad}@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n` +
      `@compute @workgroup_size(4) fn cs_main(@builtin(local_invocation_index) idx: u32) { out[idx] = idx + ${100 + i}u; }\n`;
    packEntries.push({ hash, stage: SHADER_STAGE.COMPUTE, wgsl });
  }
  const packBuf = buildWgslPackBuffer(packEntries);
  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(packBuf, 'lru-test.wgsl.pack');

  const gpu = createStrictMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    lazyShaderCompile: 'pack',
    maxLivePackShaderModules: 32,
  });
  const handler = installRenderStatePackets(processor);

  const setupPackets = [
    createBufferPacket(10, 0x80 | 0x08 | 0x04, 64),
    bindGroupLayoutPacket(11, [{ binding: 0, visibility: 4, type: 0, subtype: 1 }]),
    pipelineLayoutPacket(12, [11]),
    bindGroup2Packet(13, 11, [{ binding: 0, type: 0, id: 10, offset: 0, size: 64 }]),
  ];
  for (let i = 0; i < SHADER_COUNT; i += 1) {
    const hex = formatHashHex(packEntries[i].hash);
    setupPackets.push(createShaderPacket(100 + i, 2, hex));
    setupPackets.push(createComputePipeline2Packet(200 + i, 100 + i, 12));
  }
  processor.executeCommandBuffer(concat(...setupPackets));
  if (processor.asyncPipelineCache && typeof processor.asyncPipelineCache.whenIdle === 'function') {
    await processor.asyncPipelineCache.whenIdle();
  }
  await new Promise((r) => setTimeout(r, 0));

  const dispatchPackets = [u32Packet(OPCODES.BEGIN_FRAME, [])];
  for (let i = 0; i < SHADER_COUNT; i += 1) {
    dispatchPackets.push(u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [200 + i]));
    dispatchPackets.push(setBindGroup2Packet(0, 13));
    dispatchPackets.push(u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]));
  }
  dispatchPackets.push(u32Packet(OPCODES.PRESENT, []));
  processor.executeCommandBuffer(concat(...dispatchPackets));

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.calls.createShaderModule.length, SHADER_COUNT);
  assert.equal(
    gpu.calls.dispatches.length,
    SHADER_COUNT,
    `expected ${SHADER_COUNT} dispatches; telemetry=${JSON.stringify(handler.getTelemetry())}`
  );

  const midLru = processor.getShaderModuleLruStats();
  assert.equal(midLru.maxLive, 32);
  assert.equal(midLru.liveCount, 32);
  assert.equal(midLru.evictions, SHADER_COUNT - 32);
  assert.equal(midLru.rematerializations, 0);
  assert.deepEqual(processor.getStats().shaderModuleLru, midLru);

  // Verify oldest shader (100) had its GPUShaderModule evicted while keeping lightweight metadata!
  const evictedEntry = processor.shaderModules.get(100);
  assert.ok(evictedEntry);
  assert.equal(evictedEntry.module, null, 'cold shader 100 GPUShaderModule must be evicted');
  assert.equal(evictedEntry._evictedByLru, true);
  assert.equal(evictedEntry.source, 'pack');
  assert.equal(evictedEntry.entryPoint, 'cs_main');
  assert.equal(evictedEntry.hashHex, formatHashHex(packEntries[0].hash));

  // Verify newest shader (141) is still live.
  assert.ok(processor.shaderModules.get(100 + SHADER_COUNT - 1).module);

  // Drop decoded WGSL text from packCache so re-materialization must re-decode and clean up after itself.
  packCache.releaseAllWgslText();
  assert.equal(packCache.getStats().wgslTextBytesRetained, 0);

  // Reuse evicted shader 100 in a new pipeline (id 300) -> transparently re-materializes!
  processor.executeCommandBuffer(createComputePipeline2Packet(300, 100, 12));
  if (processor.asyncPipelineCache && typeof processor.asyncPipelineCache.whenIdle === 'function') {
    await processor.asyncPipelineCache.whenIdle();
  }
  await new Promise((r) => setTimeout(r, 0));

  processor.executeCommandBuffer(
    concat(
      u32Packet(OPCODES.BEGIN_FRAME, []),
      u32Packet(OPCODES.SET_COMPUTE_PIPELINE, [300]),
      setBindGroup2Packet(0, 13),
      u32Packet(OPCODES.DISPATCH_COMPUTE, [1, 1, 1]),
      u32Packet(OPCODES.PRESENT, [])
    )
  );

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(gpu.calls.createShaderModule.length, SHADER_COUNT + 1);
  assert.equal(gpu.calls.dispatches.length, SHADER_COUNT + 1);

  const rematEntry = processor.shaderModules.get(100);
  assert.ok(rematEntry.module, 'shader 100 must be live again after re-materialization');
  assert.equal(rematEntry._evictedByLru, false);
  const afterLru = processor.getShaderModuleLruStats();
  assert.equal(afterLru.liveCount, 32);
  assert.equal(afterLru.evictions, SHADER_COUNT - 32 + 1);
  assert.equal(afterLru.rematerializations, 1);

  // Release pack WGSL text stayed clean (0 retained bytes after re-materialization)
  assert.equal(packCache.getStats().wgslTextBytesRetained, 0);

  processor.destroy();
  assert.equal(processor.getShaderModuleLruStats().liveCount, 0);
});

// =============================================================================
// 4. Async Pipeline Pinning, Inline Non-Eviction & MemoryPressure Pool
// =============================================================================

test('#2419/#663 WgpuCommandProcessor: pins shaders during in-flight async pipelines, never evicts inline shaders, and honors MemoryPressure trim', async () => {
  const packEntries = [];
  for (let i = 0; i < 6; i += 1) {
    packEntries.push({
      hash: 0x00beef0000000000n + BigInt(i + 1),
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n@compute @workgroup_size(1) fn cs_main() { b[0] = ${i}u; }\n`,
    });
  }
  const packCache = new WgslPackCache();
  packCache.loadPackBuffer(buildWgslPackBuffer(packEntries), 'pin-test.wgsl.pack');

  const gpu = createStrictMockWebGpu({ asyncControlled: true });
  const asyncPipelineCache = new AsyncPipelineCache({ device: gpu.device, maxConcurrentCompiles: 8 });
  const mp = new MemoryPressureController();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    asyncPipelineCache,
    memoryPressure: mp,
    maxLivePackShaderModules: 2,
  });
  const handler = installRenderStatePackets(processor);

  // Inline compacted >4KiB shader (id 900) must NEVER be tracked or evicted by ShaderModuleLru!
  const bigInlineWgsl = `// ${'Z'.repeat(4500)}\n@compute @workgroup_size(1) fn cs_main() {}\n`;

  processor.executeCommandBuffer(
    concat(
      bindGroupLayoutPacket(11, [{ binding: 0, visibility: 4, type: 0, subtype: 1 }]),
      pipelineLayoutPacket(12, [11]),
      createShaderPacket(900, 2, bigInlineWgsl),
      createShaderPacket(100, 2, formatHashHex(packEntries[0].hash)),
      createComputePipeline2Packet(200, 100, 12), // pins shader 100 while async compile is in-flight!
      createShaderPacket(101, 2, formatHashHex(packEntries[1].hash)),
      createComputePipeline2Packet(201, 101, 12),
      createShaderPacket(102, 2, formatHashHex(packEntries[2].hash)),
      createComputePipeline2Packet(202, 102, 12)
    )
  );

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(processor.shaderModules.get(900)._wasCompacted, true);
  assert.ok(processor.shaderModules.get(900).module, 'inline compacted shader must stay live');
  assert.equal(processor._shaderModuleLru.contains(900), false, 'inline shader must not enter pack LRU');

  // All 3 async pipelines are still in-flight -> shaders 100, 101, 102 are all pinned!
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 3);
  assert.equal(processor.getShaderModuleLruStats().liveCount, 3);
  assert.equal(processor.getShaderModuleLruStats().evictions, 0);
  // End-of-frame eviction must NOT evict any pinned shader!
  assert.equal(processor._evictColdShaderModules(), 0);
  assert.ok(processor.shaderModules.get(100).module);

  // Settle pipeline 201 and 202 (leaving 200 STILL in-flight so shader 100 stays pinned!).
  gpu.pendingAsyncResolvers[1].resolve(gpu.pendingAsyncResolvers[1].pipeline);
  gpu.pendingAsyncResolvers[2].resolve(gpu.pendingAsyncResolvers[2].pipeline);
  await new Promise((r) => setTimeout(r, 0));

  // Shader 100 is STILL pinned, while 101 was unpinned and evicted to enforce maxLive=2!
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 1);
  assert.equal(processor.getShaderModuleLruStats().liveCount, 2);
  assert.equal(processor.getShaderModuleLruStats().evictions, 1);
  assert.ok(processor.shaderModules.get(100).module, 'pinned shader 100 must NOT be evicted');
  assert.equal(processor.shaderModules.get(101).module, null, 'unpinned cold shader 101 must be evicted');
  assert.ok(processor.shaderModules.get(102).module, 'MRU shader 102 stays live');

  // Destroying in-flight pipeline 200 must unpin shader 100 without leaking pins!
  processor.executeCommandBuffer(u32Packet(OPCODES.DESTROY_RESOURCE, [200]));
  assert.equal(processor.getShaderModuleLruStats().pinnedCount, 0);

  // MemoryPressureController live-shader-modules pool trims remaining unpinned live shaders to 0.
  const pool = mp._pools.find((p) => p.name === 'live-shader-modules');
  assert.ok(pool, 'live-shader-modules pool must be registered with MemoryPressureController');
  assert.equal(pool.getBytes(), 2 * ESTIMATED_SHADER_MODULE_AST_BYTES);
  const reclaimed = pool.trimToBytes(0);
  assert.equal(reclaimed, 2 * ESTIMATED_SHADER_MODULE_AST_BYTES);
  assert.equal(processor.getShaderModuleLruStats().liveCount, 0);
  assert.ok(processor.shaderModules.get(900).module, 'inline compacted shader still untouched after trim');

  processor.destroy();
});

// =============================================================================
// 5. Ranged Pack Async Eviction & HTTP 206 Re-Materialization
// =============================================================================

test('#2419/#663 WgpuCommandProcessor: evicted ranged-pack shader transparently re-fetches via HTTP 206 Range and rebuilds pipeline', async () => {
  const entries = [];
  for (let i = 0; i < 4; i += 1) {
    entries.push({
      hash: fnv1a64(`ranged-lru-${i}`),
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `// ranged-${i} ${'R'.repeat(200)}\n@compute @workgroup_size(1) fn cs_main() {}\n`,
    });
  }
  const packBuf = buildWgslPackBuffer(entries);
  const tableEnd = WGPK_HEADER_BYTES + entries.length * WGPK_ENTRY_BYTES;
  const mock = createRangeMockFetch({ '/packs/ranged-lru.wgsl.pack': packBuf });

  const packCache = new WgslPackCache({
    fetch: mock.fetch,
    initialRangeBytes: tableEnd,
    releaseSourceAfterCompile: true,
  });
  await packCache.loadIndexFromUrl('/packs/ranged-lru.wgsl.pack');

  const gpu = createStrictMockWebGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    lazyRangedShaderCompile: true,
    maxLivePackShaderModules: 2,
  });
  const handler = installRenderStatePackets(processor);

  // Register and build pipelines for shaders 10..13 (maxLive = 2 -> oldest 10 & 11 evict!).
  for (let i = 0; i < 4; i += 1) {
    processor.executeCommandBuffer(
      concat(
        createShaderPacket(10 + i, 2, formatHashHex(entries[i].hash)),
        createComputePipeline2Packet(50 + i, 10 + i, 0)
      )
    );
    await processor.flushPendingRangedShaders();
    // Simulate ranged pack dropping decoded text after compile (as on low-RAM sessions)
    packCache.releaseAllWgslText({ includePinned: true });
  }

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(processor.getShaderModuleLruStats().liveCount, 2);
  assert.equal(processor.getShaderModuleLruStats().evictions, 2);
  assert.equal(processor.shaderModules.get(10).module, null);
  assert.ok(processor.shaderModules.get(10).lazyRanged, 'evicted ranged shader must arm lazyRanged');

  const fetchesBefore = mock.requests.length;
  // Create a new pipeline (id 99) using evicted ranged shader 10 -> re-fetches via HTTP 206 Range!
  processor.executeCommandBuffer(createComputePipeline2Packet(99, 10, 0));
  await processor.flushPendingRangedShaders();

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.ok(mock.requests.length > fetchesBefore, 'expected HTTP 206 re-fetch for evicted ranged shader');
  assert.ok(processor.shaderModules.get(10).module, 'ranged shader 10 must be re-materialized');
  assert.ok(processor.computePipelines.has(99), 'pipeline 99 must be built after ranged re-materialization');
  assert.equal(processor.getShaderModuleLruStats().rematerializations, 1);

  processor.destroy();
});

// =============================================================================
// 6. WebGpuPipelineCache ShaderModuleLru + Over-Limit BGL / PL Pre-Filtering
// =============================================================================

test('#2419/#663 WebGpuPipelineCache: pre-filters over-limit BGLs and combined PLs with zero device calls and exposes ShaderModuleLru stats', () => {
  const gpu = createStrictMockWebGpu({
    limits: {
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBuffersPerShaderStage: 12,
      maxStorageTexturesPerShaderStage: 4,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
    },
  });
  const cache = new WebGpuPipelineCache({ device: gpu.device });

  // 1) Over-limit single BGL (10 storage buffers > limit 8) -> returns null, 0 device calls!
  const overStorageEntries = Array.from({ length: 10 }, (_, i) => ({
    binding: i,
    visibility: 4,
    buffer: { type: 'storage' },
  }));
  const overBgl = cache.getOrCreateBindGroupLayout({ entries: overStorageEntries }, 'over-bgl');
  assert.equal(overBgl, null);
  assert.equal(gpu.calls.createBindGroupLayout.length, 0);
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(cache.getStats().overLimitBindGroupLayouts, 1);

  // 2) Passing a null/over-limit BGL to getOrCreatePipelineLayout -> returns null, 0 device calls!
  assert.equal(cache.getOrCreatePipelineLayout({ bindGroupLayouts: [overBgl] }, 'over-pl-null'), null);
  assert.equal(gpu.calls.createPipelineLayout.length, 0);
  assert.equal(cache.getStats().overLimitPipelineLayouts, 1);

  // 3) Two valid BGLs (5 + 5 = 10 > 8 storage buffers) -> 2 BGL calls, 0 PL calls!
  const bglA = cache.getOrCreateBindGroupLayout(
    {
      entries: Array.from({ length: 5 }, (_, i) => ({
        binding: i,
        visibility: 4,
        buffer: { type: 'storage' },
      })),
    },
    'valid-a'
  );
  const bglB = cache.getOrCreateBindGroupLayout(
    {
      entries: Array.from({ length: 5 }, (_, i) => ({
        binding: i,
        visibility: 4,
        buffer: { type: 'read-only-storage' },
      })),
    },
    'valid-b'
  );
  assert.ok(bglA && bglB);
  assert.equal(gpu.calls.createBindGroupLayout.length, 2);

  const combinedOverPl = cache.getOrCreatePipelineLayout({ bindGroupLayouts: [bglA, bglB] }, 'combined-over');
  assert.equal(combinedOverPl, null);
  assert.equal(gpu.calls.createPipelineLayout.length, 0);
  assert.deepEqual(gpu.validationErrors, []);
  assert.equal(cache.getStats().overLimitPipelineLayouts, 2);

  // 4) Valid single BGL pipeline layout succeeds cleanly.
  const okPl = cache.getOrCreatePipelineLayout({ bindGroupLayouts: [bglA] }, 'ok-pl');
  assert.ok(okPl);
  assert.equal(gpu.calls.createPipelineLayout.length, 1);
  assert.deepEqual(gpu.validationErrors, []);

  // 5) ShaderModuleLru telemetry exposed cleanly (non-enumerable on getStats()).
  const lruStats = cache.getShaderModuleLruStats();
  assert.ok(lruStats);
  assert.equal(lruStats.liveCount, 0);
  assert.deepEqual(cache.getStats().shaderModuleLru, lruStats);
  assert.equal(Object.prototype.propertyIsEnumerable.call(cache.getStats(), 'shaderModuleLru'), false);
});

// =============================================================================
// 7. Full Over-Limit BGL/PL Pre-Filtering Parity (Binary Packets + ReflectionRegistry)
// =============================================================================

test('#2419/#663 Pre-filter over-limit BGL/PL across all 5 stage limits (binary packets + ReflectionRegistry) with 0 WebGPU validation errors', () => {
  const gpu = createStrictMockWebGpu({
    limits: {
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBuffersPerShaderStage: 12,
      maxStorageTexturesPerShaderStage: 4,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
    },
  });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'rgba8unorm' });
  const handler = installRenderStatePackets(processor);

  // Test all 5 resource categories exceeding device.limits in a single BGL + PL referencing each:
  const cases = [
    { bglId: 500, plId: 501, count: 10, type: 0, subtype: 1 }, // storage buffers (10 > 8)
    { bglId: 502, plId: 503, count: 14, type: 0, subtype: 0 }, // uniform buffers (14 > 12)
    { bglId: 504, plId: 505, count: 6, type: 3, subtype: 0, dimension: 2, storageFormat: 22 }, // storage textures (6 > 4, rgba8unorm=22)
    { bglId: 506, plId: 507, count: 18, type: 2, subtype: 0, dimension: 2 }, // sampled textures (18 > 16)
    { bglId: 508, plId: 509, count: 18, type: 1, subtype: 0 }, // samplers (18 > 16)
  ];

  const packets = [];
  for (const c of cases) {
    const entries = Array.from({ length: c.count }, (_, i) => ({
      binding: i,
      visibility: 4, // COMPUTE
      type: c.type,
      subtype: c.subtype,
      dimension: c.dimension || 0,
      storageFormat: c.storageFormat || 0,
    }));
    packets.push(bindGroupLayoutPacket(c.bglId, entries));
    packets.push(pipelineLayoutPacket(c.plId, [c.bglId]));
  }

  // Also 2 individually valid BGLs (5 + 5 storage buffers) whose combined PL exceeds limit 8!
  const halfEntries = Array.from({ length: 5 }, (_, i) => ({
    binding: i,
    visibility: 4,
    type: 0,
    subtype: 1,
  }));
  packets.push(bindGroupLayoutPacket(520, halfEntries));
  packets.push(bindGroupLayoutPacket(521, halfEntries));
  packets.push(pipelineLayoutPacket(522, [520, 521]));

  processor.executeCommandBuffer(concat(...packets));

  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.deepEqual(gpu.validationErrors, [], 'zero WebGPU validation errors across all over-limit BGL/PL cases');
  assert.equal(gpu.calls.createBindGroupLayout.length, 2, 'only the 2 valid half-BGLs should hit device');
  assert.equal(gpu.calls.createPipelineLayout.length, 0, 'zero over-limit PLs should hit device');

  const rsStats = handler.getStats();
  assert.equal(rsStats.overLimitBindGroupLayouts, 5);
  assert.equal(rsStats.overLimitPipelineLayouts, 6);
  assert.equal(rsStats.stageLimitLayoutSkips, 6);
  assert.equal(handler.pipelineLayouts.get(501), 'auto');
  assert.equal(handler.pipelineLayouts.get(522), 'auto');
  assert.equal(handler.pipelineLayoutMeta.get(522).overLimits, true);

  // ReflectionRegistry.buildPipelineLayout + WgpuCommandProcessor v1 reflected pipeline fallback:
  const reg = new ReflectionRegistry();
  const vsHash = 0x1111222233334444n;
  const fsHash = 0x5555666677778888n;
  reg.loadStageReflection({
    schema: 'playgta6-stage-reflection',
    version: 1,
    stages: {
      [formatHashHex(vsHash)]: {
        stage: 'vertex',
        entry_point: 'vs_main',
        bindings: Array.from({ length: 6 }, (_, i) => ({
          group: 0,
          binding: i,
          kind: 'read_only_storage',
          source: { resource_heap: true, index: i },
        })),
      },
      [formatHashHex(fsHash)]: {
        stage: 'fragment',
        entry_point: 'fs_main',
        bindings: Array.from({ length: 10 }, (_, i) => ({
          group: 1,
          binding: i,
          kind: 'read_only_storage',
          source: { resource_heap: true, index: i },
        })),
      },
    },
  });

  const bglCallsBefore = gpu.calls.createBindGroupLayout.length;
  const plCallsBefore = gpu.calls.createPipelineLayout.length;
  const overReflPl = reg.buildPipelineLayout(gpu.device, null, [vsHash, fsHash]);
  assert.equal(overReflPl, null, 'over-limit reflected pipeline layout must return null');
  assert.equal(gpu.calls.createBindGroupLayout.length, bglCallsBefore, '0 BGL calls for over-limit reflected PL');
  assert.equal(gpu.calls.createPipelineLayout.length, plCallsBefore, '0 PL calls for over-limit reflected PL');
  assert.equal(reg.getStats().overLimitLayoutsSkipped, 1);
  assert.deepEqual(gpu.validationErrors, []);

  // Wire into WgpuCommandProcessor v1 CreateRenderPipeline -> cleanly falls back to layout:'auto'!
  const procRefl = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    reflectionRegistry: reg,
  });
  procRefl._shaderReflectionKeys.set(1, vsHash);
  procRefl._shaderReflectionKeys.set(2, fsHash);
  procRefl.executeCommandBuffer(
    concat(
      createShaderPacket(1, 0, '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }'),
      createShaderPacket(2, 1, '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }'),
      createRenderPipelineV1Packet(3, 1, 2)
    )
  );
  assert.equal(gpu.calls.createPipelineLayout.length, plCallsBefore);
  assert.equal(gpu.calls.createRenderPipeline.length, 1);
  assert.equal(gpu.calls.createRenderPipeline[0].desc.layout, 'auto');
  assert.deepEqual(gpu.validationErrors, []);

  procRefl.destroy();
  processor.destroy();
});

test('#2419 evictColdShaderModulesForProcessor: spares modules queued async pipelines still reference, evicts them only as a last resort', () => {
  const pendingRender = new Map();
  const processor = {
    shaderModules: new Map(),
    _shaderModuleGenerations: new Map(),
    _getRenderStateExtension: () => ({
      pendingAsyncRenderPipelines: pendingRender,
      pendingAsyncComputePipelines: new Map(),
    }),
  };
  const { attachShaderModuleLruToProcessor, evictColdShaderModulesForProcessor } = shaderModuleLruMod;
  const lru = attachShaderModuleLruToProcessor(processor, { maxLive: 3 });
  for (let id = 1; id <= 5; id += 1) lru.touch(id);
  // Oldest ids 1 and 2 are referenced by a queued pipeline; 3 and 4 are cold.
  pendingRender.set(900, { _rawShaderIdA: 1, _rawShaderIdB: 2 });
  assert.equal(evictColdShaderModulesForProcessor(processor), 2);
  assert.deepEqual([...lru._entries.keys()].sort(), [1, 2, 5]);

  // Every remaining candidate is queued-referenced: the budget still holds.
  lru.touch(6);
  pendingRender.set(901, { _rawShaderIdA: 5, _rawShaderIdB: 6 });
  assert.equal(evictColdShaderModulesForProcessor(processor), 1);
  assert.equal(lru.liveCount, 3);
  assert.equal(lru.has(1), false);
  assert.equal(processor._shaderModuleLruEvictOpts.protectedIds, null);
});
