// #2419 WGSL source cache: an LRU-evicted ranged-pack shader module is re-created from cached text
// (no ranged re-fetch), still through the paced ranged-shader compile queue.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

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
const { WgslSourceCache, install } = require('../web/workers/wgsl_source_cache.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');

function concat(...arrays) {
  const out = new Uint8Array(arrays.reduce((sum, a) => sum + a.byteLength, 0));
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.byteLength;
  }
  return out;
}

function packet(opcode, payload) {
  const buf = new Uint8Array(8 + payload.byteLength);
  const v = new DataView(buf.buffer);
  v.setUint16(0, opcode, true);
  v.setUint32(4, payload.byteLength, true);
  buf.set(payload, 8);
  return buf;
}

function createShaderPacket(id, stage, text) {
  const enc = new TextEncoder().encode(text);
  const buf = new Uint8Array(16 + enc.byteLength);
  const v = new DataView(buf.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, enc.byteLength, true);
  buf.set(enc, 16);
  return packet(OPCODES.CREATE_SHADER_MODULE, buf);
}

function createComputePipeline2Packet(id, csId) {
  const p = new Uint8Array(32);
  const v = new DataView(p.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, csId, true);
  return packet(V2_OPCODES.CREATE_COMPUTE_PIPELINE2, p);
}

function createMockGpu() {
  let nextId = 1;
  const shaderModules = [];
  const pipe = (kind, desc) => ({ kind, id: nextId++, desc, getBindGroupLayout: (index) => ({ index }) });
  const device = {
    features: new Set(),
    limits: {},
    createShaderModule: (desc) => {
      const mod = { kind: 'GPUShaderModule', id: nextId++, code: desc.code };
      shaderModules.push(mod);
      return mod;
    },
    createRenderPipeline: (desc) => pipe('GPURenderPipeline', desc),
    createComputePipeline: (desc) => pipe('GPUComputePipeline', desc),
    createRenderPipelineAsync: async (desc) => pipe('GPURenderPipeline', desc),
    createComputePipelineAsync: async (desc) => pipe('GPUComputePipeline', desc),
    createBindGroupLayout: (desc) => ({ id: nextId++, desc }),
    createPipelineLayout: (desc) => ({ id: nextId++, desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    pushErrorScope() {},
    popErrorScope: async () => null,
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  return { device, ctx, shaderModules };
}

function createRangeMockFetch(raw) {
  const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  const requests = [];
  const fetchImpl = async (_url, init = {}) => {
    const h = init.headers || {};
    const range = typeof h.get === 'function' ? h.get('Range') : h.Range || h.range;
    const m = /^bytes=(\d+)-(\d+)$/i.exec(String(range || ''));
    assert.ok(m, `unexpected Range header: ${range}`);
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), bytes.byteLength - 1);
    const slice = bytes.slice(start, end + 1);
    requests.push({ start, end });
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
  };
  return { fetch: fetchImpl, requests };
}

async function rangedComputeSetup({ withSourceCache }) {
  const entries = [];
  for (let i = 0; i < 4; i += 1) {
    entries.push({
      hash: fnv1a64(`source-cache-${i}`),
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `// cs-${i} ${'S'.repeat(200)}\n@compute @workgroup_size(1) fn cs_main() {}\n`,
    });
  }
  const mock = createRangeMockFetch(buildWgslPackBuffer(entries));
  const packCache = new WgslPackCache({
    fetch: mock.fetch,
    initialRangeBytes: WGPK_HEADER_BYTES + entries.length * WGPK_ENTRY_BYTES,
    releaseSourceAfterCompile: true,
  });
  await packCache.loadIndexFromUrl('/packs/source-cache.wgsl.pack');
  const gpu = createMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'rgba8unorm',
    wgslPackCache: packCache,
    lazyRangedShaderCompile: true,
    maxLivePackShaderModules: 2,
  });
  const sourceCache = withSourceCache ? install(processor) : null;
  const handler = installRenderStatePackets(processor);
  // Shaders 10..13 with pipelines 50..53; maxLive 2 evicts modules 10 and 11.
  for (let i = 0; i < 4; i += 1) {
    processor.executeCommandBuffer(
      concat(createShaderPacket(10 + i, 2, formatHashHex(entries[i].hash)), createComputePipeline2Packet(50 + i, 10 + i))
    );
    await processor.flushPendingRangedShaders();
    // The ranged pack drops its decoded text (low-RAM sessions, or its own 32 MiB LRU).
    packCache.releaseAllWgslText({ includePinned: true });
  }
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.equal(processor.shaderModules.get(10).module, null);
  assert.ok(processor.shaderModules.get(10).lazyRanged, 'eviction arms the ranged re-fetch');
  return { processor, handler, mock, gpu, sourceCache };
}

test('WgslSourceCache: byte-capped LRU of UTF-8 bytes', () => {
  const cache = new WgslSourceCache({ maxBytes: 10 });
  assert.equal(cache.put('a', 'aaaa'), true);
  assert.equal(cache.put('b', 'bbbb'), true);
  assert.ok(cache._entries.get('a') instanceof Uint8Array);
  assert.equal(cache.get('a'), 'aaaa', 'a becomes most recent');
  assert.equal(cache.put('c', 'cccc'), true);
  assert.equal(cache.has('b'), false, 'least recent entry evicted past the byte cap');
  assert.equal(cache.get('a'), 'aaaa');
  assert.equal(cache.get('c'), 'cccc');
  assert.equal(cache.bytes, 8);
  assert.equal(cache.put('big', 'x'.repeat(11)), false, 'an entry larger than the cap is not stored');
  assert.equal(cache.getStats().evictions, 1);
  assert.equal(cache.get('b'), null);
  assert.equal(cache.getStats().misses, 1);
});

test('baseline without the source cache: an evicted ranged shader is re-fetched', async () => {
  const { processor, mock } = await rangedComputeSetup({ withSourceCache: false });
  const before = mock.requests.length;
  processor.executeCommandBuffer(createComputePipeline2Packet(99, 10));
  assert.equal(processor.shaderModules.get(10).module, null, 'module is not back synchronously');
  await processor.flushPendingRangedShaders();
  assert.ok(mock.requests.length > before, 'HTTP 206 re-fetch');
  processor.destroy();
});

test('an evicted ranged shader is re-created from the source cache through the paced queue, without a fetch', async () => {
  const { processor, handler, mock, gpu, sourceCache } = await rangedComputeSetup({ withSourceCache: true });
  assert.equal(sourceCache.size, 4, 'every fetched WGSL text is kept');
  const before = mock.requests.length;
  const modulesBefore = gpu.shaderModules.length;
  const enqueue = processor._enqueueRangedShaderCompile.bind(processor);
  let queued = 0;
  processor._enqueueRangedShaderCompile = (job, meta) => {
    queued += 1;
    return enqueue(job, meta);
  };
  processor.executeCommandBuffer(createComputePipeline2Packet(99, 10));
  assert.equal(processor.shaderModules.get(10).module, null, 'no synchronous module creation');
  assert.equal(processor._pendingRangedPipelines.has(99), true, 'pipeline 99 waits for the paced compile');
  await processor.flushPendingRangedShaders();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(queued, 1, 'the compile went through the paced ranged queue');
  assert.equal(mock.requests.length, before, 'no ranged re-fetch');
  const entry = processor.shaderModules.get(10);
  assert.ok(entry.module);
  assert.equal(entry.entryPoint, 'cs_main');
  assert.equal(gpu.shaderModules.length, modulesBefore + 1);
  assert.ok(processor.computePipelines.has(99), 'pipeline 99 built');
  assert.equal(handler.stats.errors, 0, handler.lastError);
  assert.ok(sourceCache.getStats().hits >= 1);
  processor.destroy();
});

test('a shader whose first resolve finds its text cached skips the ranged fetch', async () => {
  const { processor, mock, sourceCache } = await rangedComputeSetup({ withSourceCache: true });
  const before = mock.requests.length;
  const hashHex = processor.shaderModules.get(11).hashHex;
  assert.ok(sourceCache.has(hashHex));
  // A new shader id with the same pack hash: never materialized, so it takes the ranged commit path.
  processor.executeCommandBuffer(concat(createShaderPacket(20, 2, hashHex), createComputePipeline2Packet(120, 20)));
  await processor.flushPendingRangedShaders();
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(processor.shaderModules.get(20).module);
  assert.equal(mock.requests.length, before, 'served from the source cache');
  assert.ok(processor.computePipelines.has(120));
  processor.destroy();
});

test('install: maxMb 0 disables the cache, maxMb sets the byte cap', () => {
  const proc = {};
  assert.equal(install(proc, { maxMb: 0 }), null);
  assert.equal(proc._wgslSourceCache, null);
  assert.equal(install(proc, { maxMb: 3 }).maxBytes, 3 * 1024 * 1024);
  assert.equal(install(proc).maxBytes, 192 * 1024 * 1024);
});
