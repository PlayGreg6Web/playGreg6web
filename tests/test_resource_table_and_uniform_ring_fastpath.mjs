'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const codecMod = require('../web/workers/resource_table_codec.js');
const lruMod = require('../web/workers/resource_table_lru.js');
const rtMod = require('../web/workers/resource_table.js');
const uniformMod = require('../web/workers/uniform_ring.js');
const rtPoolMod = require('../web/workers/rt_pool.js');

const { ResourceTable } = rtMod;
const { DynamicUniformRing } = uniformMod;
const { RenderTargetPool } = rtPoolMod;

function createMockDevice({ fiveArgWriteBuffer = true } = {}) {
  let nextId = 1;
  const writes = [];
  const buffers = new Map();

  function applyWrite(buffer, bufferOffset, data, dataOffset, size) {
    assert.equal(bufferOffset % 4, 0, 'bufferOffset must be 4-byte aligned');
    let src;
    if (dataOffset !== undefined || size !== undefined) {
      assert.ok(data instanceof Uint8Array, '5-arg writeBuffer expects Uint8Array');
      const off = dataOffset || 0;
      const len = size !== undefined ? size : data.byteLength - off;
      assert.equal(len % 4, 0, '5-arg writeBuffer size must be 4-byte aligned');
      src = new Uint8Array(data.buffer, data.byteOffset + off, len);
      writes.push({
        argCount: arguments.length,
        buffer,
        bufferOffset,
        data,
        dataOffset: off,
        size: len,
        bytes: src.slice(),
      });
    } else {
      src =
        data instanceof Uint8Array
          ? data
          : ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
            : new Uint8Array(data);
      assert.equal(src.byteLength % 4, 0, '3-arg writeBuffer byteLength must be 4-byte aligned');
      writes.push({
        argCount: arguments.length,
        buffer,
        bufferOffset,
        data,
        dataOffset: 0,
        size: src.byteLength,
        bytes: src.slice(),
      });
    }
    assert.ok(
      bufferOffset + src.byteLength <= buffer._data.byteLength,
      'writeBuffer must stay within destination buffer bounds'
    );
    buffer._data.set(src, bufferOffset);
  }

  const queue = fiveArgWriteBuffer
    ? {
        writeBuffer(buffer, bufferOffset, data, dataOffset, size) {
          applyWrite.call(this, buffer, bufferOffset, data, dataOffset, size);
        },
        onSubmittedWorkDone() {
          return Promise.resolve();
        },
      }
    : {
        writeBuffer(buffer, bufferOffset, data) {
          applyWrite.call(this, buffer, bufferOffset, data);
        },
        onSubmittedWorkDone() {
          return Promise.resolve();
        },
      };

  const device = {
    limits: {
      minUniformBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxBufferSize: 64 * 1024 * 1024,
      maxTextureDimension2D: 8192,
    },
    features: new Set(['texture-compression-bc']),
    queue,
    createBuffer(desc) {
      const id = nextId++;
      const buf = {
        id,
        kind: 'GPUBuffer',
        size: desc.size,
        usage: desc.usage,
        label: desc.label,
        destroyed: false,
        _data: new Uint8Array(desc.size),
        destroy() {
          this.destroyed = true;
        },
      };
      buffers.set(id, buf);
      return buf;
    },
    createTexture(desc) {
      const id = nextId++;
      const tex = {
        id,
        kind: 'GPUTexture',
        width: desc.size.width,
        height: desc.size.height,
        dimension: desc.dimension || '2d',
        format: desc.format,
        destroyed: false,
        viewCreateCount: 0,
        createView(viewDesc) {
          this.viewCreateCount += 1;
          return {
            kind: 'GPUTextureView',
            id: nextId++,
            texture: tex,
            viewDesc: viewDesc ? { ...viewDesc } : null,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc) {
      return { id: nextId++, kind: 'GPUSampler', desc, destroyed: false };
    },
    createShaderModule(desc) {
      return { id: nextId++, kind: 'GPUShaderModule', desc, destroyed: false };
    },
    createBindGroup(desc) {
      return { id: nextId++, kind: 'GPUBindGroup', layout: desc.layout, entries: desc.entries };
    },
  };

  return { device, writes, buffers };
}

function collectLruOrder(table) {
  const forward = [];
  let cur = table._lruHead;
  let prev = null;
  while (cur !== null) {
    assert.strictEqual(cur._prev, prev, 'intrusive LRU _prev pointer mismatch');
    forward.push(cur.key);
    prev = cur;
    cur = cur._next;
  }
  assert.strictEqual(prev, table._lruTail, 'intrusive LRU _lruTail pointer mismatch');
  assert.equal(forward.length, table._bindGroupCache.size, 'intrusive LRU length must match Map.size');
  return forward;
}

// ---------------------------------------------------------------------------
// 1. Intrusive doubly-linked LRU in web/workers/resource_table_lru.js
// ---------------------------------------------------------------------------

test('resource_table_lru intrusive list promotes hits with zero Map.delete/set and evicts tail with zero keys() iterator', () => {
  const { device } = createMockDevice();
  const table = new ResourceTable(device, { maxBindGroups: 3 });

  const bgA = { kind: 'GPUBindGroup', tag: 'A' };
  const bgB = { kind: 'GPUBindGroup', tag: 'B' };
  const bgC = { kind: 'GPUBindGroup', tag: 'C' };
  const bgD = { kind: 'GPUBindGroup', tag: 'D' };

  table.setBindGroup('A', bgA);
  table.setBindGroup('B', bgB);
  table.setBindGroup('C', bgC);
  assert.deepEqual(collectLruOrder(table), ['C', 'B', 'A']);

  // Spy on Map.delete, Map.set, Map.keys during cache hits.
  let mapDeletes = 0;
  let mapSets = 0;
  let mapKeysCalls = 0;
  const origDelete = table._bindGroupCache.delete.bind(table._bindGroupCache);
  const origSet = table._bindGroupCache.set.bind(table._bindGroupCache);
  const origKeys = table._bindGroupCache.keys.bind(table._bindGroupCache);
  table._bindGroupCache.delete = (k) => {
    mapDeletes += 1;
    return origDelete(k);
  };
  table._bindGroupCache.set = (k, v) => {
    mapSets += 1;
    return origSet(k, v);
  };
  table._bindGroupCache.keys = () => {
    mapKeysCalls += 1;
    return origKeys();
  };

  // Hit tail ('A') -> promotes to head with ZERO Map.delete/Map.set!
  assert.strictEqual(table.getBindGroup('A'), bgA);
  assert.equal(mapDeletes, 0, 'LRU hit must not call Map.delete');
  assert.equal(mapSets, 0, 'LRU hit must not call Map.set');
  assert.deepEqual(collectLruOrder(table), ['A', 'C', 'B']);

  // Repeated hit on MRU head ('A') -> no-op O(1)
  assert.strictEqual(table.getBindGroup('A'), bgA);
  assert.equal(mapDeletes, 0);
  assert.equal(mapSets, 0);
  assert.deepEqual(collectLruOrder(table), ['A', 'C', 'B']);

  // Hit middle ('C') -> promotes to head
  assert.strictEqual(table.getBindGroup('C'), bgC);
  assert.equal(mapDeletes, 0);
  assert.equal(mapSets, 0);
  assert.deepEqual(collectLruOrder(table), ['C', 'A', 'B']);

  // Insert 'D' -> evicts tail ('B') with ZERO Map.keys() iterator allocation!
  table.setBindGroup('D', bgD);
  assert.equal(mapKeysCalls, 0, 'LRU eviction must use _lruTail without Map.keys()');
  assert.deepEqual(collectLruOrder(table), ['D', 'C', 'A']);
  assert.equal(table.hasBindGroup('B'), false);
  assert.equal(table.getStats().lruBindGroupEvictions, 1);
});

test('resource_table_lru intrusive list handles delete-head, delete-middle, delete-tail, overwrite, stale eviction, and clear', () => {
  const { device } = createMockDevice();
  const table = new ResourceTable(device, { maxBindGroups: 8 });

  const bg1 = { kind: 'GPUBindGroup', id: 1 };
  const bg2 = { kind: 'GPUBindGroup', id: 2 };
  const bg3 = { kind: 'GPUBindGroup', id: 3 };
  const bg4 = { kind: 'GPUBindGroup', id: 4 };
  const bg5 = { kind: 'GPUBindGroup', id: 5 };

  table.setBindGroup('k1', bg1);
  table.setBindGroup('k2', bg2);
  table.setBindGroup('k3', bg3);
  table.setBindGroup('k4', bg4);
  assert.deepEqual(collectLruOrder(table), ['k4', 'k3', 'k2', 'k1']);

  // Delete middle ('k2')
  const entryK2 = table._bindGroupCache.get('k2');
  assert.equal(table.deleteBindGroup('k2'), true);
  assert.strictEqual(entryK2._prev, null);
  assert.strictEqual(entryK2._next, null);
  assert.deepEqual(collectLruOrder(table), ['k4', 'k3', 'k1']);

  // Delete head ('k4')
  const entryK4 = table._bindGroupCache.get('k4');
  assert.equal(table.deleteBindGroup('k4'), true);
  assert.strictEqual(entryK4._prev, null);
  assert.strictEqual(entryK4._next, null);
  assert.deepEqual(collectLruOrder(table), ['k3', 'k1']);
  assert.equal(table._bindGroupMruKey, 'k3');

  // Delete tail ('k1')
  const entryK1 = table._bindGroupCache.get('k1');
  assert.equal(table.deleteBindGroup('k1'), true);
  assert.strictEqual(entryK1._prev, null);
  assert.strictEqual(entryK1._next, null);
  assert.deepEqual(collectLruOrder(table), ['k3']);

  // Delete last remaining node ('k3')
  assert.equal(table.deleteBindGroup('k3'), true);
  assert.strictEqual(table._lruHead, null);
  assert.strictEqual(table._lruTail, null);
  assert.strictEqual(table._bindGroupMruKey, null);
  assert.deepEqual(collectLruOrder(table), []);

  // Overwrite existing key moves it to head and unlinks old entry
  table.setBindGroup('a', bg1);
  table.setBindGroup('b', bg2);
  const oldA = table._bindGroupCache.get('a');
  table.setBindGroup('a', bg5);
  assert.strictEqual(oldA._prev, null);
  assert.strictEqual(oldA._next, null);
  assert.deepEqual(collectLruOrder(table), ['a', 'b']);
  assert.strictEqual(table.getBindGroup('a'), bg5);

  // Stale eviction walks intrusive list without Map.keys()
  let keysCalls = 0;
  table._bindGroupCache.keys = () => {
    keysCalls += 1;
    return Map.prototype.keys.call(table._bindGroupCache);
  };
  bg2.destroyed = true;
  assert.equal(table.evictStaleBindGroups(), 1);
  assert.equal(keysCalls, 0, 'evictStaleBindGroups must walk intrusive list without Map.keys()');
  assert.deepEqual(collectLruOrder(table), ['a']);

  // Clear resets head/tail/pointers cleanly
  const entryA = table._bindGroupCache.get('a');
  assert.equal(table.clearBindGroups(), 1);
  assert.strictEqual(table._lruHead, null);
  assert.strictEqual(table._lruTail, null);
  assert.strictEqual(table._bindGroupMruKey, null);
  assert.strictEqual(entryA._prev, null);
  assert.strictEqual(entryA._next, null);
});

// ---------------------------------------------------------------------------
// 2. ResourceTable 5-arg writeBuffer + 3-arg fallback + resource-kind bitmask
// ---------------------------------------------------------------------------

test('ResourceTable.writeBuffer uses 5-arg queue.writeBuffer with zero subarray() churn and falls back cleanly on 3-arg mocks', () => {
  // Part A: 5-arg queue
  const mock5 = createMockDevice({ fiveArgWriteBuffer: true });
  const table5 = new ResourceTable(mock5.device, { maxWriteChunkBytes: 16 });
  const buf5 = table5.createBuffer(1, 64, 0x0048);

  const payload = new Uint8Array(40);
  for (let i = 0; i < payload.length; i += 1) payload[i] = (i * 7 + 3) & 0xff;

  let subarrayCalls = 0;
  const origSubarray = payload.subarray.bind(payload);
  payload.subarray = (...args) => {
    subarrayCalls += 1;
    return origSubarray(...args);
  };

  // Sub-range write (dataOffset=8, size=12) -> 5-arg, zero subarray()!
  assert.equal(table5.writeBuffer(1, 4, payload, 8, 12), true);
  assert.equal(subarrayCalls, 0, '5-arg sub-range writeBuffer must not call subarray()');
  assert.equal(mock5.writes.length, 1);
  assert.equal(mock5.writes[0].argCount, 5);
  assert.strictEqual(mock5.writes[0].data, payload);
  assert.equal(mock5.writes[0].dataOffset, 8);
  assert.equal(mock5.writes[0].size, 12);
  assert.deepEqual(buf5._data.slice(4, 16), payload.slice(8, 20));

  // Multi-chunk write (size=32, chunkMax=16 -> 2 chunks) -> 5-arg, zero subarray()!
  mock5.writes.length = 0;
  assert.equal(table5.writeBuffer(1, 0, payload, 4, 32), true);
  assert.equal(subarrayCalls, 0, '5-arg multi-chunk writeBuffer must not call subarray()');
  assert.equal(mock5.writes.length, 2);
  assert.equal(mock5.writes[0].dataOffset, 4);
  assert.equal(mock5.writes[0].size, 16);
  assert.equal(mock5.writes[1].dataOffset, 20);
  assert.equal(mock5.writes[1].size, 16);
  assert.deepEqual(buf5._data.slice(0, 32), payload.slice(4, 36));

  // Padded odd-length sub-range write (size=5 -> padded to 8) -> 5-arg scratch write, zero subarray()!
  mock5.writes.length = 0;
  assert.equal(table5.writeBuffer(1, 32, payload, 3, 5), true);
  assert.equal(subarrayCalls, 0, '5-arg small padded writeBuffer must not call subarray()');
  assert.equal(mock5.writes.length, 1);
  assert.equal(mock5.writes[0].argCount, 5);
  assert.equal(mock5.writes[0].size, 8);
  assert.deepEqual(buf5._data.slice(32, 37), payload.slice(3, 8));
  assert.deepEqual(buf5._data.slice(37, 40), new Uint8Array([0, 0, 0]));

  // Part B: 3-arg mock fallback produces bit-exact identical results
  const mock3 = createMockDevice({ fiveArgWriteBuffer: false });
  const table3 = new ResourceTable(mock3.device, { maxWriteChunkBytes: 16 });
  const buf3 = table3.createBuffer(1, 64, 0x0048);

  const payloadClean = payload.slice();
  assert.equal(table3.writeBuffer(1, 0, payloadClean, 4, 32), true);
  assert.equal(table3.writeBuffer(1, 32, payloadClean, 3, 5), true);
  assert.equal(mock3.writes[0].argCount, 3);
  assert.deepEqual(buf3._data, buf5._data, '3-arg fallback must be bit-exact with 5-arg path');
});

test('ResourceTable resource-kind bitmask avoids probing unrelated maps in destroy(id)', () => {
  const { device } = createMockDevice();
  const table = new ResourceTable(device);

  table.createBuffer(10, 64, 0x0048);
  table.createTexture(20, { size: { width: 16, height: 16 }, format: 'rgba8unorm', usage: 0x04 });
  table.createTextureView(21, 20, { aspect: 'all' });
  table.createSampler(30, {});
  table.createShaderModule(40, { code: '@vertex fn main() {}' });

  // Multi-kind handle (both buffer and sampler share id=50)
  table.createBuffer(50, 32, 0x0048);
  table.createSampler(50, {});

  const probes = { buffers: 0, textures: 0, samplers: 0, shaders: 0 };
  const origBufGet = table.buffers.get.bind(table.buffers);
  const origTexGet = table.textures.get.bind(table.textures);
  const origSampDel = table.samplers.delete.bind(table.samplers);
  const origShadDel = table.shaderModules.delete.bind(table.shaderModules);
  table.buffers.get = (k) => { probes.buffers += 1; return origBufGet(k); };
  table.textures.get = (k) => { probes.textures += 1; return origTexGet(k); };
  table.samplers.delete = (k) => { probes.samplers += 1; return origSampDel(k); };
  table.shaderModules.delete = (k) => { probes.shaders += 1; return origShadDel(k); };

  // Unknown id probes ZERO maps
  assert.equal(table.destroy(9999), 0);
  assert.deepEqual(probes, { buffers: 0, textures: 0, samplers: 0, shaders: 0 });

  // Destroying buffer id=10 only probes buffers
  assert.equal(table.destroy(10), 1);
  assert.equal(probes.buffers, 1);
  assert.equal(probes.textures, 0);
  assert.equal(probes.samplers, 0);
  assert.equal(probes.shaders, 0);

  // Destroying sampler id=30 only probes samplers
  assert.equal(table.destroy(30), 1);
  assert.equal(probes.buffers, 1);
  assert.equal(probes.textures, 0);
  assert.equal(probes.samplers, 1);
  assert.equal(probes.shaders, 0);

  // Destroying multi-kind id=50 destroys BOTH buffer and sampler without touching textures/shaders
  assert.equal(table.destroy(50), 2);
  assert.equal(probes.buffers, 2);
  assert.equal(probes.textures, 0);
  assert.equal(probes.samplers, 2);
  assert.equal(probes.shaders, 0);

  // Destroying texture 20 cleans up child view 21 bitmask as well
  assert.equal(table.destroy(20), 1);
  assert.equal(table._idKindMask.has(20), false);
  assert.equal(table._idKindMask.has(21), false);
});

// ---------------------------------------------------------------------------
// 3. resource_table_codec.js skips extractExtraViewParams for buffer & sampler
// ---------------------------------------------------------------------------

test('resource_table_codec skips extra view param enumeration on buffer and sampler slots while preserving texture view params', () => {
  let bufExtraReads = 0;
  const bufDesc = { kind: 'buffer', handle: 7, offset: 64, size: 128 };
  Object.defineProperty(bufDesc, 'customMeta', {
    enumerable: true,
    get() {
      bufExtraReads += 1;
      return 'should-not-be-read';
    },
  });

  let sampExtraReads = 0;
  const sampDesc = { kind: 'sampler', handle: 3 };
  Object.defineProperty(sampDesc, 'customMeta', {
    enumerable: true,
    get() {
      sampExtraReads += 1;
      return 'should-not-be-read';
    },
  });

  const scratch = codecMod.createSlotDescriptorScratch();
  codecMod.parseSlotDescriptorInto(scratch, bufDesc);
  assert.equal(scratch.kind, 'buffer');
  assert.equal(scratch.handle, 7);
  assert.equal(scratch.offset, 64);
  assert.equal(scratch.size, 128);
  assert.strictEqual(scratch.extraViewParams, null);
  assert.strictEqual(scratch.extraViewKey, '');
  assert.equal(bufExtraReads, 0, 'buffer slot must skip extractExtraViewParams');

  codecMod.parseSlotDescriptorInto(scratch, sampDesc);
  assert.equal(scratch.kind, 'sampler');
  assert.equal(scratch.handle, 3);
  assert.strictEqual(scratch.extraViewParams, null);
  assert.strictEqual(scratch.extraViewKey, '');
  assert.equal(sampExtraReads, 0, 'sampler slot must skip extractExtraViewParams');

  // canonicalizeSlotDescriptorKey also skips extra key extraction on buffer & sampler
  const bufKey = codecMod.canonicalizeSlotDescriptorKey(bufDesc);
  const sampKey = codecMod.canonicalizeSlotDescriptorKey(sampDesc);
  assert.ok(bufKey.includes('k=s6:buffer'));
  assert.ok(sampKey.includes('k=s7:sampler'));
  assert.equal(bufExtraReads, 0, 'canonicalizeSlotDescriptorKey must skip extra keys on buffer');
  assert.equal(sampExtraReads, 0, 'canonicalizeSlotDescriptorKey must skip extra keys on sampler');

  // Texture and textureView slots STILL extract extraViewParams & extraViewKey
  codecMod.parseSlotDescriptorInto(scratch, {
    kind: 'texture',
    handle: 11,
    format: 'rgba8unorm',
    swizzle: 'rgba',
  });
  assert.equal(scratch.kind, 'texture');
  assert.equal(scratch.extraViewParams.swizzle, 'rgba');
  assert.ok(scratch.extraViewKey.includes('swizzle'));
});

// ---------------------------------------------------------------------------
// 4. DynamicUniformRing 5-arg writeBuffer + 3-arg fallback bit-exactness
// ---------------------------------------------------------------------------

test('DynamicUniformRing uses 5-arg queue.writeBuffer without shadow.subarray() churn and matches 3-arg fallback bit-for-bit', () => {
  const mock5 = createMockDevice({ fiveArgWriteBuffer: true });
  const mock3 = createMockDevice({ fiveArgWriteBuffer: false });

  const ring5 = new DynamicUniformRing({
    device: mock5.device,
    byteSize: 1024,
    maxByteSize: 1024,
    allowSpill: true,
    maxRingBytes: 4096,
    framesInFlight: 2,
  });
  const ring3 = new DynamicUniformRing({
    device: mock3.device,
    byteSize: 1024,
    maxByteSize: 1024,
    allowSpill: true,
    maxRingBytes: 4096,
    framesInFlight: 2,
  });

  // Spy on subarray() on ring5's active slot shadow
  let subarrayCalls = 0;
  const origSubarray = ring5._shadow.subarray.bind(ring5._shadow);
  ring5._shadow.subarray = (...args) => {
    subarrayCalls += 1;
    return origSubarray(...args);
  };

  // Push varying payloads across primary slot + spill chunk in frame 0 and frame 1
  const p0 = new Uint8Array(48);
  const p1 = new Uint8Array(64);
  const p2 = new Uint8Array(80);
  for (let i = 0; i < p0.length; i += 1) p0[i] = (i + 11) & 0xff;
  for (let i = 0; i < p1.length; i += 1) p1[i] = (i * 3 + 5) & 0xff;
  for (let i = 0; i < p2.length; i += 1) p2[i] = (i * 5 + 17) & 0xff;

  const a5_0 = ring5.pushConstants(p0);
  const a3_0 = ring3.pushConstants(p0);
  ring5.flush();
  ring3.flush();

  const a5_1 = ring5.pushConstants(p1);
  const a3_1 = ring3.pushConstants(p1);
  ring5.flush();
  ring3.flush();

  // Push enough to trigger spill chunk as well
  ring5.pushConstants(p2);
  ring3.pushConstants(p2);
  ring5.pushConstants(p0);
  ring3.pushConstants(p0);
  const spill5 = ring5.pushConstants(p1);
  const spill3 = ring3.pushConstants(p1);
  assert.equal(spill5.isSpill, true);
  assert.equal(spill3.isSpill, true);
  ring5.flush();
  ring3.flush();

  assert.equal(subarrayCalls, 0, '5-arg DynamicUniformRing must allocate zero shadow.subarray() views');
  assert.equal(mock5.writes.length, mock3.writes.length);
  for (let i = 0; i < mock5.writes.length; i += 1) {
    assert.equal(mock5.writes[i].argCount, 5);
    assert.equal(mock3.writes[i].argCount, 3);
    assert.equal(mock5.writes[i].bufferOffset, mock3.writes[i].bufferOffset);
    assert.equal(mock5.writes[i].size, mock3.writes[i].size);
    assert.deepEqual(mock5.writes[i].bytes, mock3.writes[i].bytes);
  }
  assert.deepEqual(a5_0.buffer._data, a3_0.buffer._data);
  assert.deepEqual(a5_1.buffer._data, a3_1.buffer._data);
  assert.deepEqual(spill5.buffer._data, spill3.buffer._data);

  // Rebind device from 5-arg queue to 3-arg queue updates cached queue capability cleanly
  ring5.onDeviceLost();
  ring5.rebindDevice(mock3.device);
  const beforeWrites = mock3.writes.length;
  ring5.pushConstants(p0);
  ring5.flush();
  assert.equal(mock3.writes.length, beforeWrites + 1);
  assert.equal(mock3.writes[beforeWrites].argCount, 3);

  ring5.destroy();
  ring3.destroy();
});

// ---------------------------------------------------------------------------
// 5. RenderTargetPool MRU view guard + invalidation + leakInfo gating
// ---------------------------------------------------------------------------

test('RenderTargetPool MRU view guard avoids repeated key/Map churn and invalidates on resize/destroy', () => {
  const { device } = createMockDevice();
  const pool = new RenderTargetPool({ device });

  const rt = pool.acquire({
    width: 512,
    height: 512,
    format: 'depth24plus-stencil8',
    depthOrArrayLayers: 4,
    mipLevelCount: 3,
  });
  const record = pool._allEntries.get(rt.id);

  // First custom view miss populates viewCache and MRU guard
  const depthView1 = rt.getDepthView();
  assert.ok(depthView1);
  assert.equal(record._mruView, depthView1);
  assert.ok(typeof record._mruViewKey === 'string' && record._mruViewKey.length > 0);
  assert.equal(rt.texture.viewCreateCount, 2); // default + depth-only

  // Spy on record.viewCache get/delete/set
  let vcGets = 0;
  let vcDeletes = 0;
  let vcSets = 0;
  const origGet = record.viewCache.get.bind(record.viewCache);
  const origDel = record.viewCache.delete.bind(record.viewCache);
  const origSet = record.viewCache.set.bind(record.viewCache);
  record.viewCache.get = (k) => { vcGets += 1; return origGet(k); };
  record.viewCache.delete = (k) => { vcDeletes += 1; return origDel(k); };
  record.viewCache.set = (k, v) => { vcSets += 1; return origSet(k, v); };

  // Consecutive identical view lookups (both getDepthView and fresh descriptor literal) hit MRU with ZERO Map ops!
  for (let i = 0; i < 10; i += 1) {
    assert.strictEqual(rt.getDepthView(), depthView1);
    assert.strictEqual(rt.getView({ aspect: 'depth-only' }), depthView1);
  }
  assert.equal(vcGets, 0, 'MRU hit must bypass viewCache.get');
  assert.equal(vcDeletes, 0, 'MRU hit must bypass viewCache.delete');
  assert.equal(vcSets, 0, 'MRU hit must bypass viewCache.set');
  assert.equal(rt.texture.viewCreateCount, 2);

  // Consecutive slice view lookups (mutated FAST_SLICE_VIEW_SCRATCH) hit MRU on same args, miss on changed layer
  const slice0 = rt.getSliceView(0, 1);
  assert.strictEqual(record._mruView, slice0);
  const getsAfterSlice0 = vcGets;
  assert.strictEqual(rt.getSliceView(0, 1), slice0);
  assert.equal(vcGets, getsAfterSlice0, 'repeated getSliceView with same args must hit MRU');

  const slice1 = rt.getSliceView(1, 1);
  assert.notStrictEqual(slice1, slice0);
  assert.strictEqual(record._mruView, slice1);

  // Resize clears MRU guard on active in-flight records immediately
  pool.resize(1024, 1024);
  assert.strictEqual(record._mruView, null);
  assert.strictEqual(record._mruViewKey, null);

  // Release retires pre-resize record and destroys it cleanly
  assert.equal(pool.release(rt), true);
  assert.strictEqual(record.destroyed, true);
  assert.strictEqual(record._mruView, null);
  assert.strictEqual(record._mruViewKey, null);

  // Externally destroyed texture invalidates MRU and returns null
  const rt2 = pool.acquire({ width: 256, height: 256, format: 'depth24plus-stencil8' });
  const rec2 = pool._allEntries.get(rt2.id);
  const dv2 = rt2.getDepthView();
  assert.strictEqual(rec2._mruView, dv2);
  rt2.texture.destroy();
  assert.strictEqual(rt2.getDepthView(), null);
  assert.strictEqual(rec2._mruView, null);
  assert.strictEqual(rec2._mruViewKey, null);

  pool.destroy();
});

test('RenderTargetPool gates leakInfo object allocation behind callbacks or diagnostics mode', () => {
  const { device } = createMockDevice();

  // 1. Default normal mode (onLeak=null, warn=null, diagnostics=false): no leakInfo created
  const normalPool = new RenderTargetPool({ device, autoReleaseLeaked: true });
  normalPool.acquire({ width: 128, height: 128, format: 'rgba8unorm' }, 'normal-frame-rt');
  const normalRes = normalPool.endFrame();
  assert.equal(normalRes.leakedCount, 1);
  assert.equal(normalRes.autoReleasedCount, 1);
  assert.equal(normalPool.getStats().leakedReleases, 1);
  assert.strictEqual(normalPool._lastLeakInfo, null);
  normalPool.destroy();

  // 2. Diagnostics mode enabled (diagnostics: true): populates _lastLeakInfo
  const diagPool = new RenderTargetPool({ device, autoReleaseLeaked: true, diagnostics: true });
  const diagRt = diagPool.acquire({ width: 128, height: 128, format: 'rgba8unorm' }, 'diag-rt');
  const diagRes = diagPool.endFrame();
  assert.equal(diagRes.leakedCount, 1);
  assert.ok(diagPool._lastLeakInfo !== null);
  assert.equal(diagPool._lastLeakInfo.id, diagRt.id);
  assert.equal(diagPool._lastLeakInfo.label, 'diag-rt');
  assert.equal(diagPool._lastLeakInfo.autoReleased, true);
  diagPool.reset();
  assert.strictEqual(diagPool._lastLeakInfo, null);
  diagPool.destroy();

  // 3. Callback mode (onLeak + warn): still delivers full leakInfo even when diagnostics=false
  const leaks = [];
  const warnings = [];
  const cbPool = new RenderTargetPool({
    device,
    autoReleaseLeaked: true,
    onLeak: (info) => leaks.push(info),
    warn: (msg, info) => warnings.push({ msg, info }),
  });
  const cbRt = cbPool.acquire({ width: 64, height: 64, format: 'rgba8unorm' }, 'cb-rt');
  cbPool.endFrame();
  assert.equal(leaks.length, 1);
  assert.equal(leaks[0].id, cbRt.id);
  assert.equal(leaks[0].label, 'cb-rt');
  assert.equal(warnings.length, 1);
  assert.strictEqual(warnings[0].info, leaks[0]);
  cbPool.destroy();
});

// ---------------------------------------------------------------------------
// 6. Classic Web Worker importScripts compatibility across all 5 modules
// ---------------------------------------------------------------------------

test('classic Web Worker importScripts loads all 5 modified modules with globalThis exports intact', () => {
  const workersDir = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../web/workers');
  const sandbox = {
    console,
    Math,
    Number,
    String,
    Boolean,
    Object,
    Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Uint8Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    ArrayBuffer,
    DataView,
    Promise,
    Error,
    TypeError,
    RangeError,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const full = path.resolve(workersDir, rel);
      const src = fs.readFileSync(full, 'utf8');
      vm.runInContext(src, ctx, { filename: rel });
    }
  };
  const ctx = vm.createContext(sandbox);
  sandbox.importScripts(
    './resource_table_codec.js',
    './resource_table_lru.js',
    './resource_table.js',
    './uniform_ring.js',
    './rt_pool.js'
  );

  assert.ok(sandbox.PlayGta6ResourceTableCodec);
  assert.ok(sandbox.PlayGta6ResourceTableLru);
  assert.ok(sandbox.PlayGta6ResourceTable);
  assert.ok(sandbox.PlayGta6UniformRing);
  assert.ok(sandbox.PlayGta6RenderTargetPool);
});
