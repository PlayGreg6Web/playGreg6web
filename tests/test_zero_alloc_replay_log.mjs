// Wave 3 / R9 Task 7 (#2419): Zero-alloc replay log & shadow buffer tracking tests.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const { WgpuCommandProcessor, OPCODES, BUFFER_USAGE } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES } = require('../web/workers/render_state_packets.js');
const replayLogMod = require('../web/workers/wgpu_replay_log.js');

const {
  ReplayLogMap,
  REPLAY_KIND_BUFFER,
  REPLAY_KIND_BIND_GROUP,
  makeReplayKey,
  normalizeReplayKey,
  readU32LE,
  readU64LESafe,
  isShadowEligibleBufferUsage,
} = replayLogMod;

// ---------------------------------------------------------------------------
// Packet & mock device helpers
// ---------------------------------------------------------------------------

function packet(opcode, payload = new Uint8Array(0)) {
  const out = new Uint8Array(8 + payload.byteLength);
  const view = new DataView(out.buffer);
  view.setUint16(0, opcode, true);
  view.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function concat(...parts) {
  const total = parts.reduce((n, p) => n + p.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function createBufferPacket(id, usage, size) {
  const payload = new Uint8Array(16);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, usage, true);
  view.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, payload);
}

function writeBufferPayload(id, dstOffset, bytes) {
  const payload = new Uint8Array(16 + bytes.byteLength);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, dstOffset, true);
  view.setUint32(8, bytes.byteLength, true);
  payload.set(bytes, 16);
  return payload;
}

function writeBufferPacket(id, dstOffset, bytes) {
  return packet(OPCODES.WRITE_BUFFER, writeBufferPayload(id, dstOffset, bytes));
}

function destroyPacket(id) {
  const payload = new Uint8Array(4);
  new DataView(payload.buffer).setUint32(0, id, true);
  return packet(OPCODES.DESTROY_RESOURCE, payload);
}

function bindGroupLayoutPacket(id) {
  const payload = new Uint8Array(24 + 24);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, 1, true);
  view.setUint32(24, 0, true); // binding 0
  view.setUint32(28, 3, true); // visibility
  view.setUint8(32, 0); // buffer
  view.setBigUint64(40, 16n, true);
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, payload);
}

function bindGroup2Packet(id, layoutId, bufferId, size = 64) {
  const payload = new Uint8Array(16 + 48);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, layoutId, true);
  view.setUint32(8, 1, true);
  view.setUint32(16, 0, true); // binding 0
  view.setUint32(20, 0, true); // buffer
  view.setUint32(24, bufferId, true);
  view.setBigUint64(32, 0n, true);
  view.setBigUint64(40, BigInt(size), true);
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, payload);
}

function createMockDevice(label) {
  const writes = [];
  const createdBuffers = new Map();
  let nextHandle = 1;
  const device = {
    label,
    lost: new Promise(() => {}),
    features: new Set(),
    limits: {},
    createBuffer(desc) {
      const buf = {
        handle: nextHandle++,
        device: label,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      createdBuffers.set(buf.handle, buf);
      return buf;
    },
    createBindGroupLayout(desc) {
      return { handle: nextHandle++, device: label, desc };
    },
    createBindGroup(desc) {
      return { handle: nextHandle++, device: label, desc };
    },
    createCommandEncoder() {
      return { finish: () => ({}) };
    },
    queue: {
      writeBuffer(buffer, dstOffset, data, dataOffset = 0, size) {
        const src = data instanceof Uint8Array ? data : new Uint8Array(data.buffer || data);
        const len = size === undefined ? src.byteLength - dataOffset : size;
        writes.push({
          buffer,
          dstOffset,
          bytes: Uint8Array.from(src.subarray(dataOffset, dataOffset + len)),
        });
      },
      submit() {},
    },
  };
  return { device, writes, createdBuffers };
}

function createMockContext() {
  return {
    configure() {},
    getCurrentTexture() {
      return { width: 64, height: 64, format: 'bgra8unorm', createView: () => ({}) };
    },
  };
}

function makeProcessor(device, opts = {}) {
  const proc = new WgpuCommandProcessor(device, createMockContext(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    logger: null,
    ...opts,
  });
  installRenderStatePackets(proc);
  return proc;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test('recordShadowBufferWrite uses numeric _bufferReplayMeta with zero DataView or string allocations and replays exact bytes', () => {
  const dev1 = createMockDevice('dev1');
  const proc = makeProcessor(dev1.device);

  proc.executeCommandBuffer(
    concat(
      createBufferPacket(10, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 128),
      createBufferPacket(11, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 64),
      createBufferPacket(12, BUFFER_USAGE.INDEX | BUFFER_USAGE.COPY_DST, 64),
      createBufferPacket(13, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 64),
      createBufferPacket(14, BUFFER_USAGE.INDIRECT | BUFFER_USAGE.COPY_DST, 32)
    )
  );

  assert.equal(proc._bufferReplayMeta.size, 5);
  const meta10 = proc._bufferReplayMeta.get(10);
  assert.ok(meta10);
  assert.equal(meta10.usage, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST);
  assert.equal(meta10.byteSize, 128);
  assert.equal(meta10.shadowEligible, true);
  assert.strictEqual(meta10.entry, proc._replayLog.get(makeReplayKey(REPLAY_KIND_BUFFER, 10)));

  // Spy on _replayLog.get and global DataView to prove recordShadowBufferWrite hits numeric
  // _bufferReplayMeta directly with ZERO string lookups and ZERO `new DataView` allocations.
  let replayLogGetCalls = 0;
  const origLogGet = proc._replayLog.get.bind(proc._replayLog);
  proc._replayLog.get = (k) => {
    replayLogGetCalls += 1;
    return origLogGet(k);
  };

  const OrigDataView = globalThis.DataView;
  let dataViewAllocs = 0;
  function CountingDataView(...args) {
    dataViewAllocs += 1;
    return new OrigDataView(...args);
  }

  const p10a = writeBufferPayload(10, 0, new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]));
  const p10b = writeBufferPayload(10, 16, new Uint8Array([0xde, 0xad, 0xbe, 0xef]));
  const p11 = writeBufferPayload(11, 4, new Uint8Array([0x11, 0x22, 0x33, 0x44]));
  const p12 = writeBufferPayload(12, 0, new Uint8Array([0xaa, 0xbb, 0xcc, 0xdd]));
  const p13 = writeBufferPayload(13, 8, new Uint8Array([0x55, 0x66, 0x77, 0x88]));
  const p14 = writeBufferPayload(14, 0, new Uint8Array([3, 0, 0, 0, 1, 0, 0, 0]));
  const dv10a = new OrigDataView(p10a.buffer, p10a.byteOffset, p10a.byteLength);
  const dv10b = new OrigDataView(p10b.buffer, p10b.byteOffset, p10b.byteLength);

  globalThis.DataView = CountingDataView;
  try {
    // Exercise BOTH DataView and raw Uint8Array callers.
    proc._recordShadowBufferWrite(dv10a, 0, p10a.byteLength);
    proc._recordShadowBufferWrite(dv10b, 0, p10b.byteLength);
    proc._recordShadowBufferWrite(p11, 0, p11.byteLength);
    proc._recordShadowBufferWrite(p12, 0, p12.byteLength);
    proc._recordShadowBufferWrite(p13, 0, p13.byteLength);
    proc._recordShadowBufferWrite(p14, 0, p14.byteLength);
  } finally {
    globalThis.DataView = OrigDataView;
    proc._replayLog.get = origLogGet;
  }

  assert.equal(dataViewAllocs, 0, 'recordShadowBufferWrite must allocate zero DataView instances');
  assert.equal(replayLogGetCalls, 0, 'recordShadowBufferWrite must resolve via numeric _bufferReplayMeta');

  // Recover onto dev2 and verify exact byte replay for every GPU-bindable buffer.
  const dev2 = createMockDevice('dev2');
  proc.beginDeviceRecovery();
  proc.rebindDevice(dev2.device, createMockContext(), { format: 'bgra8unorm' });
  installRenderStatePackets(proc);
  const summary = proc.replayRecordedResources();
  proc.endDeviceRecovery(true);

  assert.equal(summary.replayedResources, 5);
  assert.equal(summary.failedResources, 0);
  assert.equal(summary.replayedBufferWrites, 5);

  const byHandle = new Map(dev2.writes.map((w) => [w.buffer.handle, w.bytes]));
  const b10Bytes = byHandle.get(proc.buffers.get(10).handle);
  assert.deepEqual(Array.from(b10Bytes.subarray(0, 8)), [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.deepEqual(Array.from(b10Bytes.subarray(16, 20)), [0xde, 0xad, 0xbe, 0xef]);
  assert.deepEqual(Array.from(byHandle.get(proc.buffers.get(11).handle).subarray(4, 8)), [0x11, 0x22, 0x33, 0x44]);
  assert.deepEqual(Array.from(byHandle.get(proc.buffers.get(12).handle).subarray(0, 4)), [0xaa, 0xbb, 0xcc, 0xdd]);
  assert.deepEqual(Array.from(byHandle.get(proc.buffers.get(13).handle).subarray(8, 12)), [0x55, 0x66, 0x77, 0x88]);
  assert.deepEqual(Array.from(byHandle.get(proc.buffers.get(14).handle).subarray(0, 8)), [3, 0, 0, 0, 1, 0, 0, 0]);

  proc.destroy();
});

test('replay log uses compact numeric keys internally while preserving legacy string-key compatibility', () => {
  const dev1 = createMockDevice('dev1');
  const proc = makeProcessor(dev1.device, { replayLazyBindGroups: false }); // eager replay-log keys under test

  proc.executeCommandBuffer(
    concat(
      createBufferPacket(100, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64),
      bindGroupLayoutPacket(200),
      bindGroup2Packet(300, 200, 100, 64)
    )
  );

  assert.ok(proc._replayLog instanceof ReplayLogMap);
  assert.ok(proc._replayLog instanceof Map);

  // Every internal key in _replayLog, _replayKeysById, and _replayBindGroupKeys must be a number.
  const rawKeys = Array.from(Map.prototype.keys.call(proc._replayLog));
  assert.equal(rawKeys.length, 3);
  for (const k of rawKeys) {
    assert.equal(typeof k, 'number', `expected numeric replay key, got ${typeof k}: ${k}`);
  }
  assert.equal(typeof proc._replayKeysById.get(100), 'number');
  assert.equal(typeof proc._replayBindGroupKeys.get(300), 'number');
  assert.equal(proc._replayBindGroupKeys.get(300), makeReplayKey(REPLAY_KIND_BIND_GROUP, 300));

  // Legacy 'kind:id' string keys continue to work transparently for existing callers/tests.
  assert.equal(proc._replayLog.has('buffer:100'), true);
  assert.equal(proc._replayLog.has('bindGroup:300'), true);
  assert.strictEqual(
    proc._replayLog.get('bindGroup:300'),
    proc._replayLog.get(makeReplayKey(REPLAY_KIND_BIND_GROUP, 300))
  );

  // Destroying buffer 100 prunes dependent bind group 300 cleanly using numeric keys.
  proc.executeCommandBuffer(destroyPacket(100));
  assert.equal(proc._replayLog.has('buffer:100'), false);
  assert.equal(proc._replayLog.has('bindGroup:300'), false);
  assert.equal(proc._bufferReplayMeta.has(100), false);
  assert.equal(proc._replayBindGroupKeys.size, 0);
  assert.equal(proc._replayBindGroupDeps.size, 0);
  assert.equal(proc._replayDepToBindGroups.size, 0);

  proc.destroy();
});

test('staging, readback, copy-only, query-resolve, disabled, oversized, and no-op writes skip shadow copies', () => {
  const dev1 = createMockDevice('dev1');
  const proc = makeProcessor(dev1.device, {
    shadowBufferMaxBytes: 1024,
    shadowBufferTotalMaxBytes: 4096,
  });

  // Usage classification checks
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST), true);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST), true);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.INDEX | BUFFER_USAGE.COPY_DST), true);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST), true);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.INDIRECT | BUFFER_USAGE.COPY_DST), true);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST), false);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.MAP_WRITE | BUFFER_USAGE.COPY_SRC), false);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.COPY_DST), false);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST), false);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.QUERY_RESOLVE | BUFFER_USAGE.COPY_DST), false);
  assert.equal(isShadowEligibleBufferUsage(BUFFER_USAGE.STORAGE), false);

  const fourBytes = new Uint8Array([1, 2, 3, 4]);
  proc.executeCommandBuffer(
    concat(
      // Excluded buffers:
      createBufferPacket(1, BUFFER_USAGE.MAP_READ | BUFFER_USAGE.COPY_DST, 64),
      createBufferPacket(2, BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST, 64),
      createBufferPacket(3, BUFFER_USAGE.COPY_DST, 64),
      createBufferPacket(4, BUFFER_USAGE.QUERY_RESOLVE | BUFFER_USAGE.COPY_DST, 64),
      createBufferPacket(5, BUFFER_USAGE.STORAGE, 64),
      createBufferPacket(6, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST, 2048), // > shadowBufferMaxBytes
      // Eligible buffer:
      createBufferPacket(7, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64),
      // Writes to all excluded buffers + no-op/OOB writes on buffer 7:
      writeBufferPacket(1, 0, fourBytes),
      writeBufferPacket(2, 0, fourBytes),
      writeBufferPacket(3, 0, fourBytes),
      writeBufferPacket(4, 0, fourBytes),
      writeBufferPacket(5, 0, fourBytes),
      writeBufferPacket(6, 0, fourBytes),
      writeBufferPacket(7, 0, new Uint8Array(0)), // zero-length no-op
      writeBufferPacket(7, 64, fourBytes), // dstOffset >= byteSize OOB
      writeBufferPacket(7, 0, fourBytes) // valid write
    )
  );

  // Only buffer 7 is shadowed; all 7 buffers are still tracked in _replayLog & _bufferReplayMeta.
  assert.equal(proc._bufferReplayMeta.size, 7);
  assert.equal(proc.replayShadows.size, 1);
  assert.equal(proc.replayShadows.has(7), true);
  assert.equal(proc._shadowBufferBytes, 64);

  // Disabling shadow buffer replay skips further shadow writes while still updating _bufferReplayMeta.
  proc.setEnableShadowBufferReplay(false);
  proc.executeCommandBuffer(
    concat(
      createBufferPacket(8, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64),
      writeBufferPacket(8, 0, fourBytes)
    )
  );
  assert.equal(proc._bufferReplayMeta.has(8), true);
  assert.equal(proc.replayShadows.has(8), false);

  // Re-enabling shadow buffer replay immediately picks up buffer 8 from _bufferReplayMeta.
  proc.setEnableShadowBufferReplay(true);
  proc.executeCommandBuffer(writeBufferPacket(8, 0, new Uint8Array([9, 8, 7, 6])));
  assert.equal(proc.replayShadows.has(8), true);

  // Recovery still recreates all 8 live buffers and replays only the 2 shadowed ones (7 and 8).
  const dev2 = createMockDevice('dev2');
  proc.beginDeviceRecovery();
  proc.rebindDevice(dev2.device, createMockContext(), { format: 'bgra8unorm' });
  installRenderStatePackets(proc);
  const summary = proc.replayRecordedResources();
  proc.endDeviceRecovery(true);
  assert.equal(summary.replayedResources, 8);
  assert.equal(summary.replayedBufferWrites, 2);

  proc.destroy();
});

test('DestroyResource, buffer recreation, clearReplayLog, and destroy keep _bufferReplayMeta coherent', () => {
  const dev1 = createMockDevice('dev1');
  const proc = makeProcessor(dev1.device);

  proc.executeCommandBuffer(
    concat(
      createBufferPacket(50, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64),
      writeBufferPacket(50, 0, new Uint8Array([1, 2, 3, 4])),
      createBufferPacket(51, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, 128),
      writeBufferPacket(51, 0, new Uint8Array([5, 6, 7, 8]))
    )
  );
  assert.equal(proc._bufferReplayMeta.size, 2);
  assert.equal(proc.replayShadows.size, 2);

  // Recreate buffer 50 with a different size & non-shadowable usage -> updates meta & drops old shadow.
  proc.executeCommandBuffer(createBufferPacket(50, BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST, 256));
  assert.equal(proc._bufferReplayMeta.get(50).byteSize, 256);
  assert.equal(proc._bufferReplayMeta.get(50).shadowEligible, false);
  assert.equal(proc.replayShadows.has(50), false);

  // DestroyResource(51) clears meta, log, and shadow; subsequent write to 51 is a clean no-op.
  proc.executeCommandBuffer(destroyPacket(51));
  assert.equal(proc._bufferReplayMeta.has(51), false);
  assert.equal(proc._replayLog.has('buffer:51'), false);
  assert.equal(proc.replayShadows.has(51), false);
  proc.executeCommandBuffer(writeBufferPacket(51, 0, new Uint8Array([9, 9, 9, 9])));
  assert.equal(proc.replayShadows.has(51), false);

  // clearReplayLog() wipes log, meta, bind-group indexes, and shadows cleanly.
  proc.executeCommandBuffer(
    concat(
      createBufferPacket(52, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64),
      writeBufferPacket(52, 0, new Uint8Array([0x10, 0x20, 0x30, 0x40])),
      bindGroupLayoutPacket(60),
      bindGroup2Packet(61, 60, 52, 64)
    )
  );
  assert.ok(proc._replayLog.size > 0);
  assert.ok(proc._bufferReplayMeta.size > 0);
  assert.ok(proc.replayShadows.size > 0);

  proc.clearReplayLog();
  assert.equal(proc._replayLog.size, 0);
  assert.equal(proc._bufferReplayMeta.size, 0);
  assert.equal(proc._replayKeysById.size, 0);
  assert.equal(proc._replayBindGroupKeys.size, 0);
  assert.equal(proc._replayBindGroupDeps.size, 0);
  assert.equal(proc._replayDepToBindGroups.size, 0);
  assert.equal(proc._replayLogBytes, 0);
  assert.equal(proc._replayBindGroupBytes, 0);
  assert.equal(proc.replayShadows.size, 0);

  // Direct proc.destroy() (which calls proc._replayLog.clear()) also clears _bufferReplayMeta.
  proc.executeCommandBuffer(createBufferPacket(53, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 64));
  assert.equal(proc._bufferReplayMeta.size, 1);
  proc.destroy();
  assert.equal(proc._replayLog.size, 0);
  assert.equal(proc._bufferReplayMeta.size, 0);
});

test('readU32LE / readU64LESafe decode safely without BigInt and direct _replayLog buffer fallback works zero-DataView', () => {
  const bytes = new Uint8Array(16);
  const dv = new DataView(bytes.buffer);
  dv.setUint32(0, 0x89abcdef, true);
  dv.setBigUint64(8, BigInt(Number.MAX_SAFE_INTEGER), true);
  assert.equal(readU32LE(bytes, 0), 0x89abcdef);
  assert.equal(readU32LE(dv, 0), 0x89abcdef);
  assert.equal(readU64LESafe(bytes, 8), Number.MAX_SAFE_INTEGER);
  assert.equal(readU64LESafe(dv, 8), Number.MAX_SAFE_INTEGER);

  // Values > MAX_SAFE_INTEGER return a non-safe integer sentinel.
  dv.setBigUint64(8, BigInt(Number.MAX_SAFE_INTEGER) + 1n, true);
  assert.equal(Number.isSafeInteger(readU64LESafe(bytes, 8)), false);
  assert.equal(Number.isSafeInteger(readU64LESafe(dv, 8)), false);

  // Normalize key round-trip
  assert.equal(normalizeReplayKey('buffer:42'), makeReplayKey(REPLAY_KIND_BUFFER, 42));
  assert.equal(normalizeReplayKey(makeReplayKey(REPLAY_KIND_BUFFER, 42)), makeReplayKey(REPLAY_KIND_BUFFER, 42));

  // Direct _replayLog.set('buffer:77', ...) fallback works with zero DataView allocation.
  const dev1 = createMockDevice('dev1');
  const proc = makeProcessor(dev1.device);
  const createPayload = new Uint8Array(16);
  const cdv = new DataView(createPayload.buffer);
  cdv.setUint32(0, 77, true);
  cdv.setUint32(4, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, true);
  cdv.setBigUint64(8, 32n, true);
  proc._replayLog.set('buffer:77', {
    kind: 'buffer',
    id: 77,
    opcode: OPCODES.CREATE_BUFFER,
    phase: 1,
    payload: createPayload,
    touched: false,
  });
  assert.equal(proc._bufferReplayMeta.has(77), false);

  const wp = writeBufferPayload(77, 0, new Uint8Array([0xfe, 0xed, 0xfa, 0xce]));
  proc._recordShadowBufferWrite(wp, 0, wp.byteLength);
  assert.equal(proc._bufferReplayMeta.has(77), true);
  assert.equal(proc.replayShadows.has(77), true);
  assert.deepEqual(Array.from(proc.replayShadows.get(77).data.subarray(0, 4)), [0xfe, 0xed, 0xfa, 0xce]);

  // Deleting via legacy string key also clears _bufferReplayMeta.
  proc._replayLog.delete('buffer:77');
  assert.equal(proc._bufferReplayMeta.has(77), false);

  proc.destroy();
});

test('classic Web Worker VM loads wgpu_replay_log.js with idempotent double-importScripts', () => {
  const imported = [];
  const sandbox = {
    console,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Map,
    Set,
    WeakMap,
    Symbol,
    TextEncoder,
    TextDecoder,
    URL,
    performance,
    setTimeout,
    clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };

  assert.doesNotThrow(() => {
    ctx.importScripts('./wgpu_replay_log.js');
    ctx.importScripts('./wgpu_replay_log.js');
  });
  assert.equal(imported.length, 2);
  assert.ok(ctx.PlayGta6WgpuReplayLog);
  assert.equal(typeof ctx.PlayGta6WgpuReplayLog.ReplayLogMap, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuReplayLog.recordShadowBufferWrite, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuReplayLog.isShadowEligibleBufferUsage, 'function');
});
