// Worker bind-group fast path (#2419): per-encoder setBindGroup dedup
// (web/workers/pass_bind_group_dedup.js) and lazy replay-log bind groups
// (web/workers/wgpu_device_recovery.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const dedupMod = require('../web/workers/pass_bind_group_dedup.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');

function makeScope() {
  const calls = [];
  class FakePass {
    setBindGroup(...args) {
      calls.push(args);
    }
  }
  return {
    calls,
    scope: { GPUComputePassEncoder: FakePass, GPURenderPassEncoder: class extends FakePass {} },
    FakePass,
  };
}

test('setBindGroup dedup skips identical re-binds on the same encoder only', () => {
  const { calls, scope, FakePass } = makeScope();
  assert.equal(dedupMod.install(true, scope), 2);
  assert.equal(dedupMod.install(true, scope), 0, 'wraps once');
  const stats = dedupMod.stats;
  const issued0 = stats.issued;
  const skipped0 = stats.skipped;
  const g1 = { id: 1 };
  const g2 = { id: 2 };
  const a = new FakePass();
  a.setBindGroup(0, g1);
  a.setBindGroup(0, g1); // same group, no offsets
  a.setBindGroup(0, g1, []); // empty offsets == no offsets
  a.setBindGroup(1, g2, [256, 0]);
  a.setBindGroup(1, g2, new Uint32Array([256, 0])); // same values
  a.setBindGroup(1, g2, [512, 0]); // offsets changed
  a.setBindGroup(1, g2, new Uint32Array([9, 512, 0, 9]), 1, 2); // 5-arg form, same values
  a.setBindGroup(0, g2); // group changed
  a.setBindGroup(0, null); // unbind
  a.setBindGroup(0, null);
  assert.equal(calls.length, 5);
  assert.deepEqual(calls.map((c) => c[0]), [0, 1, 1, 0, 0]);

  // A new pass is a new encoder: nothing carries over.
  const b = new FakePass();
  b.setBindGroup(0, null);
  b.setBindGroup(1, g2, [512, 0]);
  assert.equal(calls.length, 7);
  // Switching back to `a` resets the single tracked encoder; the call is issued.
  a.setBindGroup(0, null);
  assert.equal(calls.length, 8);
  assert.equal(stats.issued - issued0, 8);
  assert.equal(stats.skipped - skipped0, 5);
});

test('setBindGroup dedup in count-only mode issues every call', () => {
  const { calls, scope, FakePass } = makeScope();
  dedupMod.install(false, scope);
  const g = {};
  const p = new FakePass();
  p.setBindGroup(0, g);
  p.setBindGroup(0, g);
  assert.equal(calls.length, 2);
});

test('setBindGroup dedup never skips a slot with more offsets than it compares', () => {
  const { calls, scope, FakePass } = makeScope();
  dedupMod.install(true, scope);
  const g = {};
  const offs = new Array(dedupMod.MAX_DYN + 1).fill(0);
  const p = new FakePass();
  p.setBindGroup(2, g, offs);
  p.setBindGroup(2, g, offs);
  assert.equal(calls.length, 2);
});

test('setBindGroup dedup never skips a repeat of a call the encoder rejected', () => {
  let throws = true;
  let calls = 0;
  class FakePass {
    setBindGroup() {
      calls += 1;
      if (throws) throw new RangeError('bad offsets');
    }
  }
  dedupMod.install(true, { GPUComputePassEncoder: FakePass });
  const g = {};
  const p = new FakePass();
  assert.throws(() => p.setBindGroup(0, g, [256]));
  throws = false;
  p.setBindGroup(0, g, [256]);
  p.setBindGroup(0, g, [256]);
  assert.equal(calls, 2);
});

// --- lazy replay-log bind groups --------------------------------------------------------------

function makeProc(extra = {}) {
  const device = {
    features: new Set(),
    limits: {},
    queue: { submit() {}, writeBuffer() {}, writeTexture() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createCommandEncoder() {
      return { finish: () => ({}) };
    },
  };
  return new WgpuCommandProcessor(device, { getCurrentTexture: () => ({ createView: () => ({}) }) }, {
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    logger: null,
    ...extra,
  });
}

function rec(proc, opcode, bytes) {
  proc._recordReplayPacket(opcode, new DataView(bytes.buffer), 0, bytes.byteLength);
}

function bufferPacket(id) {
  const b = new Uint8Array(16);
  const v = new DataView(b.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, 0x48, true);
  v.setBigUint64(8, 256n, true);
  return b;
}

// CreateBindGroup2 with one buffer entry per id in `bufferIds`.
function bindGroup2Packet(id, layoutId, bufferIds) {
  const b = new Uint8Array(16 + bufferIds.length * 48);
  const v = new DataView(b.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, layoutId, true);
  v.setUint32(8, bufferIds.length, true);
  bufferIds.forEach((bufId, i) => {
    const o = 16 + i * 48;
    v.setUint32(o, i, true);
    v.setUint32(o + 4, 0, true);
    v.setUint32(o + 8, bufId, true);
  });
  return b;
}

function destroyPacket(id) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, id, true);
  return b;
}

function runScenario(proc) {
  rec(proc, OPCODES.CREATE_BUFFER, bufferPacket(100));
  rec(proc, OPCODES.CREATE_BUFFER, bufferPacket(101));
  rec(proc, OPCODES.CREATE_BIND_GROUP2, bindGroup2Packet(5001, 0, [100]));
  rec(proc, OPCODES.CREATE_BIND_GROUP2, bindGroup2Packet(5002, 0, [101]));
  rec(proc, OPCODES.CREATE_BIND_GROUP2, bindGroup2Packet(5003, 0, [100, 101]));
  rec(proc, OPCODES.CREATE_BIND_GROUP2, bindGroup2Packet(5004, 0, [101]));
  rec(proc, OPCODES.DESTROY_RESOURCE, destroyPacket(5004)); // group destroyed while staged
  rec(proc, OPCODES.DESTROY_RESOURCE, destroyPacket(100)); // kills 5001 and 5003
  rec(proc, OPCODES.CREATE_BUFFER, bufferPacket(100)); // new buffer 100
  rec(proc, OPCODES.CREATE_BIND_GROUP2, bindGroup2Packet(5005, 0, [100])); // after the destroy: alive
  rec(proc, OPCODES.CREATE_BUFFER, bufferPacket(101)); // re-create kills 5002
  rec(proc, OPCODES.CREATE_BIND_GROUP2, bindGroup2Packet(5006, 0, [101]));
}

test('lazy replay bind groups match the eager log after destroys and re-creates', () => {
  const eager = makeProc({ replayLazyBindGroups: false });
  const lazy = makeProc();
  assert.equal(lazy._replayBgLazy, true);
  runScenario(eager);
  runScenario(lazy);
  assert.equal(lazy._replayBindGroupKeys.size, 0, 'nothing materialized yet');
  assert.equal(lazy._replayBgPending.size, 5); // 5001, 5002, 5003 dead but still staged; 5005, 5006
  for (const id of [5001, 5002, 5003, 5004, 5005, 5006]) {
    assert.equal(
      lazy._deviceRecovery.hasReplayBindGroup(lazy, id),
      eager._deviceRecovery.hasReplayBindGroup(eager, id),
      `hasReplayBindGroup(${id})`
    );
    assert.equal(
      Boolean(lazy._deviceRecovery.getReplayBindGroupEntry(lazy, id)),
      Boolean(eager._deviceRecovery.getReplayBindGroupEntry(eager, id)),
      `getReplayBindGroupEntry(${id})`
    );
  }
  assert.ok(lazy._replayBgPendingBytes > 0);
  // Device-loss replay sees the same entries in the same phase order.
  const keysOf = (p) => p._collectOrderedReplayEntries().map((e) => `${e.kind}:${e.id}`);
  assert.deepEqual(keysOf(lazy), keysOf(eager));
  assert.equal(lazy._replayBgPending.size, 0);
  assert.equal(lazy._replayBgPendingBytes, 0);
  assert.equal(lazy._replayForgetEpoch.size, 0);
  assert.deepEqual(
    [...lazy._replayBindGroupKeys.keys()].sort(),
    [...eager._replayBindGroupKeys.keys()].sort()
  );
  assert.equal(lazy._replayBindGroupBytes, eager._replayBindGroupBytes);
});

test('lazy replay stage moves its oldest quarter into the log when full', () => {
  const proc = makeProc();
  const max = proc._replayBgPendingMax;
  rec(proc, OPCODES.CREATE_BUFFER, bufferPacket(1));
  for (let i = 0; i <= max; i += 1) {
    rec(proc, OPCODES.CREATE_BIND_GROUP2, bindGroup2Packet(10000 + i, 0, [1]));
  }
  assert.equal(proc._replayBgPending.size, (max * 3) >> 2);
  assert.equal(proc._replayBindGroupKeys.size, max + 1 - ((max * 3) >> 2));
  assert.ok(proc._replayBindGroupKeys.has(10000), 'oldest first');
  // A destroy of a materialized group still goes through the eager path.
  rec(proc, OPCODES.DESTROY_RESOURCE, destroyPacket(10000));
  assert.equal(proc._replayBindGroupKeys.has(10000), false);
  assert.equal(proc._replayLog.has('bindGroup:10000'), false);
});

test('replay eviction resumes its scan instead of restarting from the front', () => {
  const proc = makeProc({ replayLazyBindGroups: false, replayMaxBindGroups: 8 });
  rec(proc, OPCODES.CREATE_BUFFER, bufferPacket(1));
  for (let i = 0; i < 64; i += 1) {
    rec(proc, OPCODES.CREATE_BIND_GROUP2, bindGroup2Packet(20000 + i, 0, [1]));
  }
  // FIFO: the newest 8 (minus the slot freed for each insert) survive.
  const kept = [...proc._replayBindGroupKeys.keys()];
  assert.ok(kept.length <= 8);
  assert.deepEqual(kept, kept.slice().sort((x, y) => x - y));
  assert.equal(kept[kept.length - 1], 20063);
  assert.ok(kept[0] >= 20056);
});
