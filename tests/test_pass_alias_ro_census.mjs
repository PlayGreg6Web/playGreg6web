// #2419: the pass-alias resolver's read-only conflict census (by host buffer class and by how the
// read-only range relates to the writers on its buffer), and its line in the [gpu_call] summary.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { PassAliasResolver } = require('../web/workers/wgpu_pass_alias_resolver.js');
const { GpuCallTiming } = require('../web/workers/gpu_call_timing.js');

const GUEST_USAGE = 0x01fc; // vertex | index | uniform | storage | indirect | copy src/dst
const HOME_USAGE = 0x00c8; // storage | uniform | copy dst
const MIB = 1024 * 1024;

function mockDevice() {
  return {
    limits: {
      maxBufferSize: 256 * MIB,
      maxStorageBufferBindingSize: 128 * MIB,
      maxUniformBufferBindingSize: 65536,
      minStorageBufferOffsetAlignment: 256,
      minUniformBufferOffsetAlignment: 256,
    },
    createBuffer: (d) => ({ size: d.size, usage: d.usage, destroy() {} }),
    createBindGroup: (d) => ({ entries: d.entries, layout: d.layout }),
    createBindGroupLayout: (d) => ({ entries: d.entries }),
  };
}

const encoder = { copyBufferToBuffer() {}, copyTextureToTexture() {} };

function group(entries) {
  return { layout: {}, entries };
}

function ro(buffer, offset, size, uniform = false) {
  return { binding: 0, type: uniform ? 'uniform' : 'read-only-storage', buffer, offset, size, isReadOnlyBuffer: true };
}

function rw(buffer, offset, size) {
  return { binding: 1, type: 'storage', buffer, offset, size, isWritableBuffer: true };
}

test('census counts read-only conflicts by buffer class and range relation', () => {
  const resolver = new PassAliasResolver(mockDevice());
  const guest = { size: 8 * MIB, usage: GUEST_USAGE };
  const chunk = { size: 4 * MIB, usage: HOME_USAGE };
  const dedicated = { size: 64 * 1024, usage: HOME_USAGE };

  // Guest buffer: storage read disjoint from the writer, uniform read overlapping it.
  resolver.resolvePassAliases(encoder, [group([ro(guest, 0, 256), ro(guest, 4096, 256, true), rw(guest, 4096, 1024)])]);
  // Shared relocation chunk: two different homes, disjoint.
  resolver.resolvePassAliases(encoder, [group([ro(chunk, 0, 256), rw(chunk, 512, 256)])]);
  // Dedicated home bound read-only and writable over the same range.
  resolver.resolvePassAliases(encoder, [group([ro(dedicated, 0, 1024), rw(dedicated, 0, 1024)])]);

  const c = resolver.getRoCensus();
  assert.equal(c.guest.storage.disjoint, 1);
  assert.equal(c.guest.uniform.overlap, 1);
  assert.equal(c.homeChunk.storage.disjoint, 1);
  assert.equal(c.homeDedicated.storage.exact, 1);
  assert.equal(c.other.storage.disjoint + c.other.uniform.disjoint, 0);
  assert.equal(c.allDisjointPasses, 1, 'only the chunk pass had every read-only range disjoint');
  assert.deepEqual(resolver.getStats().roCensus, c);
});

test('no conflict, no census entry', () => {
  const resolver = new PassAliasResolver(mockDevice());
  const a = { size: MIB, usage: GUEST_USAGE };
  const b = { size: MIB, usage: GUEST_USAGE };
  resolver.resolvePassAliases(encoder, [group([ro(a, 0, 256), rw(b, 0, 256)])]);
  const c = resolver.getRoCensus();
  assert.equal(c.allDisjointPasses, 0);
  assert.equal(c.guest.storage.disjoint + c.guest.storage.overlap + c.guest.storage.exact, 0);
});

test('[gpu_call] summary carries call counts and, every 10th summary, the census', () => {
  const lines = [];
  const timing = new GpuCallTiming({ summaryEveryMs: 0, log: (l) => lines.push(l) });
  timing.processor = { frameCount: 0, _passAliasResolver: { getRoCensus: () => ({ allDisjointPasses: 7 }) } };
  timing.record('device.createBindGroup', 0, 1, []);
  timing.record('device.createBindGroup', 1, 2, []);
  timing.record('encoder.beginComputePass', 2, 3, []);
  const first = timing.flush(3);
  assert.equal(first.counts['device.createBindGroup'], 2);
  assert.equal(first.counts['encoder.beginComputePass'], 1);
  assert.equal(first.counts['cpass.dispatchWorkgroups'], 0);
  assert.deepEqual(first.roAlias, { allDisjointPasses: 7 });
  const second = timing.flush(4);
  assert.equal(second.roAlias, undefined);
});
