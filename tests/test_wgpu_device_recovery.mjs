// Focused unit tests for tightened replay-log bounds (64 MiB / 16,384 bind groups),
// config overrides, and O(1) dead/superseded bind-group pruning in web/workers/wgpu_device_recovery.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const recoveryMod = require('../web/workers/wgpu_device_recovery.js');
const {
  WgpuDeviceRecovery,
  REPLAY_LOG_MAX_ENTRIES,
  REPLAY_LOG_MAX_BYTES,
  REPLAY_LOG_MAX_BIND_GROUPS,
  BALANCED_REPLAY_LOG_MAX_BYTES,
  BALANCED_REPLAY_LOG_MAX_BIND_GROUPS,
  LOW_RAM_REPLAY_LOG_MAX_BYTES,
  LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS,
  resolveReplayLogLimitsForProfile,
} = recoveryMod;
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets, V2_OPCODES, TEXTURE_FORMAT_NAMES } = require(
  '../web/workers/render_state_packets.js'
);

const MiB = 1024 * 1024;
const RGBA8 = TEXTURE_FORMAT_NAMES.indexOf('rgba8unorm');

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
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.byteLength;
  }
  return out;
}

function u32Packet(opcode, values) {
  const payload = new Uint8Array(values.length * 4);
  const view = new DataView(payload.buffer);
  values.forEach((v, i) => view.setUint32(i * 4, v, true));
  return packet(opcode, payload);
}

function createBufferPacket(id, usage, size) {
  const payload = new Uint8Array(16);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, usage, true);
  view.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, payload);
}

function createTexture2Packet(id, width = 16, height = 16, usage = 0x04 | 0x02) {
  const payload = new Uint8Array(40);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, width, true);
  view.setUint32(8, height, true);
  view.setUint32(12, 1, true);
  view.setUint32(16, 1, true);
  view.setUint32(20, 1, true);
  view.setUint32(24, usage, true);
  view.setUint8(28, 1); // 2d
  view.setUint8(29, RGBA8);
  return packet(V2_OPCODES.CREATE_TEXTURE2, payload);
}

function createSamplerPacket(id) {
  return u32Packet(OPCODES.CREATE_SAMPLER, [id, 0, 0, 0, 1, 1, 0, 0]);
}

function bindGroupLayoutPacket(id, entries) {
  const payload = new Uint8Array(24 + entries.length * 24);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, entries.length, true);
  entries.forEach((e, i) => {
    const o = 24 + i * 24;
    view.setUint32(o, e.binding, true);
    view.setUint32(o + 4, e.visibility, true);
    view.setUint8(o + 8, e.type);
    view.setUint8(o + 9, e.subtype || 0);
    view.setUint8(o + 10, e.dimension || 0);
    view.setUint8(o + 11, e.flags || 0);
    view.setBigUint64(o + 16, BigInt(e.minBindingSize || 0), true);
  });
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, payload);
}

function bindGroup1Packet(id, pipelineOrLayoutId, groupIndex, entries) {
  const payload = new Uint8Array(16 + entries.length * 32);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, pipelineOrLayoutId, true);
  view.setUint32(8, groupIndex, true);
  view.setUint32(12, entries.length, true);
  entries.forEach((e, i) => {
    const o = 16 + i * 32;
    view.setUint32(o, e.binding, true);
    view.setUint32(o + 4, e.type, true);
    view.setUint32(o + 8, e.id, true);
    view.setBigUint64(o + 16, BigInt(e.offset || 0), true);
    view.setBigUint64(o + 24, BigInt(e.size || 0), true);
  });
  return packet(OPCODES.CREATE_BIND_GROUP, payload);
}

function bindGroup2Packet(id, layoutId, entries) {
  const payload = new Uint8Array(16 + entries.length * 48);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, layoutId, true);
  view.setUint32(8, entries.length, true);
  entries.forEach((e, i) => {
    const o = 16 + i * 48;
    view.setUint32(o, e.binding, true);
    view.setUint32(o + 4, e.type, true);
    view.setUint32(o + 8, e.id, true);
    view.setBigUint64(o + 16, BigInt(e.offset || 0), true);
    view.setBigUint64(o + 24, BigInt(e.size || 0), true);
  });
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, payload);
}

const destroyPacket = (id) => u32Packet(OPCODES.DESTROY_RESOURCE, [id]);

function createMockDevice(label = 'mock') {
  let resolveLost;
  const lost = new Promise((r) => {
    resolveLost = r;
  });
  const obj = (kind, extra = {}) => ({ kind, device: label, ...extra });
  return {
    label,
    lost,
    features: new Set(),
    limits: {},
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer: (desc) =>
      obj('GPUBuffer', { size: desc.size, destroyed: false, destroy() { this.destroyed = true; } }),
    createTexture: (desc) => {
      const texture = obj('GPUTexture', {
        desc,
        destroyed: false,
        createView: (viewDesc) => obj('GPUTextureView', { texture, viewDesc }),
        destroy() {
          this.destroyed = true;
        },
      });
      return texture;
    },
    createSampler: (desc) => obj('GPUSampler', { desc }),
    createShaderModule: (desc) => obj('GPUShaderModule', { code: desc.code }),
    createBindGroupLayout: (desc) => obj('GPUBindGroupLayout', { desc }),
    createPipelineLayout: (desc) => obj('GPUPipelineLayout', { desc }),
    createRenderPipeline: (desc) =>
      obj('GPURenderPipeline', { desc, getBindGroupLayout: () => obj('GPUBindGroupLayout') }),
    createComputePipeline: (desc) =>
      obj('GPUComputePipeline', { desc, getBindGroupLayout: () => obj('GPUBindGroupLayout') }),
    createBindGroup: (desc) => obj('GPUBindGroup', { desc }),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline() {},
        setBindGroup() {},
        draw() {},
        end() {},
      }),
      finish: () => obj('GPUCommandBuffer'),
    }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
    addEventListener() {},
    removeEventListener() {},
    destroy() {
      resolveLost({ reason: 'destroyed', message: 'destroyed' });
    },
  };
}

function createMockContext() {
  return {
    getCurrentTexture: () => ({ createView: () => ({ kind: 'GPUTextureView' }) }),
    configure() {},
  };
}

function makeProcessor(device, extra = {}) {
  const proc = new WgpuCommandProcessor(device, createMockContext(), {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    logger: null,
    ...extra,
  });
  installRenderStatePackets(proc);
  return proc;
}

test('wgpu_device_recovery defaults (64 MiB / 65,536 bind groups) and preserves config overrides', () => {
  assert.equal(REPLAY_LOG_MAX_BYTES, 64 * MiB);
  assert.equal(REPLAY_LOG_MAX_BIND_GROUPS, 65536);
  assert.equal(REPLAY_LOG_MAX_ENTRIES, 262144);

  // Monotonic profile scaling: low <= balanced <= default.
  assert.equal(BALANCED_REPLAY_LOG_MAX_BYTES, 48 * MiB);
  assert.equal(BALANCED_REPLAY_LOG_MAX_BIND_GROUPS, 12288);
  assert.equal(LOW_RAM_REPLAY_LOG_MAX_BYTES, 32 * MiB);
  assert.equal(LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS, 8192);
  assert.ok(LOW_RAM_REPLAY_LOG_MAX_BYTES < BALANCED_REPLAY_LOG_MAX_BYTES);
  assert.ok(BALANCED_REPLAY_LOG_MAX_BYTES < REPLAY_LOG_MAX_BYTES);
  assert.ok(LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS < BALANCED_REPLAY_LOG_MAX_BIND_GROUPS);
  assert.ok(BALANCED_REPLAY_LOG_MAX_BIND_GROUPS < REPLAY_LOG_MAX_BIND_GROUPS);

  assert.deepEqual(resolveReplayLogLimitsForProfile('default', 'high'), {
    maxEntries: REPLAY_LOG_MAX_ENTRIES,
    maxBytes: 64 * MiB,
    maxBindGroups: 65536,
  });
  assert.deepEqual(resolveReplayLogLimitsForProfile('default', 'balanced'), {
    maxEntries: 196608,
    maxBytes: 48 * MiB,
    maxBindGroups: 12288,
  });
  assert.deepEqual(resolveReplayLogLimitsForProfile('low-ram', null), {
    maxEntries: 131072,
    maxBytes: 32 * MiB,
    maxBindGroups: 8192,
  });

  // Default processor uses bounded defaults.
  const defProc = makeProcessor(createMockDevice('def'));
  assert.equal(defProc._replayLogMaxBytes, 64 * MiB);
  assert.equal(defProc._replayLogMaxBindGroups, 65536);
  defProc.destroy();

  // Explicit constructor overrides must continue to win (including across profile switches).
  const customProc = makeProcessor(createMockDevice('custom'), {
    replayLogMaxBytes: 128 * MiB,
    replayMaxBindGroups: 4096,
    replayLogMaxEntries: 32768,
  });
  assert.equal(customProc._replayLogMaxBytes, 128 * MiB);
  assert.equal(customProc._replayLogMaxBindGroups, 4096);
  assert.equal(customProc._replayLogMaxEntries, 32768);
  customProc.applyPerfProfile('low');
  assert.equal(customProc._replayLogMaxBytes, 128 * MiB);
  assert.equal(customProc._replayLogMaxBindGroups, 4096);
  assert.equal(customProc._replayLogMaxEntries, 32768);
  customProc.destroy();
});

test('wgpu_device_recovery prunes dead bind-group replay records on buffer, texture, sampler, layout destroy and preserves live ones', () => {
  const dev1 = createMockDevice('dev1');
  const proc = makeProcessor(dev1, { replayLazyBindGroups: false }); // eager dependency index under test

  const bglEntries = [
    { binding: 0, visibility: 3, type: 0, subtype: 0, minBindingSize: 16 },
    { binding: 1, visibility: 2, type: 2, subtype: 0, dimension: 2 },
    { binding: 2, visibility: 2, type: 1, subtype: 0 },
  ];

  // Create shared layout 10, buffers 100/101, textures 200/201, samplers 300/301,
  // and 4 bind groups (3 via CREATE_BIND_GROUP2 + 1 via v1 CREATE_BIND_GROUP).
  proc.executeCommandBuffer(
    concat(
      createBufferPacket(100, 0x48, 256),
      createBufferPacket(101, 0x48, 256),
      createTexture2Packet(200),
      createTexture2Packet(201),
      createSamplerPacket(300),
      createSamplerPacket(301),
      bindGroupLayoutPacket(10, bglEntries),
      bindGroup2Packet(5001, 10, [
        { binding: 0, type: 0, id: 100, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 200 },
        { binding: 2, type: 2, id: 300 },
      ]),
      bindGroup2Packet(5002, 10, [
        { binding: 0, type: 0, id: 101, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 200 },
        { binding: 2, type: 2, id: 301 },
      ]),
      bindGroup2Packet(5003, 10, [
        { binding: 0, type: 0, id: 101, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 201 },
        { binding: 2, type: 2, id: 301 },
      ]),
      bindGroup1Packet(5004, 10, 0, [
        { binding: 0, type: 0, id: 100, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 201 },
        { binding: 2, type: 2, id: 300 },
      ])
    )
  );
  assert.equal(proc._replayBindGroupKeys.size, 4);
  assert.equal(proc.getResourceReplayStats().replayBindGroupPrunedCount, 0);

  // 1. Destroy texture 200 -> MUST prune dead bind groups 5001 and 5002 immediately, leaving 5003 & 5004!
  proc.executeCommandBuffer(destroyPacket(200));
  assert.equal(proc._replayLog.has('texture:200'), false);
  assert.equal(proc._replayLog.has('bindGroup:5001'), false);
  assert.equal(proc._replayLog.has('bindGroup:5002'), false);
  assert.equal(proc._replayBindGroupKeys.has(5001), false);
  assert.equal(proc._replayBindGroupKeys.has(5002), false);
  assert.equal(proc._replayBindGroupDeps.has(5001), false);
  assert.equal(proc._replayBindGroupDeps.has(5002), false);
  assert.equal(proc._replayLog.has('bindGroup:5003'), true);
  assert.equal(proc._replayLog.has('bindGroup:5004'), true);
  assert.equal(proc._replayBindGroupKeys.size, 2);
  assert.equal(proc.getResourceReplayStats().replayBindGroupPrunedCount, 2);
  assert.equal(proc.getResourceReplayStats().replayBindGroupEvictions, 0);

  // 2. Destroy sampler 300 -> MUST prune v1 bind group 5004, leaving 5003 intact!
  proc.executeCommandBuffer(destroyPacket(300));
  assert.equal(proc._replayLog.has('bindGroup:5004'), false);
  assert.equal(proc._replayBindGroupKeys.has(5004), false);
  assert.equal(proc._replayLog.has('bindGroup:5003'), true);
  assert.equal(proc._replayBindGroupKeys.size, 1);
  assert.equal(proc.getResourceReplayStats().replayBindGroupPrunedCount, 3);

  // 3. Device-loss recovery replays ONLY live resources (including 5003) with 0 failed resources!
  const dev2 = createMockDevice('dev2');
  proc.beginDeviceRecovery();
  proc.rebindDevice(dev2, createMockContext(), { format: 'bgra8unorm' });
  installRenderStatePackets(proc);
  const summary = proc.replayRecordedResources();
  proc.endDeviceRecovery(true);

  assert.equal(summary.failedResources, 0);
  assert.equal(proc.bindGroups.has(5001), false);
  assert.equal(proc.bindGroups.has(5002), false);
  assert.equal(proc.bindGroups.has(5004), false);
  assert.equal(proc.bindGroups.has(5003), true);
  assert.equal(proc.bindGroups.get(5003).device, 'dev2');

  // 4. Destroy bindGroupLayout 10 -> prunes remaining bind group 5003 cleanly; reverse dep map becomes empty!
  proc.executeCommandBuffer(destroyPacket(10));
  assert.equal(proc._replayLog.has('bindGroup:5003'), false);
  assert.equal(proc._replayBindGroupKeys.size, 0);
  assert.equal(proc._replayBindGroupBytes, 0);
  assert.equal(proc._replayBindGroupDeps.size, 0);
  assert.equal(proc._replayDepToBindGroups.size, 0);
  assert.equal(proc.getResourceReplayStats().replayBindGroupPrunedCount, 4);

  proc.destroy();
});

test('wgpu_device_recovery prunes superseded bind groups when referenced resources are recreated and updates deps on bind-group rebind', () => {
  const proc = makeProcessor(createMockDevice('dev1'), { replayLazyBindGroups: false }); // eager dependency index under test
  const bglEntries = [
    { binding: 0, visibility: 3, type: 0, subtype: 0, minBindingSize: 16 },
  ];

  proc.executeCommandBuffer(
    concat(
      createBufferPacket(10, 0x48, 256),
      createBufferPacket(11, 0x48, 256),
      // Texture 10 shares numeric ID 10 with buffer 10 to verify kind-disambiguated pruning!
      createTexture2Packet(10),
      bindGroupLayoutPacket(50, bglEntries),
      bindGroup2Packet(6001, 50, [{ binding: 0, type: 0, id: 10, offset: 0, size: 256 }]),
      bindGroup2Packet(6002, 50, [{ binding: 0, type: 0, id: 11, offset: 0, size: 256 }])
    )
  );
  assert.equal(proc._replayBindGroupKeys.size, 2);

  // Recreating texture 10 must NOT prune bind group 6001 (which depends on buffer:10, not texture:10).
  proc.executeCommandBuffer(createTexture2Packet(10, 32, 32));
  assert.equal(proc._replayLog.has('bindGroup:6001'), true);
  assert.equal(proc.getResourceReplayStats().replayBindGroupPrunedCount, 0);

  // Recreating buffer 10 supersedes buffer:10 -> MUST prune bind group 6001 while keeping 6002!
  proc.executeCommandBuffer(createBufferPacket(10, 0x48, 512));
  assert.equal(proc._replayLog.has('bindGroup:6001'), false);
  assert.equal(proc._replayLog.has('bindGroup:6002'), true);
  assert.equal(proc.getResourceReplayStats().replayBindGroupPrunedCount, 1);

  // Rebinding bind group 6002 from buffer 11 -> buffer 10 unlinks buffer:11 and links buffer:10.
  proc.executeCommandBuffer(
    bindGroup2Packet(6002, 50, [{ binding: 0, type: 0, id: 10, offset: 0, size: 512 }])
  );
  // Now destroying buffer 11 must NOT prune 6002 (it was rebound to buffer 10!).
  proc.executeCommandBuffer(destroyPacket(11));
  assert.equal(proc._replayLog.has('bindGroup:6002'), true);
  // Destroying buffer 10 prunes 6002 immediately.
  proc.executeCommandBuffer(destroyPacket(10));
  assert.equal(proc._replayLog.has('bindGroup:6002'), false);
  assert.equal(proc._replayBindGroupDeps.size, 0);
  assert.equal(proc._replayDepToBindGroups.size, 0);

  proc.destroy();
});

test('wgpu_device_recovery evictOldestReplayBindGroup and setEnableResourceReplay(false, { clear: true }) leave zero leaked dep edges', () => {
  const proc = makeProcessor(createMockDevice('dev1'), { replayMaxBindGroups: 2 });
  const bglEntries = [{ binding: 0, visibility: 3, type: 0, subtype: 0, minBindingSize: 16 }];
  proc.executeCommandBuffer(
    concat(
      createBufferPacket(1, 0x48, 64),
      bindGroupLayoutPacket(2, bglEntries),
      bindGroup2Packet(100, 2, [{ binding: 0, type: 0, id: 1, offset: 0, size: 64 }]),
      bindGroup2Packet(101, 2, [{ binding: 0, type: 0, id: 1, offset: 0, size: 64 }]),
      bindGroup2Packet(102, 2, [{ binding: 0, type: 0, id: 1, offset: 0, size: 64 }])
    )
  );
  assert.equal(proc._replayBindGroupKeys.size, 2);
  assert.equal(proc._replayBindGroupDeps.has(100), false, 'evicted bind group 100 must unlink dep edges');
  assert.equal(proc._replayBindGroupDeps.size, 2);

  proc.setEnableResourceReplay(false, { clear: true });
  assert.equal(proc._replayBindGroupDeps.size, 0);
  assert.equal(proc._replayDepToBindGroups.size, 0);
  assert.equal(proc._replayLogBytes, 0);
  assert.equal(proc._replayBindGroupBytes, 0);

  proc.destroy();
});

test('wgpu_device_recovery.js exports tightened constants and pruneReplayBindGroupsForResource in classic Web Worker VM', () => {
  const src = fs.readFileSync(
    new URL('../web/workers/wgpu_device_recovery.js', import.meta.url),
    'utf8'
  );
  const sandbox = { globalThis: {} };
  sandbox.self = sandbox.globalThis;
  vm.runInNewContext(src, sandbox);
  const api = sandbox.globalThis.PlayGta6WgpuDeviceRecovery;
  assert.ok(api && typeof api.WgpuDeviceRecovery === 'function');
  assert.equal(api.REPLAY_LOG_MAX_BYTES, 64 * MiB);
  assert.equal(api.REPLAY_LOG_MAX_BIND_GROUPS, 65536);
  const inst = new WgpuDeviceRecovery();
  assert.equal(typeof inst.pruneReplayBindGroupsForResource, 'function');
});
