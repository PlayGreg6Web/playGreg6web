import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

const {
  WgpuCommandProcessor,
  OPCODES,
  BUFFER_USAGE,
} = require('../web/workers/wgpu_worker.js');

const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const { WgpuResourceOps } = require('../web/workers/wgpu_resource_ops.js');

class StreamBuilder {
  constructor() {
    this._chunks = [];
  }

  packet(opcode, payload = new Uint8Array(0)) {
    const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
    const out = new Uint8Array(8 + bytes.byteLength);
    const view = new DataView(out.buffer);
    view.setUint16(0, opcode, true);
    view.setUint16(2, 0, true);
    view.setUint32(4, bytes.byteLength, true);
    out.set(bytes, 8);
    this._chunks.push(out);
    return this;
  }

  beginFrame() {
    return this.packet(OPCODES.BEGIN_FRAME);
  }

  present() {
    return this.packet(OPCODES.PRESENT);
  }

  createBuffer(id, usage, byteSize) {
    const buf = new ArrayBuffer(16);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, usage, true);
    view.setBigUint64(8, BigInt(byteSize), true);
    return this.packet(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
  }

  createBindGroupLayout(id, contentId = 1n) {
    const buf = new ArrayBuffer(24 + 24);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, 1, true); // count = 1
    view.setUint32(8, 0, true); // flags
    view.setBigUint64(16, BigInt(contentId), true);
    // Entry 0: uniform buffer at binding 0
    view.setUint32(24, 0, true);
    view.setUint32(28, 0x3, true); // VS | FS
    view.setUint8(32, 0); // BUFFER
    view.setUint8(33, 0); // uniform
    view.setBigUint64(40, 64n, true);
    return this.packet(OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
  }

  createBindGroup2(id, layoutId, bufferId, size = 256) {
    const buf = new ArrayBuffer(16 + 48);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, layoutId, true);
    view.setUint32(8, 1, true); // count = 1
    view.setUint32(12, 0, true);
    // Entry 0 (48 bytes): binding 0, BUFFER (0), resourceId = bufferId, offset = 0, size
    view.setUint32(16, 0, true);
    view.setUint32(20, 0, true);
    view.setUint32(24, bufferId, true);
    view.setUint32(28, 0, true);
    view.setBigUint64(32, 0n, true);
    view.setBigUint64(40, BigInt(size), true);
    return this.packet(OPCODES.CREATE_BIND_GROUP2, new Uint8Array(buf));
  }

  setBindGroup2(groupIndex, bindGroupId) {
    const buf = new ArrayBuffer(16);
    const view = new DataView(buf);
    view.setUint32(0, groupIndex, true);
    view.setUint32(4, bindGroupId, true);
    view.setUint32(8, 0, true);
    view.setUint32(12, 0, true);
    return this.packet(OPCODES.SET_BIND_GROUP2, new Uint8Array(buf));
  }

  finish() {
    let total = 0;
    for (const c of this._chunks) total += c.byteLength;
    const merged = new Uint8Array(total);
    let pos = 0;
    for (const c of this._chunks) {
      merged.set(c, pos);
      pos += c.byteLength;
    }
    return merged;
  }
}

function createMockDevice() {
  let nextId = 1;
  const noopPass = {
    setPipeline() {},
    setBindGroup() {},
    setVertexBuffer() {},
    setIndexBuffer() {},
    setViewport() {},
    setScissorRect() {},
    draw() {},
    drawIndexed() {},
    dispatchWorkgroups() {},
    end() {},
  };
  const device = {
    features: new Set(),
    limits: {
      maxBindGroups: 4,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    queue: {
      submit() {},
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    createBuffer(desc) {
      return { _id: nextId++, desc, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
    },
    createTexture(desc) {
      return {
        _id: nextId++,
        desc,
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        createView() {
          return { _viewId: nextId++, destroyed: false };
        },
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createBindGroupLayout(desc) {
      return { _id: nextId++, desc, destroyed: false };
    },
    createBindGroup(desc) {
      return { _id: nextId++, desc, destroyed: false };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return noopPass;
        },
        beginComputePass() {
          return noopPass;
        },
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToTexture() {},
        finish() {
          return { _cmd: nextId++ };
        },
      };
    },
    pushErrorScope() {},
    popErrorScope() {
      return Promise.resolve(null);
    },
  };
  const ctx = {
    configure() {},
    getCurrentTexture() {
      return {
        createView() {
          return { _swapView: true };
        },
      };
    },
  };
  return { device, ctx };
}

test('budget-evicted bind group survives replay-bind-groups memory-pressure trim and SetBindGroup2 with 0 unknownBindGroupErrors', () => {
  const { device, ctx } = createMockDevice();
  const proc = new WgpuCommandProcessor(device, ctx, {
    maxLiveBindGroups: 4,
    bindGroupMinIdleFrames: 0,
    enableResourceReplay: true,
    replayLogMaxBindGroups: 8,
  });
  const rs = installRenderStatePackets(proc);

  const setup = new StreamBuilder();
  setup.beginFrame();
  setup.createBuffer(10, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256);
  setup.createBindGroupLayout(20, 20n);
  for (let i = 1; i <= 8; i += 1) {
    setup.createBindGroup2(100 + i, 20, 10, 256);
  }
  setup.present();
  proc.executeCommandBuffer(setup.finish());

  // Advance one frame so idle age exceeds minIdleFrames (0) and oldest bind groups (101..104) evict.
  const tick = new StreamBuilder();
  tick.beginFrame();
  for (let i = 5; i <= 8; i += 1) {
    tick.setBindGroup2(0, 100 + i);
  }
  tick.present();
  proc.executeCommandBuffer(tick.finish());

  assert.equal(proc.bindGroups.has(101), false, 'bg 101 should be evicted over budget');

  // Now trigger MemoryPressureController trim on replay-bind-groups down to 0 bytes,
  // wiping _replayLog payloads for the evicted bind groups.
  const pool =
    proc.memoryPressure && proc.memoryPressure._pools
      ? proc.memoryPressure._pools.find((p) => p && p.name === 'replay-bind-groups')
      : null;
  if (pool) {
    pool.trimToBytes(0);
  } else {
    proc.trimReplayBindGroupsToBytes(0);
  }
  assert.equal(proc._replayBindGroupKeys.size, 0, 'replay bind groups should be fully trimmed');

  // Bind every evicted bind group (101..104) via SetBindGroup2; every one must recreate cleanly!
  const rebind = new StreamBuilder();
  rebind.beginFrame();
  for (let i = 1; i <= 4; i += 1) {
    rebind.setBindGroup2(0, 100 + i);
  }
  rebind.present();
  proc.executeCommandBuffer(rebind.finish());

  assert.equal(
    rs.telemetry.unknownBindGroupErrors,
    0,
    'evicted + replay-trimmed bind groups must not trigger unknownBindGroupErrors'
  );
  assert.equal(proc.bindGroups.has(101), true, 'bg 101 must be recreated cleanly from stripped template');
  assert.equal(proc.bindGroups.has(104), true, 'bg 104 must be recreated cleanly from stripped template');
});

test('resource-pruned rebuild descriptor cache retains > 512 templates during large texture/buffer churn', () => {
  const { device, ctx } = createMockDevice();
  const proc = new WgpuCommandProcessor(device, ctx, {
    maxLiveBindGroups: 4096,
    enableResourceReplay: false,
  });
  const rs = installRenderStatePackets(proc);

  const setup = new StreamBuilder();
  setup.beginFrame();
  setup.createBuffer(10, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256);
  setup.createBindGroupLayout(20, 20n);
  const count = 600;
  for (let i = 1; i <= count; i += 1) {
    setup.createBindGroup2(1000 + i, 20, 10, 256);
  }
  setup.present();
  proc.executeCommandBuffer(setup.finish());

  // Simulate buffer 10 being evicted/destroyed (like texture budget LRU eviction).
  proc._destroyBufferIfPresent(10);
  assert.equal(proc.bindGroups.has(1001), false, 'bg 1001 should be pruned on buffer destroy');
  assert.equal(proc.bindGroups.has(1600), false, 'bg 1600 should be pruned on buffer destroy');
  assert.ok(
    proc._bindGroupBudget.prunedRebuildDescriptorCount >= count,
    `expected >= ${count} pruned rebuild descriptors retained, got ${proc._bindGroupBudget.prunedRebuildDescriptorCount}`
  );

  // Recreate buffer 10 and rebind both oldest (1001) and newest (1600) bind groups.
  const rebind = new StreamBuilder();
  rebind.beginFrame();
  rebind.createBuffer(10, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256);
  rebind.setBindGroup2(0, 1001);
  rebind.setBindGroup2(0, 1600);
  rebind.present();
  proc.executeCommandBuffer(rebind.finish());

  assert.equal(rs.telemetry.unknownBindGroupErrors, 0, 'oldest pruned bind group (1001) must still rebuild cleanly');
  assert.equal(proc.bindGroups.has(1001), true);
  assert.equal(proc.bindGroups.has(1600), true);
});

test('retireOrDestroyGpuResource avoids redundant high-water flush storm from in-flight destroys and mid-frame passes', () => {
  const ops = new WgpuResourceOps();
  let flushCalls = 0;
  let drainCalls = 0;
  let resolveFence = null;
  const fencePromise = new Promise((res) => {
    resolveFence = res;
  });

  const processor = {
    _destroyed: false,
    _deviceLost: false,
    _deviceRecovering: false,
    _deviceGeneration: 1,
    device: { queue: { onSubmittedWorkDone: () => fencePromise } },
    _deferredGpuDestroys: [],
    _deferredGpuDestroysSet: new Set(),
    _inFlightDeferredDestroys: new Set(),
    _deferredResourceBytes: new WeakMap(),
    _pendingDeferredDestroyBytes: 0,
    _queuedDeferredDestroyBytes: 0,
    _lastMidFrameDeferredFlushBytes: 0,
    _deferredDestroyCount: 0,
    _deferredHighWaterFlushes: 0,
    _maxDeferredGpuDestroys: 2048,
    _maxDeferredGpuDestroyBytes: 256 * 1024 * 1024,
    _liveTextureBytes: 2 * 1024 * 1024 * 1024, // >= 1 GiB high-VRAM threshold -> 64 MiB cap
    _liveBufferBytes: 1 * 1024 * 1024 * 1024,
    _pendingEncoder: { _enc: 1 },
    _hasPendingUploadCommands: true,
    _passCommands: [],
    _asyncDeferredDestroyFlushInFlight: false,
    _isFrameOrBatchActive: () => true,
    _getWorkDoneFence: () => fencePromise,
    _decrementDeferredDestroyBytes(res) {
      ops.decrementDeferredDestroyBytes(this, res);
    },
    _flushPendingUploads() {
      flushCalls += 1;
      this._pendingEncoder = null;
      this._hasPendingUploadCommands = false;
    },
    _drainDeferredGpuDestroys() {
      drainCalls += 1;
      return ops.drainDeferredGpuDestroys(this, fencePromise);
    },
  };

  // 1) Between frames (_passCommands empty): retiring 70 MiB triggers 1 high-water flush + drain.
  ops.retireOrDestroyGpuResource(processor, { destroy() {} }, 70 * 1024 * 1024);
  assert.equal(flushCalls, 1);
  assert.equal(drainCalls, 1);
  assert.equal(processor._deferredHighWaterFlushes, 1);
  assert.equal(processor._queuedDeferredDestroyBytes, 0);
  assert.equal(processor._pendingDeferredDestroyBytes, 70 * 1024 * 1024, '70 MiB still in-flight until fence');

  // 2) While 70 MiB is still in-flight, retiring 100 tiny 64 KiB resources must NOT trigger 100 high-water flushes!
  for (let i = 0; i < 100; i += 1) {
    processor._pendingEncoder = { _enc: i + 2 };
    processor._hasPendingUploadCommands = true;
    ops.retireOrDestroyGpuResource(processor, { destroy() {} }, 64 * 1024);
  }
  assert.equal(flushCalls, 1, 'in-flight bytes must not trigger repeated high-water flushes on tiny destroys');
  assert.equal(processor._deferredHighWaterFlushes, 1);

  // 3) Mid-frame (_passCommands non-empty): retiring 70 MiB flushes ONCE, not on every subsequent small destroy.
  processor._passCommands = [{ type: 'draw' }];
  processor._pendingEncoder = { _enc: 200 };
  processor._hasPendingUploadCommands = true;
  ops.retireOrDestroyGpuResource(processor, { destroy() {} }, 70 * 1024 * 1024);
  const flushesAfterFirstMidFrame = flushCalls;
  assert.equal(flushesAfterFirstMidFrame, 2, 'first 64 MiB mid-frame burst flushes once');

  for (let i = 0; i < 50; i += 1) {
    processor._pendingEncoder = { _enc: 300 + i };
    processor._hasPendingUploadCommands = true;
    ops.retireOrDestroyGpuResource(processor, { destroy() {} }, 64 * 1024);
  }
  assert.equal(
    flushCalls,
    flushesAfterFirstMidFrame,
    'subsequent small mid-frame destroys must not storm queue.submit while under next 64 MiB delta'
  );

  resolveFence();
});

test('maybeReclaimStallTimeVram respects churnInterval when liveTexBytes >= 1.25 GiB but queued destroys < 64 MiB', () => {
  const ops = new WgpuResourceOps();
  let fenceCalls = 0;
  const proc = {
    _destroyed: false,
    _deviceLost: false,
    _deviceRecovering: false,
    device: {
      queue: {
        onSubmittedWorkDone() {
          fenceCalls += 1;
          return Promise.resolve();
        },
      },
    },
    _liveTextureBytes: 1900 * 1024 * 1024, // 1.9 GiB (> 1.25 GiB STALL_VRAM_PRESSURE_BYTES)
    _liveBufferBytes: 1500 * 1024 * 1024,
    _pendingDeferredDestroyBytes: 4 * 1024 * 1024,
    _queuedDeferredDestroyBytes: 4 * 1024 * 1024, // Only 4 MiB queued (< 64 MiB urgent threshold)
    _deferredGpuDestroys: [{ destroy() {} }],
    _deferredGpuDestroysSet: new Set(),
    _inFlightDeferredDestroys: new Set(),
    _deferredResourceBytes: new WeakMap(),
    _deferredDestroyCount: 0,
    _deferredHighWaterFlushes: 0,
    _stallTextureChurnOps: 0,
    _stallVramReclaimPasses: 0,
    _stallTextureChurnInterval: 64,
    _pendingEncoder: null,
    _hasPendingUploadCommands: false,
    _passCommands: [],
    _getWorkDoneFence() {
      fenceCalls += 1;
      return Promise.resolve();
    },
    _decrementDeferredDestroyBytes(res) {
      ops.decrementDeferredDestroyBytes(proc, res);
    },
    _drainDeferredGpuDestroys(fence, drainOpts) {
      return ops.drainDeferredGpuDestroys(proc, fence, drainOpts);
    },
  };

  // First 63 small texture ops must NOT trigger reclaimStallTimeVram on every single op.
  for (let i = 0; i < 63; i += 1) {
    assert.equal(ops.maybeReclaimStallTimeVram(proc), null);
  }
  assert.equal(fenceCalls, 0);
  assert.equal(proc._deferredHighWaterFlushes, 0);

  // 64th op hits churnInterval and triggers reclaim cleanly.
  const hit = ops.maybeReclaimStallTimeVram(proc);
  assert.ok(hit && hit.triggered);
  assert.equal(fenceCalls, 1);
});
