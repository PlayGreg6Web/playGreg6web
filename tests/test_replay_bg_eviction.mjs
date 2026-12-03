import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const {
  DEFAULT_LIVE_BIND_GROUP_BUDGET,
  DEFAULT_MAX_EVICTED_IDS,
  DEFAULT_MAX_PRUNED_REBUILD_DESCRIPTORS,
  WgpuBindGroupBudget,
  createWgpuBindGroupBudget,
} = require('../web/workers/wgpu_bind_group_budget.js');

const {
  REPLAY_LOG_MAX_BIND_GROUPS,
  REPLAY_LOG_MAX_BYTES,
  WgpuDeviceRecovery,
} = require('../web/workers/wgpu_device_recovery.js');

const {
  WgpuCommandProcessor,
  OPCODES,
  BUFFER_USAGE,
} = require('../web/workers/wgpu_worker.js');

const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');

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

  createBindGroupLayout(id, contentId = BigInt(id)) {
    const buf = new ArrayBuffer(24 + 24);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, 1, true);
    view.setUint32(8, 0, true);
    view.setBigUint64(16, contentId, true);
    view.setUint32(24, 0, true);
    view.setUint32(28, 0x3, true);
    view.setUint8(32, 0);
    view.setUint8(33, 0);
    view.setBigUint64(40, 64n, true);
    return this.packet(OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
  }

  createBindGroup2(id, layoutId, bufferId, size = 256) {
    const buf = new ArrayBuffer(16 + 48);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, layoutId, true);
    view.setUint32(8, 1, true);
    view.setUint32(12, 0, true);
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
    for (let i = 0; i < this._chunks.length; i += 1) {
      total += this._chunks[i].byteLength;
    }
    const out = new Uint8Array(total);
    let off = 0;
    for (let i = 0; i < this._chunks.length; i += 1) {
      out.set(this._chunks[i], off);
      off += this._chunks[i].byteLength;
    }
    return out.buffer;
  }
}

function createMockWebGpu() {
  let nextHandle = 1;
  const createdBindGroups = [];
  const device = {
    features: new Set(),
    createBuffer(desc) {
      return {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createTexture(desc) {
      const size = desc.size || {};
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        width: size.width || 1,
        height: size.height || 1,
        depthOrArrayLayers: size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        destroyed: false,
        createView(viewDesc) {
          return { kind: 'GPUTextureView', handle: nextHandle++, textureHandle: tex.handle, viewDesc };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      const bg = { kind: 'GPUBindGroup', handle: nextHandle++, desc, destroyed: false };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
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
        copyBufferToTexture() {},
        copyTextureToTexture() {},
        finish: () => ({ kind: 'GPUCommandBuffer', handle: nextHandle++ }),
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };
  const ctx = {
    getCurrentTexture: () => ({
      createView: () => ({ kind: 'GPUTextureView', id: 'swapchain' }),
    }),
  };
  return { device, ctx, createdBindGroups };
}

test('caps raised from 16384 -> 65536 and remain strictly bounded (including replay byte bound)', () => {
  assert.equal(REPLAY_LOG_MAX_BIND_GROUPS, 65536);
  assert.equal(DEFAULT_MAX_EVICTED_IDS, 65536);
  assert.equal(DEFAULT_MAX_PRUNED_REBUILD_DESCRIPTORS, 65536);
  assert.equal(DEFAULT_LIVE_BIND_GROUP_BUDGET, 4096);

  // Verify WgpuBindGroupBudget caches remain strictly bounded at configured limits.
  const budget = createWgpuBindGroupBudget({
    maxLiveBindGroups: 4,
    minIdleFrames: 0,
    maxEvictedIds: 8,
    maxPrunedRebuildDescriptors: 6,
  });
  for (let id = 1; id <= 20; id += 1) {
    budget.recordCreate(id, 10, 0);
  }
  budget.evictOverBudget(1, { canEvict: () => true });
  assert.equal(budget.evictedPendingCount, 8, '_evictedIds must stay strictly bounded');
  for (let id = 1; id <= 20; id += 1) {
    budget.stashPrunedRebuildDescriptor(id, {
      kind: 'bindGroup',
      id,
      opcode: OPCODES.CREATE_BIND_GROUP2,
      phase: 5,
      payload: new Uint8Array(64),
    });
  }
  assert.equal(
    budget.prunedRebuildDescriptorCount,
    6,
    '_prunedRebuildDescriptors must stay strictly bounded'
  );
  budget.destroy();

  // Verify _replayLog remains strictly byte-bounded by _replayLogMaxBytes.
  const mock = createMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    replayLogMaxBytes: 512,
    replayMaxBindGroups: 65536,
  });
  installRenderStatePackets(proc);
  const sb = new StreamBuilder()
    .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
    .createBindGroupLayout(10, 10n);
  for (let i = 1; i <= 32; i += 1) {
    sb.createBindGroup2(1000 + i, 10, 1);
  }
  proc.executeCommandBuffer(sb.finish());
  assert.ok(
    proc._replayLogBytes <= 512,
    `_replayLogBytes (${proc._replayLogBytes}) must stay <= _replayLogMaxBytes (512)`
  );
  assert.ok(proc._replayBindGroupKeys.size < 32, 'byte bound must still evict replay bind groups');
  proc.destroy();
});

test('frame=9737 regression: BG budget evicts live BG 393958, then replay log hits cap and evicts 393958 -> SetBindGroup2(393958) still rebuilds cleanly with zero errors', () => {
  // Run both cases:
  // (a) pre-stashed descriptor template was already dropped/absent (forces replay-entry stash on replay eviction)
  // (b) pre-stashed stripped descriptor template is present (must preserve template and not forgetEvicted)
  for (const dropPreStashedTemplate of [true, false]) {
    const mock = createMockWebGpu();
    const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
      maxLiveBindGroups: 2,
      bindGroupMinIdleFrames: 1,
      replayMaxBindGroups: 4,
    });
    const rs = installRenderStatePackets(proc);

    const TARGET_BG_ID = 393958;

    // Frame 0: create buffers (unique buffer 99 for TARGET_BG_ID so dedup never aliases it),
    // layout, TARGET_BG_ID + 3 sibling BGs (fills replayMaxBindGroups=4).
    proc.executeCommandBuffer(
      new StreamBuilder()
        .beginFrame()
        .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
        .createBuffer(99, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
        .createBindGroupLayout(10, 10n)
        .createBindGroup2(TARGET_BG_ID, 10, 99)
        .createBindGroup2(393959, 10, 1)
        .createBindGroup2(393960, 10, 1)
        .createBindGroup2(393961, 10, 1)
        .present()
        .finish()
    );
    assert.equal(proc.bindGroups.has(TARGET_BG_ID), true);
    assert.equal(proc._replayBindGroupKeys.size, 4);

    // Frames 1..2: keep only 393960 and 393961 hot; TARGET_BG_ID & 393959 exceed minIdleFrames=1 -> budget evicts them!
    for (let f = 0; f < 2; f += 1) {
      proc.executeCommandBuffer(
        new StreamBuilder()
          .beginFrame()
          .setBindGroup2(0, 393960)
          .setBindGroup2(1, 393961)
          .present()
          .finish()
      );
    }

    assert.equal(proc.bindGroups.has(TARGET_BG_ID), false, 'BG budget must have evicted live BG 393958');
    assert.equal(proc._bindGroupBudget.isEvicted(TARGET_BG_ID), true);
    assert.equal(proc._replayBindGroupKeys.has(TARGET_BG_ID), true);

    if (dropPreStashedTemplate) {
      // Simulate template having been evicted earlier or absent so _replayLog is the ONLY rebuild path!
      proc._bindGroupBudget.deletePrunedRebuildDescriptor(TARGET_BG_ID);
      assert.equal(proc._bindGroupBudget.hasPrunedRebuildDescriptor(TARGET_BG_ID), false);
    }

    // Flood new BGs so ALL 4 replay slots overflow and TARGET_BG_ID MUST be evicted from _replayLog!
    const flood = new StreamBuilder().beginFrame();
    for (let i = 0; i < 24; i += 1) {
      flood.createBindGroup2(400000 + i, 10, 1);
    }
    flood.present();
    proc.executeCommandBuffer(flood.finish());

    assert.equal(
      proc._replayBindGroupKeys.has(TARGET_BG_ID),
      false,
      'TARGET_BG_ID must have been evicted from _replayLog once cap overflowed'
    );
    assert.equal(
      proc._replayLog.has(`bindGroup:${TARGET_BG_ID}`),
      false,
      'TARGET_BG_ID payload must be removed from _replayLog'
    );
    assert.equal(
      proc._bindGroupBudget.isEvicted(TARGET_BG_ID),
      true,
      `dropPreStashedTemplate=${dropPreStashedTemplate}: must NOT forgetEvicted(393958) when rebuild descriptor is stashed`
    );
    assert.equal(
      proc._bindGroupBudget.hasPrunedRebuildDescriptor(TARGET_BG_ID),
      true,
      `dropPreStashedTemplate=${dropPreStashedTemplate}: compact GPU-object-free rebuild descriptor must be stashed`
    );

    // Verify stashed rebuild descriptor holds ZERO GPU objects.
    const stashed = proc._bindGroupBudget.getPrunedRebuildDescriptor(TARGET_BG_ID);
    assert.ok(stashed);
    assert.equal(stashed.bindGroup, undefined);
    assert.equal(stashed.device, undefined);
    if (dropPreStashedTemplate) {
      assert.ok(stashed._replayEntry && stashed._replayEntry.payload instanceof Uint8Array);
    }

    // Now SetBindGroup2(0, 393958) arrives -> MUST transparently rebuild with ZERO unknownBindGroupErrors!
    const createdBefore = mock.createdBindGroups.length;
    proc.executeCommandBuffer(
      new StreamBuilder()
        .beginFrame()
        .setBindGroup2(0, TARGET_BG_ID)
        .present()
        .finish()
    );

    assert.equal(
      rs.telemetry.unknownBindGroupErrors,
      0,
      `dropPreStashedTemplate=${dropPreStashedTemplate}: SetBindGroup2(393958) must NOT emit unknown bind group`
    );
    assert.equal(proc.getValidationErrors().length, 0);
    assert.equal(proc.bindGroups.has(TARGET_BG_ID), true, '393958 must be live again after SetBindGroup2');
    assert.equal(rs.bindGroupDescriptors.has(TARGET_BG_ID), true);
    assert.equal(mock.createdBindGroups.length, createdBefore + 1);
    assert.equal(proc._bindGroupBudget.isEvicted(TARGET_BG_ID), false);
    assert.equal(proc._bindGroupBudget.hasPrunedRebuildDescriptor(TARGET_BG_ID), false);

    proc.destroy();
  }
});

test('evictOldestReplayBindGroup bounded scan prefers non-budget-evicted & non-current-frame victims and stays zero-alloc', () => {
  const mock = createMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    maxLiveBindGroups: 2,
    bindGroupMinIdleFrames: 1,
    replayMaxBindGroups: 4,
  });
  installRenderStatePackets(proc);

  // Frame 0: create BGs 101, 102, 103, 104.
  proc.executeCommandBuffer(
    new StreamBuilder()
      .beginFrame()
      .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
      .createBindGroupLayout(10, 10n)
      .createBindGroup2(101, 10, 1)
      .createBindGroup2(102, 10, 1)
      .createBindGroup2(103, 10, 1)
      .createBindGroup2(104, 10, 1)
      .present()
      .finish()
  );

  // Frame 1: touch 103 & 104; Frame 2: touch 103 & 104 -> budget evicts 101 & 102!
  for (let f = 0; f < 2; f += 1) {
    proc.executeCommandBuffer(
      new StreamBuilder()
        .beginFrame()
        .setBindGroup2(0, 103)
        .setBindGroup2(1, 104)
        .present()
        .finish()
    );
  }
  assert.equal(proc._bindGroupBudget.isEvicted(101), true);
  assert.equal(proc._bindGroupBudget.isEvicted(102), true);
  assert.equal(proc._bindGroupBudget.isEvicted(103), false);
  assert.equal(proc._bindGroupBudget.isEvicted(104), false);

  // Advance to Frame 3 without touching 103 (only touch 104 on frame 3).
  // In _replayBindGroupKeys order: 101 (evicted), 102 (evicted), 103 (live, frame 2), 104 (live, frame 3).
  // Adding BG 105 on Frame 3 triggers one eviction -> MUST prefer live idle BG 103 over budget-evicted 101/102 and current-frame 104!
  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let forbiddenCalls = 0;
  JSON.stringify = () => {
    forbiddenCalls += 1;
    return '';
  };
  Object.keys = () => {
    forbiddenCalls += 1;
    return [];
  };
  Object.entries = () => {
    forbiddenCalls += 1;
    return [];
  };
  try {
    proc.executeCommandBuffer(
      new StreamBuilder()
        .beginFrame()
        .setBindGroup2(0, 104)
        .createBindGroup2(105, 10, 1)
        .present()
        .finish()
    );
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }

  assert.equal(forbiddenCalls, 0, 'evictOldestReplayBindGroup must not allocate via JSON.stringify/Object.keys/Object.entries');
  assert.equal(proc._replayBindGroupKeys.has(101), true, 'budget-evicted 101 should be spared when live idle 103 exists');
  assert.equal(proc._replayBindGroupKeys.has(102), true, 'budget-evicted 102 should be spared when live idle 103 exists');
  assert.equal(proc._replayBindGroupKeys.has(103), false, 'live idle 103 should be preferred over budget-evicted & current-frame entries');
  assert.equal(proc._replayBindGroupKeys.has(104), true, 'current-frame live 104 should be spared over older idle 103');
  assert.equal(proc.bindGroups.has(103), true, '103 remains live in GPU bindGroups map');

  proc.destroy();
});

test('evictOldestReplayBindGroup respects maxPrunedRebuildDescriptors=0 by calling forgetEvicted cleanly', () => {
  const mock = createMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    maxLiveBindGroups: 1,
    bindGroupMinIdleFrames: 0,
    replayMaxBindGroups: 2,
    bindGroupBudgetOptions: {
      maxPrunedRebuildDescriptors: 0,
    },
  });
  installRenderStatePackets(proc);

  proc.executeCommandBuffer(
    new StreamBuilder()
      .beginFrame()
      .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
      .createBindGroupLayout(10, 10n)
      .createBindGroup2(501, 10, 1)
      .createBindGroup2(502, 10, 1)
      .present()
      .finish()
  );
  // Frame 1: touch 502 so budget evicts 501 (no template stashed because maxPrunedRebuildDescriptors=0).
  proc.executeCommandBuffer(
    new StreamBuilder().beginFrame().setBindGroup2(0, 502).present().finish()
  );
  assert.equal(proc._bindGroupBudget.isEvicted(501), true);
  assert.equal(proc._bindGroupBudget.hasPrunedRebuildDescriptor(501), false);
  assert.equal(proc.bindGroups.has(501), false);

  // Frame 2: touch 502 on current frame and create 503 -> evicts 501 from _replayLog; since stashing
  // is disabled (maxPrunedRebuildDescriptors=0), forgetEvicted(501) runs cleanly.
  proc.executeCommandBuffer(
    new StreamBuilder().beginFrame().setBindGroup2(0, 502).createBindGroup2(503, 10, 1).present().finish()
  );
  assert.equal(proc._replayBindGroupKeys.has(501), false);
  assert.equal(proc._bindGroupBudget.isEvicted(501), false);

  proc.destroy();
});

test('classic Web Worker importScripts + Node CommonJS dual compatibility exposes 65536 caps and stashPrunedRebuildDescriptor', () => {
  const budgetSrc = readFileSync(path.join(WORKERS_DIR, 'wgpu_bind_group_budget.js'), 'utf8');
  const recoverySrc = readFileSync(path.join(WORKERS_DIR, 'wgpu_device_recovery.js'), 'utf8');
  const vmCtx = vm.createContext({
    console,
    Uint8Array,
    DataView,
    ArrayBuffer,
    Map,
    Set,
    Promise,
  });
  vmCtx.self = vmCtx;
  vmCtx.globalThis = vmCtx;

  assert.doesNotThrow(() => {
    vm.runInContext(budgetSrc, vmCtx, { filename: 'wgpu_bind_group_budget.js' });
    vm.runInContext(recoverySrc, vmCtx, { filename: 'wgpu_device_recovery.js' });
  });

  const bgApi = vmCtx.PlayGta6WgpuBindGroupBudget;
  const recApi = vmCtx.PlayGta6WgpuDeviceRecovery;
  assert.equal(bgApi.DEFAULT_MAX_EVICTED_IDS, 65536);
  assert.equal(bgApi.DEFAULT_MAX_PRUNED_REBUILD_DESCRIPTORS, 65536);
  assert.equal(recApi.REPLAY_LOG_MAX_BIND_GROUPS, 65536);
  assert.equal(recApi.REPLAY_LOG_MAX_BYTES, REPLAY_LOG_MAX_BYTES);
  const b = new bgApi.WgpuBindGroupBudget();
  assert.equal(typeof b.isEvicted, 'function');
  assert.equal(typeof b.stashPrunedRebuildDescriptor, 'function');
  assert.equal(typeof b.getLastUseFrame, 'function');
  assert.equal(typeof new recApi.WgpuDeviceRecovery().evictOldestReplayBindGroup, 'function');
  assert.equal(typeof WgpuBindGroupBudget, 'function');
  assert.equal(typeof WgpuDeviceRecovery, 'function');
  b.destroy();
});
