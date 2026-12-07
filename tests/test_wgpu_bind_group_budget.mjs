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
  BALANCED_LIVE_BIND_GROUP_BUDGET,
  LOW_RAM_LIVE_BIND_GROUP_BUDGET,
  DEFAULT_MIN_IDLE_FRAMES,
  resolveLiveBindGroupBudget,
  WgpuBindGroupBudget,
  createWgpuBindGroupBudget,
} = require('../web/workers/wgpu_bind_group_budget.js');

const {
  WgpuCommandProcessor,
  OPCODES,
  BUFFER_USAGE,
  TEXTURE_USAGE,
  TEXTURE_DIMENSION,
  SHADER_STAGE,
  REPLAY_LOG_MAX_BIND_GROUPS,
  REPLAY_LOG_MAX_BYTES,
  LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS,
  LOW_RAM_REPLAY_LOG_MAX_BYTES,
  resolveReplayLogLimitsForProfile,
} = require('../web/workers/wgpu_worker.js');

const {
  installRenderStatePackets,
  TEXTURE_FORMAT_NAMES: V2_TEXTURE_FORMAT_NAMES,
} = require('../web/workers/render_state_packets.js');

const { GpuResourceRegistry } = require('../web/workers/resource_registry.js');

function v2FormatCode(name) {
  const idx = V2_TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `unknown v2 format ${name}`);
  return idx;
}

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

  createTexture2({
    id,
    width,
    height,
    depthOrLayers = 1,
    mipLevels = 1,
    sampleCount = 1,
    usage = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
    dimension = TEXTURE_DIMENSION.DIM_2D,
    format = 'rgba8unorm',
  }) {
    const buf = new ArrayBuffer(40);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, width, true);
    view.setUint32(8, height, true);
    view.setUint32(12, depthOrLayers, true);
    view.setUint32(16, mipLevels, true);
    view.setUint32(20, sampleCount, true);
    view.setUint32(24, usage, true);
    view.setUint8(28, dimension);
    view.setUint8(29, typeof format === 'number' ? format : v2FormatCode(format));
    view.setUint8(30, 0);
    view.setUint8(31, 0);
    return this.packet(OPCODES.CREATE_TEXTURE2, new Uint8Array(buf));
  }

  createBindGroupLayout(id, contentId = 1n) {
    const buf = new ArrayBuffer(24 + 24);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, 1, true); // count = 1
    view.setUint32(8, 0, true); // flags
    view.setBigUint64(16, contentId, true);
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
    view.setUint32(20, 0, true); // BIND_RESOURCE_TYPE.BUFFER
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
    view.setUint32(8, 0, true); // dynamic offset count
    view.setUint32(12, 0, true);
    return this.packet(OPCODES.SET_BIND_GROUP2, new Uint8Array(buf));
  }

  createShaderModule(id, stage, code) {
    const enc = new TextEncoder().encode(code);
    const buf = new ArrayBuffer(16 + enc.byteLength);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, stage, true);
    view.setUint32(8, enc.byteLength, true);
    view.setUint32(12, 0, true);
    new Uint8Array(buf, 16).set(enc);
    return this.packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
  }

  createRenderPipeline(id, vsId, fsId = 0) {
    const buf = new ArrayBuffer(24);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, vsId, true);
    view.setUint32(8, fsId, true);
    return this.packet(OPCODES.CREATE_RENDER_PIPELINE, new Uint8Array(buf));
  }

  createBindGroupV1(id, pipelineId, groupIndex, bufferId, size = 256) {
    // Header: 16B (id, pipelineId, groupIndex, entryCount) + 1 entry x 24B (binding, type, resId, pad, offset64? Actually check v1 layout)
    // v1 GpuBindGroupEntry: binding(4), type(4), resourceId(4), reserved(4), offset(8), size(8) = 32B
    const buf = new ArrayBuffer(16 + 32);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, pipelineId, true);
    view.setUint32(8, groupIndex, true);
    view.setUint32(12, 1, true);
    view.setUint32(16, 0, true); // binding
    view.setUint32(20, 0, true); // BUFFER
    view.setUint32(24, bufferId, true);
    view.setUint32(28, 0, true);
    view.setBigUint64(32, 0n, true);
    view.setBigUint64(40, BigInt(size), true);
    return this.packet(OPCODES.CREATE_BIND_GROUP, new Uint8Array(buf));
  }

  setBindGroupV1(groupIndex, bindGroupId) {
    const buf = new ArrayBuffer(8);
    const view = new DataView(buf);
    view.setUint32(0, groupIndex, true);
    view.setUint32(4, bindGroupId, true);
    return this.packet(OPCODES.SET_BIND_GROUP, new Uint8Array(buf));
  }

  destroyResource(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id, true);
    return this.packet(OPCODES.DESTROY_RESOURCE, new Uint8Array(buf));
  }

  finish() {
    const total = this._chunks.reduce((sum, c) => sum + c.byteLength, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of this._chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out.buffer;
  }
}

function createMockWebGpu() {
  let nextHandle = 1;
  const createdBindGroups = [];
  const boundBindGroups = [];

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
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createRenderPipeline(desc) {
      return {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: (i) => ({ kind: 'autoBgl', index: i }),
      };
    },
    createBindGroup(desc) {
      const bg = { kind: 'GPUBindGroup', handle: nextHandle++, desc };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup(slot, bg) {
              boundBindGroups.push({ slot, bg });
            },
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
            setBindGroup(slot, bg) {
              boundBindGroups.push({ slot, bg });
            },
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

  return { device, ctx, createdBindGroups, boundBindGroups };
}

test('WgpuBindGroupBudget: defaults, profile scaling, LRU eviction, idle guard, replay guard, and per-layout census', () => {
  assert.equal(DEFAULT_LIVE_BIND_GROUP_BUDGET, 4096);
  assert.equal(BALANCED_LIVE_BIND_GROUP_BUDGET, 3072);
  assert.equal(LOW_RAM_LIVE_BIND_GROUP_BUDGET, 2048);
  assert.equal(DEFAULT_MIN_IDLE_FRAMES, 2);
  assert.equal(globalThis.PlayGta6WgpuBindGroupBudget.WgpuBindGroupBudget, WgpuBindGroupBudget);

  assert.equal(resolveLiveBindGroupBudget({ memoryProfile: 'default' }), 4096);
  assert.equal(resolveLiveBindGroupBudget({ memoryProfile: 'low-ram' }), 2048);
  assert.equal(resolveLiveBindGroupBudget({ memoryProfile: '16gb' }), 2048);
  assert.equal(resolveLiveBindGroupBudget({ perfProfileName: 'balanced' }), 3072);
  assert.equal(resolveLiveBindGroupBudget({ maxLiveBindGroups: 1234 }), 1234);

  const budget = createWgpuBindGroupBudget({ maxLiveBindGroups: 3, minIdleFrames: 2 });
  assert.equal(budget.budget, 3);

  // Frame 0: create 5 bind groups across layouts 10 (3 BGs) and 20 (2 BGs).
  budget.recordCreate(1, 10, 0);
  budget.recordCreate(2, 10, 0);
  budget.recordCreate(3, 10, 0);
  budget.recordCreate(4, 20, 0);
  budget.recordCreate(5, 20, 0);
  assert.equal(budget.live, 5);
  assert.equal(budget.peakLive, 5);

  // Touch BG 1 on frame 2 (promotes to MRU tail); touching again hits tail-check fast path.
  assert.equal(budget.touch(1, 2), true);
  assert.equal(budget.touch(1, 2), true);

  // Frame 2: age of BGs 2..5 is 2 (<= minIdleFrames=2), so ZERO evictions yet!
  const evictedList = [];
  const r2 = budget.evictOverBudget(2, {
    canEvict: () => true,
    onEvict: (id) => evictedList.push(id),
  });
  assert.equal(r2.evictedCount, 0);
  assert.equal(budget.live, 5);

  // Frame 3: BGs 2..5 are idle for 3 frames (> 2).
  // Suppose BG 2 lacks a retained replay payload -> skipped! BGs 3 and 4 have replay -> evicted!
  const r3 = budget.evictOverBudget(3, {
    canEvict: (id) => id !== 2,
    onEvict: (id) => evictedList.push(id),
  });
  assert.equal(r3.skippedNoReplay, 1);
  assert.equal(r3.evictedCount, 2);
  assert.deepEqual(evictedList, [3, 4]);
  assert.equal(budget.live, 3);
  assert.equal(budget.wasEvicted(3), true);
  assert.equal(budget.wasEvicted(4), true);
  assert.equal(budget.wasEvicted(1), false);
  assert.equal(budget.wasEvicted(2), false);

  // Recreate BG 3 on frame 4.
  budget.recordRecreated(3, 10, 4);
  assert.equal(budget.wasEvicted(3), false);
  assert.equal(budget.live, 4);
  assert.equal(budget.recreated, 1);

  // Per-layout top-leaker census.
  const stats = budget.getStats();
  assert.equal(stats.live, 4);
  assert.equal(stats.peakLive, 5);
  assert.equal(stats.evicted, 2);
  assert.equal(stats.recreated, 1);
  assert.equal(stats.skippedNoReplay, 1);
  assert.equal(stats.topLayouts.length, 2);
  assert.equal(stats.topLayouts[0].layoutId, 10);
  assert.equal(stats.topLayouts[0].live, 3);
  assert.equal(stats.topLayouts[0].peakLive, 3);
  assert.equal(stats.topLayouts[0].evicted, 1);
  assert.equal(stats.topLayouts[0].recreated, 1);
  assert.equal(stats.topLayouts[1].layoutId, 20);
  assert.equal(stats.topLayouts[1].live, 1);
  assert.equal(stats.topLayouts[1].evicted, 1);

  // Explicit destroy clears evicted & live state cleanly.
  assert.equal(budget.recordDestroy(4), true);
  assert.equal(budget.wasEvicted(4), false);
  assert.equal(budget.recordDestroy(1), true);
  assert.equal(budget.live, 3);

  budget.destroy();
  assert.equal(budget.destroyed, true);
  assert.equal(budget.live, 0);
});

test('WgpuCommandProcessor: end-of-frame bind-group budget eviction + transparent SetBindGroup2 recreation with zero validation errors', () => {
  const mock = createMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    maxLiveBindGroups: 2,
    bindGroupMinIdleFrames: 2,
  });
  const rs = installRenderStatePackets(proc);

  // Frame 0: create 5 distinct buffers, 2 layouts, and 5 v2 bind groups (IDs 101..105).
  const initStream = new StreamBuilder()
    .beginFrame()
    .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
    .createBuffer(2, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
    .createBuffer(3, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
    .createBuffer(4, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
    .createBuffer(5, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
    .createBindGroupLayout(10, 10n)
    .createBindGroupLayout(20, 20n)
    .createBindGroup2(101, 10, 1)
    .createBindGroup2(102, 10, 2)
    .createBindGroup2(103, 10, 3)
    .createBindGroup2(104, 20, 4)
    .createBindGroup2(105, 20, 5)
    .present()
    .finish();
  proc.executeCommandBuffer(initStream);

  assert.equal(proc.getValidationErrors().length, 0);
  assert.equal(proc.bindGroups.size, 5);
  assert.equal(rs.bindGroupDescriptors.size, 5);
  assert.equal(proc.getBindGroupBudgetStats().live, 5);
  assert.equal(proc.getBindGroupBudgetStats().evicted, 0);

  // Frames 1 & 2: keep BG 101 and BG 105 hot; BGs 102, 103, 104 go idle.
  for (let f = 1; f <= 2; f += 1) {
    proc.executeCommandBuffer(
      new StreamBuilder()
        .beginFrame()
        .setBindGroup2(0, 101)
        .setBindGroup2(1, 105)
        .present()
        .finish()
    );
  }
  // Still only 2 idle frames at frame 2 -> none evicted yet.
  assert.equal(proc.getBindGroupBudgetStats().evicted, 0);
  assert.equal(proc.bindGroups.size, 5);

  // Frame 3: idle age of BGs 102, 103, 104 reaches 3 (> 2) -> all 3 evicted down to budget 2!
  proc.executeCommandBuffer(
    new StreamBuilder()
      .beginFrame()
      .setBindGroup2(0, 101)
      .setBindGroup2(1, 105)
      .present()
      .finish()
  );

  const afterEvict = proc.getBindGroupBudgetStats();
  assert.equal(afterEvict.evicted, 3);
  assert.equal(afterEvict.live, 2);
  assert.equal(proc.bindGroups.size, 2);
  assert.equal(proc.bindGroups.has(101), true);
  assert.equal(proc.bindGroups.has(105), true);
  assert.equal(proc.bindGroups.has(102), false);
  assert.equal(rs.bindGroupDescriptors.has(102), false);
  assert.equal(proc.bindGroups.has(103), false);
  assert.equal(proc.bindGroups.has(104), false);

  // Frame 4: rebind evicted BG 102 via SetBindGroup2 -> must transparently recreate with 0 errors!
  const createdBefore = mock.createdBindGroups.length;
  proc.executeCommandBuffer(
    new StreamBuilder()
      .beginFrame()
      .setBindGroup2(0, 102)
      .present()
      .finish()
  );

  assert.equal(proc.getValidationErrors().length, 0);
  assert.equal(rs.telemetry.unknownBindGroupErrors, 0);
  assert.equal(mock.createdBindGroups.length, createdBefore + 1);
  assert.equal(proc.bindGroups.has(102), true);
  assert.equal(rs.bindGroupDescriptors.has(102), true);
  const afterRecreate = proc.getBindGroupBudgetStats();
  assert.equal(afterRecreate.recreated, 1);
  assert.equal(afterRecreate.topLayouts[0].layoutId, 10);

  // Binding a genuinely unknown BG 9999 still reports unknownBindGroupErrors cleanly.
  proc.executeCommandBuffer(
    new StreamBuilder()
      .beginFrame()
      .setBindGroup2(0, 9999)
      .present()
      .finish()
  );
  assert.equal(rs.telemetry.unknownBindGroupErrors, 1);

  proc.destroy();
});

test('WgpuCommandProcessor: registers remappedBindGroups, presentxBindGroupCache, and replay-bind-groups with MemoryPressureController', () => {
  const mock = createMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    memoryPressureOptions: {
      softLimitBytes: 1024 * 1024,
      hardLimitBytes: 2 * 1024 * 1024,
      moderateTargetBytes: 512,
      criticalTargetBytes: 0,
    },
  });
  const rs = installRenderStatePackets(proc);

  assert.equal(proc.memoryPressure.hasPool('remapped-bind-groups'), true);
  assert.equal(proc.memoryPressure.hasPool('presentx-bind-groups'), true);
  assert.equal(proc.memoryPressure.hasPool('replay-bind-groups'), true);

  // Seed replay bind groups + remappedBindGroups + presentxBindGroupCache.
  proc.executeCommandBuffer(
    new StreamBuilder()
      .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
      .createBindGroupLayout(10, 10n)
      .createBindGroup2(201, 10, 1)
      .createBindGroup2(202, 10, 1)
      .finish()
  );
  rs._cacheRemappedBindGroup('r:1|g0|bg201', { kind: 'GPUBindGroup' }, 'r:1', 201);
  rs._cacheRemappedBindGroup('r:2|g0|bg202', { kind: 'GPUBindGroup' }, 'r:2', 202);
  rs._cachePresentXBindGroup('px:1:0:rgba8unorm:def', {
    bindGroup: { kind: 'GPUBindGroup' },
    planeTextureId: 1,
  });

  const before = proc.getMemoryPressureStats();
  assert.equal(before.poolBreakdown['remapped-bind-groups'].bytes, 1024);
  assert.equal(before.poolBreakdown['presentx-bind-groups'].bytes, 512);
  assert.ok(before.poolBreakdown['replay-bind-groups'].bytes > 0);

  // Critical pressure trims all three pools cleanly to 0 without destroying live GPU textures/buffers.
  const crit = proc.applyMemoryPressure('critical');
  assert.equal(crit.trimmed, true);
  assert.equal(rs.remappedBindGroups.size, 0);
  assert.equal(rs._remappedBgByBindGroupId.size, 0);
  assert.equal(rs._remappedBgByPipelineKey.size, 0);
  assert.equal(rs.presentxBindGroupCache.size, 0);
  assert.equal(proc._replayBindGroupKeys.size, 0);
  assert.equal(proc._replayBindGroupBytes, 0);
  assert.equal(proc.buffers.get(1).destroyed, false);

  proc.destroy();
});

test('wgpu_device_recovery: O(1) forgetReplayResource, touchReplayBindGroup tail-check fast path, LowRam profile scaling, and trim hook', () => {
  assert.deepEqual(resolveReplayLogLimitsForProfile('low-ram', null), {
    maxEntries: 131072,
    maxBytes: LOW_RAM_REPLAY_LOG_MAX_BYTES,
    maxBindGroups: LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS,
  });
  assert.deepEqual(resolveReplayLogLimitsForProfile('default', 'high'), {
    maxEntries: 262144,
    maxBytes: REPLAY_LOG_MAX_BYTES,
    maxBindGroups: REPLAY_LOG_MAX_BIND_GROUPS,
  });

  // Low-RAM processor scales both replay log and live bind-group budget automatically.
  const mock = createMockWebGpu();
  const lowRamProc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    memoryProfile: 'low-ram',
    replayLazyBindGroups: false, // eager replay-log internals under test
  });
  assert.equal(lowRamProc._replayLogMaxBindGroups, LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS);
  assert.equal(lowRamProc._replayLogMaxBytes, LOW_RAM_REPLAY_LOG_MAX_BYTES);
  assert.equal(lowRamProc.getBindGroupBudgetStats().budget, LOW_RAM_LIVE_BIND_GROUP_BUDGET);

  installRenderStatePackets(lowRamProc);
  lowRamProc.executeCommandBuffer(
    new StreamBuilder()
      .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
      .createBindGroupLayout(10, 10n)
      .createBindGroup2(301, 10, 1)
      .createBindGroup2(302, 10, 1)
      .finish()
  );

  // Tail-check fast path: touching tail ID (302) must NOT delete+reinsert into _replayBindGroupKeys!
  let deleteCalls = 0;
  let setCalls = 0;
  const origDelete = lowRamProc._replayBindGroupKeys.delete.bind(lowRamProc._replayBindGroupKeys);
  const origSet = lowRamProc._replayBindGroupKeys.set.bind(lowRamProc._replayBindGroupKeys);
  lowRamProc._replayBindGroupKeys.delete = (...args) => {
    deleteCalls += 1;
    return origDelete(...args);
  };
  lowRamProc._replayBindGroupKeys.set = (...args) => {
    setCalls += 1;
    return origSet(...args);
  };
  lowRamProc._touchReplayBindGroup(302);
  lowRamProc._touchReplayBindGroup(302);
  assert.equal(deleteCalls, 0, 'touching tail bindGroupId must take tail-check fast path');
  assert.equal(setCalls, 0);

  // Touching a non-tail ID (301) only flags its entry (second-chance LRU), never reorders the Map.
  lowRamProc._touchReplayBindGroup(301);
  lowRamProc._touchReplayBindGroup(301);
  assert.equal(deleteCalls, 0);
  assert.equal(setCalls, 0);
  assert.equal(lowRamProc._replayLog.get('bindGroup:301').touched, true);

  // Restore original Map methods before trim/forget.
  lowRamProc._replayBindGroupKeys.delete = origDelete;
  lowRamProc._replayBindGroupKeys.set = origSet;

  // O(1) forgetReplayResource removes replay entry & numeric index cleanly without 9-kind scan.
  assert.equal(lowRamProc._replayKeysById.has(302), true);
  lowRamProc.executeCommandBuffer(new StreamBuilder().destroyResource(302).finish());
  assert.equal(lowRamProc._replayKeysById.has(302), false);
  assert.equal(lowRamProc._replayLog.has('bindGroup:302'), false);
  assert.equal(lowRamProc._replayBindGroupKeys.has(302), false);

  // Trim hook reclaims remaining replay bind-group bytes cleanly.
  const trimRes = lowRamProc.trimReplayBindGroupsToBytes(0);
  assert.equal(trimRes.evictedCount, 1);
  assert.ok(trimRes.reclaimedBytes > 0);
  assert.equal(trimRes.remainingBytes, 0);
  assert.equal(trimRes.remainingCount, 0);

  // Dynamic applyPerfProfile('low') scales limits on a default processor.
  const defaultProc = new WgpuCommandProcessor(mock.device, mock.ctx);
  assert.equal(defaultProc._replayLogMaxBindGroups, REPLAY_LOG_MAX_BIND_GROUPS);
  assert.equal(defaultProc.getBindGroupBudgetStats().budget, DEFAULT_LIVE_BIND_GROUP_BUDGET);
  defaultProc.applyPerfProfile('low');
  assert.equal(defaultProc._replayLogMaxBindGroups, LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS);
  assert.equal(defaultProc._replayLogMaxBytes, LOW_RAM_REPLAY_LOG_MAX_BYTES);
  assert.equal(defaultProc.getBindGroupBudgetStats().budget, LOW_RAM_LIVE_BIND_GROUP_BUDGET);

  defaultProc.destroy();
  lowRamProc.destroy();
});

test('wgpu_resource_ops: CreateTexture2 reconciles resourceRegistry byteSize for 2D & 3D v2 textures and guards DestroyResource bindGroupDeps', () => {
  const mock = createMockWebGpu();
  const registry = new GpuResourceRegistry({ device: mock.device });
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    resourceRegistry: registry,
  });
  installRenderStatePackets(proc);

  // Create a 3D v2 texture (16x16x8, 2 mips, rgba16float = 8 B/texel).
  // Mip 0: 16*16*8*8 = 16384; Mip 1: 8*8*4*8 = 2048 -> total = 18432 bytes.
  proc.executeCommandBuffer(
    new StreamBuilder()
      .createTexture2({
        id: 500,
        width: 16,
        height: 16,
        depthOrLayers: 8,
        mipLevels: 2,
        format: 'rgba16float',
        dimension: TEXTURE_DIMENSION.DIM_3D,
      })
      .finish()
  );

  const regStats = registry.getStats();
  const procStats = proc.getStats();
  assert.equal(regStats.totalBytes, 18432, 'resourceRegistry.totalBytes must reflect CreateTexture2 3D bytes (no byteSize: 0 blind spot)');
  assert.equal(procStats.vramBytes, 18432, 'stats.vramBytes must accurately report 3D v2 texture VRAM');

  // Guard check: with _bindGroupDeps empty, DestroyResource must NOT call _invalidateBindGroupReuseFor!
  let invalidateCalls = 0;
  const origInvalidate = proc._invalidateBindGroupReuseFor.bind(proc);
  proc._invalidateBindGroupReuseFor = (...args) => {
    invalidateCalls += 1;
    return origInvalidate(...args);
  };
  assert.equal(proc._bindGroupDeps.size, 0);
  proc.executeCommandBuffer(new StreamBuilder().destroyResource(500).finish());
  assert.equal(invalidateCalls, 0, 'DestroyResource must skip template-string _invalidateBindGroupReuseFor calls when _bindGroupDeps is empty');

  proc.destroy();
});

test('wgpu_bind_group_budget.js loads cleanly via classic Web Worker importScripts twice with zero lexical collisions', () => {
  const src = readFileSync(path.join(WORKERS_DIR, 'wgpu_bind_group_budget.js'), 'utf8');
  const vmCtx = vm.createContext({ console });
  vmCtx.self = vmCtx;
  assert.doesNotThrow(() => {
    vm.runInContext(src, vmCtx, { filename: 'wgpu_bind_group_budget.js' });
    vm.runInContext(src, vmCtx, { filename: 'wgpu_bind_group_budget.js' });
  });
  assert.ok(vmCtx.PlayGta6WgpuBindGroupBudget);
  assert.equal(typeof vmCtx.PlayGta6WgpuBindGroupBudget.WgpuBindGroupBudget, 'function');
  assert.equal(vmCtx.PlayGta6WgpuBindGroupBudget.DEFAULT_LIVE_BIND_GROUP_BUDGET, 4096);
});
