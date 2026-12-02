import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const budgetMod = require('../web/workers/wgpu_bind_group_budget.js');
const bgCacheMod = require('../web/workers/bind_group_cache.js');
const regMod = require('../web/workers/resource_registry.js');
const {
  WgpuCommandProcessor,
  OPCODES,
  BUFFER_USAGE,
  TEXTURE_USAGE,
  TEXTURE_DIMENSION,
} = require('../web/workers/wgpu_worker.js');
const {
  installRenderStatePackets,
  TEXTURE_FORMAT_NAMES: V2_TEXTURE_FORMAT_NAMES,
} = require('../web/workers/render_state_packets.js');

const {
  DEFAULT_LIVE_BIND_GROUP_BUDGET,
  BALANCED_LIVE_BIND_GROUP_BUDGET,
  LOW_RAM_LIVE_BIND_GROUP_BUDGET,
  BG_DEP_KIND_BUFFER,
  BG_DEP_KIND_TEXTURE,
  BG_DEP_KIND_SAMPLER,
  BG_DEP_KIND_LAYOUT,
  BG_DEP_KIND_TEXTURE_VIEW,
  makeBgDepKey,
  resolveLiveBindGroupBudget,
  WgpuBindGroupBudget,
  createWgpuBindGroupBudget,
} = budgetMod;

const { BindGroupCache, DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES } = bgCacheMod;
const { GpuResourceRegistry, RESOURCE_KIND } = regMod;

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
    width = 32,
    height = 32,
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
    return this.packet(OPCODES.CREATE_TEXTURE2, new Uint8Array(buf));
  }

  createSampler2(id) {
    const buf = new ArrayBuffer(24);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint8(4, 0); // addressModeU = clamp-to-edge
    view.setUint8(5, 0);
    view.setUint8(6, 0);
    view.setUint8(7, 1); // magFilter = linear
    view.setUint8(8, 1); // minFilter = linear
    view.setUint8(9, 1); // mipmapFilter = linear
    view.setUint8(10, 0); // compare = none
    view.setUint8(11, 1); // maxAnisotropy = 1
    view.setFloat32(12, 0, true);
    view.setFloat32(16, 32, true);
    return this.packet(OPCODES.CREATE_SAMPLER2, new Uint8Array(buf));
  }

  createBindGroupLayout(id, entries, contentId = BigInt(id)) {
    const buf = new ArrayBuffer(24 + entries.length * 24);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, entries.length, true);
    view.setUint32(8, 0, true);
    view.setBigUint64(16, contentId, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const o = 24 + i * 24;
      view.setUint32(o, e.binding, true);
      view.setUint32(o + 4, e.visibility ?? 0x3, true);
      view.setUint8(o + 8, e.type); // 0=buffer, 1=sampler, 2=texture, 3=storageTexture
      view.setUint8(o + 9, e.subtype ?? 0);
      view.setUint8(o + 10, e.dimension ?? 0);
      view.setUint8(o + 11, e.flags ?? 0);
      view.setBigUint64(o + 16, BigInt(e.minBindingSize ?? 0), true);
    }
    return this.packet(OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(buf));
  }

  createBindGroup2(id, layoutId, entries) {
    const buf = new ArrayBuffer(16 + entries.length * 48);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, layoutId, true);
    view.setUint32(8, entries.length, true);
    view.setUint32(12, 0, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const o = 16 + i * 48;
      view.setUint32(o, e.binding, true);
      view.setUint32(o + 4, e.type, true); // 0=buffer, 1=textureView, 2=sampler
      view.setUint32(o + 8, e.resourceId, true);
      view.setUint32(o + 12, 0, true);
      view.setBigUint64(o + 16, BigInt(e.offset ?? 0), true);
      view.setBigUint64(o + 24, BigInt(e.size ?? 0), true);
    }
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

  destroyResource(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id, true);
    return this.packet(OPCODES.DESTROY_RESOURCE, new Uint8Array(buf));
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
  let createBindGroupCalls = 0;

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
          return {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            texture: tex,
            destroyed: false,
            viewDesc,
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc, destroyed: false };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc, destroyed: false };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      createBindGroupCalls += 1;
      return { kind: 'GPUBindGroup', handle: nextHandle++, desc, destroyed: false };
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

  return {
    device,
    ctx,
    getCreateBindGroupCalls: () => createBindGroupCalls,
  };
}

test('#2419/#663 Tight default live bind-group budgets stay <= 4096 (default) and <= 2048 (low-ram)', () => {
  assert.ok(DEFAULT_LIVE_BIND_GROUP_BUDGET <= 4096);
  assert.ok(BALANCED_LIVE_BIND_GROUP_BUDGET <= DEFAULT_LIVE_BIND_GROUP_BUDGET);
  assert.ok(LOW_RAM_LIVE_BIND_GROUP_BUDGET <= 2048);
  assert.ok(DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES <= 2048);

  assert.equal(resolveLiveBindGroupBudget({}), DEFAULT_LIVE_BIND_GROUP_BUDGET);
  assert.equal(resolveLiveBindGroupBudget({ perfProfileName: 'balanced' }), BALANCED_LIVE_BIND_GROUP_BUDGET);
  assert.equal(resolveLiveBindGroupBudget({ memoryProfile: 'low-ram' }), LOW_RAM_LIVE_BIND_GROUP_BUDGET);
  assert.equal(resolveLiveBindGroupBudget({ memoryProfile: '16gb' }), LOW_RAM_LIVE_BIND_GROUP_BUDGET);
  assert.equal(resolveLiveBindGroupBudget({ lowRam: true }), LOW_RAM_LIVE_BIND_GROUP_BUDGET);
});

test('#2419/#663 Immediate reverse-dependency pruning removes live bind groups when buffer, texture, view, sampler, or layout is destroyed or recreated', () => {
  for (const enableResourceReplay of [true, false]) {
    const mock = createMockWebGpu();
    const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
      enableResourceReplay,
    });
    const rs = installRenderStatePackets(proc);

    // Layout 10: binding 0 = uniform buffer, binding 1 = 2D float texture, binding 2 = sampler.
    const setup = new StreamBuilder()
      .beginFrame()
      .createBuffer(100, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
      .createTexture2({ id: 200, width: 32, height: 32 })
      .createSampler2(300)
      .createBindGroupLayout(10, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 2, subtype: 0, dimension: 2 },
        { binding: 2, type: 1, subtype: 0 },
      ])
      // Create 4 bind groups sharing buffer 100 / texture 200 / sampler 300.
      .createBindGroup2(1001, 10, [
        { binding: 0, type: 0, resourceId: 100, size: 256 },
        { binding: 1, type: 1, resourceId: 200 },
        { binding: 2, type: 2, resourceId: 300 },
      ])
      .createBindGroup2(1002, 10, [
        { binding: 0, type: 0, resourceId: 100, size: 256 },
        { binding: 1, type: 1, resourceId: 200 },
        { binding: 2, type: 2, resourceId: 300 },
      ])
      .present()
      .finish();
    proc.executeCommandBuffer(setup);

    assert.equal(proc.bindGroups.size, 2);
    assert.equal(rs.bindGroupDescriptors.size, 2);
    assert.equal(proc.getBindGroupBudgetStats().live, 2);

    // 1. Destroying texture 200 IMMEDIATELY prunes both dependent bind groups from processor.bindGroups!
    proc.executeCommandBuffer(new StreamBuilder().destroyResource(200).finish());
    assert.equal(proc.bindGroups.size, 0, `replay=${enableResourceReplay}: dead BGs must be pruned immediately on texture destroy`);
    assert.equal(rs.bindGroupDescriptors.size, 0, `replay=${enableResourceReplay}: dead descriptors must not retain destroyed texture`);
    assert.equal(proc.getBindGroupBudgetStats().live, 0);
    assert.ok(proc.getBindGroupBudgetStats().pruned >= 2);

    // 2. Re-materializing texture 200 and rebinding BG 1001 transparently rebuilds with zero errors!
    proc.executeCommandBuffer(
      new StreamBuilder()
        .beginFrame()
        .createTexture2({ id: 200, width: 64, height: 64 })
        .setBindGroup2(0, 1001)
        .present()
        .finish()
    );
    assert.equal(proc.bindGroups.size, 1);
    assert.equal(proc.bindGroups.has(1001), true);
    assert.equal(rs.telemetry.unknownBindGroupErrors, 0);
    assert.equal(proc.getValidationErrors().length, 0);

    // 3. Recreating buffer 100 (overwrite WITHOUT DestroyResource!) immediately prunes BG 1001!
    proc.executeCommandBuffer(
      new StreamBuilder()
        .createBuffer(100, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 512)
        .finish()
    );
    assert.equal(proc.bindGroups.size, 0, `replay=${enableResourceReplay}: buffer overwrite must immediately prune dependent BG`);

    // 4. Rebind BG 1001 -> rebuilds cleanly against new 512B buffer; then recreate sampler 300 -> prunes again!
    proc.executeCommandBuffer(
      new StreamBuilder()
        .beginFrame()
        .setBindGroup2(0, 1001)
        .present()
        .finish()
    );
    assert.equal(proc.bindGroups.size, 1);
    proc.executeCommandBuffer(new StreamBuilder().createSampler2(300).finish());
    assert.equal(proc.bindGroups.size, 0, `replay=${enableResourceReplay}: sampler overwrite must immediately prune dependent BG`);

    // 5. Rebind BG 1001, then destroy layout 10 -> prunes BG 1001 permanently (layout is gone).
    proc.executeCommandBuffer(
      new StreamBuilder()
        .beginFrame()
        .setBindGroup2(0, 1001)
        .present()
        .finish()
    );
    assert.equal(proc.bindGroups.size, 1);
    proc.executeCommandBuffer(new StreamBuilder().destroyResource(10).finish());
    assert.equal(proc.bindGroups.size, 0, `replay=${enableResourceReplay}: layout destroy must immediately prune dependent BG`);

    proc.destroy();
  }
});

test('#2419/#663 Sustained 12,000+ bind-group churn stays strictly within bounded LRU cap while preserving > 98% hot hit rate', () => {
  const mock = createMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    memoryProfile: 'low-ram', // 2048 budget
  });
  const rs = installRenderStatePackets(proc);

  const HOT_COUNT = 256;
  const CHURN_FRAMES = 60;
  const NEW_PER_FRAME = 200; // 12,000 transient bind groups over 60 frames!

  // Seed shared layout + hot buffers + hot bind groups (IDs 1..256).
  const init = new StreamBuilder()
    .beginFrame()
    .createBindGroupLayout(10, [{ binding: 0, type: 0, subtype: 0, minBindingSize: 64 }]);
  for (let i = 1; i <= HOT_COUNT; i += 1) {
    init.createBuffer(i, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256);
    init.createBindGroup2(i, 10, [{ binding: 0, type: 0, resourceId: i, size: 256 }]);
  }
  init.present();
  proc.executeCommandBuffer(init.finish());

  const hotRecreatedBefore = proc.getBindGroupBudgetStats().recreated;
  let totalHotBinds = 0;
  let nextTransientBgId = 10000;
  let maxObservedLiveAfterEvict = 0;

  for (let f = 1; f <= CHURN_FRAMES; f += 1) {
    const sb = new StreamBuilder().beginFrame();
    // Create 200 new transient bind groups on this frame (12,000 total across 60 frames).
    for (let j = 0; j < NEW_PER_FRAME; j += 1) {
      const bgId = nextTransientBgId++;
      const bufId = (j % HOT_COUNT) + 1;
      sb.createBindGroup2(bgId, 10, [{ binding: 0, type: 0, resourceId: bufId, size: 256 }]);
    }
    // Bind all 256 hot bind groups on every frame.
    for (let i = 1; i <= HOT_COUNT; i += 1) {
      sb.setBindGroup2(0, i);
      totalHotBinds += 1;
    }
    sb.present();
    proc.executeCommandBuffer(sb.finish());

    // After minIdleFrames (2 frames) warm-up, live bind groups stay tightly bounded near budget (2048 + 2 frames * 200).
    if (f >= 4) {
      const liveNow = proc.bindGroups.size;
      if (liveNow > maxObservedLiveAfterEvict) {
        maxObservedLiveAfterEvict = liveNow;
      }
      assert.ok(
        liveNow <= LOW_RAM_LIVE_BIND_GROUP_BUDGET + NEW_PER_FRAME * 3,
        `frame ${f}: liveBindGroups (${liveNow}) exceeded bounded budget envelope`
      );
    }
  }

  // Advance 3 idle frames touching only the hot set -> all transient BGs aged > 2 frames evict cleanly down to budget!
  for (let f = 0; f < 3; f += 1) {
    const sb = new StreamBuilder().beginFrame();
    for (let i = 1; i <= HOT_COUNT; i += 1) {
      sb.setBindGroup2(0, i);
      totalHotBinds += 1;
    }
    sb.present();
    proc.executeCommandBuffer(sb.finish());
  }

  const stats = proc.getBindGroupBudgetStats();
  assert.ok(
    proc.bindGroups.size <= LOW_RAM_LIVE_BIND_GROUP_BUDGET,
    `final liveBindGroups (${proc.bindGroups.size}) must be <= ${LOW_RAM_LIVE_BIND_GROUP_BUDGET}`
  );
  assert.ok(stats.evicted >= 9000, `expected >= 9000 transient evictions, got ${stats.evicted}`);

  const hotRecreated = stats.recreated - hotRecreatedBefore;
  const hitRate = (totalHotBinds - hotRecreated) / totalHotBinds;
  assert.ok(hitRate > 0.98, `hot bind-group hit rate (${(hitRate * 100).toFixed(2)}%) must exceed 98%`);
  assert.equal(rs.telemetry.unknownBindGroupErrors, 0);
  assert.equal(proc.getValidationErrors().length, 0);

  // Even after 12,000+ churn, memory pressure critical trim stays lossless for hot set!
  proc.applyMemoryPressure('critical');
  assert.ok(proc.bindGroups.size <= 512 + HOT_COUNT);
  for (let i = 1; i <= HOT_COUNT; i += 1) {
    assert.equal(proc.bindGroups.has(i), true, `hot BG ${i} must survive critical trim`);
  }

  proc.destroy();
});

test('#2419/#663 WgpuBindGroupBudget direct API: numeric reverse deps, multi-dep cleanup, and zero-alloc hot touch()', () => {
  const prunedEvents = [];
  const budget = createWgpuBindGroupBudget({
    maxLiveBindGroups: 128,
    minIdleFrames: 2,
    onPrune: (bgId, layoutId, resId, depKind) => {
      prunedEvents.push({ bgId, layoutId, resId, depKind });
    },
  });

  budget.recordCreate(1, 10, 0);
  budget.recordCreate(2, 10, 0);
  budget.recordCreate(3, 20, 0);
  budget.recordDependencies(1, [
    makeBgDepKey(BG_DEP_KIND_LAYOUT, 10),
    makeBgDepKey(BG_DEP_KIND_BUFFER, 50),
    makeBgDepKey(BG_DEP_KIND_TEXTURE, 60),
  ]);
  budget.recordDependencies(2, [
    makeBgDepKey(BG_DEP_KIND_LAYOUT, 10),
    makeBgDepKey(BG_DEP_KIND_TEXTURE_VIEW, 60),
    makeBgDepKey(BG_DEP_KIND_SAMPLER, 70),
  ]);
  budget.recordDependencies(3, makeBgDepKey(BG_DEP_KIND_BUFFER, 50));

  assert.equal(budget.live, 3);
  assert.ok(budget.trackedDependencyCount > 0);

  // Pruning texture 60 must immediately prune BOTH BG 1 (TEXTURE 60) and BG 2 (TEXTURE_VIEW 60)!
  const prunedTex = budget.pruneByResource(60, BG_DEP_KIND_TEXTURE);
  assert.equal(prunedTex, 2);
  assert.equal(budget.live, 1);
  assert.equal(budget.pruned, 2);
  assert.deepEqual(
    prunedEvents.map((e) => e.bgId).sort((a, b) => a - b),
    [1, 2]
  );

  // Destroying buffer 50 via recordDestroy(50) immediately prunes remaining BG 3!
  budget.recordDestroy(50);
  assert.equal(budget.live, 0);
  assert.equal(budget.pruned, 3);
  assert.equal(budget.trackedDependencyCount, 0, 'all reverse dependency edges must be cleaned up');

  // Verify zero JSON.stringify / Object.keys / Object.entries on hot touch() path!
  budget.recordCreate(42, 10, 1);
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
    for (let i = 0; i < 1000; i += 1) {
      assert.equal(budget.touch(42, 1), true);
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }
  assert.equal(forbiddenCalls, 0, 'WgpuBindGroupBudget.touch() must perform zero JSON.stringify/Object.keys/Object.entries');

  budget.destroy();
});

test('#2419/#663 BindGroupCache: immediate pruning on destroyed resources, deleteByBindGroup, pruneDestroyed, setMaxEntries, and zero-alloc hit path', () => {
  const mock = createMockWebGpu();
  const cache = new BindGroupCache({ device: mock.device, maxEntries: 256 });
  const layout = mock.device.createBindGroupLayout({ entries: [] });
  const buf = mock.device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const tex = mock.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEXTURE_USAGE.TEXTURE_BINDING,
  });
  const view = tex.createView();
  const smp = mock.device.createSampler({});

  const entries = [
    { binding: 0, resource: { buffer: buf, offset: 0, size: 256 } },
    { binding: 1, resource: view },
    { binding: 2, resource: smp },
  ];
  const bg = cache.getOrCreate(layout, entries);
  assert.ok(bg);
  assert.equal(cache.size, 1);
  assert.equal(cache.isBindGroupValid(bg), true);

  // Zero-alloc steady-state hit check (no JSON.stringify, Object.keys, Object.entries).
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
    for (let i = 0; i < 1000; i += 1) {
      const hit = cache.getOrCreate(layout, entries);
      assert.equal(hit, bg);
      assert.equal(cache.lastLookupHit, true);
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }
  assert.equal(forbiddenCalls, 0, 'BindGroupCache steady-state hit must not allocate via JSON.stringify/Object.keys/Object.entries');

  // Marking buffer destroyed rejects lookup immediately, and invalidateResource(buf) eagerly evicts & releases refs!
  buf.destroy();
  assert.equal(cache.getOrCreate(layout, entries), null);
  assert.equal(cache.isBindGroupValid(bg), false);
  assert.equal(cache.invalidateResource(buf), 1);
  assert.equal(cache.size, 0, 'invalidateResource(buf) must eagerly evict cached bind group');

  // pruneDestroyed() sweeps externally destroyed textures/views cleanly.
  const buf2 = mock.device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const bg2 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf2 } }, { binding: 1, resource: view }]);
  assert.ok(bg2);
  assert.equal(cache.size, 1);
  tex.destroy();
  assert.equal(cache.pruneDestroyed(), 1);
  assert.equal(cache.size, 0);
  assert.equal(cache.isBindGroupValid(bg2), false);

  // deleteByBindGroup() removes a specific bind group in O(1).
  const bg3 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf2 } }]);
  assert.equal(cache.size, 1);
  assert.equal(cache.deleteByBindGroup(bg3), true);
  assert.equal(cache.size, 0);
  assert.equal(cache.deleteByBindGroup(bg3), false);

  // Sustained 10,000+ churn stays strictly bounded + setMaxEntries tightens dynamically.
  for (let i = 0; i < 10000; i += 1) {
    const b = mock.device.createBuffer({ size: 64, usage: BUFFER_USAGE.UNIFORM });
    cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b } }]);
  }
  assert.equal(cache.size, 256, 'BindGroupCache must stay strictly bounded under 10,000+ churn');
  const evictedOnTighten = cache.setMaxEntries(64);
  assert.equal(evictedOnTighten, 192);
  assert.equal(cache.size, 64);

  cache.destroy();
});

test('#2419/#663 GpuResourceRegistry: numeric reverse bind-group pruning and BindGroupCache auto-invalidation on destroy/retire/recreate', () => {
  const mock = createMockWebGpu();
  const cache = new BindGroupCache({ device: mock.device, maxEntries: 64 });
  const events = [];
  const registry = new GpuResourceRegistry({
    device: mock.device,
    bindGroupCache: cache,
    onResourceInvalidated: (kind, handle, _res, reason) => {
      events.push({ kind, handle, reason });
    },
  });

  const layout = mock.device.createBindGroupLayout({ entries: [] });
  const buf1 = mock.device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const tex1 = mock.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEXTURE_USAGE.TEXTURE_BINDING,
  });
  const smp1 = mock.device.createSampler({});

  registry.register(RESOURCE_KIND.BUFFER, 10, buf1, { byteSize: 256 });
  registry.register(RESOURCE_KIND.TEXTURE, 20, tex1, { byteSize: 1024 });
  const cachedView = registry.getTextureView(20);
  registry.register(RESOURCE_KIND.SAMPLER, 30, smp1);

  const bgBuf = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf1 } }]);
  const bgTex = cache.getOrCreate(layout, [{ binding: 0, resource: cachedView }]);
  const bgSmp = cache.getOrCreate(layout, [{ binding: 0, resource: smp1 }]);
  assert.equal(cache.size, 3);

  registry.register(RESOURCE_KIND.BIND_GROUP, 100, bgBuf, {
    dependencies: [{ kind: RESOURCE_KIND.BUFFER, handle: 10 }],
  });
  registry.register(RESOURCE_KIND.BIND_GROUP, 101, bgTex, {
    dependencies: [{ kind: RESOURCE_KIND.TEXTURE, handle: 20 }],
  });
  registry.register(RESOURCE_KIND.BIND_GROUP, 102, bgSmp, {
    dependencies: [{ kind: RESOURCE_KIND.SAMPLER, handle: 30 }],
  });
  assert.equal(registry.getStats().countsByKind.bindGroup, 3);

  // Overwriting buffer 10 with a fresh buffer immediately prunes BG 100 & invalidates bgBuf in BindGroupCache!
  const buf2 = mock.device.createBuffer({ size: 512, usage: BUFFER_USAGE.UNIFORM });
  registry.register(RESOURCE_KIND.BUFFER, 10, buf2, { byteSize: 512 });
  assert.equal(registry.has(RESOURCE_KIND.BIND_GROUP, 100), false);
  assert.equal(cache.isBindGroupValid(bgBuf), false);
  assert.equal(cache.size, 2);

  // Destroying texture 20 immediately prunes BG 101 & invalidates cachedView in BindGroupCache!
  registry.destroy(RESOURCE_KIND.TEXTURE, 20);
  assert.equal(registry.has(RESOURCE_KIND.BIND_GROUP, 101), false);
  assert.equal(cache.isBindGroupValid(bgTex), false);
  assert.equal(cache.size, 1);

  // Retiring sampler 30 immediately prunes BG 102 & invalidates bgSmp in BindGroupCache!
  registry.retire(RESOURCE_KIND.SAMPLER, 30);
  assert.equal(registry.has(RESOURCE_KIND.BIND_GROUP, 102), false);
  assert.equal(cache.isBindGroupValid(bgSmp), false);
  assert.equal(cache.size, 0);
  assert.equal(registry.getStats().prunedBindGroups, 3);
  assert.ok(events.some((e) => e.kind === 'buffer' && e.handle === 10 && e.reason === 'retire'));
  assert.ok(events.some((e) => e.kind === 'texture' && e.handle === 20 && e.reason === 'destroy'));
  assert.ok(events.some((e) => e.kind === 'sampler' && e.handle === 30 && e.reason === 'retire'));

  // Re-creating texture 20 emits 'recreate' so listeners can prune dummy-backed bind groups.
  const tex2 = mock.device.createTexture({
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEXTURE_USAGE.TEXTURE_BINDING,
  });
  registry.register(RESOURCE_KIND.TEXTURE, 20, tex2, { byteSize: 4096 });
  assert.ok(events.some((e) => e.kind === 'texture' && e.handle === 20 && e.reason === 'recreate'));

  registry.destroyAll();
  assert.equal(cache.size, 0);
});

test('#2419/#663 Classic Web Worker importScripts + Node CommonJS dual compatibility for all 3 modules', () => {
  const specs = [
    ['wgpu_bind_group_budget.js', 'PlayGta6WgpuBindGroupBudget', 'WgpuBindGroupBudget'],
    ['bind_group_cache.js', 'PlayGta6BindGroupCache', 'BindGroupCache'],
    ['resource_registry.js', 'PlayGta6ResourceRegistry', 'GpuResourceRegistry'],
  ];

  for (const [file, globalName, ctorName] of specs) {
    const src = readFileSync(path.join(WORKERS_DIR, file), 'utf8');
    const vmCtx = vm.createContext({
      console,
      Int32Array,
      Uint8Array,
      Float64Array,
      DataView,
      ArrayBuffer,
      Map,
      Set,
      WeakMap,
      WeakSet,
      Promise,
    });
    vmCtx.self = vmCtx;
    vmCtx.globalThis = vmCtx;

    assert.doesNotThrow(() => {
      vm.runInContext(src, vmCtx, { filename: file });
      vm.runInContext(src, vmCtx, { filename: file });
    }, `${file} must load cleanly twice via classic Web Worker importScripts`);

    const exported = vmCtx[globalName];
    assert.ok(exported && typeof exported === 'object', `${file} must expose globalThis.${globalName}`);
    assert.equal(typeof exported[ctorName], 'function', `${file} must expose ${ctorName}`);
    assert.equal(Object.isFrozen(exported), true, `globalThis.${globalName} must be frozen`);
  }
});
