import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const bindGroupCacheMod = require('../web/workers/bind_group_cache.js');
const drawExecutorMod = require('../web/workers/draw_executor.js');

const BIND_GROUP_CACHE_PATH = fileURLToPath(
  new URL('../web/workers/bind_group_cache.js', import.meta.url)
);
const DRAW_EXECUTOR_PATH = fileURLToPath(
  new URL('../web/workers/draw_executor.js', import.meta.url)
);

const {
  BindGroupCache,
  createBindGroupCache,
  DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES,
} = bindGroupCacheMod;
const { DrawExecutor } = drawExecutorMod;

const BUFFER_USAGE = Object.freeze({
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
});

function createMockWebGpu(deviceId = 1) {
  let nextHandle = deviceId * 10000 + 1;
  const calls = {
    createBindGroup: [],
    pass: [],
  };

  const device = {
    deviceId,
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        deviceId,
        handle: nextHandle++,
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          buf.destroyed = true;
        },
      };
      return buf;
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        deviceId,
        handle: nextHandle++,
        label: desc.label || '',
        desc,
        destroyed: false,
        createView(viewDesc) {
          const view = {
            kind: 'GPUTextureView',
            deviceId,
            handle: nextHandle++,
            texture: tex,
            viewDesc,
            destroyed: false,
          };
          return view;
        },
        destroy() {
          tex.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc) {
      return {
        kind: 'GPUSampler',
        deviceId,
        handle: nextHandle++,
        desc: desc || {},
        destroyed: false,
      };
    },
    createExternalTexture(desc) {
      return {
        kind: 'GPUExternalTexture',
        deviceId,
        handle: nextHandle++,
        desc: desc || {},
        destroyed: false,
      };
    },
    createBindGroupLayout(desc) {
      return {
        kind: 'GPUBindGroupLayout',
        deviceId,
        handle: nextHandle++,
        desc: desc || {},
      };
    },
    createRenderPipeline(desc = {}) {
      let layoutCalls = 0;
      const pipe = {
        kind: 'GPURenderPipeline',
        deviceId,
        handle: nextHandle++,
        label: desc.label || '',
        desc,
        get layoutLookups() {
          return layoutCalls;
        },
        getBindGroupLayout(index) {
          layoutCalls += 1;
          return { kind: 'GPUBindGroupLayout', deviceId, pipelineHandle: pipe.handle, index };
        },
      };
      return pipe;
    },
    createComputePipeline(desc = {}) {
      let layoutCalls = 0;
      const pipe = {
        kind: 'GPUComputePipeline',
        deviceId,
        handle: nextHandle++,
        label: desc.label || '',
        desc,
        get layoutLookups() {
          return layoutCalls;
        },
        getBindGroupLayout(index) {
          layoutCalls += 1;
          return { kind: 'GPUBindGroupLayout', deviceId, pipelineHandle: pipe.handle, index };
        },
      };
      return pipe;
    },
    createBindGroup(desc) {
      const bg = {
        kind: 'GPUBindGroup',
        deviceId,
        handle: nextHandle++,
        label: desc.label || '',
        desc,
        destroyed: false,
      };
      calls.createBindGroup.push({ desc, result: bg });
      return bg;
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
    },
  };

  function createPass() {
    const ops = [];
    const pass = {
      ops,
      setPipeline(pipeline) {
        const rec = { op: 'setPipeline', pipeline };
        ops.push(rec);
        calls.pass.push(rec);
      },
      setBindGroup(groupIndex, bindGroup, dynamicOffsets, dynStart, dynLen) {
        let offsetsCopy = null;
        if (dynamicOffsets !== undefined && dynamicOffsets !== null) {
          if (typeof dynStart === 'number' && typeof dynLen === 'number') {
            offsetsCopy = Array.from(dynamicOffsets.subarray(dynStart, dynStart + dynLen));
          } else {
            offsetsCopy = Array.from(dynamicOffsets);
          }
        }
        const rec = { op: 'setBindGroup', groupIndex, bindGroup, dynamicOffsets: offsetsCopy };
        ops.push(rec);
        calls.pass.push(rec);
      },
      setVertexBuffer(slot, buffer, offset, size) {
        const rec = { op: 'setVertexBuffer', slot, buffer, offset, size };
        ops.push(rec);
        calls.pass.push(rec);
      },
      setIndexBuffer(buffer, indexFormat, offset, size) {
        const rec = { op: 'setIndexBuffer', buffer, indexFormat, offset, size };
        ops.push(rec);
        calls.pass.push(rec);
      },
      setViewport(x, y, width, height, minDepth, maxDepth) {
        const rec = { op: 'setViewport', x, y, width, height, minDepth, maxDepth };
        ops.push(rec);
        calls.pass.push(rec);
      },
      setScissorRect(x, y, width, height) {
        const rec = { op: 'setScissorRect', x, y, width, height };
        ops.push(rec);
        calls.pass.push(rec);
      },
      setBlendConstant(color) {
        const rec = { op: 'setBlendConstant', color: { ...color } };
        ops.push(rec);
        calls.pass.push(rec);
      },
      setStencilReference(reference) {
        const rec = { op: 'setStencilReference', reference };
        ops.push(rec);
        calls.pass.push(rec);
      },
      draw(vertexCount, instanceCount, firstVertex, firstInstance) {
        const rec = { op: 'draw', vertexCount, instanceCount, firstVertex, firstInstance };
        ops.push(rec);
        calls.pass.push(rec);
      },
      drawIndexed(indexCount, instanceCount, firstIndex, baseVertex, firstInstance) {
        const rec = {
          op: 'drawIndexed',
          indexCount,
          instanceCount,
          firstIndex,
          baseVertex,
          firstInstance,
        };
        ops.push(rec);
        calls.pass.push(rec);
      },
      dispatchWorkgroups(x, y, z) {
        const rec = { op: 'dispatchWorkgroups', x, y, z };
        ops.push(rec);
        calls.pass.push(rec);
      },
    };
    return pass;
  }

  return { device, pass: createPass(), createPass, calls };
}

// =============================================================================
// 1. BindGroupCache UMD / Classic Worker importScripts / Core Behavior
// =============================================================================

test('#2279 BindGroupCache UMD exports work in Node CommonJS and classic Web Worker importScripts with zero global leaks', () => {
  assert.equal(globalThis.PlayGta6BindGroupCache, bindGroupCacheMod);
  assert.equal(typeof BindGroupCache, 'function');
  assert.equal(typeof createBindGroupCache, 'function');
  assert.equal(DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES, 2048);

  const bgCacheSrc = readFileSync(BIND_GROUP_CACHE_PATH, 'utf8');
  const drawExecSrc = readFileSync(DRAW_EXECUTOR_PATH, 'utf8');
  const imported = [];
  const sandbox = { console, performance };
  const vmCtx = vm.createContext(sandbox);
  vmCtx.self = vmCtx;
  vmCtx.globalThis = vmCtx;
  vmCtx.importScripts = (scriptPath) => {
    imported.push(scriptPath);
    if (scriptPath === './bind_group_cache.js') {
      vm.runInContext(bgCacheSrc, vmCtx, { filename: BIND_GROUP_CACHE_PATH });
    }
  };

  // Double-loading both modules must not leak top-level bindings or throw.
  assert.doesNotThrow(() => {
    vm.runInContext(bgCacheSrc, vmCtx, { filename: BIND_GROUP_CACHE_PATH });
    vm.runInContext(bgCacheSrc, vmCtx, { filename: BIND_GROUP_CACHE_PATH });
    vm.runInContext(drawExecSrc, vmCtx, { filename: DRAW_EXECUTOR_PATH });
    vm.runInContext(drawExecSrc, vmCtx, { filename: DRAW_EXECUTOR_PATH });
  });

  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES = 1;
      const MAX_FAST_BIND_GROUP_ENTRIES = 1;
      class BindGroupCache {}
      function createBindGroupCache() {}
      `,
      vmCtx
    );
  });

  // Also test auto-loading ./bind_group_cache.js via importScripts when DrawExecutor loads first.
  const sandbox2 = { console, performance };
  const vmCtx2 = vm.createContext(sandbox2);
  vmCtx2.self = vmCtx2;
  vmCtx2.globalThis = vmCtx2;
  const imported2 = [];
  vmCtx2.importScripts = (scriptPath) => {
    imported2.push(scriptPath);
    if (scriptPath === './bind_group_cache.js') {
      vm.runInContext(bgCacheSrc, vmCtx2, { filename: BIND_GROUP_CACHE_PATH });
    }
  };
  vm.runInContext(drawExecSrc, vmCtx2, { filename: DRAW_EXECUTOR_PATH });
  const { device } = createMockWebGpu();
  const execInWorker = new vmCtx2.PlayGta6DrawExecutor.DrawExecutor({ device });
  assert.ok(imported2.includes('./bind_group_cache.js'));
  assert.ok(execInWorker.getBindGroupCache());
  assert.equal(execInWorker.getBindGroupCache().maxEntries, 2048);
});

test('#2279 BindGroupCache hit/miss, zero JSON.stringify / Object.keys, canonical ordering, and resource types', () => {
  const { device, calls } = createMockWebGpu();
  const cache = createBindGroupCache({ device, maxEntries: 16 });
  assert.equal(cache.maxEntries, 16);
  assert.equal(cache.size, 0);

  const layout = device.createBindGroupLayout();
  const buf = device.createBuffer({ size: 1024, usage: BUFFER_USAGE.UNIFORM });
  const tex = device.createTexture({
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const view = tex.createView();
  const sampler = device.createSampler({ magFilter: 'linear' });
  const extTex = device.createExternalTexture({ source: 'video' });

  // Guard JSON.stringify and Object.keys during steady-state cache operations.
  const origStringify = JSON.stringify;
  const origObjectKeys = Object.keys;
  let forbiddenCalls = 0;
  JSON.stringify = () => {
    forbiddenCalls += 1;
    throw new Error('JSON.stringify must never be called by BindGroupCache');
  };
  Object.keys = () => {
    forbiddenCalls += 1;
    throw new Error('Object.keys must never be called by BindGroupCache');
  };

  try {
    // 1. Out-of-order entries produce the exact same cached GPUBindGroup.
    const bg1 = cache.getOrCreate(layout, [
      { binding: 3, resource: extTex },
      { binding: 1, resource: view },
      { binding: 0, resource: { buffer: buf, offset: 0, size: 256 } },
      { binding: 2, resource: sampler },
    ]);
    assert.ok(bg1);
    assert.equal(cache.lastLookupHit, false);

    for (let i = 0; i < 50; i += 1) {
      const hit = cache.getOrCreate(layout, [
        { binding: 0, resource: { buffer: buf, offset: 0, size: 256 } },
        { binding: 1, resource: view },
        { binding: 2, resource: sampler },
        { binding: 3, resource: extTex },
      ]);
      assert.equal(hit, bg1);
      assert.equal(cache.lastLookupHit, true);
    }

    // 2. Omitted buffer offset equals explicit offset: 0.
    const bgDefaultOff = cache.getOrCreate(layout, [
      { binding: 0, resource: { buffer: buf, size: 256 } },
      { binding: 1, resource: view },
      { binding: 2, resource: sampler },
      { binding: 3, resource: extTex },
    ]);
    assert.equal(bgDefaultOff, bg1);

    // 3. Explicit device overload works identically.
    const bgExplicitDev = cache.getOrCreate(device, layout, [
      { binding: 0, resource: { buffer: buf, offset: 0, size: 256 } },
      { binding: 1, resource: view },
      { binding: 2, resource: sampler },
      { binding: 3, resource: extTex },
    ]);
    assert.equal(bgExplicitDev, bg1);

    // 4. Different buffer offset or size produces distinct bind groups.
    const bgOff256 = cache.getOrCreate(layout, [
      { binding: 0, resource: { buffer: buf, offset: 256, size: 256 } },
      { binding: 1, resource: view },
      { binding: 2, resource: sampler },
      { binding: 3, resource: extTex },
    ]);
    const bgSize512 = cache.getOrCreate(layout, [
      { binding: 0, resource: { buffer: buf, offset: 0, size: 512 } },
      { binding: 1, resource: view },
      { binding: 2, resource: sampler },
      { binding: 3, resource: extTex },
    ]);
    const bgUnsized = cache.getOrCreate(layout, [
      { binding: 0, resource: { buffer: buf, offset: 0 } },
      { binding: 1, resource: view },
      { binding: 2, resource: sampler },
      { binding: 3, resource: extTex },
    ]);
    assert.notEqual(bgOff256, bg1);
    assert.notEqual(bgSize512, bg1);
    assert.notEqual(bgUnsized, bg1);
    assert.notEqual(bgOff256, bgSize512);
    assert.notEqual(bgSize512, bgUnsized);
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origObjectKeys;
  }

  assert.equal(forbiddenCalls, 0);
  assert.equal(calls.createBindGroup.length, 4);

  const stats = cache.getStats();
  assert.deepEqual(stats, {
    hits: 52,
    misses: 4,
    creates: 4,
    evictions: 0,
    invalidations: 0,
    staleRejects: 0,
    size: 4,
    maxEntries: 16,
  });

  // resetStats zeroes telemetry without discarding cached entries.
  cache.resetStats();
  assert.deepEqual(cache.getStats(), {
    hits: 0,
    misses: 0,
    creates: 0,
    evictions: 0,
    invalidations: 0,
    staleRejects: 0,
    size: 4,
    maxEntries: 16,
  });
});

test('#2279 BindGroupCache bounded LRU eviction, generation invalidation (eager + lazy), destroyed rejection, and clear()', () => {
  const { device, calls } = createMockWebGpu();
  const cache = new BindGroupCache({ device, maxEntries: 3 });

  assert.throws(() => new BindGroupCache({ maxEntries: 0 }), RangeError);
  assert.throws(() => new BindGroupCache({ maxEntries: -5 }), RangeError);
  assert.throws(() => new BindGroupCache({ maxEntries: 1.5 }), RangeError);

  const layout = device.createBindGroupLayout();
  const b0 = device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const b1 = device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const b2 = device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const b3 = device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });

  // Fill to maxEntries = 3: LRU order [b2 (MRU), b1, b0 (LRU)]
  const g0 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0, offset: 0, size: 256 } }]);
  const g1 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b1, offset: 0, size: 256 } }]);
  const g2 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b2, offset: 0, size: 256 } }]);

  // Touch g0 -> LRU order becomes [b0 (MRU), b2, b1 (LRU)]
  assert.equal(
    cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0, offset: 0, size: 256 } }]),
    g0
  );

  // Insert b3 -> must evict b1 (true LRU), keeping b0 and b2 hot.
  const g3 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b3, offset: 0, size: 256 } }]);
  assert.ok(g3);
  assert.equal(cache.size, 3);
  assert.equal(cache.getStats().evictions, 1);
  assert.equal(
    cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0, offset: 0, size: 256 } }]),
    g0
  );
  assert.equal(
    cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b2, offset: 0, size: 256 } }]),
    g2
  );

  // Eager generation-stamped invalidation on b0: bumps generation, prunes cached entry, marks old BG invalid.
  const genBefore = cache.getResourceGeneration(b0);
  const evicted = cache.invalidateResource(b0);
  assert.equal(evicted, 1);
  assert.equal(cache.getResourceGeneration(b0), genBefore + 1);
  assert.equal(cache.isBindGroupValid(g0), false);
  assert.equal(cache.size, 2);

  // Re-querying b0 creates a brand new bind group (never returns stale g0).
  const g0Fresh = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0, offset: 0, size: 256 } }]);
  assert.ok(g0Fresh);
  assert.notEqual(g0Fresh, g0);
  assert.equal(cache.isBindGroupValid(g0Fresh), true);

  // Lazy generation-stamped invalidation ({ eager: false }): next hit detects generation mismatch -> staleRejects!
  const staleBefore = cache.getStats().staleRejects;
  assert.equal(cache.invalidateResource(b2, { eager: false }), 0);
  assert.equal(cache.isBindGroupValid(g2), false);
  const g2Fresh = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b2, offset: 0, size: 256 } }]);
  assert.ok(g2Fresh);
  assert.notEqual(g2Fresh, g2);
  assert.equal(cache.getStats().staleRejects, staleBefore + 1);

  // Destroyed texture view / sampler / buffer can NEVER return a stale cached GPUBindGroup.
  const tex = device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const tv = tex.createView();
  const smp = device.createSampler({});
  const bgTex = cache.getOrCreate(layout, [
    { binding: 0, resource: tv },
    { binding: 1, resource: smp },
  ]);
  assert.ok(bgTex);
  assert.equal(cache.isBindGroupValid(bgTex), true);

  // Destroying underlying texture invalidates view-backed bind group cleanly.
  tex.destroy();
  assert.equal(cache.isBindGroupValid(bgTex), false);
  assert.equal(
    cache.getOrCreate(layout, [
      { binding: 0, resource: tv },
      { binding: 1, resource: smp },
    ]),
    null
  );

  // Destroyed sampler invalidates cached bind group cleanly.
  const tex2 = device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const tv2 = tex2.createView();
  const bgSmp = cache.getOrCreate(layout, [
    { binding: 0, resource: tv2 },
    { binding: 1, resource: smp },
  ]);
  assert.ok(bgSmp);
  smp.destroyed = true;
  assert.equal(cache.isBindGroupValid(bgSmp), false);
  assert.equal(
    cache.getOrCreate(layout, [
      { binding: 0, resource: tv2 },
      { binding: 1, resource: smp },
    ]),
    null
  );

  // clear() for device-lost / rebind drops all cached entries.
  assert.ok(cache.size > 0);
  cache.clear();
  assert.equal(cache.size, 0);
  const createsBefore = calls.createBindGroup.length;
  const g0AfterClear = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0, offset: 0, size: 256 } }]);
  assert.ok(g0AfterClear);
  assert.notEqual(g0AfterClear, g0Fresh);
  assert.equal(calls.createBindGroup.length, createsBefore + 1);
});

// =============================================================================
// 2. DrawExecutor Per-Pass State-Diff Elision (Slots 0..7 BG, 0..15 VB, IB,
//    Viewport/Scissor/Blend/Stencil, Pipeline Switch Reset, Dynamic Offsets)
// =============================================================================

test('#2279 DrawExecutor elides redundant state across all 8 BG slots (0..7), 16 VB slots (0..15), IB, viewport, scissor, blend, and stencil', () => {
  const { device, pass, calls } = createMockWebGpu();
  const executor = new DrawExecutor({ device });

  const pipe = device.createRenderPipeline({ label: 'main_pso' });
  const ib = device.createBuffer({ size: 256, usage: BUFFER_USAGE.INDEX });
  const vbs = [];
  for (let i = 0; i < 16; i += 1) {
    vbs.push(device.createBuffer({ size: 512, usage: BUFFER_USAGE.VERTEX }));
  }
  const bgs = [];
  for (let i = 0; i < 8; i += 1) {
    bgs.push({ kind: 'GPUBindGroup', handle: 500 + i, destroyed: false });
  }

  executor.beginPass();
  executor.setPipeline(pipe);
  for (let i = 0; i < 16; i += 1) {
    executor.setVertexBuffer(i, vbs[i], i * 4, 256);
  }
  for (let i = 0; i < 8; i += 1) {
    executor.setBindGroup(i, bgs[i]);
  }
  executor.setIndexBuffer(ib, 'uint16', 0, 128);
  executor.setViewport(0, 0, 1280, 720, 0, 1);
  executor.setScissorRect(0, 0, 1280, 720);
  executor.setBlendConstant({ r: 0.2, g: 0.4, b: 0.6, a: 1.0 });
  executor.setStencilReference(0x55);

  // Draw 1: cold pass emits every call once (1 pipe + 8 BGs + 16 VBs + 1 IB + 4 dynamic states = 30 state calls).
  const d1 = executor.drawIndexed(pass, 6, 1, 0, 0, 0);
  assert.equal(d1.executed, true);
  assert.equal(d1.pipelineElided, false);
  assert.equal(d1.bindGroupsElided, 0);
  assert.equal(d1.vertexBuffersElided, 0);
  assert.equal(d1.indexBufferElided, false);
  assert.equal(d1.viewportElided, false);
  assert.equal(d1.scissorElided, false);
  assert.equal(d1.blendConstantElided, false);
  assert.equal(d1.stencilReferenceElided, false);

  const opsBeforeD2 = calls.pass.length;
  // Draw 2: identical state -> ONLY drawIndexed is emitted!
  const d2 = executor.drawIndexed(pass, 6, 1, 6, 0, 0);
  assert.equal(d2.executed, true);
  assert.equal(d2.pipelineElided, true);
  assert.equal(d2.bindGroupsElided, 8);
  assert.equal(d2.vertexBuffersElided, 16);
  assert.equal(d2.indexBufferElided, true);
  assert.equal(d2.viewportElided, true);
  assert.equal(d2.scissorElided, true);
  assert.equal(d2.blendConstantElided, true);
  assert.equal(d2.stencilReferenceElided, true);
  assert.deepEqual(
    calls.pass.slice(opsBeforeD2).map((c) => c.op),
    ['drawIndexed']
  );

  // Draw 3: mutate ONLY slot 7 BG and slot 15 VB -> ONLY those 2 re-emit!
  const bg7New = { kind: 'GPUBindGroup', handle: 999, destroyed: false };
  const opsBeforeD3 = calls.pass.length;
  executor.setBindGroup(7, bg7New);
  executor.setVertexBuffer(15, vbs[15], 128, 256);
  const d3 = executor.drawIndexed(pass, 6, 1, 12, 0, 0);
  assert.equal(d3.executed, true);
  assert.equal(d3.bindGroupsElided, 7);
  assert.equal(d3.vertexBuffersElided, 15);
  assert.deepEqual(
    calls.pass.slice(opsBeforeD3).map((c) => c.op),
    ['setVertexBuffer', 'setBindGroup', 'drawIndexed']
  );
  assert.equal(calls.pass[opsBeforeD3].slot, 15);
  assert.equal(calls.pass[opsBeforeD3 + 1].groupIndex, 7);

  const stats = executor.getStats();
  assert.equal(stats.elidedPipelineSets, 2);
  assert.equal(stats.elidedBindGroupSets, 15);
  assert.equal(stats.elidedVertexBufferSets, 31);
  assert.equal(stats.elidedIndexBufferSets, 2);
  assert.equal(stats.elidedViewportSets, 2);
  assert.equal(stats.elidedScissorSets, 2);
  assert.equal(stats.elidedViewportScissorSets, 4);
  assert.equal(stats.elidedBlendConstantSets, 2);
  assert.equal(stats.elidedStencilReferenceSets, 2);
  assert.equal(stats.redundantStateCallsSkipped, 58);
  assert.equal(stats.totalElidedStateCalls, 58);
});

test('#2279 DrawExecutor pipeline switch conservatively resets tracked bind groups on both render and compute passes', () => {
  const { device, pass, createPass, calls } = createMockWebGpu();
  const executor = new DrawExecutor({ device });

  const pipeA = device.createRenderPipeline({ label: 'pipeA' });
  const pipeB = device.createRenderPipeline({ label: 'pipeB' });
  const vb = device.createBuffer({ size: 256, usage: BUFFER_USAGE.VERTEX });
  const ib = device.createBuffer({ size: 128, usage: BUFFER_USAGE.INDEX });
  const bg0 = { kind: 'GPUBindGroup', handle: 1, destroyed: false };
  const bg1 = { kind: 'GPUBindGroup', handle: 2, destroyed: false };

  executor.beginPass();
  executor.setPipeline(pipeA);
  executor.setVertexBuffer(0, vb, 0);
  executor.setIndexBuffer(ib, 'uint16', 0);
  executor.setBindGroup(0, bg0, [0]);
  executor.setBindGroup(1, bg1);
  executor.setViewport(0, 0, 640, 480, 0, 1);
  executor.setScissorRect(0, 0, 640, 480);

  // Draw 1 (pipeA): emits all state.
  executor.drawIndexed(pass, 6, 1, 0, 0, 0);
  // Draw 2 (same pipeA): elides everything.
  const d2 = executor.drawIndexed(pass, 6, 1, 0, 0, 0);
  assert.equal(d2.pipelineElided, true);
  assert.equal(d2.bindGroupsElided, 2);

  // Draw 3: switch pipeline to pipeB while keeping the EXACT same bg0/bg1 staged.
  // WebGPU may invalidate bind groups when pipeline layout changes, so BOTH bg0 and bg1 MUST re-emit!
  // Vertex buffer, index buffer, viewport, and scissor remain valid and stay elided!
  const opsBeforeSwitch = calls.pass.length;
  executor.setPipeline(pipeB);
  const d3 = executor.drawIndexed(pass, 6, 1, 0, 0, 0);
  assert.equal(d3.executed, true);
  assert.equal(d3.pipelineElided, false);
  assert.equal(d3.bindGroupsElided, 0);
  assert.equal(d3.vertexBuffersElided, 1);
  assert.equal(d3.indexBufferElided, true);
  assert.equal(d3.viewportElided, true);
  assert.equal(d3.scissorElided, true);
  assert.deepEqual(
    calls.pass.slice(opsBeforeSwitch).map((c) => c.op),
    ['setPipeline', 'setBindGroup', 'setBindGroup', 'drawIndexed']
  );

  // Draw 4 (same pipeB): now pipeB, bg0, and bg1 all elide again.
  const d4 = executor.drawIndexed(pass, 6, 1, 0, 0, 0);
  assert.equal(d4.pipelineElided, true);
  assert.equal(d4.bindGroupsElided, 2);

  // Verify the same conservative bind-group reset on compute pipeline switches.
  const cPass = createPass();
  const cPipeA = device.createComputePipeline({ label: 'cPipeA' });
  const cPipeB = device.createComputePipeline({ label: 'cPipeB' });
  const cBg = { kind: 'GPUBindGroup', handle: 3, destroyed: false };

  executor.executeCompute(cPass, {
    pipeline: cPipeA,
    bindGroups: [{ groupIndex: 0, bindGroup: cBg }],
    workgroupCountX: 4,
  });
  const c2 = executor.executeCompute(cPass, {
    pipeline: cPipeA,
    bindGroups: [{ groupIndex: 0, bindGroup: cBg }],
    workgroupCountX: 4,
  });
  assert.equal(c2.pipelineElided, true);
  assert.equal(c2.bindGroupsElided, 1);

  const cOpsBeforeSwitch = cPass.ops.length;
  const c3 = executor.executeCompute(cPass, {
    pipeline: cPipeB,
    bindGroups: [{ groupIndex: 0, bindGroup: cBg }],
    workgroupCountX: 4,
  });
  assert.equal(c3.pipelineElided, false);
  assert.equal(c3.bindGroupsElided, 0);
  assert.deepEqual(
    cPass.ops.slice(cOpsBeforeSwitch).map((o) => o.op),
    ['setPipeline', 'setBindGroup', 'dispatchWorkgroups']
  );
});

test('#2279 DrawExecutor viewport/blendConstant Object.is (-0 vs +0), dynamic offset changes, and pass split/resetPassState', () => {
  const { device, pass, createPass, calls } = createMockWebGpu();
  const executor = new DrawExecutor({ device });
  const pipe = device.createRenderPipeline({ label: 'bit_exact_pso' });
  const bg = { kind: 'GPUBindGroup', handle: 77, destroyed: false };
  const vb = device.createBuffer({ size: 256, usage: BUFFER_USAGE.VERTEX });

  executor.beginPass();
  executor.setPipeline(pipe);
  executor.setVertexBuffer(0, vb, 0);
  const dyn = new Uint32Array([0, 256, 512]);
  executor.setBindGroup(5, bg, dyn, 0, 2); // slot 5 (fast range 0..7!), offsets [0, 256]
  executor.setViewport(0, 0, 1280, 720, 0, 1);
  executor.setScissorRect(0, 0, 1280, 720);
  executor.setBlendConstant({ r: 0, g: 0, b: 0, a: 1 });
  executor.setStencilReference(1);

  assert.equal(executor.draw(pass, 3, 1).executed, true);

  // Identical +0 values elide cleanly.
  const same = executor.draw(pass, 3, 1);
  assert.equal(same.viewportElided, true);
  assert.equal(same.blendConstantElided, true);
  assert.equal(same.bindGroupsElided, 1);

  // -0 vs +0 in viewport and blendConstant MUST NOT falsely elide (Object.is semantics).
  executor.setViewport(-0, 0, 1280, 720, 0, 1);
  executor.setBlendConstant({ r: -0, g: 0, b: 0, a: 1 });
  const negZero = executor.draw(pass, 3, 1);
  assert.equal(negZero.viewportElided, false);
  assert.equal(negZero.blendConstantElided, false);

  // Repeating the same -0 values now elides cleanly!
  const negZeroRepeat = executor.draw(pass, 3, 1);
  assert.equal(negZeroRepeat.viewportElided, true);
  assert.equal(negZeroRepeat.blendConstantElided, true);

  // Dynamic offset mutation in place on slot 5 MUST re-emit setBindGroup.
  dyn[1] = 512;
  const dynMut = executor.draw(pass, 3, 1);
  assert.equal(dynMut.bindGroupsElided, 0);

  // Pass split via resetPassState() MUST re-emit all tracked state while preserving staged state.
  const opsBeforeSplit = calls.pass.length;
  executor.resetPassState();
  const afterSplit = executor.draw(pass, 3, 1);
  assert.equal(afterSplit.executed, true);
  assert.equal(afterSplit.pipelineElided, false);
  assert.equal(afterSplit.bindGroupsElided, 0);
  assert.equal(afterSplit.vertexBuffersElided, 0);
  assert.equal(afterSplit.viewportElided, false);
  assert.equal(afterSplit.scissorElided, false);
  assert.equal(afterSplit.blendConstantElided, false);
  assert.equal(afterSplit.stencilReferenceElided, false);
  assert.deepEqual(
    calls.pass.slice(opsBeforeSplit).map((c) => c.op),
    [
      'setPipeline',
      'setViewport',
      'setScissorRect',
      'setBlendConstant',
      'setStencilReference',
      'setVertexBuffer',
      'setBindGroup',
      'draw',
    ]
  );

  // Implicit pass-object switch also resets all state cleanly.
  const pass2 = createPass();
  const onPass2 = executor.draw(pass2, 3, 1);
  assert.equal(onPass2.pipelineElided, false);
  assert.equal(onPass2.bindGroupsElided, 0);
  assert.equal(onPass2.viewportElided, false);
});

// =============================================================================
// 3. Injected BindGroupCache, invalidateBindGroupResource, Destroy-While-Bound,
//    and Mid-Pass Device-Lost Contract Stress Test
// =============================================================================

test('#2279 DrawExecutor injected BindGroupCache + invalidateBindGroupResource + destroy-while-bound + mid-pass device-lost stress test', () => {
  let env = createMockWebGpu(1);
  const sharedCache = createBindGroupCache({ device: env.device, maxEntries: 32 });
  const executor = new DrawExecutor({ device: env.device, bindGroupCache: sharedCache });
  assert.equal(executor.getBindGroupCache(), sharedCache);

  const layout = env.device.createBindGroupLayout();
  const pipe = env.device.createRenderPipeline({ label: 'stress_pso' });
  const vb = env.device.createBuffer({ size: 512, usage: BUFFER_USAGE.VERTEX });
  const ib = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.INDEX });
  const ubo = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });

  // 1. Bind cached GPUBindGroup on slot 0, then destroy backing buffer WHILE BOUND without calling invalidate.
  const bg0 = executor.getOrCreateBindGroup(layout, [
    { binding: 0, resource: { buffer: ubo, offset: 0, size: 256 } },
  ]);
  assert.ok(bg0);
  executor.beginPass();
  executor.setPipeline(pipe);
  executor.setVertexBuffer(0, vb, 0);
  executor.setIndexBuffer(ib, 'uint16', 0);
  executor.setBindGroup(0, bg0);

  const first = executor.drawIndexed(env.pass, 6, 1, 0, 0, 0);
  assert.equal(first.executed, true);
  assert.equal(env.pass.ops.filter((o) => o.op === 'setBindGroup').length, 1);

  // Destroy backing buffer while bg0 is STILL staged and bound!
  ubo.destroy();
  const opsBeforeDestroyedDraw = env.pass.ops.length;
  const afterUboDestroy = executor.drawIndexed(env.pass, 6, 1, 0, 0, 0);
  assert.equal(afterUboDestroy.executed, true);
  // Stale bg0 MUST NOT be elided OR re-submitted to pass.setBindGroup!
  assert.equal(afterUboDestroy.bindGroupsElided, 0);
  assert.equal(
    env.pass.ops.slice(opsBeforeDestroyedDraw).filter((o) => o.op === 'setBindGroup').length,
    0
  );
  assert.equal(executor.getBoundPassState().bindGroups[0], undefined);
  assert.equal(
    executor.getOrCreateBindGroup(layout, [
      { binding: 0, resource: { buffer: ubo, offset: 0, size: 256 } },
    ]),
    null
  );

  // 2. invalidateBindGroupResource(res) clears cache entries AND bound slots so replacement binds cleanly.
  const ubo2 = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.UNIFORM });
  const bg1 = executor.getOrCreateBindGroup(layout, [
    { binding: 0, resource: { buffer: ubo2, offset: 0, size: 256 } },
  ]);
  executor.setBindGroup(0, bg1);
  executor.drawIndexed(env.pass, 6, 1, 0, 0, 0);
  assert.equal(executor.getBoundPassState().bindGroups[0].bindGroup, bg1);

  const evicted = executor.invalidateBindGroupResource(ubo2);
  assert.equal(evicted, 1);
  assert.equal(executor.getBoundPassState().bindGroups[0], undefined);
  const bg1Fresh = executor.getOrCreateBindGroup(layout, [
    { binding: 0, resource: { buffer: ubo2, offset: 0, size: 256 } },
  ]);
  assert.ok(bg1Fresh);
  assert.notEqual(bg1Fresh, bg1);

  // 3. 150-pass churn + destroy-while-bound + mid-pass device-lost contract stress test.
  let activeEnv = createMockWebGpu(2);
  const stressExec = new DrawExecutor({ device: activeEnv.device, maxBindGroupCacheEntries: 24 });

  for (let iter = 0; iter < 150; iter += 1) {
    // Trigger mid-pass device loss & rebind every 25 iterations!
    if (iter > 0 && iter % 25 === 0) {
      stressExec.onDeviceLost();
      const lostBound = stressExec.getBoundPassState();
      assert.equal(lostBound.hasActivePass, false);
      assert.equal(lostBound.pipeline, null);
      assert.deepEqual(lostBound.bindGroups, {});
      assert.deepEqual(lostBound.vertexBuffers, {});
      assert.equal(lostBound.indexBuffer, null);
      assert.equal(lostBound.viewport, null);
      assert.equal(lostBound.scissorRect, null);
      assert.equal(lostBound.blendConstant, null);
      assert.equal(lostBound.stencilReference, null);
      assert.equal(stressExec.getStats().bindGroupCacheSize, 0);

      activeEnv = createMockWebGpu(2 + iter);
      stressExec.setDevice(activeEnv.device);
    }

    const pass = activeEnv.createPass();
    const p1 = activeEnv.device.createRenderPipeline({ label: `p_${iter}_a` });
    const p2 = activeEnv.device.createRenderPipeline({ label: `p_${iter}_b` });
    const l0 = activeEnv.device.createBindGroupLayout();
    const bA = activeEnv.device.createBuffer({ size: 512, usage: BUFFER_USAGE.UNIFORM });
    const bB = activeEnv.device.createBuffer({ size: 512, usage: BUFFER_USAGE.UNIFORM });
    const tA = activeEnv.device.createTexture({
      size: { width: 16, height: 16, depthOrArrayLayers: 1 },
      format: 'rgba8unorm',
      usage: 0x04,
    });
    const sA = activeEnv.device.createSampler({});
    const vBuf = activeEnv.device.createBuffer({ size: 256, usage: BUFFER_USAGE.VERTEX });
    const iBuf = activeEnv.device.createBuffer({ size: 128, usage: BUFFER_USAGE.INDEX });

    const gA = stressExec.getOrCreateBindGroup(l0, [
      { binding: 0, resource: { buffer: bA, offset: 0, size: 256 } },
      { binding: 1, resource: tA },
      { binding: 2, resource: sA },
    ]);
    assert.ok(gA);
    assert.equal(gA.deviceId, activeEnv.device.deviceId);

    stressExec.beginPass();
    stressExec.setPipeline(p1);
    stressExec.setVertexBuffer(0, vBuf, 0);
    stressExec.setIndexBuffer(iBuf, 'uint16', 0);
    stressExec.setBindGroup(0, gA);
    stressExec.setViewport(0, 0, 800, 600, 0, 1);
    stressExec.setScissorRect(0, 0, 800, 600);

    assert.equal(stressExec.drawIndexed(pass, 6, 1, 0, 0, 0).executed, true);
    // Identical second draw elides cleanly.
    const dup = stressExec.drawIndexed(pass, 6, 1, 0, 0, 0);
    assert.equal(dup.pipelineElided, true);
    assert.equal(dup.bindGroupsElided, 1);

    // Destroy bA mid-pass while bound; either invalidate explicitly or rely on liveness guard.
    bA.destroy();
    if (iter % 2 === 0) {
      stressExec.invalidateBindGroupResource(bA);
    }
    // Lookup for destroyed bA MUST return null.
    assert.equal(
      stressExec.getOrCreateBindGroup(l0, [
        { binding: 0, resource: { buffer: bA, offset: 0, size: 256 } },
        { binding: 1, resource: tA },
        { binding: 2, resource: sA },
      ]),
      null
    );

    // Switch pipeline + bind fresh bB on the same pass.
    const gB = stressExec.getOrCreateBindGroup(l0, [
      { binding: 0, resource: { buffer: bB, offset: 0, size: 256 } },
      { binding: 1, resource: tA },
      { binding: 2, resource: sA },
    ]);
    assert.ok(gB);
    assert.notEqual(gB, gA);
    stressExec.setPipeline(p2);
    stressExec.setBindGroup(0, gB);
    assert.equal(stressExec.drawIndexed(pass, 6, 1, 0, 0, 0).executed, true);

    // Verify EVERY setBindGroup emitted on this pass belongs to the current device and had live resources at emit time.
    for (const op of pass.ops) {
      if (op.op === 'setBindGroup') {
        assert.equal(op.bindGroup.deviceId, activeEnv.device.deviceId);
        assert.equal(op.bindGroup.destroyed, false);
      }
    }

    // Bounded LRU invariant must NEVER exceed maxBindGroupCacheEntries (24).
    assert.ok(stressExec.getStats().bindGroupCacheSize <= 24);
    stressExec.endPass();
  }

  const finalStats = stressExec.getStats();
  assert.ok(finalStats.redundantStateCallsSkipped > 0);
  assert.ok(finalStats.bindGroupCacheCreates > 0);
  assert.ok(finalStats.bindGroupCacheEvictions > 0);
  assert.ok(finalStats.bindGroupCacheInvalidations > 0);

  stressExec.destroy();
  assert.equal(stressExec.getStats().bindGroupCacheSize, 0);
  assert.equal(stressExec.getBoundPassState().hasActivePass, false);
});
