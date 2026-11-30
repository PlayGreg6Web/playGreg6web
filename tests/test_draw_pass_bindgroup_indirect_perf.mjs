import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const WORKERS_DIR = path.join(REPO_ROOT, 'web', 'workers');

const drawPassStateMod = require(path.join(WORKERS_DIR, 'draw_pass_state.js'));
const bindGroupCacheMod = require(path.join(WORKERS_DIR, 'bind_group_cache.js'));
const indirectCodecMod = require(path.join(WORKERS_DIR, 'indirect_command_codec.js'));
const indirectDrawMod = require(path.join(WORKERS_DIR, 'indirect_draw.js'));
const drawMeshIndirectMod = require(path.join(WORKERS_DIR, 'draw_mesh_indirect.js'));
const gpuDetilerMod = require(path.join(WORKERS_DIR, 'gpu_detiler.js'));

function createMockWebGpuDevice() {
  let nextId = 1;
  const counts = {
    createBindGroup: 0,
    createBuffer: 0,
    createComputePipeline: 0,
    writeBuffer: 0,
    getBindGroupLayout: 0,
  };
  const writeBufferCalls = [];

  const device = {
    features: new Set(),
    limits: {
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
    },
    queue: {
      writeBuffer(buffer, bufferOffset, data, dataOffset, size) {
        counts.writeBuffer += 1;
        const src = ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
          : new Uint8Array(data);
        const start = dataOffset !== undefined ? dataOffset : 0;
        const len = size !== undefined ? size : src.byteLength - start;
        if (buffer && buffer._bytes) {
          buffer._bytes.set(src.subarray(start, start + len), bufferOffset);
        }
        writeBufferCalls.push({
          buffer,
          bufferOffset,
          argCount: arguments.length,
          dataOffset: start,
          byteLength: len,
        });
      },
      submit() {},
    },
    createShaderModule(desc) {
      return { id: nextId++, kind: 'GPUShaderModule', label: desc?.label || '' };
    },
    createBindGroupLayout(desc) {
      return { id: nextId++, kind: 'GPUBindGroupLayout', label: desc?.label || '', destroyed: false };
    },
    createPipelineLayout(desc) {
      return { id: nextId++, kind: 'GPUPipelineLayout', label: desc?.label || '' };
    },
    createComputePipeline(desc) {
      counts.createComputePipeline += 1;
      const layouts = new Map();
      return {
        id: nextId++,
        kind: 'GPUComputePipeline',
        label: desc?.label || '',
        destroyed: false,
        getBindGroupLayout(idx) {
          counts.getBindGroupLayout += 1;
          if (!layouts.has(idx)) {
            layouts.set(idx, device.createBindGroupLayout({ label: `pipe-bgl-${idx}` }));
          }
          return layouts.get(idx);
        },
      };
    },
    createBuffer(desc) {
      counts.createBuffer += 1;
      const size = desc?.size || 0;
      const buf = {
        id: nextId++,
        kind: 'GPUBuffer',
        label: desc?.label || '',
        size,
        usage: desc?.usage || 0,
        destroyed: false,
        destroyCalls: 0,
        _bytes: new Uint8Array(size),
        destroy() {
          this.destroyed = true;
          this.destroyCalls += 1;
        },
      };
      return buf;
    },
    createTexture(desc) {
      const tex = {
        id: nextId++,
        kind: 'GPUTexture',
        width: desc?.size?.width || 16,
        height: desc?.size?.height || 16,
        format: desc?.format || 'rgba8unorm',
        destroyed: false,
        createView() {
          return { id: nextId++, kind: 'GPUTextureView', texture: tex, destroyed: false };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler() {
      return { id: nextId++, kind: 'GPUSampler', destroyed: false };
    },
    createBindGroup(desc) {
      counts.createBindGroup += 1;
      return {
        id: nextId++,
        kind: 'GPUBindGroup',
        label: desc?.label || '',
        layout: desc?.layout || null,
        entries: Array.isArray(desc?.entries)
          ? desc.entries.map((e) => ({
              binding: e.binding,
              resource:
                e.resource && typeof e.resource === 'object' && e.resource.buffer !== undefined
                  ? { buffer: e.resource.buffer, offset: e.resource.offset, size: e.resource.size }
                  : e.resource,
            }))
          : [],
        destroyed: false,
      };
    },
    createCommandEncoder() {
      const dispatches = [];
      const copies = [];
      return {
        dispatches,
        copies,
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          if (src._bytes && dst._bytes) {
            dst._bytes.set(src._bytes.subarray(srcOff, srcOff + size), dstOff);
          }
        },
        copyBufferToTexture(src, dst, extent) {
          copies.push({
            srcBuffer: src.buffer,
            offset: src.offset,
            bytesPerRow: src.bytesPerRow,
            rowsPerImage: src.rowsPerImage,
            texture: dst.texture,
            mipLevel: dst.mipLevel,
            origin: { ...dst.origin },
            extent: { ...extent },
          });
        },
        beginComputePass() {
          let pipe = null;
          let bg = null;
          return {
            setPipeline(p) {
              pipe = p;
            },
            setBindGroup(_idx, g) {
              bg = g;
            },
            dispatchWorkgroups(x, y = 1, z = 1) {
              dispatches.push({ kind: 'direct', pipe, bg, x, y, z });
            },
            dispatchWorkgroupsIndirect(buf, off) {
              dispatches.push({ kind: 'indirect', pipe, bg, buf, off });
            },
            end() {},
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
  };

  return { device, counts, writeBufferCalls };
}

function createMockRenderPass() {
  const calls = {
    setPipeline: [],
    setBindGroup: [],
    setVertexBuffer: [],
    setIndexBuffer: [],
    setViewport: [],
    setScissorRect: [],
    setBlendConstant: [],
    setStencilReference: [],
    drawIndirect: [],
    drawIndexedIndirect: [],
    multiDrawIndirect: [],
  };
  return {
    calls,
    setPipeline(p) {
      calls.setPipeline.push(p);
    },
    setBindGroup(slot, bg, offsets, start, len) {
      let copied = null;
      if (offsets !== undefined && offsets !== null) {
        copied =
          start !== undefined && len !== undefined
            ? Array.from(offsets.subarray(start, start + len))
            : Array.from(offsets);
      }
      calls.setBindGroup.push({ slot, bg, offsets: copied });
    },
    setVertexBuffer(slot, buf, off, size) {
      calls.setVertexBuffer.push({ slot, buf, off, size });
    },
    setIndexBuffer(buf, fmt, off, size) {
      calls.setIndexBuffer.push({ buf, fmt, off, size });
    },
    setViewport(x, y, w, h, minD, maxD) {
      calls.setViewport.push({ x, y, w, h, minD, maxD });
    },
    setScissorRect(x, y, w, h) {
      calls.setScissorRect.push({ x, y, w, h });
    },
    setBlendConstant(color) {
      calls.setBlendConstant.push({ r: color.r, g: color.g, b: color.b, a: color.a });
    },
    setStencilReference(ref) {
      calls.setStencilReference.push(ref);
    },
    drawIndirect(buf, off) {
      calls.drawIndirect.push({ buf, off });
    },
    drawIndexedIndirect(buf, off) {
      calls.drawIndexedIndirect.push({ buf, off });
    },
    multiDrawIndirect(buf, off, count) {
      calls.multiDrawIndirect.push({ buf, off, count });
    },
  };
}

// ---------------------------------------------------------------------------
// 1. BindGroupCache: zero-alloc hits, LRU, owner invalidation, reset/destroy
// ---------------------------------------------------------------------------
test('BindGroupCache: compact node storage, O(1) LRU, owner/pipeline invalidation, extraTracked, reset() & destroy()', () => {
  const { BindGroupCache, BG_OWNER_LAYOUT } = bindGroupCacheMod;
  const { device, counts } = createMockWebGpuDevice();
  const cache = new BindGroupCache({ device, maxEntries: 3 });

  const layout = device.createBindGroupLayout({ label: 'l0' });
  const pipeline = device.createComputePipeline({ label: 'p0' });
  const b0 = device.createBuffer({ size: 256, usage: 0x40 });
  const b1 = device.createBuffer({ size: 256, usage: 0x40 });
  const b2 = device.createBuffer({ size: 256, usage: 0x40 });
  const b3 = device.createBuffer({ size: 256, usage: 0x40 });
  const tex = device.createTexture({ size: { width: 16, height: 16 } });
  const view = tex.createView();
  const sampler = device.createSampler();

  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  JSON.stringify = () => {
    throw new Error('JSON.stringify forbidden on BindGroupCache hot path');
  };
  Object.keys = () => {
    throw new Error('Object.keys forbidden on BindGroupCache hot path');
  };
  Object.entries = () => {
    throw new Error('Object.entries forbidden on BindGroupCache hot path');
  };

  try {
    // Texture/sampler-only bind group (tests lazy null bufRanges & fast hit without redundant WeakMap scans)
    const bgTex = cache.getOrCreate(layout, [
      { binding: 0, resource: view },
      { binding: 1, resource: sampler },
    ]);
    assert.ok(bgTex);
    assert.equal(cache.lastLookupHit, false);

    for (let i = 0; i < 100; i += 1) {
      const hit = cache.getOrCreate(layout, [
        { binding: 1, resource: sampler },
        { binding: 0, resource: view },
      ]);
      assert.strictEqual(hit, bgTex);
      assert.equal(cache.lastLookupHit, true);
    }
    assert.equal(counts.createBindGroup, 1);

    // Pipeline-owned bind group (tests array-backed _pipelineLayoutCache and precomputed labels)
    const bgPipe = cache.getOrCreateForPipeline(pipeline, 0, [
      { binding: 0, resource: { buffer: b0, offset: 0, size: 256 } },
    ]);
    assert.ok(bgPipe);
    assert.equal(bgPipe.label, 'bind_group_cache:pipe_bg_0');
    assert.equal(counts.getBindGroupLayout, 1);
    assert.strictEqual(
      cache.getOrCreateForPipeline(pipeline, 0, [{ binding: 0, resource: { buffer: b0, size: 256 } }]),
      bgPipe
    );
    assert.equal(counts.getBindGroupLayout, 1);

    // Pipeline owner invalidation eagerly evicts owned bind groups and clears cached pipeline layout
    assert.equal(cache.isBindGroupValid(bgPipe), true);
    const evictedByPipe = cache.invalidateResource(pipeline);
    assert.equal(evictedByPipe, 1);
    assert.equal(cache.isBindGroupValid(bgPipe), false);
    const bgPipe2 = cache.getOrCreateForPipeline(pipeline, 0, [
      { binding: 0, resource: { buffer: b0, offset: 0, size: 256 } },
    ]);
    assert.ok(bgPipe2);
    assert.notStrictEqual(bgPipe2, bgPipe);
    assert.equal(counts.getBindGroupLayout, 2, 'invalidating pipeline clears cached getBindGroupLayout slot');

    // Lazy owner invalidation ({ eager: false }) triggers staleRejects on next lookup
    const staleBefore = cache.getStats().staleRejects;
    assert.equal(cache.invalidateResource(pipeline, { eager: false }), 0);
    assert.equal(cache.isBindGroupValid(bgPipe2), false);
    const bgPipe3 = cache.getOrCreateForPipeline(pipeline, 0, [
      { binding: 0, resource: { buffer: b0, offset: 0, size: 256 } },
    ]);
    assert.notStrictEqual(bgPipe3, bgPipe2);
    assert.equal(cache.getStats().staleRejects, staleBefore + 1);

    // Destroyed owner is rejected cleanly
    const deadLayout = device.createBindGroupLayout({ label: 'dead' });
    deadLayout.destroyed = true;
    assert.equal(cache.getOrCreate(deadLayout, [{ binding: 0, resource: { buffer: b0 } }]), null);

    // Extra tracked resource invalidation works even on fast hit path
    const extraRes = { id: 9999, destroyed: false };
    const bgExtra = cache.getOrCreateStructured(
      BG_OWNER_LAYOUT,
      layout,
      0,
      [{ binding: 0, resource: { buffer: b1, offset: 0, size: 256 } }],
      { extraTrackedResources: [extraRes] }
    );
    assert.ok(bgExtra);
    assert.strictEqual(
      cache.getOrCreateStructured(
        BG_OWNER_LAYOUT,
        layout,
        0,
        [{ binding: 0, resource: { buffer: b1, offset: 0, size: 256 } }],
        { extraTrackedResources: [extraRes] }
      ),
      bgExtra
    );
    extraRes.destroyed = true;
    assert.equal(cache.isBindGroupValid(bgExtra), false);
    const bgExtraFresh = cache.getOrCreateStructured(
      BG_OWNER_LAYOUT,
      layout,
      0,
      [{ binding: 0, resource: { buffer: b1, offset: 0, size: 256 } }],
      { extraTrackedResources: [extraRes] }
    );
    assert.notStrictEqual(bgExtraFresh, bgExtra);

    // Bounded LRU cap (maxEntries = 3)
    cache.clear();
    const g0 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0 } }]);
    const g1 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b1 } }]);
    const g2 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b2 } }]);
    // Touch g0 so g1 becomes LRU
    assert.strictEqual(cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0 } }]), g0);
    // Insert g3 -> must evict g1
    const g3 = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b3 } }]);
    assert.ok(g3);
    assert.equal(cache.size, 3);
    assert.strictEqual(cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0 } }]), g0);
    assert.strictEqual(cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b2 } }]), g2);
    // g1 was evicted -> miss creates a new bind group
    const g1New = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b1 } }]);
    assert.notStrictEqual(g1New, g1);

    // reset(newDevice) rebinds cleanly after destroy()
    cache.destroy();
    assert.equal(cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0 } }]), null);
    const env2 = createMockWebGpuDevice();
    cache.reset(env2.device);
    assert.equal(cache.size, 0);
    assert.equal(cache.getStats().hits, 0);
    const gRecovered = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: b0 } }]);
    assert.ok(gRecovered);
    assert.equal(env2.counts.createBindGroup, 1);
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }
});

// ---------------------------------------------------------------------------
// 2. DrawPassState: dirty tracking, invalidation, scratch passthrough, teardown
// ---------------------------------------------------------------------------
test('DrawPassState: dirty-bit parity, invalidateBoundBindGroup, passthrough fast-path, reset() & destroy()', () => {
  const {
    DrawPassState,
    BUFFER_USAGE,
    createDrawResultObject,
    resetDrawResultInPlace,
    populateScratchDrawState,
    IB_STATUS_EMITTED,
    IB_STATUS_ELIDED,
  } = drawPassStateMod;

  const state = new DrawPassState();
  const pass = createMockRenderPass();
  const pipeA = { id: 'pipeA' };
  const pipeB = { id: 'pipeB' };
  const bg0 = { id: 'bg0', destroyed: false };
  const bg9 = { id: 'bg9', destroyed: false };
  const vb0 = { id: 'vb0', size: 1024, usage: BUFFER_USAGE.VERTEX, destroyed: false };
  const ib0 = { id: 'ib0', size: 512, usage: BUFFER_USAGE.INDEX, destroyed: false };

  const dynA = new Uint32Array([0, 256, 512]);
  const dynB = new Uint32Array([0, 768, 512]);

  state.setBindGroup(0, bg0, dynA, 0, 2);
  state.setBindGroup(9, bg9, [64]);
  state.setVertexBuffer(0, vb0, 0, 512);
  state.setIndexBuffer(ib0, 'uint16', 0, 256);
  state.setViewport(0, 0, 1920, 1080, 0, 1);
  state.setScissorRect(0, 0, 1920, 1080);
  state.setBlendConstant(0.5, 0.5, 0.5, 1.0);
  state.setStencilReference(3);

  const res = createDrawResultObject(true, false, 36, 1, 0);
  assert.equal(state.bindPipelineOnPass(pass, pipeA), true);
  state.bindPassDynamicState(pass, null, res);
  state.bindNormalResources(pass, res);
  assert.equal(state.validateAndBindIndexBuffer(pass, 36, 0), IB_STATUS_EMITTED);

  // Direct bindBindGroupOnPass with DIFFERENT dynamic offsets keeps slot 0 dirty against staged dynA
  assert.equal(state.bindBindGroupOnPass(pass, 0, bg0, dynB, 0, 2), true);
  assert.notEqual(state._dirtyBgMask & 1, 0, 'slot 0 must stay dirty when bound dynamic offsets diverge from staged');
  resetDrawResultInPlace(res, true, false, 36, 1, 0);
  state.bindNormalResources(pass, res);
  assert.equal(res.bindGroupsElided, 1, 'slot 9 elided while slot 0 re-binds staged dynA');

  // Identical repeat draw elides everything
  resetDrawResultInPlace(res, true, false, 36, 1, 0);
  assert.equal(state.bindPipelineOnPass(pass, pipeA), false);
  state.bindPassDynamicState(pass, null, res);
  state.bindNormalResources(pass, res);
  assert.equal(state.validateAndBindIndexBuffer(pass, 36, 0), IB_STATUS_ELIDED);
  assert.equal(res.bindGroupsElided, 2);
  assert.equal(res.vertexBuffersElided, 1);
  assert.equal(res.viewportElided, true);
  assert.equal(res.scissorElided, true);
  assert.equal(res.blendConstantElided, true);
  assert.equal(res.stencilReferenceElided, true);

  // invalidateBoundBindGroup clears bound slot & marks staged slot dirty
  state.invalidateBoundBindGroup(bg0);
  state.invalidateBoundBindGroup(bg9);
  resetDrawResultInPlace(res, true, false, 36, 1, 0);
  state.bindNormalResources(pass, res);
  assert.equal(res.bindGroupsElided, 0, 'both fast and overflow invalidated bind groups must re-bind');

  // invalidateBoundBufferSlot marks VB and IB dirty
  state.invalidateBoundBufferSlot(vb0);
  state.invalidateBoundBufferSlot(ib0);
  resetDrawResultInPlace(res, true, false, 36, 1, 0);
  state.bindNormalResources(pass, res);
  assert.equal(res.vertexBuffersElided, 0);
  assert.equal(state.validateAndBindIndexBuffer(pass, 36, 0), IB_STATUS_EMITTED);

  // Pipeline switch conservatively resets tracked bind groups
  assert.equal(state.bindPipelineOnPass(pass, pipeB), true);
  resetDrawResultInPlace(res, true, false, 36, 1, 0);
  state.bindNormalResources(pass, res);
  assert.equal(res.bindGroupsElided, 0);

  // populateScratchDrawState passthrough fast path sets and cleanly clears passthrough keys
  const ds1 = populateScratchDrawState(state, { hasBoundCbv: true, isRectList: true }, false, false, 3, 0, 1, 0, 0, 0, 0);
  assert.equal(ds1.hasBoundCbv, true);
  assert.equal(ds1.isRectList, true);
  assert.equal(state._scratchDrawHasPassthrough, true);

  const ds2 = populateScratchDrawState(state, null, false, false, 6, 0, 1, 0, 0, 0, 0);
  assert.equal(ds2.hasBoundCbv, undefined);
  assert.equal(ds2.isRectList, undefined);
  assert.equal(state._scratchDrawHasPassthrough, false);

  // reset() releases retained GPU references in scratch pools & resets elision stats
  state.reset();
  assert.equal(state._scratchDrawVbs.length, 0);
  assert.equal(state._scratchDrawBgs.length, 0);
  assert.equal(state._scratchDrawState.pipeline, null);
  for (const rec of state._scratchDrawVbPool) {
    assert.equal(rec.buffer, null);
  }
  for (const rec of state._scratchDrawBgPool) {
    assert.equal(rec.bindGroup, null);
  }
  assert.equal(state.getElisionStats().totalElidedStateCalls, 0);
  assert.equal(state.getElisionStats().totalStateCalls, 0);

  // destroy() is idempotent and clears callbacks
  state.destroy();
  state.destroy();
  assert.equal(state._destroyed, true);
});

// ---------------------------------------------------------------------------
// 3. Indirect command codec & IndirectArgsBuffer: zero-DataView, bitmap, flush
// ---------------------------------------------------------------------------
test('IndirectCommandCodec & IndirectArgsBuffer: zero DataView allocs across all buffer views, 5-arg flush, reset() & destroy()', () => {
  const {
    INDIRECT_KIND,
    encodeRecord,
    decodeRecord,
    prepareShadowSource,
    isZeroCountShadowAt,
    planDispatches,
    resetStats,
  } = indirectCodecMod;
  const { IndirectArgsBuffer, encodeMeshComputeThenDraw } = indirectDrawMod;

  // Guard DataView constructor to verify ZERO new DataView allocations across ArrayBuffer/Int32Array/Uint16Array/Float32Array!
  const OrigDataView = globalThis.DataView;
  let dataViewConstructs = 0;
  const rawAb = new ArrayBuffer(128);
  const preExistingDv = new OrigDataView(rawAb);

  globalThis.DataView = function GuardedDataView() {
    dataViewConstructs += 1;
    throw new Error('new DataView must not be called on hot codec paths');
  };

  try {
    const u8 = new Uint8Array(rawAb);
    const u32 = new Uint32Array(rawAb);
    const i32 = new Int32Array(rawAb);
    const u16 = new Uint16Array(rawAb, 4, 32);
    const f32 = new Float32Array(rawAb, 8, 16);

    const drawRec = { vertexCount: 36, instanceCount: 4, firstVertex: 12, firstInstance: 2 };
    const idxRec = { indexCount: 120, instanceCount: 2, firstIndex: 6, baseVertex: -17, firstInstance: 1 };
    const dispRec = { x: 16, y: 8, z: 2 };
    const out = {};

    for (const target of [rawAb, u8, u32, i32, preExistingDv, u16, f32]) {
      encodeRecord(INDIRECT_KIND.DRAW, drawRec, target, 0);
      decodeRecord(INDIRECT_KIND.DRAW, target, 0, out);
      assert.deepEqual(
        {
          vertexCount: out.vertexCount,
          instanceCount: out.instanceCount,
          firstVertex: out.firstVertex,
          firstInstance: out.firstInstance,
        },
        drawRec
      );
      assert.equal(isZeroCountShadowAt(INDIRECT_KIND.DRAW, prepareShadowSource(target), 0), false);

      encodeRecord(INDIRECT_KIND.DRAW_INDEXED, idxRec, target, 0);
      decodeRecord(INDIRECT_KIND.DRAW_INDEXED, target, 0, out);
      assert.deepEqual(
        {
          indexCount: out.indexCount,
          instanceCount: out.instanceCount,
          firstIndex: out.firstIndex,
          baseVertex: out.baseVertex,
          firstInstance: out.firstInstance,
        },
        idxRec
      );

      encodeRecord(INDIRECT_KIND.DISPATCH, dispRec, target, 0);
      decodeRecord(INDIRECT_KIND.DISPATCH, target, 0, out);
      assert.deepEqual({ x: out.x, y: out.y, z: out.z }, dispRec);
      assert.equal(isZeroCountShadowAt(INDIRECT_KIND.DISPATCH, prepareShadowSource(target), 0), false);

      // Zero-count check on ArrayBuffer / typed views without allocating DataView
      encodeRecord(INDIRECT_KIND.DISPATCH, { x: 4, y: 0, z: 1 }, target, 0);
      assert.equal(isZeroCountShadowAt(INDIRECT_KIND.DISPATCH, prepareShadowSource(target), 0), true);
    }

    // Unaligned Uint32Array byteOffset decode/encode still works with zero DataView
    encodeRecord(INDIRECT_KIND.DRAW_INDEXED, idxRec, u32, 2);
    const unalignedOut = decodeRecord(INDIRECT_KIND.DRAW_INDEXED, u32, 2);
    assert.deepEqual(unalignedOut, idxRec);
  } finally {
    globalThis.DataView = OrigDataView;
  }
  assert.equal(dataViewConstructs, 0);

  // planDispatches reusable out array shrinks & grows in place
  const planScratch = [];
  const p1 = planDispatches(1000, 64, 4, planScratch);
  assert.strictEqual(p1, planScratch);
  assert.equal(p1.length, 4);
  const firstEntryObj = p1[0];
  const p2 = planDispatches(128, 64, 4, planScratch);
  assert.strictEqual(p2, planScratch);
  assert.equal(p2.length, 1);
  assert.strictEqual(p2[0], firstEntryObj, 'reuses entry objects in place');
  assert.equal(p2[0].x, 2);

  // IndirectArgsBuffer: O(1) live bitmap, 5-arg zero-subarray flush, grow, reset, destroy
  resetStats();
  const { device, writeBufferCalls } = createMockWebGpuDevice();
  const argsBuf = new IndirectArgsBuffer({ device, kind: INDIRECT_KIND.DRAW_INDEXED, capacity: 2 });

  const s0 = argsBuf.allocate({ indexCount: 36, instanceCount: 1, baseVertex: -4 });
  const s1 = argsBuf.allocate({ indexCount: 72, instanceCount: 2, baseVertex: 10 });
  assert.equal(argsBuf.liveCount, 2);
  // Grow from capacity 2 -> 4 preserves live bitmap & slot data
  const s2 = argsBuf.allocate({ indexCount: 18, instanceCount: 3, baseVertex: 0 });
  assert.equal(argsBuf.capacity, 4);
  assert.equal(argsBuf.liveCount, 3);
  assert.deepEqual(argsBuf.getArgs(s0), {
    indexCount: 36,
    instanceCount: 1,
    firstIndex: 0,
    baseVertex: -4,
    firstInstance: 0,
  });

  // 5-arg writeBuffer receives (buffer, dstOffset, fullShadow, srcOffset, byteLength) without subarray
  const writes = argsBuf.flush();
  assert.equal(writes, 1);
  assert.equal(writeBufferCalls[writeBufferCalls.length - 1].argCount, 5);
  assert.equal(writeBufferCalls[writeBufferCalls.length - 1].byteLength, 3 * 20);

  argsBuf.free(s1);
  assert.equal(argsBuf.liveCount, 2);
  assert.throws(() => argsBuf.getArgs(s1), /BAD_SLOT|not allocated/);

  // reset() clears slots & stats while keeping buffer alive
  argsBuf.reset();
  assert.equal(argsBuf.liveCount, 0);
  assert.equal(argsBuf.nextSlot, 0);
  assert.equal(argsBuf.dirty.length, 0);
  const sReuse = argsBuf.allocate({ indexCount: 6, instanceCount: 1 });
  assert.equal(sReuse, 0);

  // encodeMeshComputeThenDraw zero-count elision + direct dispatch parity
  const enc = device.createCommandEncoder();
  const meshPipe = device.createComputePipeline({ label: 'mesh' });
  const renderPipe = { id: 'rp' };
  const drawIndBuf = device.createBuffer({ size: 64, usage: 0x0180 | 0x0008 });
  const rPass = createMockRenderPass();
  const meshOut = {};
  encodeMeshComputeThenDraw(
    enc,
    {
      meshPipeline: meshPipe,
      renderPipeline: renderPipe,
      renderPass: rPass,
      drawIndirectBuffer: drawIndBuf,
      workgroupCountX: 4,
      drawCount: 1,
      clampDrawIndirect: false,
    },
    meshOut
  );
  assert.equal(meshOut.ok, true);
  assert.equal(meshOut.executed, true);
  assert.equal(rPass.calls.drawIndirect.length, 1);

  argsBuf.destroy();
  argsBuf.destroy();
  assert.equal(argsBuf.destroyed, true);
  assert.throws(() => argsBuf.allocate(), /DESTROYED|destroyed/);
});

// ---------------------------------------------------------------------------
// 4. draw_mesh_indirect: zero-DataView / zero-subarray RectList, regex, scratch cleanup
// ---------------------------------------------------------------------------
test('draw_mesh_indirect: zero-subarray/zero-DataView expandRectListVertices24B, precompiled extractEntryPoint, resetMeshIndirectScratch', () => {
  const {
    expandRectListVertices24B,
    extractEntryPoint,
    selectFallbackShaderProfile,
    FALLBACK_PROFILE,
    initMeshIndirectScratch,
    resetMeshIndirectScratch,
  } = drawMeshIndirectMod;

  // Build 2 rects (6 vertices x 24 bytes = 144 bytes)
  const src = new Uint8Array(6 * 24);
  const dv = new DataView(src.buffer);
  const writeVert = (idx, x, y, z, r, g, b, a, u, v) => {
    const o = idx * 24;
    dv.setFloat32(o + 0, x, true);
    dv.setFloat32(o + 4, y, true);
    dv.setFloat32(o + 8, z, true);
    src[o + 12] = r;
    src[o + 13] = g;
    src[o + 14] = b;
    src[o + 15] = a;
    dv.setFloat32(o + 16, u, true);
    dv.setFloat32(o + 20, v, true);
  };
  // Rect 0: v0=(0,0,0.5) v1=(10,0,0.5) v2=(0,20,0.5) => v3=(10,20,0.5), uv=(1,1)
  writeVert(0, 0, 0, 0.5, 10, 20, 30, 255, 0, 0);
  writeVert(1, 10, 0, 0.5, 40, 50, 60, 255, 1, 0);
  writeVert(2, 0, 20, 0.5, 70, 80, 90, 200, 0, 1);
  // Rect 1: v0=(-1,-1,0) v1=(1,-1,0) v2=(-1,1,0) => v3=(1,1,0), uv=(0.5,0.5)
  writeVert(3, -1, -1, 0, 1, 2, 3, 4, 0, 0);
  writeVert(4, 1, -1, 0, 5, 6, 7, 8, 0.5, 0);
  writeVert(5, -1, 1, 0, 9, 10, 11, 12, 0, 0.5);

  const OrigDataView = globalThis.DataView;
  const origSubarray = Uint8Array.prototype.subarray;
  let forbiddenAllocs = 0;
  globalThis.DataView = function () {
    forbiddenAllocs += 1;
    throw new Error('DataView forbidden in expandRectListVertices24B');
  };
  Uint8Array.prototype.subarray = function () {
    forbiddenAllocs += 1;
    throw new Error('subarray forbidden in expandRectListVertices24B when output matches exact size');
  };

  let expanded;
  let reusedOut;
  try {
    expanded = expandRectListVertices24B(src, 6);
    const scratchOut = new Uint8Array(2 * 6 * 24);
    reusedOut = expandRectListVertices24B(src, 6, scratchOut);
    assert.strictEqual(reusedOut, scratchOut);
  } finally {
    globalThis.DataView = OrigDataView;
    Uint8Array.prototype.subarray = origSubarray;
  }

  assert.equal(forbiddenAllocs, 0);
  assert.equal(expanded.byteLength, 2 * 6 * 24);
  assert.deepEqual(expanded, reusedOut);

  const outDv = new DataView(expanded.buffer);
  // Check rect 0 v3 at vertex index 4 (byte offset 4 * 24 = 96)
  assert.equal(outDv.getFloat32(96 + 0, true), 10);
  assert.equal(outDv.getFloat32(96 + 4, true), 20);
  assert.equal(outDv.getFloat32(96 + 8, true), 0.5);
  assert.deepEqual([...expanded.subarray(96 + 12, 96 + 16)], [70, 80, 90, 200]);
  assert.equal(outDv.getFloat32(96 + 16, true), 1);
  assert.equal(outDv.getFloat32(96 + 20, true), 1);
  // Check rect 1 v3 at vertex index 10 (byte offset 10 * 24 = 240)
  assert.equal(outDv.getFloat32(240 + 0, true), 1);
  assert.equal(outDv.getFloat32(240 + 4, true), 1);
  assert.equal(outDv.getFloat32(240 + 16, true), 0.5);
  assert.equal(outDv.getFloat32(240 + 20, true), 0.5);

  // Precompiled regex entry point extraction
  assert.equal(extractEntryPoint('@vertex fn my_vs() {} @fragment fn my_fs() {}', 'vertex'), 'my_vs');
  assert.equal(extractEntryPoint('@vertex fn my_vs() {} @fragment fn my_fs() {}', 'fragment'), 'my_fs');
  assert.equal(extractEntryPoint('@compute @workgroup_size(64) fn cs_cull() {}', 'compute'), 'cs_cull');

  // selectFallbackShaderProfile zero-alloc inspectBindGroupMetaInto parity
  assert.equal(
    selectFallbackShaderProfile({
      vertexCount: 3,
      bindGroups: [{ entries: [{ binding: 0, type: 'uniform', resource: { buffer: {} } }] }],
    }),
    FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV
  );
  assert.equal(
    selectFallbackShaderProfile({
      vertexCount: 6,
      vertexStride: 24,
      bindGroups: [{ entries: [{ binding: 0, type: 'texture' }, { binding: 1, type: 'sampler' }] }],
    }),
    FALLBACK_PROFILE.TEXTURED_QUAD_24B
  );
  assert.equal(
    selectFallbackShaderProfile({
      topology: 'rect-list',
      vertexStride: 24,
    }),
    FALLBACK_PROFILE.SPLASH_RECT_24B
  );

  // resetMeshIndirectScratch clears all retained GPU references
  const target = {};
  initMeshIndirectScratch(target);
  target._scratchClampOptions.srcBuffer = { id: 1 };
  target._scratchClampOptions.dstBuffer = { id: 2 };
  target._scratchClampOptions.countBuffer = { id: 3 };
  target._scratchClampResult.dstBuffer = { id: 4 };
  target._reusableMeshResult.drawIndirectBuffer = { id: 5 };
  target._scratchMeshComputeArgs.pipeline = { id: 6 };
  target._scratchMeshComputeArgs.bindGroups = [{}];
  target._scratchMeshComputeArgs.indirectBuffer = { id: 7 };
  target._scratchMeshDrawArgs.pipeline = { id: 8 };
  target._scratchMeshDrawArgs.indirectBuffer = { id: 9 };

  resetMeshIndirectScratch(target);
  assert.equal(target._scratchClampOptions.srcBuffer, null);
  assert.equal(target._scratchClampOptions.dstBuffer, null);
  assert.equal(target._scratchClampOptions.countBuffer, null);
  assert.equal(target._scratchClampResult.dstBuffer, null);
  assert.equal(target._reusableMeshResult.drawIndirectBuffer, null);
  assert.equal(target._scratchMeshComputeArgs.pipeline, null);
  assert.equal(target._scratchMeshComputeArgs.bindGroups, null);
  assert.equal(target._scratchMeshComputeArgs.indirectBuffer, null);
  assert.equal(target._scratchMeshDrawArgs.pipeline, null);
  assert.equal(target._scratchMeshDrawArgs.indirectBuffer, null);
});

// ---------------------------------------------------------------------------
// 5. GpuTextureDetiler: hoisted reference parity, bounded LRU BG cache, reset/destroy
// ---------------------------------------------------------------------------
test('GpuTextureDetiler: hoisted tile/detile bit-exact parity, bounded LRU bind-group cache, invalidateBuffer, reset() & destroy()', () => {
  const {
    GFX10_SWIZZLE_MODE,
    tile2DReference,
    detile2DReference,
    GpuTextureDetiler,
    computeGfx10TiledFootprint2D,
  } = gpuDetilerMod;

  // Bit-exact round-trip parity across Linear, 256B, 4KB, 64KB, Var, and _X XOR modes & all 5 block sizes
  const modes = [
    GFX10_SWIZZLE_MODE.LINEAR,
    GFX10_SWIZZLE_MODE.SW_256B_S,
    GFX10_SWIZZLE_MODE.SW_256B_D,
    GFX10_SWIZZLE_MODE.SW_4KB_S,
    GFX10_SWIZZLE_MODE.SW_4KB_D,
    GFX10_SWIZZLE_MODE.SW_64KB_S,
    GFX10_SWIZZLE_MODE.SW_64KB_D,
    GFX10_SWIZZLE_MODE.SW_64KB_S_X,
    GFX10_SWIZZLE_MODE.SW_64KB_D_X,
  ];
  for (const mode of modes) {
    for (const bpb of [1, 2, 4, 8, 16]) {
      const blocksX = 19;
      const blocksY = 13;
      const linear = new Uint8Array(blocksX * blocksY * bpb);
      for (let i = 0; i < linear.length; i += 1) {
        linear[i] = (i * 37 + mode * 13 + bpb) & 0xff;
      }
      const tiled = tile2DReference(
        { swizzleMode: mode, blocksX, blocksY, bytesPerBlock: bpb, pipeBankXor: 0x5a },
        linear
      );
      assert.equal(tiled.ok, true);
      const detiled = detile2DReference(
        { swizzleMode: mode, blocksX, blocksY, bytesPerBlock: bpb, pipeBankXor: 0x5a },
        tiled.tiledBytes
      );
      assert.equal(detiled.ok, true);
      assert.deepEqual(detiled.dstBytes, linear, `round-trip mismatch for mode=${mode} bpb=${bpb}`);
    }
  }

  // Bounded LRU bind-group cache (maxBindGroupCacheEntries: 2)
  const { device, counts } = createMockWebGpuDevice();
  const detiler = new GpuTextureDetiler({ device, maxBindGroupCacheEntries: 2 });
  const enc = device.createCommandEncoder();

  const footprint = computeGfx10TiledFootprint2D(GFX10_SWIZZLE_MODE.SW_4KB_S, 16, 16, 4);
  const src0 = device.createBuffer({ size: footprint, usage: 0x80 });
  const src1 = device.createBuffer({ size: footprint, usage: 0x80 });
  const src2 = device.createBuffer({ size: footprint, usage: 0x80 });
  const dst0 = device.createBuffer({ size: 16 * 16 * 4, usage: 0x80 });

  // Dispatch alternating src0 & src1 -> 2 cached bind groups, 0 extra creates on repeats!
  const d0 = detiler.detileBufferToBuffer(enc, {
    srcBuffer: src0,
    dstBuffer: dst0,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
  });
  assert.equal(d0.ok, true);
  assert.equal(counts.createBindGroup, 1);

  const d1 = detiler.detileBufferToBuffer(enc, {
    srcBuffer: src1,
    dstBuffer: dst0,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
  });
  assert.equal(d1.ok, true);
  assert.equal(counts.createBindGroup, 2);

  // Repeat alternating src0 and src1 -> both HIT the 2-slot LRU cache!
  for (let i = 0; i < 6; i += 1) {
    const r = detiler.detileBufferToBuffer(enc, {
      srcBuffer: i % 2 === 0 ? src0 : src1,
      dstBuffer: dst0,
      swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
      blocksX: 16,
      blocksY: 16,
      bytesPerBlock: 4,
    });
    assert.equal(r.ok, true);
  }
  assert.equal(counts.createBindGroup, 2, 'alternating 2 buffer pairs must hit bounded LRU bind-group cache');

  // Touch src0 (so src1 becomes LRU), then insert src2 -> evicts src1, keeps src0
  detiler.detileBufferToBuffer(enc, {
    srcBuffer: src0,
    dstBuffer: dst0,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
  });
  detiler.detileBufferToBuffer(enc, {
    srcBuffer: src2,
    dstBuffer: dst0,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
  });
  assert.equal(counts.createBindGroup, 3);
  // src0 still cached
  detiler.detileBufferToBuffer(enc, {
    srcBuffer: src0,
    dstBuffer: dst0,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
  });
  assert.equal(counts.createBindGroup, 3);

  // invalidateBuffer evicts matching cached bind group
  assert.equal(detiler.invalidateBuffer(src0), 1);
  detiler.detileBufferToBuffer(enc, {
    srcBuffer: src0,
    dstBuffer: dst0,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
  });
  assert.equal(counts.createBindGroup, 4);

  // Destroyed buffer triggers clean fallback without throwing
  src2.destroy();
  const fbDead = detiler.detileBufferToBuffer(enc, {
    srcBuffer: src2,
    dstBuffer: dst0,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
  });
  assert.equal(fbDead.ok, false);
  assert.equal(fbDead.fallback, true);

  // Descriptor scratch objects must not retain buffer/texture refs after dispatch
  const dstTex = device.createTexture({ size: { width: 16, height: 16 } });
  const texRes = detiler.detileToTexture(enc, {
    srcBuffer: src0,
    dstTexture: dstTex,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
  });
  assert.equal(texRes.ok, true);
  assert.equal(texRes.copiedToTexture, true);
  assert.equal(detiler._bgEntry1.resource.buffer, null);
  assert.equal(detiler._bgEntry2.resource.buffer, null);
  assert.equal(detiler._copySrcDesc.buffer, null);
  assert.equal(detiler._copyDstDesc.texture, null);

  // reset(newDevice) cleans old GPU resources & recovers on replacement device
  const env2 = createMockWebGpuDevice();
  const enc2 = env2.device.createCommandEncoder();
  const srcNew = env2.device.createBuffer({ size: footprint, usage: 0x80 });
  const dstNew = env2.device.createBuffer({ size: 16 * 16 * 4, usage: 0x80 });
  detiler.reset(env2.device);
  assert.equal(detiler.isDestroyed, false);
  assert.equal(detiler.pipelineCompiled, false);
  assert.equal(detiler.getStats().gpuDetileDispatches, 0);
  const recRes = detiler.detileBufferToBuffer(enc2, {
    srcBuffer: srcNew,
    dstBuffer: dstNew,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
  });
  assert.equal(recRes.ok, true);
  assert.equal(env2.counts.createComputePipeline, 1);

  detiler.resetStats();
  assert.equal(detiler.getStats().gpuDetileDispatches, 0);

  detiler.destroy();
  detiler.destroy();
  assert.equal(detiler.isDestroyed, true);
});

// ---------------------------------------------------------------------------
// 6. Classic Web Worker VM (double importScripts) + Node CommonJS dual compat
// ---------------------------------------------------------------------------
test('All 6 optimized worker modules support classic Web Worker double importScripts + Node CommonJS export parity', () => {
  const modules = [
    { file: 'draw_pass_state.js', globalKey: 'PlayGta6DrawPassState', cjs: drawPassStateMod },
    { file: 'bind_group_cache.js', globalKey: 'PlayGta6BindGroupCache', cjs: bindGroupCacheMod },
    { file: 'indirect_command_codec.js', globalKey: 'PlayGta6IndirectCommandCodec', cjs: indirectCodecMod },
    { file: 'indirect_draw.js', globalKey: 'PlayGta6IndirectDraw', cjs: indirectDrawMod },
    { file: 'draw_mesh_indirect.js', globalKey: 'PlayGta6DrawMeshIndirect', cjs: drawMeshIndirectMod },
    { file: 'gpu_detiler.js', globalKey: 'PlayGta6GpuDetiler', cjs: gpuDetilerMod },
  ];

  const sandbox = {
    console,
    Math,
    Number,
    Object,
    Array,
    Map,
    Set,
    WeakMap,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigInt,
    RegExp,
    Error,
    TypeError,
    RangeError,
    Reflect,
    Boolean,
    String,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;

  const loadedScripts = [];
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      loadedScripts.push(path.basename(fullPath));
      const code = fs.readFileSync(fullPath, 'utf8');
      vm.runInContext(code, ctx, { filename: fullPath });
    }
  };
  const ctx = vm.createContext(sandbox);

  // First load of all 6 modules (+ indirect_clamp_shaders.js loaded via indirect_draw.js)
  for (const m of modules) {
    assert.doesNotThrow(() => {
      sandbox.importScripts(`./${m.file}`);
    }, `first importScripts('./${m.file}') must succeed`);
  }

  // Second load (double importScripts) must NEVER throw SyntaxError or leak top-level bindings
  for (const m of modules) {
    assert.doesNotThrow(() => {
      sandbox.importScripts(`./${m.file}`);
    }, `second importScripts('./${m.file}') must succeed without re-declaration errors`);
  }

  // Every exported key from Node CommonJS must exist on globalThis.PlayGta6* in the worker VM
  for (const m of modules) {
    const workerApi = sandbox[m.globalKey];
    assert.ok(workerApi && typeof workerApi === 'object', `${m.globalKey} must be attached on worker globalThis`);
    for (const key of Object.keys(m.cjs)) {
      assert.ok(
        key in workerApi,
        `${m.globalKey} missing key '${key}' present in Node CommonJS export of ${m.file}`
      );
    }
  }
});
