// Unit & integration tests for compute-pass alias preflight, layout-group masking,
// exact alias-mask watermarking (with dynamic-offset sensitivity), and post-split
// empty compute-pass reopen elision (#2419).
import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKERS_DIR = path.resolve(__dirname, '..', 'web', 'workers');

const preflight = require('../web/workers/wgpu_pass_alias_preflight.js');
const fastPath = require('../web/workers/wgpu_pass_bindgroup_fastpath.js');
const helpers = require('../web/workers/wgpu_pass_alias_helpers.js');
const { installWgpuPassAliasReopenOps } = require('../web/workers/wgpu_pass_alias_reopen_ops.js');
const { installWgpuPassDrawOps } = require('../web/workers/wgpu_pass_draw_ops.js');
const { WgpuPassDispatch } = require('../web/workers/wgpu_pass_dispatch.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');

const BUFFER_USAGE_COPY_SRC = 0x04;
const BUFFER_USAGE_COPY_DST = 0x08;
const BUFFER_USAGE_UNIFORM = 0x40;
const BUFFER_USAGE_STORAGE = 0x80;
const BUFFER_USAGE_INDIRECT = 0x100;

function makeComputeTarget() {
  const proto = {};
  const deps = {
    ...helpers,
    BUFFER_USAGE_COPY_SRC,
    BUFFER_USAGE_COPY_DST,
    BUFFER_USAGE_INDIRECT,
    INDIRECT_DISPATCH_BYTES: 12,
    DEFAULT_MAX_DISPATCHES_PER_COMPUTE_PASS: 64,
    canResolverHandleAliasOnEncoder: () => true,
  };
  installWgpuPassAliasReopenOps(proto, deps);
  installWgpuPassDrawOps(proto, deps);
  const target = Object.create(proto);
  Object.assign(target, {
    _flushPendingPostPassMerges() {},
    _maybeFlushSubmitChunkAtPassBoundary: () => false,
    _rebindActiveComputeBindGroups() {},
    _canReusePassDescScratch: () => false,
    _passAliasResolutions: 0,
    _computePassChunkSplits: 0,
    _computePassHasPipeline: true,
    _scratchSavedChunkBgs: [null, null, null, null],
    _scratchSavedChunkDyn: [null, null, null, null],
    _scratchComputePassDesc: { timestampWrites: undefined },
  });
  return target;
}

function makeComputeProcessor({ activeComputePipelineId = 20, groupDescs = [null, null, null, null], dynOffsets = [null, null, null, null], resolverReturn = null } = {}) {
  const passes = [];
  const copies = [];
  const resolverCalls = [];
  const beginComputePass = () => {
    const pass = { ended: false, end() { this.ended = true; } };
    passes.push(pass);
    return pass;
  };
  const rsExt = {
    computePipelineMeta: new Map([[10, { layoutId: 100 }], [12, { layoutId: 200 }], [20, { layoutId: 400 }], [30, { layoutId: 100, autoLayoutRemap: true }]]),
    pipelineLayoutMeta: new Map([[100, { groupCount: 1 }], [200, { groupCount: 2 }], [400, { groupCount: 4 }]]),
  };
  const ps = {
    encoder: {
      beginComputePass,
      copyBufferToBuffer(src, srcOff, dst, dstOff, size) { copies.push({ src, srcOff, dst, dstOff, size }); },
    },
    activePass: beginComputePass(),
    activePassKind: 'compute',
    activePassId: 1,
    computePassIdx: 0,
    computePassHasPipeline: true,
    activeComputePipelineId,
    activeComputePipeline: { kind: 'GPUComputePipeline', destroyed: false },
    bindGroupIdentityGen: 1,
    bindGroupStateGen: 1,
    aliasResolvedGen: -1,
    aliasResolvedGroups: 0,
    activeGroupIds: groupDescs.map((d, idx) => (d ? 100 + idx : 0)),
    activeGroupBindGroups: groupDescs.map((d) => (d ? { kind: 'GPUBindGroup' } : null)),
    activeGroupDescs: groupDescs,
    activeGroupDynamicOffsets: dynOffsets,
    activeRenderPassAttachments: [],
  };
  const processor = {
    device: { createBuffer: (desc) => ({ kind: 'GPUBuffer', size: desc.size, usage: desc.usage, destroyed: false }) },
    _presentState: ps,
    _activePassState: { bindGroups: [null, null, null, null], bindGroupDynamicOffsets: [] },
    _passAliasResolver: {
      resolvePassAliases(_enc, descs, dyn) {
        resolverCalls.push({ descs: descs.map((d) => (d ? d.entries.length : 0)), dyn });
        return resolverReturn;
      },
    },
    _getRenderStateExtension: () => rsExt,
    _endPresentActivePass() { if (ps.activePass) ps.activePass.end(); ps.activePass = null; ps.activePassKind = null; },
    _resetActivePassState() {},
    _recordOpValidationError(_op, err) { throw err; },
    _passSetPipeline() {},
    _resolveShaderHashForPipeline() { return null; },
  };
  return { processor, ps, passes, copies, resolverCalls, rsExt };
}

test('compute preflight skips pass split on disjoint writable buffer ranges and splits on overlap/dynamic-overlap/RO+RW/unknown', () => {
  const arena = { size: 1 << 20, usage: BUFFER_USAGE_STORAGE | BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST };

  // 1. Disjoint RW+RW buffer ranges -> 0 splits, 0 resolvePassAliases calls.
  {
    const target = makeComputeTarget();
    const { processor, ps, passes, resolverCalls } = makeComputeProcessor({
      groupDescs: [
        { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 0, size: 4096, isWritableBuffer: true }] },
        { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 4096, size: 4096, isWritableBuffer: true }] },
        null, null,
      ],
    });
    assert.strictEqual(target._resolveAliasesBeforeComputeDispatch(processor), passes[0]);
    assert.equal(passes[0].ended, false, 'disjoint RW+RW buffer ranges must NOT split compute pass');
    assert.equal(resolverCalls.length, 0);
    assert.equal(ps.aliasResolvedGen, ps.bindGroupStateGen);
    assert.equal(ps.aliasResolvedGroups, 4);
  }

  // 2. Overlapping RW+RW buffer ranges -> MUST split & resolve.
  {
    const target = makeComputeTarget();
    const { processor, passes, resolverCalls } = makeComputeProcessor({
      groupDescs: [
        { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 0, size: 4096, isWritableBuffer: true }] },
        { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 2048, size: 4096, isWritableBuffer: true }] },
        null, null,
      ],
    });
    const out = target._resolveAliasesBeforeComputeDispatch(processor);
    assert.equal(passes[0].ended, true, 'overlapping RW+RW ranges MUST split compute pass');
    assert.strictEqual(out, passes[1]);
    assert.equal(resolverCalls.length, 1);
  }

  // 3. Dynamic offset shifts initially-disjoint RW+RW into overlap -> MUST split & resolve.
  {
    const target = makeComputeTarget();
    const { processor, ps, passes, resolverCalls } = makeComputeProcessor({
      groupDescs: [
        { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 0, size: 4096, isWritableBuffer: true, hasDynamicOffset: true, dynamicOffsetIndex: 0 }] },
        { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 4096, size: 4096, isWritableBuffer: true }] },
        null, null,
      ],
      dynOffsets: [[0], null, null, null],
    });
    assert.strictEqual(target._resolveAliasesBeforeComputeDispatch(processor), passes[0]);
    assert.equal(passes[0].ended, false);
    assert.equal(resolverCalls.length, 0);

    ps.activeGroupDynamicOffsets[0] = [2048];
    ps.bindGroupStateGen += 1;
    const out2 = target._resolveAliasesBeforeComputeDispatch(processor);
    assert.equal(passes[0].ended, true, 'dynamic offset shifting into overlap MUST split');
    assert.strictEqual(out2, passes[1]);
    assert.equal(resolverCalls.length, 1);
  }

  // 4. RO + RW on same GPUBuffer even with disjoint ranges -> MUST split (WebGPU whole-buffer rule).
  {
    const target = makeComputeTarget();
    const { processor, passes, resolverCalls } = makeComputeProcessor({
      groupDescs: [
        { entries: [{ binding: 0, type: 'read-only-storage', buffer: arena, offset: 0, size: 256, isReadOnlyBuffer: true }] },
        { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 8192, size: 256, isWritableBuffer: true }] },
        null, null,
      ],
    });
    target._resolveAliasesBeforeComputeDispatch(processor);
    assert.equal(passes[0].ended, true, 'RO+RW on same GPUBuffer must always split');
    assert.equal(resolverCalls.length, 1);
  }

  // 5. Unknown buffer size on RW+RW -> conservatively returns true.
  const unknownBuf = { usage: BUFFER_USAGE_STORAGE };
  assert.equal(
    preflight.hasActualComputeAliasConflict(
      [{ entries: [
        { binding: 0, type: 'storage', buffer: unknownBuf, offset: 0, isWritableBuffer: true },
        { binding: 1, type: 'storage', buffer: unknownBuf, offset: 4096, isWritableBuffer: true },
      ] }],
      null, 4
    ),
    true
  );
});

test('compute preflight skips pass split on disjoint texture mips/layers (mip-chain downsample) and splits on overlap', () => {
  const tex = { width: 512, height: 512, mipLevelCount: 8, depthOrArrayLayers: 4, format: 'rgba16float', dimension: '2d' };
  const makeCase = (entries) => {
    const target = makeComputeTarget();
    const fx = makeComputeProcessor({ groupDescs: [{ entries }, null, null, null] });
    const out = target._resolveAliasesBeforeComputeDispatch(fx.processor);
    return { ...fx, out };
  };

  // Disjoint mips (sampled mip 0 + writable storage-texture mip 1) -> 0 splits.
  const c1 = makeCase([
    { binding: 0, type: 'texture', texture: tex, textureId: 42, isSampledTexture: true, viewDesc: { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } },
    { binding: 1, type: 'storage-texture', texture: tex, textureId: 42, isWritableTexture: true, viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } },
  ]);
  assert.strictEqual(c1.out, c1.passes[0]);
  assert.equal(c1.passes[0].ended, false, 'compute mip-chain downsample must NOT split compute pass');
  assert.equal(c1.resolverCalls.length, 0);

  // Disjoint array layers on two writable storage textures -> 0 splits.
  const c2 = makeCase([
    { binding: 0, type: 'storage-texture', texture: tex, textureId: 42, isWritableTexture: true, viewDesc: { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } },
    { binding: 1, type: 'storage-texture', texture: tex, textureId: 42, isWritableTexture: true, viewDesc: { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 2, arrayLayerCount: 1 } },
  ]);
  assert.strictEqual(c2.out, c2.passes[0]);
  assert.equal(c2.passes[0].ended, false);
  assert.equal(c2.resolverCalls.length, 0);

  // Overlapping RW+RW storage textures (same mip & layer) -> MUST split.
  const c3 = makeCase([
    { binding: 0, type: 'storage-texture', texture: tex, textureId: 42, isWritableTexture: true, viewDesc: { baseMipLevel: 2, mipLevelCount: 1, baseArrayLayer: 1, arrayLayerCount: 1 } },
    { binding: 1, type: 'storage-texture', texture: tex, textureId: 42, isWritableTexture: true, viewDesc: { baseMipLevel: 2, mipLevelCount: 1, baseArrayLayer: 1, arrayLayerCount: 1 } },
  ]);
  assert.equal(c3.passes[0].ended, true, 'overlapping RW+RW storage textures MUST split');
  assert.equal(c3.resolverCalls.length, 1);
});

test('layout-group masking protects compute watermark, indirect dispatch alias check, and ensurePresentComputePass from stale group >= groupCount', () => {
  const slab = { size: 65536, usage: BUFFER_USAGE_STORAGE | BUFFER_USAGE_INDIRECT | BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST };
  const target = makeComputeTarget();
  const { processor, ps, passes, copies, resolverCalls } = makeComputeProcessor({
    activeComputePipelineId: 10, // layoutId 100 -> groupCount = 1
    groupDescs: [
      { entries: [{ binding: 0, type: 'storage', buffer: slab, offset: 0, size: 4096, isWritableBuffer: true }] },
      null, null,
      { entries: [{ binding: 5, type: 'read-only-storage', buffer: slab, offset: 0, size: 4096, isReadOnlyBuffer: true }] },
    ],
  });

  // 1. Stale group 3 does not pollute compute watermark alias mask.
  target._resolveAliasesBeforeComputeDispatch(processor);
  assert.equal(ps.activeComputeLayoutGroups, 1);
  assert.equal(ps.activeComputeLayoutPipelineId, 10);
  ps.verifiedComputePass = ps.activePass;
  ps.verifiedComputePassId = ps.activePassId;
  ps.verifiedComputePipe = ps.activeComputePipeline;
  fastPath.stampComputeDispatchWatermarkFast(
    ps, ps.activePass, ps.activeComputePipeline, null,
    helpers.detectPotentialPassAliasMask, helpers.populateActiveAliasGroupDescs
  );
  assert.equal(ps.lastWatermarkComputeAliasMask, 0);

  fastPath.recordActiveGroupSlotWithIdentity(
    ps, 0, ps.activeGroupIds[0], ps.activeGroupBindGroups[0], ps.activeGroupDescs[0], [256], () => true, null
  );
  assert.strictEqual(ps.verifiedComputePass, ps.activePass, 'verifiedComputePass stays intact on dynamic-offset update');

  // 2. _resolveIndirectBufferAliasForComputeDispatch ignores stale group 3 holding writable indirectBuf.
  const indirectBuf = { size: 4096, usage: BUFFER_USAGE_INDIRECT | BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST };
  ps.activeGroupDescs = [
    { entries: [{ binding: 0, type: 'uniform', buffer: slab, offset: 0, size: 256, isReadOnlyBuffer: true }] },
    null, null,
    { entries: [{ binding: 1, type: 'storage', buffer: indirectBuf, offset: 0, size: 256, isWritableBuffer: true }] },
  ];
  assert.equal(target._resolveIndirectBufferAliasForComputeDispatch(processor, indirectBuf, 0, null), null);
  assert.equal(copies.length, 0);
  assert.equal(passes[0].ended, false);

  ps.activeComputePipelineId = 20; // 4-group pipeline DOES conflict with group 3 writable indirectBuf
  const indResActive = target._resolveIndirectBufferAliasForComputeDispatch(processor, indirectBuf, 0, null);
  assert.ok(indResActive && indResActive.pass && indResActive.buffer !== indirectBuf);
  assert.equal(copies.length, 1);
  assert.equal(passes[0].ended, true);

  // 3. ensurePresentComputePass respects pipelineIdHint groupCount & exact preflight.
  ps.activePass = null; ps.activePassKind = null; ps.activeComputePipelineId = 20;
  ps.activeGroupDescs = [
    { entries: [{ binding: 0, type: 'storage', buffer: slab, offset: 0, size: 4096, isWritableBuffer: true }] },
    null, null,
    { entries: [{ binding: 5, type: 'read-only-storage', buffer: slab, offset: 0, size: 4096, isReadOnlyBuffer: true }] },
  ];
  resolverCalls.length = 0;
  assert.ok(target.ensurePresentComputePass(processor, 10));
  assert.equal(resolverCalls.length, 0, 'ensurePresentComputePass(hint=10) ignores stale group 3');
  assert.equal(ps.aliasResolvedGroups, 1);

  ps.activePass = null; ps.activePassKind = null;
  ps.activeGroupDescs = [
    { entries: [{ binding: 0, type: 'storage', buffer: slab, offset: 0, size: 4096, isWritableBuffer: true }] },
    { entries: [{ binding: 0, type: 'storage', buffer: slab, offset: 4096, size: 4096, isWritableBuffer: true }] },
    null, null,
  ];
  assert.ok(target.ensurePresentComputePass(processor, 12));
  assert.equal(resolverCalls.length, 0, 'ensurePresentComputePass skips resolvePassAliases on disjoint RW+RW buffers');
  assert.equal(ps.aliasResolvedGroups, 2);
});

test('watermark dynamic-offset soundness: static disjoint RW+RW & disjoint mips keep watermark=0; dynamic RW+RW invalidates & re-checks', () => {
  const arena = { size: 65536, usage: BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST };
  const ubo = { size: 4096, usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST };
  const tex = { width: 128, height: 128, mipLevelCount: 4, depthOrArrayLayers: 1, format: 'rgba8unorm', dimension: '2d' };

  // A. Static disjoint RW+RW + unrelated dynamic uniform -> mask 0.
  const staticDescs = [
    { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 0, size: 4096, isWritableBuffer: true }] },
    { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 4096, size: 4096, isWritableBuffer: true }] },
    { entries: [{ binding: 0, type: 'uniform', buffer: ubo, offset: 0, size: 256, isReadOnlyBuffer: true, hasDynamicOffset: true, dynamicOffsetIndex: 0 }] },
    null,
  ];
  assert.equal(preflight.analyzeActualAliasConflictMask(staticDescs, [null, null, [0], null], null, 4), 0);
  const psStatic = { activeGroupBindGroups: [{}, {}, {}, null], activeGroupDescs: staticDescs, activeGroupDynamicOffsets: [null, null, [0], null] };
  assert.equal(fastPath.computeActiveGroupsAliasMask(psStatic, false, helpers.detectPotentialPassAliasMask, null, helpers.populateActiveAliasGroupDescs, 4), 0);

  // B. Disjoint texture mips + unrelated dynamic uniform -> mask 0.
  const mipDescs = [{
    entries: [
      { binding: 0, type: 'texture', texture: tex, textureId: 7, isSampledTexture: true, viewDesc: { baseMipLevel: 0, mipLevelCount: 1 } },
      { binding: 1, type: 'storage-texture', texture: tex, textureId: 7, isWritableTexture: true, viewDesc: { baseMipLevel: 1, mipLevelCount: 1 } },
      { binding: 2, type: 'uniform', buffer: ubo, offset: 0, size: 256, isReadOnlyBuffer: true, hasDynamicOffset: true, dynamicOffsetIndex: 0 },
    ],
  }, null, null, null];
  assert.equal(preflight.analyzeActualAliasConflictMask(mipDescs, [[0], null, null, null], null, 1), 0);

  // C. Disjoint render attachment mip (mip 0) vs sampled mip 1 -> mask 0.
  const attDescs = [{ entries: [{ binding: 0, type: 'texture', texture: tex, textureId: 7, isSampledTexture: true, viewDesc: { baseMipLevel: 1, mipLevelCount: 1 } }] }, null, null, null];
  const att0 = [{ texture: tex, textureId: 7, isColor: true, baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }];
  assert.equal(preflight.analyzeActualAliasConflictMask(attDescs, null, att0, 1), 0);

  // D. Disjoint RW+RW with a dynamic offset -> no split now, but bit 16 forces re-preflight on offset change.
  const dynRwDescs = [
    { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 0, size: 256, isWritableBuffer: true, hasDynamicOffset: true, dynamicOffsetIndex: 0 }] },
    { entries: [{ binding: 0, type: 'storage', buffer: arena, offset: 4096, size: 256, isWritableBuffer: true }] },
    null, null,
  ];
  assert.equal(preflight.hasActualComputeAliasConflict(dynRwDescs, [[0], null, null, null], 2), false);
  assert.equal(preflight.analyzeActualAliasConflictMask(dynRwDescs, [[0], null, null, null], null, 2), 16);

  const { processor, ps, passes, resolverCalls } = makeComputeProcessor({ activeComputePipelineId: 12, groupDescs: dynRwDescs, dynOffsets: [[0], null, null, null] });
  ps.verifiedComputePass = ps.activePass; ps.verifiedComputePassId = ps.activePassId; ps.verifiedComputePipe = ps.activeComputePipeline;
  const target = makeComputeTarget();
  target._resolveAliasesBeforeComputeDispatch(processor);
  fastPath.stampComputeDispatchWatermarkFast(ps, ps.activePass, ps.activeComputePipeline, null, helpers.detectPotentialPassAliasMask, helpers.populateActiveAliasGroupDescs);
  assert.equal(ps.lastWatermarkComputeAliasMask, 16);

  // Offset 256 (still disjoint) -> clears watermark, O(1) preflight runs, 0 splits.
  fastPath.recordActiveGroupSlotWithIdentity(ps, 0, ps.activeGroupIds[0], ps.activeGroupBindGroups[0], ps.activeGroupDescs[0], [256], () => true, null);
  assert.equal(ps.verifiedComputePass, null);
  assert.strictEqual(target._resolveAliasesBeforeComputeDispatch(processor), passes[0]);
  assert.equal(passes[0].ended, false);
  assert.equal(resolverCalls.length, 0);

  // Offset 4096 (now overlaps) -> MUST split & resolve.
  fastPath.recordActiveGroupSlotWithIdentity(ps, 0, ps.activeGroupIds[0], ps.activeGroupBindGroups[0], ps.activeGroupDescs[0], [4096], () => true, null);
  const splitPass = target._resolveAliasesBeforeComputeDispatch(processor);
  assert.equal(passes[0].ended, true);
  assert.strictEqual(splitPass, passes[1]);
  assert.equal(resolverCalls.length, 1);
});

test('_noteComputeDispatchAndMaybeSplitPass skips empty 0-dispatch compute reopen on non-compute/EOF nextCmd and preserves #3334 rebind on compute nextCmd', () => {
  function makeSplitFixture() {
    const guestBg = { label: 'guest-g0' }, aliasBg = { label: 'alias-g0' }, guestBg1 = { label: 'guest-g1' }, pipe = { label: 'pipe' };
    const dispatch = new WgpuPassDispatch();
    const rebinds = [];
    let beginCount = 0;
    dispatch._rebindActiveComputeBindGroups = (_p, _pass, _rs, remapped, remappedDyn) => {
      rebinds.push({ remapped: remapped ? remapped.slice() : null, dyn: remappedDyn ? remappedDyn.map((d) => (d ? Array.from(d) : null)) : null });
    };
    dispatch._flushPendingPostPassMerges = () => {};
    dispatch._maybeFlushSubmitChunkAtPassBoundary = () => false;
    dispatch._computePassHasPipeline = true;
    const activePassState = {
      bindGroups: [aliasBg, guestBg1, null, null],
      bindGroupDynamicOffsets: [{ count: 2, values: [0, 256] }, { count: 1, values: [512] }, { count: 0, values: [] }, { count: 0, values: [] }],
    };
    const initialPass = { ended: false, end() { this.ended = true; } };
    const processor = {
      _maxDispatchesPerComputePass: 1,
      _activePassState: activePassState,
      _presentState: {
        allowMidFrameSubmitSplit: true, activePass: initialPass, activePassKind: 'compute',
        encoder: { beginComputePass() { beginCount += 1; return { ended: false, end() { this.ended = true; } }; } },
        activeComputePipeline: pipe, activeComputePipelineId: 7, computePassHasPipeline: true,
        activeGroupBindGroups: [guestBg, guestBg1, null, null], activeGroupDynamicOffsets: [[3455232, 256], [512], null, null],
      },
      _resetActivePassState() { for (const d of activePassState.bindGroupDynamicOffsets) d.count = 0; activePassState.bindGroups.fill(null); },
      _passSetPipeline() {},
      _recordOpValidationError(op, err) { throw new Error(`${op}: ${err}`); },
    };
    return { dispatch, processor, rebinds, initialPass, aliasBg, guestBg1, getBeginCount: () => beginCount };
  }

  for (const nextCmd of [
    undefined, null, { type: 'copyBuffer' }, { type: 'copyTexture' }, { type: 'clearTexture' },
    { type: 'readback' }, { type: 'present' }, { type: 'beginRenderPass' }, { type: 'beginExtensionRenderPass' },
    { type: 'endRenderPass' }, { type: 'renderState', _wgpuMeta: { kind: 'beginRenderPass' } },
    { type: 'renderState', _wgpuMeta: { kind: 'readbackBuffer' } },
  ]) {
    const f = makeSplitFixture();
    assert.equal(f.dispatch._noteComputeDispatchAndMaybeSplitPass(f.processor, null, nextCmd), true);
    assert.equal(f.initialPass.ended, true);
    assert.equal(f.getBeginCount(), 0, `must NOT open empty compute pass before ${JSON.stringify(nextCmd)}`);
    assert.equal(f.rebinds.length, 0);
    assert.equal(f.processor._presentState.activePass, null);
    assert.equal(f.dispatch._computePassChunkSplits, 1);
  }

  // Also works via processor._hasNextReplayCmd / processor._nextReplayCmd hint.
  {
    const f = makeSplitFixture();
    f.processor._hasNextReplayCmd = true;
    f.processor._nextReplayCmd = { type: 'copyBuffer' };
    assert.equal(f.dispatch._noteComputeDispatchAndMaybeSplitPass(f.processor, null), true);
    assert.equal(f.getBeginCount(), 0);
    assert.equal(f.rebinds.length, 0);
  }

  for (const nextCmd of [
    { type: 'dispatchCompute' }, { type: 'dispatchIndirect' }, { type: 'setComputePipeline' },
    { type: 'setBindGroup' }, { type: 'renderState', _wgpuMeta: { kind: 'setBindGroup2' } },
  ]) {
    const f = makeSplitFixture();
    assert.equal(f.dispatch._noteComputeDispatchAndMaybeSplitPass(f.processor, null, nextCmd), true);
    assert.equal(f.getBeginCount(), 1, `must reopen compute pass before ${JSON.stringify(nextCmd)}`);
    assert.equal(f.rebinds.length, 1);
    assert.strictEqual(f.rebinds[0].remapped[0], f.aliasBg);
    assert.strictEqual(f.rebinds[0].remapped[1], f.guestBg1);
    assert.deepEqual(f.rebinds[0].dyn, [[0, 256], null, null, null]);
  }
});

test('end-to-end WgpuCommandProcessor compute pass keeps watermark intact with stale group 3 and changing dynamic offsets', () => {
  const encodePacket = (opcode, payloadBytes, write) => {
    const buf = new ArrayBuffer(8 + payloadBytes);
    const view = new DataView(buf);
    view.setUint16(0, opcode, true);
    view.setUint32(4, payloadBytes, true);
    if (write) write(view, 8);
    return new Uint8Array(buf);
  };
  let nextId = 1, computePassesOpened = 0;
  const makePass = (kind) => ({ kind, id: nextId++, setPipeline() {}, setBindGroup() {}, draw() {}, dispatchWorkgroups() {}, end() {} });
  const device = {
    features: new Set(),
    limits: { maxBindGroups: 4, minUniformBufferOffsetAlignment: 256, minStorageBufferOffsetAlignment: 256 },
    queue: { submit() {}, writeBuffer() {}, writeTexture() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer: (d) => ({ kind: 'GPUBuffer', id: nextId++, size: d.size, usage: d.usage, destroyed: false, destroy() { this.destroyed = true; } }),
    createTexture: (d) => {
      const t = { kind: 'GPUTexture', id: nextId++, desc: d, width: d.size?.width || 4, height: d.size?.height || 4, depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1, format: d.format || 'rgba8unorm', dimension: '2d', usage: d.usage || 0, destroyed: false, createView: () => ({ kind: 'GPUTextureView', id: nextId++, texture: t }), destroy() { this.destroyed = true; } };
      return t;
    },
    createBindGroupLayout: (d) => ({ kind: 'GPUBindGroupLayout', id: nextId++, entries: d.entries || [] }),
    createPipelineLayout: (d) => ({ kind: 'GPUPipelineLayout', id: nextId++, bindGroupLayouts: d.bindGroupLayouts || [] }),
    createBindGroup: (d) => ({ kind: 'GPUBindGroup', id: nextId++, desc: d, layout: d.layout, destroyed: false }),
    createComputePipeline: (d) => ({ kind: 'GPUComputePipeline', id: nextId++, desc: d, destroyed: false }),
    createCommandEncoder: () => ({
      copyBufferToBuffer() {}, copyTextureToTexture() {},
      beginRenderPass: () => makePass('render'),
      beginComputePass: () => { computePassesOpened += 1; return makePass('compute'); },
      finish: () => ({ kind: 'GPUCommandBuffer' }),
    }),
  };
  const swapTex = device.createTexture({ size: { width: 64, height: 64 }, format: 'bgra8unorm', usage: 0x10 });
  const proc = new WgpuCommandProcessor(device, { getCurrentTexture: () => swapTex, canvas: { width: 64, height: 64 } }, {
    enableShaderFallback: false, enableAsyncPipelines: false, requireNonBlackFrame: false, logger: null,
  });
  const rsExt = installRenderStatePackets(proc, { elideRedundantState: true });
  const slab = device.createBuffer({ size: 8192, usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST });
  proc.buffers.set(1, slab);

  proc.executeCommandBuffer(encodePacket(OPCODES.CREATE_BIND_GROUP_LAYOUT, 48, (v, o) => {
    v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true);
    v.setUint32(o + 24, 0, true); v.setUint32(o + 28, 7, true); v.setUint8(o + 32, 0); v.setUint8(o + 33, 0); v.setUint8(o + 35, 1);
  }));
  proc.executeCommandBuffer(encodePacket(OPCODES.CREATE_BIND_GROUP_LAYOUT, 48, (v, o) => {
    v.setUint32(o, 2, true); v.setUint32(o + 4, 1, true);
    v.setUint32(o + 24, 0, true); v.setUint32(o + 28, 7, true); v.setUint8(o + 32, 0); v.setUint8(o + 33, 1);
  }));
  proc.executeCommandBuffer(encodePacket(OPCODES.CREATE_PIPELINE_LAYOUT, 28, (v, o) => {
    v.setUint32(o, 10, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 24, 1, true);
  }));
  proc.executeCommandBuffer(encodePacket(OPCODES.CREATE_BIND_GROUP2, 64, (v, o) => {
    v.setUint32(o, 50, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true);
    v.setUint32(o + 16, 0, true); v.setUint32(o + 20, 0, true); v.setUint32(o + 24, 1, true); v.setUint32(o + 40, 256, true);
  }));
  proc.executeCommandBuffer(encodePacket(OPCODES.CREATE_BIND_GROUP2, 64, (v, o) => {
    v.setUint32(o, 51, true); v.setUint32(o + 4, 2, true); v.setUint32(o + 8, 1, true);
    v.setUint32(o + 16, 0, true); v.setUint32(o + 20, 0, true); v.setUint32(o + 24, 1, true); v.setUint32(o + 40, 256, true);
  }));
  const cPipe = device.createComputePipeline({ layout: rsExt.pipelineLayouts.get(10) });
  proc.computePipelines.set(7, cPipe);
  rsExt.computePipelineMeta.set(7, { layoutId: 10, autoLayoutRemap: false });

  let verifyCalls = 0;
  const origVerify = proc._passDispatch._verifyComputePassBindGroupsBeforeDispatch;
  proc._passDispatch._verifyComputePassBindGroupsBeforeDispatch = function (...args) { verifyCalls += 1; return origVerify.apply(this, args); };

  const sbg2 = (g, id, offs) => encodePacket(OPCODES.SET_BIND_GROUP2, 16 + offs.length * 4, (v, o) => {
    v.setUint32(o, g, true); v.setUint32(o + 4, id, true); v.setUint32(o + 8, offs.length, true);
    for (let i = 0; i < offs.length; i += 1) v.setUint32(o + 16 + i * 4, offs[i], true);
  });
  const disp = () => encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); });

  proc.executeCommandBuffer(encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 7, true)));
  proc.executeCommandBuffer(sbg2(3, 51, [])); // stale group 3 holds conflicting RW slab
  proc.executeCommandBuffer(sbg2(0, 50, [0]));
  proc.executeCommandBuffer(disp());
  proc.executeCommandBuffer(sbg2(0, 50, [256]));
  proc.executeCommandBuffer(disp());
  proc.executeCommandBuffer(sbg2(0, 50, [512]));
  proc.executeCommandBuffer(disp());
  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

  assert.equal(computePassesOpened, 1, 'stale group 3 must NOT cause any compute pass splits');
  assert.equal(verifyCalls, 1, 'compute watermark must survive dynamic-offset updates despite stale group 3');
  assert.equal(proc._passDispatch._passAliasResolutions, 0, '0 resolvePassAliases calls on stale group 3');
  proc.destroy();
});

test('classic Web Worker VM loads all updated modules cleanly with zero syntax/export regressions', () => {
  const ctx = vm.createContext({ console });
  ctx.self = ctx; ctx.globalThis = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const base = path.basename(String(rel));
      vm.runInContext(readFileSync(path.join(WORKERS_DIR, base), 'utf8'), ctx, { filename: base });
    }
  };
  ctx.importScripts('./wgpu_pass_alias_preflight.js', './wgpu_pass_bindgroup_fastpath.js', './wgpu_pass_alias_reopen_ops.js', './wgpu_pass_draw_ops.js');
  assert.equal(typeof ctx.PlayGta6WgpuPassAliasPreflight.hasActualComputeAliasConflict, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassAliasPreflight.analyzeActualAliasConflictMask, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassAliasPreflight.activeComputeLayoutGroupCount, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassAliasPreflight.shouldSkipPostSplitComputeReopen, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassBindGroupFastPath.computeActiveGroupsAliasMask, 'function');
});
