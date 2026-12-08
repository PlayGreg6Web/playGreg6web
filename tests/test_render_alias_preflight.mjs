// Unit tests for render-pass alias preflight, layout groupCount masking, and subresource-aware
// cross-draw tracking (#2419 / PR O3).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const preflight = require('../web/workers/wgpu_pass_alias_preflight.js');
const helpers = require('../web/workers/wgpu_pass_alias_helpers.js');
const { installWgpuPassAliasReopenOps } = require('../web/workers/wgpu_pass_alias_reopen_ops.js');

function makeReopenTarget() {
  const proto = {};
  installWgpuPassAliasReopenOps(proto, {
    ...helpers,
    canResolverHandleAliasOnEncoder: () => true,
  });
  const target = Object.create(proto);
  target._scratchReopenResult = { pass: null, aliasRes: null };
  target._scratchUnfixableBefore = new Int32Array(5);
  target._warnedUnfixableTexMask = 0;
  target._reopenSavedVbs = Array.from({ length: 8 }, () => ({ slot: 0, buffer: null, offset: 0, size: 0 }));
  target._reopenSavedExtraVbs = [];
  target._reopenSavedIb = { buffer: null, format: null, offset: 0, size: 0 };
  target._reopenSavedVp = { x: 0, y: 0, w: 0, h: 0, minDepth: 0, maxDepth: 1 };
  target._reopenSavedSc = { x: 0, y: 0, w: 0, h: 0 };
  target._reopenSavedBc = { r: 0, g: 0, b: 0, a: 0 };
  target._scratchSwapchainAttachment = { view: null, loadOp: 'load', storeOp: 'store', clearValue: undefined };
  target._scratchSwapchainPassDesc = { colorAttachments: [target._scratchSwapchainAttachment] };
  target._flushPendingPostPassMerges = () => {};
  target._maybeFlushSubmitChunkAtPassBoundary = () => {};
  target._canReusePassDescScratch = () => false;
  target._sanitizeDynamicOffsetsForGroup = (_p, _r, _id, _d, dyn) => dyn;
  target._passAliasResolutions = 0;
  target._crossDrawPassSplits = 0;
  return target;
}

function makeRenderProcessor({
  activePipelineId = 10,
  groupDescs = [null, null, null, null],
  dynOffsets = [null, null, null, null],
  attachments = [],
  resolverReturn = null,
} = {}) {
  const passes = [];
  const beginRenderPass = () => {
    const pass = {
      ended: false,
      end() { this.ended = true; },
      setPipeline() {},
      setBindGroup() {},
    };
    passes.push(pass);
    return pass;
  };
  const resolverCalls = [];
  const rsExt = {
    pipelineLayoutMeta: new Map([
      [100, { groupCount: 1 }],
      [200, { groupCount: 2 }],
      [400, { groupCount: 4 }],
    ]),
    renderPipelineAutoLayoutMeta: new Map([[30, { id: 30, autoLayoutRemap: true }]]),
  };
  const pipelineMeta = new Map([
    [10, { id: 10, layoutId: 100 }],
    [12, { id: 12, layoutId: 200 }],
    [20, { id: 20, layoutId: 400 }],
    [30, { id: 30, layoutId: 100, autoLayoutRemap: true }],
  ]);
  const ps = {
    encoder: { beginRenderPass },
    activePass: beginRenderPass(),
    activePassKind: 'render',
    activeRenderPassDesc: { colorAttachments: [{ view: { kind: 'GPUTextureView' }, loadOp: 'load', storeOp: 'store' }] },
    activeRenderPassAttachments: attachments,
    activePipelineId,
    activePipeline: { kind: 'GPURenderPipeline' },
    bindGroupStateGen: 1,
    aliasResolvedGen: -1,
    aliasResolvedGroups: 0,
    activeGroupBindGroups: groupDescs.map((d) => (d ? { kind: 'GPUBindGroup' } : null)),
    activeGroupDescs: groupDescs,
    activeGroupDynamicOffsets: dynOffsets,
    renderPassReadTex: new Set(),
    renderPassWriteTex: new Set(),
    renderPassReadBuf: new Set(),
    renderPassWriteBuf: new Set(),
  };
  const processor = {
    _presentState: ps,
    _pipelineMeta: pipelineMeta,
    _passAliasResolver: {
      resolvePassAliases(encoder, descs, dyn, atts) {
        resolverCalls.push({ descs: descs.map((d) => (d ? d.entries.length : 0)), dyn, atts });
        return resolverReturn;
      },
    },
    _getRenderStateExtension: () => rsExt,
    _resetActivePassState() {},
    _recordOpValidationError(_op, err) { throw err; },
    _passSetPipeline() {},
    _passSetBindGroup() {},
  };
  return { processor, ps, passes, resolverCalls };
}

test('activeRenderLayoutGroupCount masks stale groups 2/3 on explicit render pipelines and re-checks on wider layouts', () => {
  const slab = { size: 65536, usage: 0xcc };
  const target = makeReopenTarget();
  const { processor, ps, passes, resolverCalls } = makeRenderProcessor({
    activePipelineId: 10, // layoutId 100 -> groupCount = 1
    groupDescs: [
      { entries: [{ binding: 0, type: 'storage', buffer: slab, offset: 0, size: 4096, isWritableBuffer: true }] },
      null,
      null,
      { entries: [{ binding: 5, type: 'read-only-storage', buffer: slab, offset: 0, size: 4096, isReadOnlyBuffer: true }] },
    ],
  });

  // Single-group render pipeline ignores stale group 3 -> zero splits, zero resolver calls!
  const p1 = target._prepareRenderDrawPassSyncAndAliases(processor);
  assert.strictEqual(p1, passes[0]);
  assert.equal(passes[0].ended, false);
  assert.equal(resolverCalls.length, 0);
  assert.equal(ps.aliasResolvedGroups, 1);

  // Switching to a 4-group render pipeline at the same bindGroupStateGen MUST re-check & split!
  ps.activePipelineId = 20; // layoutId 400 -> groupCount = 4
  const p2 = target._prepareRenderDrawPassSyncAndAliases(processor);
  assert.equal(passes[0].ended, true);
  assert.strictEqual(p2, passes[1]);
  assert.equal(resolverCalls.length, 1);
  assert.deepEqual(resolverCalls[0].descs, [1, 0, 0, 1]);
  assert.equal(ps.aliasResolvedGroups, 4);

  // Auto-layout (30) and unknown (99) pipelines conservatively return 4.
  ps.activePipelineId = 30;
  assert.equal(preflight.activeRenderLayoutGroupCount(processor, ps), 4);
  ps.activePipelineId = 99;
  assert.equal(preflight.activeRenderLayoutGroupCount(processor, ps), 4);
});

test('hasActualRenderAliasConflict skips render-pass split on disjoint writable buffers and respects dynamicOffsets & RO+RW rule', () => {
  const arena = { size: 1 << 20, usage: 0xcc };

  // 1. Disjoint writable storage buffer ranges -> NO pass split!
  {
    const target = makeReopenTarget();
    const { processor, passes, resolverCalls } = makeRenderProcessor({
      activePipelineId: 20,
      groupDescs: [
        {
          entries: [
            { binding: 0, type: 'storage', buffer: arena, offset: 0, size: 4096, isWritableBuffer: true },
            { binding: 1, type: 'storage', buffer: arena, offset: 4096, size: 4096, isWritableBuffer: true },
          ],
        },
        null, null, null,
      ],
    });
    const out = target._prepareRenderDrawPassSyncAndAliases(processor);
    assert.strictEqual(out, passes[0]);
    assert.equal(passes[0].ended, false, 'disjoint writable ranges must NOT end the render pass');
    assert.equal(resolverCalls.length, 0);
  }

  // 2. Dynamic offset shifts slot 0 into slot 1's range -> MUST split & resolve!
  {
    const target = makeReopenTarget();
    const { processor, passes, resolverCalls } = makeRenderProcessor({
      activePipelineId: 20,
      groupDescs: [
        {
          entries: [
            { binding: 0, type: 'storage', buffer: arena, offset: 0, size: 4096, isWritableBuffer: true, hasDynamicOffset: true, dynamicOffsetIndex: 0 },
            { binding: 1, type: 'storage', buffer: arena, offset: 4096, size: 4096, isWritableBuffer: true },
          ],
        },
        null, null, null,
      ],
      dynOffsets: [[2048], null, null, null],
    });
    const out = target._prepareRenderDrawPassSyncAndAliases(processor);
    assert.equal(passes[0].ended, true, 'overlapping range after dynamicOffset MUST split');
    assert.strictEqual(out, passes[1]);
    assert.equal(resolverCalls.length, 1);
  }

  // 3. Read-Only + Writable on same GPUBuffer even with disjoint byte ranges -> MUST split (WebGPU whole-buffer rule)!
  {
    const target = makeReopenTarget();
    const { processor, passes, resolverCalls } = makeRenderProcessor({
      activePipelineId: 20,
      groupDescs: [
        {
          entries: [
            { binding: 0, type: 'storage', buffer: arena, offset: 0, size: 4096, isWritableBuffer: true },
            { binding: 1, type: 'uniform', buffer: arena, offset: 8192, size: 256, isReadOnlyBuffer: true, isUniformBuffer: true },
          ],
        },
        null, null, null,
      ],
    });
    target._prepareRenderDrawPassSyncAndAliases(processor);
    assert.equal(passes[0].ended, true, 'RO+RW on same GPUBuffer must always split');
    assert.equal(resolverCalls.length, 1);
  }

  // 4. Unknown buffer size on two writable bindings -> conservatively returns true!
  const unknownBuf = { usage: 0xcc };
  assert.equal(
    preflight.hasActualRenderAliasConflict(
      [{ entries: [
        { binding: 0, type: 'storage', buffer: unknownBuf, offset: 0, isWritableBuffer: true },
        { binding: 1, type: 'storage', buffer: unknownBuf, offset: 4096, isWritableBuffer: true },
      ] }],
      null, null, 4
    ),
    true
  );
});

test('hasActualRenderAliasConflict skips render-pass split on disjoint texture mips/layers and splits on overlap', () => {
  const tex = { width: 256, height: 256, mipLevelCount: 6, depthOrArrayLayers: 4, format: 'rgba8unorm', dimension: '2d' };

  // Disjoint mips (mip 0 vs mip 1) -> NO split!
  {
    const target = makeReopenTarget();
    const { processor, passes, resolverCalls } = makeRenderProcessor({
      activePipelineId: 20,
      groupDescs: [
        {
          entries: [
            { binding: 0, type: 'storage-texture', texture: tex, textureId: 7, isWritableTexture: true, viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } },
            { binding: 1, type: 'texture', texture: tex, textureId: 7, isSampledTexture: true, viewDesc: { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } },
          ],
        },
        null, null, null,
      ],
    });
    const out = target._prepareRenderDrawPassSyncAndAliases(processor);
    assert.strictEqual(out, passes[0]);
    assert.equal(passes[0].ended, false, 'disjoint mips must NOT split render pass');
    assert.equal(resolverCalls.length, 0);
  }

  // Disjoint array layers (layer 0 vs layer 2) -> NO split!
  {
    const target = makeReopenTarget();
    const { processor, passes, resolverCalls } = makeRenderProcessor({
      activePipelineId: 20,
      groupDescs: [
        {
          entries: [
            { binding: 0, type: 'storage-texture', texture: tex, textureId: 7, isWritableTexture: true, viewDesc: { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 2, arrayLayerCount: 1 } },
            { binding: 1, type: 'texture', texture: tex, textureId: 7, isSampledTexture: true, viewDesc: { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } },
          ],
        },
        null, null, null,
      ],
    });
    const out = target._prepareRenderDrawPassSyncAndAliases(processor);
    assert.strictEqual(out, passes[0]);
    assert.equal(passes[0].ended, false, 'disjoint array layers must NOT split render pass');
    assert.equal(resolverCalls.length, 0);
  }

  // Overlapping subresources (mip 1 write vs full mipchain read) -> MUST split!
  {
    const target = makeReopenTarget();
    const { processor, passes, resolverCalls } = makeRenderProcessor({
      activePipelineId: 20,
      groupDescs: [
        {
          entries: [
            { binding: 0, type: 'storage-texture', texture: tex, textureId: 7, isWritableTexture: true, viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } },
            { binding: 1, type: 'texture', texture: tex, textureId: 7, isSampledTexture: true, viewDesc: {} },
          ],
        },
        null, null, null,
      ],
    });
    target._prepareRenderDrawPassSyncAndAliases(processor);
    assert.equal(passes[0].ended, true, 'overlapping mipchain MUST split');
    assert.equal(resolverCalls.length, 1);
  }
});

test('cross-draw render pass conflict tracking is subresource-aware (mips + layers) and backward-compatible', () => {
  const tex = { width: 128, height: 128, mipLevelCount: 4, depthOrArrayLayers: 4, format: 'rgba8unorm', dimension: '2d' };
  const target = makeReopenTarget();
  const { processor, ps, passes } = makeRenderProcessor({ activePipelineId: 20 });

  const writeMip1Layer0 = [
    { entries: [{ binding: 0, type: 'storage-texture', texture: tex, textureId: 9, isWritableTexture: true, viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } }] },
  ];
  const readMip0Layer0 = [
    { entries: [{ binding: 0, type: 'texture', texture: tex, textureId: 9, isSampledTexture: true, viewDesc: { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } }] },
  ];
  const readMip1Layer2 = [
    { entries: [{ binding: 0, type: 'texture', texture: tex, textureId: 9, isSampledTexture: true, viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 2, arrayLayerCount: 1 } }] },
  ];
  const readMip1Layer0 = [
    { entries: [{ binding: 0, type: 'texture', texture: tex, textureId: 9, isSampledTexture: true, viewDesc: { baseMipLevel: 1, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } }] },
  ];

  // Draw 1 writes (mip 1, layer 0).
  target._recordDrawPassResourceUsages(processor, writeMip1Layer0, false, 4);
  assert.equal(ps.renderPassWriteTex.has(tex), true);

  // Draw 2 reads (mip 0, layer 0) -> disjoint mip -> NO conflict!
  assert.equal(target._hasCrossDrawRenderPassConflict(processor, readMip0Layer0, 4), false);

  // Draw 3 reads (mip 1, layer 2) -> disjoint layer -> NO conflict!
  assert.equal(target._hasCrossDrawRenderPassConflict(processor, readMip1Layer2, 4), false);

  // Draw 4 reads (mip 1, layer 0) -> SAME subresource -> MUST conflict & split!
  assert.equal(target._hasCrossDrawRenderPassConflict(processor, readMip1Layer0, 4), true);

  ps.activeGroupDescs = [readMip1Layer0[0], null, null, null];
  ps.activeGroupBindGroups = [{ kind: 'GPUBindGroup' }, null, null, null];
  ps.bindGroupStateGen = 2;
  const p2 = target._prepareRenderDrawPassSyncAndAliases(processor);
  assert.equal(passes[0].ended, true);
  assert.strictEqual(p2, passes[1]);
  assert.equal(target._crossDrawPassSplits, 1);

  // Immediate read via recordSingleBindGroupReadUsages records subresource range too:
  helpers.clearRenderPassUsageTracking(ps);
  helpers.recordSingleBindGroupReadUsages(processor, ps, readMip0Layer0[0], 1);
  assert.equal(target._hasCrossDrawRenderPassConflict(processor, writeMip1Layer0, 4), false, 'disjoint write after immediate read');
  const writeMip0Layer0 = [
    { entries: [{ binding: 0, type: 'storage-texture', texture: tex, textureId: 9, isWritableTexture: true, viewDesc: { baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 } }] },
  ];
  assert.equal(target._hasCrossDrawRenderPassConflict(processor, writeMip0Layer0, 4), true, 'overlapping write after immediate read');

  // Backward compatibility: manual Set.add without range entries still conservatively conflicts!
  helpers.clearRenderPassUsageTracking(ps);
  ps.renderPassWriteTex.add(tex);
  assert.equal(target._hasCrossDrawRenderPassConflict(processor, readMip0Layer0, 4), true);
});

test('wgpu_pass_alias_preflight.js loads cleanly twice in classic Web Worker VM with zero lexical leaks', () => {
  const vmCtx = vm.createContext({ console });
  vmCtx.self = vmCtx;
  const fullPath = path.resolve(WORKERS_DIR, './wgpu_pass_alias_preflight.js');
  const source = readFileSync(fullPath, 'utf8');
  assert.doesNotThrow(() => {
    vm.runInContext(source, vmCtx, { filename: fullPath });
    vm.runInContext(source, vmCtx, { filename: fullPath });
  });
  assert.ok(vmCtx.PlayGta6WgpuPassAliasPreflight);
  assert.equal(typeof vmCtx.PlayGta6WgpuPassAliasPreflight.hasActualRenderAliasConflict, 'function');
  assert.equal(typeof vmCtx.PlayGta6WgpuPassAliasPreflight.activeRenderLayoutGroupCount, 'function');
  assert.doesNotThrow(() => {
    vm.runInContext('const activeRenderLayoutGroupCount = 1; const hasActualRenderAliasConflict = 2;', vmCtx);
  });
});
