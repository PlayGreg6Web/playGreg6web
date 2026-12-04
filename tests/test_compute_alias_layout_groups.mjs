// #2419: the compute alias check before a dispatch looks only at the bind groups in the active
// pipeline's layout (a dispatch's WebGPU usage scope), so a group-3 slice left bound by a consumer
// does not split the pass for the runtime's single-group ro_pack copy / st_spill scatter dispatch.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { installWgpuPassAliasReopenOps } = require('../web/workers/wgpu_pass_alias_reopen_ops.js');
const helpers = require('../web/workers/wgpu_pass_alias_helpers.js');

function makeTarget() {
  const proto = {};
  installWgpuPassAliasReopenOps(proto, {
    ...helpers,
    canResolverHandleAliasOnEncoder: () => true,
  });
  const target = Object.create(proto);
  target._flushPendingPostPassMerges = () => {};
  target._maybeFlushSubmitChunkAtPassBoundary = () => {};
  target._rebindActiveComputeBindGroups = () => {};
  target._passAliasResolutions = 0;
  return target;
}

function makeProcessor() {
  const slab = { size: 16 << 20, usage: 0xcc };
  const passes = [];
  const beginPass = () => {
    const pass = { ended: false, end() { this.ended = true; } };
    passes.push(pass);
    return pass;
  };
  const resolverCalls = [];
  const rsExt = {
    computePipelineMeta: new Map([
      [10, { layoutId: 100 }], // slab copy: group 0 only
      [20, { layoutId: 200 }], // consumer: groups 0..3
      [30, { layoutId: 100, autoLayoutRemap: true }],
    ]),
    pipelineLayoutMeta: new Map([
      [100, { groupCount: 1 }],
      [200, { groupCount: 4 }],
    ]),
  };
  const ps = {
    encoder: { beginComputePass: beginPass },
    activePass: beginPass(),
    activePassKind: 'compute',
    bindGroupStateGen: 1,
    aliasResolvedGen: -1,
    activeComputePipelineId: 10,
    activeGroupBindGroups: [{}, null, null, {}],
    activeGroupDescs: [
      { entries: [{ binding: 2, type: 'storage', buffer: slab, offset: 0, size: 4096, isWritableBuffer: true }] },
      null,
      null,
      { entries: [{ binding: 5, type: 'read-only-storage', buffer: slab, offset: 0, size: 4096, isReadOnlyBuffer: true }] },
    ],
  };
  const processor = {
    _presentState: ps,
    _passAliasResolver: {
      resolvePassAliases(encoder, descs) {
        resolverCalls.push(descs.map((d) => (d ? d.entries.length : 0)));
        return null;
      },
    },
    _getRenderStateExtension: () => rsExt,
    _resetActivePassState() {},
    _recordOpValidationError(op, err) {
      throw err;
    },
    _passSetPipeline() {},
  };
  return { processor, ps, passes, resolverCalls };
}

test('group left bound past a single-group layout does not split the pass', () => {
  const target = makeTarget();
  const { processor, ps, passes, resolverCalls } = makeProcessor();
  const pass = target._resolveAliasesBeforeComputeDispatch(processor);
  assert.equal(pass, passes[0]);
  assert.equal(passes[0].ended, false);
  assert.equal(resolverCalls.length, 0);
  assert.equal(ps.aliasResolvedGroups, 1);
  assert.equal(ps.activeGroupDescs[3].entries.length, 1, 'the bound groups themselves are untouched');
});

test('switching to a pipeline that uses more groups re-checks at the same bind-group state', () => {
  const target = makeTarget();
  const { processor, ps, passes, resolverCalls } = makeProcessor();
  target._resolveAliasesBeforeComputeDispatch(processor);
  ps.activeComputePipelineId = 20;
  target._resolveAliasesBeforeComputeDispatch(processor);
  assert.equal(resolverCalls.length, 1);
  assert.deepEqual(resolverCalls[0], [1, 0, 0, 1], 'all four groups reach the resolver');
  assert.equal(passes[0].ended, true);
  assert.equal(ps.aliasResolvedGroups, 4);
  // Back to the single-group pipeline: the four-group check already covers it.
  ps.activeComputePipelineId = 10;
  target._resolveAliasesBeforeComputeDispatch(processor);
  assert.equal(resolverCalls.length, 1);
});

test('auto-layout and unknown pipelines keep the all-groups check', () => {
  for (const id of [30, 99]) {
    const target = makeTarget();
    const { processor, ps, resolverCalls } = makeProcessor();
    ps.activeComputePipelineId = id;
    target._resolveAliasesBeforeComputeDispatch(processor);
    assert.equal(resolverCalls.length, 1, `pipeline ${id}`);
  }
});
