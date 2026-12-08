// #2419: lazy texture-twin refresh (web/workers/wgpu_twin_lazy_refresh.js). Synthetic command
// streams run once with the eager refresh (copy every dirty twin at each pass begin) and once lazy
// (copy only before a draw / dispatch that reads the twin), comparing copy passes and what each
// read sees.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { TextureTwinManager } = require('../web/workers/wgpu_texture_twins.js');
const { resolveTwinLazy, installIfEnabled } = require('../web/workers/wgpu_twin_lazy_refresh.js');
const { installWgpuPassAliasReopenOps } = require('../web/workers/wgpu_pass_alias_reopen_ops.js');
const helpers = require('../web/workers/wgpu_pass_alias_helpers.js');

const SRC = 7;

function makeDevice() {
  let handle = 0;
  return {
    features: new Set(['float32-filterable']),
    createTexture(desc) {
      const tex = {
        handle: ++handle,
        format: desc.format,
        dimension: desc.dimension || '2d',
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: 1,
        usage: desc.usage,
        destroyed: false,
        createView: (d) => ({ kind: 'GPUTextureView', texture: tex, desc: d || {} }),
        destroy() { this.destroyed = true; },
      };
      return tex;
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createBindGroup: (d) => ({ desc: d }),
  };
}

/** Encoder whose passes land in `log`; twin copy passes are the ones that set a pipeline. */
function makeEncoder(log) {
  const pass = (kind, desc) => {
    const p = {
      kind,
      desc,
      copy: false,
      draws: 0,
      ended: false,
      setPipeline() { this.copy = kind === 'render'; },
      setBindGroup() {},
      draw() { this.draws += 1; },
      end() { this.ended = true; },
    };
    log.push(p);
    return p;
  };
  return {
    beginRenderPass: (desc) => pass('render', desc),
    beginComputePass: (desc) => pass('compute', desc),
  };
}

/**
 * Mini worker: `begin` refreshes twins then marks the pass's written textures (like
 * beginExtensionRenderPass), a `draw` that reads the twin runs the lazy read check first and
 * splits the pass around the copies (like _prepareRenderDrawPassSyncAndAliases).
 */
function makeWorld(lazyOn) {
  const device = makeDevice();
  const twins = new TextureTwinManager(device);
  const processor = { _textureTwins: twins };
  const lazy = lazyOn ? installIfEnabled(processor, '1') : null;
  const log = [];
  const enc = makeEncoder(log);
  const depth = device.createTexture({ format: 'depth32float', size: { width: 8, height: 8 }, usage: 0x04 | 0x10 });
  const view = twins.getOrCreateTwinView(SRC, depth, null, {}, 'float');
  assert.ok(view, 'depth twin view');
  const entry = twins._depthTwinSources.get(SRC);
  let srcWrites = 0;
  let copiedAt = -1;
  const refreshDepth = twins._refreshDepthEntry;
  twins._refreshDepthEntry = function (e, ...rest) {
    const ok = refreshDepth.call(this, e, ...rest);
    if (ok) copiedAt = srcWrites;
    return ok;
  };
  const ps = { bindGroupStateGen: 0 };
  const reads = [];
  let pass = null;
  const run = (stream) => {
    for (const op of stream) {
      if (op === 'end') {
        pass.end();
        pass = null;
      } else if (op === 'read') {
        ps.bindGroupStateGen += 1;
        const descs = [{ entries: [{ isTwinView: true, boundResource: view }] }];
        if (lazy && lazy.needsReadRefresh(ps, descs, 1)) {
          pass.end();
          lazy.betweenFn(enc);
          pass = enc.beginRenderPass({ guest: true, reopen: true });
          lazy.stats.readSplits += 1;
        }
        pass.draw();
        reads.push(copiedAt);
      } else if (op === 'copy') {
        srcWrites += 1;
        twins.markTextureWritten(SRC);
      } else {
        // 'begin' (other target) or 'beginW' (writes the twin source)
        twins.refreshPendingTwins(enc);
        pass = enc.beginRenderPass({ guest: true });
        if (op === 'beginW') {
          srcWrites += 1;
          twins.markTextureWritten(SRC);
        }
      }
    }
  };
  const copies = () => log.filter((p) => p.copy).length;
  const guestPasses = () => log.filter((p) => !p.copy).length;
  return { twins, lazy, entry, run, reads, copies, guestPasses, log };
}

const WRITE_PASS = ['beginW', 'end'];
const READ_PASS = ['begin', 'read', 'end'];

test('resolveTwinLazy: on only for an explicit 1 / true / on', () => {
  for (const v of [true, 1, '1', 'true', 'on']) assert.equal(resolveTwinLazy(v), true, String(v));
  for (const v of [undefined, null, false, 0, '0', '', 'yes']) assert.equal(resolveTwinLazy(v), false, String(v));
  const processor = { _textureTwins: new TextureTwinManager(makeDevice()) };
  assert.equal(installIfEnabled(processor, undefined), null);
  assert.equal(processor._twinLazyRefresh, undefined);
  assert.ok(installIfEnabled(processor, '1'));
  assert.equal(installIfEnabled(processor, '1'), null, 'installs once');
  assert.ok(processor._textureTwins.getStats().lazy, 'stats carry the lazy counters');
});

test('dirty on write, one copy on read: split depth passes coalesce into the copy before the reader', () => {
  const stream = [...WRITE_PASS, ...WRITE_PASS, ...WRITE_PASS, ...WRITE_PASS, ...WRITE_PASS, ...READ_PASS, ...READ_PASS];
  const eager = makeWorld(false);
  eager.run(stream);
  const lazy = makeWorld(true);
  lazy.run(stream);

  assert.equal(eager.copies(), 6, 'eager: creation + one copy per pass begin after a write');
  assert.equal(lazy.copies(), 1, 'lazy: one copy, before the first read');
  assert.deepEqual(lazy.reads, eager.reads, 'every read sees the same source contents');
  assert.deepEqual(lazy.reads, [5, 5]);
  const s = lazy.lazy.getStats();
  assert.equal(s.readRefreshes, 1);
  assert.equal(s.readSplits, 1, 'the reader pass is split once around the copy');
  assert.equal(s.coalescedWrites, 5, 'creation + five writes, one copy');
  assert.equal(s.skippedRefreshes, 6, 'all six pass begins found the twin dirty and did not copy');
  // The copy lands between the two halves of the reader pass, never inside a pass.
  const i = lazy.log.findIndex((p) => p.copy);
  assert.equal(lazy.log[i - 1].ended, true);
  assert.equal(lazy.log[i + 1].desc.reopen, true);
});

test('no copy without a read: a twin overwritten before anyone samples it is never refreshed', () => {
  const stream = [...WRITE_PASS, 'copy', ...WRITE_PASS, ...READ_PASS.filter((op) => op !== 'read'), ...WRITE_PASS];
  const eager = makeWorld(false);
  eager.run(stream);
  const lazy = makeWorld(true);
  lazy.run(stream);
  assert.equal(eager.copies(), 3, 'creation, after write + copy, after the second write');
  assert.equal(lazy.copies(), 0);
  assert.equal(lazy.guestPasses(), eager.guestPasses(), 'no extra passes either');
  assert.equal(lazy.twins.dirtyCount, 1, 'still dirty for a later reader');
});

test('a reader after a copy (no pass write) is refreshed, and a second reader reuses the copy', () => {
  const stream = [...READ_PASS, 'copy', ...READ_PASS, ...READ_PASS];
  const eager = makeWorld(false);
  eager.run(stream);
  const lazy = makeWorld(true);
  lazy.run(stream);
  assert.deepEqual(lazy.reads, eager.reads);
  assert.deepEqual(lazy.reads, [0, 1, 1]);
  assert.equal(lazy.copies(), 2);
});

test('same-pass hazard, twin clean at the begin: kept as is, exactly like the eager mode', () => {
  const stream = [...WRITE_PASS, ...READ_PASS, 'beginW', 'read', 'read', 'end', ...READ_PASS];
  const eager = makeWorld(false);
  eager.run(stream);
  const lazy = makeWorld(true);
  lazy.run(stream);
  assert.deepEqual(lazy.reads, eager.reads);
  assert.deepEqual(lazy.reads, [1, 1, 1, 2], 'the writing pass samples the pass-begin contents');
  const s = lazy.lazy.getStats();
  assert.ok(s.hazardsKept >= 1);
  assert.equal(s.hazardsLearned, 0);
  assert.equal(s.readSplits, 2, 'no split inside the writing pass');
});

test('same-pass hazard, twin stale at the begin: one mid-pass copy, then eager refresh for that twin', () => {
  const hazardPass = ['beginW', 'read', 'read', 'end'];
  const stream = [...WRITE_PASS, ...hazardPass, ...WRITE_PASS, ...hazardPass, ...READ_PASS];
  const eager = makeWorld(false);
  eager.run(stream);
  const lazy = makeWorld(true);
  lazy.run(stream);
  // First occurrence: the pass-begin contents (1 write) are gone; the copy includes this pass's write.
  assert.deepEqual(eager.reads, [1, 1, 3, 3, 4]);
  assert.deepEqual(lazy.reads, [2, 2, 3, 3, 4], 'after the first hazard the reads match the eager mode');
  const s = lazy.lazy.getStats();
  assert.equal(s.hazardsLearned, 1);
  assert.equal(lazy.entry.lazyEager, true);
  assert.ok(s.eagerRefreshes >= 2, 'learned twin is copied at pass begins');
  assert.equal(s.readSplits, 1, 'one split, not one per draw');
  assert.equal(lazy.twins.dirtyCount, 0);
});

test('repeated reads under the same bind state and pass are checked once', () => {
  const world = makeWorld(true);
  world.run([...WRITE_PASS, 'begin', 'read']);
  const ps = { bindGroupStateGen: 42 };
  const descs = [{ entries: [{ isTwinView: true, boundResource: world.twins._depthTwinSources.get(SRC).views[0].view }] }];
  assert.equal(world.lazy.needsReadRefresh(ps, descs, 1), false);
  world.twins.markTextureWritten(SRC);
  assert.equal(world.lazy.needsReadRefresh(ps, descs, 1), false, 'cached for this pass and bind state');
});

// ---- the real choke points in wgpu_pass_alias_reopen_ops.js ----

function makeReopenTarget() {
  const proto = {};
  installWgpuPassAliasReopenOps(proto, { ...helpers, canResolverHandleAliasOnEncoder: () => true });
  const target = Object.create(proto);
  Object.assign(target, {
    _scratchReopenResult: { pass: null, aliasRes: null },
    _scratchUnfixableBefore: new Int32Array(5),
    _warnedUnfixableTexMask: 0,
    _reopenSavedVbs: Array.from({ length: 8 }, () => ({ slot: 0, buffer: null, offset: 0, size: 0 })),
    _reopenSavedExtraVbs: [],
    _reopenSavedIb: { buffer: null, format: null, offset: 0, size: 0 },
    _reopenSavedVp: { x: 0, y: 0, w: 0, h: 0, minDepth: 0, maxDepth: 1 },
    _reopenSavedSc: { x: 0, y: 0, w: 0, h: 0 },
    _reopenSavedBc: { r: 0, g: 0, b: 0, a: 0 },
    _flushPendingPostPassMerges: () => {},
    _maybeFlushSubmitChunkAtPassBoundary: () => {},
    _rebindActiveComputeBindGroups: () => {},
    _canReusePassDescScratch: () => false,
    _sanitizeDynamicOffsetsForGroup: (_p, _r, _id, _d, dyn) => dyn,
    _passAliasResolutions: 0,
    _crossDrawPassSplits: 0,
  });
  return target;
}

function makeProcessor(kind) {
  const device = makeDevice();
  const twins = new TextureTwinManager(device);
  const log = [];
  const encoder = makeEncoder(log);
  const processor = {
    _textureTwins: twins,
    _getRenderStateExtension: () => null,
    _resetActivePassState() {},
    _recordOpValidationError(_op, err) { throw err; },
    _passSetPipeline() {},
    _passSetBindGroup() {},
  };
  const lazy = installIfEnabled(processor, true);
  const depth = device.createTexture({ format: 'depth32float', size: { width: 8, height: 8 }, usage: 0x04 | 0x10 });
  const view = twins.getOrCreateTwinView(SRC, depth, null, {}, 'float');
  twins.refreshPendingTwins(encoder); // pass begin: the new twin is stamped dirty, not copied
  const ps = {
    encoder,
    activePass: kind === 'render' ? encoder.beginRenderPass({ guest: true }) : encoder.beginComputePass(),
    activePassKind: kind,
    activeRenderPassDesc: kind === 'render' ? { colorAttachments: [{ view: {}, loadOp: 'load', storeOp: 'store' }] } : null,
    activeRenderPassAttachments: [],
    bindGroupStateGen: 1,
    aliasResolvedGen: -1,
    activeGroupBindGroups: [{ kind: 'GPUBindGroup' }, null, null, null],
    activeGroupDescs: [{ entries: [{ binding: 0, isTwinView: true, boundResource: view, resource: view }] }, null, null, null],
    activeGroupDynamicOffsets: [null, null, null, null],
  };
  processor._presentState = ps;
  return { processor, ps, log, lazy, twins };
}

for (const kind of ['render', 'compute']) {
  test(`${kind}: a stale bound twin is copied between an end and a reopen before the ${kind === 'render' ? 'draw' : 'dispatch'}`, () => {
    const target = makeReopenTarget();
    const { processor, ps, log, lazy, twins } = makeProcessor(kind);
    const out =
      kind === 'render'
        ? target._prepareRenderDrawPassSyncAndAliases(processor)
        : target._resolveAliasesBeforeComputeDispatch(processor);
    assert.deepEqual(log.map((p) => [p.kind, p.copy, p.ended]), [
      [kind, false, true],
      ['render', true, true],
      [kind, false, false],
    ]);
    assert.equal(out, log[2]);
    assert.equal(ps.activePass, log[2]);
    assert.equal(lazy.getStats().readSplits, 1);
    assert.equal(twins.dirtyCount, 0);
    // Next draw / dispatch under the same state: nothing to do.
    if (kind === 'render') target._prepareRenderDrawPassSyncAndAliases(processor);
    else target._resolveAliasesBeforeComputeDispatch(processor);
    assert.equal(log.length, 3);
  });
}
