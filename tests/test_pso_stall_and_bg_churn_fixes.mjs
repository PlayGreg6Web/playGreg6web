import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKERS_DIR = path.resolve(__dirname, '../web/workers');

const { AsyncPipelineCache } = require('../web/workers/async_pipeline_cache.js');
const {
  BindGroupCreateCounters,
  SITE,
  REPLAY_CTX_BUDGET,
  getForDevice,
  bump,
  bumpV2Create,
  setReplayContext,
} = require('../web/workers/bind_group_create_counters.js');
const { PassAliasBindGroupCache } = require('../web/workers/pass_alias_bg_cache.js');
const { PassAliasResolver } = require('../web/workers/wgpu_pass_alias_resolver.js');
const { WgpuCommandProcessor } = require('../web/workers/wgpu_worker.js');

test('AsyncPipelineCache skips slowCompileYieldMs backoff when DEMAND jobs are queued', () => {
  const cache = new AsyncPipelineCache({
    device: {
      createRenderPipelineAsync: () => new Promise(() => {}),
      createComputePipelineAsync: () => new Promise(() => {}),
    },
    maxConcurrentCompiles: 3,
    interCompileYieldMs: 4,
    slowCompileYieldMs: 96,
    slowCompileThresholdMs: 100,
  });
  try {
    assert.equal(cache._computeInterCompileDelayMs(250), 96, 'speculative-only uses slowCompileYieldMs');
    assert.equal(cache._computeInterCompileDelayMs(20), 4, 'fast speculative uses interCompileYieldMs');
    cache._queuedDemandCount = 1;
    assert.equal(cache._computeInterCompileDelayMs(250), 0, 'queued DEMAND with free slot skips interCompileYieldMs stall');
  } finally {
    cache.destroy();
  }
});

test('BindGroupCreateCounters tracks per-site window + totals and replay context cleanly', () => {
  const dev = { label: 'mock-dev' };
  const c = getForDevice(dev);
  assert.ok(c instanceof BindGroupCreateCounters);
  bumpV2Create(dev);
  const prev = setReplayContext(dev, REPLAY_CTX_BUDGET);
  bumpV2Create(dev);
  setReplayContext(dev, prev);
  bump(dev, SITE.PASS_ALIAS_RESOLVE);
  bump(dev, SITE.PASS_ALIAS_RESOLVE);

  const win1 = c.snapshotWindowAndReset();
  assert.equal(win1.total, 4);
  assert.equal(win1.sites.v2_packet, 1);
  assert.equal(win1.sites.v2_budget_replay, 1);
  assert.equal(win1.sites.pass_alias_resolve, 2);

  const win2 = c.snapshotWindowAndReset();
  assert.equal(win2.total, 0);
  assert.deepEqual(win2.sites, {});

  const totals = c.snapshotTotals();
  assert.equal(totals.total, 4);
  assert.equal(totals.sites.pass_alias_resolve, 2);
});

test('PassAliasBindGroupCache deduplicates repeated entries, evicts LRU, and invalidates by resource', () => {
  const cache = new PassAliasBindGroupCache(2);
  const layout = { id: 'bgl1' };
  const bufA = { id: 'bufA', size: 1024 };
  const bufB = { id: 'bufB', size: 1024 };
  const bufC = { id: 'bufC', size: 1024 };
  const bg1 = { id: 'bg1' };
  const bg2 = { id: 'bg2' };
  const bg3 = { id: 'bg3' };

  const e1 = [{ binding: 0, resource: { buffer: bufA, offset: 0, size: 256 } }];
  const e2 = [{ binding: 0, resource: { buffer: bufB, offset: 0, size: 256 } }];
  const e3 = [{ binding: 0, resource: { buffer: bufC, offset: 0, size: 256 } }];

  assert.equal(cache.get(layout, e1), null);
  cache.set(layout, e1, bg1);
  assert.equal(cache.get(layout, [{ binding: 0, resource: { buffer: bufA, offset: 0, size: 256 } }]), bg1);
  assert.equal(cache.get(layout, [{ binding: 0, resource: { buffer: bufA, offset: 256, size: 256 } }]), null);

  cache.set(layout, e2, bg2);
  // Touch e1 so e2 becomes LRU oldest.
  assert.equal(cache.get(layout, e1), bg1);
  cache.set(layout, e3, bg3);
  assert.equal(cache.size, 2);
  assert.equal(cache.get(layout, e2), null, 'LRU oldest entry evicted');
  assert.equal(cache.get(layout, e1), bg1);
  assert.equal(cache.get(layout, e3), bg3);

  // Reverse invalidation on resource destruction.
  assert.equal(cache.invalidateResource(bufA), 1);
  assert.equal(cache.get(layout, e1), null);
  assert.equal(cache.get(layout, e3), bg3);
});

test('ensureShaderModule rematerializes LRU-evicted ranged shader synchronously when text is cached', () => {
  let createCalls = 0;
  let asyncFetchCalls = 0;
  const device = {
    features: new Set(),
    createShaderModule: (desc) => {
      createCalls += 1;
      return { id: createCalls, code: desc.code };
    },
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  const fakePack = {
    mode: 'ranged',
    has: () => true,
    hasCachedWgslText: () => true,
    getWgsl: () => '@compute @workgroup_size(1) fn main() {}',
    getWgslAsync: () => {
      asyncFetchCalls += 1;
      return Promise.resolve({ wgsl: '@compute @workgroup_size(1) fn main() {}' });
    },
  };
  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    wgslPackCache: fakePack,
  });
  try {
    const entry = {
      id: 77,
      stage: 2,
      code: null,
      codeLen: 40,
      source: 'pack',
      requestedHash: '0x0000000000000077',
      resolvedHash: '0x0000000000000077',
      hashHex: '0x0000000000000077',
      module: null,
      _evictedByLru: true,
      pendingRanged: true,
      lazyRanged: {
        stage: 2,
        lookupHashHex: '0x0000000000000077',
        shaderGen: 0,
        packCache: fakePack,
        lookupKey: '0x0000000000000077',
      },
      _rangedPackRef: { packCache: fakePack, lookupKey: '0x0000000000000077' },
    };
    proc.shaderModules.set(77, entry);
    proc._liveDeferredRangedShaderCount = 1;

    const out = proc.ensureShaderModule(77);
    assert.ok(out && out.module, 'must rematerialize synchronously when cached text is available');
    assert.equal(asyncFetchCalls, 0, 'must NOT trigger async ranged fetch on cached text hit');
    assert.equal(entry.lazyRanged, null);
    assert.equal(entry.pendingRanged, false);
    assert.equal(proc._liveDeferredRangedShaderCount, 0);
  } finally {
    proc.destroy();
  }
});

test('new worker modules load cleanly in classic Web Worker global scope (UMD)', () => {
  for (const [file, globalKey] of [
    ['bind_group_create_counters.js', 'PlayGta6BindGroupCreateCounters'],
    ['pass_alias_bg_cache.js', 'PlayGta6PassAliasBgCache'],
  ]) {
    const sandbox = { console, Math, Set, Map, WeakMap, Uint32Array, Int32Array, Uint8Array, Float64Array, Object, Array, Number };
    sandbox.globalThis = sandbox;
    sandbox.self = sandbox;
    vm.runInNewContext(fs.readFileSync(path.join(WORKERS_DIR, file), 'utf8'), sandbox, { filename: file });
    assert.ok(sandbox[globalKey], `${file} must attach globalThis.${globalKey}`);
  }
  assert.equal(typeof PassAliasResolver, 'function');
});
