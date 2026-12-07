import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

import {
  WGPK_VERSION_V1,
  WGPK_VERSION_V2,
  SHADER_STAGE,
  WgslPack,
  WgslPackCache,
  buildWgslPackBuffer,
  buildWgpkTocBuffer,
  parseWgslPackIndex,
  loadIndexFromUrl,
  coalesceEntryRanges,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const binaryFormat = require('../web/workers/wgpk_binary_format.js');
const demandCoalescer = require('../web/workers/wgpk_demand_coalescer.js');
const { installWgpuResourceShaderCompileOps } = require('../web/workers/wgpu_resource_shader_compile_ops.js');

const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

function makeRangedFetch(bytes, opts = {}) {
  const view = new Uint8Array(bytes);
  const requests = [];
  const fetchImpl = async (url, init = {}) => {
    const method = (init.method || 'GET').toUpperCase();
    const headers = init.headers || {};
    const range = headers.Range || headers.range || null;
    let start = null;
    let end = null;
    if (range) {
      const m = /^bytes=(\d+)-(\d+)$/.exec(range);
      if (m) {
        start = Number(m[1]);
        end = Math.min(Number(m[2]), view.byteLength - 1);
      }
    }
    const req = {
      method,
      range,
      start,
      end,
      length: start !== null ? end - start + 1 : 0,
      init,
    };
    requests.push(req);
    if (opts.onRequest) {
      const override = await opts.onRequest(req);
      if (override !== undefined && override !== null) {
        return override;
      }
    }
    if (method === 'HEAD') {
      return {
        ok: true,
        status: 200,
        headers: new Map([
          ['content-length', String(view.byteLength)],
          ['accept-ranges', 'bytes'],
          ['etag', opts.etag || '"w6-v1"'],
        ]),
      };
    }
    const slice = view.slice(start, end + 1);
    return {
      ok: true,
      status: 206,
      headers: new Map([
        ['content-range', `bytes ${start}-${end}/${view.byteLength}`],
        ['content-length', String(slice.byteLength)],
        ['etag', opts.etag || '"w6-v1"'],
      ]),
      arrayBuffer: async () => slice.buffer,
    };
  };
  return { fetchImpl, requests };
}

function makeWaiter(key, offset, length, { ahead = false, priority = false, settled = false } = {}) {
  return {
    ahead,
    priority,
    settled,
    demand: { key, start: offset, end: offset + length, length, generation: 0, resetGen: 0 },
    resolve() {},
    cancel() {},
  };
}

// =============================================================================
// 1. Unclamp Dead Adaptive Demand Coalescing
// =============================================================================

test('W6: real WgslPack unclamps adaptive high-backlog coalescing (256 KiB gap / 2 MiB span) unless explicit options are passed', async () => {
  const toc = buildWgpkTocBuffer([
    { hash: 0x101n, stage: 'vertex', offset: 1024, length: 4096 },
  ]);

  // Default pack via parseWgslPackIndex has explicit flags = false
  const defaultPack = parseWgslPackIndex(toc, { totalSize: 64 * 1024 * 1024 });
  assert.equal(defaultPack._hasExplicitPrefetchGap, false);
  assert.equal(defaultPack._hasExplicitPrefetchSpan, false);

  // Also check loadIndexFromUrl and WgslPackCache.loadIndexFromUrl
  const buf = buildWgslPackBuffer([
    { hash: 0x101n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn v() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
  ], { version: WGPK_VERSION_V2 });
  const { fetchImpl } = makeRangedFetch(buf);
  const urlPack = await loadIndexFromUrl('/shaders/default.wgsl.pack', { fetch: fetchImpl });
  assert.equal(urlPack._hasExplicitPrefetchGap, false);
  assert.equal(urlPack._hasExplicitPrefetchSpan, false);

  const cache = new WgslPackCache({ fetch: fetchImpl });
  const cachedPack = await cache.loadIndexFromUrl('/shaders/cached.wgsl.pack');
  assert.equal(cachedPack._hasExplicitPrefetchGap, false);
  assert.equal(cachedPack._hasExplicitPrefetchSpan, false);

  // Under high backlog (>= 32 waiters), a real defaultPack must widen to 256 KiB gap and 2 MiB span!
  const lead = { key: 0x1n, start: 0, end: 4096, length: 4096, generation: 0, resetGen: 0 };
  const waiters = [
    // Peer at 128 KiB gap (> default 64 KiB, <= high-backlog 256 KiB)
    makeWaiter(0x2n, 4096 + 128 * 1024, 4096),
    // Peer at ~1.4 MiB span (> default 1 MiB, <= high-backlog 2 MiB) via chain of <=256 KiB gaps
    makeWaiter(0x3n, 4096 + 128 * 1024 + 4096 + 200 * 1024, 600 * 1024),
    makeWaiter(0x4n, 4096 + 128 * 1024 + 4096 + 200 * 1024 + 600 * 1024 + 200 * 1024, 300 * 1024),
  ];
  for (let i = 0; i < 30; i += 1) {
    waiters.push(makeWaiter(0x1000n + BigInt(i), 50 * 1024 * 1024 + i * 4096, 4096));
  }
  defaultPack._rangeFetchWaiters = waiters;

  const batch = demandCoalescer.claimCoalescedDemandPeers(defaultPack, lead, false, coalesceEntryRanges);
  assert.ok(batch !== null, 'real WgslPack must coalesce 128 KiB gap and >1 MiB span under high backlog');
  const claimedKeys = batch.entries.filter((e) => e.waiter !== null).map((e) => e.waiter.demand.key);
  assert.deepEqual(claimedKeys, [0x2n, 0x3n, 0x4n]);
  assert.ok(batch.end - batch.start > 1024 * 1024, 'high-backlog span should exceed 1 MiB');
  assert.ok(batch.end - batch.start <= 2 * 1024 * 1024, 'high-backlog span must stay <= 2 MiB');

  // Explicit prefetchMaxGapBytes / prefetchMaxSpanBytes MUST clamp!
  const explicitPack = await loadIndexFromUrl('/shaders/explicit.wgsl.pack', {
    fetch: fetchImpl,
    prefetchMaxGapBytes: 16 * 1024,
    prefetchMaxSpanBytes: 256 * 1024,
  });
  assert.equal(explicitPack._hasExplicitPrefetchGap, true);
  assert.equal(explicitPack._hasExplicitPrefetchSpan, true);
  explicitPack._rangeFetchWaiters = [
    makeWaiter(0x2n, 4096 + 32 * 1024, 4096), // 32 KiB gap > explicit 16 KiB
    ...Array.from({ length: 32 }, (_, i) => makeWaiter(0x2000n + BigInt(i), 50 * 1024 * 1024 + i * 4096, 4096)),
  ];
  assert.equal(
    demandCoalescer.claimCoalescedDemandPeers(explicitPack, lead, false, coalesceEntryRanges),
    null,
    'explicit prefetchMaxGapBytes=16 KiB must clamp even under high backlog'
  );

  // Explicit cache-level options also propagate _hasExplicitPrefetchGap=true (including 0 gap!)
  const explicitCache = new WgslPackCache({ fetch: fetchImpl, maxCoalesceGapBytes: 0 });
  const explicitCachedPack = await explicitCache.loadIndexFromUrl('/shaders/explicit-zero.wgsl.pack');
  assert.equal(explicitCachedPack._hasExplicitPrefetchGap, true);
  assert.equal(explicitCachedPack._hasExplicitPrefetchSpan, false);
  assert.equal(explicitCachedPack._prefetchMaxGapBytes, 0);

  // pack._maxRangeChunkBytes is ALWAYS honored even when _hasExplicitPrefetchSpan is false!
  const chunkCappedPack = parseWgslPackIndex(toc, {
    totalSize: 64 * 1024 * 1024,
    maxRangeChunkBytes: 64 * 1024,
  });
  assert.equal(chunkCappedPack._hasExplicitPrefetchSpan, false);
  chunkCappedPack._rangeFetchWaiters = [
    makeWaiter(0x9n, 4096, 80 * 1024), // exceeds maxRangeChunkBytes (64 KiB)
    ...Array.from({ length: 32 }, (_, i) => makeWaiter(0x3000n + BigInt(i), 50 * 1024 * 1024 + i * 4096, 4096)),
  ];
  assert.equal(
    demandCoalescer.claimCoalescedDemandPeers(chunkCappedPack, lead, false, coalesceEntryRanges),
    null,
    '_maxRangeChunkBytes must always cap demand coalescing span'
  );
});

// =============================================================================
// 2. Forward opts ({ priority, ahead }) through WgslPack & WgslPackCache getWgslAsync
// =============================================================================

test('W6: WgslPack.getWgslAsync and WgslPackCache.getWgslAsync forward { priority, ahead } options across all signatures', async () => {
  const entries = [
    { hash: 0x301n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(1) fn c0() {}' },
    { hash: 0x302n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(1) fn c1() {}' },
    { hash: 0x303n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn v2() -> @builtin(position) vec4<f32> { return vec4<f32>(2.0); }' },
    { hash: 0x304n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(1) fn c3_ahead() {}' },
    { hash: 0x305n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(1) fn c4_priority() {}' },
  ];
  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  let releaseFirst = null;
  let held = false;
  const { fetchImpl, requests } = makeRangedFetch(buf, {
    onRequest: async (req) => {
      if (!held && req.start !== 0) {
        held = true;
        await new Promise((r) => {
          releaseFirst = r;
        });
      }
      return null;
    },
  });

  const cache = new WgslPackCache({ fetch: fetchImpl, maxConcurrentRangeFetches: 1 });
  const pack = await cache.loadIndexFromUrl('/shaders/opts-fwd.wgsl.pack');
  const before = requests.length;

  // Stage mismatch still returns null when stage + opts passed
  assert.equal(await cache.getWgslAsync(0x301n, 'vertex', { priority: true }), null);

  // Hold slot 1 with c0
  const p0 = pack.getWgslAsync(0x301n);
  // Normal compute queues in compute lane
  const p1 = cache.getWgslAsync(0x302n, 'compute');
  // Graphics VS queues in ahead lane
  const p2 = cache.getWgslAsync(0x303n);
  // Compute with (hash, stage, { ahead: true }) queues in ahead lane behind VS
  const p3 = cache.getWgslAsync(0x304n, 'compute', { ahead: true });
  // Compute with (hash, { priority: true }) jumps strictly to front of queue!
  const p4 = cache.getWgslAsync(0x305n, { priority: true });

  await new Promise((r) => setTimeout(r, 0));
  assert.equal(typeof releaseFirst, 'function');
  assert.equal(pack._rangeFetchWaiters[0].priority, true);
  assert.equal(pack._rangeFetchWaiters[0].ahead, true);

  releaseFirst();
  const [w0, w1, w2, w3, w4] = await Promise.all([p0, p1, p2, p3, p4]);
  assert.equal(w0, entries[0].wgsl);
  assert.equal(w1, entries[1].wgsl);
  assert.equal(w2, entries[2].wgsl);
  assert.equal(w3, entries[3].wgsl);
  assert.equal(w4, entries[4].wgsl);

  const dataReqs = requests.slice(before);
  // Request 0: c0 (held), Request 1: c4_priority (priority unshift!), then ahead lane (v2+c3_ahead), then compute c1
  assert.equal(dataReqs[0].start, pack.entries.get(0x301n).offset);
  assert.equal(dataReqs[1].start, pack.entries.get(0x305n).offset);
  const c1ReqIdx = dataReqs.findIndex((r) => r.start <= pack.entries.get(0x302n).offset && r.end >= pack.entries.get(0x302n).offset);
  const c3ReqIdx = dataReqs.findIndex((r) => r.start <= pack.entries.get(0x304n).offset && r.end >= pack.entries.get(0x304n).offset);
  assert.ok(c3ReqIdx > 1 && c3ReqIdx < c1ReqIdx, 'ahead-promoted compute shader must dispatch before normal compute shader');

  // Verify direct WgslPack.getWgslAsync(hash, opts) & getShaderSourceAsync(hash, opts)
  pack.clearWgslCache();
  assert.equal(await pack.getWgslAsync(0x305n, { priority: true }), entries[4].wgsl);
  assert.equal(await cache.getShaderSourceAsync(0x304n, { ahead: true }), entries[3].wgsl);
});

// =============================================================================
// 3. Promote Queued prefetchHashes Batches + VS/FS Coalescing + Bounded Subgroups Scan
// =============================================================================

test('W6: promotePendingFetch promotes a queued prefetchHashes batch when any hash inside the batch is demanded', async () => {
  const entries = [
    { hash: 0x401n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(1) fn hold0() {}' },
    { hash: 0x402n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(1) fn bg1() {}' },
    { hash: 0x403n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(1) fn bg2() {}' },
    { hash: 0x404n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn pf_vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
    { hash: 0x405n, stage: SHADER_STAGE.FRAGMENT, wgsl: '@fragment fn pf_fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }' },
  ];
  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  let releaseFirst = null;
  let held = false;
  const { fetchImpl, requests } = makeRangedFetch(buf, {
    onRequest: async (req) => {
      if (!held && req.start !== 0) {
        held = true;
        await new Promise((r) => {
          releaseFirst = r;
        });
      }
      return null;
    },
  });

  const cache = new WgslPackCache({ fetch: fetchImpl, maxConcurrentRangeFetches: 1 });
  const pack = await cache.loadIndexFromUrl('/shaders/prefetch-promote.wgsl.pack');
  const before = requests.length;

  // Hold slot 1 with hold0, queue bg1 & bg2 in compute lane, then queue prefetchHashes([pf_vs, pf_fs]) behind them
  const pHold = pack.getWgslAsync(0x401n);
  const pBg1 = pack.getWgslAsync(0x402n, { ahead: false });
  const pBg2 = pack.getWgslAsync(0x403n, { ahead: false });
  const pPrefetch = cache.prefetchHashes([0x404n, 0x405n]);

  await new Promise((r) => setTimeout(r, 0));
  assert.equal(pack._rangeFetchWaiters.length, 3);
  const batchWaiter = pack._rangeFetchWaiters[2];
  assert.ok(batchWaiter.demand && batchWaiter.demand.keys instanceof Set);
  assert.equal(batchWaiter.demand.keys.has(0x404n), true);
  assert.equal(batchWaiter.demand.keys.has(0x405n), true);

  // Promote via the SECOND hash in the batch (0x405n)
  assert.equal(cache.promotePendingFetch(0x405n), true);
  assert.equal(pack._rangeFetchWaiters[0], batchWaiter, 'promoted prefetch batch must jump to front of ahead lane');
  assert.equal(batchWaiter.ahead, true);
  assert.equal(batchWaiter.demandPromoted, true);

  // Ensure claimCoalescedDemandPeers never treats a prefetch batch as a single-entry demand lead or peer
  assert.equal(
    demandCoalescer.claimCoalescedDemandPeers(pack, batchWaiter.demand, true, coalesceEntryRanges),
    null
  );

  releaseFirst();
  await Promise.all([pHold, pBg1, pBg2, pPrefetch]);

  const dataReqs = requests.slice(before);
  const pfVsMeta = pack.entries.get(0x404n);
  const pfFsMeta = pack.entries.get(0x405n);
  // Request 1 (immediately after hold0) must be the coalesced [pf_vs..pf_fs] prefetch batch!
  assert.equal(dataReqs[1].start, pfVsMeta.offset);
  assert.equal(dataReqs[1].end, pfFsMeta.offset + pfFsMeta.length - 1);
});

test('W6: registerPendingRangedPipeline coalesces lazy ranged VS+FS pair into 1 HTTP 206 Range request', async () => {
  const vsHash = 0x501n;
  const fsHash = 0x502n;
  const vsWgsl = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const fsWgsl = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }';
  const buf = buildWgslPackBuffer([
    { hash: vsHash, stage: SHADER_STAGE.VERTEX, wgsl: vsWgsl },
    { hash: fsHash, stage: SHADER_STAGE.FRAGMENT, wgsl: fsWgsl },
  ], { version: WGPK_VERSION_V2 });

  const { fetchImpl, requests } = makeRangedFetch(buf);
  const packCache = new WgslPackCache({ fetch: fetchImpl, maxConcurrentRangeFetches: 3 });
  await packCache.loadIndexFromUrl('/shaders/vs-fs-pair.wgsl.pack');
  const beforeDataReqs = requests.length;

  class DummyCompileOps {}
  installWgpuResourceShaderCompileOps(DummyCompileOps.prototype, {
    SHADER_STAGE,
    OPCODES: { CREATE_RENDER_PIPELINE: 1, CREATE_COMPUTE_PIPELINE: 2 },
  });
  const ops = new DummyCompileOps();

  const resolvedPromises = [];
  const processor = {
    shaderModules: new Map([
      [10, {
        stage: SHADER_STAGE.VERTEX,
        pendingRanged: true,
        lazyRanged: { stage: SHADER_STAGE.VERTEX, lookupHashHex: '0x0000000000000501', shaderGen: 1, packCache, lookupKey: vsHash },
      }],
      [11, {
        stage: SHADER_STAGE.FRAGMENT,
        pendingRanged: true,
        lazyRanged: { stage: SHADER_STAGE.FRAGMENT, lookupHashHex: '0x0000000000000502', shaderGen: 1, packCache, lookupKey: fsHash },
      }],
    ]),
    _shaderModuleGenerations: new Map([[10, 1], [11, 1]]),
    _inFlightRangedShaders: new Map(),
    _pendingRangedPipelines: new Map(),
    _maxPendingRangedPipelines: 64,
    _liveDeferredRangedShaderCount: 2,
    _deviceGeneration: 1,
    _triggerLazyRangedShaderResolve(sid, entry) {
      return ops.triggerLazyRangedShaderResolve(processor, sid, entry);
    },
    _scheduleRangedShaderResolve(sid, stage, hashHex, gen, cache, lookupKey) {
      const p = cache.getWgslAsync(lookupKey);
      processor._inFlightRangedShaders.set(sid, { promise: p, hashHex, gen });
      resolvedPromises.push(p);
      return p;
    },
    _isRangedShaderPending(sid) {
      return ops.isRangedShaderPending(processor, sid);
    },
    _copyPacketPayload(view, off, len) {
      return ops.copyPacketPayload(view, off, len);
    },
  };

  const payload = new DataView(new ArrayBuffer(16));
  const res = ops.registerPendingRangedPipeline(processor, 99, 'render', 1, [10, 11], payload, 0, 16);
  assert.equal(res.pending, true);
  assert.equal(resolvedPromises.length, 2);

  const [gotVs, gotFs] = await Promise.all(resolvedPromises);
  assert.equal(gotVs, vsWgsl);
  assert.equal(gotFs, fsWgsl);

  // Both VS and FS MUST have coalesced into exactly 1 HTTP 206 Range request!
  const dataReqs = requests.slice(beforeDataReqs);
  assert.equal(dataReqs.length, 1, `expected VS+FS pair to coalesce into 1 Range request, got ${dataReqs.length}`);

  // Also verify safe behavior when packCache lacks prefetchHashes function
  const minimalCache = { getWgslAsync: async () => vsWgsl };
  const procNoPrefetch = {
    ...processor,
    shaderModules: new Map([
      [20, { pendingRanged: true, lazyRanged: { stage: SHADER_STAGE.VERTEX, lookupHashHex: '0x1', shaderGen: 1, packCache: minimalCache, lookupKey: 1n } }],
      [21, { pendingRanged: true, lazyRanged: { stage: SHADER_STAGE.FRAGMENT, lookupHashHex: '0x2', shaderGen: 1, packCache: minimalCache, lookupKey: 2n } }],
    ]),
    _shaderModuleGenerations: new Map([[20, 1], [21, 1]]),
    _inFlightRangedShaders: new Map(),
    _pendingRangedPipelines: new Map(),
  };
  procNoPrefetch._triggerLazyRangedShaderResolve = (sid, entry) => ops.triggerLazyRangedShaderResolve(procNoPrefetch, sid, entry);
  procNoPrefetch._scheduleRangedShaderResolve = (sid, _st, _h, _g, c, k) => {
    const p = c.getWgslAsync(k);
    procNoPrefetch._inFlightRangedShaders.set(sid, { promise: p });
    return p;
  };
  procNoPrefetch._isRangedShaderPending = (sid) => ops.isRangedShaderPending(procNoPrefetch, sid);
  assert.doesNotThrow(() => ops.registerPendingRangedPipeline(procNoPrefetch, 100, 'render', 1, [20, 21], payload, 0, 16));
});

test('W6: enable subgroups; scan is bounded to the 2048-char module header prefix in both wgsl_pack_loader and wgpu_resource_shader_compile_ops', async () => {
  const pad3k = ' '.repeat(3000);
  const headerSubgroupsWgsl = 'enable subgroups;\n@compute @workgroup_size(1) fn cs_sg() {}';
  const alreadyHasDiagWgsl = 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n@compute @workgroup_size(1) fn cs_ok() {}';
  const bodyMentionOnlyWgsl = `@compute @workgroup_size(1) fn cs_body() {\n/*${pad3k} enable subgroups; */\n}`;

  const buf = buildWgslPackBuffer([
    { hash: 0x601n, stage: SHADER_STAGE.COMPUTE, wgsl: headerSubgroupsWgsl },
    { hash: 0x602n, stage: SHADER_STAGE.COMPUTE, wgsl: alreadyHasDiagWgsl },
    { hash: 0x603n, stage: SHADER_STAGE.COMPUTE, wgsl: bodyMentionOnlyWgsl },
  ]);

  const compiledSources = [];
  const mockDevice = {
    createShaderModule({ code }) {
      compiledSources.push(code);
      return { code };
    },
  };

  // 1. wgsl_pack_loader.js (WgslPackCache.getOrCreateShaderModuleAsync + sync getOrCreateShaderModule)
  const cache = new WgslPackCache();
  cache.loadPackBuffer(buf, 'subgroups-test');
  await cache.getOrCreateShaderModuleAsync(mockDevice, 0x601n);
  await cache.getOrCreateShaderModuleAsync(mockDevice, 0x602n);
  await cache.getOrCreateShaderModuleAsync(mockDevice, 0x603n);

  assert.match(compiledSources[0], /enable subgroups;\ndiagnostic\(off, subgroup_uniformity\);/);
  assert.equal(compiledSources[1].split('subgroup_uniformity').length - 1, 1, 'must not duplicate diagnostic');
  assert.equal(compiledSources[2].includes('diagnostic(off, subgroup_uniformity)'), false, 'must not match past 2048-char header');

  const syncCompiled = [];
  const syncDevice = {
    createShaderModule({ code }) {
      syncCompiled.push(code);
      return { code };
    },
  };
  cache.getOrCreateShaderModule(syncDevice, 0x601n);
  cache.getOrCreateShaderModule(syncDevice, 0x603n);
  assert.match(syncCompiled[0], /enable subgroups;\ndiagnostic\(off, subgroup_uniformity\);/);
  assert.equal(syncCompiled[1].includes('diagnostic(off, subgroup_uniformity)'), false);

  // 2. wgpu_resource_shader_compile_ops.js (compileShaderModuleEntry)
  class DummyCompileOps {
    constructor() {
      this._compactWgslThresholdChars = 100000;
    }
    _getMaxWgslCompileBytesForStage() { return 0; }
    _applyRtBvhPreludeIfNeeded(code) { return code; }
    _shouldAwaitMegaPackCompilationInfo() { return false; }
    _stageCodeToName() { return 'compute'; }
  }
  installWgpuResourceShaderCompileOps(DummyCompileOps.prototype, {
    SHADER_STAGE,
    OPCODES: {},
  });
  const ops = new DummyCompileOps();
  const workerCompiled = [];
  const processor = {
    device: {
      createShaderModule({ code }) {
        workerCompiled.push(code);
        return { code };
      },
    },
    _gpuStallWarnMs: 0,
    _cachedBuiltinShaderModules: new Map(),
    _materializedShaderCount: 0,
    _registerShaderModuleWithPipelineCache() {},
    _recordOpValidationError() {},
  };

  ops.compileShaderModuleEntry(processor, 1, { source: 'pack', stage: SHADER_STAGE.COMPUTE, code: headerSubgroupsWgsl }, false);
  ops.compileShaderModuleEntry(processor, 2, { source: 'pack', stage: SHADER_STAGE.COMPUTE, code: alreadyHasDiagWgsl }, false);
  ops.compileShaderModuleEntry(processor, 3, { source: 'pack', stage: SHADER_STAGE.COMPUTE, code: bodyMentionOnlyWgsl }, false);

  assert.match(workerCompiled[0], /enable subgroups;\ndiagnostic\(off, subgroup_uniformity\);/);
  assert.equal(workerCompiled[1].split('subgroup_uniformity').length - 1, 1);
  assert.equal(workerCompiled[2].includes('diagnostic(off, subgroup_uniformity)'), false);
});

// =============================================================================
// 4. Monomorphic TOC Entry Classes & Single-Pass parseWgpkIndexSlice
// =============================================================================

test('W6: RangedPackEntry & BufferPackEntry define wgsl getter once on prototype and parseWgpkIndexSlice is single-pass without rawEntries', () => {
  const { RangedPackEntry, BufferPackEntry, parseWgpkIndexSlice, populateRangedIndexEntries } = binaryFormat;
  assert.equal(typeof RangedPackEntry, 'function');
  assert.equal(typeof BufferPackEntry, 'function');

  // Prototype descriptors defined ONCE with enumerable: true, configurable: true
  const rangedDesc = Object.getOwnPropertyDescriptor(RangedPackEntry.prototype, 'wgsl');
  assert.ok(rangedDesc && typeof rangedDesc.get === 'function');
  assert.equal(rangedDesc.enumerable, true);
  assert.equal(rangedDesc.configurable, true);

  const bufDesc = Object.getOwnPropertyDescriptor(BufferPackEntry.prototype, 'wgsl');
  assert.ok(bufDesc && typeof bufDesc.get === 'function');
  assert.equal(bufDesc.enumerable, true);
  assert.equal(bufDesc.configurable, true);

  // Single-pass parseWgpkIndexSlice on WGPK v2 >4 GiB TOC
  const FIVE_GIB = 5 * 1024 * 1024 * 1024;
  const tocEntries = [];
  for (let i = 0; i < 64; i += 1) {
    tocEntries.push({
      hash: 0x7000n + BigInt(i),
      stage: i % 3 === 0 ? 'vertex' : i % 3 === 1 ? 'fragment' : 'compute',
      offset: FIVE_GIB + i * 4096,
      length: 512,
    });
  }
  const tocBuf = buildWgpkTocBuffer(tocEntries, { version: WGPK_VERSION_V2 });
  const parsed = parseWgpkIndexSlice(tocBuf, { totalSize: FIVE_GIB + 64 * 4096 + 4096 });

  // No throwaway rawEntries array returned
  assert.equal('rawEntries' in parsed, false, 'parseWgpkIndexSlice must not allocate/return rawEntries');
  assert.equal(parsed.entryList.length, 64);

  const e0 = parsed.entryList[0];
  const e63 = parsed.entryList[63];
  assert.ok(e0 instanceof RangedPackEntry);
  assert.ok(e63 instanceof RangedPackEntry);
  assert.equal(Object.getPrototypeOf(e0), RangedPackEntry.prototype);
  assert.equal(Object.getOwnPropertyDescriptor(e0, 'wgsl'), undefined, 'wgsl getter must live on prototype, not per-instance');
  assert.equal(e0._index, 0);
  assert.equal(e63._index, 63);
  assert.equal(e0.offset, FIVE_GIB);
  assert.equal(e63.offset, FIVE_GIB + 63 * 4096);
  assert.deepEqual(Object.keys(e0), ['hash', 'hashHex', 'stage', 'stageCode', 'offset', 'length']);
  assert.deepEqual(Object.getOwnPropertySymbols(e0), []);

  // Unloaded ranged entry throws informative error; once cached, prototype getter returns WGSL
  assert.throws(() => e0.wgsl, /not loaded locally in ranged mode/);
  parsed.wgslCache.set(e0.hash, { wgsl: '@vertex fn ok() {}', byteLength: 18 });
  assert.equal(e0.wgsl, '@vertex fn ok() {}');

  // _wasTextReleased stays non-enumerable
  assert.equal(e0._wasTextReleased, false);
  e0._wasTextReleased = true;
  assert.equal(e0._wasTextReleased, true);
  assert.deepEqual(Object.keys(e0), ['hash', 'hashHex', 'stage', 'stageCode', 'offset', 'length']);

  // Single-pass parseWgpkIndexSlice still rejects out-of-order overlapping ranges identically
  const badToc = buildWgpkTocBuffer([
    { hash: 0x1n, stage: 'vertex', offset: 2048, length: 512 },
    { hash: 0x2n, stage: 'fragment', offset: 1800, length: 512 }, // overlaps [2048..2560)
  ], { version: WGPK_VERSION_V1 });
  assert.throws(() => parseWgpkIndexSlice(badToc, { totalSize: 4096 }), /overlapping payload ranges/i);

  // populateRangedIndexEntries also returns RangedPackEntry instances
  const popByHash = new Map();
  const popByHex = new Map();
  const popList = populateRangedIndexEntries(
    [{ hash: 0x9n, hashHex: '0x0000000000000009', stage: 'compute', stageCode: 3, offset: 64, length: 0 }],
    new Map(),
    new Map(),
    popByHash,
    popByHex
  );
  assert.ok(popList[0] instanceof RangedPackEntry);
  assert.equal(popList[0].wgsl, '');

  // Classic Web Worker VM smoke check for modified UMD modules
  const sandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Promise,
    Error,
    TypeError,
    RangeError,
    TextEncoder,
    TextDecoder,
    AbortController,
    URL,
    setTimeout,
    clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };
  ctx.importScripts(
    './wgpk_binary_format.js',
    './wgpk_demand_coalescer.js',
    './wgpk_range_fetcher.js',
    './wgpu_resource_shader_compile_ops.js'
  );
  assert.equal(typeof ctx.PlayGta6WgpkBinaryFormat.RangedPackEntry, 'function');
  assert.equal(typeof ctx.PlayGta6WgpkDemandCoalescer.buildPrefetchBatchFetchOpts, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuResourceShaderCompileOps.installWgpuResourceShaderCompileOps, 'function');
});
