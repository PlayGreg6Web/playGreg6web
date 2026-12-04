import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { WGPK_VERSION_V2, buildWgslPackBuffer, loadIndexFromUrl } from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const stats = require('../web/workers/wgpk_fetch_stats.js');

const SHADERS = [
  { hash: 0x1111111111111111n, stage: 'compute', wgsl: '@compute @workgroup_size(1) fn a() {}' },
  { hash: 0x2222222222222222n, stage: 'compute', wgsl: '@compute @workgroup_size(2) fn b() {}' },
  { hash: 0x3333333333333333n, stage: 'compute', wgsl: '@compute @workgroup_size(4) fn c() {}' },
];

function makeRangedFetch(bytes, gate = null) {
  const view = new Uint8Array(bytes);
  const requests = [];
  const fetchImpl = async (url, init = {}) => {
    const method = (init.method || 'GET').toUpperCase();
    const headers = init.headers || {};
    const range = headers.Range || headers.range || null;
    requests.push({ method, range });
    if (gate && gate.armed && method !== 'HEAD') await gate.promise;
    if (method === 'HEAD') {
      return {
        ok: true,
        status: 200,
        headers: new Map([
          ['content-length', String(view.byteLength)],
          ['accept-ranges', 'bytes'],
          ['etag', '"v1"'],
        ]),
      };
    }
    const m = /^bytes=(\d+)-(\d+)$/.exec(range);
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), view.byteLength - 1);
    const slice = view.slice(start, end + 1);
    return {
      ok: true,
      status: 206,
      headers: new Map([
        ['content-range', `bytes ${start}-${end}/${view.byteLength}`],
        ['content-length', String(slice.byteLength)],
        ['etag', '"v1"'],
      ]),
      arrayBuffer: async () => slice.buffer,
    };
  };
  return { fetchImpl, requests };
}

test('#2419 log2 histogram percentiles are bucket upper bounds', () => {
  const h = stats.createHistogram();
  assert.equal(stats.percentileMs(h, 0.5), 0);
  for (const ms of [0.2, 0.5, 3, 3, 5, 9, 40, 40, 40, 900]) stats.recordMs(h, ms);
  assert.equal(h.count, 10);
  // Sorted: <1,<1,3,3,5,9,40,40,40,900 -> p50 is the 5th (5 ms, bucket [4,8)), p90 the 9th (40 ms, [32,64)).
  assert.equal(stats.percentileMs(h, 0.5), 8);
  assert.equal(stats.percentileMs(h, 0.9), 64);
  assert.equal(stats.summarizeHistogram(h).maxMs, 900);
  stats.recordMs(h, 1e9);
  assert.equal(stats.percentileMs(h, 1), 1e9, 'overflow bucket reports the max');
});

test('#2419 ranged pack fetches are counted: issued/completed, HTTP requests and bytes, refetch after cache clear', async () => {
  const buf = buildWgslPackBuffer(SHADERS, { version: WGPK_VERSION_V2 });
  const { fetchImpl } = makeRangedFetch(buf);
  const pack = await loadIndexFromUrl('/shaders/stats.wgsl.pack', { fetch: fetchImpl });
  const s = stats.resetSharedFetchStats();

  const [a, a2] = await Promise.all([pack.getWgslAsync(SHADERS[0].hash), pack.getWgslAsync(SHADERS[0].hash)]);
  assert.equal(a, SHADERS[0].wgsl);
  assert.equal(a2, SHADERS[0].wgsl);
  assert.equal(s.shaderFetchesIssued, 1, 'concurrent request for the same shader is deduplicated');
  assert.equal(s.shaderFetchesCompleted, 1);
  assert.equal(s.httpRequests, 1);
  assert.equal(s.httpBytes, SHADERS[0].wgsl.length);
  assert.equal(s.shaderRefetches, 0);

  await pack.getWgslAsync(SHADERS[0].hash); // LRU hit: no new fetch
  assert.equal(s.shaderFetchesIssued, 1);

  pack.clearWgslCache();
  await pack.getWgslAsync(SHADERS[0].hash);
  assert.equal(s.shaderFetchesIssued, 2);
  assert.equal(s.shaderRefetches, 1, 'second fetch of an evicted shader is a refetch');

  const summary = stats.summarizeFetchStats(s);
  assert.equal(summary.shaderLatency.count, 2);
  assert.equal(summary.network.count, 2);
  assert.match(stats.formatFetchStatsLine(summary), /issued=2 done=2 failed=0 refetch=1 /);
});

test('#2419 slot waiters are recorded when the range semaphore is full', async () => {
  const buf = buildWgslPackBuffer(SHADERS, { version: WGPK_VERSION_V2 });
  const { fetchImpl } = makeRangedFetch(buf);
  const pack = await loadIndexFromUrl('/shaders/stats.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
  });
  const s = stats.resetSharedFetchStats();
  await Promise.all(SHADERS.map((sh) => pack.getWgslAsync(sh.hash)));
  assert.equal(s.shaderFetchesCompleted, 3);
  assert.equal(s.peakSlotWaiters, 2);
  // SHADERS[0] takes slot 1; SHADERS[1] & SHADERS[2] queue and coalesce into 1 same-band HTTP request.
  assert.equal(s.slotWait.count, 2);
});

test('#2419 graphics-stage payload fetches queue ahead of compute fetches and coalesce adjacent waiters in the range semaphore', async () => {
  const entries = [
    { hash: 0xa1n, stage: 'vertex', wgsl: '@vertex fn v() -> @builtin(position) vec4<f32> { return vec4<f32>(); }' },
    { hash: 0xa2n, stage: 'fragment', wgsl: '@fragment fn f() -> @location(0) vec4<f32> { return vec4<f32>(); }' },
    { hash: 0xa3n, stage: 'vertex', wgsl: '@vertex fn v2() -> @builtin(position) vec4<f32> { return vec4<f32>(1.0); }' },
    ...SHADERS,
  ];
  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  let release;
  const gate = { armed: false, promise: new Promise((r) => (release = r)) };
  const { fetchImpl, requests } = makeRangedFetch(buf, gate);
  const pack = await loadIndexFromUrl('/shaders/lanes.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
  });
  const rangeOf = (hash) => {
    const e = pack.entries.get(hash);
    return `bytes=${e.offset}-${e.offset + e.length - 1}`;
  };
  const before = requests.length;
  gate.armed = true;
  // First compute fetch takes the only slot; queued in mixed order: compute, vertex, compute, fragment, vertex.
  // Graphics (VS/FS) must jump ahead of queued compute and coalesce their adjacent byte span into 1 Range request,
  // and the remaining queued compute shaders coalesce within their own compute band into 1 Range request.
  const order = [SHADERS[0].hash, SHADERS[1].hash, 0xa1n, SHADERS[2].hash, 0xa2n, 0xa3n];
  const pending = order.map((h) => pack.getWgslAsync(h));
  await new Promise((r) => setTimeout(r, 0));
  release();
  const results = await Promise.all(pending);
  assert.deepEqual(results, order.map((h) => entries.find((e) => e.hash === h).wgsl));
  const issued = requests.slice(before).map((r) => r.range);
  const gStart = pack.entries.get(0xa1n).offset;
  const gEndEntry = pack.entries.get(0xa3n);
  const coalescedGfxRange = `bytes=${gStart}-${gEndEntry.offset + gEndEntry.length - 1}`;
  const cStart = pack.entries.get(SHADERS[1].hash).offset;
  const cEndEntry = pack.entries.get(SHADERS[2].hash);
  const coalescedComputeRange = `bytes=${cStart}-${cEndEntry.offset + cEndEntry.length - 1}`;
  const expected = [rangeOf(SHADERS[0].hash), coalescedGfxRange, coalescedComputeRange];
  assert.deepEqual(issued, expected);
});

test('#2419 wgpk_fetch_stats.js loads in a classic worker VM and is idempotent', () => {
  const src = readFileSync(new URL('../web/workers/wgpk_fetch_stats.js', import.meta.url), 'utf8');
  const ctx = vm.createContext({ performance });
  ctx.globalThis = ctx;
  vm.runInContext(src, ctx);
  const first = ctx.PlayGta6WgpkFetchStats;
  assert.equal(typeof first.createFetchStats, 'function');
  vm.runInContext(src, ctx);
  assert.strictEqual(ctx.PlayGta6WgpkFetchStats, first);
});
