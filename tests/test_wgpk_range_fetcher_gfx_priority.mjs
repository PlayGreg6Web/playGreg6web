import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import {
  WGPK_VERSION_V2,
  SHADER_STAGE,
  DEFAULT_RANGE_FETCH_TIMEOUT_MS,
  buildWgslPackBuffer,
  loadIndexFromUrl,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const rangeFetcher = require('../web/workers/wgpk_range_fetcher.js');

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
    const req = { method, range, start, end, length: start !== null ? end - start + 1 : 0, init };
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
          ['etag', opts.etag || '"gfx-v1"'],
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
        ['etag', opts.etag || '"gfx-v1"'],
      ]),
      arrayBuffer: async () => slice.buffer,
    };
  };
  return { fetchImpl, requests };
}

test('graphics (VS/FS) waiters strictly preempt a burst of 50 compute requests in _rangeFetchWaiters', async () => {
  const entries = [];
  const computeHashes = [];
  const gfxHashes = [];

  for (let i = 0; i < 50; i += 1) {
    const hash = 0x1000n + BigInt(i);
    computeHashes.push(hash);
    entries.push({
      hash,
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `@compute @workgroup_size(1) fn cs_${i}() { /* compute payload ${i} */ }`,
    });
  }
  for (let i = 0; i < 12; i += 1) {
    const hash = 0x2000n + BigInt(i);
    gfxHashes.push(hash);
    const isVs = i % 2 === 0;
    entries.push({
      hash,
      stage: isVs ? SHADER_STAGE.VERTEX : SHADER_STAGE.FRAGMENT,
      wgsl: isVs
        ? `@vertex fn vs_${i}() -> @builtin(position) vec4<f32> { return vec4<f32>(${i}.0); }`
        : `@fragment fn fs_${i}() -> @location(0) vec4<f32> { return vec4<f32>(${i}.0); }`,
    });
  }

  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  let releaseFirst = null;
  let heldFirst = false;
  const { fetchImpl, requests } = makeRangedFetch(buf, {
    onRequest: async (req) => {
      if (!heldFirst && req.start !== 0) {
        heldFirst = true;
        await new Promise((r) => {
          releaseFirst = r;
        });
      }
      return null;
    },
  });

  const pack = await loadIndexFromUrl('/shaders/gfx-preempt.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
  });

  const beforeReqs = requests.length;

  // Burst 50 compute fetches first: compute[0] occupies slot 1, compute[1..49] queue behind it.
  const computePromises = computeHashes.map((h) => pack.getWgslAsync(h));
  // Now 12 graphics (VS/FS) shaders arrive while 49 compute shaders are queued.
  const gfxPromises = gfxHashes.map((h) => pack.getWgslAsync(h));

  await new Promise((r) => setTimeout(r, 0));
  assert.equal(typeof releaseFirst, 'function');
  assert.equal(pack._rangeFetchWaiters.length, 49 + 12);
  // All 12 graphics waiters must sit strictly ahead of all 49 compute waiters.
  for (let i = 0; i < 12; i += 1) {
    assert.equal(pack._rangeFetchWaiters[i].ahead, true, `waiter[${i}] must be in ahead lane`);
  }
  for (let i = 12; i < 61; i += 1) {
    assert.equal(pack._rangeFetchWaiters[i].ahead, false, `waiter[${i}] must be in compute lane`);
  }

  const completionOrder = [];
  gfxPromises.forEach((p, i) => p.then(() => completionOrder.push(`gfx:${i}`)));
  computePromises.forEach((p, i) => p.then(() => completionOrder.push(`cs:${i}`)));

  releaseFirst();

  const [gfxWgsls, computeWgsls] = await Promise.all([
    Promise.all(gfxPromises),
    Promise.all(computePromises),
  ]);

  for (let i = 0; i < gfxHashes.length; i += 1) {
    assert.equal(gfxWgsls[i], entries[50 + i].wgsl);
  }
  for (let i = 0; i < computeHashes.length; i += 1) {
    assert.equal(computeWgsls[i], entries[i].wgsl);
  }

  // Verify HTTP dispatch order: request 0 is compute[0] (already in flight),
  // request 1 covers ALL 12 graphics shaders (coalesced!), BEFORE compute[1..49]!
  const dataReqs = requests.slice(beforeReqs);
  const firstGfxOffset = pack.entries.get(gfxHashes[0]).offset;
  const lastGfxMeta = pack.entries.get(gfxHashes[gfxHashes.length - 1]);
  const lastGfxEnd = lastGfxMeta.offset + lastGfxMeta.length - 1;
  const compute1Offset = pack.entries.get(computeHashes[1]).offset;

  assert.equal(dataReqs[0].start, pack.entries.get(computeHashes[0]).offset);
  assert.equal(dataReqs[1].start, firstGfxOffset);
  assert.equal(dataReqs[1].end, lastGfxEnd);
  assert.equal(dataReqs[2].start, compute1Offset);

  // Every graphics shader completed before compute[1..49] even started!
  const cs1CompIdx = completionOrder.indexOf('cs:1');
  for (let i = 0; i < 12; i += 1) {
    const gfxIdx = completionOrder.indexOf(`gfx:${i}`);
    assert.ok(gfxIdx > 0 && gfxIdx < cs1CompIdx, `gfx:${i} (${gfxIdx}) must settle before cs:1 (${cs1CompIdx})`);
  }

  assert.equal(pack._activeRangeFetches, 0);
  assert.equal(pack._rangeFetchWaiters.length, 0);
  assert.equal(pack._inFlightFetches.size, 0);
});

test('explicit ahead/priority overrides on getWgslAsyncOnPack promote demand compute shaders ahead of normal compute', async () => {
  const entries = [
    { hash: 0x3001n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(1) fn c0() {}' },
    { hash: 0x3002n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(2) fn c1() {}' },
    { hash: 0x3003n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(3) fn c2_promoted() {}' },
    { hash: 0x3004n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn v_demoted() -> @builtin(position) vec4<f32> { return vec4<f32>(); }' },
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

  const pack = await loadIndexFromUrl('/shaders/override.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
  });
  const before = requests.length;

  const p0 = rangeFetcher.getWgslAsyncOnPack(pack, 0x3001n);
  const p1 = rangeFetcher.getWgslAsyncOnPack(pack, 0x3002n); // normal compute
  const pDemoted = rangeFetcher.getWgslAsyncOnPack(pack, 0x3004n, { ahead: false }); // explicitly demoted VS
  const pPromoted = rangeFetcher.getWgslAsyncOnPack(pack, 0x3003n, { ahead: true }); // demand-promoted CS

  await new Promise((r) => setTimeout(r, 0));
  releaseFirst();

  const [w0, w1, wDemoted, wPromoted] = await Promise.all([p0, p1, pDemoted, pPromoted]);
  assert.equal(w0, entries[0].wgsl);
  assert.equal(w1, entries[1].wgsl);
  assert.equal(wDemoted, entries[3].wgsl);
  assert.equal(wPromoted, entries[2].wgsl);

  const starts = requests.slice(before).map((r) => r.start);
  assert.deepEqual(starts, [
    pack.entries.get(0x3001n).offset,
    pack.entries.get(0x3003n).offset, // promoted compute jumped ahead of c1 & demoted VS
    pack.entries.get(0x3002n).offset,
    pack.entries.get(0x3004n).offset,
  ]);
});

test('coalesced multi-waiter HTTP Range batching respects 16-entry count cap, slices exact scrambled offsets, and preserves LRU & byte stats', async () => {
  const count = 40;
  const entries = [];
  for (let i = 0; i < count; i += 1) {
    entries.push({
      hash: 0x4000n + BigInt(i),
      stage: i % 2 === 0 ? SHADER_STAGE.VERTEX : SHADER_STAGE.FRAGMENT,
      wgsl: `// shader ${i}\n@vertex fn s_${i}() -> @builtin(position) vec4<f32> { return vec4<f32>(${i}.0); }\n`,
    });
  }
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

  const pack = await loadIndexFromUrl('/shaders/coalesce-40.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
  });
  const tocWireBytes = pack.getStats().rangeBytesFetched;
  const beforeReqs = requests.length;

  // Request shader 0 first (holds slot 1), then enqueue shaders 1..39 in scrambled draw order!
  const p0 = pack.getWgslAsync(entries[0].hash);
  const scrambledIndices = [];
  for (let i = count - 1; i >= 1; i -= 2) scrambledIndices.push(i);
  for (let i = 2; i < count; i += 2) scrambledIndices.push(i);
  const restPromises = scrambledIndices.map((idx) => pack.getWgslAsync(entries[idx].hash));

  await new Promise((r) => setTimeout(r, 0));
  assert.equal(pack._rangeFetchWaiters.length, count - 1);
  releaseFirst();

  const w0 = await p0;
  const restWgsls = await Promise.all(restPromises);
  assert.equal(w0, entries[0].wgsl);
  for (let i = 0; i < scrambledIndices.length; i += 1) {
    assert.equal(restWgsls[i], entries[scrambledIndices[i]].wgsl);
  }

  const dataReqs = requests.slice(beforeReqs);
  // 1 initial slot fetch + ceil(39 / 16) = 3 coalesced batches => exactly 4 HTTP requests!
  assert.equal(
    dataReqs.length,
    4,
    `expected 40 graphics shaders to collapse into 4 HTTP Range requests (1 + 16 + 16 + 7), got ${dataReqs.length}`
  );

  // Verify wire byte accounting has zero double-counting.
  const actualDataWireBytes = dataReqs.reduce((acc, r) => acc + r.length, 0);
  const stats = pack.getStats();
  assert.equal(stats.rangeBytesFetched, tocWireBytes + actualDataWireBytes);
  assert.equal(stats.coalescedRangeFetches, 3);
  assert.equal(stats.coalescedEntriesFetched, 39);
  assert.equal(stats.httpRequestsSavedByCoalescing, 36);
  assert.equal(stats.activeRangeFetches, 0);
  assert.equal(stats.inFlightCount, 0);

  // Every shader must be cached in the LRU cache with exact byte accounting.
  for (const e of entries) {
    assert.equal(pack.hasCachedWgslText(e.hash), true);
  }
  const totalPayloadBytes = entries.reduce((acc, e) => acc + e.wgsl.length, 0);
  assert.equal(stats.cachedWgslBytes, totalPayloadBytes);
});

test('coalesced multi-waiter batching respects 64 KiB max gap and 1 MiB max span caps', async () => {
  // Build: [g0 (tiny), g1 (tiny), filler (72 KiB compute), g2 (tiny), g3 (tiny), g4 (450 KiB), g5 (450 KiB), g6 (450 KiB)]
  const pad72k = ' '.repeat(72 * 1024);
  const pad450k = ' '.repeat(450 * 1024);
  const entries = [
    { hash: 0x5000n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn g0() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
    { hash: 0x5001n, stage: SHADER_STAGE.FRAGMENT, wgsl: '@fragment fn g1() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }' },
    { hash: 0x5099n, stage: SHADER_STAGE.COMPUTE, wgsl: `@compute @workgroup_size(1) fn fill() {/*${pad72k}*/}` },
    { hash: 0x5002n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn g2() -> @builtin(position) vec4<f32> { return vec4<f32>(2.0); }' },
    { hash: 0x5003n, stage: SHADER_STAGE.FRAGMENT, wgsl: '@fragment fn g3() -> @location(0) vec4<f32> { return vec4<f32>(3.0); }' },
    { hash: 0x5004n, stage: SHADER_STAGE.VERTEX, wgsl: `@vertex fn g4() -> @builtin(position) vec4<f32> {/*${pad450k}*/ return vec4<f32>(4.0); }` },
    { hash: 0x5005n, stage: SHADER_STAGE.FRAGMENT, wgsl: `@fragment fn g5() -> @location(0) vec4<f32> {/*${pad450k}*/ return vec4<f32>(5.0); }` },
    { hash: 0x5006n, stage: SHADER_STAGE.VERTEX, wgsl: `@vertex fn g6() -> @builtin(position) vec4<f32> {/*${pad450k}*/ return vec4<f32>(6.0); }` },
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

  const pack = await loadIndexFromUrl('/shaders/caps.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
  });
  const before = requests.length;

  // Hold slot 1 with g0, then queue g1, g2, g3 (g1..g2 has >72 KiB gap -> must NOT coalesce across filler!),
  // and g4, g5, g6 (each ~450 KiB -> g2+g3+g4+g5 is ~900 KiB <= 1 MiB, g6 pushes past 1 MiB -> must split!).
  const promises = [0x5000n, 0x5001n, 0x5002n, 0x5003n, 0x5004n, 0x5005n, 0x5006n].map((h) =>
    pack.getWgslAsync(h)
  );
  await new Promise((r) => setTimeout(r, 0));
  releaseFirst();

  const results = await Promise.all(promises);
  assert.equal(results[0], entries[0].wgsl);
  assert.equal(results[1], entries[1].wgsl);
  assert.equal(results[2], entries[3].wgsl);
  assert.equal(results[3], entries[4].wgsl);
  assert.equal(results[4], entries[5].wgsl);
  assert.equal(results[5], entries[6].wgsl);
  assert.equal(results[6], entries[7].wgsl);

  const dataReqs = requests.slice(before);
  const filler = pack.entries.get(0x5099n);
  // No single request may span across the 72 KiB gap filler, and no request may exceed 1 MiB.
  for (const r of dataReqs) {
    assert.ok(
      r.length <= rangeFetcher.DEFAULT_DEMAND_COALESCE_MAX_SPAN_BYTES,
      `coalesced span ${r.length} exceeded 1 MiB cap`
    );
    const bridgesFiller = r.start < filler.offset && r.end >= filler.offset + filler.length;
    assert.equal(bridgesFiller, false, `request ${r.range} must not bridge >64 KiB gap`);
  }
  // Expected: [g0], [g1], [g2+g3+g4+g5 (~900 KiB)], [g6 (~450 KiB)] => 4 requests!
  assert.equal(dataReqs.length, 4);
});

test('coalesced batch HTTP failure falls back cleanly to isolated individual retries without poisoning healthy peers', async () => {
  const entries = [
    { hash: 0x6000n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn lead0() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
    { hash: 0x6001n, stage: SHADER_STAGE.FRAGMENT, wgsl: '@fragment fn ok1() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }' },
    { hash: 0x6002n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn bad2() -> @builtin(position) vec4<f32> { return vec4<f32>(2.0); }' },
    { hash: 0x6003n, stage: SHADER_STAGE.FRAGMENT, wgsl: '@fragment fn ok3() -> @location(0) vec4<f32> { return vec4<f32>(3.0); }' },
  ];
  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  let releaseFirst = null;
  let held = false;
  let bad2Meta = null;
  let batchFailedCount = 0;

  const { fetchImpl } = makeRangedFetch(buf, {
    onRequest: async (req) => {
      if (!held && req.start !== 0) {
        held = true;
        await new Promise((r) => {
          releaseFirst = r;
        });
        return null;
      }
      // Fail any coalesced multi-entry batch request with HTTP 500!
      if (bad2Meta && req.start !== 0 && req.length > 100) {
        batchFailedCount += 1;
        return { ok: false, status: 500, statusText: 'Coalesced Batch Boom', headers: new Map() };
      }
      // Permanently fail ONLY bad2 on its individual request with non-retryable HTTP 404!
      if (bad2Meta && req.start === bad2Meta.offset && req.length === bad2Meta.length) {
        return { ok: false, status: 404, statusText: 'Not Found', headers: new Map() };
      }
      return null;
    },
  });

  const pack = await loadIndexFromUrl('/shaders/batch-fallback.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
    maxRangeFetchRetries: 0, // Even with 0 retries, coalesced batch failure must isolate via individual fallback!
  });
  bad2Meta = pack.entries.get(0x6002n);

  const p0 = pack.getWgslAsync(0x6000n);
  const p1 = pack.getWgslAsync(0x6001n);
  const p2 = pack.getWgslAsync(0x6002n);
  const p3 = pack.getWgslAsync(0x6003n);

  await new Promise((r) => setTimeout(r, 0));
  releaseFirst();

  const [r0, r1, r2, r3] = await Promise.allSettled([p0, p1, p2, p3]);
  assert.equal(batchFailedCount, 1, 'expected 1 coalesced batch attempt to fail and fall back');
  assert.equal(r0.status, 'fulfilled');
  assert.equal(r0.value, entries[0].wgsl);
  assert.equal(r1.status, 'fulfilled');
  assert.equal(r1.value, entries[1].wgsl);
  assert.equal(r2.status, 'rejected');
  assert.equal(r2.reason.httpStatus, 404);
  assert.equal(r3.status, 'fulfilled');
  assert.equal(r3.value, entries[3].wgsl);

  assert.equal(pack._activeRangeFetches, 0);
  assert.equal(pack._rangeFetchWaiters.length, 0);
  assert.equal(pack._inFlightFetches.size, 0);
});

test('pack.reset() mid-coalesced-batch rejects lead and all claimed peers cleanly with zero cache or slot leaks', async () => {
  const entries = [
    { hash: 0x7000n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn r0() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
    { hash: 0x7001n, stage: SHADER_STAGE.FRAGMENT, wgsl: '@fragment fn r1() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }' },
    { hash: 0x7002n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn r2() -> @builtin(position) vec4<f32> { return vec4<f32>(2.0); }' },
  ];
  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  let releaseFirst = null;
  let releaseBatch = null;
  let dataCount = 0;

  const { fetchImpl } = makeRangedFetch(buf, {
    onRequest: async (req) => {
      if (req.start === 0) return null;
      dataCount += 1;
      if (dataCount === 1) {
        await new Promise((r) => { releaseFirst = r; });
      } else if (dataCount === 2) {
        await new Promise((r) => { releaseBatch = r; });
      }
      return null;
    },
  });

  const pack = await loadIndexFromUrl('/shaders/reset-batch.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
  });

  const p0 = pack.getWgslAsync(0x7000n);
  const p1 = pack.getWgslAsync(0x7001n);
  const p2 = pack.getWgslAsync(0x7002n);

  await new Promise((r) => setTimeout(r, 0));
  releaseFirst();
  await p0;
  // Wait for p1 to claim p2 and start the coalesced HTTP request.
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(typeof releaseBatch, 'function');
  assert.equal(pack._rangeFetchWaiters.length, 0, 'p2 should be claimed out of _rangeFetchWaiters');

  pack.reset({ reason: new Error('mid-batch reset') });
  await assert.rejects(() => p1, /mid-batch reset/);
  await assert.rejects(() => p2, /mid-batch reset/);

  releaseBatch();
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(pack._activeRangeFetches, 0);
  assert.equal(pack._rangeFetchWaiters.length, 0);
  assert.equal(pack._inFlightFetches.size, 0);
  assert.equal(pack._wgslCache.size, 0);
});

test('DEFAULT_RANGE_FETCH_TIMEOUT_MS is raised to 60000ms and remains configurable via options', async () => {
  assert.equal(DEFAULT_RANGE_FETCH_TIMEOUT_MS, 60000);
  assert.strictEqual(rangeFetcher.DEFAULT_RANGE_FETCH_TIMEOUT_MS, DEFAULT_RANGE_FETCH_TIMEOUT_MS);

  const entries = [
    { hash: 0x8000n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn t0() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
  ];
  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  let attempts = 0;
  const { fetchImpl } = makeRangedFetch(buf, {
    onRequest: async (req) => {
      if (req.start === 0) return null;
      attempts += 1;
      if (attempts === 1) {
        return new Promise(() => {}); // Hang attempt 1 so custom 25ms timeout fires
      }
      return null;
    },
  });

  const pack = await loadIndexFromUrl('/shaders/timeout-opt.wgsl.pack', {
    fetch: fetchImpl,
    rangeFetchTimeoutMs: 25,
    maxRangeFetchRetries: 1,
    rangeRetryDelayMs: 5,
  });

  const wgsl = await pack.getWgslAsync(0x8000n);
  assert.equal(wgsl, entries[0].wgsl);
  assert.equal(attempts, 2);
  assert.equal(pack.getStats().rangeFetchRetries, 1);
});
