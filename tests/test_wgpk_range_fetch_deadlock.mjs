import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import {
  WGPK_VERSION_V2,
  SHADER_STAGE,
  buildWgslPackBuffer,
  loadIndexFromUrl,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const rangeFetcher = require('../web/workers/wgpk_range_fetcher.js');
const demandCoalescer = require('../web/workers/wgpk_demand_coalescer.js');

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
      const override = await opts.onRequest(req, view);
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
          ['etag', opts.etag || '"deadlock-v1"'],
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
        ['etag', opts.etag || '"deadlock-v1"'],
      ]),
      arrayBuffer: async () => slice.buffer,
    };
  };
  return { fetchImpl, requests };
}

test('all limit=3 concurrent coalesced batches failing simultaneously recover to active=0 and resolve 100% of queued waiters', async () => {
  // 3 initial hold shaders + 3 separate offset clusters (each separated by >64 KiB gap so all 3 slots
  // grab distinct concurrent coalesced batches!) + compute cluster.
  const pad72k = ' '.repeat(72 * 1024);
  const entries = [];
  const holdHashes = [];
  const batchHashes = [];

  for (let i = 0; i < 3; i += 1) {
    const hash = 0x10000n + BigInt(i);
    holdHashes.push(hash);
    entries.push({
      hash,
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `@compute @workgroup_size(1) fn hold_${i}() {}`,
    });
  }

  for (let cluster = 0; cluster < 4; cluster += 1) {
    // 72 KiB compute filler between clusters so each cluster coalesces into its own batch.
    entries.push({
      hash: 0x90000n + BigInt(cluster),
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `@compute @workgroup_size(1) fn gap_${cluster}() {/*${pad72k}*/}`,
    });
    const isGfx = cluster < 3;
    for (let j = 0; j < 6; j += 1) {
      const hash = 0x20000n + BigInt(cluster * 100 + j);
      batchHashes.push(hash);
      entries.push({
        hash,
        stage: isGfx
          ? j % 2 === 0
            ? SHADER_STAGE.VERTEX
            : SHADER_STAGE.FRAGMENT
          : SHADER_STAGE.COMPUTE,
        wgsl: isGfx
          ? `@vertex fn c${cluster}_s${j}() -> @builtin(position) vec4<f32> { return vec4<f32>(${j}.0); }`
          : `@compute @workgroup_size(1) fn cs${cluster}_s${j}() { /* payload ${j} */ }`,
      });
    }
  }

  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  const holdReleases = [];
  let initialHeld = 0;
  let concurrentBatchFails = 0;
  let inFlightBatches = 0;
  let releaseFailingBatches = null;
  const allThreeBatchesBarrier = new Promise((resolve) => {
    releaseFailingBatches = resolve;
  });

  const { fetchImpl } = makeRangedFetch(buf, {
    onRequest: async (req) => {
      if (req.start === 0) return null;
      if (initialHeld < 3) {
        initialHeld += 1;
        await new Promise((resolve) => holdReleases.push(resolve));
        return null;
      }
      // Every coalesced multi-entry batch (>160 bytes) stalls until all 3 slots hold failing batches,
      // then ALL 3 fail simultaneously with different error classes (HTTP 500, network throw, timeout)!
      if (req.length > 160) {
        inFlightBatches += 1;
        const idx = inFlightBatches;
        if (idx === 3) {
          releaseFailingBatches();
        }
        if (idx <= 3) {
          await allThreeBatchesBarrier;
          concurrentBatchFails += 1;
          if (idx === 1) {
            return { ok: false, status: 500, statusText: 'Simultaneous Batch 500', headers: new Map() };
          }
          if (idx === 2) {
            throw new TypeError('Failed to fetch (simulated ECONNRESET)');
          }
          // Slot 3: hang until timeout aborts it!
          return new Promise(() => {});
        }
      }
      return null;
    },
  });

  const pack = await loadIndexFromUrl('/shaders/all-3-batch-fail.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 3,
    maxRangeFetchRetries: 1,
    rangeRetryDelayMs: 2,
    rangeFetchTimeoutMs: 40,
  });

  // Occupy all 3 slots with holdHashes, then queue all 4 clusters (24 shaders) while slots are full.
  const holdPromises = holdHashes.map((h) => pack.getWgslAsync(h));
  const batchPromises = batchHashes.map((h) => pack.getWgslAsync(h));

  await new Promise((r) => setTimeout(r, 5));
  assert.equal(holdReleases.length, 3, 'all 3 semaphore slots must be occupied');
  assert.equal(pack._activeRangeFetches, 3);
  assert.equal(pack._rangeFetchWaiters.length, batchHashes.length);

  // Release all 3 initial holds so 3 coalesced batches enter all 3 slots simultaneously and ALL 3 fail!
  for (const r of holdReleases) r();

  const [holdResults, batchResults] = await Promise.all([
    Promise.all(holdPromises),
    Promise.all(batchPromises),
  ]);

  assert.equal(concurrentBatchFails, 3, 'all 3 concurrent coalesced batches must have failed simultaneously');
  assert.equal(holdResults.length, 3);
  for (let i = 0; i < batchHashes.length; i += 1) {
    const expected = entries.find((e) => e.hash === batchHashes[i]).wgsl;
    assert.equal(batchResults[i], expected, `shader ${i} must resolve byte-exact after batch fallback`);
  }

  assert.ok(pack._peakConcurrentRangeFetches <= 3, 'semaphore limit=3 must never be exceeded');
  assert.equal(pack._activeRangeFetches, 0, 'active slots must return to 0');
  assert.equal(pack._rangeFetchWaiters.length, 0, 'waiter queue must be empty');
  assert.equal(pack._inFlightFetches.size, 0, 'in-flight map must be empty');
  assert.equal(
    pack._claimedCoalescedWaiters ? pack._claimedCoalescedWaiters.size : 0,
    0,
    'claimed coalesced waiter set must be empty'
  );
});

test('fetch() whose headers resolve immediately but response.arrayBuffer() stalls is aborted by timeout, cancels body, releases slot, and retries cleanly', async () => {
  const entries = [
    { hash: 0x30001n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn stalled_body_0() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
    { hash: 0x30002n, stage: SHADER_STAGE.FRAGMENT, wgsl: '@fragment fn stalled_body_1() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }' },
    { hash: 0x30003n, stage: SHADER_STAGE.COMPUTE, wgsl: '@compute @workgroup_size(1) fn stalled_body_2() {}' },
  ];
  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });

  const attemptsByRange = new Map();
  let bodyCancelCount = 0;
  let signalAbortedCount = 0;

  const { fetchImpl } = makeRangedFetch(buf, {
    onRequest: async (req, view) => {
      if (req.start === 0) return null;
      const attempt = (attemptsByRange.get(req.range) || 0) + 1;
      attemptsByRange.set(req.range, attempt);
      if (attempt === 1) {
        const signal = req.init && req.init.signal ? req.init.signal : null;
        if (signal) {
          signal.addEventListener('abort', () => {
            signalAbortedCount += 1;
          }, { once: true });
        }
        // Headers resolve IMMEDIATELY with 206 Partial Content, but arrayBuffer() hangs FOREVER!
        return {
          ok: true,
          status: 206,
          headers: new Map([
            ['content-range', `bytes ${req.start}-${req.end}/${view.byteLength}`],
            ['content-length', String(req.length)],
            ['etag', '"deadlock-v1"'],
          ]),
          body: {
            cancel: async () => {
              bodyCancelCount += 1;
            },
          },
          arrayBuffer: () => new Promise(() => {}),
        };
      }
      return null;
    },
  });

  const pack = await loadIndexFromUrl('/shaders/stalled-body.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 3,
    rangeFetchTimeoutMs: 30,
    maxRangeFetchRetries: 2,
    rangeRetryDelayMs: 5,
  });

  // Launch all 3 concurrently so all 3 slots stall inside response.arrayBuffer() at once!
  const results = await Promise.all(entries.map((e) => pack.getWgslAsync(e.hash)));
  for (let i = 0; i < entries.length; i += 1) {
    assert.equal(results[i], entries[i].wgsl);
  }

  assert.equal(bodyCancelCount, 3, 'all 3 stalled response bodies must be cancelled on timeout');
  assert.equal(signalAbortedCount, 3, 'all 3 AbortController signals must abort on body timeout');
  assert.equal(pack._activeRangeFetches, 0);
  assert.equal(pack._rangeFetchWaiters.length, 0);
  assert.equal(pack._inFlightFetches.size, 0);
  assert.equal(pack.getStats().rangeFetchRetries, 3);
});

test('same-band compute coalescing drains 80 queued compute shaders in bounded batches without crossing into graphics band', async () => {
  const entries = [];
  const computeHashes = [];
  const gfxHashes = [];

  for (let i = 0; i < 80; i += 1) {
    const hash = 0x40000n + BigInt(i);
    computeHashes.push(hash);
    entries.push({
      hash,
      stage: SHADER_STAGE.COMPUTE,
      wgsl: `@compute @workgroup_size(1) fn cs_${i}() { /* compute shader ${i} */ }`,
    });
  }
  for (let i = 0; i < 8; i += 1) {
    const hash = 0x41000n + BigInt(i);
    gfxHashes.push(hash);
    entries.push({
      hash,
      stage: i % 2 === 0 ? SHADER_STAGE.VERTEX : SHADER_STAGE.FRAGMENT,
      wgsl: `@vertex fn gfx_${i}() -> @builtin(position) vec4<f32> { return vec4<f32>(${i}.0); }`,
    });
  }

  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  let releaseFirst = null;
  let held = false;
  const { fetchImpl, requests } = makeRangedFetch(buf, {
    onRequest: async (req) => {
      if (!held && req.start !== 0) {
        held = true;
        await new Promise((r) => { releaseFirst = r; });
      }
      return null;
    },
  });

  const pack = await loadIndexFromUrl('/shaders/compute-coalesce.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
  });
  const before = requests.length;

  // Burst 80 compute shaders, then 8 graphics shaders while slot 1 is held.
  const csPromises = computeHashes.map((h) => pack.getWgslAsync(h));
  const gfxPromises = gfxHashes.map((h) => pack.getWgslAsync(h));
  await new Promise((r) => setTimeout(r, 0));
  releaseFirst();

  const [csResults, gfxResults] = await Promise.all([
    Promise.all(csPromises),
    Promise.all(gfxPromises),
  ]);
  for (let i = 0; i < computeHashes.length; i += 1) {
    assert.equal(csResults[i], entries[i].wgsl);
  }
  for (let i = 0; i < gfxHashes.length; i += 1) {
    assert.equal(gfxResults[i], entries[80 + i].wgsl);
  }

  const dataReqs = requests.slice(before);
  // 1 initial compute[0] + 1 coalesced graphics batch (8) + ceil(79 / 16) = 5 coalesced compute batches = 7 HTTP requests!
  assert.equal(dataReqs.length, 7, `expected 88 shaders to collapse into 7 HTTP requests, got ${dataReqs.length}`);
  // Request 1 must cover ONLY the graphics band (strictly ahead of compute[1..79]).
  const firstGfx = pack.entries.get(gfxHashes[0]);
  const lastGfx = pack.entries.get(gfxHashes[7]);
  assert.equal(dataReqs[1].start, firstGfx.offset);
  assert.equal(dataReqs[1].end, lastGfx.offset + lastGfx.length - 1);
  assert.equal(pack._activeRangeFetches, 0);
  assert.equal(pack._rangeFetchWaiters.length, 0);
});

test('server-capped 206 continuation strips stale demand metadata so continuation never coalesces or mismatches offset', async () => {
  const bigBody = 'x'.repeat(400);
  const entries = [
    { hash: 0x50001n, stage: SHADER_STAGE.VERTEX, wgsl: `@vertex fn big_vs() -> @builtin(position) vec4<f32> { /*${bigBody}*/ return vec4<f32>(0.0); }` },
    { hash: 0x50002n, stage: SHADER_STAGE.FRAGMENT, wgsl: '@fragment fn small_fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }' },
  ];
  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  const { fetchImpl } = makeRangedFetch(buf, {
    onRequest: async (req, view) => {
      if (req.start === 0) return null;
      // Server caps every data 206 response to at most 128 bytes!
      const cappedEnd = Math.min(req.end, req.start + 127);
      const slice = view.slice(req.start, cappedEnd + 1);
      return {
        ok: true,
        status: 206,
        headers: new Map([
          ['content-range', `bytes ${req.start}-${cappedEnd}/${view.byteLength}`],
          ['content-length', String(slice.byteLength)],
          ['etag', '"deadlock-v1"'],
        ]),
        arrayBuffer: async () => slice.buffer,
      };
    },
  });

  const pack = await loadIndexFromUrl('/shaders/capped-cont.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
  });

  const [w0, w1] = await Promise.all([
    pack.getWgslAsync(0x50001n),
    pack.getWgslAsync(0x50002n),
  ]);
  assert.equal(w0, entries[0].wgsl);
  assert.equal(w1, entries[1].wgsl);
  assert.equal(pack._activeRangeFetches, 0);
  assert.equal(pack._rangeFetchWaiters.length, 0);
});

test('pack.reset() synchronously cancels claimed coalesced peers even if lead fetch hangs without AbortController', async () => {
  const entries = [
    { hash: 0x60001n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn h0() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
    { hash: 0x60002n, stage: SHADER_STAGE.FRAGMENT, wgsl: '@fragment fn h1() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }' },
    { hash: 0x60003n, stage: SHADER_STAGE.VERTEX, wgsl: '@vertex fn h2() -> @builtin(position) vec4<f32> { return vec4<f32>(2.0); }' },
  ];
  const buf = buildWgslPackBuffer(entries, { version: WGPK_VERSION_V2 });
  let releaseFirst = null;
  let dataCount = 0;

  const { fetchImpl } = makeRangedFetch(buf, {
    onRequest: async (req) => {
      if (req.start === 0) return null;
      dataCount += 1;
      if (dataCount === 1) {
        await new Promise((r) => { releaseFirst = r; });
        return null;
      }
      // Coalesced batch hangs forever and ignores signal!
      return new Promise(() => {});
    },
  });

  const pack = await loadIndexFromUrl('/shaders/reset-claimed.wgsl.pack', {
    fetch: fetchImpl,
    maxConcurrentRangeFetches: 1,
    rangeFetchTimeoutMs: 0,
  });

  // Simulate environment where pack._abortController is absent while batch is active.
  pack._abortController = null;

  const p0 = pack.getWgslAsync(0x60001n);
  const p1 = pack.getWgslAsync(0x60002n);
  const p2 = pack.getWgslAsync(0x60003n);
  // Suppress unhandled rejection on p1 since p1's fetch ignores signal when _abortController is null.
  p1.catch(() => {});

  await new Promise((r) => setTimeout(r, 0));
  releaseFirst();
  await p0;
  await new Promise((r) => setTimeout(r, 5));

  assert.equal(pack._claimedCoalescedWaiters.size, 1, 'p2 must be tracked as a claimed coalesced peer');
  pack.reset({ reason: new Error('force-reset') });

  // p2 must reject immediately via abortClaimedCoalescedPeers even though lead p1 has no AbortController!
  await assert.rejects(() => p2, /force-reset/);
  assert.equal(pack._activeRangeFetches, 0);
  assert.equal(pack._claimedCoalescedWaiters.size, 0);
});

test('releaseRangeFetchSlotOnPack skips already-settled waiters without leaking a semaphore slot', () => {
  const sem = new rangeFetcher.WgpkRangeSemaphore(1);
  assert.equal(sem.acquire(), null);
  assert.equal(sem.active, 1);

  let wokeLive = false;
  sem._rangeFetchWaiters.push(
    { resolve: () => false }, // already-settled waiter
    null,                     // malformed entry
    { resolve: () => { wokeLive = true; return true; } }
  );

  sem.release();
  assert.equal(wokeLive, true, 'must skip settled/null entries and wake the next live waiter');
  assert.equal(sem.active, 1);
  assert.equal(sem.waiting, 0);

  // If only already-settled entries remain, release() must decrement active back to 0!
  sem._rangeFetchWaiters.push({ resolve: () => false });
  sem.release();
  assert.equal(sem.active, 0, 'must decrement active to 0 when no live waiter remains');
});

test('wgpk_demand_coalescer.js loads cleanly in a classic Web Worker VM and is double-load idempotent', () => {
  const src = readFileSync(new URL('../web/workers/wgpk_demand_coalescer.js', import.meta.url), 'utf8');
  const ctx = vm.createContext({});
  ctx.globalThis = ctx;
  ctx.self = ctx;
  vm.runInContext(src, ctx, { filename: 'wgpk_demand_coalescer.js' });
  const first = ctx.PlayGta6WgpkDemandCoalescer;
  assert.ok(first && typeof first.claimCoalescedDemandPeers === 'function');
  for (const key of Object.keys(demandCoalescer)) {
    assert.ok(key in first, `classic worker global missing export ${key}`);
  }
  vm.runInContext(src, ctx, { filename: 'wgpk_demand_coalescer.js' });
  assert.strictEqual(ctx.PlayGta6WgpkDemandCoalescer, first);
});
