import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const adaptiveMod = require('../web/workers/io_adaptive_slab.js');
const opfsMod = require('../web/workers/io_opfs_store.js');
const rangeMod = require('../web/workers/io_range_cache.js');
const ioWorkerMod = require('../web/workers/io_worker.js');

const { ImmutableHttpfsCache } = rangeMod;
const {
  IoOpfsStore,
  DEFAULT_OPFS_L2_MAX_BYTES,
  DEFAULT_OPFS_L2_FALLBACK_MAX_BYTES,
  DEFAULT_OPFS_L2_QUOTA_RATIO,
  MAX_OPFS_L2_TRACKED_ENTRIES,
  isWorldStreamingOpfsL2Path,
  computeOpfsL2BudgetFromQuota,
} = opfsMod;
const { IoWorkerController } = ioWorkerMod;

function patternByteAt(offset, seed) {
  return ((offset * 37) ^ ((offset >>> 8) * 17) ^ ((offset >>> 16) * 13) ^ seed) & 0xff;
}

function fillExpected(offset, len, seed) {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) {
    out[i] = patternByteAt(offset + i, seed);
  }
  return out;
}

function createVirtualRangeFetch(fileSpecs) {
  const requests = [];
  const headRequests = [];
  const fetchImpl = async (url, init = {}) => {
    const method = (init && init.method) || 'GET';
    const spec = fileSpecs[url];
    if (!spec) {
      return {
        ok: false,
        status: 404,
        headers: new Map(),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }
    const total = spec.size;
    const seed = spec.seed ?? 0x5a;
    const etag = spec.etag ?? `"etag-${total}-${seed}"`;

    if (method === 'HEAD') {
      headRequests.push({ url });
      return {
        ok: true,
        status: 200,
        headers: new Map([
          ['content-length', String(total)],
          ['etag', etag],
        ]),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    const headers = (init && init.headers) || {};
    const range = headers.Range || headers.range || '';
    const m = /^bytes=(\d+)-(\d+)$/.exec(range);
    const start = m ? Number(m[1]) : 0;
    const end = Math.min(total - 1, m ? Number(m[2]) : total - 1);
    const len = end >= start ? end - start + 1 : 0;
    requests.push({ url, start, end, len });

    if (typeof spec.onRequest === 'function') {
      await spec.onRequest({ url, start, end, len });
    }

    const body = fillExpected(start, len, seed);
    return {
      ok: true,
      status: 206,
      headers: new Map([
        ['content-range', `bytes ${start}-${end}/${total}`],
        ['etag', etag],
      ]),
      async arrayBuffer() {
        return body.buffer;
      },
    };
  };
  return { fetchImpl, requests, headRequests };
}

function createMockOpfsDir() {
  const files = new Map();
  let syncReads = 0;
  let syncWrites = 0;

  const makeHandle = (name) => ({
    async createSyncAccessHandle() {
      return {
        getSize() {
          const cur = files.get(name);
          return cur ? cur.byteLength : 0;
        },
        read(buf, opts = {}) {
          syncReads += 1;
          const cur = files.get(name) || new Uint8Array(0);
          const at = opts.at || 0;
          if (at >= cur.byteLength) return 0;
          const n = Math.min(buf.byteLength, cur.byteLength - at);
          buf.set(cur.subarray(at, at + n), 0);
          return n;
        },
        write(data, opts = {}) {
          syncWrites += 1;
          const at = opts.at || 0;
          const src = data instanceof Uint8Array ? data : new Uint8Array(data);
          const prev = files.get(name) || new Uint8Array(0);
          const nextLen = Math.max(prev.byteLength, at + src.byteLength);
          const next = new Uint8Array(nextLen);
          next.set(prev, 0);
          next.set(src, at);
          files.set(name, next);
          return src.byteLength;
        },
        truncate(len) {
          const prev = files.get(name) || new Uint8Array(0);
          files.set(name, prev.slice(0, len));
        },
        flush() {},
        close() {},
      };
    },
    async getFile() {
      const cur = files.get(name) || new Uint8Array(0);
      return {
        size: cur.byteLength,
        slice(s, e) {
          const sub = cur.slice(s, e);
          return { async arrayBuffer() { return sub.buffer; } };
        },
        async arrayBuffer() {
          return cur.slice().buffer;
        },
      };
    },
    async createWritable() {
      let buf = new Uint8Array(0);
      return {
        async write(data) {
          const src = data instanceof Uint8Array ? data : new Uint8Array(data);
          buf = src.slice();
        },
        async close() {
          files.set(name, buf);
        },
        async abort() {},
      };
    },
  });

  const dir = {
    async getFileHandle(name, opts = {}) {
      if (!files.has(name)) {
        if (opts.create) {
          files.set(name, new Uint8Array(0));
        } else {
          const err = new Error(`Not found: ${name}`);
          err.name = 'NotFoundError';
          throw err;
        }
      }
      return makeHandle(name);
    },
    async removeEntry(name) {
      files.delete(name);
    },
    async *keys() {
      for (const k of files.keys()) {
        yield k;
      }
    },
  };

  return {
    dir,
    files,
    getStats: () => ({ fileCount: files.size, syncReads, syncWrites }),
  };
}

// ---------------------------------------------------------------------------
// 1. DirectStorage random .rpf9 workload: low read amplification + byte-exact
// ---------------------------------------------------------------------------

test('random DirectStorage .rpf9 reads (16 KiB - 512 KiB scattered) maintain low read amplification (<= 1.35x)', async () => {
  const RPF = '/game/x64_world.rpf';
  const fileSize = 128 * 1024 * 1024;
  const seed = 0x3c;
  const { fetchImpl, requests } = createVirtualRangeFetch({
    [RPF]: { size: fileSize, seed },
  });

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 1,
    opfsDir: null,
  });

  await cache.open(RPF);

  // Realistic DirectStorage world-streaming scatter: mix of 16 KiB headers, 64 KiB tables,
  // 256 KiB / 384 KiB / 512 KiB textures & drawables across 128 MiB (previously, every >= 256 KiB
  // read promoted to 2 MiB slabs and latched tier=1 for the next 4 random reads -> >3.5x amp!).
  const plan = [
    [5 * 1024 * 1024 + 4096, 300 * 1024],
    [18 * 1024 * 1024 + 8192, 32 * 1024],
    [41 * 1024 * 1024 + 16384, 512 * 1024],
    [9 * 1024 * 1024, 64 * 1024],
    [77 * 1024 * 1024 + 32768, 384 * 1024],
    [93 * 1024 * 1024 + 4096, 16 * 1024],
    [62 * 1024 * 1024 + 20480, 256 * 1024],
    [110 * 1024 * 1024, 128 * 1024],
    [29 * 1024 * 1024 + 12288, 448 * 1024],
    [84 * 1024 * 1024 + 4096, 64 * 1024],
    [101 * 1024 * 1024 + 65536, 768 * 1024],
    [15 * 1024 * 1024 + 4096, 32 * 1024],
  ];

  let deliveredBytes = 0;
  for (const [off, len] of plan) {
    const dst = new Uint8Array(len);
    const got = await cache.readInto(RPF, off, len, dst, 0);
    assert.equal(got, len);
    assert.deepEqual(dst, fillExpected(off, len, seed));
    deliveredBytes += got;
  }
  await cache.waitForPrefetches();

  const stats = cache.getStats();
  const readAmp = stats.bytesFetched / deliveredBytes;
  assert.ok(
    readAmp <= 1.35,
    `Expected random DirectStorage read amplification <= 1.35x, got ${readAmp.toFixed(2)}x (fetched ${stats.bytesFetched} for ${deliveredBytes})`,
  );
  assert.equal(
    stats.slabPrefetchesScheduled,
    0,
    'Scattered random reads must trigger ZERO speculative 2 MiB prefetches',
  );
  assert.equal(
    requests.some((r) => r.len >= 2 * 1024 * 1024),
    false,
    'Random reads up to 768 KiB must fetch compact coalesced chunks instead of 2 MiB slabs',
  );
});

test('tiny sequential RPF header reads (6 x 4 KiB = 24 KiB) do not prematurely promote to 2 MiB slabs', async () => {
  const RPF = '/game/common.rpf';
  const { fetchImpl, requests } = createVirtualRangeFetch({
    [RPF]: { size: 32 * 1024 * 1024, seed: 0x11 },
  });

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 1,
    opfsDir: null,
  });

  const base = 4 * 1024 * 1024;
  for (let i = 0; i < 6; i += 1) {
    const out = await cache.read(RPF, base + i * 4096, 4096);
    assert.deepEqual(out, fillExpected(base + i * 4096, 4096, 0x11));
  }
  await cache.waitForPrefetches();

  assert.equal(requests.length, 1, '6 x 4 KiB reads inside one 64 KiB chunk should issue 1 fetch');
  assert.equal(requests[0].len, 64 * 1024);
  assert.equal(cache.getStats().adaptiveSlab.sequentialPromotions, 0);
  assert.equal(cache.getStats().slabPrefetchesScheduled, 0);
});

// ---------------------------------------------------------------------------
// 2. Sequential promotion, halfway prefetch gating, OOO tolerance & instant distant-seek demotion
// ---------------------------------------------------------------------------

test('sequential streaming promotes to 2 MiB slabs, prefetches at 50% slab mark, tolerates OOO jitter, and immediately demotes on distant seek', async () => {
  const RPF = '/game/levels/city.rpf';
  const seed = 0x77;
  const { fetchImpl, requests } = createVirtualRangeFetch({
    [RPF]: { size: 64 * 1024 * 1024, seed },
  });

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 1,
    opfsDir: null,
  });

  // 1. Stream first 512 KiB (8 x 64 KiB): promotes to 2 MiB slab 0 on 4th read (256 KiB),
  //    but must NOT prefetch slab 1 yet because stream has not reached the 50% (1 MiB) mark!
  for (let i = 0; i < 8; i += 1) {
    const off = i * 64 * 1024;
    const got = await cache.read(RPF, off, 64 * 1024);
    assert.deepEqual(got, fillExpected(off, 64 * 1024, seed));
  }
  await cache.waitForPrefetches();
  assert.equal(cache.getStats().adaptiveSlab.sequentialPromotions, 1);
  assert.equal(
    cache.getStats().slabPrefetchesScheduled,
    0,
    'Short sequential read in first half of slab 0 must not speculatively prefetch slab 1',
  );

  // 2. Continue streaming through 1 MiB (including slight 8-lane OOO arrival) -> triggers +1 prefetch of slab 1!
  const oooMidOffsets = [
    9 * 64 * 1024,
    8 * 64 * 1024,
    11 * 64 * 1024,
    10 * 64 * 1024,
    13 * 64 * 1024,
    12 * 64 * 1024,
    15 * 64 * 1024,
    14 * 64 * 1024,
    16 * 64 * 1024,
  ];
  for (const off of oooMidOffsets) {
    const got = await cache.read(RPF, off, 64 * 1024);
    assert.deepEqual(got, fillExpected(off, 64 * 1024, seed));
  }
  await cache.waitForPrefetches();
  assert.equal(
    cache.getStats().adaptiveSlab.randomDemotions,
    0,
    '8-lane out-of-order jitter inside sequential frontier must not falsely demote',
  );
  assert.ok(
    cache.getStats().slabPrefetchesCompleted >= 1,
    'Crossing 50% of slab 0 must prefetch slab 1 in background',
  );

  // 3. Reading into slab 1 hits prefetched RAM slab immediately!
  const slab1Start = 2 * 1024 * 1024;
  const s1Bytes = await cache.read(RPF, slab1Start, 64 * 1024);
  assert.deepEqual(s1Bytes, fillExpected(slab1Start, 64 * 1024, seed));
  assert.ok(cache.getStats().prefetchHits >= 1);

  // 4. Distant random seek (40 MiB away) IMMEDIATELY demotes back to chunk tier (64 KiB, NOT 2 MiB!).
  const reqsBeforeSeek = requests.length;
  const distantOff = 42 * 1024 * 1024;
  const distantGot = await cache.read(RPF, distantOff, 32 * 1024);
  assert.deepEqual(distantGot, fillExpected(distantOff, 32 * 1024, seed));

  const seekReqs = requests.slice(reqsBeforeSeek);
  assert.equal(seekReqs.length, 1);
  assert.equal(seekReqs[0].len, 64 * 1024, 'Distant seek must immediately demote and fetch 64 KiB chunk');
  assert.ok(cache.getStats().adaptiveSlab.distantSeekDemotions >= 1);

  // 5. Cross-tier RAM reuse: chunk-tier read overlapping resident slab 0 boundary serves slab 0 half from RAM!
  const reqsBeforeBridge = requests.length;
  const bridgeOff = 2 * 1024 * 1024 - 32 * 1024; // [2 MiB - 32 KiB .. 2 MiB + 32 KiB] in cached slab 0 + slab 1
  const bridgeGot = await cache.read(RPF, bridgeOff, 64 * 1024);
  assert.deepEqual(bridgeGot, fillExpected(bridgeOff, 64 * 1024, seed));
  assert.equal(requests.length, reqsBeforeBridge, 'Read covered by resident slabs must not re-fetch over HTTP');
});

// ---------------------------------------------------------------------------
// 3. Strict RAM cap invariant across perf-profile updates (#1077)
// ---------------------------------------------------------------------------

test('adaptiveSlabSizing keeps combined chunk + slab RAM strictly bounded across perfProfile transitions (#1077)', async () => {
  const RPF = '/game/bounded.rpf';
  const { fetchImpl } = createVirtualRangeFetch({
    [RPF]: { size: 64 * 1024 * 1024, seed: 0x22 },
  });

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    perfProfile: 'balanced', // 128 MiB total budget
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  assert.ok(
    cache.maxBytes + cache.slabMaxBytes <= 128 * 1024 * 1024,
    `Initial adaptive budget must stay <= 128 MiB, got ${cache.maxBytes + cache.slabMaxBytes}`,
  );

  // Switch to 'low' profile (64 MiB total budget) -> combined budget must shrink strictly <= 64 MiB.
  cache.applyPerfProfile('low');
  assert.ok(
    cache.maxBytes + cache.slabMaxBytes <= 64 * 1024 * 1024,
    `Low-profile adaptive budget must stay <= 64 MiB, got ${cache.maxBytes + cache.slabMaxBytes}`,
  );
});

// ---------------------------------------------------------------------------
// 4. OPFS L2 quota-aware SSD scaling, pressure shrinking & hot-tier protection
// ---------------------------------------------------------------------------

test('computeOpfsL2BudgetFromQuota scales to 2 GiB on 10 GiB Chrome quota, caps <= 25%, and shrinks under pressure', () => {
  const GiB = 1024 * 1024 * 1024;
  const MiB = 1024 * 1024;

  assert.equal(DEFAULT_OPFS_L2_MAX_BYTES, 2 * GiB);
  assert.equal(MAX_OPFS_L2_TRACKED_ENTRIES, 65536);
  assert.equal(DEFAULT_OPFS_L2_QUOTA_RATIO, 0.25);

  // Live Chrome report scenario: 10.08 GiB quota, 88.7 MiB usage -> scales to full 2 GiB SSD budget!
  const chromeRes = computeOpfsL2BudgetFromQuota(
    { quota: Math.floor(10.08 * GiB), usage: Math.floor(88.7 * MiB) },
    { currentOpfsBytes: Math.floor(88.7 * MiB) },
  );
  assert.equal(chromeRes.pressure, 'ok');
  assert.equal(chromeRes.maxBytes, 2 * GiB);
  assert.ok(chromeRes.maxBytes <= Math.floor(10.08 * GiB * 0.25));

  // Smaller 1 GiB quota -> conservatively capped to <= 25% (256 MiB).
  const smallQuotaRes = computeOpfsL2BudgetFromQuota({ quota: 1 * GiB, usage: 50 * MiB });
  assert.equal(smallQuotaRes.pressure, 'ok');
  assert.equal(smallQuotaRes.maxBytes, 256 * MiB);

  // Warn pressure (80% usage): shrinks gracefully to <= 50% of ratioCap and respects headroom.
  const warnRes = computeOpfsL2BudgetFromQuota(
    { quota: 10 * GiB, usage: 8 * GiB },
    { currentOpfsBytes: 1 * GiB },
  );
  assert.equal(warnRes.pressure, 'warn');
  assert.ok(warnRes.maxBytes <= Math.floor(10 * GiB * 0.25 * 0.5));
  assert.ok(warnRes.maxBytes > 0);

  // Critical pressure (95% usage): aggressively shrinks budget so OPFS evicts instead of throwing QuotaExceeded.
  const critRes = computeOpfsL2BudgetFromQuota(
    { quota: 10 * GiB, usage: Math.floor(9.5 * GiB) },
    { currentOpfsBytes: 500 * MiB },
  );
  assert.equal(critRes.pressure, 'critical');
  assert.equal(critRes.maxBytes, 0);

  // Unavailable estimate -> conservative 512 MiB fallback.
  const fallbackRes = computeOpfsL2BudgetFromQuota(null);
  assert.equal(fallbackRes.source, 'fallback');
  assert.equal(fallbackRes.maxBytes, DEFAULT_OPFS_L2_FALLBACK_MAX_BYTES);
});

test('world-streaming OPFS L2 caches all non-video .rpf archives, serves warm 64 KiB chunks from persisted 2 MiB slabs, avoids double-counting, and protects hot archives on eviction', async () => {
  const SHADERS = '/game/shaders.rpf';
  const WORLD = '/game/levels/vice_city.rpf';
  const MOVIES = '/game/movies.rpf';
  const BK2 = '/game/movies/intro.bk2';
  const fileSize = 8 * 1024 * 1024;
  const mockOpfs = createMockOpfsDir();

  // Verify world-streaming OPFS allowlist includes .rpf archives and excludes video streams.
  assert.equal(isWorldStreamingOpfsL2Path(SHADERS), true);
  assert.equal(isWorldStreamingOpfsL2Path(WORLD), true);
  assert.equal(isWorldStreamingOpfsL2Path(MOVIES), false);
  assert.equal(isWorldStreamingOpfsL2Path(BK2), false);

  // --- Boot 1 (Cold): adaptive mode streams WORLD & SHADERS -> persists slabs to OPFS, skips MOVIES ---
  const coldFetch = createVirtualRangeFetch({
    [SHADERS]: { size: fileSize, seed: 0x31 },
    [WORLD]: { size: fileSize, seed: 0x42 },
    [MOVIES]: { size: fileSize, seed: 0x53 },
  });

  const coldCtrl = new IoWorkerController({
    fetchImpl: coldFetch.fetchImpl,
    opfsDir: mockOpfs.dir,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 0,
    storageEstimate: async () => ({
      quota: 10 * 1024 * 1024 * 1024,
      usage: 80 * 1024 * 1024,
    }),
  });
  await coldCtrl.init({ dataBase: '/data/', bootBase: '/boot/', gameBase: '/game/' });
  await coldCtrl.immutableCache.refreshOpfsQuotaBudget();
  assert.equal(coldCtrl.immutableCache.opfsL2MaxBytes, 2 * 1024 * 1024 * 1024);

  // Promote both SHADERS and WORLD to 2 MiB slab 0 via sequential reads, plus read MOVIES.
  const hShaders = await coldCtrl.openHandle('G:\\shaders.rpf');
  const hWorld = await coldCtrl.openHandle('G:\\levels\\vice_city.rpf');
  const hMovies = await coldCtrl.openHandle('G:\\movies.rpf');
  for (let i = 0; i < 4; i += 1) {
    const off = i * 64 * 1024;
    assert.deepEqual(await coldCtrl.readHandle(hShaders, off, 64 * 1024), fillExpected(off, 64 * 1024, 0x31));
    assert.deepEqual(await coldCtrl.readHandle(hWorld, off, 64 * 1024), fillExpected(off, 64 * 1024, 0x42));
  }
  await coldCtrl.readHandle(hMovies, 0, 64 * 1024);
  await coldCtrl.flushOpfsL2Writes();

  const coldFiles = Array.from(mockOpfs.files.keys());
  assert.ok(coldFiles.some((f) => f.includes('_2097152_') && f.includes('736861646572732e727066')), 'Expected 2 MiB slab for shaders.rpf in OPFS');
  assert.ok(coldFiles.some((f) => f.includes('_2097152_') && f.includes('766963655f636974792e727066')), 'Expected 2 MiB slab for levels/vice_city.rpf in OPFS');
  assert.equal(coldFiles.some((f) => f.includes('6d6f766965732e727066')), false, 'movies.rpf must not be cached in OPFS');

  // --- Boot 2 (Warm): adaptive starts in 64 KiB chunk tier -> hits persisted 2 MiB OPFS slab directly! ---
  const warmFetch = createVirtualRangeFetch({
    [SHADERS]: { size: fileSize, seed: 0x31 },
    [WORLD]: { size: fileSize, seed: 0x42 },
  });
  const warmCache = new ImmutableHttpfsCache({
    fetchImpl: warmFetch.fetchImpl,
    opfsDir: mockOpfs.dir,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 0,
  });
  await warmCache.warmOpfsIndex();
  const indexedBytesBeforeWarmReads = warmCache.getStats().opfsL2TotalBytes;

  // Read random 64 KiB chunks inside the previously persisted 2 MiB slabs of BOTH archives.
  // Offset 512 KiB was NEVER stored as a standalone 64 KiB chunk — only inside the 2 MiB slab!
  const warmOff = 512 * 1024;
  const gotShaders = await warmCache.read(SHADERS, warmOff, 64 * 1024);
  const gotWorld = await warmCache.read(WORLD, warmOff, 64 * 1024);
  assert.deepEqual(gotShaders, fillExpected(warmOff, 64 * 1024, 0x31));
  assert.deepEqual(gotWorld, fillExpected(warmOff, 64 * 1024, 0x42));
  await warmCache.flushOpfsL2Writes();

  assert.equal(
    warmFetch.requests.length,
    0,
    'Warm 64 KiB reads inside persisted 2 MiB OPFS slabs must require ZERO HTTP Range payload fetches',
  );
  assert.equal(warmCache.getStats().opfsL2Hits, 2);
  assert.equal(
    warmCache.getStats().opfsL2TotalBytes,
    indexedBytesBeforeWarmReads,
    'Warm reads must NOT double-count opfsL2TotalBytes or write duplicate 64 KiB chunks',
  );

  // --- Storage pressure shrink & hot-tier protection: evicts vice_city.rpf BEFORE shaders.rpf! ---
  // Shrink OPFS budget to 2.5 MiB so non-hot world slabs must evict while hot shaders.rpf stays warm.
  const pressureRes = await warmCache.refreshOpfsQuotaBudget({
    quota: 10 * 1024 * 1024, // 25% = 2.5 MiB
    usage: 5 * 1024 * 1024,
  });
  assert.equal(pressureRes.maxBytes, Math.floor(10 * 1024 * 1024 * 0.25));
  assert.ok(warmCache.getStats().opfsL2ProactiveEvictions >= 1);

  const remainingFiles = Array.from(mockOpfs.files.keys());
  assert.ok(
    remainingFiles.some((f) => f.includes('736861646572732e727066')),
    'Hot shaders.rpf must be preserved over non-hot world archives during quota eviction',
  );
  assert.equal(
    remainingFiles.some((f) => f.includes('_2097152_') && f.includes('766963655f636974792e727066')),
    false,
    'Non-hot world archive 2 MiB slab should be evicted first to meet tightened disk budget',
  );
});

test('IoOpfsStore.pumpWriteQueue trickles 1 write under byte-cap pressure during active demand reads', async () => {
  let writesStarted = 0;
  let releaseWrite;
  const store = new IoOpfsStore({
    isDemandReadActive: () => true,
    maxPendingOpfsL2Writes: 64,
    maxPendingOpfsL2WriteBytes: 4 * 1024 * 1024, // 4 MiB byte cap -> half = 2 MiB
    maxOpfsL2WriteConcurrency: 4,
    opfsDir: {
      async getFileHandle() {
        writesStarted += 1;
        await new Promise((r) => {
          releaseWrite = r;
        });
        return {
          async createWritable() {
            return { async write() {}, async close() {} };
          },
        };
      },
    },
    getFileFingerprint: () => 'fp-1',
  });

  // Queue just 2 x 1 MiB slabs (count = 2 << 32, but queuedBytes = 2 MiB >= 50% of 4 MiB byte cap!).
  const slabA = new Uint8Array(1024 * 1024);
  const slabB = new Uint8Array(1024 * 1024);
  store.maybeWriteThrough('/game/shaders.rpf', 0, slabA.byteLength, slabA);
  assert.equal(writesStarted, 0, '1 MiB < 2 MiB byte threshold defers cleanly during demand read');

  store.maybeWriteThrough('/game/shaders.rpf', slabA.byteLength, slabB.byteLength, slabB);
  await Promise.resolve();
  assert.equal(
    writesStarted,
    1,
    'Reaching 50% of maxPendingOpfsL2WriteBytes must trickle 1 write even when entry count is small',
  );
  if (releaseWrite) releaseWrite();
  await new Promise((r) => setTimeout(r, 10));
});

test('UMD classic Web Worker VM compatibility for io_adaptive_slab.js, io_opfs_store.js, and io_range_cache.js', () => {
  const sandbox = {
    globalThis: {},
    TextEncoder,
    TextDecoder,
    Map,
    Set,
    WeakSet,
    Uint8Array,
    ArrayBuffer,
    Promise,
    Date,
    Math,
    Number,
    Object,
    Array,
    Error,
    RangeError,
    TypeError,
    RegExp,
    decodeURIComponent,
  };
  sandbox.self = sandbox.globalThis;

  for (const rel of [
    '../web/workers/io_adaptive_slab.js',
    '../web/workers/io_opfs_store.js',
    '../web/workers/io_range_cache.js',
  ]) {
    const src = fs.readFileSync(new URL(rel, import.meta.url), 'utf8');
    vm.runInNewContext(src, sandbox);
  }

  assert.equal(typeof sandbox.globalThis.PlayGta6IoAdaptiveSlab.AdaptiveSlabPolicy, 'function');
  assert.equal(typeof sandbox.globalThis.PlayGta6IoOpfsStore.computeOpfsL2BudgetFromQuota, 'function');
  assert.equal(typeof sandbox.globalThis.PlayGta6IoOpfsStore.isWorldStreamingOpfsL2Path, 'function');
  assert.equal(typeof sandbox.globalThis.PlayGta6IoRangeCache.ImmutableHttpfsCache, 'function');
});

test('corrupt covering OPFS slab is auto-invalidated on 64 KiB read and opfsL2Enabled=false skips storageEstimate', async () => {
  const WORLD = '/game/x64_corrupt.rpf';
  const fileSize = 4 * 1024 * 1024;
  const seed = 0x6b;
  const mockOpfs = createMockOpfsDir();

  // Seed a truncated (corrupt) 2 MiB slab file in OPFS for WORLD.
  const fp = opfsMod.buildFileFingerprint(fileSize, `"etag-${fileSize}-${seed}"`);
  const corruptSlabName = opfsMod.opfsL2RangeFileName('game/x64_corrupt.rpf', 0, 2 * 1024 * 1024, fp);
  mockOpfs.files.set(corruptSlabName, new Uint8Array(1024)); // truncated!

  const { fetchImpl, requests } = createVirtualRangeFetch({
    [WORLD]: { size: fileSize, seed },
  });
  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    opfsDir: mockOpfs.dir,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 0,
  });
  await cache.warmOpfsIndex();

  const off = 256 * 1024;
  const got = await cache.read(WORLD, off, 64 * 1024);
  assert.deepEqual(got, fillExpected(off, 64 * 1024, seed));
  assert.equal(requests.length, 1, 'Corrupt covering slab must fall back to HTTP for exact bytes');
  assert.equal(requests[0].len, 64 * 1024);
  assert.equal(mockOpfs.files.has(corruptSlabName), false, 'Corrupt covering slab must be removed');
  assert.ok(cache.getStats().opfsL2Invalidations >= 1);

  // Verify opfsL2Enabled: false never calls storageEstimate.
  let estimateCalls = 0;
  const disabledCtrl = new IoWorkerController({
    fetchImpl,
    opfsDir: mockOpfs.dir,
    opfsL2Enabled: false,
    adaptiveSlabSizing: true,
    storageEstimate: async () => {
      estimateCalls += 1;
      return { quota: 10 * 1024 * 1024 * 1024, usage: 0 };
    },
  });
  await disabledCtrl.init({ dataBase: '/data/', bootBase: '/boot/', gameBase: '/game/' });
  await disabledCtrl.immutableCache.refreshOpfsQuotaBudget();
  assert.equal(estimateCalls, 0, 'opfsL2Enabled: false must never call storageEstimate');
});
