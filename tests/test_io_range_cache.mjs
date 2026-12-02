// Focused unit tests for per-handle locality-based adaptive slab sizing in web/workers/io_range_cache.js:
// sequential reads stay at 2 MiB slabs, random small reads adapt down to 256-512 KiB,
// sequential streaks recover back to 2 MiB, exact byte fidelity holds across every boundary,
// and shared slab RAM budgets + classic Web Worker UMD exports stay strictly intact.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const rangeMod = require('../web/workers/io_range_cache.js');
const { RangeCache } = require('../web/workers/range_cache.js');
const {
  ImmutableHttpfsCache,
  DEFAULT_SLAB_SIZE,
  DEFAULT_SLAB_MAX_BYTES,
  DEFAULT_ADAPTIVE_SUB_SLAB_MIN_BYTES,
  DEFAULT_ADAPTIVE_SUB_SLAB_MID_BYTES,
} = rangeMod;

const KiB = 1024;
const MiB = 1024 * 1024;

function patternByte(offset, seed) {
  return ((offset * 37) ^ ((offset >>> 8) * 19) ^ ((offset >>> 16) * 11) ^ seed) & 0xff;
}

function makeExpected(offset, len, seed) {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) {
    out[i] = patternByte(offset + i, seed);
  }
  return out;
}

function createVirtualRangeFetch(fileSpecs, opts = {}) {
  const requests = [];
  const maxServeBytes = opts.maxServeBytes || 0;
  const delayMs = opts.delayMs || 0;
  const fetchImpl = async (url, init = {}) => {
    if (delayMs > 0) {
      await new Promise((r) => setTimeout(r, delayMs));
    }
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
    const seed = spec.seed ?? 0x51;
    const etag = spec.etag ?? `"etag-${total}-${seed}"`;
    const headers = (init && init.headers) || {};
    const range = headers.Range || headers.range || '';
    const m = /^bytes=(\d+)-(\d+)$/.exec(range);
    const start = m ? Number(m[1]) : 0;
    let end = Math.min(total - 1, m ? Number(m[2]) : total - 1);
    if (maxServeBytes > 0 && end - start + 1 > maxServeBytes) {
      end = start + maxServeBytes - 1;
    }
    const len = end >= start ? end - start + 1 : 0;
    requests.push({ url, start, end, len, cache: init && init.cache });
    const body = makeExpected(start, len, seed);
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
  return { fetchImpl, requests };
}

test('io_range_cache keeps full 2 MiB slabs for sequential .rpf reads and .bk2 video streams', async () => {
  const RPF = '/game/boot_seq.rpf';
  const BK2 = '/game/movies/intro.bk2';
  const { fetchImpl, requests } = createVirtualRangeFetch({
    [RPF]: { size: 16 * MiB, seed: 0x11 },
    [BK2]: { size: 16 * MiB, seed: 0x22 },
  });

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  assert.equal(cache.slabSize, 2 * MiB);
  assert.equal(cache.slabMaxBytes, 192 * MiB);
  assert.equal(DEFAULT_ADAPTIVE_SUB_SLAB_MIN_BYTES, 256 * KiB);
  assert.equal(DEFAULT_ADAPTIVE_SUB_SLAB_MID_BYTES, 512 * KiB);

  // Sequential 128 KiB stream over first 6 MiB of RPF -> stays strictly on 2 MiB slabs.
  for (let off = 0; off < 6 * MiB; off += 128 * KiB) {
    const got = await cache.read(RPF, off, 128 * KiB);
    assert.deepEqual(got, makeExpected(off, 128 * KiB, 0x11));
  }
  const rpfReqs = requests.filter((r) => r.url === RPF);
  assert.equal(rpfReqs.length, 3);
  for (const r of rpfReqs) {
    assert.equal(r.len, 2 * MiB, 'sequential .rpf stream must keep full 2 MiB slabs');
  }
  assert.equal(cache.getUrlLocality(RPF).slabTierSize, 2 * MiB);

  // Even random seeks on .bk2 video streams must stay on full 2 MiB slabs.
  for (const off of [0, 6 * MiB, 12 * MiB, 2 * MiB, 10 * MiB]) {
    const got = await cache.read(BK2, off, 32 * KiB);
    assert.deepEqual(got, makeExpected(off, 32 * KiB, 0x22));
  }
  const bk2Reqs = requests.filter((r) => r.url === BK2);
  assert.equal(bk2Reqs.length, 5);
  for (const r of bk2Reqs) {
    assert.equal(r.len, 2 * MiB, '.bk2 video must always fetch full 2 MiB slabs');
  }
  assert.equal(cache.getStats().adaptiveSlabDowngrades, 0);
});

test('io_range_cache adapts slab size 2 MiB -> 512 KiB -> 256 KiB on random small reads, clamps large reads, and recovers to 2 MiB on sequential streak', async () => {
  const RPF = '/game/world_streaming.rpf';
  const seed = 0x73;
  const { fetchImpl, requests } = createVirtualRangeFetch({
    [RPF]: { size: 128 * MiB, seed },
  });

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  // 1. Scattered 16 KiB random reads across distant offsets:
  //    read 0 (4 MiB): 2 MiB (initial)
  //    read 1 (12 MiB): 2 MiB (1st jump tolerated)
  //    read 2 (20 MiB): adapts down -> 512 KiB
  //    read 3 (28 MiB): adapts down -> 256 KiB
  //    reads 4..7 (36, 44, 52, 60 MiB): stay at 256 KiB!
  const scatterOffsets = [
    4 * MiB + 4096,
    12 * MiB + 8192,
    20 * MiB + 12288,
    28 * MiB + 4096,
    36 * MiB + 16384,
    44 * MiB + 2048,
    52 * MiB + 6144,
    60 * MiB + 1024,
  ];
  const dst = new Uint8Array(16 * KiB);
  for (const off of scatterOffsets) {
    const n = await cache.readInto(RPF, off, 16 * KiB, dst, 0);
    assert.equal(n, 16 * KiB);
    assert.deepEqual(dst, makeExpected(off, 16 * KiB, seed));
  }

  assert.equal(requests.length, 8);
  assert.equal(requests[0].len, 2 * MiB);
  assert.equal(requests[1].len, 2 * MiB);
  assert.equal(requests[2].len, 512 * KiB, '2nd random miss must adapt slab down to 512 KiB');
  assert.equal(requests[3].len, 256 * KiB, '3rd random miss must adapt slab down to 256 KiB');
  for (let i = 4; i < 8; i += 1) {
    assert.equal(requests[i].len, 256 * KiB, `random read ${i} must stay at 256 KiB`);
    assert.equal(requests[i].start % (256 * KiB), 0, 'adapted sub-slab must be aligned');
  }
  assert.equal(cache.getUrlLocality(RPF).slabTierSize, 256 * KiB);
  assert.ok(cache.getStats().adaptiveSlabDowngrades >= 2);
  assert.ok(cache.getStats().subSlabFetches >= 6);

  // Sync hot-lookup hits inside the cached 256 KiB sub-slab with ZERO network requests!
  const reqsBeforeSync = requests.length;
  const syncHit = cache.tryReadSync(RPF, 60 * MiB + 32 * KiB, 8 * KiB);
  assert.ok(syncHit instanceof Uint8Array);
  assert.deepEqual(syncHit, makeExpected(60 * MiB + 32 * KiB, 8 * KiB, seed));
  const syncDst = new Uint8Array(8 * KiB);
  const syncN = cache.tryReadIntoSync(RPF, 60 * MiB + 64 * KiB, 8 * KiB, syncDst, 0);
  assert.equal(syncN, 8 * KiB);
  assert.deepEqual(syncDst, makeExpected(60 * MiB + 64 * KiB, 8 * KiB, seed));
  assert.equal(requests.length, reqsBeforeSync, 'sub-slab sync hits must issue 0 HTTP fetches');

  // 2. While in 256 KiB random tier, a larger random read (384 KiB) must never fetch smaller
  //    than requested -> clamps up to 512 KiB; a 1.25 MiB read clamps up to 2 MiB.
  const large384 = await cache.read(RPF, 70 * MiB, 384 * KiB);
  assert.deepEqual(large384, makeExpected(70 * MiB, 384 * KiB, seed));
  assert.equal(requests[requests.length - 1].len, 512 * KiB);

  const large125 = await cache.read(RPF, 80 * MiB, 1280 * KiB);
  assert.deepEqual(large125, makeExpected(80 * MiB, 1280 * KiB, seed));
  assert.equal(requests[requests.length - 1].len, 2 * MiB);

  // 3. Switching back to a sequential streak at 96 MiB recovers slab size back to 2 MiB!
  const seqStart = 96 * MiB;
  const reqsBeforeSeq = requests.length;
  for (let i = 0; i < 8; i += 1) {
    const off = seqStart + i * 64 * KiB;
    const out = await cache.read(RPF, off, 64 * KiB);
    assert.deepEqual(out, makeExpected(off, 64 * KiB, seed));
  }
  assert.equal(cache.getUrlLocality(RPF).slabTierSize, 2 * MiB, 'sequential streak must recover back to 2 MiB');
  assert.ok(cache.getStats().adaptiveSlabUpgrades >= 1);
  const seqReqs = requests.slice(reqsBeforeSeq);
  assert.equal(
    seqReqs.some((r) => r.len === 2 * MiB),
    true,
    'recovered sequential stream must fetch a full 2 MiB slab'
  );
  // Covering 2 MiB slab replaces prior 256 KiB sub-slab inside [96 MiB .. 98 MiB) without RAM duplication!
  const subEntry = cache._urlSubSlabKeys.get(RPF);
  const subIdx96M = Math.floor(seqStart / (256 * KiB));
  assert.equal(
    Boolean(subEntry && subEntry.small && subEntry.small.has(subIdx96M)),
    false,
    'upgraded 2 MiB slab must evict superseded covered 256 KiB sub-slab'
  );
});

test('io_range_cache preserves 100% exact bytes across sub-slab boundaries, mixed 2 MiB/256 KiB tiers, truncated 206, and EOF', async () => {
  const RPF = '/game/boundaries.rpf';
  const SMALL_EOF = '/game/tail_eof.rpf';
  const seed = 0x99;
  const fileSize = 32 * MiB;
  const eofSize = 300 * KiB; // 1 full 256 KiB sub-slab + 44 KiB tail

  const { fetchImpl, requests } = createVirtualRangeFetch(
    {
      [RPF]: { size: fileSize, seed },
      [SMALL_EOF]: { size: eofSize, seed: 0x33 },
    },
    { maxServeBytes: 128 * KiB } // force truncated 206 continuation on every 256 KiB+ fetch!
  );

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  // Warm full 2 MiB slab 0 [0..2 MiB), then drive handle into 256 KiB random mode.
  assert.deepEqual(await cache.read(RPF, 0, 8 * KiB), makeExpected(0, 8 * KiB, seed));
  assert.deepEqual(await cache.read(RPF, 8 * MiB, 8 * KiB), makeExpected(8 * MiB, 8 * KiB, seed));
  assert.deepEqual(await cache.read(RPF, 16 * MiB, 8 * KiB), makeExpected(16 * MiB, 8 * KiB, seed));
  assert.deepEqual(await cache.read(RPF, 24 * MiB, 8 * KiB), makeExpected(24 * MiB, 8 * KiB, seed));
  assert.equal(cache.getUrlLocality(RPF).slabTierSize, 256 * KiB);

  // 1. Cross-tier boundary read straddling cached 2 MiB slab 0 [0..2 MiB) and uncached [2 MiB..2.25 MiB):
  //    must reuse resident slab 0 for the first half and fetch ONLY [2 MiB..2.25 MiB) (256 KiB)!
  const reqsBeforeCross = requests.length;
  const crossOff = 2 * MiB - 32 * KiB;
  const crossLen = 96 * KiB;
  const crossOut = await cache.read(RPF, crossOff, crossLen);
  assert.deepEqual(crossOut, makeExpected(crossOff, crossLen, seed));
  const crossReqs = requests.slice(reqsBeforeCross);
  assert.ok(
    crossReqs.every((r) => r.start >= 2 * MiB && r.end < 2 * MiB + 256 * KiB),
    'cross-tier read must reuse resident 2 MiB slab 0 and fetch only the uncached 256 KiB sub-slab'
  );

  // 2. Cross-sub-slab boundary read spanning two 256 KiB sub-slabs [2.25 MiB - 16 KiB .. 2.25 MiB + 32 KiB).
  const subCrossOff = 2 * MiB + 256 * KiB - 16 * KiB;
  const subCrossLen = 48 * KiB;
  const subCrossDst = new Uint8Array(subCrossLen);
  const subCrossN = await cache.readInto(RPF, subCrossOff, subCrossLen, subCrossDst, 0);
  assert.equal(subCrossN, subCrossLen);
  assert.deepEqual(subCrossDst, makeExpected(subCrossOff, subCrossLen, seed));

  // Re-reading the same cross-sub-slab range hits synchronously with 0 HTTP fetches!
  const reqsBeforeSyncCross = requests.length;
  assert.deepEqual(
    cache.tryReadSync(RPF, subCrossOff, subCrossLen),
    makeExpected(subCrossOff, subCrossLen, seed)
  );
  assert.equal(requests.length, reqsBeforeSyncCross);

  // 3. EOF tail clamping with sub-slabs on a 300 KiB file.
  const eofCache = new ImmutableHttpfsCache({
    fetchImpl,
    slabSize: 2 * MiB,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });
  // Force sub-slab mode via direct small random reads on another URL? No, test EOF directly after adapting:
  eofCache._getOrCreateLocality(SMALL_EOF).slabTierSize = 256 * KiB;
  eofCache._getOrCreateLocality(SMALL_EOF).lastEndOffset = 0;
  eofCache._getOrCreateLocality(SMALL_EOF).frontierEndOffset = 0;
  const tailRead = await eofCache.read(SMALL_EOF, 240 * KiB, 128 * KiB);
  assert.equal(tailRead.byteLength, 60 * KiB);
  assert.deepEqual(tailRead, makeExpected(240 * KiB, 60 * KiB, 0x33));
  assert.equal((await eofCache.read(SMALL_EOF, eofSize, 4096)).byteLength, 0);
});

test('io_range_cache strictly enforces slabMaxBytes budget across mixed full slabs and sub-slabs and loads in classic Web Worker VM', async () => {
  const RPF = '/game/budget_test.rpf';
  const seed = 0x44;
  const { fetchImpl } = createVirtualRangeFetch({
    [RPF]: { size: 64 * MiB, seed },
  });

  // Tight 4 MiB slab budget (fits e.g. 2 full slabs or 16 x 256 KiB sub-slabs).
  const budget = 4 * MiB;
  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    slabSize: DEFAULT_SLAB_SIZE,
    slabMaxBytes: budget,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  for (let i = 0; i < 24; i += 1) {
    const off = ((i * 5) % 29) * 2 * MiB + 4096;
    const got = await cache.read(RPF, off, 16 * KiB);
    assert.deepEqual(got, makeExpected(off, 16 * KiB, seed));
    assert.ok(
      cache.getStats().slabBytesCached <= budget,
      `slabBytesCached (${cache.getStats().slabBytesCached}) must never exceed budget (${budget})`
    );
  }
  assert.ok(cache.getStats().subSlabEntries > 0);
  assert.equal(cache.getStats().slabMaxBytes, budget);
  assert.equal(DEFAULT_SLAB_MAX_BYTES, 192 * MiB);

  const trim = cache.trimToBytes(1 * MiB);
  assert.ok(trim.slabBytesCached <= 1 * MiB);

  cache.clear();
  assert.equal(cache.getStats().slabBytesCached, 0);
  assert.equal(cache.getStats().subSlabEntries, 0);
  assert.equal(cache.getUrlLocality(RPF), null);

  // Classic Web Worker VM UMD compatibility check.
  const src = fs.readFileSync(
    new URL('../web/workers/io_range_cache.js', import.meta.url),
    'utf8'
  );
  const sandbox = { globalThis: {} };
  sandbox.self = sandbox.globalThis;
  vm.runInNewContext(src, sandbox);
  const api = sandbox.globalThis.PlayGta6IoRangeCache;
  assert.ok(api && typeof api.ImmutableHttpfsCache === 'function');
  assert.equal(api.DEFAULT_ADAPTIVE_SUB_SLAB_MIN_BYTES, 256 * KiB);
  assert.equal(api.DEFAULT_ADAPTIVE_SUB_SLAB_MID_BYTES, 512 * KiB);
});

test('range fetches bypass the browser HTTP cache (cache: no-store) so same-URL reads run in parallel', async () => {
  // Chrome's HTTP cache serializes concurrent requests to one URL behind its entry lock (#2419).
  const RPF = '/game/levels_random.rpf';
  const { fetchImpl, requests } = createVirtualRangeFetch({ [RPF]: { size: 16 * MiB, seed: 0x33 } });
  const cache = new ImmutableHttpfsCache({ fetchImpl, prefetchAheadSlabs: 0, opfsDir: null });
  for (const off of [0, 9 * MiB, 3 * MiB]) {
    assert.deepEqual(await cache.read(RPF, off, 4 * KiB), makeExpected(off, 4 * KiB, 0x33));
  }
  assert.ok(requests.length > 0);
  for (const r of requests) {
    assert.equal(r.cache, 'no-store');
  }

  const rcFetch = createVirtualRangeFetch({ '/data/a.bin': { size: 256 * KiB, seed: 0x44 } });
  const rc = new RangeCache({ dataBase: '/data/', chunkSize: 64 * KiB, maxBytes: MiB, fetchImpl: rcFetch.fetchImpl });
  assert.deepEqual(await rc.read('a.bin', 70 * KiB, 100 * KiB), makeExpected(70 * KiB, 100 * KiB, 0x44));
  assert.ok(rcFetch.requests.length > 0);
  for (const r of rcFetch.requests) {
    assert.equal(r.cache, 'no-store');
  }
});
