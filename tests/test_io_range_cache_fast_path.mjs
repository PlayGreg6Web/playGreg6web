import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const rangeMod = require('../web/workers/io_range_cache.js');
const { ImmutableHttpfsCache } = rangeMod;

const KiB = 1024;
const MiB = 1024 * 1024;

function patternByte(offset, seed) {
  return ((offset * 31) ^ ((offset >>> 8) * 17) ^ ((offset >>> 16) * 13) ^ seed) & 0xff;
}

function makeExpected(offset, len, seed) {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) {
    out[i] = patternByte(offset + i, seed);
  }
  return out;
}

function createVirtualRangeFetch(fileSpecs) {
  const requests = [];
  const fetchImpl = async (url, init = {}) => {
    const method = String((init && init.method) || 'GET').toUpperCase();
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
    const seed = spec.seed ?? 0x42;
    const etag = spec.etag ?? `"etag-${total}-${seed}"`;
    if (method === 'HEAD') {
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

function createMockOpfsDir() {
  const files = new Map();
  let writeCount = 0;
  let readCount = 0;

  const makeHandle = (name) => ({
    async createSyncAccessHandle() {
      return {
        getSize() {
          const cur = files.get(name);
          return cur ? cur.byteLength : 0;
        },
        read(buf, opts = {}) {
          readCount += 1;
          const cur = files.get(name) || new Uint8Array(0);
          const at = opts.at || 0;
          if (at >= cur.byteLength) return 0;
          const n = Math.min(buf.byteLength, cur.byteLength - at);
          buf.set(cur.subarray(at, at + n), 0);
          return n;
        },
        write(data, opts = {}) {
          writeCount += 1;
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
        async arrayBuffer() {
          return cur.slice().buffer;
        },
      };
    },
  });

  const dir = {
    async getFileHandle(name, opts = {}) {
      if (!files.has(name)) {
        if (opts && opts.create) {
          files.set(name, new Uint8Array(0));
        } else {
          const err = new Error(`NotFound: ${name}`);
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
    getCounts: () => ({ writeCount, readCount, fileCount: files.size }),
  };
}

// ---------------------------------------------------------------------------
// 1. Sync fast path falls through to _chunks on slab miss (single & multi-slab)
// ---------------------------------------------------------------------------

test('tryReadIntoSync and tryReadSync fall through to _chunks on slab miss when _slabs.size > 0', async () => {
  const RPF_A = '/game/world_a.rpf';
  const RPF_B = '/game/world_b.rpf';
  const BK2 = '/game/movies/intro.bk2';
  const { fetchImpl, requests } = createVirtualRangeFetch({
    [RPF_A]: { size: 32 * MiB, seed: 0x11 },
    [RPF_B]: { size: 32 * MiB, seed: 0x22 },
    [BK2]: { size: 16 * MiB, seed: 0x33 },
  });

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  // 1. Populate 1 slab in _slabs (via .bk2) and 1 slab in RPF_A (at slab 0 via sequential reads),
  //    plus scattered 64 KiB chunks in RPF_A (at distant offsets) and RPF_B.
  await cache.open(BK2);
  assert.equal(cache._slabs.size, 1, 'BK2 open must populate _slabs');

  // Promote RPF_A slab 0 to _slabs, then distant-seek RPF_A to cache random chunks in _chunks.
  for (let i = 0; i < 4; i += 1) {
    await cache.read(RPF_A, i * 64 * KiB, 64 * KiB);
  }
  assert.ok(cache._slabs.size >= 2, 'RPF_A slab 0 and BK2 slab 0 must be in _slabs');

  // Distant seek on RPF_A demotes to chunk tier and caches chunks at 10 MiB and across a 2 MiB boundary (12 MiB - 64 KiB .. 12 MiB + 64 KiB).
  const singleChunkOffA = 10 * MiB + 4096;
  const crossSlabChunkOffA = 12 * MiB - 16 * KiB; // spans slab 5 -> slab 6, covered by 2 chunks in _chunks!
  await cache.read(RPF_A, singleChunkOffA, 16 * KiB);
  await cache.read(RPF_A, crossSlabChunkOffA, 32 * KiB);

  // Random chunk reads on RPF_B (which has 0 slabs in _slabs, only chunks in _chunks).
  const singleChunkOffB = 6 * MiB + 128;
  const multiChunkOffB = 14 * MiB - 8 * KiB; // spans 2 chunks across 2 MiB slab boundary
  await cache.read(RPF_B, singleChunkOffB, 32 * KiB);
  await cache.read(RPF_B, multiChunkOffB, 16 * KiB);

  const reqsBeforeSync = requests.length;
  const chunkRoutedBefore = cache.getStats().adaptiveSlab.chunkRoutedReads;

  // 2. Single-slab miss -> single-chunk sync hit (same URL has another slab in _slabs!)
  const dstA1 = new Uint8Array(16 * KiB);
  const nA1 = cache.tryReadIntoSync(RPF_A, singleChunkOffA, 16 * KiB, dstA1, 0);
  assert.equal(nA1, 16 * KiB, 'tryReadIntoSync must hit _chunks on same-URL single-slab miss');
  assert.deepEqual(dstA1, makeExpected(singleChunkOffA, 16 * KiB, 0x11));

  // 3. Multi-slab miss (slab 5..6) -> multi-chunk sync hit (same URL has slab 0 in _slabs!)
  const dstA2 = new Uint8Array(32 * KiB);
  const nA2 = cache.tryReadIntoSync(RPF_A, crossSlabChunkOffA, 32 * KiB, dstA2, 0);
  assert.equal(nA2, 32 * KiB, 'tryReadIntoSync must hit _chunks on same-URL multi-slab miss');
  assert.deepEqual(dstA2, makeExpected(crossSlabChunkOffA, 32 * KiB, 0x11));

  // 4. Different URL with 0 slabs in _slabs: single-chunk & multi-chunk tryReadIntoSync hits!
  const dstB1 = new Uint8Array(32 * KiB);
  assert.equal(cache.tryReadIntoSync(RPF_B, singleChunkOffB, 32 * KiB, dstB1, 0), 32 * KiB);
  assert.deepEqual(dstB1, makeExpected(singleChunkOffB, 32 * KiB, 0x22));

  const dstB2 = new Uint8Array(16 * KiB);
  assert.equal(cache.tryReadIntoSync(RPF_B, multiChunkOffB, 16 * KiB, dstB2, 0), 16 * KiB);
  assert.deepEqual(dstB2, makeExpected(multiChunkOffB, 16 * KiB, 0x22));

  // 5. Tiny <= 64B chunk read on tryReadIntoSync (zero-subarray fast copy path)
  const tinyDst = new Uint8Array(32);
  assert.equal(cache.tryReadIntoSync(RPF_B, singleChunkOffB + 7, 32, tinyDst, 0), 32);
  assert.deepEqual(tinyDst, makeExpected(singleChunkOffB + 7, 32, 0x22));

  // 6. tryReadSync (both copy: true and copy: false) falls through on single-slab and multi-slab misses!
  const sA1Copy = cache.tryReadSync(RPF_A, singleChunkOffA, 4096, { copy: true });
  assert.ok(sA1Copy instanceof Uint8Array);
  assert.deepEqual(sA1Copy, makeExpected(singleChunkOffA, 4096, 0x11));

  const sA1ZeroCopy = cache.tryReadSync(RPF_A, singleChunkOffA, 4096, { copy: false });
  assert.ok(sA1ZeroCopy instanceof Uint8Array);
  assert.deepEqual(sA1ZeroCopy, makeExpected(singleChunkOffA, 4096, 0x11));

  const sA2 = cache.tryReadSync(RPF_A, crossSlabChunkOffA, 32 * KiB);
  assert.ok(sA2 instanceof Uint8Array);
  assert.deepEqual(sA2, makeExpected(crossSlabChunkOffA, 32 * KiB, 0x11));

  const sB1 = cache.tryReadSync(RPF_B, singleChunkOffB, 4096, { copy: false });
  assert.deepEqual(sB1, makeExpected(singleChunkOffB, 4096, 0x22));

  const sB2 = cache.tryReadSync(RPF_B, multiChunkOffB, 16 * KiB);
  assert.deepEqual(sB2, makeExpected(multiChunkOffB, 16 * KiB, 0x22));

  // 7. Async readInto/read also resolve via sync fast path WITHOUT invoking classifyRead as a miss!
  const dstAsync = new Uint8Array(16 * KiB);
  assert.equal(await cache.readInto(RPF_B, singleChunkOffB, 16 * KiB, dstAsync, 0), 16 * KiB);
  assert.deepEqual(dstAsync, makeExpected(singleChunkOffB, 16 * KiB, 0x22));
  assert.deepEqual(await cache.read(RPF_A, singleChunkOffA, 4096), makeExpected(singleChunkOffA, 4096, 0x11));

  assert.equal(requests.length, reqsBeforeSync, 'All warm chunk reads must serve from RAM with 0 HTTP fetches');
  assert.equal(
    cache.getStats().adaptiveSlab.chunkRoutedReads,
    chunkRoutedBefore,
    'RAM chunk hits must take the sync fast path (observeHit) and never corrupt classifyRead miss counters',
  );

  // 8. Verify slab hits still work on the same cache!
  const dstSlab = new Uint8Array(4096);
  assert.equal(cache.tryReadIntoSync(RPF_A, 512 * KiB, 4096, dstSlab, 0), 4096);
  assert.deepEqual(dstSlab, makeExpected(512 * KiB, 4096, 0x11));

  // 9. Verify true miss returns -1 / null cleanly.
  assert.equal(cache.tryReadIntoSync(RPF_B, 28 * MiB, 4096, dstSlab, 0), -1);
  assert.equal(cache.tryReadSync(RPF_B, 28 * MiB, 4096), null);
});

test('tryReadIntoSync hot-loop chunk hits with _slabs populated perform zero Uint8Array.slice allocations and skip MRU Map churn', async () => {
  const RPF = '/game/hot_chunks.rpf';
  const BK2 = '/game/movies/bg.bk2';
  const { fetchImpl } = createVirtualRangeFetch({
    [RPF]: { size: 16 * MiB, seed: 0x55 },
    [BK2]: { size: 8 * MiB, seed: 0x66 },
  });

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  await cache.open(BK2); // populates _slabs
  await cache.read(RPF, 4 * MiB, 64 * KiB); // populates _chunks

  const origSlice = Uint8Array.prototype.slice;
  const origChunkDelete = cache._chunks.delete.bind(cache._chunks);
  let sliceCalls = 0;
  let chunkDeletes = 0;
  Uint8Array.prototype.slice = function patchedSlice(...args) {
    sliceCalls += 1;
    return origSlice.apply(this, args);
  };
  cache._chunks.delete = (k) => {
    chunkDeletes += 1;
    return origChunkDelete(k);
  };

  try {
    const dst = new Uint8Array(1024);
    for (let i = 0; i < 200; i += 1) {
      const off = 4 * MiB + ((i * 257) % (64 * KiB - 1024));
      const n = cache.tryReadIntoSync(RPF, off, 1024, dst, 0);
      assert.equal(n, 1024);
      assert.deepEqual(dst, makeExpected(off, 1024, 0x55));
    }
  } finally {
    Uint8Array.prototype.slice = origSlice;
    cache._chunks.delete = origChunkDelete;
  }

  assert.equal(sliceCalls, 0, 'Sync chunk fast path must perform 0 Uint8Array.slice allocations');
  assert.ok(chunkDeletes <= 1, `Expected <= 1 chunk Map.delete across 200 MRU hits, got ${chunkDeletes}`);
});

// ---------------------------------------------------------------------------
// 2. Shared total RAM budget between _chunks and _slabs
// ---------------------------------------------------------------------------

test('shared RAM budget lets _chunks dynamically borrow unused _slabs headroom without exceeding total cap', async () => {
  const RPF = '/game/scattered.rpf';
  const BK2 = '/game/movies/stream.bk2';
  const { fetchImpl } = createVirtualRangeFetch({
    [RPF]: { size: 64 * MiB, seed: 0x71 },
    [BK2]: { size: 32 * MiB, seed: 0x72 },
  });

  // Total shared budget = 12 MiB (nominal split: 4 MiB chunk floor + 8 MiB slab floor).
  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    chunkSize: 64 * KiB,
    slabSize: 2 * MiB,
    slabMaxBytes: 12 * MiB,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  assert.equal(cache.maxBytes, 4 * MiB);
  assert.equal(cache.slabMaxBytes, 8 * MiB);
  assert.equal(cache.getStats().sharedRamBudgetBytes, 12 * MiB);

  // Load 1 slab (2 MiB) into _slabs -> 10 MiB of shared budget remains available!
  await cache.open(BK2);
  assert.equal(cache.getStats().slabBytesCached, 2 * MiB);

  // Load 140 scattered 64 KiB chunks (8.75 MiB > old rigid 4 MiB chunk cap!) -> ZERO evictions!
  for (let i = 0; i < 140; i += 1) {
    // Spread across distinct 256 KiB strides so adaptiveSlabPolicy stays in chunk tier.
    const off = i * 256 * KiB;
    const dst = new Uint8Array(4096);
    assert.equal(await cache.readInto(RPF, off, 4096, dst, 0), 4096);
    assert.deepEqual(dst, makeExpected(off, 4096, 0x71));
  }

  const stMid = cache.getStats();
  assert.equal(stMid.evictions, 0, 'Chunks must borrow unused slab headroom with 0 premature evictions');
  assert.equal(stMid.bytesCached, 140 * 64 * KiB, 'All 140 chunks (8.75 MiB) must stay resident');
  assert.equal(stMid.slabBytesCached, 2 * MiB, 'Resident 2 MiB slab must remain untouched');
  assert.ok(stMid.bytesCached + stMid.slabBytesCached <= 12 * MiB);

  // Fill beyond 12 MiB total (30 more chunks = +1.875 MiB -> total would be 12.625 MiB):
  // Evicts oldest chunks while keeping total RAM strictly <= 12 MiB and preserving the 2 MiB slab!
  for (let i = 140; i < 170; i += 1) {
    const off = i * 256 * KiB;
    await cache.read(RPF, off, 4096);
    const curTotal = cache._bytesCached + cache._slabBytesCached;
    assert.ok(curTotal <= 12 * MiB, `Combined RAM (${curTotal}) must never exceed 12 MiB shared budget`);
  }
  assert.equal(cache.getStats().slabBytesCached, 2 * MiB, 'Slab below its 8 MiB floor must not be evicted by chunks');
  assert.ok(cache.getStats().evictions > 0);

  // Now stream 4 more slabs from BK2 (bringing _slabs to 10 MiB attempted):
  // _putSlab reclaims oldest chunks back down to the 4 MiB chunk floor, then protects the 4 MiB chunk floor!
  for (let s = 1; s <= 5; s += 1) {
    await cache.read(BK2, s * 2 * MiB, 4096);
    const curTotal = cache._bytesCached + cache._slabBytesCached;
    assert.ok(curTotal <= 12 * MiB, `Combined RAM (${curTotal}) must stay <= 12 MiB during slab growth`);
  }
  const stAfterSlabs = cache.getStats();
  assert.equal(stAfterSlabs.bytesCached, 4 * MiB, 'Chunk tier must retain its 4 MiB guaranteed floor');
  assert.equal(stAfterSlabs.slabBytesCached, 8 * MiB, 'Slab tier converges cleanly to its 8 MiB floor');
  assert.equal(stAfterSlabs.totalBytesCached, 12 * MiB);
});

test('shared RAM budget lets _slabs borrow unused _chunks headroom and reclaims Probation slabs when random chunks arrive', async () => {
  const RPF = '/game/random_reclaim.rpf';
  const BK2 = '/game/movies/long.bk2';
  const { fetchImpl } = createVirtualRangeFetch({
    [RPF]: { size: 32 * MiB, seed: 0x81 },
    [BK2]: { size: 32 * MiB, seed: 0x82 },
  });

  // 12 MiB shared budget (4 MiB chunk floor + 8 MiB slab floor).
  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    chunkSize: 64 * KiB,
    slabSize: 2 * MiB,
    slabMaxBytes: 12 * MiB,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  // With _chunks empty, stream 6 slabs (12 MiB) -> _slabs borrows the full 12 MiB with 0 evictions!
  for (let s = 0; s < 6; s += 1) {
    await cache.read(BK2, s * 2 * MiB, 4096);
  }
  assert.equal(cache.getStats().slabBytesCached, 12 * MiB);
  assert.equal(cache.getStats().slabEvictions, 0);

  // Now issue 64 scattered random chunk reads (4 MiB) -> reclaims 2 slabs so _chunks reaches its 4 MiB floor!
  for (let i = 0; i < 64; i += 1) {
    await cache.read(RPF, i * 256 * KiB, 4096);
    assert.ok(cache._bytesCached + cache._slabBytesCached <= 12 * MiB);
  }
  assert.equal(cache.getStats().bytesCached, 4 * MiB);
  assert.equal(cache.getStats().slabBytesCached, 8 * MiB);
  assert.equal(cache.getStats().slabEvictions, 2);
});

test('shared RAM budget respects perfProfile transitions, tuneSlabCache without slabMaxBytes, explicit maxBytes: 0, and legacy mode', async () => {
  const RPF = '/game/profile_test.rpf';
  const { fetchImpl } = createVirtualRangeFetch({
    [RPF]: { size: 128 * MiB, seed: 0x91 },
  });

  // 1. High (192 MiB) -> tuneSlabCache({ prefetchAheadSlabs: 2 }) keeps full 192 MiB budget!
  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    perfProfile: 'high',
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });
  assert.equal(cache.getStats().sharedRamBudgetBytes, 192 * MiB);
  cache.tuneSlabCache({ prefetchAheadSlabs: 2 });
  assert.equal(
    cache.getStats().sharedRamBudgetBytes,
    192 * MiB,
    'tuneSlabCache without slabMaxBytes must preserve full shared RAM budget',
  );

  // Fill 100 chunks (6.25 MiB) and shrink to low-memory (16 MiB) -> combined stays <= 16 MiB.
  for (let i = 0; i < 100; i += 1) {
    await cache.read(RPF, i * 256 * KiB, 4096);
  }
  cache.tuneSlabCache('low-memory');
  assert.ok(cache.maxBytes + cache.slabMaxBytes <= 16 * MiB);
  assert.ok(cache._bytesCached + cache._slabBytesCached <= 16 * MiB);

  // 2. Explicit maxBytes: 0 disables chunk caching even in adaptiveSlabSizing mode.
  const noChunkCache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    maxBytes: 0,
    slabSize: 2 * MiB,
    slabMaxBytes: 8 * MiB,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });
  await noChunkCache.read(RPF, 0, 4096);
  assert.equal(noChunkCache.getStats().bytesCached, 0);
  assert.equal(noChunkCache.getStats().sharedRamBudgetBytes, 0);

  // 3. Legacy non-adaptive mode keeps sharedRamBudgetBytes === 0.
  const legacyCache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: false,
    slabSize: 2 * MiB,
    slabMaxBytes: 8 * MiB,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });
  assert.equal(legacyCache.getStats().sharedRamBudgetBytes, 0);
});

// ---------------------------------------------------------------------------
// 3. OPFS L2 skips 64 KiB chunk write-through in slab mode while keeping 2 MiB slabs & warm hits
// ---------------------------------------------------------------------------

test('adaptive slab mode skips 64 KiB OPFS L2 chunk writes while persisting 2 MiB slabs and serving warm 64 KiB reads from them', async () => {
  const WORLD_A = '/game/levels/chunk_only.rpf';
  const WORLD_B = '/game/levels/stream_slab.rpf';
  const mockOpfs = createMockOpfsDir();
  const coldFetch = createVirtualRangeFetch({
    [WORLD_A]: { size: 32 * MiB, seed: 0xa1 },
    [WORLD_B]: { size: 32 * MiB, seed: 0xa2 },
  });

  const coldCache = new ImmutableHttpfsCache({
    fetchImpl: coldFetch.fetchImpl,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 0,
    opfsDir: mockOpfs.dir,
  });
  await coldCache.warmOpfsIndex();

  // 1. 40 scattered random 64 KiB reads on WORLD_A -> ZERO OPFS writes!
  for (let i = 0; i < 40; i += 1) {
    const off = i * 512 * KiB;
    const got = await coldCache.read(WORLD_A, off, 16 * KiB);
    assert.deepEqual(got, makeExpected(off, 16 * KiB, 0xa1));
  }
  await coldCache.flushOpfsL2Writes();
  assert.equal(
    coldCache.getStats().opfsL2Writes,
    0,
    'Scattered 64 KiB random chunk reads must perform ZERO OPFS L2 writes in adaptive slab mode',
  );
  assert.equal(mockOpfs.files.size, 0, 'No tiny 64 KiB NTFS files should be created in OPFS');

  // 2. Sequential stream on WORLD_B promotes to 2 MiB slab 0 -> persists ONLY the 2 MiB slab!
  for (let i = 0; i < 4; i += 1) {
    const off = i * 64 * KiB;
    const got = await coldCache.read(WORLD_B, off, 64 * KiB);
    assert.deepEqual(got, makeExpected(off, 64 * KiB, 0xa2));
  }
  await coldCache.flushOpfsL2Writes();
  const persistedNames = Array.from(mockOpfs.files.keys());
  assert.equal(persistedNames.length, 1, 'Only the single promoted 2 MiB slab file should exist in OPFS');
  assert.ok(persistedNames[0].includes('_2097152_'), 'Persisted OPFS file must be a 2 MiB slab');
  assert.equal(
    persistedNames.some((n) => n.includes('_65536_')),
    false,
    'Zero 64 KiB chunk files may be written to OPFS in slab mode',
  );

  // 3. Warm boot: fresh cache reads random 64 KiB chunk inside WORLD_B slab 0 -> hits OPFS L2 with 0 HTTP fetches!
  const warmFetch = createVirtualRangeFetch({
    [WORLD_B]: { size: 32 * MiB, seed: 0xa2 },
  });
  const warmCache = new ImmutableHttpfsCache({
    fetchImpl: warmFetch.fetchImpl,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 0,
    opfsDir: mockOpfs.dir,
  });
  await warmCache.warmOpfsIndex();
  const warmOff = 1 * MiB + 128 * KiB;
  const warmGot = await warmCache.read(WORLD_B, warmOff, 64 * KiB);
  assert.deepEqual(warmGot, makeExpected(warmOff, 64 * KiB, 0xa2));
  await warmCache.flushOpfsL2Writes();
  assert.equal(warmFetch.requests.length, 0, 'Warm 64 KiB read inside persisted 2 MiB OPFS slab must use 0 HTTP fetches');
  assert.equal(warmCache.getStats().opfsL2Hits, 1);
  assert.equal(warmCache.getStats().opfsL2Writes, 0);

  // 4. Explicit opfsL2WriteChunks: true override restores chunk-level OPFS persistence when requested.
  const explicitOpfs = createMockOpfsDir();
  const explicitCache = new ImmutableHttpfsCache({
    fetchImpl: coldFetch.fetchImpl,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 0,
    opfsDir: explicitOpfs.dir,
    opfsL2WriteChunks: true,
  });
  await explicitCache.warmOpfsIndex();
  await explicitCache.read(WORLD_A, 0, 16 * KiB);
  await explicitCache.flushOpfsL2Writes();
  assert.equal(explicitCache.getStats().opfsL2Writes, 1, 'Explicit opfsL2WriteChunks: true must persist chunks');
});

// ---------------------------------------------------------------------------
// 4. Classic Web Worker VM (importScripts) dual compatibility check
// ---------------------------------------------------------------------------

test('classic Web Worker VM supports sync _chunks fallthrough, shared budget, and chunk OPFS gating identically', async () => {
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
    setTimeout,
    clearTimeout,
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

  const VmCache = sandbox.globalThis.PlayGta6IoRangeCache.ImmutableHttpfsCache;
  const RPF = '/game/vm_world.rpf';
  const BK2 = '/game/movies/vm.bk2';
  const { fetchImpl } = createVirtualRangeFetch({
    [RPF]: { size: 16 * MiB, seed: 0xb1 },
    [BK2]: { size: 8 * MiB, seed: 0xb2 },
  });
  const mockOpfs = createMockOpfsDir();

  const cache = new VmCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    slabSize: 2 * MiB,
    slabMaxBytes: 8 * MiB,
    prefetchAheadSlabs: 0,
    opfsDir: mockOpfs.dir,
  });
  await cache.warmOpfsIndex();
  await cache.open(BK2); // populates _slabs
  await cache.read(RPF, 4 * MiB, 16 * KiB); // populates _chunks (no OPFS chunk write)
  await cache.flushOpfsL2Writes();

  const dst = new Uint8Array(16 * KiB);
  assert.equal(cache.tryReadIntoSync(RPF, 4 * MiB, 16 * KiB, dst, 0), 16 * KiB);
  assert.deepEqual(dst, makeExpected(4 * MiB, 16 * KiB, 0xb1));
  assert.equal(cache.getStats().sharedRamBudgetBytes, 8 * MiB);
  assert.equal(cache.getStats().opfsL2Writes, 0);
});
