import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const repoRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');

const rangeCacheMod = require(path.join(repoRoot, 'web/workers/io_range_cache.js'));
const schedulerMod = require(path.join(repoRoot, 'web/workers/io_scheduler.js'));

const { ImmutableHttpfsCache } = rangeCacheMod;
const { IO_PRIORITY, IoPriorityScheduler } = schedulerMod;

function makePattern(size, seed = 17) {
  const buf = new Uint8Array(size);
  let x = (seed >>> 0) || 1;
  for (let i = 0; i < size; i += 1) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    buf[i] = (x >>> 24) & 0xff;
  }
  return buf;
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createRangeFetchMock(filesByUrl, etagsByUrl = {}) {
  const calls = [];
  const fetchImpl = async (url, init = {}) => {
    const data = filesByUrl[url];
    const rangeHdr = init && init.headers ? init.headers.Range || init.headers.range : null;
    calls.push({ url, rangeHdr });
    if (!data) {
      return {
        ok: false,
        status: 404,
        headers: new Map(),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }
    const etag = etagsByUrl[url] !== undefined ? etagsByUrl[url] : null;
    const m = typeof rangeHdr === 'string' ? /^bytes=(\d+)-(\d+)$/.exec(rangeHdr) : null;
    if (!m) {
      const headers = new Map();
      if (etag) headers.set('ETag', etag);
      return {
        ok: true,
        status: 200,
        headers,
        async arrayBuffer() {
          return data.slice().buffer;
        },
      };
    }
    const start = Number(m[1]);
    const reqEnd = Number(m[2]);
    if (start >= data.byteLength) {
      const headers = new Map([['Content-Range', `bytes */${data.byteLength}`]]);
      if (etag) headers.set('ETag', etag);
      return {
        ok: false,
        status: 416,
        headers,
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }
    const end = Math.min(reqEnd, data.byteLength - 1);
    const slice = data.slice(start, end + 1);
    const headers = new Map([['Content-Range', `bytes ${start}-${end}/${data.byteLength}`]]);
    if (etag) headers.set('ETag', etag);
    return {
      ok: true,
      status: 206,
      headers,
      async arrayBuffer() {
        return slice.buffer;
      },
    };
  };
  return { fetchImpl, calls };
}

// ---------------------------------------------------------------------------
// 1. io_range_cache.js: _copyRangeInto + multi-slab / partial-slab exactness
// ---------------------------------------------------------------------------

test('io_range_cache: _copyRangeInto handles full, <=64B, >64B, empty, and non-zero dstOffset copies losslessly', async () => {
  const slabSize = 64 * 1024;
  // 2.5 slabs (160 KiB) so the final slab is partial (EOF tail).
  const fileBytes = makePattern(slabSize * 2 + 32 * 1024, 42);
  const url = 'game/world_part.rpf';
  const { fetchImpl } = createRangeFetchMock({ [url]: fileBytes }, { [url]: '"etag-p1"' });

  const cache = new ImmutableHttpfsCache({
    slabSize,
    slabMaxBytes: slabSize * 8,
    prefetchAheadSlabs: 0,
    adaptiveSubSlabSizing: false,
    fetchImpl,
  });

  // Direct unit checks of _copyRangeInto across all branch thresholds.
  const src = makePattern(256, 99);
  const dst = new Uint8Array(300).fill(0xee);

  // Empty / inverted range writes 0 bytes and leaves dst untouched.
  assert.equal(cache._copyRangeInto(src, 10, 10, dst, 5), 0);
  assert.equal(cache._copyRangeInto(src, 20, 10, dst, 5), 0);
  assert.equal(dst[5], 0xee);

  // Small partial copy (<= 64 bytes) at non-zero dstOffset.
  assert.equal(cache._copyRangeInto(src, 7, 7 + 37, dst, 12), 37);
  assert.equal(dst[11], 0xee);
  assert.deepEqual(dst.subarray(12, 12 + 37), src.subarray(7, 7 + 37));
  assert.equal(dst[12 + 37], 0xee);

  // Exact 64-byte boundary copy.
  dst.fill(0xee);
  assert.equal(cache._copyRangeInto(src, 13, 13 + 64, dst, 4), 64);
  assert.deepEqual(dst.subarray(4, 68), src.subarray(13, 77));
  assert.equal(dst[3], 0xee);
  assert.equal(dst[68], 0xee);

  // Large partial copy (> 64 bytes).
  dst.fill(0xee);
  assert.equal(cache._copyRangeInto(src, 19, 19 + 129, dst, 8), 129);
  assert.deepEqual(dst.subarray(8, 137), src.subarray(19, 148));
  assert.equal(dst[7], 0xee);
  assert.equal(dst[137], 0xee);

  // Full buffer fast path (sliceStart === 0 && sliceEnd === src.byteLength).
  dst.fill(0xee);
  assert.equal(cache._copyRangeInto(src, 0, src.byteLength, dst, 10), 256);
  assert.deepEqual(dst.subarray(10, 266), src);
  assert.equal(dst[9], 0xee);
  assert.equal(dst[266], 0xee);

  // Multi-slab & partial-slab readInto (cold -> async, then warm -> tryReadIntoSync & read).
  const spanOffset = slabSize - 500;
  const spanLen = slabSize + 20 * 1024; // spans slab 0, slab 1, and partial slab 2
  const outAsync = new Uint8Array(spanLen + 32).fill(0xaa);
  const nAsync = await cache.readInto(url, spanOffset, spanLen, outAsync, 16);
  assert.equal(nAsync, spanLen);
  assert.equal(outAsync[15], 0xaa);
  assert.deepEqual(outAsync.subarray(16, 16 + spanLen), fileBytes.subarray(spanOffset, spanOffset + spanLen));
  assert.equal(outAsync[16 + spanLen], 0xaa);

  // Warm multi-slab tryReadIntoSync (zero-alloc sync path).
  const outSync = new Uint8Array(spanLen + 16).fill(0xbb);
  const nSync = cache.tryReadIntoSync(url, spanOffset, spanLen, outSync, 8);
  assert.equal(nSync, spanLen);
  assert.equal(outSync[7], 0xbb);
  assert.deepEqual(outSync.subarray(8, 8 + spanLen), fileBytes.subarray(spanOffset, spanOffset + spanLen));
  assert.equal(outSync[8 + spanLen], 0xbb);

  // Partial EOF-clamped multi-slab read (requests past end of partial slab 2).
  const tailOffset = slabSize * 2 - 100;
  const tailReqLen = 64 * 1024;
  const expectedTailLen = fileBytes.byteLength - tailOffset;
  const outTail = new Uint8Array(tailReqLen).fill(0xcc);
  const nTail = cache.tryReadIntoSync(url, tailOffset, tailReqLen, outTail, 0);
  assert.equal(nTail, expectedTailLen);
  assert.deepEqual(outTail.subarray(0, expectedTailLen), fileBytes.subarray(tailOffset));
  assert.equal(outTail[expectedTailLen], 0xcc);

  // Async read() multi-slab & cold assembly matches byte-for-byte.
  cache.clear();
  const fullRead = await cache.read(url, spanOffset, spanLen);
  assert.deepEqual(fullRead, fileBytes.subarray(spanOffset, spanOffset + spanLen));

  cache.destroy();
});

// ---------------------------------------------------------------------------
// 2. io_range_cache.js: SLRU skips redundant _slabs Map mutations & evicts Probation first
// ---------------------------------------------------------------------------

test('io_range_cache: SLRU skips redundant _slabs Map delete+set on hits and protects hot slabs from scan eviction', async () => {
  const slabSize = 64 * 1024;
  const totalSlabs = 10;
  const fileBytes = makePattern(slabSize * totalSlabs, 101);
  const url = 'game/slru_test.rpf';
  const { fetchImpl, calls } = createRangeFetchMock({ [url]: fileBytes }, { [url]: '"slru-1"' });

  // 6 slabs total budget -> SLRU enabled (minSlabs = 4).
  const cache = new ImmutableHttpfsCache({
    slabSize,
    slabMaxBytes: slabSize * 6,
    prefetchAheadSlabs: 0,
    adaptiveSubSlabSizing: false,
    rpfHeaderProtectBytes: 0, // test genuine demand promotion from Probation -> Protected
    fetchImpl,
  });
  assert.equal(cache._isSlruEnabled(), true);

  const scratch = new Uint8Array(32);
  // Load slabs 0, 1, 2 into Probation.
  await cache.readInto(url, 0 * slabSize, 32, scratch, 0);
  await cache.readInto(url, 1 * slabSize, 32, scratch, 0);
  await cache.readInto(url, 2 * slabSize, 32, scratch, 0);
  assert.equal(cache._probationSlabs.size, 3);
  assert.equal(cache._protectedSlabs.size, 0);

  // Instrument _slabs.delete and _slabs.set during SLRU hits!
  let slabMapDeletes = 0;
  let slabMapSets = 0;
  const origDel = cache._slabs.delete.bind(cache._slabs);
  const origSet = cache._slabs.set.bind(cache._slabs);
  cache._slabs.delete = (k) => {
    slabMapDeletes += 1;
    return origDel(k);
  };
  cache._slabs.set = (k, v) => {
    slabMapSets += 1;
    return origSet(k, v);
  };

  // Re-access slab 0 (reuse distance = 2 switches: 0 -> 1 -> 2 -> 0) -> promotes to Protected!
  assert.equal(cache.tryReadIntoSync(url, 0 * slabSize, 32, scratch, 0), 32);
  assert.equal(cache._protectedSlabs.size, 1);
  assert.equal(cache._probationSlabs.size, 2);

  // Alternate hits across Protected slab 0 and Probation slabs 1 & 2 -> zero _slabs Map mutations!
  for (let i = 0; i < 20; i += 1) {
    const s = i % 3;
    assert.equal(cache.tryReadIntoSync(url, s * slabSize + 16, 32, scratch, 0), 32);
  }
  assert.equal(slabMapDeletes, 0, 'SLRU hits must not mutate _slabs Map via delete');
  assert.equal(slabMapSets, 0, 'SLRU hits must not mutate _slabs Map via set');

  cache._slabs.delete = origDel;
  cache._slabs.set = origSet;

  // Stream a one-shot scan of slabs 3..8 (6 new slabs) -> Probation slabs are evicted,
  // Protected slab 0 survives scan pollution!
  const callsBeforeScan = calls.length;
  for (let s = 3; s <= 8; s += 1) {
    await cache.readInto(url, s * slabSize, 32, scratch, 0);
  }
  assert.equal(calls.length - callsBeforeScan, 6);
  assert.ok(cache._slabs.size <= 6, 'slab budget must remain strictly bounded');
  assert.equal(cache._slabKeyMeta.size, cache._slabs.size, '_slabKeyMeta must stay synchronized with _slabs');

  // Protected slab 0 must still be a synchronous RAM hit with exact bytes!
  const callsBeforeCheck = calls.length;
  const hitBytes = cache.tryReadIntoSync(url, 0 * slabSize, 32, scratch, 0);
  assert.equal(hitBytes, 32);
  assert.deepEqual(scratch, fileBytes.subarray(0, 32));
  assert.equal(calls.length, callsBeforeCheck);

  // Verify non-SLRU fallback (3-slab budget) still maintains exact LRU order on _slabs.
  const lruCache = new ImmutableHttpfsCache({
    slabSize,
    slabMaxBytes: slabSize * 3,
    prefetchAheadSlabs: 0,
    adaptiveSubSlabSizing: false,
    fetchImpl,
  });
  assert.equal(lruCache._isSlruEnabled(), false);
  await lruCache.readInto(url, 0 * slabSize, 32, scratch, 0);
  await lruCache.readInto(url, 1 * slabSize, 32, scratch, 0);
  await lruCache.readInto(url, 2 * slabSize, 32, scratch, 0);
  // Touch slab 0 so slab 1 becomes the LRU victim.
  assert.equal(lruCache.tryReadIntoSync(url, 0 * slabSize, 32, scratch, 0), 32);
  await lruCache.readInto(url, 3 * slabSize, 32, scratch, 0);
  assert.equal(lruCache.tryReadIntoSync(url, 0 * slabSize, 32, scratch, 0), 32, 'MRU slab 0 must stay resident');
  assert.equal(lruCache.tryReadIntoSync(url, 1 * slabSize, 32, scratch, 0), -1, 'LRU slab 1 must be evicted');

  cache.destroy();
  lruCache.destroy();
});

// ---------------------------------------------------------------------------
// 3. io_range_cache.js: _recordObservedHttpMeta early-exit & change update
// ---------------------------------------------------------------------------

test('io_range_cache: _recordObservedHttpMeta early-exits when size/etag unchanged and invalidates on change', async () => {
  const slabSize = 64 * 1024;
  const urlA = 'game/meta_a.rpf';
  const urlB = 'game/meta_b.rpf';
  let curEtagA = '"v1"';
  let curDataA = makePattern(slabSize * 2, 7);
  const dataB = makePattern(slabSize * 2, 8);

  const fetchImpl = async (url, init = {}) => {
    const data = url === urlA ? curDataA : dataB;
    const etag = url === urlA ? curEtagA : '"b1"';
    const m = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), data.byteLength - 1);
    const slice = data.slice(start, end + 1);
    return {
      ok: true,
      status: 206,
      headers: new Map([
        ['Content-Range', `bytes ${start}-${end}/${data.byteLength}`],
        ['ETag', etag],
      ]),
      async arrayBuffer() {
        return slice.buffer;
      },
    };
  };

  const cache = new ImmutableHttpfsCache({
    slabSize,
    slabMaxBytes: slabSize * 8,
    prefetchAheadSlabs: 0,
    adaptiveSubSlabSizing: false,
    fetchImpl,
  });

  // Initial read populates slab 0 and records observed HTTP meta.
  const firstSlice = await cache.read(urlA, 0, 64);
  assert.deepEqual(firstSlice, curDataA.subarray(0, 64));
  const initialMetaObj = cache._fileMeta.get(urlA);
  assert.equal(initialMetaObj.size, curDataA.byteLength);
  assert.equal(initialMetaObj.etag, '"v1"');
  const fp1 = initialMetaObj.fileFingerprint;
  assert.ok(fp1);

  // Instrument _fileMeta.set and _lookupSeededFingerprintRecord to verify zero churn on repeated identical observations.
  let metaSetCalls = 0;
  let lookupCalls = 0;
  const origMetaSet = cache._fileMeta.set.bind(cache._fileMeta);
  const origLookup = cache._lookupSeededFingerprintRecord.bind(cache);
  cache._fileMeta.set = (k, v) => {
    metaSetCalls += 1;
    return origMetaSet(k, v);
  };
  cache._lookupSeededFingerprintRecord = (u) => {
    lookupCalls += 1;
    return origLookup(u);
  };

  for (let i = 0; i < 50; i += 1) {
    assert.equal(cache._recordObservedHttpMeta(urlA, curDataA.byteLength, '"v1"'), fp1);
    assert.equal(cache._recordObservedHttpMeta(urlA, null, '"v1"'), fp1);
    assert.equal(cache._recordObservedHttpMeta(urlA, curDataA.byteLength, null), fp1);
  }
  assert.equal(metaSetCalls, 0, 'unchanged size/etag must not rewrite _fileMeta');
  assert.equal(lookupCalls, 0, 'unchanged size/etag must not re-normalize path or lookup fingerprints');
  assert.equal(cache._fileMeta.get(urlA), initialMetaObj, 'meta object reference must be preserved');

  // Reading a second URL and returning to urlA updates MRU without allocating a new meta object.
  cache._fileMeta.set = origMetaSet;
  cache._lookupSeededFingerprintRecord = origLookup;
  await cache.read(urlB, 0, 32);
  cache._lookupSeededFingerprintRecord = (u) => {
    lookupCalls += 1;
    return origLookup(u);
  };
  assert.equal(cache._recordObservedHttpMeta(urlA, curDataA.byteLength, '"v1"'), fp1);
  assert.equal(lookupCalls, 0, 'switching back to unchanged urlA must still early-exit');
  assert.equal(cache._fileMeta.get(urlA), initialMetaObj);

  // ETag change must bypass early-exit, update metadata, and evict stale slabs for urlA!
  cache._lookupSeededFingerprintRecord = origLookup;
  curEtagA = '"v2"';
  curDataA = makePattern(slabSize * 2, 77);
  const fp2 = cache._recordObservedHttpMeta(urlA, curDataA.byteLength, '"v2"');
  assert.notEqual(fp2, fp1);
  assert.equal(cache.getFileMetadata(urlA).etag, '"v2"');
  assert.equal(cache.tryReadSync(urlA, 0, 64), null, 'ETag change must evict cached slabs for urlA');

  // Fresh read fetches new bytes from v2.
  const v2Slice = await cache.read(urlA, 0, 64);
  assert.deepEqual(v2Slice, curDataA.subarray(0, 64));

  // Size change must also bypass early-exit, update size, and evict cached slabs!
  const newSize = slabSize * 3;
  const fp3 = cache._recordObservedHttpMeta(urlA, newSize, '"v2"');
  assert.notEqual(fp3, fp2);
  assert.equal(cache.getFileSize(urlA), newSize);
  assert.equal(cache.tryReadSync(urlA, 0, 64), null, 'size change must evict cached slabs for urlA');

  // Explicit setFileFingerprint bumps epoch so subsequent observation re-validates.
  const seededFp = cache.setFileFingerprint(urlB, { size: dataB.byteLength, etag: '"b-override"' });
  assert.ok(seededFp);
  const observedAfterSeed = cache._recordObservedHttpMeta(urlB, dataB.byteLength, '"b1"');
  assert.notEqual(observedAfterSeed, seededFp);
  assert.equal(cache.getFileMetadata(urlB).etag, '"b1"');

  cache.destroy();
});

// ---------------------------------------------------------------------------
// 4. io_range_cache.js: cached isVideo classification & direct key metadata
// ---------------------------------------------------------------------------

test('io_range_cache: caches per-URL isVideo classification and avoids reverse string parsing on eviction', async () => {
  const slabSize = 2 * 1024 * 1024;
  const bk2Url = 'game/movies/intro_4k.bk2';
  const rpfUrl = 'game/x64/world_stream.rpf';
  const bk2Data = makePattern(slabSize, 11);
  const rpfData = makePattern(slabSize, 22);
  const { fetchImpl } = createRangeFetchMock(
    { [bk2Url]: bk2Data, [rpfUrl]: rpfData },
    { [bk2Url]: '"bk2"', [rpfUrl]: '"rpf"' },
  );

  const cache = new ImmutableHttpfsCache({
    slabSize,
    slabMaxBytes: slabSize * 4,
    prefetchAheadSlabs: 0,
    fetchImpl,
  });

  const dst = new Uint8Array(64);
  await cache.readInto(bk2Url, 0, 64, dst, 0);
  await cache.readInto(rpfUrl, 0, 64, dst, 0);

  assert.equal(cache._urlIsVideo.get(bk2Url), true);
  assert.equal(cache._urlIsVideo.get(rpfUrl), false);
  assert.equal(cache._isVideoUrl(bk2Url), true);
  assert.equal(cache._isVideoUrl(rpfUrl), false);

  // Repeated sync reads reuse cached isVideo and never downgrade .bk2 locality.
  for (let i = 0; i < 25; i += 1) {
    assert.equal(cache.tryReadIntoSync(bk2Url, (i * 131072) % (slabSize - 64), 64, dst, 0), 64);
  }
  assert.equal(cache.getUrlLocality(bk2Url), null, 'video URLs bypass adaptive sub-slab locality tracking');

  // Verify _slabKeyMeta tracks direct { url, idx, subUnitSize } entries cleanly.
  assert.equal(cache._slabKeyMeta.size, cache._slabs.size);
  const bk2Key = cache._slabKey(bk2Url, 0);
  assert.deepEqual(cache._slabKeyMeta.get(bk2Key), { url: bk2Url, idx: 0, subUnitSize: 0 });

  // Bounded _urlIsVideo eviction check.
  for (let i = 0; i < 1200; i += 1) {
    cache._isVideoUrl(`game/tmp_${i}.${i % 2 === 0 ? 'bk2' : 'rpf'}`);
  }
  assert.ok(cache._urlIsVideo.size <= 1024, '_urlIsVideo cache must remain strictly bounded');

  cache.clear();
  assert.equal(cache._urlIsVideo.size, 0);
  assert.equal(cache._slabKeyMeta.size, 0);
  assert.equal(cache._chunkKeyMeta.size, 0);
  cache.destroy();
});

// ---------------------------------------------------------------------------
// 5. io_scheduler.js: concurrent scheduleReadInto deduplication & edge cases
// ---------------------------------------------------------------------------

test('io_scheduler: concurrent scheduleReadInto requests share a single underlying read and deliver exact bytes', async () => {
  const payload = makePattern(256, 33);
  const readIntoCalls = [];
  const gate = deferred();

  const rangeCache = {
    read() {
      throw new Error('read() should not be called when readInto() is available');
    },
    async readInto(filePath, offset, length, dst, dstOffset) {
      readIntoCalls.push({ filePath, offset, length, dstOffset });
      const data = await gate.promise;
      const n = Math.min(length, data.byteLength, dst.byteLength - dstOffset);
      dst.set(data.subarray(0, n), dstOffset);
      return n;
    },
  };

  const scheduler = new IoPriorityScheduler({
    rangeCache,
    maxConcurrency: 4,
    dedupeInFlight: true,
    sleep: async () => {},
  });

  const dst1 = new Uint8Array(256);
  const dst2 = new Uint8Array(300).fill(0xaa);
  const dst3 = new Uint8Array(320).fill(0xbb);

  const p1 = scheduler.scheduleReadInto('x64/world.rpf', 4096, 256, dst1, 0, {
    priority: IO_PRIORITY.NORMAL,
  });
  const p2 = scheduler.scheduleReadInto('/x64/world.rpf', 4096, 256, dst2, 16, {
    priority: IO_PRIORITY.HIGH,
  });
  const p3 = scheduler.scheduleReadInto('x64/world.rpf', 4096, 256, dst3, 32, {
    priority: IO_PRIORITY.CRITICAL,
  });
  // A concurrent scheduleRead for the exact same key also coalesces onto the scheduleReadInto task!
  const pRaw = scheduler.scheduleRead('x64/world.rpf', 4096, 256, {
    priority: IO_PRIORITY.HIGH,
  });

  assert.equal(readIntoCalls.length, 1, 'only 1 underlying readInto call may be issued');
  const midStats = scheduler.getStats();
  assert.equal(midStats.enqueued, 1);
  assert.equal(midStats.dispatched, 1);
  assert.equal(midStats.deduped, 3);
  assert.equal(midStats.inFlight, 1);

  gate.resolve(payload);
  const [n1, n2, n3, rawBytes] = await Promise.all([p1, p2, p3, pRaw]);
  assert.equal(n1, 256);
  assert.equal(n2, 256);
  assert.equal(n3, 256);
  assert.deepEqual(dst1, payload);
  assert.equal(dst2[15], 0xaa);
  assert.deepEqual(dst2.subarray(16, 16 + 256), payload);
  assert.equal(dst2[16 + 256], 0xaa);
  assert.equal(dst3[31], 0xbb);
  assert.deepEqual(dst3.subarray(32, 32 + 256), payload);
  assert.equal(dst3[32 + 256], 0xbb);
  assert.deepEqual(rawBytes, payload);
  // Ensure rawBytes is an owned copy independent from dst1.
  dst1[0] ^= 0xff;
  assert.equal(rawBytes[0], payload[0]);

  assert.equal(readIntoCalls.length, 1);
  assert.equal(scheduler.getStats().inFlight, 0);
  assert.equal(scheduler.getStats().completed, 1);
  scheduler.destroy();
});

test('io_scheduler: deduped scheduleReadInto promotes priority, handles primary abort, and isolates detached dst', async () => {
  const payload = makePattern(64, 55);
  const blockerGate = deferred();
  const dispatchOrder = [];

  const rangeCache = {
    read(filePath, offset, length) {
      dispatchOrder.push(filePath);
      if (filePath === 'blocker.bin') return blockerGate.promise;
      return Promise.resolve(payload.subarray(0, length));
    },
    async readInto(filePath, offset, length, dst, dstOffset) {
      dispatchOrder.push(filePath);
      if (filePath === 'blocker.bin') {
        await blockerGate.promise;
        return length;
      }
      const n = Math.min(length, payload.byteLength, dst.byteLength - dstOffset);
      dst.set(payload.subarray(0, n), dstOffset);
      return n;
    },
  };

  const scheduler = new IoPriorityScheduler({
    rangeCache,
    maxConcurrency: 1,
    agingWindowMs: 0,
    dedupeInFlight: true,
    sleep: async () => {},
  });

  // Occupy the single slot so subsequent reads stay queued.
  const pBlocker = scheduler.scheduleRead('blocker.bin', 0, 8, { priority: IO_PRIORITY.CRITICAL });

  const abortedDst = new Uint8Array(64).fill(0x99);
  const survivorDst = new Uint8Array(64).fill(0x11);
  const normalDst = new Uint8Array(64);
  const abortPrimary = new AbortController();

  // Queue PREFETCH scheduleReadInto, then NORMAL other, then CRITICAL deduped scheduleReadInto.
  const pPrefPrimary = scheduler.scheduleReadInto('shared.rpf', 0, 64, abortedDst, 0, {
    priority: IO_PRIORITY.PREFETCH,
    signal: abortPrimary.signal,
  });
  const pOtherNormal = scheduler.scheduleReadInto('other.rpf', 0, 64, normalDst, 0, {
    priority: IO_PRIORITY.NORMAL,
  });
  const pCritJoiner = scheduler.scheduleReadInto('shared.rpf', 0, 64, survivorDst, 0, {
    priority: IO_PRIORITY.CRITICAL,
  });

  // Abort primary waiter while still queued -> survivorDst must be promoted to primary and abortedDst untouched!
  abortPrimary.abort();
  await assert.rejects(pPrefPrimary, { name: 'AbortError' });

  blockerGate.resolve(new Uint8Array(8));
  const [nCrit, nOther] = await Promise.all([pCritJoiner, pOtherNormal, pBlocker]);
  assert.equal(nCrit, 64);
  assert.equal(nOther, 64);
  assert.deepEqual(dispatchOrder, ['blocker.bin', 'shared.rpf', 'other.rpf']);
  assert.deepEqual(survivorDst, payload);
  assert.deepEqual(abortedDst, new Uint8Array(64).fill(0x99), 'aborted primary dst must never be modified');

  // Detached primary dst while queued with healthy coalesced scheduleReadInto peer:
  const gate2 = deferred();
  const s2 = new IoPriorityScheduler({
    rangeCache: {
      read() {
        return gate2.promise;
      },
      async readInto(p, o, l, d, off) {
        if (p === 'hold.bin') {
          await gate2.promise;
          return l;
        }
        d.set(payload.subarray(0, l), off);
        return l;
      },
    },
    maxConcurrency: 1,
    dedupeInFlight: true,
    sleep: async () => {},
  });
  const pHold = s2.scheduleReadInto('hold.bin', 0, 8, new Uint8Array(8), 0, {
    priority: IO_PRIORITY.CRITICAL,
  });
  const willDetach = new Uint8Array(new ArrayBuffer(64));
  const healthyPeer = new Uint8Array(64);
  const pBad = s2.scheduleReadInto('detach_shared.rpf', 0, 64, willDetach, 0, {
    priority: IO_PRIORITY.HIGH,
  });
  const pGood = s2.scheduleReadInto('detach_shared.rpf', 0, 64, healthyPeer, 0, {
    priority: IO_PRIORITY.HIGH,
  });
  // Detach primary dst while queued.
  structuredClone(willDetach.buffer, { transfer: [willDetach.buffer] });
  gate2.resolve(new Uint8Array(8));
  await pHold;
  const [badRes, goodRes] = await Promise.allSettled([pBad, pGood]);
  assert.equal(badRes.status, 'rejected');
  assert.ok(badRes.reason instanceof TypeError);
  assert.equal(goodRes.status, 'fulfilled');
  assert.equal(goodRes.value, 64);
  assert.deepEqual(healthyPeer, payload);
  assert.equal(s2.getStats().inFlight, 0);

  scheduler.destroy();
  s2.destroy();
});

// ---------------------------------------------------------------------------
// 6. io_scheduler.js: error propagation and shared retry on deduped scheduleReadInto
// ---------------------------------------------------------------------------

test('io_scheduler: deduped scheduleReadInto propagates errors to all callers and shares retries cleanly', async () => {
  // Part A: Non-retryable 404 rejects both deduped callers with 1 readInto call, then cleans up key.
  let calls404 = 0;
  let gate404 = deferred();
  const s404 = new IoPriorityScheduler({
    rangeCache: {
      read() {
        throw new Error('unexpected');
      },
      readInto() {
        calls404 += 1;
        return gate404.promise;
      },
    },
    maxConcurrency: 2,
    maxRetries: 2,
    dedupeInFlight: true,
    sleep: async () => {},
  });

  const p1 = s404.scheduleReadInto('missing.rpf', 0, 32, new Uint8Array(32), 0);
  const p2 = s404.scheduleReadInto('missing.rpf', 0, 32, new Uint8Array(32), 0);
  assert.equal(calls404, 1);

  const err404 = new Error('HTTP 404 reading missing.rpf');
  err404.status = 404;
  gate404.reject(err404);

  const [r1, r2] = await Promise.allSettled([p1, p2]);
  assert.equal(r1.status, 'rejected');
  assert.equal(r2.status, 'rejected');
  assert.equal(r1.reason, err404);
  assert.equal(r2.reason, err404);
  assert.equal(calls404, 1);
  assert.equal(s404.getStats().inFlight, 0);

  // Subsequent request for same key starts fresh (active key was cleared).
  gate404 = deferred();
  const dstRetry = new Uint8Array(32);
  const p3 = s404.scheduleReadInto('missing.rpf', 0, 32, dstRetry, 0);
  assert.equal(calls404, 2);
  gate404.resolve(32);
  assert.equal(await p3, 32);
  s404.destroy();

  // Part B: Transient HTTP 503 retries once and resolves BOTH deduped scheduleReadInto callers.
  let attempts = 0;
  const payload = makePattern(48, 88);
  const firstGate = deferred();
  const sRetry = new IoPriorityScheduler({
    rangeCache: {
      read() {
        throw new Error('unexpected');
      },
      async readInto(filePath, offset, length, dst, dstOffset) {
        attempts += 1;
        if (attempts === 1) {
          await firstGate.promise;
          const e = new Error('HTTP 503 temporary');
          e.status = 503;
          throw e;
        }
        dst.set(payload.subarray(0, length), dstOffset);
        return length;
      },
    },
    maxConcurrency: 2,
    maxRetries: 2,
    baseRetryDelayMs: 1,
    dedupeInFlight: true,
    sleep: async () => {},
  });

  const dA = new Uint8Array(48);
  const dB = new Uint8Array(48);
  const pA = sRetry.scheduleReadInto('flaky.rpf', 0, 48, dA, 0);
  const pB = sRetry.scheduleReadInto('flaky.rpf', 0, 48, dB, 0);
  assert.equal(attempts, 1);
  firstGate.resolve();
  const [nA, nB] = await Promise.all([pA, pB]);
  assert.equal(nA, 48);
  assert.equal(nB, 48);
  assert.deepEqual(dA, payload);
  assert.deepEqual(dB, payload);
  assert.equal(attempts, 2);
  assert.equal(sRetry.getStats().retries, 1);
  assert.equal(sRetry.getStats().deduped, 1);
  sRetry.destroy();
});

// ---------------------------------------------------------------------------
// 7. io_scheduler.js: single-pass _drain hoisted clock, priority order & non-async sync fast path
// ---------------------------------------------------------------------------

test('io_scheduler: single-pass _drain hoists clock, preserves priority/aging order, and avoids async wrapper on sync hits', async () => {
  // Confirm _runTask is non-async (regular Function, not AsyncFunction).
  assert.equal(IoPriorityScheduler.prototype._runTask.constructor.name, 'Function');

  let fakeNow = 1000;
  let clockReads = 0;
  const dispatchOrder = [];
  const gates = [];

  const scheduler = new IoPriorityScheduler({
    rangeCache: {
      read(filePath) {
        dispatchOrder.push(filePath);
        const g = deferred();
        gates.push(g);
        return g.promise;
      },
    },
    maxConcurrency: 4,
    maxPrefetchConcurrency: 4,
    reservedForegroundSlots: 0,
    agingWindowMs: 500,
    now: () => {
      clockReads += 1;
      return fakeNow;
    },
    sleep: async () => {},
  });

  // Calling _drain() when all queues are empty must NOT call now() at all!
  clockReads = 0;
  scheduler._drain();
  assert.equal(clockReads, 0, 'empty _drain must not query clock');

  // Fill all 4 slots first.
  const initial = [];
  for (let i = 0; i < 4; i += 1) {
    initial.push(scheduler.scheduleRead(`init_${i}.bin`, 0, 8, { priority: IO_PRIORITY.CRITICAL }));
  }

  // Enqueue mixed-priority burst while slots are full.
  const pPref = scheduler.scheduleRead('pref.bin', 0, 8, { priority: IO_PRIORITY.PREFETCH });
  const pNorm = scheduler.scheduleRead('norm.bin', 0, 8, { priority: IO_PRIORITY.NORMAL });
  const pHigh = scheduler.scheduleRead('high.bin', 0, 8, { priority: IO_PRIORITY.HIGH });
  const pCrit = scheduler.scheduleRead('crit.bin', 0, 8, { priority: IO_PRIORITY.CRITICAL });

  // Advance clock by 100ms (< agingWindowMs) and release all 4 blockers ->
  // verify strict CRITICAL > HIGH > NORMAL > PREFETCH order and single clock read per _drain!
  fakeNow = 1100;
  dispatchOrder.length = 0;
  while (gates.length > 0) {
    gates.shift().resolve(new Uint8Array(8));
  }
  await Promise.all(initial);
  assert.deepEqual(dispatchOrder, ['crit.bin', 'high.bin', 'norm.bin', 'pref.bin']);

  while (gates.length > 0) {
    gates.shift().resolve(new Uint8Array(8));
  }
  await Promise.all([pPref, pNorm, pHigh, pCrit]);

  // Verify burst _drain with 4 free slots reads clock only ONCE for all 4 dequeues!
  const sBurst = new IoPriorityScheduler({
    rangeCache: {
      read(filePath) {
        dispatchOrder.push(filePath);
        const g = deferred();
        gates.push(g);
        return g.promise;
      },
    },
    maxConcurrency: 4,
    maxPrefetchConcurrency: 4,
    reservedForegroundSlots: 0,
    agingWindowMs: 500,
    now: () => {
      clockReads += 1;
      return fakeNow;
    },
    sleep: async () => {},
  });
  // Push 4 tasks manually then call _drain() once to verify single hoisted clock read.
  const bPromises = [];
  sBurst._inFlight = 4; // temporarily hold slots while enqueuing
  bPromises.push(sBurst.scheduleRead('b_pref.bin', 0, 8, { priority: IO_PRIORITY.PREFETCH }));
  bPromises.push(sBurst.scheduleRead('b_norm.bin', 0, 8, { priority: IO_PRIORITY.NORMAL }));
  bPromises.push(sBurst.scheduleRead('b_high.bin', 0, 8, { priority: IO_PRIORITY.HIGH }));
  bPromises.push(sBurst.scheduleRead('b_crit.bin', 0, 8, { priority: IO_PRIORITY.CRITICAL }));
  sBurst._inFlight = 0;
  dispatchOrder.length = 0;
  clockReads = 0;
  sBurst._drain();
  assert.equal(clockReads, 1, 'single-pass _drain must hoist clock read once for the entire drain burst');
  assert.deepEqual(dispatchOrder, ['b_crit.bin', 'b_high.bin', 'b_norm.bin', 'b_pref.bin']);
  while (gates.length > 0) {
    gates.shift().resolve(new Uint8Array(8));
  }
  await Promise.all(bPromises);

  // Hot synchronous cache-hit fast path: rangeCache.read / readInto returns synchronous values
  // (non-thenables). 5,000 back-to-back calls must complete cleanly with 0 stack overflow.
  const syncPayload = makePattern(32, 123);
  let syncCalls = 0;
  const sSync = new IoPriorityScheduler({
    rangeCache: {
      read(p, off, len) {
        syncCalls += 1;
        return syncPayload.subarray(0, len);
      },
      readInto(p, off, len, dst, dstOffset) {
        syncCalls += 1;
        dst.set(syncPayload.subarray(0, len), dstOffset);
        return len;
      },
    },
    maxConcurrency: 4,
    dedupeInFlight: true,
    sleep: async () => {},
  });

  const dstSync = new Uint8Array(32);
  for (let i = 0; i < 5000; i += 1) {
    const p =
      i % 2 === 0
        ? sSync.scheduleReadInto(`hot_${i}.rpf`, 0, 32, dstSync, 0)
        : sSync.scheduleRead(`hot_${i}.rpf`, 0, 32);
    // Synchronous completion frees concurrency slot immediately without awaiting!
    assert.equal(sSync.getStats().inFlight, 0);
    const val = await p;
    if (i % 2 === 0) {
      assert.equal(val, 32);
      assert.deepEqual(dstSync, syncPayload);
    } else {
      assert.deepEqual(val, syncPayload);
    }
  }
  assert.equal(syncCalls, 5000);
  assert.equal(sSync.getStats().completed, 5000);

  scheduler.destroy();
  sBurst.destroy();
  sSync.destroy();
});

// ---------------------------------------------------------------------------
// 8. Classic Web Worker VM dual compatibility check for both modified modules
// ---------------------------------------------------------------------------

test('classic Web Worker VM loads optimized io_range_cache.js and io_scheduler.js with full parity', async () => {
  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    performance,
    Date,
    Math,
    Uint8Array,
    ArrayBuffer,
    DataView,
    Map,
    Set,
    WeakSet,
    Promise,
    Error,
    TypeError,
    RangeError,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;

  const schedSrc = fs.readFileSync(path.join(repoRoot, 'web/workers/io_scheduler.js'), 'utf8');
  const cacheSrc = fs.readFileSync(path.join(repoRoot, 'web/workers/io_range_cache.js'), 'utf8');
  vm.runInNewContext(schedSrc, sandbox);
  vm.runInNewContext(cacheSrc, sandbox);

  assert.ok(sandbox.PlayGta6IoScheduler);
  assert.ok(sandbox.PlayGta6IoRangeCache);
  assert.equal(
    sandbox.PlayGta6IoScheduler.IoPriorityScheduler.prototype._runTask.constructor.name,
    'Function',
  );
  assert.equal(
    typeof sandbox.PlayGta6IoRangeCache.ImmutableHttpfsCache.prototype._copyRangeInto,
    'function',
  );

  // Quick smoke test of Worker-loaded cache + scheduler deduped scheduleReadInto.
  const data = makePattern(128 * 1024, 202);
  const url = 'game/worker_smoke.rpf';
  const { fetchImpl, calls } = createRangeFetchMock({ [url]: data }, { [url]: '"w1"' });
  const wCache = new sandbox.PlayGta6IoRangeCache.ImmutableHttpfsCache({
    slabSize: 64 * 1024,
    slabMaxBytes: 256 * 1024,
    prefetchAheadSlabs: 0,
    fetchImpl,
  });
  const wSched = new sandbox.PlayGta6IoScheduler.IoPriorityScheduler({
    rangeCache: wCache,
    maxConcurrency: 2,
    dedupeInFlight: true,
    sleep: async () => {},
  });

  const d1 = new Uint8Array(1024);
  const d2 = new Uint8Array(1024);
  const [n1, n2] = await Promise.all([
    wSched.scheduleReadInto(url, 65000, 1024, d1, 0),
    wSched.scheduleReadInto(url, 65000, 1024, d2, 0),
  ]);
  assert.equal(n1, 1024);
  assert.equal(n2, 1024);
  assert.deepEqual(d1, data.subarray(65000, 66024));
  assert.deepEqual(d2, data.subarray(65000, 66024));
  assert.equal(wSched.getStats().deduped, 1);
  assert.equal(calls.length, 2, '2 slabs fetched once for the shared multi-slab readInto');

  wSched.destroy();
  wCache.destroy();
});
