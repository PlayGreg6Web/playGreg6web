import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const WORKERS_DIR = path.join(ROOT_DIR, 'web', 'workers');
const require = createRequire(import.meta.url);

const ioSchedulerMod = require('../web/workers/io_scheduler.js');
const ioOpfsStoreMod = require('../web/workers/io_opfs_store.js');
const ioRangeCacheMod = require('../web/workers/io_range_cache.js');
const rangeCacheMod = require('../web/workers/range_cache.js');
const rpf9VfsMod = require('../web/workers/rpf9_vfs.js');

const { IO_PRIORITY, IoPriorityScheduler } = ioSchedulerMod;
const { IoOpfsStore, buildFileFingerprint, opfsL2PathToken, opfsL2RangeFileName } = ioOpfsStoreMod;
const { ImmutableHttpfsCache } = ioRangeCacheMod;
const { RangeCache, detectSequentialRead } = rangeCacheMod;
const {
  RpfArchiveVfs,
  RpfVfsMountTable,
  RpfTocCache,
  buildSyntheticRpf9Buffer,
  parseRpfHeader,
  parseTocEntry,
  joaatHash,
  RPF9_HEADER_SIZE,
  RPF9_ENTRY_STRIDE,
} = rpf9VfsMod;

function makeDeterministicBytes(size, seed = 17) {
  const out = new Uint8Array(size);
  let x = (seed >>> 0) || 1;
  for (let i = 0; i < size; i += 1) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    out[i] = (x >>> 24) ^ (i & 0xff);
  }
  return out;
}

function createMockRangeFetch(filesByUrl, options = {}) {
  const calls = [];
  const etagByUrl = options.etagByUrl || new Map();

  async function fetchImpl(url, init = {}) {
    const method = (init && init.method ? init.method : 'GET').toUpperCase();
    const rangeHeader =
      init && init.headers && (init.headers.Range || init.headers.range)
        ? String(init.headers.Range || init.headers.range)
        : null;
    calls.push({ url, method, rangeHeader });

    const data = filesByUrl.get(url);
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

    const etag = etagByUrl.get(url) || null;
    if (method === 'HEAD') {
      const headers = new Map([['Content-Length', String(data.byteLength)]]);
      if (etag) headers.set('ETag', etag);
      return {
        ok: true,
        status: 200,
        headers,
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    if (rangeHeader) {
      const m = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader);
      if (m) {
        const start = Number(m[1]);
        const endReq = Number(m[2]);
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
        const end = Math.min(endReq, data.byteLength - 1);
        const slice = data.slice(start, end + 1);
        const headers = new Map([
          ['Content-Range', `bytes ${start}-${end}/${data.byteLength}`],
          ['Content-Length', String(slice.byteLength)],
        ]);
        if (etag) headers.set('ETag', etag);
        return {
          ok: true,
          status: 206,
          headers,
          async arrayBuffer() {
            return slice.buffer;
          },
        };
      }
    }

    const full = data.slice();
    const headers = new Map([['Content-Length', String(full.byteLength)]]);
    if (etag) headers.set('ETag', etag);
    return {
      ok: true,
      status: 200,
      headers,
      async arrayBuffer() {
        return full.buffer;
      },
    };
  }

  return { fetchImpl, calls };
}

function createMockOpfsDir() {
  const files = new Map();
  const stats = {
    getFileHandleRead: 0,
    getFileHandleWrite: 0,
    syncReads: 0,
    syncWrites: 0,
    removeCalls: 0,
    keysCalls: 0,
  };

  function makeNotFound(name) {
    const err = new Error(`NotFoundError: ${name}`);
    err.name = 'NotFoundError';
    return err;
  }

  const dir = {
    files,
    stats,
    async *keys() {
      stats.keysCalls += 1;
      for (const k of files.keys()) {
        yield k;
      }
    },
    async removeEntry(name) {
      stats.removeCalls += 1;
      if (!files.delete(name)) {
        throw makeNotFound(name);
      }
    },
    async getFileHandle(name, opts = {}) {
      const create = Boolean(opts && opts.create);
      if (create) {
        stats.getFileHandleWrite += 1;
        if (!files.has(name)) {
          files.set(name, new Uint8Array(0));
        }
      } else {
        stats.getFileHandleRead += 1;
        if (!files.has(name)) {
          throw makeNotFound(name);
        }
      }
      return {
        kind: 'file',
        name,
        async createSyncAccessHandle() {
          if (!files.has(name)) {
            throw makeNotFound(name);
          }
          let buf = files.get(name);
          return {
            getSize() {
              if (!files.has(name)) {
                throw makeNotFound(name);
              }
              buf = files.get(name);
              return buf.byteLength;
            },
            read(dst, { at = 0 } = {}) {
              stats.syncReads += 1;
              if (!files.has(name)) {
                throw makeNotFound(name);
              }
              buf = files.get(name);
              const avail = Math.max(0, Math.min(dst.byteLength, buf.byteLength - at));
              if (avail > 0) {
                dst.set(buf.subarray(at, at + avail), 0);
              }
              return avail;
            },
            truncate(sz) {
              buf = new Uint8Array(sz);
              files.set(name, buf);
            },
            write(src, { at = 0 } = {}) {
              stats.syncWrites += 1;
              const u8 = src instanceof Uint8Array ? src : new Uint8Array(src);
              const needed = at + u8.byteLength;
              if (needed > buf.byteLength) {
                const grown = new Uint8Array(needed);
                grown.set(buf, 0);
                buf = grown;
              }
              buf.set(u8, at);
              files.set(name, buf);
              return u8.byteLength;
            },
            flush() {},
            close() {},
          };
        },
        async getFile() {
          if (!files.has(name)) {
            throw makeNotFound(name);
          }
          const copy = files.get(name).slice();
          return {
            size: copy.byteLength,
            async arrayBuffer() {
              return copy.buffer;
            },
          };
        },
      };
    },
  };

  return dir;
}

test('Dual compatibility: all 5 worker modules survive double importScripts in classic Worker VM and match CJS exports', () => {
  const modules = [
    { file: 'io_scheduler.js', globalKey: 'PlayGta6IoScheduler', cjs: ioSchedulerMod },
    { file: 'io_opfs_store.js', globalKey: 'PlayGta6IoOpfsStore', cjs: ioOpfsStoreMod },
    { file: 'io_range_cache.js', globalKey: 'PlayGta6IoRangeCache', cjs: ioRangeCacheMod },
    { file: 'range_cache.js', globalKey: 'PlayGta6RangeCache', cjs: rangeCacheMod },
    { file: 'rpf9_vfs.js', globalKey: 'PlayGta6Rpf9Vfs', cjs: rpf9VfsMod },
  ];

  const workerGlobal = {
    console,
    setTimeout,
    clearTimeout,
    TextEncoder,
    TextDecoder,
    URL,
    performance,
    AbortController,
    AbortSignal,
  };
  workerGlobal.self = workerGlobal;
  workerGlobal.globalThis = workerGlobal;

  const ctx = vm.createContext(workerGlobal);
  workerGlobal.importScripts = (...scripts) => {
    for (const rel of scripts) {
      const cleaned = rel.replace(/^\.\//, '');
      const fullPath = path.join(WORKERS_DIR, cleaned);
      const src = fs.readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };

  for (const mod of modules) {
    // First load
    workerGlobal.importScripts(`./${mod.file}`);
    assert.ok(workerGlobal[mod.globalKey], `${mod.file} must expose globalThis.${mod.globalKey}`);

    // Second load: must NOT throw SyntaxError (no top-level const/let/class leaks)
    assert.doesNotThrow(
      () => workerGlobal.importScripts(`./${mod.file}`),
      `${mod.file} must survive double importScripts without SyntaxError`,
    );

    const vmKeys = Object.keys(workerGlobal[mod.globalKey]).sort();
    const cjsKeys = Object.keys(mod.cjs).sort();
    assert.deepEqual(
      vmKeys,
      cjsKeys,
      `${mod.file} Worker globalThis.${mod.globalKey} exports must match Node CJS exports`,
    );
  }
});

test('IoPriorityScheduler: O(1) priority/FIFO queue across 20,000+ reads, wrap-around waves, and concurrency cap', async () => {
  const releaseGates = [];
  let active = 0;
  let peakActive = 0;
  const dispatchOrder = [];

  const mockCache = {
    read(p, offset, length) {
      active += 1;
      if (active > peakActive) peakActive = active;
      dispatchOrder.push({ p, offset, length });
      if (releaseGates.length > 0 && releaseGates[0].armed) {
        return new Promise((resolve) => {
          releaseGates.push({
            armed: false,
            resolve: () => {
              active -= 1;
              resolve(new Uint8Array([offset & 0xff]));
            },
          });
        });
      }
      active -= 1;
      return Promise.resolve(new Uint8Array([offset & 0xff]));
    },
  };

  const scheduler = new IoPriorityScheduler({
    rangeCache: mockCache,
    maxConcurrency: 4,
    maxPrefetchConcurrency: 4,
    reservedForegroundSlots: 0,
    agingWindowMs: 0,
    dedupeInFlight: false,
  });

  // Phase 1: block all 4 slots, queue 400 tasks across all 4 priority tiers, verify strict priority + FIFO.
  const holdGate = [];
  const holdCache = {
    read(p, offset) {
      active += 1;
      if (active > peakActive) peakActive = active;
      dispatchOrder.push({ p, offset });
      return new Promise((resolve) => {
        holdGate.push(() => {
          active -= 1;
          resolve(new Uint8Array([offset & 0xff]));
        });
      });
    },
  };
  const orderScheduler = new IoPriorityScheduler({
    rangeCache: holdCache,
    maxConcurrency: 2,
    maxPrefetchConcurrency: 2,
    reservedForegroundSlots: 0,
    agingWindowMs: 0,
    dedupeInFlight: false,
  });

  active = 0;
  peakActive = 0;
  dispatchOrder.length = 0;

  const pSeed0 = orderScheduler.scheduleRead('seed.rpf', 0, 16, { priority: IO_PRIORITY.NORMAL });
  const pSeed1 = orderScheduler.scheduleRead('seed.rpf', 16, 16, { priority: IO_PRIORITY.NORMAL });
  assert.equal(orderScheduler.getStats().inFlight, 2);

  // Check io_worker.js contention contract: _queues is Array of objects with numeric .length
  assert.equal(Array.isArray(orderScheduler._queues), true);

  const queuedPromises = [];
  for (let i = 0; i < 40; i += 1) {
    queuedPromises.push(
      orderScheduler.scheduleRead('pref.rpf', i, 16, { priority: IO_PRIORITY.PREFETCH }),
    );
    queuedPromises.push(
      orderScheduler.scheduleRead('norm.rpf', i, 16, { priority: IO_PRIORITY.NORMAL }),
    );
    queuedPromises.push(
      orderScheduler.scheduleRead('high.rpf', i, 16, { priority: IO_PRIORITY.HIGH }),
    );
    queuedPromises.push(
      orderScheduler.scheduleRead('crit.rpf', i, 16, { priority: IO_PRIORITY.CRITICAL }),
    );
  }
  assert.equal(orderScheduler._queues[IO_PRIORITY.CRITICAL].length, 40);
  assert.equal(orderScheduler._queues[IO_PRIORITY.HIGH].length, 40);
  assert.equal(orderScheduler._queues[IO_PRIORITY.NORMAL].length, 40);
  assert.equal(orderScheduler._queues[IO_PRIORITY.PREFETCH].length, 40);

  // Drain all gated completions FIFO.
  let drained = 0;
  while (drained < 162) {
    while (holdGate.length > 0) {
      const fn = holdGate.shift();
      fn();
      drained += 1;
    }
    await Promise.resolve();
  }
  await Promise.all([pSeed0, pSeed1, ...queuedPromises]);

  assert.equal(peakActive, 2, 'maxConcurrency must never be exceeded');
  // Skip first 2 seed reads; verify remaining 160 are strictly CRITICAL(0..39), HIGH(0..39), NORMAL(0..39), PREFETCH(0..39).
  const ordered = dispatchOrder.slice(2);
  assert.equal(ordered.length, 160);
  for (let i = 0; i < 40; i += 1) {
    assert.deepEqual(ordered[i], { p: 'crit.rpf', offset: i });
    assert.deepEqual(ordered[40 + i], { p: 'high.rpf', offset: i });
    assert.deepEqual(ordered[80 + i], { p: 'norm.rpf', offset: i });
    assert.deepEqual(ordered[120 + i], { p: 'pref.rpf', offset: i });
  }

  // Phase 2: High-volume wave stress (20,000 reads across 4 waves) proving O(1) dequeue & wrap-around.
  const t0 = performance.now();
  const waves = 4;
  const perWave = 5000;
  for (let w = 0; w < waves; w += 1) {
    const batch = new Array(perWave);
    for (let i = 0; i < perWave; i += 1) {
      const prio = i & 3;
      batch[i] = scheduler.scheduleRead(`wave_${w % 2}.rpf`, i * 64, 64, { priority: prio });
    }
    await Promise.all(batch);
  }
  const elapsedMs = performance.now() - t0;
  const stats = scheduler.getStats();
  assert.equal(stats.completed, waves * perWave);
  assert.equal(stats.queued, 0);
  assert.equal(stats.inFlight, 0);
  assert.ok(elapsedMs < 5000, `20,000 scheduled reads should finish quickly (took ${elapsedMs.toFixed(1)}ms)`);

  // Verify destroy() cancels pending and clears internal path cache cleanly.
  assert.equal(scheduler.destroy(), 0);
  assert.equal(scheduler._pathInfoCache.size, 0);
});

test('IoPriorityScheduler: O(1) mid-queue cancellation, dedupe priority promotion/demotion, and clear/destroy', async () => {
  const pendingResolvers = [];
  const dispatched = [];
  const scheduler = new IoPriorityScheduler({
    rangeCache: {
      read(p, offset) {
        dispatched.push(`${p}:${offset}`);
        return new Promise((resolve) => {
          pendingResolvers.push(() => resolve(new Uint8Array([1, 2, 3, 4])));
        });
      },
    },
    maxConcurrency: 1,
    maxPrefetchConcurrency: 1,
    reservedForegroundSlots: 0,
    agingWindowMs: 0,
    dedupeInFlight: true,
  });

  // Occupy the single slot.
  const first = scheduler.scheduleRead('a.rpf', 0, 16, { priority: IO_PRIORITY.NORMAL });

  // Queue 5 NORMAL tasks, cancel the middle one via AbortSignal before dispatch.
  const acMid = new AbortController();
  const q0 = scheduler.scheduleRead('a.rpf', 16, 16, { priority: IO_PRIORITY.NORMAL });
  const q1 = scheduler.scheduleRead('a.rpf', 32, 16, { priority: IO_PRIORITY.NORMAL, signal: acMid.signal });
  const q2 = scheduler.scheduleRead('a.rpf', 48, 16, { priority: IO_PRIORITY.NORMAL });

  // Deduplicate q2 with a CRITICAL caller -> q2 promotes ahead of q0; then abort CRITICAL caller -> demotes back behind q0!
  const acCrit = new AbortController();
  const q2Crit = scheduler.scheduleRead('a.rpf', 48, 16, {
    priority: IO_PRIORITY.CRITICAL,
    signal: acCrit.signal,
  });
  assert.equal(scheduler._queues[IO_PRIORITY.CRITICAL].length, 1);
  assert.equal(scheduler._queues[IO_PRIORITY.NORMAL].length, 2);

  acCrit.abort('no longer needed');
  await assert.rejects(q2Crit, (err) => err && err.name === 'AbortError');
  assert.equal(scheduler._queues[IO_PRIORITY.CRITICAL].length, 0);
  assert.equal(scheduler._queues[IO_PRIORITY.NORMAL].length, 3);

  acMid.abort('cancel middle');
  await assert.rejects(q1, (err) => err && err.name === 'AbortError');
  assert.equal(scheduler._queues[IO_PRIORITY.NORMAL].length, 2);

  // Release all remaining tasks (including the last dispatched task).
  while (scheduler.getStats().inFlight > 0 || scheduler.getStats().queued > 0) {
    while (pendingResolvers.length > 0) {
      pendingResolvers.shift()();
    }
    await new Promise((r) => setImmediate(r));
  }
  await Promise.all([first, q0, q2]);
  assert.deepEqual(dispatched, ['a.rpf:0', 'a.rpf:16', 'a.rpf:48']);

  // Queue tasks and destroy() to verify clean cancellation.
  const blockP = scheduler.scheduleRead('b.rpf', 0, 16, { priority: IO_PRIORITY.NORMAL });
  const queuedDestroyP = scheduler.scheduleRead('b.rpf', 16, 16, { priority: IO_PRIORITY.HIGH });
  const cancelledCount = scheduler.destroy();
  assert.equal(cancelledCount, 1);
  await assert.rejects(queuedDestroyP, (err) => err && err.name === 'AbortError');
  pendingResolvers.shift()();
  await blockP;
});

test('ImmutableHttpfsCache (io_range_cache.js): LRU/SLRU byte-cap eviction, partial-overlap parity, copy safety, MRU fast path, and destroy()', async () => {
  const slabSize = 4096;
  const fileA = makeDeterministicBytes(slabSize * 6 + 333, 101);
  const fileB = makeDeterministicBytes(slabSize * 4 + 123, 202);
  const urlA = '/game/alpha.rpf';
  const urlB = '/game/beta.rpf';

  const mock = createMockRangeFetch(
    new Map([
      [urlA, fileA],
      [urlB, fileB],
    ]),
  );

  const cache = new ImmutableHttpfsCache({
    fetchImpl: mock.fetchImpl,
    slabSize,
    slabMaxBytes: slabSize * 3, // strict 12 KiB cap (3 slabs max)
    prefetchAheadSlabs: 0,
    maxConcurrentSlabFetches: 2,
  });

  // 1. Read overlapping & cross-slab ranges and verify 100% byte-exact parity + EOF clamping.
  const span1 = await cache.read(urlA, 2000, 5000); // spans slab 0 and slab 1
  assert.deepEqual(span1, fileA.subarray(2000, 7000));

  // Mutating returned buffer from read() MUST NOT corrupt cached slab.
  span1.fill(0xaa);
  const span1Again = await cache.read(urlA, 2000, 5000);
  assert.deepEqual(span1Again, fileA.subarray(2000, 7000));

  // Zero-copy view via tryReadSync(..., { copy: false }) shares backing ArrayBuffer.
  const view0 = cache.tryReadSync(urlA, 128, 256, { copy: false });
  assert.ok(view0 instanceof Uint8Array);
  assert.deepEqual(view0, fileA.subarray(128, 384));

  // Instrument _slabs.delete and _fileMeta.delete to verify MRU fast path skips Map churn on repeated hot reads.
  let slabDeletes = 0;
  let metaDeletes = 0;
  const origSlabDelete = cache._slabs.delete.bind(cache._slabs);
  const origMetaDelete = cache._fileMeta.delete.bind(cache._fileMeta);
  cache._slabs.delete = (k) => {
    slabDeletes += 1;
    return origSlabDelete(k);
  };
  cache._fileMeta.delete = (k) => {
    metaDeletes += 1;
    return origMetaDelete(k);
  };

  const dst = new Uint8Array(512);
  for (let i = 0; i < 200; i += 1) {
    const off = (i * 13) % (slabSize - 512);
    const n = cache.tryReadIntoSync(urlA, off, 512, dst, 0);
    assert.equal(n, 512);
    assert.deepEqual(dst, fileA.subarray(off, off + 512));
  }
  cache._slabs.delete = origSlabDelete;
  cache._fileMeta.delete = origMetaDelete;

  assert.ok(slabDeletes <= 1, `Expected <= 1 slab Map.delete across 200 MRU hits, got ${slabDeletes}`);
  assert.ok(metaDeletes <= 1, `Expected <= 1 meta Map.delete across 200 MRU hits, got ${metaDeletes}`);

  // 2. Evict beyond slabMaxBytes and verify strict byte cap & secondary index bounds.
  const tailA = await cache.read(urlA, slabSize * 5 + 100, 5000); // spans slab 5 + EOF tail slab 6
  assert.deepEqual(tailA, fileA.subarray(slabSize * 5 + 100));
  const bSpan = await cache.read(urlB, 500, slabSize * 2 + 500);
  assert.deepEqual(bSpan, fileB.subarray(500, 500 + slabSize * 2 + 500));

  const stats = cache.getStats();
  assert.ok(stats.slabBytesCached <= slabSize * 3, `slabBytesCached (${stats.slabBytesCached}) exceeded cap`);
  assert.ok(stats.slabEvictions > 0, 'Expected slab evictions under tight cap');

  let indexedSlabKeys = 0;
  for (const m of cache._urlSlabKeys.values()) {
    indexedSlabKeys += m.size;
  }
  assert.equal(
    indexedSlabKeys,
    cache._slabs.size,
    '_urlSlabKeys secondary index must remain strictly synchronized with _slabs',
  );

  // 3. Test reset() and destroy() cleanliness.
  cache.reset();
  assert.equal(cache.getStats().slabEntries, 0);
  assert.equal(cache.getStats().slabBytesCached, 0);
  assert.equal(cache.getStats().slabCacheHits, 0);
  assert.equal(cache._urlSlabKeys.size, 0);

  // Verify destroy() resolves queued slab waiters without hanging.
  cache._activeSlabFetches = cache.maxConcurrentSlabFetches;
  const waiterPromise = cache._acquireSlabSlot(true, { url: urlA, key: 'k' });
  cache.destroy();
  const acquiredAfterDestroy = await waiterPromise;
  assert.equal(acquiredAfterDestroy, false);
  assert.equal(cache._demandWaitQueue.length, 0);
  assert.equal(cache._prefetchWaitQueue.length, 0);
});

test('RangeCache (range_cache.js): LRU byte cap, partial-overlap parity, sequential tracker parity, and destroy()', async () => {
  const chunkSize = 1024;
  const fileBytes = makeDeterministicBytes(chunkSize * 10 + 217, 303);
  const url = '/data/world/chunked.rpf';
  const mock = createMockRangeFetch(new Map([[url, fileBytes]]));

  const cache = new RangeCache({
    dataBase: '/data/',
    chunkSize,
    maxBytes: chunkSize * 4, // strict 4 KiB cap
    enableReadAhead: false,
    fetchImpl: mock.fetchImpl,
  });

  // Read across partial-overlap boundaries and compare byte-for-byte.
  const ranges = [
    [0, 512],
    [256, 1500],
    [1756, 1024],
    [chunkSize * 9 + 500, 1000], // crosses into EOF tail
    [chunkSize * 3 + 10, 200],
    [chunkSize * 5 + 10, 2500],
  ];
  for (const [off, len] of ranges) {
    const expected = fileBytes.subarray(off, Math.min(fileBytes.byteLength, off + len));
    const got = await cache.read('world/chunked.rpf', off, len);
    assert.deepEqual(got, expected, `read(${off}, ${len}) mismatch`);
    // Mutating returned read() buffer must not corrupt cache.
    got.fill(0x55);
    const dst = new Uint8Array(len);
    const written = await cache.readInto('world/chunked.rpf', off, len, dst, 0);
    assert.equal(written, expected.byteLength);
    assert.deepEqual(dst.subarray(0, written), expected);
    assert.ok(cache.getStats().bytesCached <= chunkSize * 4, 'bytesCached must stay within maxBytes');
  }

  // Verify in-place sequential tracker matches pure detectSequentialRead() step-for-step!
  const seqCache = new RangeCache({
    dataBase: '/data/',
    chunkSize,
    maxBytes: chunkSize * 16,
    enableReadAhead: true,
    minReadaheadBytes: chunkSize,
    maxReadaheadBytes: chunkSize * 4,
    sequentialStreakThreshold: 2,
    fetchImpl: mock.fetchImpl,
  });
  const seqSteps = [
    [0, 512],
    [512, 512],
    [1024, 512],
    [1536, 512],
    [2048, 512],
    [8192, 512], // random seek
    [8704, 512],
    [9216, 512],
  ];
  let refState = null;
  for (const [off, len] of seqSteps) {
    await seqCache.read('world/chunked.rpf', off, len);
    const ref = detectSequentialRead(refState, off, len, {
      chunkSize,
      maxGapBytes: seqCache.sequentialMaxGapBytes,
      minReadaheadBytes: seqCache.minReadaheadBytes,
      maxReadaheadBytes: seqCache.maxReadaheadBytes,
      streakThreshold: seqCache.sequentialStreakThreshold,
    });
    refState = ref.nextState;
    assert.deepEqual(seqCache.getSequentialState('world/chunked.rpf'), refState);
  }
  await seqCache.flushPrefetches();

  // Verify reset() and destroy() clear all state cleanly.
  seqCache.reset();
  assert.equal(seqCache.getStats().entries, 0);
  assert.equal(seqCache.getStats().hits, 0);

  seqCache.destroy();
  assert.equal(seqCache._relPathCache.size, 0);
  assert.equal(seqCache._normalizedPathCache.size, 0);
  assert.equal(seqCache._opfsPathTokenCache.size, 0);
  assert.equal(seqCache._fileSizes.size, 0);
  assert.equal(seqCache.opfsDir, null);
});

test('IoOpfsStore (io_opfs_store.js): bounded handle/key caching, O(1) fp refcounts, and close()/destroy() teardown', async () => {
  const opfsDir = createMockOpfsDir();
  const unitLen = 4096;
  const slab0 = makeDeterministicBytes(unitLen, 401);
  const slab1 = makeDeterministicBytes(unitLen, 402);
  const url = '/game/shaders.rpf';
  const fp = buildFileFingerprint(unitLen * 4, '"v1-etag"');

  const store = new IoOpfsStore({
    opfsDir,
    getFileFingerprint: () => fp,
    getFileSize: () => unitLen * 4,
    defaultUnitBytes: unitLen,
  });

  await store.warmIndex();
  assert.equal(opfsDir.stats.keysCalls, 1);

  assert.equal(store.maybeWriteThrough(url, 0, unitLen, slab0), true);
  assert.equal(store.maybeWriteThrough(url, unitLen, unitLen, slab1), true);
  await store.flushWrites();

  assert.equal(opfsDir.stats.getFileHandleWrite, 2);
  assert.equal(opfsDir.stats.getFileHandleRead, 0);

  // Repeated warm reads MUST reuse cached FileSystemFileHandle with 0 extra getFileHandle(create:false) calls!
  const hit0a = await store.tryRead(url, 0, unitLen, unitLen * 4);
  const hit0b = await store.tryRead(url, 0, unitLen, unitLen * 4);
  const hit1a = await store.tryRead(url, unitLen, unitLen, unitLen * 4);
  assert.deepEqual(hit0a, slab0);
  assert.deepEqual(hit0b, slab0);
  assert.deepEqual(hit1a, slab1);
  assert.equal(
    opfsDir.stats.getFileHandleRead,
    0,
    'Cached handles from writeDirOnce must serve warm reads without extra getFileHandle(create:false) calls',
  );

  // Verify O(1) ref-counted fingerprint tracking across deletions.
  const pathToken = opfsL2PathToken('game/shaders.rpf');
  assert.equal(store._opfsDirPathFingerprints.get(pathToken).has(fp), true);
  assert.equal(store._opfsDirPathFpCounts.get(pathToken).get(fp), 2);

  const fileName0 = opfsL2RangeFileName('game/shaders.rpf', 0, unitLen, fp);
  const fileName1 = opfsL2RangeFileName('game/shaders.rpf', unitLen, unitLen, fp);
  await store.deleteDirEntry(opfsDir, fileName0);
  assert.equal(store._opfsDirPathFingerprints.get(pathToken).has(fp), true);
  assert.equal(store._opfsDirPathFpCounts.get(pathToken).get(fp), 1);

  await store.deleteDirEntry(opfsDir, fileName1);
  assert.equal(store._opfsDirPathFingerprints.has(pathToken), false);
  assert.equal(store._opfsDirPathFpCounts.has(pathToken), false);

  // After external deletion of a cached handle, tryRead must cleanly evict & return null without throwing.
  assert.equal(store.maybeWriteThrough(url, 0, unitLen, slab0), true);
  await store.flushWrites();
  opfsDir.files.delete(fileName0);
  const afterExternalDelete = await store.tryRead(url, 0, unitLen, unitLen * 4);
  assert.equal(afterExternalDelete, null);

  // Verify close() and destroy() clear all caches, handles, and backend refs.
  store.close();
  assert.equal(store._normPathCache.size, 0);
  assert.equal(store._pathTokenCache.size, 0);
  assert.equal(store._fileHandleCache.size, 0);
  assert.equal(store.pendingWriteCount, 0);

  store.destroy();
  assert.equal(store.opfsDir, null);
  assert.equal(store.opfsCache, null);
  assert.equal(store.opfsL2, null);
});

test('RpfArchiveVfs & RpfVfsMountTable (rpf9_vfs.js): large synthetic TOC parsing (6,000+ entries), direct LE parsing, incremental JOAAT & UTF-8 parity', async () => {
  const files = [];
  const expectedPayloads = new Map();

  // Build 6,000+ entries across nested directories, mixed case, and UTF-8 names.
  for (let d = 0; d < 20; d += 1) {
    for (let f = 0; f < 300; f += 1) {
      const p = `x64/Levels/Sector_${d}/SubDir_${f % 5}/Asset_${d}_${f}.ydr`;
      const payload = new Uint8Array([d & 0xff, f & 0xff, (f >> 8) & 0xff, 0x5a]);
      files.push({ path: p, data: payload });
      if (f % 100 === 0) {
        expectedPayloads.set(p, payload);
      }
    }
  }
  // Include UTF-8 non-ASCII entry to verify fallback exactness alongside fast ASCII path.
  const utf8Path = 'x64/Locales/Español/menú_título.txt';
  const utf8Payload = new TextEncoder().encode('¡Hola Vice City!');
  files.push({ path: utf8Path, data: utf8Payload });
  expectedPayloads.set(utf8Path, utf8Payload);

  const archiveBytes = buildSyntheticRpf9Buffer(files, {
    magic: '9FPR',
    sectorAlign: true,
  });

  // Verify direct LE parseRpfHeader & parseTocEntry parity.
  const header = parseRpfHeader(archiveBytes.subarray(0, RPF9_HEADER_SIZE), archiveBytes.byteLength);
  assert.equal(header.magic, 'RPF9');
  assert.equal(header.version, 9);
  assert.ok(header.entryCount > 6000);
  const tocSlice = archiveBytes.subarray(header.tocOffset, header.tocOffset + header.tocBytes);
  const namesSlice = archiveBytes.subarray(header.namesOffset, header.namesOffset + header.namesSize);
  const rootEntry = parseTocEntry(tocSlice, 0, namesSlice, 0);
  assert.equal(rootEntry.kind, 'directory');

  const rangeReader = async (offset, length) => archiveBytes.subarray(offset, offset + length);
  const tocCache = new RpfTocCache({ capacity: 4 });

  const t0 = performance.now();
  const vfs = await RpfArchiveVfs.open(rangeReader, archiveBytes.byteLength, {
    archivePath: 'x64/levels.rpf',
    tocCache,
  });
  const openMs = performance.now() - t0;
  assert.ok(openMs < 2000, `Opening & indexing 6,000+ RPF9 entries took ${openMs.toFixed(1)}ms`);

  // Verify incremental JOAAT hash matches joaatHash(node.key) for EVERY single indexed node!
  for (const [key, node] of vfs._nodesByKey.entries()) {
    assert.equal(
      node.pathHash,
      joaatHash(key),
      `Incremental JOAAT hash mismatch for key "${key}"`,
    );
  }

  // Verify exact payload reads & fast stat/hash lookups (canonical, mixed-case, backslash, UTF-8).
  const scratchStat = {};
  for (const [p, expected] of expectedPayloads.entries()) {
    const h = joaatHash(p);
    const fastByHash = vfs.resolveByHashFast(h);
    assert.ok(fastByHash, `resolveByHashFast failed for ${p}`);
    assert.equal(fastByHash.key, p.toLowerCase());

    const st = vfs.statEntryFast(p.replace(/\//g, '\\'), scratchStat);
    assert.ok(st && st.isFile);
    assert.equal(st.size, expected.byteLength);

    const bytes = await vfs.readFileRange(p, 0, expected.byteLength);
    assert.deepEqual(bytes, expected);
  }

  // Verify RpfVfsMountTable prefixed mount incremental JOAAT hash parity and destroy().
  const mountTable = new RpfVfsMountTable({ tocCache });
  mountTable.mount('update/patch_01', vfs);
  for (const [p, expected] of expectedPayloads.entries()) {
    const mountedPath = `update/patch_01/${p}`;
    const mountedHash = joaatHash(mountedPath);
    const resolved = mountTable.resolveByHashFast(mountedHash);
    assert.ok(resolved, `MountTable hash lookup failed for ${mountedPath}`);
    assert.equal(resolved.archivePath, p);
    const got = await mountTable.readFileRange(mountedPath, 0, expected.byteLength);
    assert.deepEqual(got, expected);
  }

  mountTable.destroy();
  assert.equal(mountTable.getStats().mountedArchives, 0);
  assert.equal(tocCache.getStats().size, 0);

  vfs.destroy();
  assert.equal(vfs.getStats().resolvedPathCacheSize, 0);
});
