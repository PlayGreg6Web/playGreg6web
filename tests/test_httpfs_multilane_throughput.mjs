import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');

const mailboxMod = require('../web/workers/httpfs_mailbox.js');
const ioWorkerMod = require('../web/workers/io_worker.js');
const ioSchedulerMod = require('../web/workers/io_scheduler.js');
const ioRangeCacheMod = require('../web/workers/io_range_cache.js');
const rangeCacheMod = require('../web/workers/range_cache.js');

const {
  HTTPFS_HEADER_BYTES,
  HTTPFS_PAYLOAD_BYTES,
  HTTPFS_MAX_PAYLOAD_BYTES,
  HTTPFS_MAILBOX_BYTES,
  HttpfsStatus,
  HttpfsOp,
  HttpfsOffsets,
  initHttpfsMailbox,
  createHttpfsMailboxBuffer,
  createHttpfsMailboxPool,
  HttpfsLruChunkCache,
  HttpfsMailboxClient,
  HttpfsMailboxPoolHost,
} = mailboxMod;
const { IoWorkerController } = ioWorkerMod;
const { IO_PRIORITY, IoPriorityScheduler } = ioSchedulerMod;
const { ImmutableHttpfsCache } = ioRangeCacheMod;
const { RangeCache } = rangeCacheMod;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makePatternBytes(size, seed = 17) {
  const out = new Uint8Array(size);
  for (let i = 0; i < size; i += 1) {
    out[i] = ((i * 73) ^ ((i >>> 8) * 31) ^ seed) & 0xff;
  }
  return out;
}

function createGatedRangeFetch(fileMap, options = {}) {
  const gates = options.gates || new Map();
  const maxServeBytes = options.maxServeBytes || 0;
  let activeFetches = 0;
  let peakInFlight = 0;
  const requests = [];
  const listeners = [];

  function notify() {
    for (let i = listeners.length - 1; i >= 0; i -= 1) {
      if (listeners[i].predicate()) {
        const l = listeners.splice(i, 1)[0];
        l.resolve();
      }
    }
  }

  function waitForInFlight(target, timeoutMs = 4000) {
    if (activeFetches >= target) {
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(
          new Error(
            `Timed out waiting for ${target} concurrent fetches (active=${activeFetches}, peak=${peakInFlight})`,
          ),
        );
      }, timeoutMs);
      listeners.push({
        predicate: () => activeFetches >= target,
        resolve: () => {
          clearTimeout(timer);
          resolve();
        },
      });
    });
  }

  function waitForRequestCount(target, timeoutMs = 4000) {
    if (requests.length >= target) {
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(new Error(`Timed out waiting for ${target} requests (got=${requests.length})`));
      }, timeoutMs);
      listeners.push({
        predicate: () => requests.length >= target,
        resolve: () => {
          clearTimeout(timer);
          resolve();
        },
      });
    });
  }

  async function fetchImpl(url, init = {}) {
    const urlStr = String(url);
    const method = (init.method || 'GET').toUpperCase();
    const headers = init.headers || {};
    const rangeHeader = headers.Range || headers.range || null;

    if (urlStr.endsWith('data-manifest.json') || urlStr.endsWith('bootset.json')) {
      return {
        ok: false,
        status: 404,
        headers: { get: () => null },
        async json() {
          return null;
        },
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    const bytes = fileMap.get(urlStr);
    if (!bytes) {
      return {
        ok: false,
        status: 404,
        headers: { get: () => null },
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    if (method === 'HEAD') {
      return {
        ok: true,
        status: 200,
        headers: {
          get: (k) => (k.toLowerCase() === 'content-length' ? String(bytes.byteLength) : null),
        },
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    const reqEntry = { url: urlStr, range: rangeHeader, method };
    requests.push(reqEntry);
    activeFetches += 1;
    if (activeFetches > peakInFlight) {
      peakInFlight = activeFetches;
    }
    notify();

    try {
      const gate = gates.get(urlStr) || (rangeHeader ? gates.get(`${urlStr}|${rangeHeader}`) : null);
      if (gate && gate.promise) {
        await gate.promise;
      }

      let start = 0;
      let end = bytes.byteLength - 1;
      let status = 200;
      if (rangeHeader) {
        const match = /^bytes=(\d+)-(\d*)$/.exec(String(rangeHeader));
        if (match) {
          start = Number(match[1]);
          end = match[2] ? Math.min(Number(match[2]), bytes.byteLength - 1) : bytes.byteLength - 1;
          status = 206;
        }
      }
      if (start >= bytes.byteLength) {
        return {
          ok: false,
          status: 416,
          headers: {
            get: (k) =>
              k.toLowerCase() === 'content-range' ? `bytes */${bytes.byteLength}` : null,
          },
          async arrayBuffer() {
            return new ArrayBuffer(0);
          },
        };
      }
      if (maxServeBytes > 0 && end - start + 1 > maxServeBytes) {
        end = start + maxServeBytes - 1;
      }
      const slice = bytes.slice(start, end + 1);
      return {
        ok: true,
        status,
        headers: {
          get: (k) => {
            const lower = k.toLowerCase();
            if (lower === 'content-range' && status === 206) {
              return `bytes ${start}-${end}/${bytes.byteLength}`;
            }
            if (lower === 'content-length') {
              return String(slice.byteLength);
            }
            return null;
          },
        },
        async arrayBuffer() {
          return slice.buffer;
        },
      };
    } finally {
      activeFetches -= 1;
    }
  }

  return {
    fetchImpl,
    requests,
    waitForInFlight,
    waitForRequestCount,
    get peakInFlight() {
      return peakInFlight;
    },
    get activeFetches() {
      return activeFetches;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Multi-MiB SAB lane capacity & single-roundtrip large reads
// ---------------------------------------------------------------------------

test('HTTPFS mailbox supports multi-MiB lane payload capacity up to 16 MiB without 64 KiB clamping', async () => {
  assert.equal(HTTPFS_HEADER_BYTES, 40);
  assert.equal(HTTPFS_PAYLOAD_BYTES, 1024 * 1024);
  assert.equal(HTTPFS_MAX_PAYLOAD_BYTES, 16 * 1024 * 1024);
  assert.equal(HTTPFS_MAILBOX_BYTES, 40 + 1024 * 1024);

  // Default allocation uses 1 MiB per lane (~8.03 MiB across 8 lanes).
  const defaultSab = createHttpfsMailboxBuffer();
  assert.equal(defaultSab.byteLength, 40 + 1024 * 1024);
  assert.equal(new HttpfsMailboxClient(defaultSab).payloadCapacity, 1024 * 1024);

  // Smaller custom buffer capacities (e.g. 4 KiB / 64 KiB) continue to work dynamically.
  const custom64kSab = createHttpfsMailboxBuffer(64 * 1024);
  assert.equal(custom64kSab.byteLength, HTTPFS_HEADER_BYTES + 64 * 1024);
  assert.equal(new HttpfsMailboxClient(custom64kSab).payloadCapacity, 64 * 1024);
  const custom4kSab = createHttpfsMailboxBuffer(4096);
  assert.equal(custom4kSab.byteLength, HTTPFS_HEADER_BYTES + 4096);
  assert.equal(new HttpfsMailboxClient(custom4kSab).payloadCapacity, 4096);

  // 2 MiB lane buffer honors full 2 MiB payload capacity.
  const twoMiB = 2 * 1024 * 1024;
  const largeSab = createHttpfsMailboxBuffer(twoMiB);
  assert.equal(largeSab.byteLength, HTTPFS_HEADER_BYTES + twoMiB);
  const largeClient = new HttpfsMailboxClient(largeSab);
  assert.equal(largeClient.payloadCapacity, twoMiB);

  // Raw SAB larger than 64 KiB initialized with initHttpfsMailbox preserves full capacity.
  const rawFourMiB = new SharedArrayBuffer(HTTPFS_HEADER_BYTES + 4 * 1024 * 1024);
  initHttpfsMailbox(rawFourMiB);
  assert.equal(new HttpfsMailboxClient(rawFourMiB).payloadCapacity, 4 * 1024 * 1024);

  // Over-cap requests clamp safely at HTTPFS_MAX_PAYLOAD_BYTES (16 MiB).
  const clampedSab = createHttpfsMailboxBuffer(32 * 1024 * 1024);
  assert.equal(clampedSab.byteLength, HTTPFS_HEADER_BYTES + HTTPFS_MAX_PAYLOAD_BYTES);
  assert.equal(new HttpfsMailboxClient(clampedSab).payloadCapacity, HTTPFS_MAX_PAYLOAD_BYTES);

  // End-to-end 2 MiB read through IoWorkerController in STRICTLY 1 mailbox roundtrip and 1 HTTP fetch!
  const fileBytes = makePatternBytes(twoMiB + 4096, 0x5a);
  const mock = createGatedRangeFetch(new Map([['/game/big_stream.rpf', fileBytes]]));
  const controller = new IoWorkerController({
    dataBase: '/data/',
    gameBase: '/game/',
    fetchImpl: mock.fetchImpl,
    slabSize: twoMiB,
    slabMaxBytes: 16 * 1024 * 1024,
    prefetchAheadSlabs: 0,
    opfsL2Enabled: false,
  });

  await controller.init({
    dataBase: '/data/',
    gameBase: '/game/',
    fetchImpl: mock.fetchImpl,
    manifest: { files: [] },
    bootset: [],
    opfsL2Enabled: false,
  });

  const poolSabs = createHttpfsMailboxPool(4, twoMiB);
  assert.equal(poolSabs.length, 4);
  for (const sab of poolSabs) {
    assert.equal(sab.byteLength, HTTPFS_HEADER_BYTES + twoMiB);
  }
  await controller.attachMailbox(poolSabs, { probeOnOpen: false });

  try {
    const client = new HttpfsMailboxClient(poolSabs[0]);
    const handle = await client.openAsync('game/big_stream.rpf');
    assert.ok(handle >= 0);

    const reqsBeforeRead = controller.mailboxHost.getStats().totalRequests;
    const dst = new Uint8Array(twoMiB);
    const n = await client.readAsync(handle, 0, dst, twoMiB);
    assert.equal(n, twoMiB);
    assert.deepEqual(dst, fileBytes.subarray(0, twoMiB));

    const statsAfter = controller.mailboxHost.getStats();
    assert.equal(
      statsAfter.totalRequests - reqsBeforeRead,
      1,
      '2 MiB read on 2 MiB lane must complete in strictly 1 SAB roundtrip (no 64 KiB sub-chunking)',
    );
    assert.equal(mock.requests.length, 1, '2 MiB slab read must issue strictly 1 HTTP Range fetch');

    // Warm L1 sync hit on full 2 MiB lane payload (0 extra HTTP requests).
    const dst2 = new Uint8Array(twoMiB);
    const n2 = await client.readAsync(handle, 0, dst2, twoMiB);
    assert.equal(n2, twoMiB);
    assert.deepEqual(dst2, fileBytes.subarray(0, twoMiB));
    assert.equal(mock.requests.length, 1);

    // Past-EOF partial tail read clamps cleanly.
    const tailDst = new Uint8Array(16384);
    const tailN = await client.readAsync(handle, twoMiB, tailDst, 16384);
    assert.equal(tailN, 4096);
    assert.deepEqual(tailDst.subarray(0, 4096), fileBytes.subarray(twoMiB));

    assert.equal(await client.closeAsync(handle), true);
  } finally {
    await controller.detachMailbox();
  }
});

// ---------------------------------------------------------------------------
// 2. True 8-lane concurrent HTTP Range streaming (Immutable + RangeCache)
// ---------------------------------------------------------------------------

test('8-lane IoWorkerController executes all 8 immutable HTTP Range reads concurrently without serializing', async () => {
  const laneCount = 8;
  const payloadCap = 256 * 1024; // 256 KiB per lane
  const fileMap = new Map();
  const gates = new Map();
  for (let i = 0; i < laneCount; i += 1) {
    const url = `/game/stream_${i}.rpf`;
    fileMap.set(url, makePatternBytes(payloadCap, 10 + i));
    gates.set(url, createDeferred());
  }

  const mock = createGatedRangeFetch(fileMap, { gates });
  const controller = new IoWorkerController({
    dataBase: '/data/',
    gameBase: '/game/',
    fetchImpl: mock.fetchImpl,
    slabSize: payloadCap,
    slabMaxBytes: 16 * 1024 * 1024,
    prefetchAheadSlabs: 0,
    maxConcurrentSlabFetches: laneCount,
    opfsL2Enabled: false,
  });

  await controller.init({
    dataBase: '/data/',
    gameBase: '/game/',
    fetchImpl: mock.fetchImpl,
    manifest: { files: [] },
    bootset: [],
    opfsL2Enabled: false,
  });

  const sabs = createHttpfsMailboxPool(laneCount, payloadCap);
  await controller.attachMailbox(sabs, { probeOnOpen: false });

  try {
    const clients = sabs.map((sab) => new HttpfsMailboxClient(sab));
    const handles = await Promise.all(
      clients.map((client, i) => client.openAsync(`game/stream_${i}.rpf`)),
    );
    for (const h of handles) {
      assert.ok(h >= 0);
    }

    const outputs = Array.from({ length: laneCount }, () => new Uint8Array(payloadCap));
    const readPromises = clients.map((client, i) =>
      client.readAsync(handles[i], 0, outputs[i], payloadCap),
    );

    // Every single lane (all 8) must reach in-flight HTTP fetch concurrently before any gate opens!
    await mock.waitForInFlight(laneCount, 4000);
    assert.equal(mock.peakInFlight, laneCount, 'All 8 lanes must fetch in parallel');
    assert.equal(controller.mailboxHost.getStats().peakActiveLanes, laneCount);

    // Release gates in reverse order to prove zero head-of-line blocking across lanes.
    for (let i = laneCount - 1; i >= 0; i -= 1) {
      gates.get(`/game/stream_${i}.rpf`).resolve();
    }

    const counts = await Promise.all(readPromises);
    for (let i = 0; i < laneCount; i += 1) {
      assert.equal(counts[i], payloadCap);
      assert.deepEqual(outputs[i], fileMap.get(`/game/stream_${i}.rpf`));
    }

    const stats = controller.mailboxHost.getStats();
    assert.equal(stats.slotCount, laneCount);
    assert.equal(stats.activeLanes, 0);
    for (let i = 0; i < laneCount; i += 1) {
      assert.ok(stats.requestsByLane[i] >= 2, `lane ${i} should have served open+read`);
    }
  } finally {
    await controller.detachMailbox();
  }
});

test('8-lane IoWorkerController scales default RangeCache concurrency to 8 and supports parallel RangeCache reads', async () => {
  const laneCount = 8;
  const chunkBytes = 128 * 1024;
  const fileMap = new Map();
  const gates = new Map();
  for (let i = 0; i < laneCount; i += 1) {
    const url = `/data/asset_${i}.bin`;
    fileMap.set(url, makePatternBytes(chunkBytes, 40 + i));
    gates.set(url, createDeferred());
  }

  const mock = createGatedRangeFetch(fileMap, { gates });
  const controller = new IoWorkerController({
    dataBase: '/data/',
    fetchImpl: mock.fetchImpl,
    chunkSize: chunkBytes,
    immutableCacheEnabled: false,
    opfsL2Enabled: false,
  });

  await controller.init({
    dataBase: '/data/',
    fetchImpl: mock.fetchImpl,
    manifest: {
      files: Array.from({ length: laneCount }, (_, i) => ({
        path: `asset_${i}.bin`,
        size: chunkBytes,
      })),
    },
    bootset: [],
    opfsL2Enabled: false,
  });

  const sabs = createHttpfsMailboxPool(laneCount, chunkBytes);
  await controller.attachMailbox(sabs, { probeOnOpen: false });

  try {
    // Default scheduler concurrency scales up to match 8 attached lanes (not capped at 6).
    assert.equal(controller.scheduler.maxConcurrency, 8);

    const clients = sabs.map((sab) => new HttpfsMailboxClient(sab));
    const handles = await Promise.all(
      clients.map((client, i) => client.openAsync(`asset_${i}.bin`)),
    );

    const outputs = Array.from({ length: laneCount }, () => new Uint8Array(chunkBytes));
    const readPromises = clients.map((client, i) =>
      client.readAsync(handles[i], 0, outputs[i], chunkBytes),
    );

    await mock.waitForInFlight(laneCount, 4000);
    assert.equal(mock.peakInFlight, laneCount);

    for (let i = 0; i < laneCount; i += 1) {
      gates.get(`/data/asset_${i}.bin`).resolve();
    }

    const counts = await Promise.all(readPromises);
    for (let i = 0; i < laneCount; i += 1) {
      assert.equal(counts[i], chunkBytes);
      assert.deepEqual(outputs[i], fileMap.get(`/data/asset_${i}.bin`));
    }
  } finally {
    await controller.detachMailbox();
  }
});

// ---------------------------------------------------------------------------
// 3. Cross-tier in-flight slab deduplication & RangeCache non-serial coalescing
// ---------------------------------------------------------------------------

test('ImmutableHttpfsCache coalesces chunk-tier reads onto in-flight slabs and promotes queued prefetches', async () => {
  const slabSize = 256 * 1024;
  const chunkSize = 64 * 1024;
  const fileBytes = makePatternBytes(slabSize * 2, 0x77);
  const slabGate = createDeferred();
  const gates = new Map([['/game/adaptive.rpf|bytes=0-262143', slabGate]]);
  const mock = createGatedRangeFetch(new Map([['/game/adaptive.rpf', fileBytes]]), { gates });

  const cache = new ImmutableHttpfsCache({
    fetchImpl: mock.fetchImpl,
    slabSize,
    chunkSize,
    slabMaxBytes: 4 * 1024 * 1024,
    prefetchAheadSlabs: 0,
    opfsL2Enabled: false,
  });
  cache.setFileMetadata('/game/adaptive.rpf', fileBytes.byteLength);

  // Kick off an in-flight slab fetch for slab 0 [0..256 KiB).
  const slabReadDst = new Uint8Array(slabSize);
  const slabPromise = cache.readInto('/game/adaptive.rpf', 0, slabSize, slabReadDst, 0);
  await mock.waitForInFlight(1, 3000);
  assert.equal(mock.requests.length, 1);

  // While slab 0 is still in-flight, invoke _getChunkRange for chunks 1 and 2 inside slab 0.
  // It must coalesce onto the in-flight slab 0 fetch with ZERO duplicate HTTP requests!
  const chunkPromise = cache._getChunkRange('/game/adaptive.rpf', 1, 2);

  slabGate.resolve();
  const [slabWritten, chunks] = await Promise.all([slabPromise, chunkPromise]);
  assert.equal(slabWritten, slabSize);
  assert.deepEqual(slabReadDst, fileBytes.subarray(0, slabSize));
  assert.equal(chunks.length, 2);
  assert.deepEqual(chunks[0], fileBytes.subarray(chunkSize, chunkSize * 2));
  assert.deepEqual(chunks[1], fileBytes.subarray(chunkSize * 2, chunkSize * 3));
  assert.equal(
    mock.requests.length,
    1,
    'Chunk-tier read overlapping an in-flight slab must coalesce into strictly 1 HTTP fetch',
  );
  assert.ok(cache.getStats().inFlightCoalesced >= 2);
});

test('RangeCache._getChunksCoalesced starts missing chunk runs in parallel with already in-flight chunks', async () => {
  const chunkSize = 16 * 1024;
  const fileBytes = makePatternBytes(chunkSize * 4, 0x91);
  const chunk0Gate = createDeferred();
  const restGate = createDeferred();
  const gates = new Map([
    ['/data/multi.bin|bytes=0-16383', chunk0Gate],
    ['/data/multi.bin|bytes=16384-65535', restGate],
  ]);
  const mock = createGatedRangeFetch(new Map([['/data/multi.bin', fileBytes]]), { gates });

  const rc = new RangeCache({
    dataBase: '/data/',
    chunkSize,
    maxBytes: 1024 * 1024,
    coalesceAdjacent: true,
    fetchImpl: mock.fetchImpl,
  });

  // Start chunk 0 and pause it in-flight.
  const dst0 = new Uint8Array(chunkSize);
  const p0 = rc.readInto('multi.bin', 0, chunkSize, dst0, 0);
  await mock.waitForInFlight(1, 3000);

  // Start a 4-chunk read spanning chunks 0..3 while chunk 0 is still blocked!
  // Chunks 1..3 MUST start fetching immediately in parallel (peakInFlight === 2).
  const dstAll = new Uint8Array(chunkSize * 4);
  const pAll = rc.readInto('multi.bin', 0, chunkSize * 4, dstAll, 0);

  await mock.waitForInFlight(2, 3000);
  assert.equal(mock.peakInFlight, 2, 'Missing chunks 1..3 must not serialize behind in-flight chunk 0');

  restGate.resolve();
  chunk0Gate.resolve();

  const [n0, nAll] = await Promise.all([p0, pAll]);
  assert.equal(n0, chunkSize);
  assert.equal(nAll, chunkSize * 4);
  assert.deepEqual(dst0, fileBytes.subarray(0, chunkSize));
  assert.deepEqual(dstAll, fileBytes);
  assert.equal(mock.requests.length, 2);
});

// ---------------------------------------------------------------------------
// 4. IoPriorityScheduler.scheduleReadInto & contended mailbox reads
// ---------------------------------------------------------------------------

test('IoPriorityScheduler.scheduleReadInto writes directly into dst with priority preemption and dedupe', async () => {
  const blockerGate = createDeferred();
  const readIntoCalls = [];
  const readCalls = [];

  const mockCache = {
    async read(p, off, len) {
      readCalls.push({ p, off, len });
      if (p === 'blocker.bin') {
        await blockerGate.promise;
      }
      return makePatternBytes(len, p.charCodeAt(0));
    },
    async readInto(p, off, len, dst, dstOffset = 0) {
      readIntoCalls.push({ p, off, len, dst, dstOffset });
      const data = makePatternBytes(len, p.charCodeAt(0));
      dst.set(data, dstOffset);
      return len;
    },
  };

  const scheduler = new IoPriorityScheduler({
    rangeCache: mockCache,
    maxConcurrency: 1,
    sleep: async () => {},
  });

  // Occupy single slot with blocker.
  const pBlocker = scheduler.scheduleRead('blocker.bin', 0, 128, {
    priority: IO_PRIORITY.PREFETCH,
  });

  // Enqueue a PREFETCH readInto and a CRITICAL readInto; CRITICAL must run first.
  const prefetchDst = new Uint8Array(256);
  const criticalDst = new Uint8Array(256);
  const pPrefetch = scheduler.scheduleReadInto('z_prefetch.bin', 0, 256, prefetchDst, 0, {
    priority: IO_PRIORITY.PREFETCH,
  });
  const pCritical = scheduler.scheduleReadInto('a_critical.bin', 0, 256, criticalDst, 0, {
    priority: IO_PRIORITY.CRITICAL,
  });

  // Dedupe onto active in-flight scheduleRead('blocker.bin', 0, 128).
  const dedupeDst = new Uint8Array(128);
  const pDedupe = scheduler.scheduleReadInto('blocker.bin', 0, 128, dedupeDst, 0, {
    priority: IO_PRIORITY.HIGH,
  });

  blockerGate.resolve();
  const [blockerBytes, critLen, prefLen, dedupeLen] = await Promise.all([
    pBlocker,
    pCritical,
    pPrefetch,
    pDedupe,
  ]);

  assert.equal(critLen, 256);
  assert.equal(prefLen, 256);
  assert.equal(dedupeLen, 128);
  assert.deepEqual(criticalDst, makePatternBytes(256, 'a'.charCodeAt(0)));
  assert.deepEqual(prefetchDst, makePatternBytes(256, 'z'.charCodeAt(0)));
  assert.deepEqual(dedupeDst, blockerBytes);

  // CRITICAL preempted PREFETCH and both used rangeCache.readInto directly with caller dst!
  assert.equal(readIntoCalls.length, 2);
  assert.equal(readIntoCalls[0].p, 'a_critical.bin');
  assert.equal(readIntoCalls[0].dst, criticalDst);
  assert.equal(readIntoCalls[1].p, 'z_prefetch.bin');
  assert.equal(readIntoCalls[1].dst, prefetchDst);
  assert.equal(readCalls.length, 1);
  assert.equal(scheduler.getStats().deduped, 1);

  // Validation & abort error paths.
  await assert.rejects(
    scheduler.scheduleReadInto('ok.bin', 0, 16, null, 0),
    TypeError,
  );
  await assert.rejects(
    scheduler.scheduleReadInto('ok.bin', 0, 16, new Uint8Array(16), 32),
    RangeError,
  );
  const ac = new AbortController();
  ac.abort('cancelled-by-test');
  await assert.rejects(
    scheduler.scheduleReadInto('ok.bin', 0, 16, new Uint8Array(16), 0, { signal: ac.signal }),
    { name: 'AbortError' },
  );
});

// ---------------------------------------------------------------------------
// 5. Direct uncached truncated-206 zero-merge readInto + sync burst sibling fairness
// ---------------------------------------------------------------------------

test('HttpfsLruChunkCache uncached readInto handles truncated 206 directly into dst without intermediate merge', async () => {
  const size = 20 * 1024;
  const fileBytes = makePatternBytes(size, 0x33);
  const mock = createGatedRangeFetch(new Map([['/data/uncached.bin', fileBytes]]), {
    maxServeBytes: 4096,
  });

  const cache = new HttpfsLruChunkCache({
    fetchImpl: mock.fetchImpl,
    cacheMaxBytes: 0,
    readAheadChunks: 0,
  });

  const dst = new Uint8Array(size + 64);
  dst.fill(0xee);
  const written = await cache.readInto('/data/uncached.bin', 0, size, dst, 32);
  assert.equal(written, size);
  assert.deepEqual(dst.subarray(32, 32 + size), fileBytes);
  assert.equal(dst[31], 0xee, 'leading canary must remain untouched');
  assert.equal(dst[32 + size], 0xee, 'trailing canary must remain untouched');
  assert.equal(mock.requests.length, 5);
});

test('sustained sync cache hits on lane 0 do not starve async cold reads on sibling lanes 1..7', async () => {
  const laneCount = 8;
  const cap = 64 * 1024;
  const fileMap = new Map();
  for (let i = 0; i < laneCount; i += 1) {
    fileMap.set(`/game/fair_${i}.rpf`, makePatternBytes(cap, 80 + i));
  }
  const mock = createGatedRangeFetch(fileMap);
  const sabs = createHttpfsMailboxPool(laneCount, cap);
  const poolHost = new HttpfsMailboxPoolHost(sabs, {
    fetchImpl: mock.fetchImpl,
    cacheMaxBytes: 8 * 1024 * 1024,
    chunkSize: cap,
    readAheadChunks: 0,
    probeOnOpen: false,
  });
  poolHost.start();

  try {
    const clients = sabs.map((sab) => new HttpfsMailboxClient(sab));
    const handles = await Promise.all(
      clients.map((c, i) => c.openAsync(`game/fair_${i}.rpf`)),
    );

    // Warm lane 0 so subsequent lane 0 reads are 100% synchronous L1 hits.
    const warmBuf = new Uint8Array(cap);
    assert.equal(await clients[0].readAsync(handles[0], 0, warmBuf, cap), cap);

    // Run 100 back-to-back sync reads on lane 0 while lanes 1..7 issue cold async reads!
    const lane0Loop = (async () => {
      const buf = new Uint8Array(4096);
      for (let iter = 0; iter < 100; iter += 1) {
        const off = (iter * 256) % (cap - 4096);
        const got = await clients[0].readAsync(handles[0], off, buf, 4096);
        assert.equal(got, 4096);
      }
    })();

    const siblingReads = [];
    for (let i = 1; i < laneCount; i += 1) {
      const dst = new Uint8Array(cap);
      siblingReads.push(
        clients[i].readAsync(handles[i], 0, dst, cap).then((n) => {
          assert.equal(n, cap);
          assert.deepEqual(dst, fileMap.get(`/game/fair_${i}.rpf`));
        }),
      );
    }

    await Promise.all([lane0Loop, ...siblingReads]);
    const stats = poolHost.getStats();
    assert.ok(stats.syncFastPathHits >= 100);
    assert.equal(stats.activeLanes, 0);
  } finally {
    await poolHost.destroy();
  }
});

// ---------------------------------------------------------------------------
// 6. Error/bounds handling + HTTPFS_OP_WRITE in-flight guard + Worker UMD check
// ---------------------------------------------------------------------------

test('HTTPFS_OP_WRITE sets _inFlight cleanly so pollOnce() never double-dispatches and errors propagate', async () => {
  const dumpGate = createDeferred();
  let postCount = 0;
  const fetchImpl = async (url, init = {}) => {
    if (String(url).startsWith('/__pg6_dump/')) {
      postCount += 1;
      await dumpGate.promise;
      return { ok: true, status: 200, headers: { get: () => null }, async arrayBuffer() { return new ArrayBuffer(0); } };
    }
    return { ok: false, status: 404, headers: { get: () => null }, async arrayBuffer() { return new ArrayBuffer(0); } };
  };

  const controller = new IoWorkerController({
    dataBase: '/data/',
    allowDumpWrites: true,
    dumpEndpoint: '/__pg6_dump/',
    fetchImpl,
    opfsL2Enabled: false,
  });
  await controller.init({
    dataBase: '/data/',
    allowDumpWrites: true,
    dumpEndpoint: '/__pg6_dump/',
    fetchImpl,
    manifest: { files: [] },
    bootset: [],
    opfsL2Enabled: false,
  });

  const sabs = createHttpfsMailboxPool(2, 4096);
  const { IoWorkerMailboxHost, hostOptions } = controller._createMailboxHostBinding(mailboxMod, {
    probeOnOpen: false,
  });
  const poolHost = new HttpfsMailboxPoolHost(sabs, {
    ...hostOptions,
    _slotHostCtor: IoWorkerMailboxHost,
  });

  try {
    const handle = await controller.openWriteHandle('/pg6_dump/test.bin');
    assert.ok(handle >= 0);

    const statusView = new Int32Array(sabs[0], 0, 1);
    const headerView = new DataView(sabs[0], 0, HTTPFS_HEADER_BYTES);
    const payloadView = new Uint8Array(sabs[0], HTTPFS_HEADER_BYTES, 4096);
    payloadView.set([1, 2, 3, 4], 0);
    headerView.setUint32(HttpfsOffsets.OP, 4, true); // HTTPFS_OP_WRITE
    headerView.setInt32(HttpfsOffsets.HANDLE, handle, true);
    headerView.setBigUint64(HttpfsOffsets.OFFSET, 0n, true);
    headerView.setBigUint64(HttpfsOffsets.LENGTH, 4n, true);
    headerView.setBigInt64(HttpfsOffsets.RESULT, -1n, true);
    Atomics.store(statusView, 0, HttpfsStatus.RequestReady);

    // First pollOnce dispatches the async write; second pollOnce while in-flight MUST skip it!
    assert.equal(poolHost.pollOnce(), 1);
    assert.equal(poolHost.pollOnce(), 0);
    await Promise.resolve();
    await Promise.resolve();
    assert.equal(poolHost.pollOnce(), 0);
    assert.equal(postCount, 1);
    assert.equal(poolHost.getStats().activeLanes, 1);

    dumpGate.resolve();
    await poolHost._slots[0]._inFlightPromise;
    assert.equal(Atomics.load(statusView, 0), HttpfsStatus.ResponseReady);
    assert.equal(headerView.getBigInt64(HttpfsOffsets.RESULT, true), 4n);
    assert.equal(poolHost.getStats().activeLanes, 0);

    // Oversized write (> payload capacity) returns -22 (EINVAL) cleanly.
    headerView.setUint32(HttpfsOffsets.OP, 4, true);
    headerView.setInt32(HttpfsOffsets.HANDLE, handle, true);
    headerView.setBigUint64(HttpfsOffsets.LENGTH, 8192n, true);
    Atomics.store(statusView, 0, HttpfsStatus.RequestReady);
    assert.equal(poolHost.pollOnce(), 1);
    assert.equal(Atomics.load(statusView, 0), HttpfsStatus.Error);
    assert.equal(headerView.getBigInt64(HttpfsOffsets.RESULT, true), -22n);
  } finally {
    await poolHost.destroy();
  }
});

test('all modified worker scripts load cleanly in classic Web Worker VM without CommonJS', () => {
  const scripts = [
    'web/workers/range_cache.js',
    'web/workers/httpfs_mailbox.js',
    'web/workers/io_scheduler.js',
    'web/workers/io_adaptive_slab.js',
    'web/workers/io_opfs_store.js',
    'web/workers/io_range_cache.js',
    'web/workers/io_worker.js',
  ];

  const sandbox = {
    SharedArrayBuffer,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Int32Array,
    Atomics,
    TextEncoder,
    TextDecoder,
    URL,
    BigInt,
    Map,
    Set,
    WeakSet,
    Promise,
    Error,
    TypeError,
    RangeError,
    Math,
    Number,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    Date,
    RegExp,
    console,
    performance,
    setTimeout,
    clearTimeout,
    importScripts: () => {},
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;

  for (const rel of scripts) {
    const code = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
    vm.runInNewContext(code, sandbox, { filename: rel });
  }

  assert.equal(sandbox.PlayGta6HttpfsMailbox.HTTPFS_MAX_PAYLOAD_BYTES, 16 * 1024 * 1024);
  assert.equal(typeof sandbox.PlayGta6IoScheduler.IoPriorityScheduler.prototype.scheduleReadInto, 'function');
  assert.equal(typeof sandbox.PlayGta6IoRangeCache.ImmutableHttpfsCache, 'function');
  assert.equal(typeof sandbox.PlayGta6RangeCache.RangeCache, 'function');
  assert.equal(typeof sandbox.PlayGta6IoWorker.IoWorkerController, 'function');
});
