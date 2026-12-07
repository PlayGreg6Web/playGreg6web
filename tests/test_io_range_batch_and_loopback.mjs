import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { Worker as NodeWorker } from 'node:worker_threads';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

const batchClientMod = require('../web/workers/io_range_batch_client.js');
const opfsStoreMod = require('../web/workers/io_opfs_store.js');
const rangeCacheMod = require('../web/workers/io_range_cache.js');
const ioWorkerMod = require('../web/workers/io_worker.js');
const mailboxPath = path.resolve(rootDir, 'web/workers/httpfs_mailbox.js');
const mailboxMod = require(mailboxPath);
const loaderAssetMod = require('../web/workers/loader_asset_manifest.js');

const {
  RANGE_BATCH_MAGIC,
  RANGE_BATCH_FLAG_EOF,
  MAX_RANGE_BATCH_SIZE,
  encodeRangeBatchResponseFrame,
  decodeRangeBatchResponseFrame,
  IoRangeBatchClient,
} = batchClientMod;
const { IoOpfsStore, buildFileFingerprint } = opfsStoreMod;
const {
  ImmutableHttpfsCache,
  DEFAULT_SLAB_MAX_BYTES,
  LOW_RAM_SLAB_MAX_BYTES,
  DEFAULT_MAX_CONCURRENT_SLAB_FETCHES,
  RPF_HEADER_PROTECT_BYTES,
} = rangeCacheMod;
const { IoWorkerController } = ioWorkerMod;
const { createHttpfsMailboxPool, HttpfsMailboxSyncPoolClient, HTTPFS_MAX_PIPELINE_SLOTS } = mailboxMod;

const KiB = 1024;
const MiB = 1024 * 1024;

function makePatternBytes(size, seed = 1) {
  const out = new Uint8Array(size);
  for (let i = 0; i < size; i += 1) {
    out[i] = ((i * 67) ^ ((i >>> 5) * 19) ^ seed) & 0xff;
  }
  return out;
}

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createMockSyncOpfsDir() {
  const files = new Map();
  const counts = { keysScans: 0, readHandles: 0, writeHandles: 0 };
  return {
    files,
    counts,
    async *keys() {
      counts.keysScans += 1;
      for (const k of files.keys()) yield k;
    },
    async getFileHandle(name, opts = {}) {
      if (opts.create) {
        counts.writeHandles += 1;
        if (!files.has(name)) files.set(name, new Uint8Array(0));
      } else {
        counts.readHandles += 1;
        if (!files.has(name)) {
          const err = new Error(`Not found: ${name}`);
          err.name = 'NotFoundError';
          throw err;
        }
      }
      return {
        async createSyncAccessHandle() {
          let buf = files.get(name) || new Uint8Array(0);
          return {
            getSize() { return buf.byteLength; },
            read(dst, { at = 0 } = {}) {
              const take = Math.min(dst.byteLength, Math.max(0, buf.byteLength - at));
              if (take > 0) dst.set(buf.subarray(at, at + take), 0);
              return take;
            },
            truncate(sz) { buf = buf.slice(0, sz); files.set(name, buf); },
            write(src, { at = 0 } = {}) {
              const end = at + src.byteLength;
              if (end > buf.byteLength) {
                const next = new Uint8Array(end);
                next.set(buf, 0);
                buf = next;
              }
              buf.set(src, at);
              files.set(name, buf);
              return src.byteLength;
            },
            flush() {},
            close() {},
          };
        },
      };
    },
    async removeEntry(name) { files.delete(name); },
  };
}

function createBatchAwareMockFetch(fileMap, options = {}) {
  const requests = [];
  const batchPosts = [];
  const getRequests = [];
  const batchStatusOverride = options.batchStatusOverride || null;
  const corruptBatchFrame = Boolean(options.corruptBatchFrame);
  const perOriginBatchStatus = options.perOriginBatchStatus || new Map();

  async function fetchImpl(url, init = {}) {
    const method = String((init && init.method) || 'GET').toUpperCase();
    const urlStr = String(url);
    requests.push({ method, url: urlStr, init });

    if (method === 'POST' && urlStr.endsWith('/__pg6_range_batch')) {
      const originKey = urlStr.slice(0, urlStr.length - '/__pg6_range_batch'.length).toLowerCase();
      const body = JSON.parse(init.body || '{}');
      const ranges = Array.isArray(body.ranges) ? body.ranges : [];
      batchPosts.push({ url: urlStr, originKey, ranges });

      const forced = perOriginBatchStatus.has(originKey)
        ? perOriginBatchStatus.get(originKey)
        : batchStatusOverride;
      if (forced !== null) {
        return { ok: false, status: forced, headers: new Map(), async arrayBuffer() { return new ArrayBuffer(0); } };
      }
      if (corruptBatchFrame) {
        const bad = new Uint8Array([0xde, 0xad, 0xbe, 0xef, 1, 0, 0, 0]);
        return { ok: true, status: 200, headers: new Map(), async arrayBuffer() { return bad.buffer; } };
      }
      for (const r of ranges) {
        if (!r || typeof r.path !== 'string' || !Number.isInteger(r.start) || !Number.isInteger(r.length)) {
          return { ok: false, status: 400, headers: new Map(), async arrayBuffer() { return new ArrayBuffer(0); } };
        }
      }
      const entries = ranges.map((r) => {
        const data = fileMap.get(r.path) || fileMap.get(`${originKey}${r.path}`);
        if (!data) return { status: 404, flags: 0, bytes: new Uint8Array(0) };
        if (r.start < 0 || r.length <= 0 || r.start >= data.byteLength) {
          return { status: 416, flags: RANGE_BATCH_FLAG_EOF, bytes: new Uint8Array(0) };
        }
        const clamped = Math.min(r.length, data.byteLength - r.start);
        const slice = data.subarray(r.start, r.start + clamped);
        const eof = r.start + clamped >= data.byteLength;
        return { status: 206, flags: eof ? RANGE_BATCH_FLAG_EOF : 0, bytes: slice };
      });
      const frame = encodeRangeBatchResponseFrame(entries);
      return {
        ok: true,
        status: 200,
        headers: new Map([['Content-Type', 'application/octet-stream']]),
        async arrayBuffer() { return frame.buffer.slice(frame.byteOffset, frame.byteOffset + frame.byteLength); },
      };
    }

    const rangeHeader = (init && init.headers && (init.headers.Range || init.headers.range)) || null;
    getRequests.push({ url: urlStr, rangeHeader });
    const data = fileMap.get(urlStr) || fileMap.get(urlStr.replace(/^https?:\/\/[^/]+/i, ''));
    if (!data) {
      return { ok: false, status: 404, headers: new Map(), async arrayBuffer() { return new ArrayBuffer(0); } };
    }
    if (rangeHeader) {
      const m = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader);
      const start = Number(m[1]);
      if (start >= data.byteLength) {
        return {
          ok: false,
          status: 416,
          headers: new Map([['Content-Range', `bytes */${data.byteLength}`]]),
          async arrayBuffer() { return new ArrayBuffer(0); },
        };
      }
      const end = Math.min(Number(m[2]), data.byteLength - 1);
      const slice = data.slice(start, end + 1);
      return {
        ok: true,
        status: 206,
        headers: new Map([
          ['Content-Range', `bytes ${start}-${end}/${data.byteLength}`],
          ['Content-Length', String(slice.byteLength)],
        ]),
        async arrayBuffer() { return slice.buffer; },
      };
    }
    const copy = data.slice();
    return {
      ok: true,
      status: 200,
      headers: new Map([['Content-Length', String(copy.byteLength)]]),
      async arrayBuffer() { return copy.buffer; },
    };
  }

  return { fetchImpl, requests, batchPosts, getRequests };
}

// ---------------------------------------------------------------------------
// 1. P1.1: Bypass OPFS L2 on loopback for ALL /game/ archive unit sizes
// ---------------------------------------------------------------------------

test('P1.1: IoOpfsStore bypasses OPFS L2 for ALL /game/ archive sizes on loopback and honors allowLoopbackOpfsL2', async () => {
  const totalSize = 16 * MiB;
  const fp = buildFileFingerprint(totalSize, '"etag-p11"');
  const unitSizes = [64 * KiB, 512 * KiB, 2 * MiB, 4 * MiB];

  for (const host of ['127.0.0.1', 'localhost', '::1', '[::1]']) {
    const dir = createMockSyncOpfsDir();
    const store = new IoOpfsStore({
      opfsDir: dir,
      originHostname: host,
      getFileFingerprint: () => fp,
      getFileSize: () => totalSize,
    });
    assert.equal(store.allowLoopbackOpfsL2, false);
    assert.equal(store.bypassGameArchiveL2OnLoopback, true);

    for (let i = 0; i < unitSizes.length; i += 1) {
      const sz = unitSizes[i];
      const readRes = await store.tryRead('/game/shaders.rpf', 0, sz, totalSize);
      assert.equal(readRes, null, `Expected OPFS read bypass on ${host} for ${sz} B`);
      const wrote = store.maybeWriteThrough('/game/shaders.rpf', 0, sz, makePatternBytes(sz, i + 1));
      assert.equal(wrote, false, `Expected OPFS write bypass on ${host} for ${sz} B`);
    }
    assert.equal(dir.counts.keysScans, 0);
    assert.equal(dir.counts.readHandles, 0);
    assert.equal(dir.counts.writeHandles, 0);
    assert.equal(store.getStats().opfsL2LoopbackBypasses, unitSizes.length * 2);

    // Remote absolute URL from a loopback page still caches in OPFS L2!
    const remoteBytes = makePatternBytes(512 * KiB, 0x77);
    assert.equal(
      store.maybeWriteThrough('https://cdn.example.com/game/shaders.rpf', 0, 512 * KiB, remoteBytes),
      true,
    );
    await store.flushWrites();
    assert.deepEqual(
      await store.tryRead('https://cdn.example.com/game/shaders.rpf', 0, 512 * KiB, totalSize),
      remoteBytes,
    );
    store.destroy();
  }

  // Explicit opt-in allowLoopbackOpfsL2: true re-enables OPFS L2 on loopback for all sizes.
  const optInDir = createMockSyncOpfsDir();
  const optInStore = new IoOpfsStore({
    opfsDir: optInDir,
    originHostname: '127.0.0.1',
    allowLoopbackOpfsL2: true,
    getFileFingerprint: () => fp,
    getFileSize: () => totalSize,
  });
  assert.equal(optInStore.allowLoopbackOpfsL2, true);
  assert.equal(optInStore.bypassGameArchiveL2OnLoopback, false);
  const slab2m = makePatternBytes(2 * MiB, 0x33);
  const chunk64k = makePatternBytes(64 * KiB, 0x44);
  assert.equal(optInStore.maybeWriteThrough('/game/shaders.rpf', 0, 2 * MiB, slab2m), true);
  assert.equal(optInStore.maybeWriteThrough('/game/shaders.rpf', 2 * MiB, 64 * KiB, chunk64k), true);
  await optInStore.flushWrites();
  assert.deepEqual(await optInStore.tryRead('/game/shaders.rpf', 0, 2 * MiB, totalSize), slab2m);
  assert.deepEqual(await optInStore.tryRead('/game/shaders.rpf', 2 * MiB, 64 * KiB, totalSize), chunk64k);
  assert.equal(optInStore.getStats().opfsL2LoopbackBypasses, 0);
  optInStore.destroy();
});

// ---------------------------------------------------------------------------
// 2. P0.3 Web Half: Binary PG6B framing, micro-batching, & fallback
// ---------------------------------------------------------------------------

test('P0.3: PG6B binary frame encode/decode round-trip and strict bounds validation', () => {
  const p0 = makePatternBytes(128, 1);
  const p1 = new Uint8Array(0);
  const p2 = makePatternBytes(513, 2);
  const frame = encodeRangeBatchResponseFrame([
    { status: 206, flags: 0, bytes: p0 },
    { status: 404, flags: 0, bytes: p1 },
    { status: 206, flags: RANGE_BATCH_FLAG_EOF, bytes: p2 },
  ]);

  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  assert.equal(view.getUint32(0, true), RANGE_BATCH_MAGIC);
  assert.equal(view.getUint32(0, true), 0x42364750);
  assert.equal(view.getUint32(4, true), 3);

  const decoded = decodeRangeBatchResponseFrame(frame, 3);
  assert.equal(decoded.count, 3);
  assert.equal(decoded.entries[0].status, 206);
  assert.equal(decoded.entries[0].eof, false);
  assert.deepEqual(decoded.entries[0].bytes, p0);
  assert.equal(decoded.entries[1].status, 404);
  assert.equal(decoded.entries[1].payloadLen, 0);
  assert.equal(decoded.entries[2].status, 206);
  assert.equal(decoded.entries[2].eof, true);
  assert.deepEqual(decoded.entries[2].bytes, p2);

  // Corrupt frames must throw RangeError cleanly.
  assert.throws(() => decodeRangeBatchResponseFrame(new Uint8Array(4)), RangeError);
  const badMagic = frame.slice();
  badMagic[0] = 0x00;
  assert.throws(() => decodeRangeBatchResponseFrame(badMagic, 3), RangeError);
  assert.throws(() => decodeRangeBatchResponseFrame(frame, 2), RangeError);
  assert.throws(() => decodeRangeBatchResponseFrame(frame.subarray(0, frame.byteLength - 5), 3), RangeError);
});

test('P0.3: IoRangeBatchClient micro-batches up to 32 ranges per POST and falls back on 404/405/501 per origin', async () => {
  const dataA = makePatternBytes(64 * KiB, 0x11);
  const dataB = makePatternBytes(32 * KiB, 0x22);
  const mock = createBatchAwareMockFetch(
    new Map([
      ['/game/a.rpf', dataA],
      ['/game/b.rpf', dataB],
      ['http://static.example.com/game/b.rpf', dataB],
    ]),
    {
      perOriginBatchStatus: new Map([
        ['http://static.example.com', 405],
      ]),
    },
  );

  const client = new IoRangeBatchClient({ fetchImpl: mock.fetchImpl });

  // 40 concurrent enqueueRange calls in the same microtask -> split into 2 POSTs (32 + 8).
  const promises = [];
  for (let i = 0; i < 40; i += 1) {
    const start = i * 512;
    promises.push(client.enqueueRange('/game/a.rpf', start, start + 511));
  }
  const results = await Promise.all(promises);
  assert.equal(results.length, 40);
  for (let i = 0; i < 40; i += 1) {
    assert.equal(results[i].status, 206);
    assert.equal(results[i].fromBatch, true);
    assert.deepEqual(results[i].bytes, dataA.subarray(i * 512, i * 512 + 512));
  }
  assert.equal(mock.batchPosts.length, 2);
  assert.equal(mock.batchPosts[0].ranges.length, MAX_RANGE_BATCH_SIZE);
  assert.equal(mock.batchPosts[1].ranges.length, 8);
  assert.equal(mock.getRequests.length, 0);

  // Single lone range request skips POST and uses standard GET directly.
  const single = await client.enqueueRange('/game/a.rpf', 0, 255);
  assert.equal(single.fromBatch, false);
  assert.deepEqual(single.bytes, dataA.subarray(0, 256));
  assert.equal(mock.batchPosts.length, 2);
  assert.equal(mock.getRequests.length, 1);

  // Origin returning 405 falls back transparently to GET AND remembers origin unavailability.
  const fallbackRes1 = await Promise.all([
    client.enqueueRange('http://static.example.com/game/b.rpf', 0, 255),
    client.enqueueRange('http://static.example.com/game/b.rpf', 1024, 1279),
  ]);
  assert.deepEqual(fallbackRes1[0].bytes, dataB.subarray(0, 256));
  assert.deepEqual(fallbackRes1[1].bytes, dataB.subarray(1024, 1280));
  assert.equal(client.isOriginUnavailable('http://static.example.com/game/b.rpf'), true);
  assert.equal(client.isOriginUnavailable('/game/a.rpf'), false);
  const postsAfter405 = mock.batchPosts.length;

  // Second batch to unavailable origin makes 0 POSTs (straight to GET).
  const fallbackRes2 = await Promise.all([
    client.enqueueRange('http://static.example.com/game/b.rpf', 2048, 2303),
    client.enqueueRange('http://static.example.com/game/b.rpf', 4096, 4351),
  ]);
  assert.deepEqual(fallbackRes2[0].bytes, dataB.subarray(2048, 2304));
  assert.deepEqual(fallbackRes2[1].bytes, dataB.subarray(4096, 4352));
  assert.equal(mock.batchPosts.length, postsAfter405, 'Unavailable origin must not retry POST');

  // Relative origin still uses POST /__pg6_range_batch!
  const relBatch = await Promise.all([
    client.enqueueRange('/game/a.rpf', 0, 127),
    client.enqueueRange('/game/b.rpf', 0, 127),
  ]);
  assert.equal(relBatch[0].fromBatch, true);
  assert.equal(relBatch[1].fromBatch, true);
  assert.equal(mock.batchPosts.length, postsAfter405 + 1);
  client.destroy();
});

test('P0.3: IoRangeBatchClient falls back on 404, 501, and corrupt PG6B frames without data loss', async () => {
  const bytes = makePatternBytes(8192, 0x55);
  for (const status of [404, 501]) {
    const mock = createBatchAwareMockFetch(new Map([['/game/x.rpf', bytes]]), { batchStatusOverride: status });
    const client = new IoRangeBatchClient({ fetchImpl: mock.fetchImpl });
    const [r0, r1] = await Promise.all([
      client.enqueueRange('/game/x.rpf', 0, 1023),
      client.enqueueRange('/game/x.rpf', 2048, 3071),
    ]);
    assert.deepEqual(r0.bytes, bytes.subarray(0, 1024));
    assert.deepEqual(r1.bytes, bytes.subarray(2048, 3072));
    assert.equal(client.isOriginUnavailable('/game/x.rpf'), true);
    assert.equal(client.getStats().endpointUnavailableCount, 1);
    client.destroy();
  }

  // Corrupt binary frame falls back cleanly to GET without permanently blacklisting origin.
  const corruptMock = createBatchAwareMockFetch(new Map([['/game/x.rpf', bytes]]), { corruptBatchFrame: true });
  const cClient = new IoRangeBatchClient({ fetchImpl: corruptMock.fetchImpl });
  const [c0, c1] = await Promise.all([
    cClient.enqueueRange('/game/x.rpf', 0, 511),
    cClient.enqueueRange('/game/x.rpf', 1024, 1535),
  ]);
  assert.deepEqual(c0.bytes, bytes.subarray(0, 512));
  assert.deepEqual(c1.bytes, bytes.subarray(1024, 1536));
  assert.equal(cClient.getStats().frameDecodeErrors, 1);
  assert.equal(cClient.isOriginUnavailable('/game/x.rpf'), false);
  cClient.destroy();
});

test('P0.3: ImmutableHttpfsCache and IoWorkerController.readBatch use POST /__pg6_range_batch for concurrent misses', async () => {
  const slabSize = 64 * KiB;
  const rpfA = makePatternBytes(8 * slabSize, 0x31);
  const rpfB = makePatternBytes(4 * slabSize, 0x42);
  const mock = createBatchAwareMockFetch(
    new Map([
      ['/game/a.rpf', rpfA],
      ['/game/b.rpf', rpfB],
    ]),
  );

  const controller = new IoWorkerController({
    fetchImpl: mock.fetchImpl,
    opfsDir: null,
    slabSize,
    slabMaxBytes: 16 * slabSize,
    prefetchAheadSlabs: 0,
    rangeBatchEnabled: true,
  });
  await controller.init({ dataBase: '/data/', bootBase: '/boot/', gameBase: '/game/' });
  const getsBeforeBatch = mock.getRequests.length;

  // Multi-range batch across 2 archives with non-adjacent offsets -> coalesces into 1 POST /__pg6_range_batch!
  const batchRes = await controller.readBatch([
    { id: 'a0', path: 'game/a.rpf', offset: 0, length: 4096 },
    { id: 'a3', path: 'game/a.rpf', offset: 3 * slabSize + 128, length: 4096 },
    { id: 'b2', path: 'game/b.rpf', offset: 2 * slabSize + 64, length: 2048 },
  ]);
  assert.equal(batchRes.ok, true);
  assert.equal(batchRes.succeeded, 3);
  assert.deepEqual(batchRes.results[0].bytes, rpfA.subarray(0, 4096));
  assert.deepEqual(batchRes.results[1].bytes, rpfA.subarray(3 * slabSize + 128, 3 * slabSize + 4224));
  assert.deepEqual(batchRes.results[2].bytes, rpfB.subarray(2 * slabSize + 64, 2 * slabSize + 2112));
  assert.equal(mock.batchPosts.length, 1, 'All 3 disjoint misses should coalesce into 1 POST /__pg6_range_batch');
  assert.equal(mock.batchPosts[0].ranges.length, 3);
  assert.equal(mock.getRequests.length, getsBeforeBatch);

  // Subsequent reads hit RAM cache with 0 network requests!
  const hit = await controller.immutableCache.read('/game/a.rpf', 3 * slabSize + 256, 1024);
  assert.deepEqual(hit, rpfA.subarray(3 * slabSize + 256, 3 * slabSize + 1280));
  assert.equal(mock.batchPosts.length, 1);
  assert.equal(mock.getRequests.length, getsBeforeBatch);

  controller.destroy();
});

test('P0.3: io_range_batch_client.js works in classic Web Worker VM (globalThis.PlayGta6IoRangeBatchClient)', () => {
  const src = fs.readFileSync(path.resolve(rootDir, 'web/workers/io_range_batch_client.js'), 'utf8');
  const sandbox = {
    globalThis: {},
    Uint8Array, ArrayBuffer, DataView, Map, Promise, Error, RangeError, TypeError,
    Object, Array, Number, Math, JSON, String, RegExp, queueMicrotask,
  };
  sandbox.self = sandbox.globalThis;
  vm.runInNewContext(src, sandbox, { filename: 'io_range_batch_client.js' });
  const api = sandbox.globalThis.PlayGta6IoRangeBatchClient;
  assert.ok(api && typeof api.IoRangeBatchClient === 'function');
  assert.equal(api.RANGE_BATCH_MAGIC, 0x42364750);
  const frame = api.encodeRangeBatchResponseFrame([{ status: 206, flags: 1, bytes: new Uint8Array([1, 2, 3]) }]);
  const dec = api.decodeRangeBatchResponseFrame(frame, 1);
  assert.deepEqual(Array.from(dec.entries[0].bytes), [1, 2, 3]);
  assert.equal(dec.entries[0].eof, true);
});

// ---------------------------------------------------------------------------
// 3. P0.3 + P2.1: Lanes (16), Concurrency (8 + prefetch cap <= 1), 256 MiB & RPF header SLRU
// ---------------------------------------------------------------------------

test('P0.3 + P2.1: Default constants (16 SAB lanes, 8 slab fetches, 256 MiB RAM, 64 MiB low-ram)', () => {
  assert.equal(loaderAssetMod.DEFAULT_HTTPFS_MAILBOX_LANES, 16);
  assert.ok(loaderAssetMod.DEFAULT_HTTPFS_MAILBOX_LANES <= HTTPFS_MAX_PIPELINE_SLOTS);
  const loaderSrc = fs.readFileSync(path.resolve(rootDir, 'web/loader.js'), 'utf8');
  assert.match(loaderSrc, /const DEFAULT_HTTPFS_MAILBOX_LANES = 16;/);

  assert.equal(DEFAULT_MAX_CONCURRENT_SLAB_FETCHES, 8);
  assert.equal(ioWorkerMod.DEFAULT_MAX_CONCURRENT_SLAB_FETCHES, 8);
  assert.equal(DEFAULT_SLAB_MAX_BYTES, 256 * MiB);
  assert.equal(ioWorkerMod.DEFAULT_SLAB_MAX_BYTES, 256 * MiB);
  assert.equal(LOW_RAM_SLAB_MAX_BYTES, 64 * MiB);
  assert.equal(RPF_HEADER_PROTECT_BYTES, 4 * MiB);

  const defaultCache = new ImmutableHttpfsCache({ opfsDir: null });
  assert.equal(defaultCache.slabMaxBytes, 256 * MiB);
  assert.equal(defaultCache.maxConcurrentSlabFetches, 8);
  defaultCache.destroy();

  const lowRamCache = new ImmutableHttpfsCache({ memoryProfile: 'low-ram', opfsDir: null });
  assert.equal(lowRamCache.slabMaxBytes, 64 * MiB);
  lowRamCache.destroy();

  const lowRamPlan = loaderAssetMod.createWorkerBootInitPayloads({ memoryProfile: 'low-ram' });
  assert.equal(lowRamPlan.ioInit.slabMaxBytes, 64 * MiB);
});

test('P2.1: Background prefetch occupancy is capped to <= 1 slot whenever demand reads are active/queued', async () => {
  const slabSize = 64 * KiB;
  const totalBytes = 16 * slabSize;
  const data = makePatternBytes(totalBytes, 0x66);

  const gates = new Map();
  let activeFetches = 0;
  let activePrefetchOffsetCount = 0;
  let peakPrefetchDuringDemand = 0;
  let demandActive = false;

  const fetchImpl = async (url, init = {}) => {
    const m = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), totalBytes - 1);
    const slabIdx = Math.floor(start / slabSize);
    const isPrefetchSlab = slabIdx >= 8;
    activeFetches += 1;
    if (isPrefetchSlab) {
      activePrefetchOffsetCount += 1;
      if (demandActive) {
        peakPrefetchDuringDemand = Math.max(peakPrefetchDuringDemand, activePrefetchOffsetCount);
      }
    } else {
      demandActive = true;
    }
    const gate = createDeferred();
    gates.set(slabIdx, gate);
    try {
      await gate.promise;
      const slice = data.slice(start, end + 1);
      return {
        ok: true,
        status: 206,
        headers: new Map([['Content-Range', `bytes ${start}-${end}/${totalBytes}`]]),
        async arrayBuffer() { return slice.buffer; },
      };
    } finally {
      activeFetches -= 1;
      if (isPrefetchSlab) activePrefetchOffsetCount -= 1;
    }
  };

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    slabSize,
    slabMaxBytes: 16 * slabSize,
    maxConcurrentSlabFetches: 4,
    prefetchAheadSlabs: 0,
    opfsDir: null,
  });

  // Start 1 demand fetch on slab 0, then request 3 background prefetches on slabs 8, 9, 10.
  const demandP = cache.read('/game/stream.rpf', 0, 1024);
  const prefetchP = cache.prefetchSlabs('/game/stream.rpf', 8 * slabSize, 3);
  await new Promise((r) => setTimeout(r, 10));

  assert.equal(gates.has(0), true, 'Demand slab 0 must be in flight');
  assert.equal(gates.has(8), true, 'At most 1 prefetch slab (8) may run alongside active demand');
  assert.equal(gates.has(9), false, 'Second prefetch slab (9) must wait while demand is active');
  assert.equal(gates.has(10), false, 'Third prefetch slab (10) must wait while demand is active');
  assert.equal(peakPrefetchDuringDemand, 1);

  // Incoming demand reads (slabs 1 and 2) immediately take the remaining free slots (2 of 4)!
  const demand1 = cache.read('/game/stream.rpf', slabSize, 1024);
  const demand2 = cache.read('/game/stream.rpf', 2 * slabSize, 1024);
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(gates.has(1), true, 'Demand slab 1 must claim free slot immediately');
  assert.equal(gates.has(2), true, 'Demand slab 2 must claim free slot immediately');
  assert.equal(gates.has(9), false, 'Prefetch slab 9 remains queued behind active demand');

  // Release all demand fetches -> queued prefetches 9 and 10 start and finish cleanly!
  demandActive = false;
  gates.get(0).resolve();
  gates.get(1).resolve();
  gates.get(2).resolve();
  await Promise.all([demandP, demand1, demand2]);
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(gates.has(9), true, 'Queued prefetch slab 9 must start once demand completes');
  assert.equal(gates.has(10), true, 'Queued prefetch slab 10 must start once demand completes');
  gates.get(8).resolve();
  gates.get(9).resolve();
  gates.get(10).resolve();
  const pfRes = await prefetchP;
  assert.equal(pfRes.completed, 3);
  assert.equal(activeFetches, 0);
  cache.destroy();
});

test('P2.1: First-4 MiB RPF header/TOC slabs enter SLRU Protected tier and survive bulk streaming eviction', async () => {
  const slabSize = 2 * MiB;
  const totalSize = 32 * MiB;
  const headerSlice0 = makePatternBytes(4096, 0xaa);
  const headerSlice1 = makePatternBytes(4096, 0xbb);
  const fetchedOffsets = [];

  const fetchImpl = async (url, init = {}) => {
    const m = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), totalSize - 1);
    fetchedOffsets.push(start);
    const buf = new Uint8Array(end - start + 1);
    if (start === 0) buf.set(headerSlice0, 0);
    else if (start === 2 * MiB) buf.set(headerSlice1, 0);
    else buf.fill((start / slabSize) & 0xff);
    return {
      ok: true,
      status: 206,
      headers: new Map([['Content-Range', `bytes ${start}-${end}/${totalSize}`]]),
      async arrayBuffer() { return buf.buffer; },
    };
  };

  // 12 MiB slab cache = 6 slabs (SLRU enabled: protected budget = 4 slabs = 8 MiB, probation = 2 slabs).
  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    slabSize,
    slabMaxBytes: 12 * MiB,
    prefetchAheadSlabs: 0,
    adaptiveSubSlabSizing: false,
    opfsDir: null,
  });

  // Read first 4 MiB RPF header/TOC once (slab 0 @ 0 MiB and slab 1 @ 2 MiB).
  assert.deepEqual(await cache.read('/game/world.rpf', 0, 4096), headerSlice0);
  assert.deepEqual(await cache.read('/game/world.rpf', 2 * MiB, 4096), headerSlice1);
  assert.equal(cache.getStats().slabProtectedEntries, 2, 'First-4 MiB RPF slabs must enter Protected on first read');

  // Stream 14 bulk slabs (4 MiB..32 MiB, > 2x cache capacity) — must evict only Probation slabs!
  for (let s = 2; s < 16; s += 1) {
    const out = await cache.read('/game/world.rpf', s * slabSize, 4096);
    assert.equal(out[0], s & 0xff);
  }
  assert.ok(cache.getStats().slabEvictions >= 10);

  // Re-reading RPF header/TOC slabs 0 and 1 must hit RAM with 0 refetches!
  const fetchesBefore = fetchedOffsets.length;
  assert.deepEqual(await cache.read('/game/world.rpf', 0, 4096), headerSlice0);
  assert.deepEqual(await cache.read('/game/world.rpf', 2 * MiB, 4096), headerSlice1);
  assert.equal(fetchedOffsets.length, fetchesBefore, 'First-4 MiB RPF header slabs must survive bulk streaming');
  cache.destroy();
});

test('P2.1: HttpfsMailboxSyncPoolClient.readv caps lane width to half the pool and harvests out-of-order without stalling on lane 0', async () => {
  const LANES = 16;
  const CAP = 4096;
  const sabs = createHttpfsMailboxPool(LANES, CAP);
  const fileBytes = makePatternBytes(CAP * 20, 0x99);

  // Worker host delays offset 0 by 90 ms while all other offsets complete in 2 ms.
  const HOST_SRC = `
    const { workerData, parentPort } = require('node:worker_threads');
    const { HttpfsMailboxPoolHost } = require(workerData.mailboxPath);
    const bytes = workerData.fileBytes;
    let active = 0;
    let peak = 0;
    const fetchImpl = async (url, init = {}) => {
      active += 1;
      peak = Math.max(peak, active);
      try {
        const m = /^bytes=(\\d+)-(\\d+)$/.exec(init.headers.Range || init.headers.range);
        const start = Number(m[1]);
        const end = Math.min(Number(m[2]), bytes.byteLength - 1);
        await new Promise((r) => setTimeout(r, start === 0 ? 90 : 2));
        const slice = bytes.slice(start, end + 1);
        return {
          ok: true, status: 206,
          headers: new Map([
            ['Content-Range', 'bytes ' + start + '-' + end + '/' + bytes.byteLength],
            ['Content-Length', String(slice.byteLength)],
          ]),
          async arrayBuffer() { return slice.buffer; },
        };
      } finally {
        active -= 1;
      }
    };
    const host = new HttpfsMailboxPoolHost(workerData.sabs, {
      fetchImpl,
      manifest: { files: [{ path: 'game/fair.bin', size: bytes.byteLength }] },
      probeOnOpen: false,
      cacheMaxBytes: 0,
      readAhead: false,
    });
    host.start();
    parentPort.postMessage({ ready: true });
    parentPort.on('message', (msg) => {
      if (msg === 'stats') parentPort.postMessage({ peak });
      if (msg === 'stop') { host.destroy(); process.exit(0); }
    });
  `;

  const worker = new NodeWorker(HOST_SRC, {
    eval: true,
    workerData: { mailboxPath, sabs, fileBytes },
  });
  const nextMsg = () => new Promise((r) => worker.once('message', r));
  await nextMsg();

  const client = new HttpfsMailboxSyncPoolClient(sabs, { preferredLane: 0, timeoutMs: 10000 });
  try {
    const h = client.open('game/fair.bin');
    assert.ok(h >= 0);

    // 16 chunks across 16-lane pool: caller must cap width at floor(16/2) = 8 lanes!
    // Chunk 0 takes 90 ms; chunks 1..15 take 2 ms each and must finish on the other 7 lanes
    // WITHOUT waiting for chunk 0 to complete (sliding window vs fixed wave barrier!).
    const items = [];
    for (let i = 0; i < 16; i += 1) {
      items.push({ handle: h, offset: i * CAP, dst: new Uint8Array(CAP), len: CAP, result: -1 });
    }
    const t0 = Date.now();
    client.readv(items);
    const elapsed = Date.now() - t0;

    for (let i = 0; i < 16; i += 1) {
      assert.equal(items[i].result, CAP);
      assert.deepEqual(items[i].dst, fileBytes.subarray(i * CAP, (i + 1) * CAP));
    }

    const statsP = nextMsg();
    worker.postMessage('stats');
    const { peak } = await statsP;
    assert.ok(peak <= 8, `readv must cap per-caller lanes to <= 8 of 16 (leave half free), saw peak=${peak}`);
    assert.ok(peak >= 4, `readv should still pipeline concurrently, saw peak=${peak}`);
    // If fixed-order barrier stalled on chunk 0, wave 1 would wait 90ms before starting wave 2.
    // With sliding-window completion, chunks 1..15 complete during chunk 0's 90ms window.
    assert.ok(elapsed < 220, `readv sliding-window should finish promptly (~90ms), took ${elapsed}ms`);
  } finally {
    client.destroy();
    worker.postMessage('stop');
    await new Promise((r) => worker.once('exit', r));
  }
});
