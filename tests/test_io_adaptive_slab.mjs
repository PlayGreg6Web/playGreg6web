import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const adaptiveMod = require('../web/workers/io_adaptive_slab.js');
const { ImmutableHttpfsCache } = require('../web/workers/io_range_cache.js');
const { IoOpfsStore } = require('../web/workers/io_opfs_store.js');
const { createWorkerBootInitPayloads } = require('../web/workers/loader_asset_manifest.js');

function createMockRangeFetch(fileSizes) {
  const requests = [];
  const fetchImpl = async (url, init = {}) => {
    const headers = init.headers || {};
    const range = headers.Range || headers.range || '';
    const m = /^bytes=(\d+)-(\d+)$/.exec(range);
    const total = fileSizes[url] ?? 16 * 1024 * 1024;
    const start = m ? Number(m[1]) : 0;
    const end = Math.min(total - 1, m ? Number(m[2]) : total - 1);
    const len = end >= start ? end - start + 1 : 0;
    requests.push({ url, start, end, len });
    const body = new Uint8Array(len);
    for (let i = 0; i < len; i += 1) {
      body[i] = (start + i) & 0xff;
    }
    return {
      ok: true,
      status: 206,
      headers: new Map([
        ['content-range', `bytes ${start}-${end}/${total}`],
        ['etag', `"etag-${total}"`],
      ]),
      async arrayBuffer() {
        return body.buffer;
      },
    };
  };
  return { fetchImpl, requests };
}

test('io_adaptive_slab.js loads cleanly in classic Web Worker VM', () => {
  const src = fs.readFileSync(new URL('../web/workers/io_adaptive_slab.js', import.meta.url), 'utf8');
  const sandbox = { globalThis: {} };
  sandbox.self = sandbox.globalThis;
  vm.runInNewContext(src, sandbox);
  const api = sandbox.globalThis.PlayGta6IoAdaptiveSlab;
  assert.ok(api && typeof api.AdaptiveSlabPolicy === 'function');
  assert.equal(api.isVideoStreamUrl('/game/movies/intro.bk2'), true);
  assert.equal(api.isVideoStreamUrl('/game/common.rpf'), false);
});

test('adaptiveSlabSizing cuts random .rpf read amplification by 32x while promoting sequential and .bk2 streams to 2 MiB slabs', async () => {
  const RPF = '/game/common.rpf';
  const BK2 = '/game/movies/intro.bk2';
  const { fetchImpl, requests } = createMockRangeFetch({
    [RPF]: 64 * 1024 * 1024,
    [BK2]: 32 * 1024 * 1024,
  });

  const cache = new ImmutableHttpfsCache({
    fetchImpl,
    adaptiveSlabSizing: true,
    prefetchAheadSlabs: 0,
  });

  // 1. open() on .rpf should probe only a 64 KiB chunk (not 2 MiB).
  const openRes = await cache.open(RPF);
  assert.equal(openRes.ok, true);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].len, 64 * 1024);

  // 2. Five scattered random 16 KiB reads should each fetch 64 KiB chunks (total 320 KiB, NOT 10 MiB!).
  const randomOffsets = [4 * 1024 * 1024, 12 * 1024 * 1024, 20 * 1024 * 1024, 28 * 1024 * 1024, 36 * 1024 * 1024];
  const dst = new Uint8Array(16 * 1024);
  for (const off of randomOffsets) {
    const n = await cache.readInto(RPF, off, 16 * 1024, dst, 0);
    assert.equal(n, 16 * 1024);
    assert.equal(dst[0], off & 0xff);
  }
  const rpfRandomReqs = requests.slice(1);
  assert.equal(rpfRandomReqs.length, 5);
  for (const req of rpfRandomReqs) {
    assert.equal(req.len, 64 * 1024, 'random .rpf reads must fetch 64 KiB chunks instead of 2 MiB slabs');
  }

  // 3. Sequential reads promote to 2 MiB slabs automatically after 3 contiguous advances.
  const seqBase = 44 * 1024 * 1024;
  for (let i = 0; i < 6; i += 1) {
    await cache.readInto(RPF, seqBase + i * 64 * 1024, 64 * 1024, new Uint8Array(64 * 1024), 0);
  }
  const hasPromotedSlab = requests.some((r) => r.url === RPF && r.len === 2 * 1024 * 1024);
  assert.equal(hasPromotedSlab, true, 'sequential reads must promote to 2 MiB slabs');

  // 4. .bk2 video files take the 2 MiB slab fast-path immediately on open() & read().
  const bk2Open = await cache.open(BK2);
  assert.equal(bk2Open.ok, true);
  const bk2Req = requests.find((r) => r.url === BK2);
  assert.ok(bk2Req && bk2Req.len === 2 * 1024 * 1024, '.bk2 video must start directly on 2 MiB slabs');

  const stats = cache.getStats();
  assert.equal(stats.adaptiveSlabSizing, true);
  assert.ok(stats.adaptiveSlab.chunkRoutedReads >= 5);
  assert.ok(stats.adaptiveSlab.sequentialPromotions >= 1);
  assert.ok(stats.adaptiveSlab.chunkOpenProbes >= 1);
});

test('IoOpfsStore.pumpWriteQueue strictly defers all background writes during active demand reads and drains on flushWrites', async () => {
  let writeStarted = 0;
  let demandActive = true;
  const store = new IoOpfsStore({
    isDemandReadActive: () => demandActive,
    maxOpfsL2WriteConcurrency: 2,
    maxPendingOpfsL2Writes: 8,
    opfsDir: {
      async getFileHandle() {
        writeStarted += 1;
        return {
          async createWritable() {
            return {
              async write() {},
              async close() {},
            };
          },
        };
      },
    },
  });
  // Queue 2 write tasks (< half of 8) while demand reads are active -> defers cleanly.
  for (let i = 0; i < 2; i += 1) {
    store._opfsL2WriteQueue.set(`k${i}`, {
      writeKey: `k${i}`,
      normalizedPath: 'shaders.rpf',
      offset: i * 65536,
      unitLength: 65536,
      fileFingerprint: 'fp1',
      bytes: new Uint8Array(64),
    });
  }
  store.pumpWriteQueue();
  await Promise.resolve();
  assert.equal(writeStarted, 0, 'small write queue must defer while demand read is active');

  // Even at >= half capacity while demand reads are active, never start contending background OPFS writes.
  for (let i = 2; i < 4; i += 1) {
    store._opfsL2WriteQueue.set(`k${i}`, {
      writeKey: `k${i}`,
      normalizedPath: 'shaders.rpf',
      offset: i * 65536,
      unitLength: 65536,
      fileFingerprint: 'fp1',
      bytes: new Uint8Array(64),
    });
  }
  store.pumpWriteQueue();
  await Promise.resolve();
  assert.equal(writeStarted, 0, 'pumpWriteQueue must never start background writes while demand reads are active');
  assert.equal(store._opfsL2WriteQueue.size, 4, 'all queued writes stay deferred until reads go idle or flushWrites');

  // Explicit flushWrites() drains immediately regardless of demand read state.
  demandActive = false;
  await store.flushWrites();
  assert.equal(writeStarted, 4, 'flushWrites must drain all deferred writes');
  store.destroy();
});

test('createWorkerBootInitPayloads enables adaptiveSlabSizing by default and allows opt-out', () => {
  const def = createWorkerBootInitPayloads({ dataBase: '/game/' });
  assert.equal(def.ioInit.adaptiveSlabSizing, true);
  const optOut = createWorkerBootInitPayloads({ dataBase: '/game/', adaptiveSlabSizing: false });
  assert.equal(optOut.ioInit.adaptiveSlabSizing, false);
});
