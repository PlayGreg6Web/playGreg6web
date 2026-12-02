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

const ioWorkerMod = require('../web/workers/io_worker.js');
const mailboxMod = require('../web/workers/httpfs_mailbox.js');

const {
  IoWorkerController,
  HTTPFS_OP_WRITE,
  DEFAULT_MAX_OPEN_HANDLES,
  DEFAULT_MAX_MOUNTED_ARCHIVES,
  DEFAULT_STAT_CACHE_MAX_ENTRIES,
  DEFAULT_NEGATIVE_STAT_CACHE_MAX_ENTRIES,
  sanitizeBcpackTablesPath,
} = ioWorkerMod;

const {
  HttpfsOp,
  HttpfsStatus,
  HttpfsOffsets,
  createHttpfsMailboxBuffer,
  createHttpfsMailboxPool,
  HttpfsMailboxClient,
  HttpfsMailboxPoolClient,
} = mailboxMod;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makePatternBytes(size, seed = 0x11) {
  const out = new Uint8Array(size);
  for (let i = 0; i < size; i += 1) {
    out[i] = (seed + (i * 13 + (i >>> 8))) & 0xff;
  }
  return out;
}

function submitRawOp(sab, op, handle, offsetBig, lengthBig, payloadBytes = null) {
  const statusView = new Int32Array(sab, 0, 1);
  const headerView = new DataView(sab, 0, 40);
  const payloadView = new Uint8Array(sab, 40, sab.byteLength - 40);
  if (payloadBytes && payloadBytes.byteLength > 0) {
    payloadView.set(payloadBytes, 0);
  }
  headerView.setUint32(HttpfsOffsets.OP, op, true);
  headerView.setInt32(HttpfsOffsets.HANDLE, handle, true);
  headerView.setBigUint64(HttpfsOffsets.OFFSET, offsetBig, true);
  headerView.setBigUint64(HttpfsOffsets.LENGTH, lengthBig, true);
  headerView.setBigInt64(HttpfsOffsets.RESULT, -1n, true);
  Atomics.store(statusView, 0, HttpfsStatus.RequestReady);
}

function readRawResponse(sab) {
  const statusView = new Int32Array(sab, 0, 1);
  const headerView = new DataView(sab, 0, 40);
  const payloadView = new Uint8Array(sab, 40, sab.byteLength - 40);
  const status = Atomics.load(statusView, 0);
  const result = headerView.getBigInt64(HttpfsOffsets.RESULT, true);
  const n = status === HttpfsStatus.ResponseReady && result > 0n ? Number(result) : 0;
  return {
    status,
    result,
    bytes: n > 0 ? payloadView.slice(0, n) : new Uint8Array(0),
  };
}

function createGatedRangeFetch(fileMap, gates = new Map()) {
  const requests = [];
  let inFlight = 0;
  const waiters = [];

  function notify() {
    for (let i = waiters.length - 1; i >= 0; i -= 1) {
      if (waiters[i].pred()) {
        const w = waiters.splice(i, 1)[0];
        w.resolve();
      }
    }
  }

  function waitForInFlight(target, timeoutMs = 3000) {
    if (inFlight >= target) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const t = setTimeout(
        () => reject(new Error(`Timed out waiting for ${target} in-flight fetches (got ${inFlight})`)),
        timeoutMs,
      );
      waiters.push({
        pred: () => inFlight >= target,
        resolve: () => {
          clearTimeout(t);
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
    requests.push({ url: urlStr, method, range: rangeHeader });

    if (urlStr.endsWith('data-manifest.json') || urlStr.endsWith('bootset.json')) {
      return {
        ok: false,
        status: 404,
        headers: new Map(),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
        async json() {
          return null;
        },
      };
    }

    const bytes = fileMap.get(urlStr);
    if (!bytes) {
      return {
        ok: false,
        status: 404,
        headers: new Map(),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    if (method === 'HEAD') {
      const gate = gates.get(`HEAD:${urlStr}`);
      if (gate) {
        inFlight += 1;
        notify();
        try {
          await gate.promise;
        } finally {
          inFlight -= 1;
        }
      }
      return {
        ok: true,
        status: 200,
        headers: new Map([['Content-Length', String(bytes.byteLength)]]),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    const gate = gates.get(urlStr);
    inFlight += 1;
    notify();
    try {
      if (gate) {
        await gate.promise;
      }
      let start = 0;
      let end = bytes.byteLength - 1;
      let status = 200;
      if (rangeHeader) {
        const m = /^bytes=(\d+)-(\d*)$/.exec(String(rangeHeader));
        if (m) {
          start = Number(m[1]);
          end = m[2] ? Math.min(Number(m[2]), bytes.byteLength - 1) : bytes.byteLength - 1;
          status = 206;
        }
      }
      if (start >= bytes.byteLength) {
        return {
          ok: false,
          status: 416,
          headers: new Map([['Content-Range', `bytes */${bytes.byteLength}`]]),
          async arrayBuffer() {
            return new ArrayBuffer(0);
          },
        };
      }
      const slice = bytes.slice(start, end + 1);
      return {
        ok: true,
        status,
        headers: new Map([
          ['Content-Range', `bytes ${start}-${end}/${bytes.byteLength}`],
          ['Content-Length', String(slice.byteLength)],
        ]),
        async arrayBuffer() {
          return slice.buffer.slice(slice.byteOffset, slice.byteOffset + slice.byteLength);
        },
      };
    } finally {
      inFlight -= 1;
    }
  }

  return { fetchImpl, requests, waitForInFlight };
}

// ---------------------------------------------------------------------------
// 1. 8-lane HTTPFS pool: slow async lanes never head-of-line block sync hits
// ---------------------------------------------------------------------------

test('8-lane HTTPFS pool: slow async fetches on lanes 0..2 never head-of-line block sync fast-path hits on lanes 3..7', async () => {
  const warmRpf = makePatternBytes(32 * 1024, 0x31);
  const warmBin = makePatternBytes(16 * 1024, 0x52);
  const slowA = makePatternBytes(16 * 1024, 0x71);
  const slowB = makePatternBytes(16 * 1024, 0x72);
  const slowC = makePatternBytes(8 * 1024, 0x73);

  const gateA = createDeferred();
  const gateB = createDeferred();
  const gateC = createDeferred();
  const gates = new Map([
    ['/game/slow_a.rpf', gateA],
    ['/game/slow_b.rpf', gateB],
    ['/data/slow_c.dat', gateC],
  ]);

  const mock = createGatedRangeFetch(
    new Map([
      ['/game/warm.rpf', warmRpf],
      ['/data/warm.dat', warmBin],
      ['/game/slow_a.rpf', slowA],
      ['/game/slow_b.rpf', slowB],
      ['/data/slow_c.dat', slowC],
    ]),
    gates,
  );

  const controller = new IoWorkerController({
    dataBase: '/data/',
    gameBase: '/game/',
    fetchImpl: mock.fetchImpl,
    slabSize: 16 * 1024,
    slabMaxBytes: 256 * 1024,
    prefetchAheadSlabs: 0,
    chunkSize: 4096,
    maxBytes: 64 * 1024,
    opfsDir: null,
    opfsL2Enabled: false,
  });

  await controller.init({ dataBase: '/data/', gameBase: '/game/', opfsDir: null, opfsL2Enabled: false });

  // Pre-warm warm.rpf (ImmutableHttpfsCache) and warm.dat (RangeCache).
  await controller.immutableCache.read('/game/warm.rpf', 0, warmRpf.byteLength);
  await controller.rangeCache.read('warm.dat', 0, warmBin.byteLength);

  const sabs = createHttpfsMailboxPool(8, 16 * 1024);
  await controller.attachMailboxPool(sabs, { probeOnOpen: false });
  const laneClients = sabs.map((sab) => new HttpfsMailboxClient(sab));

  try {
    const hWarmRpf = await laneClients[3].openAsync('game/warm.rpf');
    const hWarmBin = await laneClients[4].openAsync('warm.dat');
    const hSlowA = await laneClients[0].openAsync('game/slow_a.rpf');
    const hSlowB = await laneClients[1].openAsync('game/slow_b.rpf');
    const hSlowC = await laneClients[2].openAsync('slow_c.dat');
    assert.ok(hWarmRpf > 0 && hWarmBin > 0 && hSlowA > 0 && hSlowB > 0 && hSlowC > 0);

    // Park lanes 0, 1, 2 on gated slow async network fetches.
    const outSlowA = new Uint8Array(4096);
    const outSlowB = new Uint8Array(4096);
    const outSlowC = new Uint8Array(2048);
    let slowCompletedCount = 0;
    const slowPromises = [
      laneClients[0].readAsync(hSlowA, 0n, outSlowA, 4096).then((n) => {
        slowCompletedCount += 1;
        return n;
      }),
      laneClients[1].readAsync(hSlowB, 0n, outSlowB, 4096).then((n) => {
        slowCompletedCount += 1;
        return n;
      }),
      laneClients[2].readAsync(hSlowC, 0n, outSlowC, 2048).then((n) => {
        slowCompletedCount += 1;
        return n;
      }),
    ];

    await mock.waitForInFlight(3);
    assert.equal(controller.activeLiveReads, 3, '3 slow lanes must be tracked as active live reads');

    // While lanes 0..2 are parked on slow network fetches, hammer lanes 3..7 with 40 concurrent
    // warm sync reads, stats, and opens — ALL must complete with 0 slow completions yet and 0 slices!
    const origSlice = Uint8Array.prototype.slice;
    let sliceCalls = 0;
    const syncHitsBefore = controller.getStats().syncFastPathHits;
    const asyncHitsBefore = controller.getStats().mailbox.asyncPathHits;

    Uint8Array.prototype.slice = function countSlice(...args) {
      sliceCalls += 1;
      return origSlice.apply(this, args);
    };
    try {
      const fastTasks = [];
      for (let round = 0; round < 8; round += 1) {
        const dst3 = new Uint8Array(2048);
        const dst4 = new Uint8Array(2048);
        const dst5 = new Uint8Array(1024);
        const off3 = round * 1024;
        const off4 = round * 512;
        fastTasks.push(
          laneClients[3].readAsync(hWarmRpf, BigInt(off3), dst3, 2048).then((n) => {
            assert.equal(n, 2048);
            assert.deepEqual(dst3, warmRpf.subarray(off3, off3 + 2048));
          }),
          laneClients[4].readAsync(hWarmBin, BigInt(off4), dst4, 2048).then((n) => {
            assert.equal(n, 2048);
            assert.deepEqual(dst4, warmBin.subarray(off4, off4 + 2048));
          }),
          laneClients[5].readAsync(hWarmRpf, BigInt(off3 + 128), dst5, 1024).then((n) => {
            assert.equal(n, 1024);
            assert.deepEqual(dst5, warmRpf.subarray(off3 + 128, off3 + 128 + 1024));
          }),
          laneClients[6].statAsync('game/warm.rpf').then((sz) => {
            assert.equal(sz, warmRpf.byteLength);
          }),
          laneClients[7].openAsync('game/warm.rpf').then(async (fd) => {
            assert.ok(fd > 0);
            assert.equal(await laneClients[7].closeAsync(fd), true);
          }),
        );
      }
      await Promise.all(fastTasks);
    } finally {
      Uint8Array.prototype.slice = origSlice;
    }

    assert.equal(slowCompletedCount, 0, 'Fast sibling lanes must finish while slow lanes are still gated');
    assert.equal(sliceCalls, 0, 'Sync fast-path hits must perform zero Uint8Array.prototype.slice() calls');
    const midStats = controller.getStats();
    assert.ok(
      midStats.syncFastPathHits - syncHitsBefore >= 48,
      `Expected >= 48 syncFastPathHits (reads+stats+opens+closes), got ${midStats.syncFastPathHits - syncHitsBefore}`,
    );
    assert.equal(
      midStats.mailbox.asyncPathHits,
      asyncHitsBefore,
      'Zero warm fast-path reads/stats/opens/closes may enter async mailbox path',
    );

    // Release slow lanes and verify exact payloads and activeLiveReads === 0.
    gateA.resolve();
    gateB.resolve();
    gateC.resolve();
    const [nA, nB, nC] = await Promise.all(slowPromises);
    assert.equal(nA, 4096);
    assert.equal(nB, 4096);
    assert.equal(nC, 2048);
    assert.deepEqual(outSlowA, slowA.subarray(0, 4096));
    assert.deepEqual(outSlowB, slowB.subarray(0, 4096));
    assert.deepEqual(outSlowC, slowC.subarray(0, 2048));
    assert.equal(controller.activeLiveReads, 0, 'activeLiveReads must return to 0 after slow lanes complete');
  } finally {
    gateA.resolve();
    gateB.resolve();
    gateC.resolve();
    await controller.destroy();
  }
});

// ---------------------------------------------------------------------------
// 2. Zero-alloc synchronous _dispatchOnce for Open, Stat (pos & neg), Read, Write fast-fail, and sync readInto
// ---------------------------------------------------------------------------

test('Zero-alloc sync fast-path: _dispatchOnce returns strictly boolean true (no Promise) for cached Open, Stat (incl. 404 neg-cache), Read, Write fast-fail, and sync readInto', async () => {
  const rpfBytes = makePatternBytes(8192, 0x41);
  const pgimBytes = makePatternBytes(4096, 0x62);
  const mock = createGatedRangeFetch(
    new Map([
      ['/game/cached.rpf', rpfBytes],
      ['/boot/app.pgim', pgimBytes],
    ]),
  );

  const controller = new IoWorkerController({
    dataBase: '/data/',
    bootBase: '/boot/',
    gameBase: '/game/',
    fetchImpl: mock.fetchImpl,
    slabSize: 4096,
    slabMaxBytes: 64 * 1024,
    prefetchAheadSlabs: 0,
    opfsDir: null,
    opfsL2Enabled: false,
  });
  await controller.init({
    dataBase: '/data/',
    bootBase: '/boot/',
    gameBase: '/game/',
    opfsDir: null,
    opfsL2Enabled: false,
  });

  // Prime ImmutableHttpfsCache positive & negative caches.
  await controller.immutableCache.read('/game/cached.rpf', 0, rpfBytes.byteLength);
  const negOpen = await controller.immutableCache.open('/game/missing_opt.rpf');
  assert.equal(negOpen.ok, false);
  assert.equal(negOpen.errno, -2);

  // Prime whole-file .pgim buffer.
  const pgimFd = await controller.openHandle('boot/app.pgim');
  assert.ok(pgimFd > 0);

  const sab = createHttpfsMailboxBuffer(8192);
  const { IoWorkerMailboxHost, hostOptions } = controller._createMailboxHostBinding(mailboxMod, {
    probeOnOpen: true,
  });
  const host = new IoWorkerMailboxHost(sab, hostOptions);
  const enc = new TextEncoder();

  try {
    // 1. Cached ImmutableHttpfsCache Open -> strictly synchronous boolean true!
    const openPath = enc.encode('game/cached.rpf');
    submitRawOp(sab, HttpfsOp.Open, -1, 0n, BigInt(openPath.byteLength), openPath);
    assert.strictEqual(host._dispatchOnce(), true, 'Cached metadata Open must be strictly synchronous');
    const openResp = readRawResponse(sab);
    assert.equal(openResp.status, HttpfsStatus.ResponseReady);
    const rpfFd = Number(openResp.result);
    assert.ok(rpfFd > 0);

    // 2. Negative-cached ImmutableHttpfsCache Open -> strictly synchronous ENOENT (-2)!
    const negPath = enc.encode('game/missing_opt.rpf');
    submitRawOp(sab, HttpfsOp.Open, -1, 0n, BigInt(negPath.byteLength), negPath);
    assert.strictEqual(host._dispatchOnce(), true, 'Negative-cached Open must be strictly synchronous');
    assert.equal(readRawResponse(sab).result, -2n);

    // 3. Negative-cached ImmutableHttpfsCache Stat -> strictly synchronous ENOENT (-2) and counts as statHit!
    const statHitsBeforeNeg = controller.getStats().statHits;
    submitRawOp(sab, HttpfsOp.Stat, -1, 0n, BigInt(negPath.byteLength), negPath);
    assert.strictEqual(host._dispatchOnce(), true, 'Negative-cached Stat must be strictly synchronous');
    assert.equal(readRawResponse(sab).result, -2n);
    assert.equal(controller.getStats().statHits, statHitsBeforeNeg + 1);

    // 4. Warm ImmutableHttpfsCache Read (tryReadIntoSync) -> strictly synchronous!
    submitRawOp(sab, HttpfsOp.Read, rpfFd, 100n, 512n);
    assert.strictEqual(host._dispatchOnce(), true, 'Warm tryReadIntoSync must be strictly synchronous');
    const readResp = readRawResponse(sab);
    assert.equal(readResp.status, HttpfsStatus.ResponseReady);
    assert.equal(readResp.result, 512n);
    assert.deepEqual(readResp.bytes, rpfBytes.subarray(100, 612));

    // 5. Warm whole-file .pgim Read -> strictly synchronous!
    submitRawOp(sab, HttpfsOp.Read, pgimFd, 64n, 256n);
    assert.strictEqual(host._dispatchOnce(), true, 'Whole-file read must be strictly synchronous');
    assert.deepEqual(readRawResponse(sab).bytes, pgimBytes.subarray(64, 320));

    // 6. Invalid & read-only HTTPFS_OP_WRITE -> strictly synchronous fast-fail (-9 / -30)!
    submitRawOp(sab, HTTPFS_OP_WRITE, 99999, 0n, 16n, new Uint8Array(16));
    assert.strictEqual(host._dispatchOnce(), true, 'Invalid-handle write must fast-fail synchronously');
    assert.equal(readRawResponse(sab).result, -9n);

    submitRawOp(sab, HTTPFS_OP_WRITE, rpfFd, 0n, 16n, new Uint8Array(16));
    assert.strictEqual(host._dispatchOnce(), true, 'Read-only handle write must fast-fail synchronously');
    assert.equal(readRawResponse(sab).result, -30n);

    // 7. Synchronous (non-thenable) mock readInto must NOT throw TypeError or leak activeLiveReads!
    const origImm = controller.immutableCache;
    controller.immutableCache = {
      tryReadIntoSync: () => -1,
      getFileSize: () => 64,
      readInto: (_url, _off, len, dst, dstOff) => {
        dst.fill(0xab, dstOff, dstOff + Math.min(len, 32));
        return Math.min(len, 32);
      },
    };
    submitRawOp(sab, HttpfsOp.Read, rpfFd, 0n, 32n);
    assert.strictEqual(host._dispatchOnce(), true, 'Sync non-thenable readInto must complete synchronously');
    const syncIntoResp = readRawResponse(sab);
    assert.equal(syncIntoResp.status, HttpfsStatus.ResponseReady);
    assert.equal(syncIntoResp.result, 32n);
    assert.equal(syncIntoResp.bytes[0], 0xab);
    assert.equal(controller.activeLiveReads, 0, 'activeLiveReads must remain 0 after sync readInto');
    controller.immutableCache = origImm;

    assert.equal(host.getStats().asyncPathHits, 0, 'Every operation above must stay on sync fast path');
  } finally {
    await host.destroy();
    await controller.destroy();
  }
});

// ---------------------------------------------------------------------------
// 3. OPFS L2 setActiveReadCount strictly balanced across errors, aborts, and mid-flight teardown
// ---------------------------------------------------------------------------

test('OPFS L2 setActiveReadCount stays strictly balanced across errors, aborts, sync throws, and mid-flight detach/destroy', async () => {
  const countHistory = [];
  let busyCallback = null;

  const gate = createDeferred();
  const hangReached = createDeferred();
  const controller = new IoWorkerController({
    dataBase: '/data/',
    gameBase: '/game/',
    fetchImpl: async (url) => {
      if (String(url).includes('fail500')) {
        return {
          ok: false,
          status: 500,
          headers: new Map(),
          async arrayBuffer() {
            return new ArrayBuffer(0);
          },
        };
      }
      if (String(url).includes('throw_net')) {
        throw new Error('ECONNRESET simulated');
      }
      if (String(url).includes('hang_rpf')) {
        hangReached.resolve();
        await gate.promise;
        return {
          ok: true,
          status: 206,
          headers: new Map([['Content-Range', 'bytes 0-15/16']]),
          async arrayBuffer() {
            return new Uint8Array(16).buffer;
          },
        };
      }
      return {
        ok: false,
        status: 404,
        headers: new Map(),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    },
    opfsDir: null,
    opfsL2Enabled: false,
  });

  await controller.init({ dataBase: '/data/', gameBase: '/game/', opfsDir: null, opfsL2Enabled: false });
  const realStore = controller.immutableCache._opfsStore;
  const origSetActive = realStore.setActiveReadCount.bind(realStore);
  const origSetBusy = realStore.setReadBusyCallback.bind(realStore);
  realStore.setActiveReadCount = (n) => {
    countHistory.push(n);
    return origSetActive(n);
  };
  realStore.setReadBusyCallback = (fn) => {
    busyCallback = fn;
    return origSetBusy(fn);
  };
  controller._bindOpfsReadPriority(controller.immutableCache);
  assert.equal(typeof busyCallback, 'function');

  // A. read() error, network throw, and pre-aborted signal.
  await assert.rejects(() => controller.read('fail500.bin', 0, 64));
  assert.equal(controller.activeLiveReads, 0);
  await assert.rejects(() => controller.read('throw_net.bin', 0, 64));
  assert.equal(controller.activeLiveReads, 0);

  const ac = new AbortController();
  ac.abort('cancelled');
  await assert.rejects(() => controller.read('any.bin', 0, 64, { signal: ac.signal }));
  assert.equal(controller.activeLiveReads, 0);

  // B. readBatch() with failFast rejection.
  await assert.rejects(() =>
    controller.readBatch([{ path: 'fail500.bin', offset: 0, length: 64 }], { failFast: true }),
  );
  assert.equal(controller.activeLiveReads, 0);

  // C. statHandle() network error.
  assert.equal(await controller.statHandle('throw_net.bin'), -5);
  assert.equal(controller.activeLiveReads, 0);

  // D. Mailbox host async readInto throwing synchronously & rejecting asynchronously.
  const sab = createHttpfsMailboxBuffer(4096);
  await controller.attachMailbox(sab, { probeOnOpen: false });
  const client = new HttpfsMailboxClient(sab);
  const fdErr = await client.openAsync('game/throw_net.rpf');
  assert.ok(fdErr > 0);
  assert.equal(await client.readAsync(fdErr, 0n, new Uint8Array(32), 32), -5);
  assert.equal(controller.activeLiveReads, 0);

  // Sync throw inside readInto.
  const realReadInto = controller.immutableCache.readInto.bind(controller.immutableCache);
  controller.immutableCache.readInto = () => {
    throw new Error('sync boom');
  };
  assert.equal(await client.readAsync(fdErr, 0n, new Uint8Array(32), 32), -5);
  assert.equal(controller.activeLiveReads, 0);
  controller.immutableCache.readInto = realReadInto;

  // E. Mid-flight detachMailbox while a slow lane read is still pending, followed by a new live read,
  //    then resolving the OLD stale promise: must NOT decrement the new epoch or clobber Shutdown!
  const fdHang = await client.openAsync('game/hang_rpf.rpf');
  assert.ok(fdHang > 0);
  const hangPromise = client.readAsync(fdHang, 0n, new Uint8Array(16), 16);
  await hangReached.promise;
  assert.equal(controller.activeLiveReads, 1);
  assert.equal(busyCallback(), true);

  await controller.detachMailbox();
  assert.equal(controller.activeLiveReads, 0, 'detachMailbox must reset activeLiveReads to 0');
  assert.equal(busyCallback(), false);
  const statusView = new Int32Array(sab, 0, 1);
  assert.equal(Atomics.load(statusView, 0), HttpfsStatus.Shutdown);
  await hangPromise; // Resolves cleanly to -1 on Shutdown.

  // Start a fresh epoch read before resolving the old stale network gate.
  const newEpoch = controller._beginLiveRead();
  assert.equal(controller.activeLiveReads, 1);
  gate.resolve();
  await new Promise((r) => setTimeout(r, 15));

  assert.equal(
    controller.activeLiveReads,
    1,
    'Stale promise completion from detached epoch must NOT decrement new epoch activeLiveReads',
  );
  assert.equal(
    Atomics.load(statusView, 0),
    HttpfsStatus.Shutdown,
    'Stale promise completion must NOT overwrite HttpfsStatus.Shutdown in detached SAB',
  );
  controller._endLiveRead(newEpoch);
  assert.equal(controller.activeLiveReads, 0);
  assert.equal(countHistory[countHistory.length - 1], 0, 'OPFS L2 must be notified count=0');

  await controller.destroy();
  assert.equal(busyCallback, null, 'destroy() must unbind OPFS L2 readBusyCallback');
});

// ---------------------------------------------------------------------------
// 4. Bounded handles (EMFILE & int32 wrap), whole-file aggregate cap, stat/neg-stat cache & coalescing
// ---------------------------------------------------------------------------

test('Bounded handle table (EMFILE + int32 wrap), concurrent wholeFileTotalMaxBytes cap, and bounded coalesced stat/negative caches', async () => {
  let clock = 1000;
  let bodyCancels = 0;
  const headGate = createDeferred();
  let headCalls = 0;
  const pgimA = makePatternBytes(60 * 1024, 0x11);
  const pgimB = makePatternBytes(60 * 1024, 0x22);
  const pgimGateA = createDeferred();
  const pgimGateB = createDeferred();

  const controller = new IoWorkerController({
    dataBase: '/data/',
    bootBase: '/boot/',
    maxOpenHandles: 3,
    statCacheMaxEntries: 2,
    negativeStatCacheMaxEntries: 2,
    negativeCacheTtlMs: 500,
    wholeFileMaxBytes: 64 * 1024,
    wholeFileTotalMaxBytes: 80 * 1024, // Only fits ONE of the two 60 KiB .pgim files!
    now: () => clock,
    opfsDir: null,
    opfsL2Enabled: false,
    fetchImpl: async (url, init = {}) => {
      const u = String(url);
      const method = (init.method || 'GET').toUpperCase();
      if (u === '/boot/a.pgim' || u === '/boot/b.pgim') {
        const bytes = u === '/boot/a.pgim' ? pgimA : pgimB;
        await (u === '/boot/a.pgim' ? pgimGateA.promise : pgimGateB.promise);
        return {
          ok: true,
          status: 206,
          headers: new Map([['Content-Range', `bytes 0-${bytes.byteLength - 1}/${bytes.byteLength}`]]),
          async arrayBuffer() {
            return bytes.slice().buffer;
          },
        };
      }
      if (u === '/data/coalesced.bin' && method === 'HEAD') {
        headCalls += 1;
        await headGate.promise;
        return {
          ok: true,
          status: 200,
          headers: new Map([['Content-Length', '12345']]),
          async arrayBuffer() {
            return new ArrayBuffer(0);
          },
        };
      }
      if (u.startsWith('/data/range_stat_') && method === 'HEAD') {
        // Omit Content-Length to trigger GET Range: bytes=0-0 + body.cancel().
        return { ok: true, status: 200, headers: new Map() };
      }
      if (u.startsWith('/data/range_stat_') && method === 'GET') {
        return {
          ok: true,
          status: 206,
          headers: new Map([['Content-Range', 'bytes 0-0/4096']]),
          body: {
            async cancel() {
              bodyCancels += 1;
            },
          },
          async arrayBuffer() {
            return new Uint8Array([0]).buffer;
          },
        };
      }
      return {
        ok: false,
        status: 404,
        headers: new Map(),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    },
  });

  await controller.init({
    dataBase: '/data/',
    bootBase: '/boot/',
    opfsDir: null,
    opfsL2Enabled: false,
  });

  try {
    // 1. Bounded open handle cap (-24 EMFILE) & int32 wrap safety.
    controller._nextHandle = 0x7fffffff;
    const h1 = await controller.openHandle('file1.bin', { probeOnOpen: false });
    const h2 = await controller.openHandle('file2.bin', { probeOnOpen: false });
    const h3 = await controller.openHandle('file3.bin', { probeOnOpen: false });
    assert.equal(h1, 0x7fffffff);
    assert.equal(h2, 1, 'Handle ID must wrap cleanly to 1 instead of overflowing int32 negative');
    assert.equal(h3, 2);
    assert.equal(
      await controller.openHandle('file4.bin', { probeOnOpen: false }),
      -24,
      'Exceeding maxOpenHandles must return -24 (EMFILE)',
    );
    assert.equal(controller._handles.size, 3);
    assert.equal(controller.closeHandle(h1), true);
    assert.equal(controller.closeHandle(h2), true);
    assert.equal(controller.closeHandle(h3), true);

    // 2. Concurrent whole-file opens strictly enforce aggregate wholeFileTotalMaxBytes (80 KiB).
    const openA = controller.openHandle('boot/a.pgim');
    const openB = controller.openHandle('boot/b.pgim');
    pgimGateA.resolve();
    pgimGateB.resolve();
    const [fdA, fdB] = await Promise.all([openA, openB]);
    assert.ok(fdA > 0 && fdB > 0);
    const activeWholeBytes = controller._getActiveWholeFileBytes();
    assert.ok(
      activeWholeBytes <= 80 * 1024,
      `Aggregate whole-file bytes (${activeWholeBytes}) must never exceed wholeFileTotalMaxBytes (81920)`,
    );
    assert.equal(controller.getStats().wholeFileCache.fallbacks >= 1, true);
    controller.closeHandle(fdA);
    controller.closeHandle(fdB);

    // 3. 8 concurrent statHandle probes for the same uncached non-immutable URL coalesce into 1 HEAD.
    const concurrentStats = Array.from({ length: 8 }, () => controller.statHandle('coalesced.bin'));
    headGate.resolve();
    const statResults = await Promise.all(concurrentStats);
    assert.deepEqual(statResults, [12345, 12345, 12345, 12345, 12345, 12345, 12345, 12345]);
    assert.equal(headCalls, 1, '8 concurrent statHandle probes must coalesce into 1 HEAD request');
    // Subsequent stat hits bounded positive statCache synchronously!
    assert.strictEqual(controller.statHandle('coalesced.bin'), 12345);
    assert.equal(headCalls, 1);

    // 4. Bounded positive statCache (max 2) + stream body.cancel() on Range header probe.
    assert.equal(await controller.statHandle('range_stat_1.bin'), 4096);
    assert.equal(await controller.statHandle('range_stat_2.bin'), 4096);
    assert.equal(controller._statCache.size, 2, '_statCache must stay bounded at statCacheMaxEntries');
    assert.equal(bodyCancels, 2, 'Early Range stat return must cancel response body stream');

    // 5. Bounded negative stat cache (max 2) + TTL expiry.
    assert.equal(await controller.statHandle('missing_1.bin'), -2);
    assert.equal(await controller.statHandle('missing_2.bin'), -2);
    assert.equal(await controller.statHandle('missing_3.bin'), -2);
    assert.equal(controller._negativeStatCache.size, 2, '_negativeStatCache must stay bounded at max entries');
    // Synchronous hit before TTL expiry.
    assert.strictEqual(controller.statHandle('missing_3.bin'), -2);
    // Advance clock past TTL -> expires cleanly.
    clock += 600;
    assert.equal(controller._getNegativeStatCache('/data/missing_3.bin'), null);
  } finally {
    await controller.destroy();
  }
});

// ---------------------------------------------------------------------------
// 5. BCPack table path validation & traversal rejection
// ---------------------------------------------------------------------------

test('BCPack tables path sanitization rejects traversal, schemes, query strings, and non-.pg6bcpak redirects with 0 fetches', async () => {
  assert.equal(sanitizeBcpackTablesPath('/data/custom.pg6bcpak'), '/data/custom.pg6bcpak');
  assert.equal(sanitizeBcpackTablesPath('boot/alt.PG6BCPAK'), 'boot/alt.PG6BCPAK');
  for (const unsafe of [
    '',
    '   ',
    '../escape.pg6bcpak',
    '/data/../escape.pg6bcpak',
    '/data/%2e%2e/escape.pg6bcpak',
    '/data/sub/%2e%2e%2fescape.pg6bcpak',
    'https://evil.example/t.pg6bcpak',
    '//evil.example/t.pg6bcpak',
    'rpf://archive.rpf/t.pg6bcpak',
    'C:\\tables.pg6bcpak',
    '/data/secret.json',
    '/data/a.pg6bcpak?x=1',
    '/data/a.pg6bcpak#frag',
    '/data/a\0b.pg6bcpak',
    '/data/a%ZZ.pg6bcpak',
  ]) {
    assert.equal(sanitizeBcpackTablesPath(unsafe), null, `Must reject ${JSON.stringify(unsafe)}`);
  }

  let fetchCalls = 0;
  const controller = new IoWorkerController({
    dataBase: '/data/',
    bootBase: '/boot/',
    bcpackTables: '../secret.pg6bcpak',
    opfsDir: null,
    opfsL2Enabled: false,
    fetchImpl: async () => {
      fetchCalls += 1;
      throw new Error('fetch must never be called for rejected BCPack paths');
    },
  });

  // Constructor-configured traversal override fails cleanly with -22 (EINVAL) and 0 fetches.
  assert.equal(await controller.openHandle('/data/bcpack.pg6bcpak'), -22);
  assert.equal(controller.statHandle('/data/bcpack.pg6bcpak'), -22);

  // Direct mutation to scheme or non-.pg6bcpak redirect also blocked with -22 and 0 fetches.
  controller.bcpackTables = 'https://evil.example/steal.pg6bcpak';
  assert.equal(await controller.openHandle('/data/bcpack.pg6bcpak'), -22);
  controller.bcpackTables = '/data/secret.json';
  assert.equal(await controller.openHandle('/data/bcpack.pg6bcpak'), -22);
  assert.equal(controller.statHandle('/data/bcpack.pg6bcpak'), -22);
  assert.equal(fetchCalls, 0);

  await controller.destroy();
});

// ---------------------------------------------------------------------------
// 6. Clean reset() / destroy() teardown, SAB dump payload copy, classic Worker VM, Node 20/24 compat
// ---------------------------------------------------------------------------

test('reset() and destroy() perform full teardown, SAB-backed dump write copies safely, and classic Worker VM + Node 20/24 compat hold', async () => {
  // Verify exported bounds constants exist.
  assert.equal(DEFAULT_MAX_OPEN_HANDLES, 4096);
  assert.equal(DEFAULT_MAX_MOUNTED_ARCHIVES, 512);
  assert.equal(DEFAULT_STAT_CACHE_MAX_ENTRIES, 1024);
  assert.equal(DEFAULT_NEGATIVE_STAT_CACHE_MAX_ENTRIES, 512);

  // Verify no unguarded Node 21+-only .detached/.transfer( or .unref( in web/workers/io_worker.js.
  const src = fs.readFileSync(path.join(repoRoot, 'web', 'workers', 'io_worker.js'), 'utf8');
  assert.equal(/\.detached\b|\.transfer\s*\(|\.unref\s*\(/.test(src), false);

  // SAB-backed Uint8Array passed to writeDump must be copied onto a plain ArrayBuffer before fetch().
  let postedBody = null;
  const controller = new IoWorkerController({
    dataBase: '/data/',
    allowDumpWrites: true,
    dumpEndpoint: '/__pg6_dump/',
    opfsDir: null,
    opfsL2Enabled: false,
    fetchImpl: async (_url, init = {}) => {
      postedBody = init.body;
      return { ok: true, status: 200, headers: new Map() };
    },
  });
  await controller.init({ dataBase: '/data/', opfsDir: null, opfsL2Enabled: false });

  const shared = new SharedArrayBuffer(32);
  const sharedView = new Uint8Array(shared);
  sharedView.set([1, 2, 3, 4, 5, 6, 7, 8]);
  await controller.writeDump('/pg6_dump/sab_test.bin', sharedView);
  assert.ok(postedBody instanceof Uint8Array);
  assert.equal(
    postedBody.buffer instanceof SharedArrayBuffer,
    false,
    'writeDump must never pass a SharedArrayBuffer-backed Uint8Array to fetch body',
  );
  assert.deepEqual(Array.from(postedBody.subarray(0, 8)), [1, 2, 3, 4, 5, 6, 7, 8]);

  // Attach 8-lane pool, open a handle, then verify reset() and destroy().
  const sabs = createHttpfsMailboxPool(8, 4096);
  await controller.attachMailboxPool(sabs, { probeOnOpen: false });
  const fd = await controller.openHandle('some.bin', { probeOnOpen: false });
  assert.ok(fd > 0);
  assert.equal(controller.getStats().openHandles, 1);

  controller.reset();
  assert.equal(controller.destroyed, false);
  assert.equal(controller.getStats().openHandles, 0);
  assert.equal(controller.activeLiveReads, 0);
  assert.equal(controller.mailboxLanes, 8, 'reset() preserves attached mailbox while clearing handles/caches');

  await controller.destroy();
  assert.equal(controller.destroyed, true);
  assert.equal(controller.mailboxLanes, 0);
  assert.equal(controller.mailboxHost, null);
  assert.equal(controller.immutableCache, null);
  assert.equal(controller.rangeCache, null);
  assert.equal(controller.scheduler, null);
  assert.equal(controller.activeLiveReads, 0);

  // Classic Web Worker VM (importScripts) handles { init, attachMailboxPool, reset, destroy } messages cleanly.
  const posted = [];
  const workerDir = path.join(repoRoot, 'web', 'workers');
  const vmGlobal = {
    console,
    setTimeout,
    clearTimeout,
    Promise,
    TextEncoder,
    TextDecoder,
    Uint8Array,
    Int32Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    URL,
    AbortController,
    performance,
    postMessage: (msg) => posted.push(msg),
    importScripts: (...urls) => {
      for (const u of urls) {
        const filePath = path.join(workerDir, u.replace(/^\.\//, ''));
        vm.runInContext(fs.readFileSync(filePath, 'utf8'), ctx, { filename: u });
      }
    },
  };
  vmGlobal.self = vmGlobal;
  vmGlobal.globalThis = vmGlobal;
  const ctx = vm.createContext(vmGlobal);
  vm.runInContext(src, ctx, { filename: 'io_worker.js' });

  assert.equal(typeof vmGlobal.PlayGta6IoWorker.sanitizeBcpackTablesPath, 'function');
  const vmSabs = createHttpfsMailboxPool(8, 4096);
  await vmGlobal.onmessage({
    data: { init: true, dataBase: '/data/', opfsDir: null, opfsL2Enabled: false, mailboxSabs: vmSabs },
  });
  await vmGlobal.onmessage({ data: { reset: true, id: 101 } });
  await vmGlobal.onmessage({ data: { destroy: true, id: 102 } });

  assert.equal(posted.some((m) => m && m.ready === true), true);
  assert.equal(posted.some((m) => m && m.id === 101 && m.reset === true), true);
  assert.equal(posted.some((m) => m && m.id === 102 && m.destroyed === true), true);
  assert.equal(vmGlobal.PlayGta6IoWorker.getDefaultController().destroyed, true);
});
