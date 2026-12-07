import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const opfsMod = require('../web/workers/io_opfs_store.js');

const {
  IoOpfsStore,
  DEFAULT_OPFS_L2_WRITE_IDLE_DEBOUNCE_MS,
  DEFAULT_OPFS_L2_LOOPBACK_MIN_UNIT_BYTES,
  isLoopbackHostname,
  isWorldStreamingOpfsL2Path,
  buildFileFingerprint,
  opfsL2RangeFileName,
} = opfsMod;

function makeBytes(len, seed = 1) {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) {
    out[i] = ((i * 29) + seed * 13) & 0xff;
  }
  return out;
}

function createInstrumentedSyncDir(options = {}) {
  const files = new Map();
  const counts = {
    getFileHandleRead: 0,
    getFileHandleWrite: 0,
    keysScans: 0,
    syncOpens: 0,
    syncWrites: 0,
    syncReads: 0,
    syncFlushes: 0,
    syncCloses: 0,
  };
  let writeGate = null;

  const dir = {
    files,
    counts,
    setWriteGate(promise) {
      writeGate = promise;
    },
    async *keys() {
      counts.keysScans += 1;
      for (const k of Array.from(files.keys())) {
        yield k;
      }
    },
    async removeEntry(name) {
      files.delete(name);
    },
    async getFileHandle(name, opts = {}) {
      const create = Boolean(opts && opts.create);
      if (create) {
        counts.getFileHandleWrite += 1;
        if (!files.has(name)) {
          files.set(name, new Uint8Array(0));
        }
      } else {
        counts.getFileHandleRead += 1;
        if (!files.has(name)) {
          const err = new Error(`NotFoundError: ${name}`);
          err.name = 'NotFoundError';
          throw err;
        }
      }
      return {
        async createSyncAccessHandle() {
          counts.syncOpens += 1;
          if (create && writeGate) {
            await writeGate;
          }
          let buf = (files.get(name) || new Uint8Array(0)).slice();
          let closed = false;
          return {
            getSize() {
              return buf.byteLength;
            },
            truncate(n) {
              buf = buf.slice(0, Math.max(0, n));
            },
            write(view, { at = 0 } = {}) {
              counts.syncWrites += 1;
              const src = view instanceof Uint8Array ? view : new Uint8Array(view);
              const end = at + src.byteLength;
              if (end > buf.byteLength) {
                const grown = new Uint8Array(end);
                grown.set(buf, 0);
                buf = grown;
              }
              buf.set(src, at);
              return src.byteLength;
            },
            read(view, { at = 0 } = {}) {
              counts.syncReads += 1;
              const n = Math.min(view.byteLength, Math.max(0, buf.byteLength - at));
              view.set(buf.subarray(at, at + n), 0);
              return n;
            },
            flush() {
              counts.syncFlushes += 1;
              files.set(name, buf.slice());
            },
            close() {
              if (!closed) {
                closed = true;
                counts.syncCloses += 1;
                if (options.commitOnClose !== false) {
                  files.set(name, buf.slice());
                }
              }
            },
          };
        },
      };
    },
  };
  return dir;
}

test('writeDirOnce skips syncHandle.flush() fsync barrier by default, persists via close(), validates length, and honors opt-in syncHandleFlushOnWrite', async () => {
  const dir = createInstrumentedSyncDir();
  const unitLen = 64 * 1024;
  const totalSize = 4 * unitLen;
  const fp = buildFileFingerprint(totalSize, '"etag-no-fsync"');
  const payload = makeBytes(unitLen, 0x21);

  const store = new IoOpfsStore({
    opfsDir: dir,
    getFileFingerprint: () => fp,
    getFileSize: () => totalSize,
    bypassSmallL2OnLoopback: false,
  });

  assert.equal(store.syncHandleFlushOnWrite, false);
  assert.equal(store.maybeWriteThrough('/game/shaders.rpf', 0, unitLen, payload), true);
  await store.flushWrites();

  assert.equal(dir.counts.syncWrites, 1, 'Expected SyncAccessHandle.write() to run');
  assert.equal(dir.counts.syncFlushes, 0, 'Rebuildable OPFS L2 writes must NOT call syncHandle.flush() fsync barrier by default');
  assert.equal(dir.counts.syncCloses, 1, 'SyncAccessHandle.close() must commit buffered bytes to OS cache');
  assert.equal(store.getStats().opfsL2Writes, 1);

  // Warm read validates exact byte length + fingerprint and returns byte-exact payload.
  const warm = await store.tryRead('/game/shaders.rpf', 0, unitLen, totalSize);
  assert.deepEqual(warm, payload);
  assert.equal(store.getStats().opfsL2Hits, 1);

  // Corrupt / truncated entry on disk (e.g. abrupt power loss) is cleanly rejected and invalidated.
  const fileName = opfsL2RangeFileName('game/shaders.rpf', 0, unitLen, fp);
  dir.files.set(fileName, payload.slice(0, 1234));
  const corrupt = await store.tryRead('/game/shaders.rpf', 0, unitLen, totalSize);
  assert.equal(corrupt, null, 'Truncated OPFS L2 cache entry must be rejected by exact length validation');
  await store.flushWrites();
  assert.ok(store.getStats().opfsL2Invalidations >= 1);
  store.destroy();

  // Opt-in syncHandleFlushOnWrite: true still invokes syncHandle.flush() when explicitly requested.
  const optInDir = createInstrumentedSyncDir();
  const optInStore = new IoOpfsStore({
    opfsDir: optInDir,
    getFileFingerprint: () => fp,
    syncHandleFlushOnWrite: true,
    bypassSmallL2OnLoopback: false,
  });
  assert.equal(optInStore.syncHandleFlushOnWrite, true);
  assert.equal(optInStore.maybeWriteThrough('/game/shaders.rpf', 0, unitLen, payload), true);
  await optInStore.flushWrites();
  assert.equal(optInDir.counts.syncFlushes, 1, 'Explicit syncHandleFlushOnWrite: true must invoke syncHandle.flush()');
  assert.equal(optInDir.counts.syncCloses, 1);
  optInStore.destroy();
});

test('readBusy strictly blocks all background OPFS L2 writes even at 100% queue overflow and halts chaining when reads resume mid-write', async () => {
  const dir = createInstrumentedSyncDir();
  const unitLen = 64 * 1024;
  const fp = buildFileFingerprint(32 * unitLen, '"etag-busy"');

  const store = new IoOpfsStore({
    opfsDir: dir,
    opfsL2Allowlist: isWorldStreamingOpfsL2Path,
    maxPendingOpfsL2Writes: 8,
    maxPendingOpfsL2WriteBytes: 8 * unitLen,
    maxOpfsL2WriteConcurrency: 4,
    writeIdleDebounceMs: 250,
    getFileFingerprint: () => fp,
    bypassSmallL2OnLoopback: false,
  });
  await store.warmIndex();

  // While live reads are active, enqueue 4 hot boot chunks + 16 cold world chunks (well past 100% cap).
  store.setActiveReadCount(3);
  for (let i = 0; i < 4; i += 1) {
    store.maybeWriteThrough('/game/shaders.rpf', i * unitLen, unitLen, makeBytes(unitLen, 10 + i));
  }
  for (let i = 0; i < 16; i += 1) {
    store.maybeWriteThrough('/game/levels/vice.rpf', i * unitLen, unitLen, makeBytes(unitLen, 50 + i));
  }
  await new Promise((r) => setTimeout(r, 15));

  assert.equal(dir.counts.getFileHandleWrite, 0, 'ZERO OPFS writes may start while live reads are active');
  assert.equal(store.activeWriteCount, 0);
  assert.ok(store.pendingWriteCount <= 8, 'Write queue count must stay bounded during busy overflow');
  assert.ok(store.queuedBytes <= 8 * unitLen, 'Write queue bytes must stay bounded during busy overflow');
  assert.ok(store.getStats().opfsL2WriteDrops >= 12, 'Overflow non-hot entries must be dropped cleanly');
  const hotQueued = Array.from(store._opfsL2WriteQueue.keys()).filter((k) =>
    k.startsWith('game/shaders.rpf::'),
  ).length;
  assert.equal(hotQueued, 4, 'All 4 hot shaders.rpf writes must remain protected during busy overflow');

  // Verify mid-flight write completion does NOT chain-start another write if live reads resume!
  let releaseFirst;
  dir.setWriteGate(
    new Promise((r) => {
      releaseFirst = r;
    }),
  );
  store.setActiveReadCount(0);
  store.destroy();

  const chainDir = createInstrumentedSyncDir();
  let releaseGate;
  chainDir.setWriteGate(
    new Promise((r) => {
      releaseGate = r;
    }),
  );
  const chainStore = new IoOpfsStore({
    opfsDir: chainDir,
    opfsL2Allowlist: isWorldStreamingOpfsL2Path,
    maxOpfsL2WriteConcurrency: 1,
    writeIdleDebounceMs: 0,
    getFileFingerprint: () => fp,
    bypassSmallL2OnLoopback: false,
  });
  await chainStore.warmIndex();
  // Idle: first write starts immediately and parks on gate; second stays queued.
  chainStore.maybeWriteThrough('/game/shaders.rpf', 0, unitLen, makeBytes(unitLen, 1));
  chainStore.maybeWriteThrough('/game/shaders.rpf', unitLen, unitLen, makeBytes(unitLen, 2));
  await Promise.resolve();
  assert.equal(chainDir.counts.getFileHandleWrite, 1);
  assert.equal(chainStore.pendingWriteCount, 1);

  // Live read becomes active before first write finishes -> completion must NOT chain-start write #2!
  chainStore.setActiveReadCount(1);
  chainDir.setWriteGate(null);
  releaseGate();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(chainDir.counts.getFileHandleWrite, 1, 'In-flight write completion must not chain-start new writes while readBusy');
  assert.equal(chainStore.pendingWriteCount, 1);

  await chainStore.flushPendingWrites();
  assert.equal(chainDir.counts.getFileHandleWrite, 2);
  if (releaseFirst) releaseFirst();
  chainStore.destroy();
});

test('writeIdleDebounceMs suppresses NTFS bursts across short inter-batch gaps, resumes after true idle, flushes immediately on flushWrites, and clears cleanly on destroy()', async () => {
  assert.equal(DEFAULT_OPFS_L2_WRITE_IDLE_DEBOUNCE_MS, 250);

  const dir = createInstrumentedSyncDir();
  const unitLen = 64 * 1024;
  const fp = buildFileFingerprint(16 * unitLen, '"etag-debounce"');

  // 1. Rapid 5 ms gaps between active read bursts (< 50 ms debounce) must start ZERO writes!
  const store = new IoOpfsStore({
    opfsDir: dir,
    opfsL2Allowlist: isWorldStreamingOpfsL2Path,
    writeIdleDebounceMs: 50,
    getFileFingerprint: () => fp,
    bypassSmallL2OnLoopback: false,
  });
  await store.warmIndex();

  for (let batch = 0; batch < 4; batch += 1) {
    store.setActiveReadCount(2);
    store.maybeWriteThrough('/game/shaders.rpf', batch * unitLen, unitLen, makeBytes(unitLen, batch + 1));
    store.setActiveReadCount(0); // arms 50 ms idle debounce
    await new Promise((r) => setTimeout(r, 8));
    assert.equal(
      dir.counts.getFileHandleWrite,
      0,
      `Inter-batch 8 ms gap #${batch} must NOT trigger background OPFS writes before idle debounce expires`,
    );
  }
  assert.ok(store.getStats().opfsL2WriteIdleDefers >= 4);

  // Wait past 50 ms true idle -> debounced writes resume and drain automatically!
  await new Promise((r) => setTimeout(r, 85));
  assert.equal(dir.counts.getFileHandleWrite, 4, 'Queued writes must resume automatically after idle debounce window elapses');
  assert.equal(store.getStats().opfsL2Writes, 4);
  store.destroy();

  // 2. Explicit flushWrites() / flushPendingWrites() cancels long debounce timer and drains immediately!
  const fastDir = createInstrumentedSyncDir();
  const longDebounceStore = new IoOpfsStore({
    opfsDir: fastDir,
    writeIdleDebounceMs: 10000, // 10 seconds!
    getFileFingerprint: () => fp,
    bypassSmallL2OnLoopback: false,
  });
  longDebounceStore.setActiveReadCount(1);
  longDebounceStore.maybeWriteThrough('/game/shaders.rpf', 0, unitLen, makeBytes(unitLen, 7));
  longDebounceStore.setActiveReadCount(0);
  assert.equal(fastDir.counts.getFileHandleWrite, 0);

  const t0 = Date.now();
  await longDebounceStore.flushPendingWrites();
  const elapsedMs = Date.now() - t0;
  assert.equal(fastDir.counts.getFileHandleWrite, 1);
  assert.ok(elapsedMs < 500, `flushPendingWrites() must bypass 10s idle debounce immediately (took ${elapsedMs} ms)`);
  longDebounceStore.destroy();

  // 3. destroy() cancels pending idle debounce timer cleanly so no writes fire afterwards.
  const destroyDir = createInstrumentedSyncDir();
  const destroyStore = new IoOpfsStore({
    opfsDir: destroyDir,
    writeIdleDebounceMs: 20,
    getFileFingerprint: () => fp,
    bypassSmallL2OnLoopback: false,
  });
  destroyStore.setActiveReadCount(1);
  destroyStore.maybeWriteThrough('/game/shaders.rpf', 0, unitLen, makeBytes(unitLen, 9));
  destroyStore.setActiveReadCount(0);
  destroyStore.destroy();
  await new Promise((r) => setTimeout(r, 40));
  assert.equal(destroyDir.counts.getFileHandleWrite, 0, 'destroy() must cancel any pending idle debounce timer');
});

test('loopback fast-origin OPFS L2 bypass skips small (< 512 KiB) IPC on 127.0.0.1/localhost/::1 while keeping large slabs and remote origins cached', async () => {
  assert.equal(DEFAULT_OPFS_L2_LOOPBACK_MIN_UNIT_BYTES, 512 * 1024);
  assert.equal(isLoopbackHostname('127.0.0.1'), true);
  assert.equal(isLoopbackHostname('127.0.0.42'), true);
  assert.equal(isLoopbackHostname('localhost'), true);
  assert.equal(isLoopbackHostname('LOCALHOST'), true);
  assert.equal(isLoopbackHostname('::1'), true);
  assert.equal(isLoopbackHostname('[::1]'), true);
  assert.equal(isLoopbackHostname('play.example.com'), false);
  assert.equal(isLoopbackHostname('192.168.1.5'), false);
  assert.equal(isLoopbackHostname(''), false);
  assert.equal(isLoopbackHostname(null), false);

  const smallLen = 64 * 1024;
  const thresholdLen = 512 * 1024;
  const slabLen = 2 * 1024 * 1024;
  const totalSize = 8 * 1024 * 1024;
  const fp = buildFileFingerprint(totalSize, '"etag-loopback"');

  // A. Loopback origin (127.0.0.1, localhost, ::1): bypassSmallL2OnLoopback defaults to true.
  for (const host of ['127.0.0.1', 'localhost', '::1']) {
    const dir = createInstrumentedSyncDir();
    const store = new IoOpfsStore({
      opfsDir: dir,
      originHostname: host,
      getFileFingerprint: () => fp,
      getFileSize: () => totalSize,
    });
    assert.equal(store.bypassSmallL2OnLoopback, true, `Expected bypassSmallL2OnLoopback=true on ${host}`);

    // Small 64 KiB read & write: 0 OPFS IPC calls!
    const smallRead = await store.tryRead('/game/shaders.rpf', 0, smallLen, totalSize);
    assert.equal(smallRead, null);
    assert.equal(store.maybeWriteThrough('/game/shaders.rpf', 0, smallLen, makeBytes(smallLen, 1)), false);
    assert.equal(dir.counts.keysScans, 0, 'Loopback small read must skip OPFS directory scan');
    assert.equal(dir.counts.getFileHandleRead, 0, 'Loopback small read must make 0 OPFS read IPCs');
    assert.equal(dir.counts.getFileHandleWrite, 0, 'Loopback small write must make 0 OPFS write IPCs');
    assert.equal(store.getStats().opfsL2LoopbackBypasses, 2);

    // P1.1: /game/ archives bypass OPFS L2 for ALL unit sizes on loopback (including 512 KiB & 2 MiB slabs).
    const slabPayload = makeBytes(slabLen, 3);
    assert.equal(store.maybeWriteThrough('/game/shaders.rpf', 0, slabLen, slabPayload), false);
    assert.equal(store.maybeWriteThrough('/game/shaders.rpf', slabLen, thresholdLen, makeBytes(thresholdLen, 4)), false);
    assert.equal(await store.tryRead('/game/shaders.rpf', 0, slabLen, totalSize), null);
    assert.equal(store.getStats().opfsL2Writes, 0);

    // Non-/game/ allowlisted paths >= 512 KiB still cache in OPFS L2 on loopback.
    assert.equal(store.maybeWriteThrough('/shaders/shaders.rpf', 0, slabLen, slabPayload), true);
    assert.equal(store.maybeWriteThrough('/shaders/shaders.rpf', slabLen, thresholdLen, makeBytes(thresholdLen, 4)), true);
    await store.flushWrites();
    assert.equal(store.getStats().opfsL2Writes, 2);
    const warmSlab = await store.tryRead('/shaders/shaders.rpf', 0, slabLen, totalSize);
    assert.deepEqual(warmSlab, slabPayload);

    // Remote absolute URL even from a localhost page still caches small 64 KiB chunks!
    const remoteSmall = makeBytes(smallLen, 5);
    assert.equal(
      store.maybeWriteThrough('https://cdn.example.com/game/shaders.rpf', 0, smallLen, remoteSmall),
      true,
    );
    await store.flushWrites();
    const warmRemote = await store.tryRead('https://cdn.example.com/game/shaders.rpf', 0, smallLen, totalSize);
    assert.deepEqual(warmRemote, remoteSmall);
    store.destroy();
  }

  // B. Explicit override bypassSmallL2OnLoopback: false on localhost restores small OPFS L2 caching.
  const optOutDir = createInstrumentedSyncDir();
  const optOutStore = new IoOpfsStore({
    opfsDir: optOutDir,
    originHostname: '127.0.0.1',
    bypassSmallL2OnLoopback: false,
    getFileFingerprint: () => fp,
    getFileSize: () => totalSize,
  });
  const smallPayload = makeBytes(smallLen, 8);
  assert.equal(optOutStore.maybeWriteThrough('/game/shaders.rpf', 0, smallLen, smallPayload), true);
  await optOutStore.flushWrites();
  assert.deepEqual(await optOutStore.tryRead('/game/shaders.rpf', 0, smallLen, totalSize), smallPayload);
  assert.equal(optOutStore.getStats().opfsL2LoopbackBypasses, 0);
  optOutStore.destroy();

  // C. Remote origin defaults bypassSmallL2OnLoopback to false so small chunks benefit from OPFS L2.
  const remoteDir = createInstrumentedSyncDir();
  const remoteStore = new IoOpfsStore({
    opfsDir: remoteDir,
    originHostname: 'play.example.com',
    getFileFingerprint: () => fp,
    getFileSize: () => totalSize,
  });
  assert.equal(remoteStore.bypassSmallL2OnLoopback, false);
  assert.equal(remoteStore.maybeWriteThrough('/game/shaders.rpf', 0, smallLen, smallPayload), true);
  await remoteStore.flushWrites();
  assert.deepEqual(await remoteStore.tryRead('/game/shaders.rpf', 0, smallLen, totalSize), smallPayload);
  remoteStore.destroy();
});

test('classic Web Worker VM auto-detects self.location.hostname for loopback bypass and preserves dual compatibility', async () => {
  const src = fs.readFileSync(new URL('../web/workers/io_opfs_store.js', import.meta.url), 'utf8');

  const createWorkerSandbox = (hostname) => {
    const sandbox = {
      globalThis: {},
      location: { hostname, origin: `http://${hostname}:8080` },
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
    sandbox.globalThis.location = sandbox.location;
    vm.runInNewContext(src, sandbox);
    return sandbox.globalThis.PlayGta6IoOpfsStore;
  };

  // Loopback classic Worker VM: bypassSmallL2OnLoopback defaults to true.
  const localApi = createWorkerSandbox('127.0.0.1');
  assert.equal(localApi.DEFAULT_OPFS_L2_WRITE_IDLE_DEBOUNCE_MS, 250);
  assert.equal(localApi.DEFAULT_OPFS_L2_LOOPBACK_MIN_UNIT_BYTES, 512 * 1024);
  assert.equal(localApi.isLoopbackHostname('127.0.0.1'), true);
  const localDir = createInstrumentedSyncDir();
  const localStore = new localApi.IoOpfsStore({
    opfsDir: localDir,
    getFileFingerprint: () => '4194304_0123456789abcdef',
  });
  assert.equal(localStore.bypassSmallL2OnLoopback, true);
  assert.equal(await localStore.tryRead('/game/shaders.rpf', 0, 64 * 1024, 4194304), null);
  assert.equal(localStore.getStats().opfsL2LoopbackBypasses, 1);
  assert.equal(localDir.counts.getFileHandleRead, 0);
  localStore.destroy();

  // Remote classic Worker VM: bypassSmallL2OnLoopback defaults to false.
  const remoteApi = createWorkerSandbox('play.example.com');
  const remoteStore = new remoteApi.IoOpfsStore({
    opfsDir: createInstrumentedSyncDir(),
    getFileFingerprint: () => '4194304_0123456789abcdef',
  });
  assert.equal(remoteStore.bypassSmallL2OnLoopback, false);
  remoteStore.destroy();
});
