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

const schedulerMod = require('../web/workers/io_scheduler.js');
const opfsMod = require('../web/workers/io_opfs_store.js');
const adaptiveMod = require('../web/workers/io_adaptive_slab.js');
const pgimHandoffMod = require('../web/workers/io_pgim_handoff.js');

const {
  IO_PRIORITY,
  IoPriorityScheduler,
  DEFAULT_MAX_RETRY_DELAY_MS,
  DEFAULT_READ_TIMEOUT_MS,
} = schedulerMod;

const {
  IoOpfsStore,
  MAX_FILE_FINGERPRINTS,
  isOpfsLockError,
  isValidOffsetLength,
  buildFileFingerprint,
  opfsL2RangeFileName,
  parseOpfsL2RangeFileMeta,
} = opfsMod;

const {
  AdaptiveSlabPolicy,
  MAX_TRACKED_URLS_LIMIT,
  MAX_CONTIGUOUS_GAP_BYTES,
  MAX_BACKWARD_JITTER_BYTES,
} = adaptiveMod;

const {
  normalizePgimHandoffUrl,
  isValidPgimHeaderPrefix,
  PreloadedPgimHandoffStore,
} = pgimHandoffMod;

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeBytes(len, seed = 1) {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) {
    out[i] = ((i * 31) + seed * 17) & 0xff;
  }
  return out;
}

function buildValidPgim(totalBytes = 8192, seed = 0x2a) {
  const payloadOffset = 4096;
  const payloadSize = totalBytes - payloadOffset;
  const buf = new ArrayBuffer(totalBytes);
  const bytes = new Uint8Array(buf);
  const view = new DataView(buf);
  bytes[0] = 0x50;
  bytes[1] = 0x47;
  bytes[2] = 0x49;
  bytes[3] = 0x4d;
  view.setUint32(4, 1, true); // version
  view.setUint32(8, 64, true); // header_bytes
  view.setUint32(12, 64, true); // section_entry_bytes
  view.setUint32(16, 0, true); // flags
  view.setUint32(20, 4096, true); // page_size
  view.setBigUint64(24, 0x140000000n, true); // image_base
  view.setUint32(32, totalBytes, true); // size_of_image
  view.setUint32(36, 4096, true); // section_alignment
  view.setUint32(40, 0x1000, true); // entry_point_rva
  view.setUint32(44, 1, true); // section_count
  view.setUint32(48, 0, true); // dir64_count
  view.setUint32(52, 0, true); // highlow_count
  view.setBigUint64(56, BigInt(totalBytes), true); // file_size

  const name = '.text';
  for (let i = 0; i < name.length; i += 1) {
    bytes[64 + i] = name.charCodeAt(i);
  }
  view.setUint32(64 + 16, 0x1000, true);
  view.setUint32(64 + 20, payloadSize, true);
  view.setUint32(64 + 24, 5, true);
  view.setBigUint64(64 + 32, BigInt(payloadOffset), true);
  view.setBigUint64(64 + 40, BigInt(payloadSize), true);
  for (let i = 0; i < payloadSize; i += 1) {
    bytes[payloadOffset + i] = ((i * 19) ^ seed) & 0xff;
  }
  return bytes;
}

// ============================================================================
// 1. IoPriorityScheduler hardening
// ============================================================================

test('io_scheduler: readTimeoutMs unblocks stalled lane, retries cleanly, and recovers aborted stalled slots', async () => {
  assert.equal(DEFAULT_MAX_RETRY_DELAY_MS, 30000);
  assert.equal(DEFAULT_READ_TIMEOUT_MS, 0);

  let attempts = 0;
  const neverResolves = new Promise(() => {});
  const scheduler = new IoPriorityScheduler({
    rangeCache: {
      read(filePath, offset, length) {
        if (filePath === 'stalled_once.rpf') {
          attempts += 1;
          if (attempts === 1) {
            return neverResolves;
          }
          return Promise.resolve(makeBytes(length, 7));
        }
        if (filePath === 'stalled_aborted.rpf') {
          return neverResolves;
        }
        return Promise.resolve(makeBytes(length, 3));
      },
    },
    maxConcurrency: 1,
    maxRetries: 1,
    baseRetryDelayMs: 5,
    readTimeoutMs: 25,
    sleep: async () => {},
  });

  // 1. Stalled attempt 1 times out, retries, and succeeds on attempt 2 without hanging caller.
  const data = await scheduler.scheduleRead('stalled_once.rpf', 0, 32, {
    priority: IO_PRIORITY.HIGH,
  });
  assert.deepEqual(data, makeBytes(32, 7));
  assert.equal(attempts, 2);
  assert.equal(scheduler.getStats().readTimeouts, 1);
  assert.equal(scheduler.getStats().retries, 1);
  assert.equal(scheduler.getStats().inFlight, 0);

  // 2. Aborted permanently-stalled read releases its slot after readTimeoutMs so subsequent lanes proceed.
  const ac = new AbortController();
  const pStalled = scheduler.scheduleRead('stalled_aborted.rpf', 0, 16, {
    priority: IO_PRIORITY.NORMAL,
    signal: ac.signal,
  });
  const pFollowup = scheduler.scheduleRead('healthy.rpf', 0, 16, {
    priority: IO_PRIORITY.CRITICAL,
  });
  ac.abort('lane cancelled');
  await assert.rejects(pStalled, { name: 'AbortError' });

  const healthy = await pFollowup;
  assert.deepEqual(healthy, makeBytes(16, 3));
  assert.equal(scheduler.getStats().inFlight, 0);
  scheduler.destroy();
});

test('io_scheduler: detached dst in coalesced scheduleReadInto rejects only broken waiter without hanging peers', async () => {
  const gate = deferred();
  const scheduler = new IoPriorityScheduler({
    rangeCache: {
      read() {
        return gate.promise;
      },
    },
    maxConcurrency: 2,
    dedupeInFlight: true,
    sleep: async () => {},
  });

  // Pre-detached dst rejects synchronously via promise rejection before touching rangeCache.
  const preDetached = new Uint8Array(new ArrayBuffer(16));
  structuredClone(preDetached.buffer, { transfer: [preDetached.buffer] });
  await assert.rejects(
    scheduler.scheduleReadInto('world.rpf', 0, 16, preDetached, 0),
    TypeError,
  );

  // Mid-flight detached dst on a coalesced scheduleReadInto waiter must not break sibling waiters.
  const pRaw = scheduler.scheduleRead('world.rpf', 0, 32, { priority: IO_PRIORITY.HIGH });
  const willDetach = new Uint8Array(new ArrayBuffer(32));
  const healthyDst = new Uint8Array(32);

  const pDetachedInto = scheduler.scheduleReadInto('world.rpf', 0, 32, willDetach, 0, {
    priority: IO_PRIORITY.HIGH,
  });
  const pHealthyInto = scheduler.scheduleReadInto('world.rpf', 0, 32, healthyDst, 0, {
    priority: IO_PRIORITY.HIGH,
  });

  // Detach willDetach's backing ArrayBuffer while the shared read is in flight.
  structuredClone(willDetach.buffer, { transfer: [willDetach.buffer] });
  assert.equal(willDetach.buffer.byteLength, 0);

  const payload = makeBytes(32, 0x55);
  gate.resolve(payload);

  const [rawRes, detachedRes, healthyRes] = await Promise.allSettled([
    pRaw,
    pDetachedInto,
    pHealthyInto,
  ]);
  assert.equal(rawRes.status, 'fulfilled');
  assert.deepEqual(rawRes.value, payload);
  assert.equal(detachedRes.status, 'rejected');
  assert.ok(detachedRes.reason instanceof TypeError);
  assert.equal(healthyRes.status, 'fulfilled');
  assert.equal(healthyRes.value, 32);
  assert.deepEqual(healthyDst, payload);
  assert.equal(scheduler.getStats().inFlight, 0);
});

test('io_scheduler: maxPrefetchConcurrency hard cap holds under aging and preserves reserved foreground slots', async () => {
  let fakeNow = 0;
  const gates = [];
  const dispatched = [];
  const scheduler = new IoPriorityScheduler({
    rangeCache: {
      read(filePath) {
        dispatched.push(filePath);
        const g = deferred();
        gates.push({ filePath, g });
        return g.promise;
      },
    },
    maxConcurrency: 4,
    maxPrefetchConcurrency: 2,
    reservedForegroundSlots: 2,
    agingWindowMs: 100,
    now: () => fakeNow,
    sleep: async () => {},
  });

  // Enqueue 4 PREFETCH reads at t = 0: only 2 may dispatch (2 reserved for foreground).
  const pPref = [
    scheduler.scheduleRead('pref_0.rpf', 0, 16, { priority: IO_PRIORITY.PREFETCH }),
    scheduler.scheduleRead('pref_1.rpf', 0, 16, { priority: IO_PRIORITY.PREFETCH }),
    scheduler.scheduleRead('pref_2.rpf', 0, 16, { priority: IO_PRIORITY.PREFETCH }),
    scheduler.scheduleRead('pref_3.rpf', 0, 16, { priority: IO_PRIORITY.PREFETCH }),
  ];
  assert.equal(scheduler.getStats().inFlight, 2);
  assert.equal(scheduler.getStats().byPriority.PREFETCH.inFlight, 2);
  assert.equal(scheduler.getStats().byPriority.PREFETCH.queued, 2);

  // Advance clock far past agingWindowMs (10s) and trigger a CRITICAL read:
  // aged PREFETCH must NOT exceed maxPrefetchConcurrency=2 or steal foreground slots!
  fakeNow = 10000;
  const pCrit = scheduler.scheduleRead('shaders/boot.wgsl.pack', 0, 16);
  assert.equal(scheduler.getStats().byPriority.CRITICAL.inFlight, 1);
  assert.equal(scheduler.getStats().byPriority.PREFETCH.inFlight, 2);
  assert.equal(scheduler.getStats().byPriority.PREFETCH.queued, 2);

  // Complete all tasks cleanly.
  while (gates.length > 0) {
    const item = gates.shift();
    item.g.resolve(makeBytes(16, 1));
    await Promise.resolve();
    await Promise.resolve();
  }
  await Promise.all([...pPref, pCrit]);
  assert.equal(scheduler.getStats().inFlight, 0);

  // Verify maxPrefetchConcurrency: 0 blocks PREFETCH even under agingThresholdMs.
  const zeroPrefScheduler = new IoPriorityScheduler({
    rangeCache: { read: async () => makeBytes(8, 1) },
    maxConcurrency: 2,
    maxPrefetchConcurrency: 0,
    agingThresholdMs: 10,
    now: () => fakeNow,
  });
  const pBlockedPref = zeroPrefScheduler.scheduleRead('bg.rpf', 0, 8, {
    priority: IO_PRIORITY.PREFETCH,
  });
  fakeNow += 5000;
  const pUrgent = await zeroPrefScheduler.scheduleRead('fg.rpf', 0, 8, {
    priority: IO_PRIORITY.HIGH,
  });
  assert.equal(pUrgent.byteLength, 8);
  assert.equal(zeroPrefScheduler.getStats().byPriority.PREFETCH.queued, 1);
  assert.equal(zeroPrefScheduler.cancelPrefetch(), 1);
  await assert.rejects(pBlockedPref, { name: 'AbortError' });
});

test('io_scheduler: maxRetryDelayMs caps backoff and safe-integer overflow bounds are rejected', async () => {
  const delays = [];
  let attempts = 0;
  const scheduler = new IoPriorityScheduler({
    rangeCache: {
      async read() {
        attempts += 1;
        throw new Error('HTTP 503 transient');
      },
    },
    maxConcurrency: 2,
    maxRetries: 5,
    baseRetryDelayMs: 1000,
    maxRetryDelayMs: 2500,
    sleep: async (ms) => {
      delays.push(ms);
    },
  });

  await assert.rejects(scheduler.scheduleRead('world.rpf', 0, 16), /HTTP 503/);
  assert.equal(attempts, 6);
  assert.deepEqual(delays, [1000, 2000, 2500, 2500, 2500]);

  // Safe integer and offset+length overflow rejections.
  await assert.rejects(
    scheduler.scheduleRead('world.rpf', Number.MAX_SAFE_INTEGER, 16),
    RangeError,
  );
  await assert.rejects(
    scheduler.scheduleRead('world.rpf', Number.MAX_SAFE_INTEGER + 2, 16),
    RangeError,
  );
  await assert.rejects(
    scheduler.scheduleReadInto('world.rpf', Number.MAX_SAFE_INTEGER - 4, 16, new Uint8Array(16), 0),
    RangeError,
  );

  // schedulePrefetchList skips overflowing entries cleanly.
  const summary = await scheduler.schedulePrefetchList([
    { path: 'world.rpf', offset: Number.MAX_SAFE_INTEGER, length: 16 },
    { path: 'world.rpf', offset: 1.5, length: 16 },
  ]);
  assert.equal(summary.requested, 2);
  assert.equal(summary.scheduled, 0);
});

// ============================================================================
// 2. IoOpfsStore hardening
// ============================================================================

test('io_opfs_store: partial sync write & close error preserve QuotaExceededError, leave zero torn files or handle leaks', async () => {
  const files = new Map();
  let syncOpens = 0;
  let syncCloses = 0;
  let quotaFailOnce = true;

  const dir = {
    async *keys() {
      for (const k of Array.from(files.keys())) {
        yield k;
      }
    },
    async removeEntry(name) {
      files.delete(name);
    },
    async getFileHandle(name, opts = {}) {
      if (!files.has(name)) {
        if (opts.create) {
          files.set(name, new Uint8Array(0));
        } else {
          const e = new Error('NotFoundError');
          e.name = 'NotFoundError';
          throw e;
        }
      }
      return {
        async createSyncAccessHandle() {
          syncOpens += 1;
          let buf = (files.get(name) || new Uint8Array(0)).slice();
          let closed = false;
          return {
            getSize() {
              return buf.byteLength;
            },
            truncate(n) {
              buf = buf.slice(0, Math.max(0, n));
              files.set(name, buf.slice());
            },
            write(view, { at = 0 } = {}) {
              const src = view instanceof Uint8Array ? view : new Uint8Array(view);
              if (quotaFailOnce && name.includes('776f726c645f6e65772e727066')) {
                // Simulate partial write followed by QuotaExceededError!
                buf = src.slice(0, Math.floor(src.byteLength / 2));
                files.set(name, buf.slice());
                quotaFailOnce = false;
                const qe = new Error('QuotaExceededError: disk full mid-write');
                qe.name = 'QuotaExceededError';
                throw qe;
              }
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
              const n = Math.min(view.byteLength, Math.max(0, buf.byteLength - at));
              view.set(buf.subarray(at, at + n), 0);
              return n;
            },
            close() {
              if (!closed) {
                closed = true;
                syncCloses += 1;
                // Simulate secondary close() error when mid-write failed: must NOT mask QuotaExceededError!
                if (buf.byteLength === 0 && name.includes('776f726c645f6e65772e727066') && !quotaFailOnce && !files.has(name)) {
                  throw new Error('secondary close error');
                }
                files.set(name, buf.slice());
              }
            },
          };
        },
      };
    },
  };

  const unitLen = 4096;
  const fp = buildFileFingerprint(unitLen * 4, '"etag-durability"');
  const store = new IoOpfsStore({
    opfsDir: dir,
    opfsL2Allowlist: () => true,
    getFileFingerprint: () => fp,
    getFileSize: () => unitLen * 4,
    bypassSmallL2OnLoopback: false,
    writeIdleDebounceMs: 0,
  });

  // Seed an older cold file so QuotaExceededError eviction has a victim to reclaim.
  const oldBytes = makeBytes(unitLen, 1);
  assert.equal(store.maybeWriteThrough('/game/world_old.rpf', 0, unitLen, oldBytes), true);
  await store.flushWrites();

  // Trigger mid-write QuotaExceededError on world_new.rpf -> must evict world_old.rpf and retry cleanly!
  const newBytes = makeBytes(unitLen, 2);
  assert.equal(store.maybeWriteThrough('/game/world_new.rpf', 0, unitLen, newBytes), true);
  await store.flushWrites();

  assert.equal(syncOpens, syncCloses, 'Every opened SyncAccessHandle must be closed');
  const readBack = await store.tryRead('/game/world_new.rpf', 0, unitLen, unitLen * 4);
  assert.deepEqual(readBack, newBytes);
  assert.equal(syncOpens, syncCloses, 'Read handles must also close cleanly');
  store.destroy();
});

test('io_opfs_store: stale SyncAccessHandle lock never deletes valid warm slabs and cached handle recovers', async () => {
  assert.equal(isOpfsLockError(Object.assign(new Error('locked'), { name: 'NoModificationAllowedError' })), true);
  assert.equal(isOpfsLockError(new Error('HTTP 404')), false);

  const slabSize = 64 * 1024;
  const chunkSize = 16 * 1024;
  const totalSize = slabSize * 2;
  const fp = buildFileFingerprint(totalSize, '"etag-lock-safe"');
  const slabBytes = makeBytes(slabSize, 0x33);
  const slabFileName = opfsL2RangeFileName('game/shaders.rpf', 0, slabSize, fp);

  const files = new Map([[slabFileName, slabBytes.slice()]]);
  let failCachedHandleOnce = false;
  let removedCount = 0;

  const makeHandle = (name, allowFailure) => ({
    async createSyncAccessHandle() {
      if (allowFailure && failCachedHandleOnce) {
        failCachedHandleOnce = false;
        const err = new Error('AccessHandle locked');
        err.name = 'NoModificationAllowedError';
        throw err;
      }
      const data = files.get(name);
      return {
        getSize: () => data.byteLength,
        read(view, { at = 0 } = {}) {
          const n = Math.min(view.byteLength, Math.max(0, data.byteLength - at));
          view.set(data.subarray(at, at + n), 0);
          return n;
        },
        close() {},
      };
    },
    async getFile() {
      if (allowFailure && failCachedHandleOnce) {
        throw new Error('Stale handle');
      }
      const data = files.get(name);
      return {
        size: data.byteLength,
        slice(s, e) {
          const sub = data.slice(s, e);
          return { async arrayBuffer() { return sub.buffer; } };
        },
        async arrayBuffer() {
          return data.slice().buffer;
        },
      };
    },
  });

  let getHandleCalls = 0;
  const dir = {
    async *keys() {
      for (const k of files.keys()) yield k;
    },
    async removeEntry(name) {
      removedCount += 1;
      files.delete(name);
    },
    async getFileHandle(name, opts = {}) {
      getHandleCalls += 1;
      if (!files.has(name)) {
        const err = new Error('NotFoundError');
        err.name = 'NotFoundError';
        throw err;
      }
      // First handle returned (cached) will throw a transient error on the 2nd read;
      // fresh handle returned on retry succeeds!
      const isFirst = getHandleCalls === 1;
      return {
        async createSyncAccessHandle() {
          if (opts.create) {
            const lockErr = new Error('NoModificationAllowedError: handle locked by reader');
            lockErr.name = 'NoModificationAllowedError';
            throw lockErr;
          }
          if (isFirst && failCachedHandleOnce) {
            failCachedHandleOnce = false;
            const err = new Error('Stale handle');
            err.name = 'InvalidStateError';
            throw err;
          }
          const data = files.get(name);
          return {
            getSize: () => data.byteLength,
            read(view, { at = 0 } = {}) {
              const n = Math.min(view.byteLength, Math.max(0, data.byteLength - at));
              view.set(data.subarray(at, at + n), 0);
              return n;
            },
            close() {},
          };
        },
        async getFile() {
          if (isFirst && failCachedHandleOnce) {
            throw new Error('Stale cached handle');
          }
          const data = files.get(name);
          return {
            size: data.byteLength,
            slice(s, e) {
              const sub = data.slice(s, e);
              return { async arrayBuffer() { return sub.buffer; } };
            },
            async arrayBuffer() {
              return data.slice().buffer;
            },
          };
        },
      };
    },
  };

  const store = new IoOpfsStore({
    opfsDir: dir,
    getFileFingerprint: () => fp,
    getFileSize: () => totalSize,
    coveringSlabSize: slabSize,
    bypassSmallL2OnLoopback: false,
    writeIdleDebounceMs: 0,
  });
  await store.warmIndex();

  // Warm read #1 caches the FileSystemFileHandle for the covering 64 KiB slab.
  const hit1 = await store.tryRead('/game/shaders.rpf', 0, chunkSize, totalSize);
  assert.deepEqual(hit1, slabBytes.slice(0, chunkSize));

  // Warm read #2 hits a stale/locked cached handle -> MUST re-open handle and succeed, NOT delete slab!
  failCachedHandleOnce = true;
  const hit2 = await store.tryRead('/game/shaders.rpf', chunkSize, chunkSize, totalSize);
  assert.deepEqual(hit2, slabBytes.slice(chunkSize, chunkSize * 2));
  assert.equal(removedCount, 0, 'Transient stale handle error must NOT delete a valid warm OPFS slab');
  assert.equal(files.has(slabFileName), true);

  // A writeTask hitting NoModificationAllowedError before truncating must NOT delete existing tracked slab!
  const writeOk = await store.writeTask({
    normalizedPath: 'game/shaders.rpf',
    offset: 0,
    unitLength: slabSize,
    bytes: slabBytes,
    fileFingerprint: fp,
  });
  assert.equal(writeOk, false);
  assert.equal(removedCount, 0, 'Lock contention before modify must NOT delete existing warm OPFS entry');
  assert.equal(files.has(slabFileName), true);
  store.destroy();
});

test('io_opfs_store: validates bounds, snapshots SAB payloads, bounds fp maps, and tears down cleanly on destroy()', async () => {
  assert.equal(isValidOffsetLength(0, 4096), true);
  assert.equal(isValidOffsetLength(-1, 4096), false);
  assert.equal(isValidOffsetLength(0, 0), false);
  assert.equal(isValidOffsetLength(Number.MAX_SAFE_INTEGER, 1), false);
  assert.equal(parseOpfsL2RangeFileMeta(`r_${Number.MAX_SAFE_INTEGER}_64_aa_fp_1.bin`), null);

  const files = new Map();
  let releaseWriteGate;
  const writeGate = new Promise((r) => {
    releaseWriteGate = r;
  });

  const dir = {
    async *keys() {
      for (const k of files.keys()) yield k;
    },
    async removeEntry(name) {
      files.delete(name);
    },
    async getFileHandle(name, opts = {}) {
      if (opts.create) {
        if (!files.has(name)) files.set(name, new Uint8Array(0));
        return {
          async createSyncAccessHandle() {
            await writeGate;
            let buf = new Uint8Array(0);
            return {
              truncate(n) { buf = buf.slice(0, n); },
              write(view) { buf = new Uint8Array(view).slice(); return buf.byteLength; },
              close() { files.set(name, buf.slice()); },
            };
          },
        };
      }
      const data = files.get(name);
      if (!data) {
        const err = new Error('NotFoundError');
        err.name = 'NotFoundError';
        throw err;
      }
      return {
        async createSyncAccessHandle() {
          return {
            getSize: () => data.byteLength,
            read(view, { at = 0 } = {}) {
              const n = Math.min(view.byteLength, Math.max(0, data.byteLength - at));
              view.set(data.subarray(at, at + n), 0);
              return n;
            },
            close() {},
          };
        },
      };
    },
  };

  const fp = buildFileFingerprint(65536, '"etag-bounds"');
  const store = new IoOpfsStore({
    opfsDir: dir,
    opfsL2Allowlist: () => true,
    getFileFingerprint: () => fp,
    bypassSmallL2OnLoopback: false,
    writeIdleDebounceMs: 0,
  });

  // Invalid / out-of-bounds reads and writes are rejected cleanly.
  assert.equal(await store.tryRead('/game/shaders.rpf', -1, 4096, 65536), null);
  assert.equal(await store.tryRead('/game/shaders.rpf', 0, 0, 65536), null);
  assert.equal(await store.tryRead('/game/shaders.rpf', 65536, 4096, 65536), null);
  assert.equal(await store.tryRead('/game/shaders.rpf', Number.MAX_SAFE_INTEGER, 4096, null), null);
  assert.equal(store.maybeWriteThrough('/game/shaders.rpf', -1, 4096, makeBytes(4096, 1)), false);
  assert.equal(store.maybeWriteThrough('/game/shaders.rpf', 0, 4096, makeBytes(8192, 1)), false);

  const detached = new Uint8Array(new ArrayBuffer(4096));
  structuredClone(detached.buffer, { transfer: [detached.buffer] });
  assert.equal(store.maybeWriteThrough('/game/shaders.rpf', 0, 4096, detached), false);

  // Oversized corrupt file on disk is rejected without allocating huge buffer.
  const corruptName = opfsL2RangeFileName('game/shaders.rpf', 0, 1024, fp);
  files.set(corruptName, new Uint8Array(4096)); // 4096 > unitLength 1024
  assert.equal(await store.tryRead('/game/shaders.rpf', 0, 1024, 65536), null);

  // Bounded validated-fingerprint map never exceeds MAX_FILE_FINGERPRINTS.
  for (let i = 0; i < MAX_FILE_FINGERPRINTS + 64; i += 1) {
    store.markValidatedFingerprint(`game/f_${i}.rpf`, `fp_${i}`);
  }
  assert.equal(store._opfsL2ValidatedFingerprints.size, MAX_FILE_FINGERPRINTS);

  // SAB-backed payload is snapshotted at enqueue time before caller mutates SAB.
  const sab = new SharedArrayBuffer(1024);
  const sabView = new Uint8Array(sab);
  const expectedSab = makeBytes(1024, 0x77);
  sabView.set(expectedSab);
  assert.equal(store.maybeWriteThrough('/game/shaders.rpf', 4096, 1024, sabView), true);
  // Immediately overwrite SAB with zeros before writeGate releases!
  sabView.fill(0);

  // Verify concurrent flushWrites() exits cleanly when destroy() is invoked while a write is parked.
  const flushPromise = store.flushWrites();
  store.destroy();
  await flushPromise;
  releaseWriteGate();
  await new Promise((r) => setTimeout(r, 10));

  // Verify SAB snapshot wrote original non-zero bytes, and post-destroy operations no-op cleanly.
  const sabFileName = opfsL2RangeFileName('game/shaders.rpf', 4096, 1024, fp);
  assert.deepEqual(files.get(sabFileName), expectedSab);
  assert.equal(store.maybeWriteThrough('/game/shaders.rpf', 8192, 1024, makeBytes(1024, 2)), false);
  assert.equal(await store.tryRead('/game/shaders.rpf', 4096, 1024, 65536), null);
  assert.equal(store.totalTrackedBytes, 0);
  assert.equal(store.pendingWriteCount, 0);
});

// ============================================================================
// 3. AdaptiveSlabPolicy hardening
// ============================================================================

test('io_adaptive_slab: hysteresis damps mixed sequential+random thrashing, clamps extreme configs, and supports zero-alloc stats', () => {
  const slabSize = 2 * 1024 * 1024;
  const chunkSize = 64 * 1024;

  // 1. Extreme constructor options are clamped strictly.
  const clamped = new AdaptiveSlabPolicy({
    maxTrackedUrls: 999_999,
    promoteSequentialReads: 500,
    demoteRandomReads: 500,
    contiguousGapBytes: 128 * 1024 * 1024,
  });
  assert.equal(clamped.getStats().maxTrackedUrls, MAX_TRACKED_URLS_LIMIT);
  assert.ok(MAX_CONTIGUOUS_GAP_BYTES <= 1024 * 1024);
  assert.ok(MAX_BACKWARD_JITTER_BYTES <= 2 * 1024 * 1024);

  // 2. Hysteresis damps alternating short sequential burst + distant seek on the same RPF.
  const policy = new AdaptiveSlabPolicy({ maxTrackedUrls: 16 });
  const rpf = '/game/mixed_world.rpf';

  // Initial sequential burst (4 x 64 KiB = 256 KiB): promotes cleanly on 4th read.
  for (let i = 0; i < 4; i += 1) {
    policy.classifyRead(rpf, i * chunkSize, chunkSize, slabSize, chunkSize);
  }
  assert.equal(policy.isUrlInSlabTier(rpf), true);
  assert.equal(policy.getStats().sequentialPromotions, 1);

  // Distant random seek demotes immediately to chunk tier and increments demotionStreak.
  assert.equal(policy.classifyRead(rpf, 40 * 1024 * 1024, chunkSize, slabSize, chunkSize), 'chunk');
  assert.equal(policy.isUrlInSlabTier(rpf), false);
  assert.equal(policy.getStats().distantSeekDemotions, 1);

  // Another short 4 x 64 KiB burst after demotion is HELD OFF by hysteresis (no rapid ping-pong!).
  for (let i = 1; i <= 4; i += 1) {
    const mode = policy.classifyRead(
      rpf,
      40 * 1024 * 1024 + i * chunkSize,
      chunkSize,
      slabSize,
      chunkSize,
    );
    assert.equal(mode, 'chunk', 'Short burst immediately after distant seek must not oscillate to slab');
  }
  assert.ok(policy.getStats().hysteresisHoldoffs >= 1);
  assert.equal(policy.isUrlInSlabTier(rpf), false);

  // Sustained genuine sequential stream (continuing to 512+ KiB) DOES re-promote cleanly!
  let repromoted = false;
  for (let i = 5; i <= 12; i += 1) {
    const mode = policy.classifyRead(
      rpf,
      40 * 1024 * 1024 + i * chunkSize,
      chunkSize,
      slabSize,
      chunkSize,
    );
    if (mode === 'slab') {
      repromoted = true;
      break;
    }
  }
  assert.equal(repromoted, true, 'Sustained sequential stream must still re-promote after hysteresis');

  // 3. Pathological tiny/huge slabSize & chunkSize never cause bogus promotions or break distant seeks.
  assert.equal(policy.classifyRead('/game/tiny_slab.rpf', 0, 4096, 4096, 65536), 'chunk');
  assert.equal(policy.classifyRead('/game/tiny_slab.rpf', 0, 4096, 4096, 0), 'chunk');
  assert.equal(policy.getStats().largeReadPromotions, 0);

  // Huge pathological slabSize (512 MiB) still demotes on a 20 MiB distant seek!
  const hugeUrl = '/game/huge_cfg.rpf';
  for (let i = 0; i < 6; i += 1) {
    policy.classifyRead(hugeUrl, i * chunkSize, chunkSize, 512 * 1024 * 1024, 64 * 1024);
  }
  // Distant seek 40 MiB away exceeds MAX_DISTANT_SEEK_WINDOW_BYTES (16 MiB) -> chunk!
  assert.equal(
    policy.classifyRead(hugeUrl, 40 * 1024 * 1024, chunkSize, 512 * 1024 * 1024, 64 * 1024),
    'chunk',
  );

  // 4. Bounded LRU map eviction under > maxTrackedUrls distinct URLs.
  for (let i = 0; i < 40; i += 1) {
    policy.classifyRead(`/game/archive_${i}.rpf`, 0, chunkSize, slabSize, chunkSize);
  }
  assert.equal(policy.getStats().trackedUrls, 16);
  assert.ok(policy.getStats().evictions >= 24);

  // 5. Zero-alloc readStatsInto populates target identically to getStats().
  const reused = {};
  const returned = policy.readStatsInto(reused);
  assert.strictEqual(returned, reused);
  assert.deepEqual(reused, policy.getStats());
});

// ============================================================================
// 4. PreloadedPgimHandoffStore hardening
// ============================================================================

test('io_pgim_handoff: validates section alignment/bounds, rejects SAB/resizable buffers, and handles cancel/abort/destroy', () => {
  const valid = buildValidPgim(8192, 0x11);
  assert.equal(isValidPgimHeaderPrefix(valid), true);

  // Reject SharedArrayBuffer-backed view directly in isValidPgimHeaderPrefix.
  const sab = new SharedArrayBuffer(valid.byteLength);
  const sabBytes = new Uint8Array(sab);
  sabBytes.set(valid);
  assert.equal(isValidPgimHeaderPrefix(sabBytes), false);

  // Reject resizable ArrayBuffer (not safely transferable).
  if (typeof ArrayBuffer.prototype.resize === 'function') {
    const resizable = new ArrayBuffer(valid.byteLength, { maxByteLength: valid.byteLength * 2 });
    const resizableBytes = new Uint8Array(resizable);
    resizableBytes.set(valid);
    assert.equal(isValidPgimHeaderPrefix(resizableBytes), false);
    const storeRes = new PreloadedPgimHandoffStore();
    assert.equal(
      storeRes.seedEntries([{ url: '/boot/res.pgim', buffer: resizable, versionVerified: true }]),
      0,
    );
    storeRes.destroy();
  }

  // Reject unaligned section payload_offset (not 4096-byte page aligned).
  const unalignedSec = valid.slice();
  new DataView(unalignedSec.buffer).setBigUint64(64 + 32, 4100n, true);
  new DataView(unalignedSec.buffer).setBigUint64(64 + 40, 100n, true);
  assert.equal(isValidPgimHeaderPrefix(unalignedSec), false);

  // Reject section payload overlapping header/section table (< tablesEnd).
  const overlapSec = valid.slice();
  new DataView(overlapSec.buffer).setBigUint64(64 + 32, 0n, true);
  new DataView(overlapSec.buffer).setBigUint64(64 + 40, 4096n, true);
  assert.equal(isValidPgimHeaderPrefix(overlapSec), false);

  // Reject section payload extending past file_size.
  const oobSec = valid.slice();
  new DataView(oobSec.buffer).setBigUint64(64 + 32, 4096n, true);
  new DataView(oobSec.buffer).setBigUint64(64 + 40, 8192n, true);
  assert.equal(isValidPgimHeaderPrefix(oobSec), false);

  // Reject non-power-of-two sectionAlignment.
  const badAlign = valid.slice();
  new DataView(badAlign.buffer).setUint32(36, 6000, true);
  assert.equal(isValidPgimHeaderPrefix(badAlign), false);

  // Reject URLs with embedded credentials or excessive length.
  assert.equal(normalizePgimHandoffUrl('https://user:pass@example.com/boot/guest.pgim'), null);
  assert.equal(normalizePgimHandoffUrl(`/${'a'.repeat(5000)}.pgim`), null);

  // AbortSignal on seedEntries / seedExplicitBuffer / consume and targeted cancel(url).
  const store = new PreloadedPgimHandoffStore({ ttlMs: 10000 });
  const aborted = new AbortController();
  aborted.abort();

  assert.equal(
    store.seedEntries([{ url: '/boot/a.pgim', buffer: valid.slice().buffer, versionVerified: true }], {
      signal: aborted.signal,
    }),
    0,
  );
  assert.equal(
    store.seedExplicitBuffer({ url: '/boot/a.pgim', buffer: valid.slice().buffer }, {
      signal: aborted.signal,
    }),
    false,
  );

  assert.equal(
    store.seedEntries([
      { url: '/boot/a.pgim', buffer: valid.slice().buffer, versionVerified: true },
      { url: '/boot/b.pgim', buffer: valid.slice().buffer, versionVerified: true },
    ]),
    2,
  );

  // Aborted consume leaves entry unconsumed and returns null.
  assert.equal(store.consume('/boot/a.pgim', { signal: aborted.signal }), null);
  assert.equal(store.peekSize('/boot/a.pgim'), 8192);

  // Targeted cancel(url) frees exact entry bytes without touching sibling entry.
  assert.equal(store.cancel('/boot/a.pgim'), 8192);
  assert.equal(store.peekSize('/boot/a.pgim'), null);
  assert.equal(store.peekSize('/boot/b.pgim'), 8192);

  // Post-seed in-memory tampering of header bytes is caught on consume().
  const tamperedBuf = valid.slice().buffer;
  assert.equal(store.seedExplicitBuffer({ url: '/boot/tamper.pgim', buffer: tamperedBuf }), true);
  new Uint8Array(tamperedBuf)[0] = 0x00; // corrupt 'P' magic after seeding
  assert.equal(store.consume('/boot/tamper.pgim'), null);

  // destroy() rejects subsequent seeding and clears timers cleanly; reset() re-enables store.
  const freedOnDestroy = store.destroy();
  assert.equal(freedOnDestroy, 8192);
  assert.equal(store._expiryTimer, null);
  assert.equal(
    store.seedEntries([{ url: '/boot/after_destroy.pgim', buffer: valid.slice().buffer, versionVerified: true }]),
    0,
  );
  assert.equal(store._expiryTimer, null);

  store.reset();
  assert.equal(
    store.seedEntries([{ url: '/boot/after_reset.pgim', buffer: valid.slice().buffer, versionVerified: true }]),
    1,
  );
  const ok = store.consume('/boot/after_reset.pgim');
  assert.ok(ok && ok.size === 8192);
  store.destroy();
});

// ============================================================================
// 5. Classic Web Worker VM + Node CommonJS dual-compatibility verification
// ============================================================================

test('all four hardened IO worker modules preserve classic Web Worker VM and Node CommonJS dual compatibility', () => {
  const files = [
    ['web/workers/io_scheduler.js', 'PlayGta6IoScheduler', schedulerMod],
    ['web/workers/io_opfs_store.js', 'PlayGta6IoOpfsStore', opfsMod],
    ['web/workers/io_adaptive_slab.js', 'PlayGta6IoAdaptiveSlab', adaptiveMod],
    ['web/workers/io_pgim_handoff.js', 'PlayGta6IoPgimHandoff', pgimHandoffMod],
  ];

  const sandbox = {
    URL,
    TextEncoder,
    TextDecoder,
    Uint8Array,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    BigInt,
    setTimeout,
    clearTimeout,
    performance,
    location: { hostname: 'cdn.example.invalid', origin: 'https://cdn.example.invalid', href: 'https://cdn.example.invalid/' },
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.createContext(sandbox);

  for (const [relPath, globalKey, cjsMod] of files) {
    const src = fs.readFileSync(path.join(repoRoot, relPath), 'utf8');
    vm.runInContext(src, sandbox, { filename: relPath });
    const workerApi = sandbox[globalKey];
    assert.ok(workerApi && typeof workerApi === 'object', `Expected globalThis.${globalKey} in Worker VM`);
    for (const exportKey of Object.keys(cjsMod)) {
      assert.equal(
        typeof workerApi[exportKey],
        typeof cjsMod[exportKey],
        `Mismatch for ${globalKey}.${exportKey} between classic Worker VM and CommonJS`,
      );
    }
  }
});
