import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

import {
  OpfsChunkCache,
  DEFAULT_OPFS_CACHE_DIR,
} from '../web/storage/opfs_cache.js';

import {
  WorkerPool,
  serveWorkerPool,
} from '../web/workers/worker_pool.js';

import {
  RuntimeSessionController,
  SESSION_STATE,
  SESSION_MODE,
} from '../web/runtime/session_controller.js';

const require = createRequire(import.meta.url);
const userdataMod = require('../web/workers/userdata.js');
const {
  UserdataStore,
  DEFAULT_WRITE_DEBOUNCE_MS,
  TEMP_SUFFIX,
  computeChecksum,
} = userdataMod;

// ---------------------------------------------------------------------------
// Test Helpers
// ---------------------------------------------------------------------------

function createManualClock(startMs = 1000) {
  let time = startMs;
  let nextId = 1;
  const timeouts = new Map();
  const intervals = new Map();
  const timeoutCallbacks = [];

  return {
    now: () => time,
    setTimeout(fn, ms) {
      const id = nextId++;
      timeoutCallbacks.push(fn);
      timeouts.set(id, { at: time + Math.max(0, ms), fn });
      return id;
    },
    clearTimeout(id) {
      timeouts.delete(id);
    },
    setInterval(fn, ms) {
      const id = nextId++;
      const step = Math.max(1, ms);
      intervals.set(id, { nextAt: time + step, step, fn });
      return id;
    },
    clearInterval(id) {
      intervals.delete(id);
    },
    advance(ms) {
      const target = time + ms;
      for (;;) {
        let best = null;
        for (const [id, t] of timeouts) {
          if (t.at <= target && (!best || t.at < best.at)) {
            best = { kind: 'timeout', id, at: t.at, fn: t.fn };
          }
        }
        for (const [id, iv] of intervals) {
          if (iv.nextAt <= target && (!best || iv.nextAt < best.at)) {
            best = { kind: 'interval', id, at: iv.nextAt, iv };
          }
        }
        if (!best) break;
        time = Math.max(time, best.at);
        if (best.kind === 'timeout') {
          timeouts.delete(best.id);
          best.fn();
        } else {
          best.iv.nextAt = time + best.iv.step;
          best.iv.fn();
        }
      }
      time = target;
    },
    get pendingTimeouts() {
      return timeouts.size;
    },
    get pendingIntervals() {
      return intervals.size;
    },
    get pending() {
      return timeouts.size + intervals.size;
    },
    get timeoutCallbacks() {
      return timeoutCallbacks;
    },
  };
}

function createInstrumentedIndexedDB(options = {}) {
  const databases = new Map();
  const stats = {
    opens: 0,
    closes: 0,
    transactions: 0,
    readwriteTransactions: 0,
    readonlyTransactions: 0,
    puts: 0,
    gets: 0,
    deletes: 0,
    getAlls: 0,
    openHandles: new Set(),
  };

  let pendingOpenRelease = null;
  const maxBytesQuota = options.maxBytesQuota ?? Infinity;

  function totalStoredBytes(recordsMap) {
    let total = 0;
    for (const rec of recordsMap.values()) {
      if (rec && rec.data instanceof Uint8Array) {
        total += rec.data.byteLength;
      }
    }
    return total;
  }

  const schedule = (fn) => queueMicrotask(fn);

  const idb = {
    stats,
    databases,
    releasePendingOpen() {
      const fn = pendingOpenRelease;
      pendingOpenRelease = null;
      if (fn) fn();
    },
    open(dbName, version = 1) {
      stats.opens += 1;
      const req = {
        result: null,
        error: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
        onblocked: null,
      };

      const finishOpen = () => {
        if (options.blockedOpen) {
          if (req.onblocked) req.onblocked({ target: req });
          return;
        }
        let entry = databases.get(dbName);
        const needsUpgrade = !entry || version > entry.version;
        if (!entry) {
          entry = { version, stores: new Map() };
          databases.set(dbName, entry);
        } else if (version > entry.version) {
          entry.version = version;
        }

        const db = {
          name: dbName,
          version: entry.version,
          closed: false,
          objectStoreNames: {
            contains: (name) => entry.stores.has(name),
          },
          createObjectStore(name) {
            if (!entry.stores.has(name)) {
              entry.stores.set(name, new Map());
            }
          },
          transaction(storeName, mode = 'readonly') {
            stats.transactions += 1;
            if (mode === 'readwrite') stats.readwriteTransactions += 1;
            else stats.readonlyTransactions += 1;

            const recordsMap = entry.stores.get(storeName);
            if (!recordsMap) {
              throw new Error(`Object store not found: ${storeName}`);
            }

            let pendingOps = 0;
            let failed = false;
            const tx = {
              error: null,
              oncomplete: null,
              onerror: null,
              onabort: null,
              objectStore() {
                const finishOp = () => {
                  pendingOps -= 1;
                  if (pendingOps === 0 && !failed) {
                    schedule(() => {
                      if (!failed && tx.oncomplete) tx.oncomplete({ target: tx });
                    });
                  }
                };
                const failOp = (innerReq, err) => {
                  failed = true;
                  innerReq.error = err;
                  tx.error = err;
                  if (innerReq.onerror) innerReq.onerror({ target: innerReq });
                  if (tx.onerror) tx.onerror({ target: tx });
                };
                return {
                  put(record) {
                    stats.puts += 1;
                    pendingOps += 1;
                    const innerReq = { result: undefined, error: null, onsuccess: null, onerror: null };
                    schedule(() => {
                      if (failed) return;
                      const prev = recordsMap.get(record.path);
                      const prevSize = prev && prev.data instanceof Uint8Array ? prev.data.byteLength : 0;
                      const nextSize = record.data instanceof Uint8Array ? record.data.byteLength : 0;
                      const projected = totalStoredBytes(recordsMap) - prevSize + nextSize;
                      if (projected > maxBytesQuota) {
                        const qErr = new Error('Simulated IDB QuotaExceededError');
                        qErr.name = 'QuotaExceededError';
                        failOp(innerReq, qErr);
                        return;
                      }
                      recordsMap.set(record.path, {
                        ...record,
                        data: record.data instanceof Uint8Array ? record.data.slice() : record.data,
                      });
                      innerReq.result = record.path;
                      if (innerReq.onsuccess) innerReq.onsuccess({ target: innerReq });
                      finishOp();
                    });
                    return innerReq;
                  },
                  get(key) {
                    stats.gets += 1;
                    pendingOps += 1;
                    const innerReq = { result: undefined, error: null, onsuccess: null, onerror: null };
                    schedule(() => {
                      if (failed) return;
                      const rec = recordsMap.get(key);
                      innerReq.result = rec
                        ? {
                            ...rec,
                            data: rec.data instanceof Uint8Array ? rec.data.slice() : rec.data,
                          }
                        : undefined;
                      if (innerReq.onsuccess) innerReq.onsuccess({ target: innerReq });
                      finishOp();
                    });
                    return innerReq;
                  },
                  delete(key) {
                    stats.deletes += 1;
                    pendingOps += 1;
                    const innerReq = { result: undefined, error: null, onsuccess: null, onerror: null };
                    schedule(() => {
                      if (failed) return;
                      recordsMap.delete(key);
                      if (innerReq.onsuccess) innerReq.onsuccess({ target: innerReq });
                      finishOp();
                    });
                    return innerReq;
                  },
                  getAll() {
                    stats.getAlls += 1;
                    pendingOps += 1;
                    const innerReq = { result: undefined, error: null, onsuccess: null, onerror: null };
                    schedule(() => {
                      if (failed) return;
                      innerReq.result = Array.from(recordsMap.values()).map((r) => ({
                        ...r,
                        data: r.data instanceof Uint8Array ? r.data.slice() : r.data,
                      }));
                      if (innerReq.onsuccess) innerReq.onsuccess({ target: innerReq });
                      finishOp();
                    });
                    return innerReq;
                  },
                };
              },
            };
            return tx;
          },
          close() {
            if (!this.closed) {
              this.closed = true;
              stats.closes += 1;
              stats.openHandles.delete(this);
            }
          },
        };

        stats.openHandles.add(db);
        req.result = db;
        if (needsUpgrade && req.onupgradeneeded) {
          req.onupgradeneeded({ target: req });
        }
        if (req.onsuccess) {
          req.onsuccess({ target: req });
        }
      };

      if (options.deferOpen) {
        pendingOpenRelease = finishOpen;
      } else {
        schedule(finishOpen);
      }

      return req;
    },
  };

  return idb;
}

function createMockOpfsWithSyncTracking(options = {}) {
  const files = new Map();
  const syncStats = {
    opened: 0,
    closed: 0,
    activeHandles: new Set(),
    readOps: 0,
    writeOps: 0,
    getDirCalls: 0,
  };

  let gateReadOpenResolve = null;
  let gateTarget = null;
  let failWriteOnKey = null;

  function makeFileHandle(name) {
    return {
      kind: 'file',
      name,
      async getFile() {
        const bytes = files.get(name) || new Uint8Array(0);
        return {
          size: bytes.byteLength,
          lastModified: 1000,
          async arrayBuffer() {
            syncStats.readOps += 1;
            return bytes.slice().buffer;
          },
        };
      },
      async createWritable() {
        const chunks = [];
        return {
          async write(data) {
            if (failWriteOnKey && name === failWriteOnKey) {
              const err = new Error('QuotaExceededError');
              err.name = 'QuotaExceededError';
              throw err;
            }
            chunks.push(data instanceof Uint8Array ? data.slice() : new Uint8Array(data));
          },
          async close() {
            let total = 0;
            for (const c of chunks) total += c.byteLength;
            const out = new Uint8Array(total);
            let off = 0;
            for (const c of chunks) {
              out.set(c, off);
              off += c.byteLength;
            }
            files.set(name, out);
            syncStats.writeOps += 1;
          },
          async abort() {},
        };
      },
      async createSyncAccessHandle() {
        if (gateTarget && name === gateTarget) {
          await new Promise((resolve) => {
            gateReadOpenResolve = resolve;
          });
        }
        let open = true;
        const handle = {
          getSize() {
            if (!open) throw new Error('SyncAccessHandle closed');
            return (files.get(name) || new Uint8Array(0)).byteLength;
          },
          truncate(size) {
            if (!open) throw new Error('SyncAccessHandle closed');
            const cur = files.get(name) || new Uint8Array(0);
            files.set(name, size === 0 ? new Uint8Array(0) : cur.slice(0, size));
          },
          write(view, { at = 0 } = {}) {
            if (!open) throw new Error('SyncAccessHandle closed');
            if (failWriteOnKey && name === failWriteOnKey) {
              const err = new Error('Sync write failure');
              if (options.failWriteAsQuota) err.name = 'QuotaExceededError';
              throw err;
            }
            const cur = files.get(name) || new Uint8Array(0);
            const needed = Math.max(cur.byteLength, at + view.byteLength);
            const next = new Uint8Array(needed);
            next.set(cur, 0);
            next.set(view, at);
            files.set(name, next);
            syncStats.writeOps += 1;
            return view.byteLength;
          },
          read(view, { at = 0 } = {}) {
            if (!open) throw new Error('SyncAccessHandle closed');
            const cur = files.get(name) || new Uint8Array(0);
            const slice = cur.subarray(at, Math.min(cur.byteLength, at + view.byteLength));
            view.set(slice, 0);
            syncStats.readOps += 1;
            return slice.byteLength;
          },
          flush() {},
          close() {
            if (open) {
              open = false;
              syncStats.closed += 1;
              syncStats.activeHandles.delete(handle);
            }
          },
        };
        syncStats.opened += 1;
        syncStats.activeHandles.add(handle);
        return handle;
      },
    };
  }

  const cacheDir = {
    kind: 'directory',
    name: DEFAULT_OPFS_CACHE_DIR,
    async getFileHandle(name, { create = false } = {}) {
      if (!files.has(name)) {
        if (!create) {
          const err = new Error(`NotFoundError: ${name}`);
          err.name = 'NotFoundError';
          throw err;
        }
        files.set(name, new Uint8Array(0));
      }
      return makeFileHandle(name);
    },
    async removeEntry(name) {
      files.delete(name);
    },
    async *entries() {
      for (const name of files.keys()) {
        yield [name, makeFileHandle(name)];
      }
    },
  };

  const opfsRoot = {
    kind: 'directory',
    name: '',
    async getDirectoryHandle(name) {
      syncStats.getDirCalls += 1;
      if (name === DEFAULT_OPFS_CACHE_DIR) {
        return cacheDir;
      }
      const err = new Error(`NotFoundError: ${name}`);
      err.name = 'NotFoundError';
      throw err;
    },
  };

  return {
    opfsRoot,
    cacheDir,
    files,
    syncStats,
    setGateTarget(target) {
      gateTarget = target;
    },
    releaseGate() {
      const fn = gateReadOpenResolve;
      gateReadOpenResolve = null;
      gateTarget = null;
      if (fn) fn();
    },
    hasPendingGate() {
      return typeof gateReadOpenResolve === 'function';
    },
    setFailWriteOnKey(key) {
      failWriteOnKey = key;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. IndexedDB /userdata Persistence, Debounced Coalescing, Batch Tx & Quota
// ---------------------------------------------------------------------------

test('userdata: debounced cross-tick write coalescing, read-your-own-writes, reload persistence, and clean close()', async () => {
  assert.equal(DEFAULT_WRITE_DEBOUNCE_MS, 0);
  const clock = createManualClock(5000);
  const idb = createInstrumentedIndexedDB();

  const store = new UserdataStore({
    indexedDB: idb,
    writeDebounceMs: 50,
    setTimeoutFn: clock.setTimeout,
    clearTimeoutFn: clock.clearTimeout,
  });

  const savePath = '/userdata/saves/slot0.sav';
  const payload1 = new TextEncoder().encode('AUTOSAVE_V1');
  const payload2 = new TextEncoder().encode('AUTOSAVE_V2');
  const payload3 = new TextEncoder().encode('AUTOSAVE_V3_FINAL_COMMIT');

  // Fire 3 saves across distinct timestamps within the 50ms debounce window.
  const p1 = store.saveFile(savePath, payload1, 1001);
  clock.advance(20);
  const p2 = store.saveFile(savePath, payload2, 1002);
  clock.advance(20);
  const p3 = store.saveFile(savePath, payload3, 1003);

  // Before debounce timer fires, zero IDB transactions should have run!
  assert.equal(idb.stats.transactions, 0);
  assert.equal(store.getStats().pendingDebouncedWrites, 1);
  assert.equal(store.getStats().coalescedWrites, 2);

  // Advance timer past debounce window -> single atomic write flushes all 3 waiters!
  clock.advance(60);
  const results = await Promise.all([p1, p2, p3]);
  for (const r of results) {
    assert.equal(r.path, savePath);
    assert.equal(r.size, payload3.byteLength);
    assert.equal(r.mtime, 1003);
  }

  const stats = store.getStats();
  assert.equal(stats.writes, 1);
  assert.equal(stats.debouncedFlushes, 1);
  assert.equal(stats.batchedTransactions, 1, 'Live commit + .tmp cleanup should share one atomic IDB transaction');
  // 1 put(tmp) + 1 get(tmp) + 1 batched(put(live)+delete(tmp)) = 3 IDB transactions total (down from 4)
  // plus 1 getAll() during initial index load for quota validation = 4 transactions total.
  assert.equal(idb.stats.readwriteTransactions, 2, 'Only 2 readwrite IDB transactions per atomic save (stage + atomic commit/cleanup)');

  // Read-your-own-writes: calling getFile() while a debounced write is pending flushes it immediately!
  const payload4 = new TextEncoder().encode('AUTOSAVE_V4_RYOW');
  const p4 = store.saveFile(savePath, payload4, 1004);
  assert.equal(store.getStats().pendingDebouncedWrites, 1);
  const readBack = await store.getFile(savePath);
  assert.deepEqual(readBack.data, payload4);
  await p4;
  assert.equal(clock.pendingTimeouts, 0);

  // Reload persistence: close store (verify IDB connection closed) and restore into fresh Emscripten-like FS.
  store.destroy();
  assert.equal(idb.stats.openHandles.size, 0, 'destroy() must close open IDB connection');

  const reloaded = new UserdataStore({ indexedDB: idb });
  const restoredFiles = new Map();
  let mkdirCalls = 0;
  const fsAdapter = {
    mkdirTree() {
      mkdirCalls += 1;
    },
    writeFile(filePath, data) {
      restoredFiles.set(filePath, new Uint8Array(data));
    },
  };
  const restoreRes = await reloaded.restoreAll(fsAdapter);
  assert.equal(restoreRes.restored, 1);
  assert.equal(restoreRes.timedOut, false);
  assert.equal(restoreRes.error, null);
  assert.deepEqual(restoredFiles.get(savePath), payload4);
  assert.equal(mkdirCalls, 2, '/userdata + /userdata/saves created once each');

  // Pending debounced writes rejected cleanly on close() with zero timer leaks.
  const store2 = new UserdataStore({
    indexedDB: idb,
    writeDebounceMs: 100,
    setTimeoutFn: clock.setTimeout,
    clearTimeoutFn: clock.clearTimeout,
  });
  const pendingOnClose = store2.saveFile('/userdata/saves/unflushed.sav', new Uint8Array([1, 2, 3]), 2000);
  assert.equal(clock.pendingTimeouts, 1);
  store2.close();
  assert.equal(clock.pendingTimeouts, 0, 'close() must cancel all debounce timers');
  await assert.rejects(pendingOnClose, (err) => err.code === 'STORE_CLOSED');

  reloaded.close();
  assert.equal(idb.stats.openHandles.size, 0);
});

test('userdata: QuotaExceededError during Phase-3 live commit recovers by cleaning .tmp and retrying', async () => {
  // Quota is 150 bytes: staging a 100-byte .tmp succeeds (100B <= 150B),
  // but writing live (100B + 100B = 200B > 150B) throws QuotaExceededError!
  // Cleaning up .tmp frees 100B so retrying live commit MUST succeed with zero data loss!
  const idb = createInstrumentedIndexedDB({ maxBytesQuota: 150 });
  const store = new UserdataStore({ indexedDB: idb });

  const savePath = '/userdata/saves/tight_quota.sav';
  const payload = new Uint8Array(100);
  for (let i = 0; i < payload.length; i += 1) payload[i] = (i * 13) & 0xff;

  const res = await store.saveFile(savePath, payload, 9000);
  assert.equal(res.path, savePath);
  assert.equal(res.size, 100);

  const loaded = await store.getFile(savePath);
  assert.deepEqual(loaded.data, payload);
  assert.equal(computeChecksum(loaded.data), computeChecksum(payload));

  // Verify no .tmp artifact left behind and batch deletePrefix uses single readwrite transaction.
  const dbEntry = idb.databases.get('playgta6-userdata');
  const rawMap = dbEntry.stores.get('files');
  assert.equal(rawMap.has(`${savePath}${TEMP_SUFFIX}`), false);
  assert.equal(rawMap.has(savePath), true);

  store.close();
  assert.equal(idb.stats.openHandles.size, 0);
});

test('userdata: zero leaked IDB connections on close() mid-open, onblocked, and batched deletePrefix', async () => {
  // 1. close() while indexedDB.open() is still pending -> late-resolving DB connection is closed immediately!
  const deferredIdb = createInstrumentedIndexedDB({ deferOpen: true });
  const store1 = new UserdataStore({ indexedDB: deferredIdb });
  const openPromise = store1._openDb();
  store1.close();
  deferredIdb.releasePendingOpen();
  await assert.rejects(openPromise, /closed during open/);
  assert.equal(deferredIdb.stats.openHandles.size, 0, 'Late-opened IDB handle must be closed immediately');
  assert.equal(deferredIdb.stats.closes, 1);

  // 2. blocked open rejects cleanly instead of hanging forever.
  const blockedIdb = createInstrumentedIndexedDB({ blockedOpen: true });
  const store2 = new UserdataStore({ indexedDB: blockedIdb });
  await assert.rejects(store2._openDb(), /blocked/);
  store2.close();

  // 3. deletePrefix batches multiple keys into a single readwrite IDB transaction.
  const idb = createInstrumentedIndexedDB();
  const store3 = new UserdataStore({ indexedDB: idb });
  await store3.saveFile('/userdata/batch/a.sav', new Uint8Array([1]), 1);
  await store3.saveFile('/userdata/batch/b.sav', new Uint8Array([2]), 2);
  await store3.saveFile('/userdata/batch/c.sav', new Uint8Array([3]), 3);
  const rwBefore = idb.stats.readwriteTransactions;
  const deleted = await store3.deletePrefix('/userdata/batch');
  assert.equal(deleted, 3);
  assert.equal(
    idb.stats.readwriteTransactions - rwBefore,
    1,
    'deletePrefix should delete all keys + .tmp siblings in 1 batched readwrite transaction'
  );
  store3.close();
  assert.equal(idb.stats.openHandles.size, 0);
});

test('userdata: classic Web Worker VM execution (importScripts + globalThis.PlayGta6Userdata) parity', async () => {
  const source = fs.readFileSync(path.resolve('web/workers/userdata.js'), 'utf8');
  const sandbox = {
    TextEncoder,
    TextDecoder,
    Uint8Array,
    Int16Array,
    ArrayBuffer,
    Map,
    Set,
    Promise,
    Date,
    Math,
    Error,
    TypeError,
    RangeError,
    Number,
    Object,
    Array,
    JSON,
    setTimeout,
    clearTimeout,
    performance,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.runInNewContext(source, sandbox, { filename: 'userdata.js' });

  assert.ok(sandbox.PlayGta6Userdata, 'globalThis.PlayGta6Userdata must be populated in classic Worker');
  assert.equal(sandbox.PlayGta6Userdata.DEFAULT_WRITE_DEBOUNCE_MS, 0);

  const workerStore = new sandbox.PlayGta6Userdata.UserdataStore({ storageMode: 'memory' });
  await workerStore.saveFile('/userdata/worker/save.bin', new Uint8Array([7, 8, 9]), 42);
  const loaded = await workerStore.getFile('/userdata/worker/save.bin');
  assert.deepEqual(Array.from(loaded.data), [7, 8, 9]);
  workerStore.destroy();
});

// ---------------------------------------------------------------------------
// 2. OPFS Chunk Cache Bounded Eviction, Handle Cleanup, Coalescing & Abort
// ---------------------------------------------------------------------------

test('opfs_cache: maxEntries bounded LRU eviction, cached dir handle, concurrent read coalescing, and per-key write serialization', async () => {
  const mock = createMockOpfsWithSyncTracking();
  const cache = new OpfsChunkCache({
    opfsRoot: mock.opfsRoot,
    maxBytes: null,
    maxEntries: 3,
    indexFlushDelayMs: 50,
  });

  await cache.init();
  await cache.put('c1.bin', new Uint8Array([1, 1, 1]));
  await cache.put('c2.bin', new Uint8Array([2, 2, 2]));
  await cache.put('c3.bin', new Uint8Array([3, 3, 3]));
  assert.deepEqual(cache.getLruKeys(), ['c1.bin', 'c2.bin', 'c3.bin']);

  // Cached OPFS directory handle avoids repeated root.getDirectoryHandle IPC across puts/gets.
  const dirCallsAfterInit = mock.syncStats.getDirCalls;
  await cache.get('c1.bin'); // Touch c1 -> LRU order becomes c2, c3, c1
  assert.equal(mock.syncStats.getDirCalls, dirCallsAfterInit, 'Cached cacheDir should skip redundant getDirectoryHandle IPC');

  // 4th put exceeds maxEntries=3 -> evicts oldest unpinned 'c2.bin'.
  const put4 = await cache.put('c4.bin', new Uint8Array([4, 4, 4]));
  assert.equal(put4.evictedEntries, 1);
  assert.equal(cache.has('c2.bin'), false);
  assert.deepEqual(cache.getLruKeys(), ['c3.bin', 'c1.bin', 'c4.bin']);

  // Concurrent reads of the same key coalesce into ONE underlying SyncAccessHandle read.
  cache.closeAllHandles();
  const readsBefore = mock.syncStats.readOps;
  mock.setGateTarget('c4.bin');
  const r1 = cache.get('c4.bin', { touch: false });
  const r2 = cache.get('c4.bin', { touch: false });
  const r3 = cache.get('c4.bin', { touch: false });
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(mock.hasPendingGate(), true);
  mock.releaseGate();
  const [b1, b2, b3] = await Promise.all([r1, r2, r3]);
  assert.deepEqual(b1, new Uint8Array([4, 4, 4]));
  assert.deepEqual(b2, new Uint8Array([4, 4, 4]));
  assert.deepEqual(b3, new Uint8Array([4, 4, 4]));
  assert.equal(mock.syncStats.readOps - readsBefore, 1, '3 concurrent reads should perform only 1 OPFS read');
  assert.equal(cache.getStats().coalescedReads, 2);

  // Mutating returned buffer from a coalesced read does not affect other callers.
  b2[0] = 99;
  assert.equal(b1[0], 4);
  assert.equal(b3[0], 4);

  // Concurrent writes to the same key serialize cleanly without corrupting final bytes.
  const w1 = cache.put('c4.bin', new Uint8Array([10, 10, 10, 10]));
  const w2 = cache.put('c4.bin', new Uint8Array([20, 20]));
  await Promise.all([w1, w2]);
  assert.deepEqual(await cache.get('c4.bin'), new Uint8Array([20, 20]));

  await cache.destroy();
  assert.equal(mock.syncStats.activeHandles.size, 0, 'Zero leaked SyncAccessHandles after destroy()');
  assert.equal(mock.syncStats.closed, mock.syncStats.opened);
});

test('opfs_cache: zero leaked SyncAccessHandles on error, non-pooled teardown race, and prefetch abort on destroy()', async () => {
  // 1. Non-pooled mode (maxOpenSyncHandles: 0) with closeAllHandles() while createSyncAccessHandle is pending.
  const mock = createMockOpfsWithSyncTracking();
  const cache = new OpfsChunkCache({
    opfsRoot: mock.opfsRoot,
    maxOpenSyncHandles: 0,
    indexFlushDelayMs: 0,
  });
  await cache.put('race.bin', new Uint8Array([9, 8, 7]));
  assert.equal(mock.syncStats.activeHandles.size, 0);

  mock.setGateTarget('race.bin');
  const raceRead = cache.get('race.bin', { touch: false });
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(mock.hasPendingGate(), true);
  cache.closeAllHandles();
  mock.releaseGate();
  const raceBytes = await raceRead;
  assert.deepEqual(raceBytes, new Uint8Array([9, 8, 7]));
  assert.equal(mock.syncStats.activeHandles.size, 0, 'Non-pooled SyncAccessHandle must close immediately if generation changed');

  // 2. SyncAccessHandle write error closes handle cleanly with zero leaks.
  mock.setFailWriteOnKey('err.bin');
  await assert.rejects(() => cache.put('err.bin', new Uint8Array([5, 5])));
  mock.setFailWriteOnKey(null);
  assert.equal(mock.syncStats.activeHandles.size, 0);
  assert.equal(mock.syncStats.closed, mock.syncStats.opened);

  // 3. destroy() cleanly aborts an in-flight prefetchChunks() batch and prevents stale OPFS writes!
  let releaseFetcher = null;
  let fetchSignalAborted = false;
  let fetchCalls = 0;
  const prefetchPromise = cache.prefetchChunks(
    ['pf1.bin', 'pf2.bin', 'pf3.bin'],
    async (_desc, { signal }) => {
      fetchCalls += 1;
      await new Promise((resolve) => {
        releaseFetcher = resolve;
      });
      fetchSignalAborted = Boolean(signal && signal.aborted);
      return new Uint8Array([42, 42]);
    },
    { concurrency: 1 }
  );
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(typeof releaseFetcher, 'function');

  // Trigger teardown while prefetch is awaiting network fetch.
  const destroyPromise = cache.destroy({ abort: true });
  releaseFetcher();
  const pfRes = await prefetchPromise;
  await destroyPromise;

  assert.equal(fetchSignalAborted, true, 'destroy() must abort active prefetch AbortSignal');
  assert.equal(pfRes.aborted, true);
  assert.equal(fetchCalls, 1, 'Aborted prefetch must not start remaining chunks');
  assert.equal(cache.has('pf1.bin'), false, 'Aborted prefetch must not write fetched bytes after teardown');
  assert.equal(mock.syncStats.activeHandles.size, 0);
  assert.equal(mock.syncStats.closed, mock.syncStats.opened);
});

// ---------------------------------------------------------------------------
// 3. Worker Watchdog & SessionController Zero-Churn Steady State & Teardown
// ---------------------------------------------------------------------------

test('worker_pool watchdog: steady-state heartbeats reuse callback with zero timer/closure/listener leaks across restart cycles', async () => {
  const clock = createManualClock(0);
  const allWorkers = [];

  for (let cycle = 0; cycle < 5; cycle += 1) {
    let activeAbortSignals = 0;
    const pool = new WorkerPool({
      workerFactory: () => {
        const poolListeners = { message: new Set(), error: new Set(), messageerror: new Set(), exit: new Set() };
        const workerListeners = new Set();
        let terminated = false;
        const workerScope = {
          addEventListener(type, fn) {
            if (type === 'message') workerListeners.add(fn);
          },
          removeEventListener(type, fn) {
            if (type === 'message') workerListeners.delete(fn);
          },
          postMessage(msg) {
            if (terminated) return;
            for (const fn of [...poolListeners.message]) fn({ data: msg });
          },
        };
        const unsub = serveWorkerPool(
          {
            pingTask: async (x, ctx) => {
              activeAbortSignals += 1;
              ctx.signal.addEventListener('abort', () => {
                activeAbortSignals -= 1;
              });
              return x + 1;
            },
          },
          { scope: workerScope }
        );
        const w = {
          get terminated() {
            return terminated;
          },
          listenerCount() {
            let n = workerListeners.size;
            for (const s of Object.values(poolListeners)) n += s.size;
            return n;
          },
          addEventListener(type, fn) {
            poolListeners[type]?.add(fn);
          },
          removeEventListener(type, fn) {
            poolListeners[type]?.delete(fn);
          },
          postMessage(msg) {
            if (terminated) throw new Error('terminated');
            for (const fn of [...workerListeners]) fn({ data: msg });
          },
          terminate() {
            terminated = true;
            unsub();
          },
        };
        allWorkers.push(w);
        return w;
      },
      maxWorkers: 2,
      minWarmWorkers: 1,
      watchdogIntervalMs: 100,
      stallTimeoutMs: 500,
      now: clock.now,
      // Intentionally supply setTimeout/clearTimeout without setInterval to test
      // timeout-chained watchdog callback reuse!
      setTimeout: clock.setTimeout,
      clearTimeout: clock.clearTimeout,
    });

    pool.warmUp(1);
    assert.equal(await pool.submit('pingTask', cycle), cycle + 1);

    const cbStartIdx = clock.timeoutCallbacks.length;
    clock.advance(2000); // 20 steady-state heartbeat ticks!
    const watchdogCbs = clock.timeoutCallbacks.slice(cbStartIdx);
    assert.equal(watchdogCbs.length, 20);
    // Every single watchdog tick reuses the exact same bound callback function instance!
    const uniqueCbs = new Set(watchdogCbs);
    assert.equal(uniqueCbs.size, 1, 'Watchdog timeout ticks must reuse a single bound callback (zero closure churn)');

    const health = pool.getHealthSnapshot();
    assert.equal(health.watchdogPingsSent, 20);
    assert.equal(health.watchdogPongsReceived, 20);
    assert.equal(health.stalledWorkers, 0);

    await pool.destroy();
    assert.equal(clock.pending, 0, `Cycle ${cycle}: zero pending timers after destroy()`);
    assert.equal(pool.getHealthSnapshot().activeTimers, 0);
  }

  for (const w of allWorkers) {
    assert.equal(w.terminated, true);
    assert.equal(w.listenerCount(), 0, 'Zero worker/pool event listener leaks');
  }
});

test('session_controller: zero-listener fast path, detached GPUDevice ref release across restarts, and post-destroy guards', async () => {
  let now = 1000;
  const devices = [];
  const attachedWorkers = [];

  const makeMockWorker = () => {
    const listeners = new Set();
    const w = {
      addEventListener(type, fn) {
        if (type === 'message') listeners.add(fn);
      },
      removeEventListener(type, fn) {
        if (type === 'message') listeners.delete(fn);
      },
      get listenerCount() {
        return listeners.size;
      },
    };
    attachedWorkers.push(w);
    return w;
  };

  const controller = new RuntimeSessionController({
    now: () => (now += 16),
    fetchImpl: async () => ({
      ok: true,
      status: 200,
      async json() {
        return { ok: true, coopCoep: true, hasWasmBinary: true };
      },
    }),
    capabilityProbe: async () => ({
      crossOriginIsolated: true,
      sharedArrayBuffer: true,
      webgpu: true,
      wasm64: true,
      opfs: true,
      gamepad: true,
      audioWorklet: true,
    }),
    startWasmRuntime: async () => {
      let resolveLost;
      const device = {
        label: `gpu-${devices.length}`,
        lost: new Promise((resolve) => {
          resolveLost = resolve;
        }),
        resolveLost,
      };
      devices.push(device);
      return {
        gpuDevice: device,
        wgpuWorker: makeMockWorker(),
        stop() {},
      };
    },
  });

  // Run 4 full start/restart cycles and steady-state splash frame events.
  await controller.start();
  for (let i = 0; i < 60; i += 1) {
    const res = controller.recordSplashFramePresented({ ok: true, frameIndex: i });
    assert.equal(res.handled, true);
  }
  assert.equal(controller.getSplashStats().framesPresented, 60);

  for (let cycle = 0; cycle < 3; cycle += 1) {
    const prevAttachment = controller._gpuDeviceAttachment;
    assert.ok(prevAttachment && prevAttachment.device);
    await controller.restart();
    assert.equal(controller.getState(), SESSION_STATE.RUNNING_WASM);
    assert.equal(controller.getMode(), SESSION_MODE.WASM);
    // Detached attachment cleared strong device & options refs to prevent GPUDevice retention!
    assert.equal(prevAttachment.device, null, 'Detached GPUDevice attachment must release device ref');
    assert.equal(prevAttachment.options, null, 'Detached GPUDevice attachment must release options ref');
  }

  // Late device.lost on a detached older device must be ignored completely.
  devices[0].resolveLost({ reason: 'unknown', message: 'stale old device lost' });
  await new Promise((r) => setImmediate(r));
  assert.equal(controller.getDeviceHealth().lossCount, 0);

  await controller.destroy();
  for (const w of attachedWorkers) {
    assert.equal(w.listenerCount, 0, 'All attached worker listeners must be removed on stop/destroy');
  }

  // Post-destroy registrations must be ignored without leaking listeners!
  const lateWorker = makeMockWorker();
  controller.attachWorker(lateWorker);
  assert.equal(lateWorker.listenerCount, 0, 'attachWorker after destroy() must not add listener');
  controller.onStateChange(() => {});
  controller.onStatusUpdate(() => {});
  controller.onTelemetry(() => {});
  controller.onSplashFrame(() => {});
  assert.equal(controller.getStats().activeListenerCount, 0, 'Post-destroy listener registrations must not accumulate');
});
