'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

const userdataMod = require('../web/workers/userdata.js');
const wasmImportsMod = require('../web/workers/loader_wasm_imports.js');
const { BrowserStorageManager } = await import('../web/storage/storage_manager.js');

const { UserdataStore, formatUserdataError, DEFAULT_DB_NAME, DEFAULT_STORE_NAME } = userdataMod;

/**
 * Creates a faithful sloppy-mode Emscripten release FS replica:
 * - `ErrnoError` is a plain class NOT extending `Error`, so `String(err) === '[object Object]'`.
 * - `FS.writeFile(path, data, opts = {})` runs `opts.flags = opts.flags || 'w'` in sloppy mode:
 *   passing a numeric mtime as 3rd arg silently leaves `opts.flags === undefined`, causing
 *   `FS.open` to omit `O_CREAT` and throw `new ErrnoError(44)` (ENOENT) on new files or
 *   `new ErrnoError(8)` (EBADF) on existing files!
 */
function createRealisticEmscriptenFS(options = {}) {
  const ctx = vm.createContext({
    Uint8Array,
    ArrayBuffer,
    TextEncoder,
    Date,
    Set,
    Map,
    Error,
    Object,
  });

  const factory = vm.runInContext(
    `(function createFS(opts) {
      var DIR_MODE = 16877;  // 0o040755
      var FILE_MODE = 33188; // 0o100644
      var O_WRONLY = 1;
      var O_RDWR = 2;
      var O_CREAT = 64;
      var O_TRUNC = 512;

      class ErrnoError {
        constructor(errno) {
          this.name = 'ErrnoError';
          this.errno = errno;
        }
      }

      var dirs = new Set(['/']);
      var files = new Map();

      function norm(p) {
        var clean = String(p).replace(/\\/+/g, '/');
        return clean.length > 1 && clean.endsWith('/') ? clean.slice(0, -1) : clean;
      }

      function parentOf(p) {
        var idx = p.lastIndexOf('/');
        return idx <= 0 ? '/' : p.slice(0, idx);
      }

      function modeStringToFlags(str) {
        if (str === 'r') return 0;
        if (str === 'w') return O_WRONLY | O_CREAT | O_TRUNC;
        if (str === 'w+') return O_RDWR | O_CREAT | O_TRUNC;
        throw new Error('Unknown file open mode: ' + str);
      }

      var FS = {
        ErrnoError: ErrnoError,
        _dirs: dirs,
        _files: files,
        isDir: function (mode) {
          return (mode & 61440) === 16384;
        },
        isFile: function (mode) {
          return (mode & 61440) === 32768;
        },
        mkdir: function (dirPath) {
          var target = norm(dirPath);
          if (dirs.has(target) || files.has(target)) {
            throw new ErrnoError(20); // EEXIST
          }
          var parent = parentOf(target);
          if (!dirs.has(parent)) {
            throw new ErrnoError(44); // ENOENT
          }
          dirs.add(target);
        },
        mkdirTree: function (dirPath) {
          var target = norm(dirPath);
          if (opts.throwEexistOnMkdirTree && dirs.has(target)) {
            throw new ErrnoError(20); // EEXIST
          }
          var parts = target.split('/');
          var d = '';
          for (var i = 0; i < parts.length; i += 1) {
            if (!parts[i]) continue;
            d += '/' + parts[i];
            try {
              FS.mkdir(d);
            } catch (e) {
              if (e.errno !== 20) throw e;
            }
          }
        },
        open: function (filePath, flags) {
          var target = norm(filePath);
          var parsedFlags = typeof flags === 'string' ? modeStringToFlags(flags) : flags;
          var parent = parentOf(target);
          if (!dirs.has(parent)) {
            throw new ErrnoError(44); // ENOENT
          }
          if (dirs.has(target)) {
            throw new ErrnoError(31); // EISDIR
          }
          var exists = files.has(target);
          if (!exists) {
            if (!(parsedFlags & O_CREAT)) {
              throw new ErrnoError(44); // ENOENT
            }
            files.set(target, { bytes: new Uint8Array(0), mtime: Date.now() });
          } else if (parsedFlags & O_TRUNC) {
            files.set(target, { bytes: new Uint8Array(0), mtime: Date.now() });
          }
          return { path: target, flags: parsedFlags };
        },
        write: function (stream, buffer, offset, length) {
          if (!((stream.flags & O_WRONLY) || (stream.flags & O_RDWR))) {
            throw new ErrnoError(8); // EBADF
          }
          var entry = files.get(stream.path);
          if (!entry) {
            throw new ErrnoError(44);
          }
          entry.bytes = new Uint8Array(buffer.buffer, buffer.byteOffset + offset, length).slice();
          return length;
        },
        close: function () {},
        writeFile: function (filePath, data, writeOpts) {
          if (typeof opts.onBeforeWriteFile === 'function') {
            opts.onBeforeWriteFile(filePath, data, writeOpts, ErrnoError);
          }
          if (writeOpts === undefined) {
            writeOpts = {};
          }
          // Exact Emscripten sloppy-mode line: assigning .flags on a primitive number silently does nothing!
          writeOpts.flags = writeOpts.flags || 'w';
          var stream = FS.open(filePath, writeOpts.flags, writeOpts.mode);
          if (typeof data === 'string') {
            var buf = new TextEncoder().encode(data);
            FS.write(stream, buf, 0, buf.byteLength);
          } else if (ArrayBuffer.isView(data)) {
            FS.write(stream, data, 0, data.byteLength);
          } else {
            throw new Error('Unsupported data type');
          }
          FS.close(stream);
        },
        utime: function (filePath, _atime, mtime) {
          var target = norm(filePath);
          var entry = files.get(target);
          if (!entry) {
            throw new ErrnoError(44);
          }
          entry.mtime = mtime;
        },
        unlink: function (filePath) {
          var target = norm(filePath);
          if (!files.has(target)) {
            throw new ErrnoError(44);
          }
          files.delete(target);
        },
        readFile: function (filePath) {
          var target = norm(filePath);
          var entry = files.get(target);
          if (!entry) {
            throw new ErrnoError(44);
          }
          return entry.bytes.slice();
        },
        stat: function (p) {
          var target = norm(p);
          if (files.has(target)) {
            var e = files.get(target);
            return { mode: FILE_MODE, size: e.bytes.byteLength, mtime: new Date(e.mtime) };
          }
          if (dirs.has(target)) {
            return { mode: DIR_MODE, size: 0, mtime: new Date(0) };
          }
          throw new ErrnoError(44);
        },
      };
      return FS;
    })`,
    ctx,
  );

  return factory(options);
}

/**
 * Lightweight mock IndexedDB supporting concurrent opens, `InvalidStateError` injection,
 * and `ev.target.error`-only error reporting.
 */
function createMockIndexedDB(options = {}) {
  const databases = new Map();
  let txCount = 0;

  function schedule(fn) {
    queueMicrotask(fn);
  }

  function cloneValue(rec) {
    if (!rec || typeof rec !== 'object') return rec;
    const out = { ...rec };
    if (options.preserveRawPayloads) {
      return out;
    }
    if (rec.data instanceof Uint8Array) {
      out.data = rec.data.slice();
    } else if (rec.data instanceof ArrayBuffer) {
      out.data = rec.data.slice(0);
    }
    return out;
  }

  function makeStore(recordsMap) {
    return {
      put(record) {
        const req = { result: undefined, error: null, onsuccess: null, onerror: null };
        schedule(() => {
          recordsMap.set(record.path, cloneValue(record));
          req.result = record.path;
          if (req.onsuccess) req.onsuccess({ target: req });
        });
        return req;
      },
      get(key) {
        const req = { result: undefined, error: null, onsuccess: null, onerror: null };
        schedule(() => {
          const rec = recordsMap.get(key);
          req.result = rec ? cloneValue(rec) : undefined;
          if (req.onsuccess) req.onsuccess({ target: req });
        });
        return req;
      },
      delete(key) {
        const req = { result: undefined, error: null, onsuccess: null, onerror: null };
        schedule(() => {
          recordsMap.delete(key);
          if (req.onsuccess) req.onsuccess({ target: req });
        });
        return req;
      },
      getAll() {
        const req = { result: undefined, error: null, onsuccess: null, onerror: null };
        schedule(() => {
          if (options.failGetAllViaEventTargetError) {
            const eventErr = new Error('IDB getAll failed via target.error');
            eventErr.name = 'UnknownError';
            if (req.onerror) {
              req.onerror({ type: 'error', target: { error: eventErr } });
            }
            return;
          }
          req.result = Array.from(recordsMap.values()).map((r) => cloneValue(r));
          if (req.onsuccess) req.onsuccess({ target: req });
        });
        return req;
      },
    };
  }

  return {
    databases,
    open(dbName, version = 1) {
      const req = {
        result: null,
        error: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
        onblocked: null,
      };

      schedule(() => {
        if (options.failOpenViaEventTargetError) {
          const eventErr = new Error('IDB open failed via target.error');
          eventErr.name = 'SecurityError';
          if (req.onerror) {
            req.onerror({ type: 'error', target: { error: eventErr } });
          }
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
          objectStoreNames: {
            contains: (name) => entry.stores.has(name),
          },
          createObjectStore(name) {
            if (!entry.stores.has(name)) {
              entry.stores.set(name, new Map());
            }
            return makeStore(entry.stores.get(name));
          },
          transaction(storeName) {
            txCount += 1;
            if (options.failFirstTransactionInvalidState && txCount === 1) {
              const err = new Error('The database connection is closing.');
              err.name = 'InvalidStateError';
              throw err;
            }
            if (!entry.stores.has(storeName)) {
              throw new Error(`Object store not found: ${storeName}`);
            }
            const tx = {
              error: null,
              oncomplete: null,
              onerror: null,
              onabort: null,
              objectStore(name) {
                const map = entry.stores.get(name);
                const inner = makeStore(map);
                const wrap = (fn) => (...args) => {
                  const innerReq = fn(...args);
                  if (!options.failGetAllViaEventTargetError) {
                    schedule(() => {
                      schedule(() => {
                        if (tx.oncomplete) tx.oncomplete({ target: tx });
                      });
                    });
                  }
                  return innerReq;
                };
                return {
                  put: wrap(inner.put),
                  get: wrap(inner.get),
                  delete: wrap(inner.delete),
                  getAll: wrap(inner.getAll),
                };
              },
            };
            return tx;
          },
          close() {},
        };

        req.result = db;
        if (needsUpgrade && req.onupgradeneeded) {
          req.onupgradeneeded({ target: req });
        }
        if (req.onsuccess) {
          req.onsuccess({ target: req });
        }
      });

      return req;
    },
  };
}

function makeDeterministicBytes(len, seed) {
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) {
    out[i] = (seed + i * 31) & 0xff;
  }
  return out;
}

test('Emscripten FS.writeFile reproduces #2419 when numeric mtime is passed as 3rd arg, and restoreAll fixes it for all 6 nested /userdata/saves files', async () => {
  // 1. Sanity-check that our Emscripten FS replica reproduces the exact live Chrome bug:
  //    FS.writeFile(path, bytes, mtime) throws plain ErrnoError(44) whose String() is "[object Object]".
  const probeFs = createRealisticEmscriptenFS();
  probeFs.mkdirTree('/userdata/saves');
  let caughtProbe = null;
  try {
    probeFs.writeFile('/userdata/saves/probe.bin', new Uint8Array([1, 2, 3]), 1700000000000);
  } catch (err) {
    caughtProbe = err;
  }
  assert.ok(caughtProbe, 'Passing numeric mtime as 3rd arg to Emscripten FS.writeFile must throw');
  assert.equal(caughtProbe.name, 'ErrnoError');
  assert.equal(caughtProbe.errno, 44);
  assert.equal(String(caughtProbe), '[object Object]');

  // 2. Save 6 nested /userdata/saves files totaling 9977 bytes (matching Chrome diagnostic report).
  const mockIdb = createMockIndexedDB();
  const writerStore = new UserdataStore({ indexedDB: mockIdb });
  const fixtures = [
    { path: '/userdata/saves/default/local/c-profile/b-settings', bytes: makeDeterministicBytes(2048, 1), mtime: 1700000001000 },
    { path: '/userdata/saves/default/local/c-profile/b-calibration', bytes: makeDeterministicBytes(512, 2), mtime: 1700000002000 },
    { path: '/userdata/saves/default/local/c-profile/.display-name', bytes: makeDeterministicBytes(64, 3), mtime: 1700000003000 },
    { path: '/userdata/saves/default/local/c-save0/b-header', bytes: makeDeterministicBytes(1024, 4), mtime: 1700000004000 },
    { path: '/userdata/saves/default/local/c-save0/b-payload', bytes: makeDeterministicBytes(6000, 5), mtime: 1700000005000 },
    { path: '/userdata/saves/default/local/c-save0/.display-name', bytes: makeDeterministicBytes(329, 6), mtime: 1700000006000 },
  ];
  const totalBytes = fixtures.reduce((sum, f) => sum + f.bytes.byteLength, 0);
  assert.equal(totalBytes, 9977);

  for (const f of fixtures) {
    await writerStore.saveFile(f.path, f.bytes, f.mtime);
  }
  writerStore.close();

  // 3. Fresh boot with realistic Emscripten FS via loader_wasm_imports.js buildRuntimeModuleConfig preRun.
  const bootStore = new UserdataStore({ indexedDB: mockIdb });
  const bootFs = createRealisticEmscriptenFS();
  const reports = [];
  const runDepsAdded = [];
  const runDepsRemoved = [];

  const config = wasmImportsMod.buildRuntimeModuleConfig({
    userdataStore: bootStore,
    reportFn: (msg) => reports.push(msg),
  });

  await new Promise((resolve) => {
    const mod = {
      FS: bootFs,
      addRunDependency(name) {
        runDepsAdded.push(name);
      },
      removeRunDependency(name) {
        runDepsRemoved.push(name);
        if (name === 'userdata-restore') {
          resolve();
        }
      },
    };
    for (const fn of config.preRun) {
      fn(mod);
    }
  });

  assert.deepEqual(runDepsAdded, ['userdata-restore']);
  assert.deepEqual(runDepsRemoved, ['userdata-restore']);
  assert.equal(reports.includes('userdata restored (6 files)'), true, `Unexpected reports: ${JSON.stringify(reports)}`);
  assert.equal(
    reports.some((r) => r.includes('[object Object]') || r.includes('userdata restore skipped')),
    false,
  );

  for (const f of fixtures) {
    assert.deepEqual(bootFs.readFile(f.path), f.bytes, `Byte mismatch for ${f.path}`);
    assert.equal(bootFs.stat(f.path).mtime.getTime(), f.mtime, `mtime mismatch for ${f.path}`);
  }
  bootStore.close();
});

test('restoreAll handles pre-existing directories (EEXIST plain ErrnoError objects) and overwriting existing files cleanly', async () => {
  const mockIdb = createMockIndexedDB();
  const store = new UserdataStore({ indexedDB: mockIdb });
  const v1 = new Uint8Array([1, 2, 3, 4]);
  const v2 = new Uint8Array([9, 8, 7, 6, 5]);
  const nested = new TextEncoder().encode('nested-profile-settings');

  await store.saveFile('/userdata/config.bin', v2, 1700001000000);
  await store.saveFile('/userdata/saves/slot0/profile.dat', nested, 1700001000500);

  // Case A: mkdirTree throws plain ErrnoError(20) on existing dirs, and /userdata/config.bin already exists.
  const fsWithEexistTree = createRealisticEmscriptenFS({ throwEexistOnMkdirTree: true });
  fsWithEexistTree.mkdir('/userdata');
  fsWithEexistTree.mkdir('/userdata/saves');
  fsWithEexistTree.mkdir('/userdata/saves/slot0');
  fsWithEexistTree.writeFile('/userdata/config.bin', v1);

  const resA = await store.restoreAll(fsWithEexistTree);
  assert.deepEqual(resA, { restored: 2, skipped: 0, timedOut: false, error: null });
  assert.deepEqual(fsWithEexistTree.readFile('/userdata/config.bin'), v2);
  assert.deepEqual(fsWithEexistTree.readFile('/userdata/saves/slot0/profile.dat'), nested);

  // Case B: mkdir-only adapter (no mkdirTree) where mkdir throws plain ErrnoError(20) on existing dirs,
  // and writeFile refuses overwrite with plain ErrnoError(20) until unlink() is called.
  const fsStrictOverwrite = createRealisticEmscriptenFS({
    onBeforeWriteFile(filePath, _data, _opts, ErrnoError) {
      if (fsStrictOverwrite._files.has(filePath)) {
        throw new ErrnoError(20); // EEXIST
      }
    },
  });
  fsStrictOverwrite.mkdir('/userdata');
  fsStrictOverwrite.mkdir('/userdata/saves');
  fsStrictOverwrite.mkdir('/userdata/saves/slot0');
  fsStrictOverwrite.writeFile('/userdata/config.bin', v1);
  delete fsStrictOverwrite.mkdirTree;

  const resB = await store.restoreAll(fsStrictOverwrite);
  assert.deepEqual(resB, { restored: 2, skipped: 0, timedOut: false, error: null });
  assert.deepEqual(fsStrictOverwrite.readFile('/userdata/config.bin'), v2);
  assert.deepEqual(fsStrictOverwrite.readFile('/userdata/saves/slot0/profile.dat'), nested);

  store.close();
});

test('restoreAll handles Uint8Array, ArrayBuffer, cross-realm ArrayBuffer/Uint8Array, subarray views, and SharedArrayBuffer views', async () => {
  const mockIdb = createMockIndexedDB({ preserveRawPayloads: true });
  const store = new UserdataStore({ indexedDB: mockIdb });
  // Ensure DB and store exist.
  await store.saveFile('/userdata/seed.bin', new Uint8Array([0xaa]), 100);
  await store.deleteFile('/userdata/seed.bin');

  const rawMap = mockIdb.databases.get(DEFAULT_DB_NAME).stores.get(DEFAULT_STORE_NAME);

  const ab = new Uint8Array([10, 20, 30, 40]).buffer;
  const crossRealmAb = vm.runInNewContext('new Uint8Array([50, 60, 70]).buffer');
  const crossRealmU8 = vm.runInNewContext('new Uint8Array([80, 90, 100, 110])');
  const backing = new Uint8Array([0, 1, 2, 3, 4, 5, 6]);
  const subarrayView = backing.subarray(2, 5); // [2, 3, 4]
  const int16View = new Int16Array([0x0201, 0x0403]);
  const expectedInt16Bytes = new Uint8Array(int16View.buffer, int16View.byteOffset, int16View.byteLength).slice();

  rawMap.set('/userdata/types/arraybuffer.bin', { path: '/userdata/types/arraybuffer.bin', data: ab, mtime: 1001 });
  rawMap.set('/userdata/types/cross_ab.bin', { path: '/userdata/types/cross_ab.bin', data: crossRealmAb, mtime: 1002 });
  rawMap.set('/userdata/types/cross_u8.bin', { path: '/userdata/types/cross_u8.bin', data: crossRealmU8, mtime: 1003 });
  rawMap.set('/userdata/types/subarray.bin', { path: '/userdata/types/subarray.bin', data: subarrayView, mtime: 1004 });
  rawMap.set('/userdata/types/int16.bin', { path: '/userdata/types/int16.bin', data: int16View, mtime: 1005 });

  let expectedCount = 5;
  if (typeof SharedArrayBuffer !== 'undefined') {
    const sab = new SharedArrayBuffer(4);
    const sabView = new Uint8Array(sab);
    sabView.set([0xde, 0xad, 0xbe, 0xef]);
    rawMap.set('/userdata/types/sab.bin', { path: '/userdata/types/sab.bin', data: sabView, mtime: 1006 });
    expectedCount += 1;
  }

  const fsObj = createRealisticEmscriptenFS();
  const res = await store.restoreAll(fsObj);
  assert.deepEqual(res, { restored: expectedCount, skipped: 0, timedOut: false, error: null });
  assert.deepEqual(fsObj.readFile('/userdata/types/arraybuffer.bin'), new Uint8Array([10, 20, 30, 40]));
  assert.deepEqual(fsObj.readFile('/userdata/types/cross_ab.bin'), new Uint8Array([50, 60, 70]));
  assert.deepEqual(fsObj.readFile('/userdata/types/cross_u8.bin'), new Uint8Array([80, 90, 100, 110]));
  assert.deepEqual(fsObj.readFile('/userdata/types/subarray.bin'), new Uint8Array([2, 3, 4]));
  assert.deepEqual(fsObj.readFile('/userdata/types/int16.bin'), expectedInt16Bytes);
  if (typeof SharedArrayBuffer !== 'undefined') {
    assert.deepEqual(fsObj.readFile('/userdata/types/sab.bin'), new Uint8Array([0xde, 0xad, 0xbe, 0xef]));
  }
  store.close();
});

test('restoreAll never aborts healthy files when one entry is corrupt, invalid, or fails FS.writeFile with plain ErrnoError', async () => {
  const mockIdb = createMockIndexedDB();
  const writer = new UserdataStore({ indexedDB: mockIdb });

  for (let i = 0; i < 5; i += 1) {
    await writer.saveFile(`/userdata/saves/healthy_${i}.sav`, makeDeterministicBytes(32, i + 10), 2000 + i);
  }
  await writer.saveFile('/userdata/saves/dir_conflict', new Uint8Array([7, 7, 7]), 2999);
  writer.close();

  // Inject 1 corrupt checksum record and 1 invalid path entry into IndexedDB.
  const rawMap = mockIdb.databases.get(DEFAULT_DB_NAME).stores.get(DEFAULT_STORE_NAME);
  rawMap.set('/userdata/saves/corrupt.sav', {
    path: '/userdata/saves/corrupt.sav',
    data: new Uint8Array([1, 2, 3]),
    size: 3,
    checksum: 0xdeadbeef,
    mtime: 3000,
  });
  rawMap.set('/etc/passwd', {
    path: '/etc/passwd',
    data: new Uint8Array([9]),
    mtime: 3001,
  });

  // Pre-create a directory at '/userdata/saves/dir_conflict' so FS.writeFile throws plain ErrnoError(31) (EISDIR).
  const fsObj = createRealisticEmscriptenFS();
  fsObj.mkdirTree('/userdata/saves/dir_conflict');

  const bootStore = new UserdataStore({ indexedDB: mockIdb });
  const reports = [];
  const config = wasmImportsMod.buildRuntimeModuleConfig({
    userdataStore: bootStore,
    reportFn: (msg) => reports.push(msg),
  });

  await new Promise((resolve) => {
    const mod = {
      FS: fsObj,
      addRunDependency() {},
      removeRunDependency(name) {
        if (name === 'userdata-restore') resolve();
      },
    };
    for (const fn of config.preRun) {
      fn(mod);
    }
  });

  // All 5 healthy files MUST be restored intact!
  for (let i = 0; i < 5; i += 1) {
    assert.deepEqual(
      fsObj.readFile(`/userdata/saves/healthy_${i}.sav`),
      makeDeterministicBytes(32, i + 10),
    );
  }
  // Log must report partial restore with readable ErrnoError(31), NEVER "[object Object]".
  const restoreLog = reports.find((r) => r.startsWith('userdata restored'));
  assert.ok(restoreLog, `Expected partial restore report, got: ${JSON.stringify(reports)}`);
  assert.match(restoreLog, /userdata restored \(5 files, 3 skipped:/);
  assert.match(restoreLog, /ErrnoError \(errno=31\)/);
  assert.equal(restoreLog.includes('[object Object]'), false);

  bootStore.close();
});

test('concurrent BrowserStorageManager inspection + UserdataStore reload and InvalidStateError recovery succeed cleanly', async () => {
  const mockIdb = createMockIndexedDB({ failFirstTransactionInvalidState: true });
  const writer = new UserdataStore({ indexedDB: mockIdb });
  await writer.saveFile('/userdata/saves/slotA.sav', new Uint8Array([11, 22, 33]), 4001);
  await writer.saveFile('/userdata/saves/slotB.sav', new Uint8Array([44, 55, 66, 77]), 4002);
  writer.close();

  // Trigger concurrent restoreAll (UserdataStore) and listUserdataFiles (BrowserStorageManager) on the same IDB.
  const readerStore = new UserdataStore({ indexedDB: mockIdb });
  const storageMgr = new BrowserStorageManager({ indexedDBFactory: mockIdb });
  const fsObj = createRealisticEmscriptenFS();

  const [restoreRes, listed] = await Promise.all([
    readerStore.restoreAll(fsObj),
    storageMgr.listUserdataFiles(),
  ]);

  assert.deepEqual(restoreRes, { restored: 2, skipped: 0, timedOut: false, error: null });
  assert.deepEqual(fsObj.readFile('/userdata/saves/slotA.sav'), new Uint8Array([11, 22, 33]));
  assert.deepEqual(fsObj.readFile('/userdata/saves/slotB.sav'), new Uint8Array([44, 55, 66, 77]));
  assert.equal(listed.supported, true);
  assert.equal(listed.fileCount, 2);
  assert.equal(listed.totalBytes, 7);

  readerStore.close();
});

test('IndexedDB Event target.error extraction and formatUserdataError never produce [object Object] or [object Event]', async () => {
  const badOpenStore = new UserdataStore({
    indexedDB: createMockIndexedDB({ failOpenViaEventTargetError: true }),
  });
  const openRes = await badOpenStore.restoreAll(createRealisticEmscriptenFS());
  assert.equal(openRes.restored, 0);
  assert.match(openRes.error, /SecurityError: IDB open failed via target\.error/);
  assert.equal(openRes.error.includes('[object '), false);

  const badGetAllStore = new UserdataStore({
    indexedDB: createMockIndexedDB({ failGetAllViaEventTargetError: true }),
  });
  const getAllRes = await badGetAllStore.restoreAll(createRealisticEmscriptenFS());
  assert.equal(getAllRes.restored, 0);
  assert.match(getAllRes.error, /UnknownError: IDB getAll failed via target\.error/);
  assert.equal(getAllRes.error.includes('[object '), false);
  badGetAllStore.close();

  // Direct formatting checks for both userdata.js and loader_wasm_imports.js formatters.
  class PlainErrnoError {
    constructor(errno) {
      this.name = 'ErrnoError';
      this.errno = errno;
    }
  }

  const samples = [
    [new PlainErrnoError(44), /ErrnoError \(errno=44\)/],
    [{ errno: 20, code: 'EEXIST' }, /EEXIST \(errno=20\)/],
    [{ errno: 28 }, /errno=28/],
    [{ name: 'QuotaExceededError', message: 'Quota exceeded' }, /QuotaExceededError: Quota exceeded/],
    [{ type: 'error', target: { error: new PlainErrnoError(51) } }, /ErrnoError \(errno=51\)/],
    [{ type: 'error' }, /Event\(type=error\)/],
    [{}, /\{\}/],
    [null, /unknown error/],
    [undefined, /unknown error/],
    ['plain error string', /^plain error string$/],
  ];

  for (const [input, expectedPattern] of samples) {
    const a = formatUserdataError(input);
    const b = wasmImportsMod.formatUserdataError(input);
    assert.match(a, expectedPattern, `userdata.formatUserdataError mismatch: ${a}`);
    assert.match(b, expectedPattern, `loader_wasm_imports.formatUserdataError mismatch: ${b}`);
    assert.equal(a.includes('[object Object]'), false);
    assert.equal(a.includes('[object Event]'), false);
    assert.equal(b.includes('[object Object]'), false);
    assert.equal(b.includes('[object Event]'), false);
  }

  // Verify loader_wasm_imports preRun never logs "[object Object]" even if a custom store returns or rejects with a plain ErrnoError!
  const fakeStoreReturningObj = {
    restoreAll: async () => ({
      restored: 0,
      skipped: 1,
      timedOut: false,
      error: new PlainErrnoError(44),
    }),
  };
  const reports1 = [];
  const cfg1 = wasmImportsMod.buildRuntimeModuleConfig({
    userdataStore: fakeStoreReturningObj,
    reportFn: (msg) => reports1.push(msg),
  });
  await new Promise((resolve) => {
    const mod = {
      FS: createRealisticEmscriptenFS(),
      addRunDependency() {},
      removeRunDependency() {
        resolve();
      },
    };
    for (const fn of cfg1.preRun) fn(mod);
  });
  assert.equal(reports1.some((r) => r.includes('userdata restore skipped: ErrnoError (errno=44)')), true);
  assert.equal(reports1.some((r) => r.includes('[object Object]')), false);

  const fakeStoreRejectingObj = {
    restoreAll: async () => {
      throw new PlainErrnoError(20);
    },
  };
  const reports2 = [];
  const cfg2 = wasmImportsMod.buildRuntimeModuleConfig({
    userdataStore: fakeStoreRejectingObj,
    reportFn: (msg) => reports2.push(msg),
  });
  await new Promise((resolve) => {
    const mod = {
      FS: createRealisticEmscriptenFS(),
      addRunDependency() {},
      removeRunDependency() {
        resolve();
      },
    };
    for (const fn of cfg2.preRun) fn(mod);
  });
  assert.equal(reports2.some((r) => r.includes('userdata restore warning: ErrnoError (errno=20)')), true);
  assert.equal(reports2.some((r) => r.includes('[object Object]')), false);
});

test('classic Web Worker VM compatibility for formatUserdataError and restoreAll', async () => {
  const userdataSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/workers/userdata.js'), 'utf8');
  const wasmImportsSrc = fs.readFileSync(path.join(REPO_ROOT, 'web/workers/loader_wasm_imports.js'), 'utf8');
  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    TextEncoder,
    TextDecoder,
    Uint8Array,
    Int16Array,
    ArrayBuffer,
    DataView,
    Promise,
    Map,
    Set,
    Date,
    Math,
    JSON,
    Object,
    Array,
    Error,
    TypeError,
    RangeError,
    Number,
    String,
    Boolean,
    RegExp,
    BigInt,
    performance,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(userdataSrc, sandbox);
  vm.runInContext(wasmImportsSrc, sandbox);

  assert.equal(typeof sandbox.PlayGta6Userdata.formatUserdataError, 'function');
  assert.equal(typeof sandbox.PlayGta6LoaderWasmImports.formatUserdataError, 'function');
  assert.equal(
    sandbox.PlayGta6Userdata.formatUserdataError({ name: 'ErrnoError', errno: 44 }),
    'ErrnoError (errno=44)',
  );
  assert.equal(
    sandbox.PlayGta6LoaderWasmImports.formatUserdataError({ name: 'ErrnoError', errno: 20 }),
    'ErrnoError (errno=20)',
  );
});
