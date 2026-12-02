import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const userdataMod = require('../web/workers/userdata.js');
const ioOpfsMod = require('../web/workers/io_opfs_store.js');
const gpuRingMod = require('../web/workers/gpu_ring.js');

const {
  UserdataStore,
  OpfsUserdataBackend,
  DEFAULT_OPFS_DIR_NAME,
  TEMP_SUFFIX,
  encodeOpfsKeyFilename,
  computeChecksum,
  isQuotaExceededError,
} = userdataMod;

const {
  IoOpfsStore,
  isOpfsL2RangeFileName,
  opfsL2RangeFileName,
} = ioOpfsMod;

const {
  GpuRingBuffer,
  HEADER_INDEX,
  GPU_PACKET_HEADER_BYTES,
} = gpuRingMod;

const encoder = new TextEncoder();
const decoder = new TextDecoder();

function makeDeterministicBytes(seed, len) {
  const out = new Uint8Array(len);
  let x = (seed >>> 0) || 1;
  for (let i = 0; i < len; i += 1) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    out[i] = (x >>> 24) & 0xff;
  }
  return out;
}

function createMockFsAdapter() {
  const files = new Map();
  const dirs = new Set(['/']);
  const mtimes = new Map();
  return {
    files,
    dirs,
    mtimes,
    mkdirTree(dirPath) {
      const parts = dirPath.split('/').filter(Boolean);
      let cur = '';
      for (const p of parts) {
        cur += `/${p}`;
        dirs.add(cur);
      }
    },
    writeFile(filePath, data) {
      files.set(filePath, new Uint8Array(data));
    },
    utime(filePath, _atime, mtime) {
      mtimes.set(filePath, mtime);
    },
  };
}

/**
 * Rich OPFS mock supporting SyncAccessHandle (with optional partial writes/reads,
 * exclusive locking, flush ordering tracking, and atomic FileSystemFileHandle.move()),
 * FileSystemWritableFileStream, and configurable failure/quota hooks.
 */
function createHardenedMockOpfsRoot(options = {}) {
  const dirs = new Map();
  const events = [];
  const lockedFiles = new Set();
  const opts = {
    supportMove: options.supportMove !== false,
    supportSync: options.supportSync !== false,
    supportWritable: options.supportWritable !== false,
    maxWriteChunk: options.maxWriteChunk || Infinity,
    maxReadChunk: options.maxReadChunk || Infinity,
    maxTotalBytes: options.maxTotalBytes ?? Infinity,
    writeDelayMs: options.writeDelayMs || 0,
    failOnWrite: options.failOnWrite || null,
    failOnReadOnce: options.failOnReadOnce || null,
    strictExclusiveLock: Boolean(options.strictExclusiveLock),
  };

  function getOrCreateDirMap(dirName) {
    let map = dirs.get(dirName);
    if (!map) {
      map = new Map();
      dirs.set(dirName, map);
    }
    return map;
  }

  function totalDirBytes(filesMap) {
    let sum = 0;
    for (const buf of filesMap.values()) {
      sum += buf.byteLength;
    }
    return sum;
  }

  function makeQuotaError(msg = 'OPFS quota exceeded') {
    const err = new Error(msg);
    err.name = 'QuotaExceededError';
    return err;
  }

  function makeNotFoundError(name) {
    const err = new Error(`OPFS entry not found: ${name}`);
    err.name = 'NotFoundError';
    return err;
  }

  function makeFileHandle(dirName, filesMap, initialName) {
    let currentName = initialName;

    const handle = {
      kind: 'file',
      get name() {
        return currentName;
      },
      async getFile() {
        if (!filesMap.has(currentName)) {
          throw makeNotFoundError(currentName);
        }
        const snap = filesMap.get(currentName).slice();
        return {
          size: snap.byteLength,
          slice(start, end) {
            const sub = snap.slice(start, end);
            return {
              async arrayBuffer() {
                return sub.buffer.slice(sub.byteOffset, sub.byteOffset + sub.byteLength);
              },
            };
          },
          async arrayBuffer() {
            return snap.buffer.slice(snap.byteOffset, snap.byteOffset + snap.byteLength);
          },
        };
      },
    };

    if (opts.supportMove) {
      handle.move = async (newName) => {
        if (!filesMap.has(currentName)) {
          throw makeNotFoundError(currentName);
        }
        const data = filesMap.get(currentName);
        filesMap.delete(currentName);
        filesMap.set(newName, data);
        events.push({ type: 'move', from: currentName, to: newName });
        currentName = newName;
      };
    }

    if (opts.supportSync) {
      handle.createSyncAccessHandle = async () => {
        const lockKey = `${dirName}/${currentName}`;
        if (opts.failOnReadOnce && opts.failOnReadOnce(currentName)) {
          const lockErr = new Error(`File locked: ${currentName}`);
          lockErr.name = 'NoModificationAllowedError';
          throw lockErr;
        }
        if (opts.strictExclusiveLock && lockedFiles.has(lockKey)) {
          const lockErr = new Error(`Concurrent SyncAccessHandle lock on ${currentName}`);
          lockErr.name = 'NoModificationAllowedError';
          throw lockErr;
        }
        lockedFiles.add(lockKey);
        let closed = false;
        let working = (filesMap.get(currentName) || new Uint8Array(0)).slice();

        return {
          getSize() {
            if (closed) throw new Error('SyncAccessHandle closed');
            return working.byteLength;
          },
          truncate(newSize) {
            if (closed) throw new Error('SyncAccessHandle closed');
            const next = new Uint8Array(newSize);
            next.set(working.subarray(0, Math.min(working.byteLength, newSize)));
            working = next;
            filesMap.set(currentName, working.slice());
            events.push({ type: 'truncate', name: currentName, size: newSize });
          },
          async write(buf, writeOpts = {}) {
            if (closed) throw new Error('SyncAccessHandle closed');
            if (typeof SharedArrayBuffer !== 'undefined' && buf.buffer instanceof SharedArrayBuffer) {
              throw new TypeError('SharedArrayBuffer view not allowed in SyncAccessHandle.write');
            }
            if (opts.writeDelayMs > 0) {
              await new Promise((r) => setTimeout(r, opts.writeDelayMs));
            }
            if (opts.failOnWrite) {
              const err = opts.failOnWrite(currentName, buf, writeOpts);
              if (err) throw err;
            }
            const at = writeOpts.at || 0;
            const take = Math.min(buf.byteLength, opts.maxWriteChunk);
            const neededSize = Math.max(working.byteLength, at + take);
            const existingOnDisk = filesMap.has(currentName) ? filesMap.get(currentName).byteLength : 0;
            if (totalDirBytes(filesMap) - existingOnDisk + neededSize > opts.maxTotalBytes) {
              throw makeQuotaError();
            }
            if (neededSize > working.byteLength) {
              const grown = new Uint8Array(neededSize);
              grown.set(working);
              working = grown;
            }
            working.set(buf.subarray(0, take), at);
            filesMap.set(currentName, working.slice());
            events.push({ type: 'write', name: currentName, at, bytes: take });
            return take;
          },
          read(buf, readOpts = {}) {
            if (closed) throw new Error('SyncAccessHandle closed');
            const at = readOpts.at || 0;
            if (at >= working.byteLength) return 0;
            const avail = Math.min(buf.byteLength, working.byteLength - at, opts.maxReadChunk);
            buf.set(working.subarray(at, at + avail), 0);
            return avail;
          },
          flush() {
            if (closed) throw new Error('SyncAccessHandle closed');
            filesMap.set(currentName, working.slice());
            events.push({ type: 'flush', name: currentName });
          },
          close() {
            if (!closed) {
              closed = true;
              lockedFiles.delete(lockKey);
              events.push({ type: 'close', name: currentName });
            }
          },
        };
      };
    }

    if (opts.supportWritable) {
      handle.createWritable = async () => {
        let chunks = [];
        let aborted = false;
        return {
          async write(buf) {
            if (typeof SharedArrayBuffer !== 'undefined' && buf.buffer instanceof SharedArrayBuffer) {
              throw new TypeError('SharedArrayBuffer view not allowed in createWritable.write');
            }
            if (opts.failOnWrite) {
              const err = opts.failOnWrite(currentName, buf, { at: 0 });
              if (err) throw err;
            }
            chunks.push(new Uint8Array(buf));
          },
          async close() {
            if (aborted) return;
            const total = chunks.reduce((acc, c) => acc + c.byteLength, 0);
            const merged = new Uint8Array(total);
            let pos = 0;
            for (const c of chunks) {
              merged.set(c, pos);
              pos += c.byteLength;
            }
            const existingOnDisk = filesMap.has(currentName) ? filesMap.get(currentName).byteLength : 0;
            if (totalDirBytes(filesMap) - existingOnDisk + merged.byteLength > opts.maxTotalBytes) {
              throw makeQuotaError();
            }
            filesMap.set(currentName, merged);
            events.push({ type: 'writable-close', name: currentName, bytes: merged.byteLength });
          },
          async abort() {
            aborted = true;
            chunks = [];
          },
        };
      };
    }

    return handle;
  }

  function makeDirHandle(dirName) {
    const filesMap = getOrCreateDirMap(dirName);
    return {
      kind: 'directory',
      name: dirName,
      filesMap,
      async getFileHandle(fileName, { create = false } = {}) {
        if (!filesMap.has(fileName)) {
          if (!create) {
            throw makeNotFoundError(fileName);
          }
          filesMap.set(fileName, new Uint8Array(0));
        }
        return makeFileHandle(dirName, filesMap, fileName);
      },
      async removeEntry(fileName) {
        if (!filesMap.has(fileName)) {
          throw makeNotFoundError(fileName);
        }
        filesMap.delete(fileName);
        events.push({ type: 'remove', name: fileName });
      },
      async *entries() {
        for (const name of Array.from(filesMap.keys())) {
          yield [name, makeFileHandle(dirName, filesMap, name)];
        }
      },
      async *keys() {
        for (const name of Array.from(filesMap.keys())) {
          yield name;
        }
      },
    };
  }

  return {
    events,
    opts,
    getDirFiles: (dirName) => getOrCreateDirMap(dirName),
    getDirHandleSync: (dirName) => makeDirHandle(dirName),
    async getDirectoryHandle(dirName) {
      return makeDirHandle(dirName);
    },
  };
}

// ===========================================================================
// 1. Userdata OPFS Persistence Hardening Tests (Refs #2419)
// ===========================================================================

test('userdata OPFS: atomic swap-flush-close-move ordering, rapid First-Boot Setup bursts, and returning-boot reload', async () => {
  const opfsRoot = createHardenedMockOpfsRoot({
    supportMove: true,
    supportSync: true,
    maxWriteChunk: 31, // Forces multi-chunk partial syncHandle.write() loop!
    writeDelayMs: 2,
    strictExclusiveLock: true,
  });

  const store1 = new UserdataStore({
    storageMode: 'opfs',
    opfsRoot,
    opfsDirName: DEFAULT_OPFS_DIR_NAME,
  });

  const profilePath = '/userdata/saves/profile_gen.bin';
  const gen1 = encoder.encode('FIRST_BOOT_GENERATION_1_SETUP_PENDING');
  const gen2 = encoder.encode('RETURNING_BOOT_GENERATION_2_JASON_LUCIA_READY');
  const settings = encoder.encode(JSON.stringify({ generation: 2, firstBootComplete: true }));

  // Fire rapid concurrent First-Boot Setup burst + concurrent readers (must serialize cleanly without lock/tmp races!).
  const pGen1 = store1.saveFile(profilePath, gen1, 2001);
  const pSettings = store1.saveFile('/userdata/saves/settings.json', settings, 2002);
  const pGen2 = store1.saveFile(profilePath, gen2, 2003);
  const pReadMidBurst = store1.getFile(profilePath);
  const pListMidBurst = store1.listFiles();
  const pMetaMidBurst = store1.listMetadataByPrefix('/userdata/saves');

  const [, , , readMid, listMid, metaMid] = await Promise.all([
    pGen1,
    pSettings,
    pGen2,
    pReadMidBurst,
    pListMidBurst,
    pMetaMidBurst,
  ]);

  assert.ok(readMid, 'Concurrent getFile must observe flushed First-Boot save');
  assert.deepEqual(readMid.data, gen2);
  assert.equal(listMid.length, 2);
  assert.equal(metaMid.length, 2);
  assert.equal(store1.getStats().writeVerifyFailures, 0);
  assert.equal(store1.getStats().corruptRecoveries, 0);
  assert.ok(store1.getStats().opfsAtomicMoves >= 2, 'Expected atomic swap+move commits on OPFS');

  // Verify flush + close strictly precede every atomic move().
  for (let i = 0; i < opfsRoot.events.length; i += 1) {
    const ev = opfsRoot.events[i];
    if (ev.type === 'move') {
      const priorEvents = opfsRoot.events.slice(0, i).filter((e) => e.name === ev.from);
      const lastFlushIdx = priorEvents.map((e) => e.type).lastIndexOf('flush');
      const lastCloseIdx = priorEvents.map((e) => e.type).lastIndexOf('close');
      assert.ok(lastFlushIdx >= 0, `Expected flush() before move() for ${ev.from}`);
      assert.ok(lastCloseIdx > lastFlushIdx, `Expected close() after flush() before move() for ${ev.from}`);
    }
  }

  // Zero leftover .tmp or .pgud.swap files on disk.
  const dirFiles = opfsRoot.getDirFiles(DEFAULT_OPFS_DIR_NAME);
  assert.equal(dirFiles.size, 2);
  for (const name of dirFiles.keys()) {
    assert.equal(name.endsWith(TEMP_SUFFIX), false);
    assert.equal(name.endsWith('.pgud.swap'), false);
  }
  store1.close();

  // Returning boot: brand-new UserdataStore restores generation 2 cleanly into Emscripten FS.
  const store2 = new UserdataStore({
    storageMode: 'auto',
    opfsRoot,
    opfsDirName: DEFAULT_OPFS_DIR_NAME,
  });
  const fsAdapter = createMockFsAdapter();
  const restoreRes = await store2.restoreAll(fsAdapter);
  assert.deepEqual(restoreRes, { restored: 2, skipped: 0, timedOut: false, error: null });
  assert.deepEqual(fsAdapter.files.get(profilePath), gen2);
  assert.deepEqual(fsAdapter.files.get('/userdata/saves/settings.json'), settings);
  store2.close();
});

test('userdata OPFS: mid-write crash during atomic swap preserves prior valid generation and cleans orphan .pgud.swap', async () => {
  let crashSwapWrite = false;
  const opfsRoot = createHardenedMockOpfsRoot({
    supportMove: true,
    supportSync: true,
    failOnWrite: (name) => {
      if (crashSwapWrite && name.endsWith('.pgud.swap')) {
        return new Error('Simulated abrupt power loss mid-swap-write');
      }
      return null;
    },
  });

  const store1 = new UserdataStore({ storageMode: 'opfs', opfsRoot });
  const savePath = '/userdata/saves/profile.bin';
  const gen1 = encoder.encode('VALID_COMMITTED_GEN_1_SAVE');
  await store1.saveFile(savePath, gen1, 1000);

  // Crash mid-write when attempting to overwrite with generation 2: live file must stay 100% intact!
  crashSwapWrite = true;
  await assert.rejects(
    () => store1.saveFile(savePath, encoder.encode('PARTIAL_CRASHED_GEN_2'), 2000),
    /Simulated abrupt power loss/,
  );
  crashSwapWrite = false;

  const intact = await store1.getFile(savePath);
  assert.deepEqual(intact.data, gen1);

  // Inject an orphaned .pgud.swap artifact simulating a hard process kill before rename.
  const dirFiles = opfsRoot.getDirFiles(DEFAULT_OPFS_DIR_NAME);
  dirFiles.set('a_deadbeef000000000000000000000000.pgud.swap', new Uint8Array([1, 2, 3, 4]));
  store1.close();

  const store2 = new UserdataStore({ storageMode: 'opfs', opfsRoot });
  const fsAdapter = createMockFsAdapter();
  const res = await store2.restoreAll(fsAdapter);
  assert.deepEqual(res, { restored: 1, skipped: 0, timedOut: false, error: null });
  assert.deepEqual(fsAdapter.files.get(savePath), gen1);
  assert.equal(dirFiles.has('a_deadbeef000000000000000000000000.pgud.swap'), false);
  assert.equal(store2.getStats().corruptRecoveries, 0);
  store2.close();
});

test('userdata OPFS: non-writable OPFS falls back cleanly without throwing, transient lock never deletes saves, and throwing storageEstimate degrades gracefully', async () => {
  // 1. OPFS directory opens, but fileHandle supports neither createSyncAccessHandle nor createWritable
  // (e.g., restricted main-thread browser) -> falls back cleanly to InMemoryUserdataBackend.
  const readOnlyOpfsRoot = createHardenedMockOpfsRoot({
    supportMove: false,
    supportSync: false,
    supportWritable: false,
  });
  const fallbackStore = new UserdataStore({
    storageMode: 'opfs',
    opfsRoot: readOnlyOpfsRoot,
    indexedDB: null,
    storageEstimate: async () => {
      throw new Error('storage.estimate() unavailable');
    },
  });
  const payload = encoder.encode('FALLBACK_GENERATION_2_SAVE');
  await fallbackStore.saveFile('/userdata/saves/profile.bin', payload, 3000);
  assert.equal(fallbackStore.getBackendInfo().backendKind, 'memory');
  assert.equal(fallbackStore.getStats().backendFallbacks, 1);
  assert.deepEqual((await fallbackStore.getFile('/userdata/saves/profile.bin')).data, payload);
  fallbackStore.close();

  // 2. Transient NoModificationAllowedError on OPFS read retries and never quarantines/deletes the save!
  let lockFailsRemaining = 1;
  const lockedOpfsRoot = createHardenedMockOpfsRoot({
    supportMove: true,
    supportSync: true,
    supportWritable: false,
    failOnReadOnce: (name) => {
      if (name.startsWith('u_') && lockFailsRemaining > 0) {
        lockFailsRemaining -= 1;
        return true;
      }
      return false;
    },
  });
  const lockStore1 = new UserdataStore({ storageMode: 'opfs', opfsRoot: lockedOpfsRoot });
  const savedBytes = encoder.encode('LOCK_RESILIENT_SAVE');
  await lockStore1.saveFile('/userdata/saves/lock_test.sav', savedBytes, 4000);
  lockStore1.close();

  // First read hits NoModificationAllowedError, second retry succeeds with zero quarantine/loss.
  lockFailsRemaining = 1;
  const lockStore2 = new UserdataStore({ storageMode: 'opfs', opfsRoot: lockedOpfsRoot });
  const files = await lockStore2.listFiles();
  assert.equal(files.length, 1);
  assert.deepEqual(files[0].data, savedBytes);
  assert.equal(lockStore2.getStats().corruptRecoveries, 0);
  lockStore2.close();
});

// ===========================================================================
// 2. OPFS L2 Store (io_opfs_store.js) Quota Recovery & Userdata Isolation
// ===========================================================================

test('io_opfs_store: LRU eviction & multi-round QuotaExceededError recovery NEVER touch userdata .pgud files and handle short sync reads + SAB views', async () => {
  const chunkSize = 1024;
  // Tight quota: 4128 bytes total, while a 1024B userdata .pgud + 3B .pgud.tmp sit in the same directory!
  // 3 cache chunks fit alongside userdata (1024 + 3 + 3072 = 4099 <= 4128), and a 2048B chunk forces
  // eviction of the 2 cold world chunks (leaving 1024 userdata + 3 tmp + 1024 hot + 2048 new = 4099 <= 4128).
  const opfsRoot = createHardenedMockOpfsRoot({
    supportSync: true,
    supportWritable: false,
    maxTotalBytes: 4128,
    maxReadChunk: 199, // Forces multi-chunk partial syncHandle.read() loop!
  });
  const sharedDir = opfsRoot.getDirHandleSync('shared-opfs');

  // Seed protected userdata files in the same directory to verify strict filename confinement.
  const udFileName = encodeOpfsKeyFilename('/userdata/saves/profile_gen.bin');
  const udBytes = makeDeterministicBytes(77, 1024);
  sharedDir.filesMap.set(udFileName, udBytes.slice());
  sharedDir.filesMap.set('t_0123456789abcdef0123456789abcdef.pgud.tmp', new Uint8Array([9, 8, 7]));

  const fpMap = new Map([
    ['http://127.0.0.1:8080/game/world_a.rpf', '1048576_aaaaaaaaaaaaaaaa'],
    ['http://127.0.0.1:8080/game/shaders.rpf', '1048576_bbbbbbbbbbbbbbbb'],
  ]);

  const store = new IoOpfsStore({
    opfsDir: sharedDir,
    opfsL2Allowlist: () => true,
    opfsL2MaxBytes: 10 * 1024 * 1024, // Rely on real disk QuotaExceededError to trigger eviction!
    getFileFingerprint: (url) => fpMap.get(url) || null,
    getFileSize: () => 1048576,
    defaultUnitBytes: chunkSize,
    quotaScaleBytes: 1024, // Round 1 asks for 25% (= 256B), forcing Round 2 escalation when a 2048B chunk arrives!
  });

  // Write 1 hot boot chunk (shaders.rpf) + 2 cold world chunks (fills 1024 userdata + 3072 cache = 4096B).
  const hotData = makeDeterministicBytes(1, chunkSize);
  const cold1 = makeDeterministicBytes(2, chunkSize);
  const cold2 = makeDeterministicBytes(3, chunkSize);
  assert.equal(store.maybeWriteThrough('http://127.0.0.1:8080/game/shaders.rpf', 0, chunkSize, hotData), true);
  assert.equal(store.maybeWriteThrough('http://127.0.0.1:8080/game/world_a.rpf', 0, chunkSize, cold1), true);
  assert.equal(store.maybeWriteThrough('http://127.0.0.1:8080/game/world_a.rpf', chunkSize, chunkSize, cold2), true);
  await store.flushWrites();

  // Verify partial syncHandle.read() loop reads back exact 1024 bytes without false length-mismatch invalidation!
  const readHot = await store.tryRead('http://127.0.0.1:8080/game/shaders.rpf', 0, chunkSize, 1048576);
  assert.deepEqual(readHot, hotData);

  // Now write a 2048B SAB-backed chunk: hits QuotaExceededError!
  // Round 1 target is 2048B (evicts cold1 + cold2 = 2048B, leaving hot shaders.rpf + userdata intact!).
  const sab = new SharedArrayBuffer(2048);
  const sabView = new Uint8Array(sab);
  sabView.set(makeDeterministicBytes(4, 2048));
  assert.equal(
    store.maybeWriteThrough('http://127.0.0.1:8080/game/world_a.rpf', chunkSize * 2, 2048, sabView),
    true,
  );
  await store.flushWrites();

  const stats = store.getStats();
  assert.equal(stats.opfsL2Writes, 4, 'All 4 writes must succeed after QuotaExceededError eviction');
  assert.equal(stats.opfsL2WriteErrors, 0);

  // Verify protected userdata files were NEVER evicted or modified!
  assert.deepEqual(sharedDir.filesMap.get(udFileName), udBytes);
  assert.deepEqual(
    sharedDir.filesMap.get('t_0123456789abcdef0123456789abcdef.pgud.tmp'),
    new Uint8Array([9, 8, 7]),
  );

  // Verify hot shaders.rpf survived eviction while cold world chunks were evicted first!
  const hotFile = opfsL2RangeFileName('game/shaders.rpf', 0, chunkSize, '1048576_bbbbbbbbbbbbbbbb');
  assert.equal(sharedDir.filesMap.has(hotFile), true);

  // Simulate origin storage pressure at 88.5% ('warn') where userdata+other storage (85428B)
  // exhausts 85% headroom (85000B) -> headroomCap = 0 -> appliedMaxBytes = 0.
  const budget = await store.refreshQuotaBudget({ quota: 100000, usage: 88500 });
  assert.equal(budget.pressure, 'warn');
  assert.equal(budget.appliedMaxBytes, 0);
  // All cache files must be proactively evicted to protect origin quota headroom for userdata,
  // while userdata .pgud files stay 100% intact!
  for (const name of sharedDir.filesMap.keys()) {
    assert.equal(isOpfsL2RangeFileName(name), false, `Cache file ${name} should have been evicted`);
  }
  assert.deepEqual(sharedDir.filesMap.get(udFileName), udBytes);

  // New write-throughs pause cleanly while quota budget is exhausted, then resume when headroom returns.
  assert.equal(
    store.maybeWriteThrough('http://127.0.0.1:8080/game/world_a.rpf', 0, chunkSize, cold1),
    false,
  );
  await store.refreshQuotaBudget({ quota: 100 * 1024 * 1024, usage: 1024 });
  assert.equal(
    store.maybeWriteThrough('http://127.0.0.1:8080/game/world_a.rpf', 0, chunkSize, cold1),
    true,
  );
  await store.flushWrites();
  store.destroy();
});

test('io_opfs_store: Round-2 quota escalation recovers when Round-1 25% eviction is insufficient', async () => {
  const chunkSize = 512;
  // Seed 4 x 512B = 2048B cache chunks; cap disk at 2048B; then write a 1536B chunk (needs 3 chunks evicted!).
  // With quotaScaleBytes = 512, Round-1 target = 1536B would evict 3 chunks; test a stricter deficit where
  // another hidden consumer eats 512B after Round 1, forcing Round 2 escalation!
  let hiddenOverhead = 0;
  const filesMap = new Map();
  const maxBytes = 2048;
  const mockDir = {
    async getFileHandle(name, { create = false } = {}) {
      if (!filesMap.has(name)) {
        if (!create) {
          const e = new Error('missing');
          e.name = 'NotFoundError';
          throw e;
        }
        filesMap.set(name, new Uint8Array(0));
      }
      return {
        async createSyncAccessHandle() {
          let buf = filesMap.get(name) || new Uint8Array(0);
          return {
            truncate(n) {
              buf = new Uint8Array(n);
              filesMap.set(name, buf);
            },
            write(src) {
              let used = hiddenOverhead;
              for (const [k, v] of filesMap.entries()) {
                if (k !== name) used += v.byteLength;
              }
              if (used + src.byteLength > maxBytes) {
                const err = new Error('QuotaExceededError: tight disk');
                err.name = 'QuotaExceededError';
                throw err;
              }
              buf = src.slice();
              filesMap.set(name, buf);
              return src.byteLength;
            },
            flush() {},
            close() {},
          };
        },
      };
    },
    async removeEntry(name) {
      filesMap.delete(name);
    },
    async *keys() {
      for (const k of Array.from(filesMap.keys())) yield k;
    },
  };

  const fp = '65536_cccccccccccccccc';
  const store = new IoOpfsStore({
    opfsDir: mockDir,
    opfsL2Allowlist: () => true,
    opfsL2MaxBytes: 10 * 1024 * 1024,
    getFileFingerprint: () => fp,
    defaultUnitBytes: chunkSize,
    quotaScaleBytes: chunkSize,
  });

  for (let i = 0; i < 4; i += 1) {
    store.maybeWriteThrough('http://127.0.0.1:8080/game/city.rpf', i * chunkSize, chunkSize, makeDeterministicBytes(i + 1, chunkSize));
  }
  await store.flushWrites();
  assert.equal(filesMap.size, 4);

  // Userdata grows by 1024B -> only 1024B remains for L2 cache; next 512B write needs 3 chunks evicted (1536B),
  // which exceeds Round-1's 512B target and triggers Round-2 escalation!
  hiddenOverhead = 1024;
  store.maybeWriteThrough('http://127.0.0.1:8080/game/city.rpf', 4 * chunkSize, chunkSize, makeDeterministicBytes(99, chunkSize));
  await store.flushWrites();

  assert.equal(store.getStats().opfsL2Writes, 5);
  assert.equal(store.getStats().opfsL2WriteErrors, 0);
  assert.ok(filesMap.size <= 2);
  store.destroy();
});

// ===========================================================================
// 3. SharedArrayBuffer GPU Command Ring (gpu_ring.js) Hardening Tests (#663)
// ===========================================================================

test('gpu_ring: 32-bit unsigned index wrap (0xfffffff0 -> 0x00000010), wrap-around large packets, and readPos > writePos guard', () => {
  const cap = 256;
  const ring = GpuRingBuffer.create(cap);
  const hdrU32 = new Uint32Array(ring.sab, 0, 16);

  // Position ring 48 bytes before uint32 overflow!
  const startPos = 0xffffffd0;
  Atomics.store(hdrU32, HEADER_INDEX.WRITE_POS, startPos);
  Atomics.store(hdrU32, HEADER_INDEX.READ_POS, startPos);

  const sent = [];
  const received = [];
  // Mix of tiny, unaligned, header-splitting, and exact max-capacity (cap - 8 = 248B) packets across uint32 wrap!
  const payloadSizes = [0, 1, 5, 13, 37, 64, 100, cap - GPU_PACKET_HEADER_BYTES, 7, 19, 128, 3];
  for (let round = 0; round < 6; round += 1) {
    for (let i = 0; i < payloadSizes.length; i += 1) {
      const sz = payloadSizes[i];
      const payload = makeDeterministicBytes(round * 100 + i + 1, sz);
      const opcode = (round * 16 + i + 1) & 0xffff;
      const flags = (i * 3) & 0xffff;
      while (!ring.writePacket(opcode, flags, payload)) {
        ring.drainInto(
          (view, meta) => {
            received.push({
              opcode: meta.opcode,
              flags: meta.flags,
              payload: view.slice(meta.payloadOffset, meta.payloadOffset + meta.payloadBytes),
            });
          },
          { directView: true, reuseResult: true },
        );
      }
      sent.push({ opcode, flags, payload });
    }
  }
  while (ring.availableBytes() > 0) {
    ring.drainInto(
      (view, meta) => {
        received.push({
          opcode: meta.opcode,
          flags: meta.flags,
          payload: view.slice(meta.payloadOffset, meta.payloadOffset + meta.payloadBytes),
        });
      },
      { directView: true, reuseResult: true },
    );
  }

  assert.equal(received.length, sent.length);
  for (let i = 0; i < sent.length; i += 1) {
    assert.equal(received[i].opcode, sent[i].opcode);
    assert.equal(received[i].flags, sent[i].flags);
    assert.deepEqual(received[i].payload, sent[i].payload);
  }
  assert.ok(ring.writePos < 0x100000, `Expected uint32 counter to wrap cleanly past 2^32, got ${ring.writePos}`);
  assert.equal(ring.readPos, ring.writePos);

  // Corrupted READ_POS ahead of WRITE_POS (avail > 0x80000000) must NEVER drain stale ring garbage!
  ring.reset();
  Atomics.store(hdrU32, HEADER_INDEX.WRITE_POS, 16);
  Atomics.store(hdrU32, HEADER_INDEX.READ_POS, 48);
  assert.equal(ring.drainTo(() => { throw new Error('must not drain'); }), 0);
  assert.equal(ring.drainBatch(() => { throw new Error('must not drain'); }).bytes, 0);
  assert.equal(ring.drainInto(() => { throw new Error('must not drain'); }).bytes, 0);
  assert.equal(ring.drainBatchZeroAlloc(() => { throw new Error('must not drain'); }).bytes, 0);
  assert.equal(ring.readPos, 48);

  ring.destroy();
});

test('gpu_ring: malformed/oversized headers recover cleanly without hanging consumer loop while truncated valid packets wait for completion', () => {
  const cap = 64;

  for (const mode of ['drainInto', 'drainBatch', 'drainBatchZeroAlloc']) {
    const ring = GpuRingBuffer.create(cap);

    // 1. Valid packet followed by an impossible oversized header (payloadBytes = 0xffffffff > cap - 8).
    const validPayload1 = new Uint8Array([1, 2, 3, 4]);
    assert.equal(ring.writePacket(0x0010, 1, validPayload1), true);
    const corrupt = new Uint8Array(12);
    const cdv = new DataView(corrupt.buffer);
    cdv.setUint16(0, 0x0099, true);
    cdv.setUint16(2, 0, true);
    cdv.setUint32(4, 0xffffffff, true); // Impossible oversized payload!
    assert.equal(ring.writeBytes(corrupt), true);

    const seen = [];
    let res;
    if (mode === 'drainInto') {
      res = ring.drainInto((view, meta) => {
        seen.push({ opcode: meta.opcode, payload: view.slice(meta.payloadOffset, meta.payloadOffset + meta.payloadBytes) });
      }, { directView: true });
    } else if (mode === 'drainBatch') {
      res = ring.drainBatch((pkt) => {
        seen.push({ opcode: pkt.opcode, payload: pkt.payload.slice() });
      });
    } else {
      res = ring.drainBatchZeroAlloc((bytesView, offset, len, span) => {
        const dv = new DataView(bytesView.buffer, bytesView.byteOffset + offset, len);
        seen.push({
          opcode: dv.getUint16(0, true),
          payload: bytesView.slice(offset + 8, offset + len),
          spanPackets: span.packets,
        });
      });
    }

    assert.equal(seen.length, 1, `${mode}: valid preceding packet must be delivered`);
    assert.equal(seen[0].opcode, 0x0010);
    assert.deepEqual(seen[0].payload, validPayload1);
    assert.equal(res.packets, 1);
    assert.equal(res.bytes, 12);
    assert.equal(res.remainingBytes, 0, `${mode}: corrupt tail must be discarded so consumer never livelocks`);
    assert.equal(ring.availableBytes(), 0, `${mode}: ring must be unblocked immediately`);
    assert.equal(ring.corruptHeaders, 1);
    assert.equal(ring.droppedPackets, 1);

    // 2. Subsequent valid packet after corrupt recovery must stream normally!
    const validPayload2 = new Uint8Array([0xaa, 0xbb, 0xcc, 0xdd, 0xee]);
    assert.equal(ring.writePacket(0x0022, 7, validPayload2), true);
    const seenAfter = [];
    if (mode === 'drainInto') {
      ring.drainInto((view, meta) => {
        seenAfter.push({ opcode: meta.opcode, payload: view.slice(meta.payloadOffset, meta.payloadOffset + meta.payloadBytes) });
      });
    } else if (mode === 'drainBatch') {
      ring.drainBatch((pkt) => seenAfter.push({ opcode: pkt.opcode, payload: pkt.payload.slice() }));
    } else {
      ring.drainBatchZeroAlloc((bytesView, offset, len) => {
        const dv = new DataView(bytesView.buffer, bytesView.byteOffset + offset, len);
        seenAfter.push({ opcode: dv.getUint16(0, true), payload: bytesView.slice(offset + 8, offset + len) });
      });
    }
    assert.equal(seenAfter.length, 1);
    assert.equal(seenAfter[0].opcode, 0x0022);
    assert.deepEqual(seenAfter[0].payload, validPayload2);

    // 3. Truncated valid packet (header split across two writeBytes calls) must NOT be discarded!
    const fullPkt = new Uint8Array(14);
    const fdv = new DataView(fullPkt.buffer);
    fdv.setUint16(0, 0x0033, true);
    fdv.setUint16(2, 2, true);
    fdv.setUint32(4, 6, true);
    fullPkt.set([10, 20, 30, 40, 50, 60], 8);
    assert.equal(ring.writeBytes(fullPkt.subarray(0, 10)), true); // 8B header + 2B of 6B payload
    let partialRes;
    if (mode === 'drainInto') {
      partialRes = ring.drainInto(() => { throw new Error('must not dispatch partial packet'); });
    } else if (mode === 'drainBatch') {
      partialRes = ring.drainBatch(() => { throw new Error('must not dispatch partial packet'); });
    } else {
      partialRes = ring.drainBatchZeroAlloc(() => { throw new Error('must not dispatch partial packet'); });
    }
    assert.equal(partialRes.packets, 0);
    assert.equal(partialRes.remainingBytes, 10);
    assert.equal(ring.corruptHeaders, 1, 'Incomplete valid packet must NOT count as corrupt');

    assert.equal(ring.writeBytes(fullPkt.subarray(10)), true);
    let completedCount = 0;
    if (mode === 'drainInto') {
      ring.drainInto((_v, meta) => { assert.equal(meta.opcode, 0x0033); completedCount += 1; });
    } else if (mode === 'drainBatch') {
      ring.drainBatch((pkt) => { assert.equal(pkt.opcode, 0x0033); completedCount += 1; });
    } else {
      ring.drainBatchZeroAlloc((_v, _o, len) => { assert.equal(len, 14); completedCount += 1; });
    }
    assert.equal(completedCount, 1);

    ring.destroy();
  }
});

test('gpu_ring: Atomics.waitAsync waitForDataAsync and waitForSpaceAsync wakeup, timeout, zero-alloc fast path, and fallback', async () => {
  const ring = GpuRingBuffer.create(64);

  // Fast-path cached Promise (zero allocation) when data is already queued.
  assert.equal(ring.writePacket(1, 0, new Uint8Array(8)), true);
  const fast1 = ring.waitForDataAsync(50);
  const fast2 = ring.waitForDataAsync(50);
  assert.equal(fast1, fast2, 'Expected cached resolved Promise on non-empty fast path');
  assert.equal(await fast1, 'ok');

  // Drain empty, then test async wait + producer wakeup!
  assert.equal(ring.drainInto(() => {}).packets, 1);
  if (typeof Atomics.waitAsync === 'function') {
    const waiter = ring.waitForDataAsync(500);
    const wakeDataTimer = setTimeout(() => {
      ring.writePacket(2, 0, new Uint8Array(8));
    }, 10);
    try {
      assert.equal(await waiter, 'ok');
    } finally {
      clearTimeout(wakeDataTimer);
    }
    assert.equal(ring.drainInto(() => {}).packets, 1);

    // Timeout on empty ring (guarded by reffed timer so Node.js 20 never exits early).
    assert.equal(await ring.waitForDataAsync(10), 'timed-out');

    // Fill ring completely (64B) and test waitForSpaceAsync wakeup on drainInto!
    assert.equal(ring.writePacket(3, 0, new Uint8Array(56)), true);
    assert.equal(ring.freeBytes(), 0);
    const spaceWaiter = ring.waitForSpaceAsync(16, 500);
    const wakeSpaceTimer = setTimeout(() => {
      ring.drainInto(() => {});
    }, 10);
    try {
      assert.equal(await spaceWaiter, 'ok');
    } finally {
      clearTimeout(wakeSpaceTimer);
    }
    assert.ok(ring.backpressureWaits >= 1);
  }

  // Simulated unreffed/stalled Atomics.waitAsync (Node.js 20 compatibility) still settles via bounded grace timer.
  const origWaitAsync = Atomics.waitAsync;
  try {
    Atomics.waitAsync = () => ({ async: true, value: new Promise(() => {}) });
    assert.equal(await ring.waitForDataAsync(5), 'timed-out');

    // Fallback when Atomics.waitAsync is unavailable.
    Atomics.waitAsync = undefined;
    assert.equal(await ring.waitForDataAsync(5), 'unsupported');
    assert.equal(ring.writePacket(4, 0, new Uint8Array(56)), true);
    assert.equal(await ring.waitForSpaceAsync(16, 5), 'unsupported');
  } finally {
    Atomics.waitAsync = origWaitAsync;
  }

  // Destroyed ring returns 'unsupported' cleanly without hanging.
  ring.destroy();
  assert.equal(ring.waitForData(5), 'unsupported');
  assert.equal(await ring.waitForDataAsync(5), 'unsupported');
  assert.equal(ring.waitForSpace(8, 5), 'unsupported');
  assert.equal(await ring.waitForSpaceAsync(8, 5), 'unsupported');
});

test('gpu_ring: zero-alloc steady-state hot path across 20,000 wrapping packets with directView + reuseResult', () => {
  const ring = GpuRingBuffer.create(4096);
  // 8B header + 27B payload = 35B packet (coprime to 4096 so packets straddle wrap boundary repeatedly).
  const payload = makeDeterministicBytes(42, 27);
  const drainOpts = { directView: true, reuseResult: true };

  let firstMeta = null;
  let firstResult = null;
  let totalDrainedPackets = 0;
  let wrappedPackets = 0;

  // Warm up wrap scratch once before auditing subarray allocations.
  for (let i = 0; i < 200; i += 1) {
    if (!ring.writePacket(1, 0, payload, false)) {
      ring.drainInto(() => {}, drainOpts);
      ring.writePacket(1, 0, payload, false);
    }
  }
  ring.drainInto(() => {}, drainOpts);

  let subarrayCalls = 0;
  const origSubarray = Uint8Array.prototype.subarray;
  Uint8Array.prototype.subarray = function (...args) {
    subarrayCalls += 1;
    return origSubarray.apply(this, args);
  };

  try {
    const onPacket = (view, meta) => {
      if (firstMeta === null) {
        firstMeta = meta;
      } else {
        assert.equal(meta, firstMeta, 'drainInto must reuse meta descriptor object');
      }
      if (meta.wrapped) {
        wrappedPackets += 1;
      }
      // Verify payload bytes directly via offset without allocating a subarray.
      assert.equal(view[meta.payloadOffset], payload[0]);
      assert.equal(view[meta.payloadOffset + payload.byteLength - 1], payload[payload.byteLength - 1]);
      totalDrainedPackets += 1;
    };

    const TOTAL = 20000;
    for (let i = 0; i < TOTAL; i += 1) {
      if (!ring.writePacket(i & 0xff, 0, payload, false)) {
        const r = ring.drainInto(onPacket, drainOpts);
        if (firstResult === null) firstResult = r;
        else assert.equal(r, firstResult, 'drainInto must reuse result object');
        assert.equal(ring.writePacket(i & 0xff, 0, payload, false), true);
      }
    }
    const tailRes = ring.drainInto(onPacket, drainOpts);
    assert.equal(tailRes, firstResult);

    assert.equal(totalDrainedPackets, TOTAL);
    assert.ok(wrappedPackets > 50, `Expected many wrapped packets across 20k burst, got ${wrappedPackets}`);
    assert.equal(
      subarrayCalls,
      0,
      `Expected ZERO Uint8Array.prototype.subarray calls on directView hot path, got ${subarrayCalls}`,
    );
  } finally {
    Uint8Array.prototype.subarray = origSubarray;
  }

  ring.destroy();
});

// ===========================================================================
// 4. Classic Web Worker VM Dual Compatibility (importScripts + globalThis)
// ===========================================================================

test('classic Web Worker VM: userdata.js, io_opfs_store.js, and gpu_ring.js load cleanly via importScripts without module/require', async () => {
  const sandbox = {
    TextEncoder,
    TextDecoder,
    Uint8Array,
    Uint32Array,
    Int32Array,
    Int16Array,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Atomics,
    Promise,
    Map,
    Set,
    WeakSet,
    Error,
    TypeError,
    RangeError,
    Date,
    Math,
    Number,
    String,
    Object,
    Array,
    RegExp,
    JSON,
    setTimeout,
    clearTimeout,
    performance,
    console,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;

  const ctx = vm.createContext(sandbox);
  for (const rel of ['web/workers/userdata.js', 'web/workers/io_opfs_store.js', 'web/workers/gpu_ring.js']) {
    const abs = path.resolve(rel);
    const code = fs.readFileSync(abs, 'utf8');
    vm.runInContext(code, ctx, { filename: abs });
  }

  assert.equal(typeof sandbox.PlayGta6Userdata?.UserdataStore, 'function');
  assert.equal(typeof sandbox.PlayGta6Userdata?.OpfsUserdataBackend, 'function');
  assert.equal(typeof sandbox.PlayGta6IoOpfsStore?.IoOpfsStore, 'function');
  assert.equal(typeof sandbox.PlayGta6IoOpfsStore?.isOpfsL2RangeFileName, 'function');
  assert.equal(typeof sandbox.PlayGta6GpuRing?.GpuRingBuffer, 'function');

  // Smoke-test all three modules inside the classic Worker VM context.
  const opfsRoot = createHardenedMockOpfsRoot({ supportMove: true, supportSync: true });
  const vmStore = new sandbox.PlayGta6Userdata.UserdataStore({ storageMode: 'opfs', opfsRoot });
  await vmStore.saveFile('/userdata/saves/vm_gen2.bin', new Uint8Array([4, 5, 6, 7]), 9001);
  assert.deepEqual((await vmStore.getFile('/userdata/saves/vm_gen2.bin')).data, new Uint8Array([4, 5, 6, 7]));
  vmStore.close();

  assert.equal(sandbox.PlayGta6IoOpfsStore.isOpfsL2RangeFileName('r_0_65536_abc_fp_123.bin'), true);
  assert.equal(sandbox.PlayGta6IoOpfsStore.isOpfsL2RangeFileName('u_deadbeef.pgud'), false);

  const vmRing = sandbox.PlayGta6GpuRing.GpuRingBuffer.create(128);
  assert.equal(typeof vmRing.waitForDataAsync, 'function');
  assert.equal(typeof vmRing.waitForSpaceAsync, 'function');
  assert.equal(vmRing.writePacket(0x42, 0, new Uint8Array([1, 2, 3, 4])), true);
  assert.equal(await vmRing.waitForDataAsync(5), 'ok');
  let vmOpcode = 0;
  vmRing.drainInto((_v, meta) => { vmOpcode = meta.opcode; }, { directView: true, reuseResult: true });
  assert.equal(vmOpcode, 0x42);
  vmRing.destroy();
});
