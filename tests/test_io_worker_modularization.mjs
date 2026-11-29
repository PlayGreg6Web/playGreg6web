import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const workersDir = path.join(repoRoot, 'web', 'workers');
const require = createRequire(import.meta.url);

const ioOpfsStore = require('../web/workers/io_opfs_store.js');
const ioRangeCache = require('../web/workers/io_range_cache.js');
const ioWorker = require('../web/workers/io_worker.js');

const OPFS_STORE_PATH = path.join(workersDir, 'io_opfs_store.js');
const RANGE_CACHE_PATH = path.join(workersDir, 'io_range_cache.js');
const IO_WORKER_PATH = path.join(workersDir, 'io_worker.js');

function createWorkerVm({ withImportScripts = true, extraGlobals = {} } = {}) {
  const imported = [];
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Uint8Array,
    Int32Array,
    Uint32Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    BigInt,
    TextEncoder,
    TextDecoder,
    URL,
    URLSearchParams,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Date,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    Reflect,
    Symbol,
    setTimeout,
    clearTimeout,
    ...extraGlobals,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;

  if (withImportScripts) {
    ctx.importScripts = (...urls) => {
      for (const rel of urls) {
        imported.push(rel);
        const resolved = path.resolve(workersDir, rel);
        const src = fs.readFileSync(resolved, 'utf8');
        vm.runInContext(src, ctx, { filename: resolved });
      }
    };
  }

  return { ctx, imported };
}

function makePatternBytes(length, seed = 0x2b) {
  const out = new Uint8Array(length);
  for (let i = 0; i < length; i += 1) {
    out[i] = (i * 31 + seed) & 0xff;
  }
  return out;
}

function createMockRangeFetch(filesMap) {
  const requests = [];
  const fetchImpl = async (url, init = {}) => {
    const method = (init && init.method ? String(init.method) : 'GET').toUpperCase();
    const rangeHeader = init && init.headers ? init.headers.Range || init.headers.range : null;
    requests.push({ url, method, rangeHeader });

    const entry = filesMap.get(url);
    if (!entry) {
      return {
        ok: false,
        status: 404,
        headers: new Map(),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    const { bytes, etag = null } = entry;
    const headers = new Map();
    if (etag) headers.set('ETag', etag);

    if (method === 'HEAD') {
      headers.set('Content-Length', String(bytes.byteLength));
      return {
        ok: true,
        status: 200,
        headers,
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    if (typeof rangeHeader === 'string') {
      const m = /^bytes=(\d+)-(\d+)$/i.exec(rangeHeader.trim());
      if (m) {
        const start = Number(m[1]);
        const reqEnd = Number(m[2]);
        if (start >= bytes.byteLength) {
          headers.set('Content-Range', `bytes */${bytes.byteLength}`);
          return {
            ok: false,
            status: 416,
            headers,
            async arrayBuffer() {
              return new ArrayBuffer(0);
            },
          };
        }
        const end = Math.min(reqEnd, bytes.byteLength - 1);
        const slice = bytes.slice(start, end + 1);
        headers.set('Content-Range', `bytes ${start}-${end}/${bytes.byteLength}`);
        headers.set('Content-Length', String(slice.byteLength));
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

    const full = bytes.slice();
    headers.set('Content-Length', String(full.byteLength));
    return {
      ok: true,
      status: 200,
      headers,
      async arrayBuffer() {
        return full.buffer;
      },
    };
  };

  return { fetchImpl, requests };
}

function createMockOpfsDir({
  maxQuotaBytes = Infinity,
  throwOnSyncWrite = null,
  throwOnSyncRead = null,
  throwOnGetFile = null,
  exposeSync = true,
  exposeWritable = true,
} = {}) {
  const files = new Map();
  const counts = {
    syncWriteCalls: 0,
    syncReadCalls: 0,
    writableWrites: 0,
    getFileCalls: 0,
    removals: 0,
  };

  const totalBytes = () => {
    let sum = 0;
    for (const buf of files.values()) {
      sum += buf.byteLength;
    }
    return sum;
  };

  const makeQuotaError = () => {
    const err = new Error('OPFS storage quota exceeded');
    err.name = 'QuotaExceededError';
    err.code = 22;
    return err;
  };

  const makeNotFoundError = (name) => {
    const err = new Error(`File not found: ${name}`);
    err.name = 'NotFoundError';
    err.code = 8;
    return err;
  };

  return {
    files,
    counts,
    async *keys() {
      for (const key of files.keys()) {
        yield key;
      }
    },
    async removeEntry(name) {
      counts.removals += 1;
      files.delete(name);
    },
    async getFileHandle(name, opts = {}) {
      const exists = files.has(name);
      if (!exists && !opts.create) {
        throw makeNotFoundError(name);
      }
      if (!exists && opts.create) {
        files.set(name, new Uint8Array(0));
      }

      const handle = {};
      if (exposeSync) {
        handle.createSyncAccessHandle = async () => {
          return {
            getSize() {
              const cur = files.get(name);
              return cur ? cur.byteLength : 0;
            },
            read(dst, readOpts = {}) {
              counts.syncReadCalls += 1;
              if (throwOnSyncRead) {
                throw typeof throwOnSyncRead === 'function' ? throwOnSyncRead(name) : throwOnSyncRead;
              }
              const cur = files.get(name) || new Uint8Array(0);
              const at = readOpts.at || 0;
              const slice = cur.subarray(at, Math.min(cur.byteLength, at + dst.byteLength));
              dst.set(slice, 0);
              return slice.byteLength;
            },
            truncate(newSize) {
              const cur = files.get(name) || new Uint8Array(0);
              files.set(name, cur.slice(0, newSize));
            },
            write(src, writeOpts = {}) {
              counts.syncWriteCalls += 1;
              if (throwOnSyncWrite) {
                throw typeof throwOnSyncWrite === 'function' ? throwOnSyncWrite(name) : throwOnSyncWrite;
              }
              const at = writeOpts.at || 0;
              const prev = files.get(name) || new Uint8Array(0);
              const needed = at + src.byteLength;
              const projectedTotal = totalBytes() - prev.byteLength + Math.max(prev.byteLength, needed);
              if (projectedTotal > maxQuotaBytes) {
                throw makeQuotaError();
              }
              const next = new Uint8Array(Math.max(prev.byteLength, needed));
              next.set(prev, 0);
              next.set(src, at);
              files.set(name, next);
              return src.byteLength;
            },
            flush() {},
            close() {},
          };
        };
      }

      if (exposeWritable) {
        handle.createWritable = async () => {
          let staged = new Uint8Array(0);
          return {
            async write(chunk) {
              counts.writableWrites += 1;
              const view = chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk);
              const prev = files.get(name) || new Uint8Array(0);
              const projectedTotal = totalBytes() - prev.byteLength + view.byteLength;
              if (projectedTotal > maxQuotaBytes) {
                throw makeQuotaError();
              }
              staged = view.slice();
            },
            async close() {
              files.set(name, staged);
            },
            async abort() {
              staged = new Uint8Array(0);
            },
          };
        };
      }

      handle.getFile = async () => {
        counts.getFileCalls += 1;
        if (throwOnGetFile) {
          throw typeof throwOnGetFile === 'function' ? throwOnGetFile(name) : throwOnGetFile;
        }
        const cur = files.get(name) || new Uint8Array(0);
        return {
          async arrayBuffer() {
            return cur.slice().buffer;
          },
        };
      };

      return handle;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Standalone Node CommonJS & classic Web Worker VM loading / reload safety
// ---------------------------------------------------------------------------

test('#2308 UMD dual loading: io_opfs_store.js and io_range_cache.js have zero ES module syntax and load cleanly in Node + classic Worker VMs', () => {
  const opfsSrc = fs.readFileSync(OPFS_STORE_PATH, 'utf8');
  const rangeSrc = fs.readFileSync(RANGE_CACHE_PATH, 'utf8');
  const workerSrc = fs.readFileSync(IO_WORKER_PATH, 'utf8');

  assert.equal(/^\s*(?:import|export)\b/m.test(opfsSrc), false, 'io_opfs_store.js must not use ES module syntax');
  assert.equal(/^\s*(?:import|export)\b/m.test(rangeSrc), false, 'io_range_cache.js must not use ES module syntax');
  assert.equal(/^\s*(?:import|export)\b/m.test(workerSrc), false, 'io_worker.js must not use ES module syntax');

  // Verify genuine line reduction in web/workers/io_worker.js (originally >9,040 lines).
  const ioWorkerLines = workerSrc.split(/\r?\n/).length;
  assert.ok(
    ioWorkerLines < 6000,
    `expected io_worker.js to be genuinely reduced well below 6,000 lines, got ${ioWorkerLines}`,
  );

  // Node globals & frozen module surfaces.
  assert.strictEqual(globalThis.PlayGta6IoOpfsStore, ioOpfsStore);
  assert.strictEqual(globalThis.PlayGta6IoRangeCache, ioRangeCache);
  assert.strictEqual(globalThis.PlayGta6IoWorker, ioWorker);
  assert.equal(Object.isFrozen(ioOpfsStore), true, 'io_opfs_store.js export object must be frozen');
  assert.equal(Object.isFrozen(ioRangeCache), true, 'io_range_cache.js export object must be frozen');

  // Case A: Isolated classic Worker VM for io_opfs_store.js alone (reloadable, zero lexical leaks).
  const { ctx: opfsVm } = createWorkerVm({ withImportScripts: false });
  assert.doesNotThrow(() => {
    vm.runInContext(opfsSrc, opfsVm, { filename: 'io_opfs_store.js' });
    vm.runInContext(opfsSrc, opfsVm, { filename: 'io_opfs_store.js' });
  });
  assert.ok(opfsVm.PlayGta6IoOpfsStore, 'must publish globalThis.PlayGta6IoOpfsStore');
  assert.equal(typeof opfsVm.PlayGta6IoOpfsStore.IoOpfsStore, 'function');
  assert.equal(typeof opfsVm.PlayGta6IoOpfsStore.buildFileFingerprint, 'function');
  assert.doesNotThrow(() => {
    vm.runInContext('const exportedApi = {}; const IoOpfsStore = null;', opfsVm);
  });

  // Case B: Classic Worker VM for io_range_cache.js with importScripts auto-imports io_opfs_store.js.
  const { ctx: rangeVm, imported: rangeImported } = createWorkerVm({ withImportScripts: true });
  assert.doesNotThrow(() => {
    rangeVm.importScripts('./io_range_cache.js');
    rangeVm.importScripts('./io_range_cache.js');
  });
  assert.ok(rangeImported.includes('./io_opfs_store.js'), 'io_range_cache.js should auto-import io_opfs_store.js');
  assert.ok(rangeVm.PlayGta6IoOpfsStore);
  assert.ok(rangeVm.PlayGta6IoRangeCache);
  assert.equal(typeof rangeVm.PlayGta6IoRangeCache.ImmutableHttpfsCache, 'function');
  assert.equal(typeof rangeVm.PlayGta6IoRangeCache.coalesceBatchReadRequests, 'function');
  assert.doesNotThrow(() => {
    vm.runInContext('const exportedApi = {}; const ImmutableHttpfsCache = null;', rangeVm);
  });

  // Case C: Standalone bare VM for io_range_cache.js WITHOUT importScripts or io_opfs_store.js.
  const { ctx: bareRangeVm } = createWorkerVm({ withImportScripts: false });
  assert.doesNotThrow(() => {
    vm.runInContext(rangeSrc, bareRangeVm, { filename: 'io_range_cache.js' });
  });
  const bareCache = new bareRangeVm.PlayGta6IoRangeCache.ImmutableHttpfsCache({
    slabSize: 1024,
    slabMaxBytes: 4096,
  });
  assert.equal(bareCache.getStats().slabSize, 1024);
  assert.equal(bareCache.getStats().opfsL2Hits, 0);

  // Case D: Full classic Worker VM for io_worker.js with importScripts auto-loads both extracted modules
  //         and maintains exact === reference identity across Worker globals.
  const { ctx: fullWorkerVm, imported: workerImported } = createWorkerVm({ withImportScripts: true });
  assert.doesNotThrow(() => {
    fullWorkerVm.importScripts('./io_worker.js');
  });
  assert.ok(workerImported.includes('./io_opfs_store.js'));
  assert.ok(workerImported.includes('./io_range_cache.js'));
  assert.strictEqual(
    fullWorkerVm.PlayGta6IoWorker.ImmutableHttpfsCache,
    fullWorkerVm.PlayGta6IoRangeCache.ImmutableHttpfsCache,
  );
  assert.strictEqual(
    fullWorkerVm.PlayGta6IoWorker.coalesceBatchReadRequests,
    fullWorkerVm.PlayGta6IoRangeCache.coalesceBatchReadRequests,
  );
  assert.strictEqual(
    fullWorkerVm.PlayGta6IoWorker.IoOpfsStore,
    fullWorkerVm.PlayGta6IoOpfsStore.IoOpfsStore,
  );
  assert.strictEqual(
    fullWorkerVm.PlayGta6IoWorker.buildFileFingerprint,
    fullWorkerVm.PlayGta6IoOpfsStore.buildFileFingerprint,
  );

  // Case E: Bare VM sandbox for io_worker.js (no importScripts, no require) loads cleanly without throwing,
  //         throws clear diagnostics if an unloaded helper is called, and resolves lazily once loaded.
  const { ctx: bareWorkerVm } = createWorkerVm({ withImportScripts: false });
  assert.doesNotThrow(() => {
    vm.runInContext(workerSrc, bareWorkerVm, { filename: 'io_worker.js' });
  });
  assert.ok(bareWorkerVm.PlayGta6IoWorker);
  assert.throws(
    () => bareWorkerVm.PlayGta6IoWorker.buildFileFingerprint(1024, '"e"'),
    /PlayGta6IoOpfsStore\.buildFileFingerprint is unavailable/,
  );
  assert.throws(
    () => new bareWorkerVm.PlayGta6IoWorker.ImmutableHttpfsCache(),
    /PlayGta6IoRangeCache\.ImmutableHttpfsCache is unavailable/,
  );
  vm.runInContext(opfsSrc, bareWorkerVm, { filename: 'io_opfs_store.js' });
  vm.runInContext(rangeSrc, bareWorkerVm, { filename: 'io_range_cache.js' });
  assert.equal(bareWorkerVm.PlayGta6IoWorker.buildFileFingerprint(1024), '1024');
  assert.ok(new bareWorkerVm.PlayGta6IoWorker.ImmutableHttpfsCache({ slabSize: 512, slabMaxBytes: 2048 }));
});

// ---------------------------------------------------------------------------
// 2. Exact Node export identity between io_worker.js and extracted modules
// ---------------------------------------------------------------------------

test('#2308 exact === export identity between io_worker.js, io_opfs_store.js, and io_range_cache.js', () => {
  const opfsSharedExports = [
    'DEFAULT_HOT_OPFS_RPF_ALLOWLIST',
    'DEFAULT_OPFS_L2_MAX_PENDING_WRITES',
    'DEFAULT_OPFS_L2_MAX_PENDING_WRITE_BYTES',
    'DEFAULT_OPFS_L2_MAX_WRITE_CONCURRENCY',
    'DEFAULT_OPFS_L2_MAX_BYTES',
    'buildFileFingerprint',
    'normalizeOpfsL2Path',
    'isHotOpfsL2Path',
    'opfsL2RangeFileName',
    'IoOpfsStore',
  ];
  for (const key of opfsSharedExports) {
    assert.strictEqual(
      ioWorker[key],
      ioOpfsStore[key],
      `ioWorker.${key} must be strictly identical (===) to ioOpfsStore.${key}`,
    );
  }

  const rangeCacheSharedExports = [
    'RPF_URI_PREFIX',
    'DEFAULT_IMMUTABLE_CHUNK_SIZE',
    'DEFAULT_IMMUTABLE_MAX_BYTES',
    'DEFAULT_SLAB_SIZE',
    'DEFAULT_SLAB_MAX_BYTES',
    'MAX_SLAB_SIZE',
    'MAX_SLAB_CACHE_BYTES',
    'DEFAULT_SLAB_PREFETCH_AHEAD',
    'DEFAULT_AUTO_PREFETCH_MIN_SLAB_SIZE',
    'DEFAULT_MAX_CONCURRENT_SLAB_FETCHES',
    'DEFAULT_SEQUENTIAL_THRESHOLD_READS',
    'SLAB_TUNING_PROFILES',
    'VIDEO_STREAM_SLAB_PRESET',
    'DEFAULT_NEGATIVE_CACHE_TTL_MS',
    'DEFAULT_BATCH_COALESCE_MAX_GAP_BYTES',
    'DEFAULT_BATCH_COALESCE_MAX_BYTES',
    'ImmutableHttpfsCache',
    'coalesceBatchReadRequests',
    'collectTransferableBuffers',
    'resolveHttpfsRoute',
    'createSlabCacheTuningProfile',
    'isImmutableHttpfsPath',
    'isVideoStreamPath',
    'parseContentRangeHeader',
    'isRpfVirtualPath',
    'emptyRangeCacheStats',
    'emptyImmutableCacheStats',
  ];
  for (const key of rangeCacheSharedExports) {
    assert.strictEqual(
      ioWorker[key],
      ioRangeCache[key],
      `ioWorker.${key} must be strictly identical (===) to ioRangeCache.${key}`,
    );
  }
});

// ---------------------------------------------------------------------------
// 3. Standalone io_range_cache.js: LRU/SLRU slabs, eviction, boundaries, coalescing
// ---------------------------------------------------------------------------

test('#2308 io_range_cache.js: slab hit/miss, cross-slab boundary slices, bounded eviction, zero-alloc sync readInto, and batch coalescing', async () => {
  const slabSize = 1024;
  const totalBytes = slabSize * 5 + 333; // 5453 bytes (partial final slab)
  const fileBytes = makePatternBytes(totalBytes, 0x41);
  const url = '/game/shaders.rpf';
  const mock = createMockRangeFetch(new Map([[url, { bytes: fileBytes, etag: '"r-v1"' }]]));

  // Bounded 2-slab LRU cap (2048 bytes) with prefetch disabled for deterministic eviction assertions.
  const cache = new ioRangeCache.ImmutableHttpfsCache({
    fetchImpl: mock.fetchImpl,
    slabSize,
    slabMaxBytes: slabSize * 2,
    prefetchAheadSlabs: 0,
  });

  // Cross-slab boundary read spanning end of slab 0 into start of slab 1.
  const cross = await cache.read(url, slabSize - 128, 384);
  assert.deepEqual(cross, fileBytes.subarray(slabSize - 128, slabSize + 256));
  assert.equal(mock.requests.length, 2, 'Should fetch exactly slabs 0 and 1 once');
  assert.equal(cache.getStats().slabBytesCached, slabSize * 2);

  // Warm zero-alloc tryReadIntoSync across the same slab boundary.
  const dst = new Uint8Array(384);
  const origSlice = Uint8Array.prototype.slice;
  let sliceCalls = 0;
  Uint8Array.prototype.slice = function trackedSlice(...args) {
    sliceCalls += 1;
    return origSlice.apply(this, args);
  };
  let written;
  try {
    written = cache.tryReadIntoSync(url, slabSize - 128, 384, dst, 0);
  } finally {
    Uint8Array.prototype.slice = origSlice;
  }
  assert.equal(written, 384);
  assert.deepEqual(dst, fileBytes.subarray(slabSize - 128, slabSize + 256));
  assert.equal(sliceCalls, 0, 'Warm tryReadIntoSync must perform zero Uint8Array.slice() allocations');
  assert.equal(mock.requests.length, 2, 'Warm sync hit must issue zero HTTP requests');

  // Reading slab 2 forces bounded LRU eviction of oldest slab while keeping slabBytesCached <= slabMaxBytes.
  const slab2Part = await cache.read(url, slabSize * 2 + 17, 200);
  assert.deepEqual(slab2Part, fileBytes.subarray(slabSize * 2 + 17, slabSize * 2 + 217));
  assert.ok(cache.getStats().slabBytesCached <= slabSize * 2);
  assert.equal(cache.getStats().slabEvictions, 1);

  // Partial tail slab clamped cleanly to EOF.
  const tailRead = await cache.read(url, slabSize * 5, 1024);
  assert.equal(tailRead.byteLength, 333);
  assert.deepEqual(tailRead, fileBytes.subarray(slabSize * 5));

  // Past-EOF read returns empty buffer without hitting network.
  const pastEof = await cache.read(url, totalBytes + 50, 64);
  assert.equal(pastEof.byteLength, 0);

  // reclaimMemory frees cached slab bytes cleanly.
  const reclaimed = cache.reclaimMemory({ targetSlabBytes: 0 });
  assert.ok(reclaimed.bytesFreed > 0);
  assert.equal(cache.getStats().slabBytesCached, 0);

  // Batch coalescing merges adjacent/near-adjacent ranges and collects transferable ArrayBuffers.
  const plan = ioRangeCache.coalesceBatchReadRequests(
    [
      { id: 'b', path: 'G:\\shaders.rpf', offset: 128, length: 64 },
      { id: 'a', path: '/game/shaders.rpf', offset: 0, length: 64 },
      { id: 'zero', path: '/game/shaders.rpf', offset: 0, length: 0 },
      { id: 'bad', path: '../escape.rpf', offset: 0, length: 16 },
    ],
    { dataBase: '/data/', gameBase: '/game/', maxGapBytes: 128 },
  );
  assert.equal(plan.groups.length, 1);
  assert.equal(plan.groups[0].coalesced, true);
  assert.equal(plan.groups[0].offset, 0);
  assert.equal(plan.groups[0].length, 192);
  assert.equal(plan.groups[0].gapBytes, 64);
  assert.equal(plan.zeroItems.length, 1);
  assert.equal(plan.invalidItems.length, 1);

  const sharedBuf = new ArrayBuffer(64);
  const transfers = ioRangeCache.collectTransferableBuffers([
    { ok: true, bytes: new Uint8Array(sharedBuf, 0, 32) },
    { ok: true, bytes: new Uint8Array(sharedBuf, 32, 32) },
    { ok: false, bytes: null },
  ]);
  assert.equal(transfers.length, 1, 'collectTransferableBuffers must deduplicate shared ArrayBuffers');
  assert.strictEqual(transfers[0], sharedBuf);
});

// ---------------------------------------------------------------------------
// 4. Standalone io_opfs_store.js: validation, persistence, corruption fallback, quota eviction
// ---------------------------------------------------------------------------

test('#2308 io_opfs_store.js: key/path validation, OPFS persistence, SyncAccessHandle fallback, corruption rejection, and quota eviction', async () => {
  // Path & fingerprint validation rejects traversal and NUL bytes.
  assert.equal(ioOpfsStore.normalizeOpfsL2Path('http://127.0.0.1:8080/game/shaders.rpf?v=1'), 'game/shaders.rpf');
  assert.equal(ioOpfsStore.normalizeOpfsL2Path('G:\\shaders.rpf'), 'shaders.rpf');
  assert.equal(ioOpfsStore.normalizeOpfsL2Path('../secrets/file.rpf'), null);
  assert.equal(ioOpfsStore.normalizeOpfsL2Path('game/%2e%2e/evil.rpf'), null);
  assert.equal(ioOpfsStore.normalizeOpfsL2Path('game/bad\0.rpf'), null);

  assert.equal(ioOpfsStore.isHotOpfsL2Path('/game/shaders.rpf'), true);
  assert.equal(ioOpfsStore.isHotOpfsL2Path('/game/core_bvh4.rpf'), true);
  assert.equal(ioOpfsStore.isHotOpfsL2Path('/game/other.rpf'), false);

  const fp = ioOpfsStore.buildFileFingerprint(4096, '"etag-alpha"');
  assert.equal(ioOpfsStore.parseSizeFromFingerprint(fp), 4096);
  const fileName = ioOpfsStore.opfsL2RangeFileName('game/shaders.rpf', 0, 1024, fp);
  const parsed = ioOpfsStore.parseOpfsL2RangeFileMeta(fileName);
  assert.deepEqual(
    { offset: parsed.offset, unitLength: parsed.unitLength, fp: parsed.fp },
    { offset: 0, unitLength: 1024, fp },
  );

  // Part A: Standalone IoOpfsStore persistence + read-back via SyncAccessHandle.
  const slabSize = 1024;
  const payload0 = makePatternBytes(slabSize, 0x11);
  const payload1 = makePatternBytes(slabSize, 0x22);
  const opfsDir = createMockOpfsDir();
  const storeA = new ioOpfsStore.IoOpfsStore({
    opfsDir,
    getFileFingerprint: () => fp,
    getDefaultUnitBytes: () => slabSize,
  });

  assert.equal(storeA.maybeWriteThrough('/game/shaders.rpf', 0, slabSize, payload0), true);
  await storeA.flushWrites();
  assert.equal(storeA.getStats().opfsL2Writes, 1);
  assert.equal(opfsDir.counts.syncWriteCalls, 1);
  assert.equal(opfsDir.counts.writableWrites, 0);

  const warmRead = await storeA.tryRead('/game/shaders.rpf', 0, slabSize, 4096);
  assert.deepEqual(warmRead, payload0);
  assert.equal(storeA.getStats().opfsL2Hits, 1);
  assert.equal(storeA.isHitBuffer(warmRead), true);
  assert.equal(opfsDir.counts.syncReadCalls, 1);

  // Part B: Corruption resilience — truncated/corrupted OPFS entry fails length check, returns null,
  //         and schedules invalidation so caller safely falls back to HTTP.
  opfsDir.files.set(fileName, payload0.slice(0, 100)); // corrupt length (100 != 1024)
  const corruptRead = await storeA.tryRead('/game/shaders.rpf', 0, slabSize, 4096);
  assert.equal(corruptRead, null, 'Truncated/corrupted OPFS entry must return null');
  assert.equal(storeA.getStats().opfsL2Misses, 1);
  await storeA.flushWrites();
  assert.ok(storeA.getStats().opfsL2Invalidations >= 1);

  // Part C: SyncAccessHandle failure falls back cleanly to createWritable() on write and getFile() on read.
  const fallbackDir = createMockOpfsDir({
    throwOnSyncWrite: new Error('NoModificationAllowedError: locked'),
    throwOnSyncRead: new Error('NoModificationAllowedError: locked'),
  });
  const storeB = new ioOpfsStore.IoOpfsStore({
    opfsDir: fallbackDir,
    getFileFingerprint: () => fp,
    getDefaultUnitBytes: () => slabSize,
  });
  assert.equal(storeB.maybeWriteThrough('/game/shaders.rpf', 0, slabSize, payload0), true);
  await storeB.flushWrites();
  assert.equal(fallbackDir.counts.syncWriteCalls, 1);
  assert.equal(fallbackDir.counts.writableWrites, 1);
  assert.equal(storeB.getStats().opfsL2Writes, 1);

  const fallbackRead = await storeB.tryRead('/game/shaders.rpf', 0, slabSize, 4096);
  assert.deepEqual(fallbackRead, payload0);
  assert.equal(fallbackDir.counts.syncReadCalls, 1);
  assert.equal(fallbackDir.counts.getFileCalls, 1);

  // Part D: Unrecoverable OPFS read exception degrades gracefully to null (miss) without throwing.
  const brokenDir = createMockOpfsDir({
    throwOnSyncRead: new Error('Disk I/O fault'),
    throwOnGetFile: new Error('Disk I/O fault'),
  });
  brokenDir.files.set(fileName, payload0.slice());
  const storeBroken = new ioOpfsStore.IoOpfsStore({
    opfsDir: brokenDir,
    getFileFingerprint: () => fp,
  });
  const brokenRead = await storeBroken.tryRead('/game/shaders.rpf', 0, slabSize, 4096);
  assert.equal(brokenRead, null);
  assert.equal(storeBroken.getStats().opfsL2Misses, 1);

  // Part E: QuotaExceededError triggers serialized eviction of oldest entry and retries cleanly.
  const tightDir = createMockOpfsDir({ maxQuotaBytes: slabSize }); // fits exactly 1 slab
  const storeQuota = new ioOpfsStore.IoOpfsStore({
    opfsDir: tightDir,
    maxOpfsL2WriteConcurrency: 1,
    getFileFingerprint: () => fp,
    getDefaultUnitBytes: () => slabSize,
    getQuotaScaleBytes: () => slabSize,
  });
  assert.equal(storeQuota.maybeWriteThrough('/game/shaders.rpf', 0, slabSize, payload0), true);
  await storeQuota.flushWrites();
  assert.equal(storeQuota.maybeWriteThrough('/game/shaders.rpf', slabSize, slabSize, payload1), true);
  await storeQuota.flushWrites();
  assert.equal(storeQuota.getStats().opfsL2Writes, 2);
  assert.equal(storeQuota.getStats().opfsL2WriteErrors, 0);
  assert.equal(tightDir.files.has(fileName), false, 'Oldest slab must be evicted under quota pressure');
  assert.equal(
    tightDir.files.has(ioOpfsStore.opfsL2RangeFileName('game/shaders.rpf', slabSize, slabSize, fp)),
    true,
    'Retried slab 1 must be persisted after quota eviction',
  );
});
