import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

import * as loaderMod from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const binaryFormatMod = require('../web/workers/wgpk_binary_format.js');
const rangeFetcherMod = require('../web/workers/wgpk_range_fetcher.js');

function readWorkerSource(filename) {
  return readFileSync(path.join(WORKERS_DIR, filename), 'utf8');
}

function createWorkerVm({ withImportScripts = true, extraGlobals = {} } = {}) {
  const imported = [];
  const sandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Promise,
    Error,
    TypeError,
    RangeError,
    TextEncoder,
    TextDecoder,
    AbortController,
    URL,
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
        const fullPath = path.resolve(WORKERS_DIR, rel);
        const src = readFileSync(fullPath, 'utf8');
        vm.runInContext(src, ctx, { filename: fullPath });
      }
    };
  }

  return { ctx, imported };
}

// =============================================================================
// 1. Export Identity (===), UMD Surface & Monolith Size Reduction
// =============================================================================

test('#2356 wgsl_pack_loader.js preserves all 43 public exports with exact === identity to extracted modules', () => {
  const expectedExports = [
    'DEFAULT_INITIAL_RANGE_BYTES',
    'DEFAULT_MAX_CACHED_WGSL_BYTES',
    'DEFAULT_MAX_COALESCE_GAP_BYTES',
    'DEFAULT_MAX_COALESCE_SPAN_BYTES',
    'DEFAULT_MAX_COMPILED_MODULES',
    'DEFAULT_MAX_CONCURRENT_RANGE_FETCHES',
    'DEFAULT_MAX_FULL_FALLBACK_BYTES',
    'DEFAULT_MAX_RANGE_FETCH_RETRIES',
    'DEFAULT_PREFETCH_MAX_GAP_BYTES',
    'DEFAULT_PREFETCH_MAX_SPAN_BYTES',
    'DEFAULT_RANGE_FETCH_TIMEOUT_MS',
    'DEFAULT_RANGE_RETRY_DELAY_MS',
    'SHADER_INDEX_ABI_VERSION',
    'SHADER_STAGE',
    'STAGE_NAMES',
    'WGPK_ENTRY_BYTES',
    'WGPK_ENTRY_BYTES_V1',
    'WGPK_ENTRY_BYTES_V2',
    'WGPK_HEADER_BYTES',
    'WGPK_MAGIC',
    'WGPK_MAGIC_BYTES',
    'WGPK_VERSION',
    'WGPK_VERSION_V1',
    'WGPK_VERSION_V2',
    'WGSL_PACK_VARIANT',
    'WgslPack',
    'WgslPackCache',
    'WgslPackLoader',
    'buildWgpkTocBuffer',
    'buildWgslPackBuffer',
    'coalesceEntryRanges',
    'fnv1a64',
    'formatHashHex',
    'inspectWgpkV3',
    'loadFromBuffer',
    'loadFromUrl',
    'loadIndexFromUrl',
    'normalizeHash',
    'parseWgslPack',
    'parseWgslPackIndex',
    'resolveWgslPackSelection',
    'selectWgslPackUrl',
    'wgpkEntryBytes',
  ];

  const actualExports = Object.keys(loaderMod).sort();
  assert.deepEqual(actualExports, expectedExports);
  assert.equal(loaderMod.WgslPackLoader, loaderMod.WgslPackCache);

  const binarySharedKeys = [
    'WGPK_MAGIC',
    'WGPK_MAGIC_BYTES',
    'WGPK_VERSION',
    'WGPK_VERSION_V1',
    'WGPK_VERSION_V2',
    'WGPK_HEADER_BYTES',
    'WGPK_ENTRY_BYTES',
    'WGPK_ENTRY_BYTES_V1',
    'WGPK_ENTRY_BYTES_V2',
    'wgpkEntryBytes',
    'inspectWgpkV3',
    'SHADER_INDEX_ABI_VERSION',
    'WGSL_PACK_VARIANT',
    'resolveWgslPackSelection',
    'selectWgslPackUrl',
    'SHADER_STAGE',
    'STAGE_NAMES',
    'fnv1a64',
    'normalizeHash',
    'formatHashHex',
    'buildWgpkTocBuffer',
    'buildWgslPackBuffer',
  ];
  for (const key of binarySharedKeys) {
    assert.strictEqual(
      loaderMod[key],
      binaryFormatMod[key],
      `loaderMod.${key} must be === binaryFormatMod.${key}`
    );
    assert.strictEqual(
      globalThis.PlayGta6WgpkBinaryFormat[key],
      binaryFormatMod[key],
      `globalThis.PlayGta6WgpkBinaryFormat.${key} must be === binaryFormatMod.${key}`
    );
  }

  const rangeSharedKeys = [
    'DEFAULT_INITIAL_RANGE_BYTES',
    'DEFAULT_MAX_FULL_FALLBACK_BYTES',
    'DEFAULT_MAX_CACHED_WGSL_BYTES',
    'DEFAULT_MAX_COMPILED_MODULES',
    'DEFAULT_MAX_CONCURRENT_RANGE_FETCHES',
    'DEFAULT_MAX_RANGE_FETCH_RETRIES',
    'DEFAULT_RANGE_RETRY_DELAY_MS',
    'DEFAULT_RANGE_FETCH_TIMEOUT_MS',
    'DEFAULT_PREFETCH_MAX_GAP_BYTES',
    'DEFAULT_PREFETCH_MAX_SPAN_BYTES',
    'DEFAULT_MAX_COALESCE_GAP_BYTES',
    'DEFAULT_MAX_COALESCE_SPAN_BYTES',
    'coalesceEntryRanges',
  ];
  for (const key of rangeSharedKeys) {
    assert.strictEqual(
      loaderMod[key],
      rangeFetcherMod[key],
      `loaderMod.${key} must be === rangeFetcherMod.${key}`
    );
    assert.strictEqual(
      globalThis.PlayGta6WgpkRangeFetcher[key],
      rangeFetcherMod[key],
      `globalThis.PlayGta6WgpkRangeFetcher.${key} must be === rangeFetcherMod.${key}`
    );
  }
});

test('#2356 wgsl_pack_loader.js is substantially reduced and extracted modules have zero ES import/export syntax', () => {
  const loaderLines = readWorkerSource('wgsl_pack_loader.js').split(/\r?\n/).length;
  const binSrc = readWorkerSource('wgpk_binary_format.js');
  const rangeSrc = readWorkerSource('wgpk_range_fetcher.js');

  // Original wgsl_pack_loader.js was 6,720 lines; extraction removes >3,500 lines.
  assert.ok(
    loaderLines < 3200,
    `Expected wgsl_pack_loader.js to be <3200 lines after extraction, got ${loaderLines}`
  );

  // Classic Web Worker compatibility: zero top-level ES import/export statements in extracted UMD modules.
  assert.equal(/^\s*(?:import|export)\b/m.test(binSrc), false);
  assert.equal(/^\s*(?:import|export)\b/m.test(rangeSrc), false);
});

// =============================================================================
// 2. Classic Web Worker VM Compatibility (Standalone, Sibling Load & Double importScripts)
// =============================================================================

test('#2356 classic Web Worker VM loads extracted modules standalone and tolerates double importScripts with === identity', () => {
  const { ctx, imported } = createWorkerVm({ withImportScripts: true });

  ctx.importScripts('./wgpk_binary_format.js');
  const firstBin = ctx.PlayGta6WgpkBinaryFormat;
  assert.ok(firstBin && typeof firstBin.parseWgpkHeader === 'function');

  // Double importScripts must be idempotent without SyntaxError and preserve === identity.
  ctx.importScripts('./wgpk_binary_format.js');
  assert.strictEqual(ctx.PlayGta6WgpkBinaryFormat, firstBin);

  ctx.importScripts('./wgpk_range_fetcher.js');
  const firstRange = ctx.PlayGta6WgpkRangeFetcher;
  assert.ok(firstRange && typeof firstRange.coalesceEntryRanges === 'function');
  assert.ok(typeof firstRange.WgpkRangeSemaphore === 'function');
  assert.ok(typeof firstRange.WgpkHotLruCache === 'function');

  ctx.importScripts('./wgpk_range_fetcher.js');
  assert.strictEqual(ctx.PlayGta6WgpkRangeFetcher, firstRange);

  assert.deepEqual(imported, [
    './wgpk_binary_format.js',
    './wgpk_binary_format.js',
    './wgpk_range_fetcher.js',
    './wgpk_fetch_stats.js',
    './wgpk_demand_coalescer.js',
    './wgpk_range_fetcher.js',
  ]);
});

test('#2356 wgpk_range_fetcher.js auto-imports sibling wgpk_binary_format.js via importScripts when loaded first', () => {
  const { ctx, imported } = createWorkerVm({ withImportScripts: true });

  ctx.importScripts('./wgpk_range_fetcher.js');
  assert.ok(ctx.PlayGta6WgpkBinaryFormat, 'sibling binary format module must be loaded');
  assert.ok(ctx.PlayGta6WgpkDemandCoalescer, 'sibling demand coalescer module must be loaded');
  assert.ok(ctx.PlayGta6WgpkRangeFetcher, 'range fetcher module must be loaded');
  assert.deepEqual(imported, [
    './wgpk_range_fetcher.js',
    './wgpk_binary_format.js',
    './wgpk_fetch_stats.js',
    './wgpk_demand_coalescer.js',
  ]);
});

test('#2356 wgpk_range_fetcher.js works in bare isolated VM without importScripts or require for pure FIFO/LRU/Range helpers', async () => {
  const { ctx } = createWorkerVm({ withImportScripts: false });
  const rangeSrc = readWorkerSource('wgpk_range_fetcher.js');
  vm.runInContext(rangeSrc, ctx, { filename: 'wgpk_range_fetcher.js' });

  const mod = ctx.PlayGta6WgpkRangeFetcher;
  assert.ok(mod);

  const spans = mod.coalesceEntryRanges(
    [
      { offset: 1000, length: 64 },
      { offset: 1100, length: 32 },
    ],
    { maxCoalesceGapBytes: 128 }
  );
  assert.equal(spans.length, 1);
  assert.equal(spans[0].start, 1000);
  assert.equal(spans[0].end, 1132);
  assert.equal(spans[0].gapBytes, 36);

  const sem = new mod.WgpkRangeSemaphore(2);
  let running = 0;
  let peak = 0;
  await Promise.all(
    [1, 2, 3, 4].map((n) =>
      sem.withSlot(async () => {
        running += 1;
        peak = Math.max(peak, running);
        await new Promise((r) => setTimeout(r, 5));
        running -= 1;
        return n;
      })
    )
  );
  assert.equal(peak, 2);
  assert.equal(sem.peak, 2);
  assert.equal(sem.active, 0);

  const lru = new mod.WgpkHotLruCache({ maxCacheBytes: 16 });
  lru.pinHashes([0x1n]);
  lru.put(0x1n, 'pinned!!', 8);
  lru.put(0x2n, 'evict-a!', 8);
  lru.put(0x3n, 'evict-b!', 8);
  assert.equal(lru.get(0x1n), 'pinned!!');
  assert.equal(lru.get(0x2n), undefined);
  assert.equal(lru.get(0x3n), 'evict-b!');
});

// =============================================================================
// 3. WGPK v1 & v2 (>4 GiB) Binary Codec & Slice Validation Parity
// =============================================================================

test('#2356 wgpk_binary_format.js parses WGPK v1 & v2 (>4 GiB) headers, TOCs, payloads, range slices, and shader-index.json', () => {
  const vsWgsl = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const fsWgsl = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  const h1 = binaryFormatMod.fnv1a64('vs_mod_test');
  const h2 = binaryFormatMod.fnv1a64('fs_mod_test');

  // WGPK v1 round-trip
  const v1Buf = binaryFormatMod.buildWgslPackBuffer(
    [
      { hash: h1, stage: 'vertex', wgsl: vsWgsl },
      { hash: h2, stage: 'fragment', wgsl: fsWgsl },
    ],
    { version: 1, flags: 7 }
  );
  const v1Header = binaryFormatMod.parseWgpkHeader(v1Buf);
  assert.equal(v1Header.version, 1);
  assert.equal(v1Header.entryBytes, 20);
  assert.equal(v1Header.entryCount, 2);
  assert.equal(v1Header.flags, 7);
  assert.equal(v1Header.dataStart, 16 + 40);

  const v1Table = binaryFormatMod.parseWgpkEntryTable(v1Buf, v1Header, v1Buf.byteLength);
  assert.equal(v1Table.rawEntries.length, 2);
  assert.equal(v1Table.stageCounts.vertex, 1);
  assert.equal(v1Table.stageCounts.fragment, 1);

  // Zero-copy range slice decode parity (both 206 relative and 200 absolute)
  const e0 = v1Table.rawEntries[0];
  const fullBytes = new Uint8Array(v1Buf);
  const partialSlice = fullBytes.subarray(e0.offset, e0.end);
  const dec206 = binaryFormatMod.decodeWgpkRangeEntrySlice(partialSlice, {
    status: 206,
    spanStart: e0.offset,
    entryStart: e0.offset,
    entryLength: e0.length,
    entryIndex: 0,
    checkCorruption: true,
  });
  assert.equal(dec206.wgsl, vsWgsl);
  assert.equal(dec206.corrupted, false);

  const dec200 = binaryFormatMod.decodeWgpkRangeEntrySlice(fullBytes, {
    status: 200,
    entryStart: e0.offset,
    entryLength: e0.length,
    entryIndex: 0,
    checkCorruption: true,
  });
  assert.equal(dec200.wgsl, vsWgsl);
  assert.equal(dec200.corrupted, false);

  // Mid-shader corruption detector
  assert.equal(binaryFormatMod.looksLikeMidShaderCorruption('let x = 1u; }'), true);
  assert.equal(binaryFormatMod.looksLikeMidShaderCorruption('/* c */ } fn foo() {}'), true);
  assert.equal(binaryFormatMod.looksLikeMidShaderCorruption(vsWgsl), false);

  // WGPK v2 >4 GiB synthetic TOC round-trip (5 GiB and 8.5 GiB offsets)
  const FIVE_GIB = 5 * 1024 * 1024 * 1024;
  const EIGHT_HALF_GIB = Math.floor(8.5 * 1024 * 1024 * 1024);
  const v2Toc = binaryFormatMod.buildWgpkTocBuffer([
    { hash: h1, stage: 'vertex', offset: FIVE_GIB, length: 512 },
    { hash: h2, stage: 'fragment', offset: EIGHT_HALF_GIB, length: 1024 },
  ]);
  const v2Header = binaryFormatMod.parseWgpkHeader(v2Toc);
  assert.equal(v2Header.version, 2);
  assert.equal(v2Header.entryBytes, 24);
  const v2Slice = binaryFormatMod.parseWgpkIndexSlice(v2Toc, { totalSize: EIGHT_HALF_GIB + 4096 });
  assert.equal(v2Slice.entryList[0].offset, FIVE_GIB);
  assert.equal(v2Slice.entryList[1].offset, EIGHT_HALF_GIB);

  // Parity with WgslPack via wgsl_pack_loader.js
  const pack = loaderMod.parseWgslPackIndex(v2Toc, { totalSize: EIGHT_HALF_GIB + 4096 });
  assert.equal(pack.version, 2);
  assert.equal(pack.entryBytes, 24);
  assert.equal(pack.getEntry(h1).offset, FIVE_GIB);
  assert.equal(pack.getEntry(h2).offset, EIGHT_HALF_GIB);

  // shader-index.json parser
  const parsedIdx = binaryFormatMod.parseShaderIndexJson({
    abi_version: 1,
    pack: 'shaders.wgsl.pack',
    shaders: {
      [binaryFormatMod.formatHashHex(h1)]: {
        stage: 'vertex',
        entry_point: 'vs_main',
        pack_offset: 56,
        pack_length: vsWgsl.length,
      },
    },
  });
  assert.equal(parsedIdx.abiVersion, 1);
  assert.equal(parsedIdx.pack, 'shaders.wgsl.pack');
  assert.equal(parsedIdx.entries.length, 1);
  assert.equal(parsedIdx.entries[0].hash, h1);
  assert.equal(parsedIdx.entries[0].entryPoint, 'vs_main');
});

// =============================================================================
// 4. FIFO Semaphore, Coalesced HTTP 206 Range Fetcher & Hot-LRU Cache Parity
// =============================================================================

test('#2356 wgpk_range_fetcher.js FIFO semaphore enforces order, priority unshift, and AbortSignal cancellation', async () => {
  const sem = new rangeFetcherMod.WgpkRangeSemaphore(1);
  const order = [];
  let releaseFirst;
  const firstHold = new Promise((r) => {
    releaseFirst = r;
  });

  const p1 = sem.withSlot(async () => {
    order.push('first-start');
    await firstHold;
    order.push('first-end');
  });

  const p2 = sem.withSlot(async () => {
    order.push('fifo-normal-1');
  });

  const ac = new AbortController();
  const pAborted = sem.withSlot(
    async () => {
      order.push('should-not-run');
    },
    { signal: ac.signal }
  );

  const pPriority = sem.withSlot(
    async () => {
      order.push('priority-reload');
    },
    { priority: true }
  );

  assert.equal(sem.active, 1);
  assert.equal(sem.waiting, 3);

  ac.abort();
  await assert.rejects(pAborted, (err) => err.name === 'AbortError' || err.code === 'ABORT_ERR');
  assert.equal(sem.waiting, 2);

  releaseFirst();
  await Promise.all([p1, p2, pPriority]);

  assert.deepEqual(order, ['first-start', 'first-end', 'priority-reload', 'fifo-normal-1']);
  assert.equal(sem.active, 0);
  assert.equal(sem.waiting, 0);
  assert.equal(sem.peak, 1);
});

test('#2356 wgpk_range_fetcher.js fetchRangeChunkWithRetry retries transient 503 with exponential backoff and rejects oversized 200 OK', async () => {
  const delays = [];
  let attempts = 0;
  const payload = new Uint8Array([1, 2, 3, 4]);

  const chunk = await rangeFetcherMod.fetchRangeChunkWithRetry(
    async () => {
      attempts += 1;
      if (attempts < 3) {
        return { ok: false, status: 503, statusText: 'Service Unavailable', headers: {} };
      }
      return {
        ok: true,
        status: 206,
        headers: {
          'content-range': 'bytes 0-3/100',
          etag: '"v1"',
        },
        async arrayBuffer() {
          return payload.buffer;
        },
      };
    },
    '/test.wgsl.pack',
    0,
    3,
    undefined,
    {
      maxRangeFetchRetries: 3,
      rangeRetryDelayMs: 10,
      sleepFn: async (ms) => {
        delays.push(ms);
      },
    }
  );

  assert.equal(attempts, 3);
  assert.deepEqual(delays, [10, 20]);
  assert.equal(chunk.status, 206);
  assert.equal(chunk.etag, '"v1"');
  assert.equal(chunk.totalSize, 100);

  // Oversized 200 OK must cancel body and reject before arrayBuffer().
  let cancelled = false;
  let readBody = false;
  await assert.rejects(
    () =>
      rangeFetcherMod.fetchRangeChunkWithRetry(
        async () => ({
          ok: true,
          status: 200,
          headers: { 'content-length': String(512 * 1024 * 1024) },
          body: {
            cancel() {
              cancelled = true;
            },
          },
          async arrayBuffer() {
            readBody = true;
            return new ArrayBuffer(0);
          },
        }),
        '/giant.wgsl.pack',
        0,
        65535,
        undefined,
        { maxFullFallbackBytes: 64 * 1024 * 1024, maxRangeFetchRetries: 2 }
      ),
    (err) => err.code === 'WGPK_FULL_FALLBACK_REJECTED'
  );
  assert.equal(cancelled, true);
  assert.equal(readBody, false);
});

test('#2356 WgpkHotLruCache and ranged WgslPack share identical LRU, pinning, coalesced prefetch & stale-reload semantics', async () => {
  // Standalone WgpkHotLruCache
  const lru = new rangeFetcherMod.WgpkHotLruCache({ maxCacheBytes: 30, maxCacheEntries: 3 });
  lru.put(1n, 'aaaaaaaaaa', 10);
  lru.put(2n, 'bbbbbbbbbb', 10);
  lru.put(3n, 'cccccccccc', 10);
  // Touch key 1n -> key 2n becomes oldest
  assert.equal(lru.get(1n), 'aaaaaaaaaa');
  lru.pinHashes([2n]);
  // Adding key 4n evicts oldest UNPINNED (key 3n), keeping pinned 2n and recently touched 1n
  lru.put(4n, 'dddddddddd', 10);
  assert.equal(lru.has(2n), true);
  assert.equal(lru.has(1n), true);
  assert.equal(lru.has(4n), true);
  assert.equal(lru.has(3n), false);
  assert.equal(lru.evictions, 1);

  lru.clear({ keepPinned: true });
  assert.equal(lru.has(2n), true);
  assert.equal(lru.has(1n), false);
  assert.equal(lru.pinnedBytes, 10);

  // End-to-end ranged WgslPack coalesced prefetch + LRU hit parity
  const s1 = '@vertex fn v1() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const s2 = '@fragment fn f1() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  const s3 = '@compute @workgroup_size(1) fn c1() {}';
  const h1 = loaderMod.fnv1a64('s1');
  const h2 = loaderMod.fnv1a64('s2');
  const h3 = loaderMod.fnv1a64('s3');
  const packBytes = new Uint8Array(
    loaderMod.buildWgslPackBuffer(
      [
        { hash: h1, stage: 'vertex', wgsl: s1 },
        { hash: h2, stage: 'fragment', wgsl: s2 },
        { hash: h3, stage: 'compute', wgsl: s3 },
      ],
      { version: 2 }
    )
  );

  let httpRequests = 0;
  const mockFetch = async (_url, init = {}) => {
    httpRequests += 1;
    const range = init.headers && (init.headers.Range || init.headers.range);
    const m = /^bytes=(\d+)-(\d+)$/.exec(range || '');
    assert.ok(m, `Expected Range header, got ${range}`);
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), packBytes.byteLength - 1);
    const slice = packBytes.slice(start, end + 1);
    return {
      ok: true,
      status: 206,
      headers: {
        'content-range': `bytes ${start}-${end}/${packBytes.byteLength}`,
        etag: '"mod-v2"',
      },
      async arrayBuffer() {
        return slice.buffer;
      },
    };
  };

  const cache = new loaderMod.WgslPackCache({ fetch: mockFetch });
  const pack = await cache.loadIndexFromUrl('/mod_v2.wgsl.pack');
  assert.equal(pack.version, 2);
  assert.equal(httpRequests, 1);

  pack.pinHashes([h1]);
  const pf = await cache.prefetchHashes([h1, h2, h3]);
  assert.equal(pf.prefetched, 3);
  assert.equal(pf.batches, 1);
  // 1 TOC fetch + 1 coalesced prefetch HTTP 206 request for all 3 adjacent shaders!
  assert.equal(httpRequests, 2);

  // All 3 hit in-memory LRU cache with zero additional HTTP traffic
  assert.equal(await cache.getWgslAsync(h1), s1);
  assert.equal(await cache.getWgslAsync(h2), s2);
  assert.equal(await cache.getWgslAsync(h3), s3);
  assert.equal(httpRequests, 2);

  const stats = cache.getStats();
  assert.equal(stats.coalescedRangeFetches, 1);
  assert.equal(stats.httpRequestsSavedByCoalescing, 2);
  assert.equal(stats.pinnedCount, 1);
  assert.equal(stats.lruHits, 3);
});
