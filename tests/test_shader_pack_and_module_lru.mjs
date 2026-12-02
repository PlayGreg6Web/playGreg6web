// Focused hardening & regression tests for sustained 3D-world WGSL shader-pack streaming
// (3.4 GB WGPK v2, 37,549 shader stages) and bounded GPUShaderModule LRU lifecycle:
//   - web/workers/wgpk_binary_format.js
//   - web/workers/wgpk_range_fetcher.js
//   - web/workers/wgsl_pack_loader.js
//   - web/workers/shader_module_lru.js
// Refs: #2419, #663

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

import {
  WGPK_VERSION_V2,
  WGPK_HEADER_BYTES,
  WGPK_ENTRY_BYTES_V2,
  SHADER_STAGE,
  formatHashHex,
  buildWgpkTocBuffer,
  buildWgslPackBuffer,
  parseWgslPack,
  WgslPack,
  WgslPackCache,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..'
);
const WORKERS_DIR = path.join(REPO_ROOT, 'web', 'workers');

const binaryFormat = require('../web/workers/wgpk_binary_format.js');
const rangeFetcher = require('../web/workers/wgpk_range_fetcher.js');
const shaderModuleLruMod = require('../web/workers/shader_module_lru.js');

const encoder = new TextEncoder();

function buildVirtualRangeFetch(tocBytes, segmentsByOffset, totalBytes, hooks = {}) {
  const toc = tocBytes instanceof Uint8Array ? tocBytes : new Uint8Array(tocBytes);
  const requests = [];

  const fetchImpl = async (url, init = {}) => {
    const method = (init.method || 'GET').toUpperCase();
    const hdrs = init.headers || {};
    const rangeHeader =
      typeof hdrs.get === 'function'
        ? hdrs.get('Range') || hdrs.get('range')
        : hdrs.Range || hdrs.range || null;
    requests.push({ url, method, rangeHeader, signal: init.signal || null });

    if (typeof hooks.onRequest === 'function') {
      const override = await hooks.onRequest({ url, method, rangeHeader, init });
      if (override !== null && override !== undefined) {
        return override;
      }
    }

    if (method === 'HEAD') {
      return {
        ok: true,
        status: 200,
        statusText: 'OK',
        headers: new Headers({
          'Content-Length': String(totalBytes),
          'Accept-Ranges': 'bytes',
        }),
        body: hooks.headBody || null,
      };
    }

    const m = /^bytes=(\d+)-(\d+)$/i.exec(String(rangeHeader || '').trim());
    assert.ok(m, `Expected Range header, got ${rangeHeader}`);
    const reqStart = Number(m[1]);
    const reqEnd = Math.min(Number(m[2]), totalBytes - 1);
    const outLen = reqEnd - reqStart + 1;
    const out = new Uint8Array(outLen);

    if (reqStart < toc.byteLength) {
      const copyEnd = Math.min(reqEnd + 1, toc.byteLength);
      out.set(toc.subarray(reqStart, copyEnd), 0);
    }
    for (const seg of segmentsByOffset) {
      const segStart = seg.offset;
      const segEnd = seg.offset + seg.bytes.byteLength;
      const overlapStart = Math.max(reqStart, segStart);
      const overlapEnd = Math.min(reqEnd + 1, segEnd);
      if (overlapStart < overlapEnd) {
        out.set(
          seg.bytes.subarray(overlapStart - segStart, overlapEnd - segStart),
          overlapStart - reqStart
        );
      }
    }

    return {
      ok: true,
      status: 206,
      statusText: 'Partial Content',
      headers: new Headers({
        'Content-Range': `bytes ${reqStart}-${reqEnd}/${totalBytes}`,
        'Content-Length': String(outLen),
        ETag: '"v1-3d-world"',
      }),
      async arrayBuffer() {
        return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
      },
    };
  };

  return { fetchImpl, requests };
}

function makeMockDevice(name = 'gpu', overrides = {}) {
  let nextId = 1;
  const created = [];
  return {
    name,
    created,
    createShaderModule(desc) {
      const mod = {
        device: name,
        id: nextId++,
        label: desc.label,
        code: desc.code,
        getCompilationInfo: async () => ({ messages: [] }),
      };
      created.push(mod);
      return mod;
    },
    ...overrides,
  };
}

// =============================================================================
// 1. 37,549-stage 3.4 GB WGPK v2 TOC & Zero-Alloc Hot Paths
// =============================================================================

test('#2419/#663 37,549-stage 3.4 GB WGPK v2 compact TOC binary search, zero-alloc lookups, and UTF-8 byte sizing', () => {
  const STAGE_COUNT = 37_549;
  const TOTAL_PACK_BYTES = 3_650_722_201; // ~3.40 GiB
  const tocSize = WGPK_HEADER_BYTES + STAGE_COUNT * WGPK_ENTRY_BYTES_V2;
  const toc = new Uint8Array(tocSize);
  const dv = new DataView(toc.buffer);

  // Header: "WGPK", version=2, entryCount=37549, flags=0
  toc.set([0x57, 0x47, 0x50, 0x4b], 0);
  dv.setUint32(4, WGPK_VERSION_V2, true);
  dv.setUint32(8, STAGE_COUNT, true);
  dv.setUint32(12, 0, true);

  // Populate 37,549 strictly ascending 64-bit hashes spanning up to ~3.4 GB offsets.
  let offset = tocSize;
  const stride = Math.floor((TOTAL_PACK_BYTES - tocSize - 4096) / STAGE_COUNT);
  for (let i = 0; i < STAGE_COUNT; i += 1) {
    const base = WGPK_HEADER_BYTES + i * WGPK_ENTRY_BYTES_V2;
    const hash = 0x1000_0000_0000_0000n + BigInt(i) * 0x0001_0000_0000_0013n;
    dv.setBigUint64(base, hash, true);
    toc[base + 8] = (i % 3) + 1; // VERTEX=1, FRAGMENT=2, COMPUTE=3
    dv.setUint32(base + 12, 256, true);
    dv.setBigUint64(base + 16, BigInt(offset), true);
    offset += stride;
  }

  const compact = binaryFormat.parseWgpkTocCompact(toc, { totalSize: TOTAL_PACK_BYTES });
  assert.equal(compact.entryCount, STAGE_COUNT);
  assert.equal(compact.sortedByHash, true);
  assert.ok(compact.maxEnd > 3_400_000_000, `expected >3.4 GB offset span, got ${compact.maxEnd}`);

  // Verify zero JSON.stringify / Object.keys / Object.entries on hot compact TOC lookups.
  const probeIndices = [0, 1, 1024, 18774, STAGE_COUNT - 2, STAGE_COUNT - 1];
  const probeHexes = probeIndices.map((idx) => {
    const e = compact.getEntryAt(idx);
    return { idx, hash: e.hash, hex: e.hashHex, bareHex: e.hashHex.slice(2) };
  });

  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let forbidden = 0;
  JSON.stringify = (...a) => { forbidden += 1; return origStringify(...a); };
  Object.keys = (...a) => { forbidden += 1; return origKeys(...a); };
  Object.entries = (...a) => { forbidden += 1; return origEntries(...a); };
  try {
    for (let r = 0; r < 50; r += 1) {
      for (const p of probeHexes) {
        assert.equal(compact.findIndexByHash(p.hex), p.idx);
        assert.equal(compact.findIndexByHash(p.bareHex), p.idx);
        assert.equal(compact.findIndexByHash(p.hash), p.idx);
      }
    }
    assert.equal(compact.findIndexByHash('0xdeadbeefcafebabe'), -1);
    assert.equal(compact.findIndexByHash(12345), -1);
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }
  assert.equal(forbidden, 0);

  // Verify createDynamicShaderEntry measures exact UTF-8 byte length (including multi-byte & surrogates).
  const samples = [
    '@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }',
    '// café \u00e9 \u2603 \u{1F680} \ud800 unpaired',
  ];
  for (let i = 0; i < samples.length; i += 1) {
    const entry = binaryFormat.createDynamicShaderEntry(BigInt(i + 1), 'fragment', samples[i]);
    assert.equal(entry.length, encoder.encode(samples[i]).byteLength);
  }
});

// =============================================================================
// 2. WGPK Binary Format & HTTP Range Hardening
// =============================================================================

test('#2419/#663 wgpk_binary_format hardens malformed headers, range slices, and shader-index.json bounds', () => {
  const validBuf = buildWgslPackBuffer(
    [{ hash: 0x101n, stage: 'vertex', wgsl: '@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' }],
    { version: 2 }
  );

  assert.throws(() => binaryFormat.parseWgpkEntryTable(validBuf, null), TypeError);
  assert.throws(
    () => binaryFormat.parseWgpkEntryTable(validBuf, { version: 2, entryCount: -1, dataStart: 16 }),
    RangeError
  );
  assert.throws(
    () => binaryFormat.parseWgpkEntryTable(validBuf, { version: 2, entryCount: 1, dataStart: 16 }),
    RangeError
  );

  assert.throws(() => binaryFormat.decodeWgpkRangeEntrySlice(new Uint8Array(8), null), TypeError);
  assert.throws(
    () =>
      binaryFormat.decodeWgpkRangeEntrySlice(new Uint8Array(8), {
        status: 404,
        entryStart: 0,
        entryLength: 4,
      }),
    RangeError
  );

  const parsedIdx = binaryFormat.parseShaderIndexJson({
    abi_version: 1,
    pack: 'test.wgsl.pack',
    shaders: {
      '0x0000000000000001': {
        stage: 'fragment',
        pack_offset: -5,
        pack_length: Number.NaN,
      },
      '0x0000000000000002': {
        stage: 'compute',
        pack_offset: 4096,
        pack_length: 128,
      },
    },
  });
  assert.equal(parsedIdx.entries[0].packOffset, null);
  assert.equal(parsedIdx.entries[0].packLength, null);
  assert.equal(parsedIdx.entries[1].packOffset, 4096);
  assert.equal(parsedIdx.entries[1].packLength, 128);
});

test('#2419/#663 wgpk_range_fetcher rejects malformed 206 Content-Range (non-retryable + cancels body) and bounds bogus TOC allocations', async () => {
  let bodyCancelled = false;
  let attempts = 0;

  const badRangeFetch = async () => {
    attempts += 1;
    return {
      ok: true,
      status: 206,
      statusText: 'Partial Content',
      headers: new Headers({ 'Content-Range': 'bytes invalid-header' }),
      body: {
        cancel() {
          bodyCancelled = true;
          return Promise.resolve();
        },
      },
      async arrayBuffer() {
        throw new Error('must not read arrayBuffer when Content-Range is malformed');
      },
    };
  };

  await assert.rejects(
    () =>
      rangeFetcher.fetchRangeChunkWithRetry(badRangeFetch, 'https://local.test/bad.pack', 0, 63, undefined, {
        maxRangeFetchRetries: 3,
        rangeRetryDelayMs: 1,
      }),
    (err) => err && err.code === 'WGPK_INVALID_CONTENT_RANGE' && err.httpStatus === 206
  );
  assert.equal(bodyCancelled, true, 'malformed 206 response body must be cancelled');
  assert.equal(attempts, 1, 'WGPK_INVALID_CONTENT_RANGE must not be retried');

  // Bogus header claiming 20,000,000 entries (~480 MiB TOC) with unknown total size (*) must fail before OOM.
  const bogusHeader = new Uint8Array(64);
  const dv = new DataView(bogusHeader.buffer);
  bogusHeader.set([0x57, 0x47, 0x50, 0x4b], 0);
  dv.setUint32(4, WGPK_VERSION_V2, true);
  dv.setUint32(8, 20_000_000, true);
  dv.setUint32(12, 0, true);

  const bogusTocFetch = async () => ({
    ok: true,
    status: 206,
    statusText: 'Partial Content',
    headers: new Headers({ 'Content-Range': 'bytes 0-63/*' }),
    async arrayBuffer() {
      return bogusHeader.buffer.slice(0);
    },
  });

  await assert.rejects(
    () =>
      WgslPack.loadIndexFromUrl('https://local.test/bogus-toc.pack', {
        fetch: bogusTocFetch,
        initialRangeBytes: 64,
        maxFullFallbackBytes: 64 * 1024 * 1024,
      }),
    /exceeds safety limit/i
  );

  // Pathological 1-byte-per-chunk TOC continuation must stop at DEFAULT_MAX_CONTINUATION_CHUNKS.
  const validToc = new Uint8Array(
    buildWgpkTocBuffer(
      Array.from({ length: 200 }, (_, i) => ({
        hash: BigInt(i + 1),
        stage: SHADER_STAGE.COMPUTE,
        offset: 8192 + i * 32,
        length: 16,
      })),
      { version: 2 }
    )
  );
  const totalBytes = 8192 + 200 * 32 + 64;
  let chunkCalls = 0;
  const dripFetch = async (_url, init = {}) => {
    chunkCalls += 1;
    const m = /^bytes=(\d+)-(\d+)$/i.exec(init.headers.Range);
    const start = Number(m[1]);
    // First chunk returns 16 bytes (header), every subsequent chunk drips 1 byte.
    const count = start === 0 ? 16 : 1;
    const end = Math.min(start + count - 1, validToc.byteLength - 1);
    const slice = validToc.slice(start, end + 1);
    return {
      ok: true,
      status: 206,
      statusText: 'Partial Content',
      headers: new Headers({ 'Content-Range': `bytes ${start}-${end}/${totalBytes}` }),
      async arrayBuffer() {
        return slice.buffer.slice(slice.byteOffset, slice.byteOffset + slice.byteLength);
      },
    };
  };

  await assert.rejects(
    () =>
      WgslPack.loadIndexFromUrl('https://local.test/drip.pack', {
        fetch: dripFetch,
        initialRangeBytes: 16,
      }),
    /exceeded maximum chunk count/i
  );
  assert.ok(chunkCalls <= rangeFetcher.DEFAULT_MAX_CONTINUATION_CHUNKS + 2);
});

test('#2419/#663 WgpkRangeSemaphore.reset() prevents stale pre-reset tasks from breaking post-reset concurrency cap', async () => {
  const sem = new rangeFetcher.WgpkRangeSemaphore(1);

  let releaseStale = null;
  let runningNew = 0;
  let peakNew = 0;

  // Start task T1 holding slot 1.
  const t1 = sem.withSlot(
    () =>
      new Promise((resolve) => {
        releaseStale = resolve;
      })
  );
  assert.equal(sem.active, 1);

  // Reset semaphore while T1 is still running.
  sem.reset('device-lost');
  assert.equal(sem.active, 0);

  // Start post-reset tasks T2 and T3 with concurrency limit 1.
  let releaseT2 = null;
  const t2 = sem.withSlot(async () => {
    runningNew += 1;
    peakNew = Math.max(peakNew, runningNew);
    await new Promise((resolve) => {
      releaseT2 = resolve;
    });
    runningNew -= 1;
    return 't2';
  });
  const t3 = sem.withSlot(async () => {
    runningNew += 1;
    peakNew = Math.max(peakNew, runningNew);
    await Promise.resolve();
    runningNew -= 1;
    return 't3';
  });

  assert.equal(sem.active, 1);
  assert.equal(sem.waiting, 1);

  // Now old pre-reset task T1 finishes! It MUST NOT release T2's slot or wake T3 early!
  releaseStale('stale');
  await t1;
  await Promise.resolve();
  assert.equal(sem.active, 1, 'stale pre-reset task must not decrement post-reset active count');
  assert.equal(sem.waiting, 1, 'stale pre-reset task must not wake post-reset waiter T3');
  assert.equal(peakNew, 1);

  releaseT2();
  const [r2, r3] = await Promise.all([t2, t3]);
  assert.equal(r2, 't2');
  assert.equal(r3, 't3');
  assert.equal(peakNew, 1, 'post-reset concurrency limit 1 must never be exceeded');
  assert.equal(sem.active, 0);
});

test('#2419/#663 WgslPack.destroy() immediately aborts stalled fetches ignoring AbortSignal, releases buffer memory, and is idempotent', async () => {
  // 1. Ranged pack: stalled fetcher that ignores requestInit.signal still wakes immediately on destroy().
  const wgsl = '@compute @workgroup_size(1) fn main() {}\n';
  const payload = encoder.encode(wgsl);
  const hash = 0x5555n;
  const off = 4096;
  const totalBytes = 8192;
  const toc = buildWgpkTocBuffer(
    [{ hash, stage: SHADER_STAGE.COMPUTE, offset: off, length: payload.byteLength }],
    { version: 2 }
  );

  let releaseIgnoredFetch = null;
  let lateBodyCancelled = false;
  let requestStarted = null;
  const startedPromise = new Promise((r) => {
    requestStarted = r;
  });

  const { fetchImpl } = buildVirtualRangeFetch(toc, [{ offset: off, bytes: payload }], totalBytes, {
    onRequest({ rangeHeader }) {
      if (rangeHeader && rangeHeader.startsWith(`bytes=${off}-`)) {
        requestStarted();
        return new Promise((resolve) => {
          releaseIgnoredFetch = () =>
            resolve({
              ok: true,
              status: 206,
              headers: new Headers({ 'Content-Range': `bytes ${off}-${off + payload.byteLength - 1}/${totalBytes}` }),
              body: {
                cancel() {
                  lateBodyCancelled = true;
                  return Promise.resolve();
                },
              },
              async arrayBuffer() {
                return payload.buffer.slice(0);
              },
            });
        });
      }
      return null;
    },
  });

  const rangedPack = await WgslPack.loadIndexFromUrl('https://local.test/stalled.pack', {
    fetch: fetchImpl,
    rangeFetchTimeoutMs: 60_000,
  });

  const startMs = Date.now();
  const p = rangedPack.getWgslAsync(hash);
  await startedPromise;
  rangedPack.destroy();
  rangedPack.destroy(); // idempotent second call

  await assert.rejects(() => p, (err) => err && err.name === 'AbortError');
  assert.ok(Date.now() - startMs < 2000, 'destroy() must reject immediately even if fetcher ignores AbortSignal');
  assert.equal(rangedPack.size, 0);

  // If the stalled fetcher eventually resolves after destroy(), its body is cancelled cleanly.
  releaseIgnoredFetch();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(lateBodyCancelled, true);

  // 2. Buffer pack: destroy() disposes backing ArrayBuffer and clears TOC maps.
  const buf = buildWgslPackBuffer([{ hash, stage: 'compute', wgsl }], { version: 2 });
  const bufPack = parseWgslPack(buf, { lazyDecode: true });
  const entryRef = bufPack.getByHash(hash);
  assert.equal(bufPack.size, 1);
  bufPack.destroy();
  bufPack.destroy(); // idempotent
  assert.equal(bufPack.size, 0);
  assert.throws(() => entryRef.wgsl, /destroyed/i);

  // 3. String passed to prefetchHashes throws TypeError instead of iterating characters.
  const cache = new WgslPackCache();
  cache.loadPackBuffer(buf, 'p');
  await assert.rejects(() => cache.prefetchHashes('0x0000000000005555'), TypeError);
  const bufPack2 = parseWgslPack(buf);
  await assert.rejects(() => bufPack2.prefetchHashes('0x0000000000005555'), TypeError);
});

// =============================================================================
// 3. ShaderModuleLru: Dual Budget, Zero-Byte Skip, Source Release & UMD Identity
// =============================================================================

test('#2419/#663 ShaderModuleLru enforces maxLive:null byte-only eviction, skips 0-byte entries, releases entry.code, and preserves double-importScripts === identity', () => {
  // 1. Classic Web Worker double importScripts preserves exact === identity & instanceof.
  const sandbox = {
    console,
    Map,
    Set,
    WeakMap,
    BigInt,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  const src = fs.readFileSync(path.join(WORKERS_DIR, 'shader_module_lru.js'), 'utf8');
  vm.runInContext(src, ctx, { filename: 'shader_module_lru.js' });
  const firstApi = ctx.PlayGta6ShaderModuleLru;
  const instanceBefore = new firstApi.ShaderModuleLru({ maxLive: 4 });
  vm.runInContext(src, ctx, { filename: 'shader_module_lru.js' });
  assert.strictEqual(ctx.PlayGta6ShaderModuleLru, firstApi, 'double importScripts must preserve === identity');
  assert.equal(instanceBefore instanceof ctx.PlayGta6ShaderModuleLru.ShaderModuleLru, true);

  // 2. Tail-hit touch after deleting old tail performs zero Map mutations on sole entry.
  const lru = new shaderModuleLruMod.ShaderModuleLru({ maxLive: 8, maxWgslBytes: 4096 });
  lru.touch(1, 500);
  lru.touch(2, 500);
  lru.delete(2); // clears _tailId
  let mapDeletes = 0;
  let mapSets = 0;
  const origDel = lru._entries.delete.bind(lru._entries);
  const origSet = lru._entries.set.bind(lru._entries);
  lru._entries.delete = (...a) => { mapDeletes += 1; return origDel(...a); };
  lru._entries.set = (...a) => { mapSets += 1; return origSet(...a); };
  lru.touch(1, 500);
  assert.equal(mapDeletes, 0);
  assert.equal(mapSets, 0);
  lru._entries.delete = origDel;
  lru._entries.set = origSet;

  // 3. Byte-only eviction with maxLive: null honors unlimited count and skips 0-byte entries.
  const lruBytes = new shaderModuleLruMod.ShaderModuleLru({ maxLive: 2, maxWgslBytes: 2000 });
  lruBytes.touch('zero', 0);
  lruBytes.touch('big1', 1500);
  lruBytes.touch('big2', 1500);
  const evictedIds = [];
  const count = lruBytes.evictIfNeeded({
    maxLive: null,
    maxWgslBytes: 2000,
    onEvict: (id) => evictedIds.push(id),
  });
  assert.equal(count, 1);
  assert.deepEqual(evictedIds, ['big1']);
  assert.equal(lruBytes.has('zero'), true, '0-byte entry must not be evicted during byte-only eviction');
  assert.equal(lruBytes.has('big2'), true);
  assert.equal(lruBytes.residentWgslBytes, 1500);

  // 4. reset() and destroy() are idempotent.
  lruBytes.pin('big2');
  lruBytes.reset({ resetCounters: true });
  assert.equal(lruBytes.empty, true);
  assert.equal(lruBytes.pinnedCount, 0);
  assert.equal(lruBytes.residentWgslBytes, 0);
  lruBytes.destroy();
  lruBytes.destroy();
  assert.equal(lruBytes.empty, true);

  // 5. Processor onEvict releases entry.code promptly while preserving codeLen; rematerialization releases entry.code.
  const mockWgsl = '@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.25); }';
  const mockPack = {
    _shaderEntries: new Map([[0xabc1n, { pack: { mode: 'buffer' } }]]),
    _shaderEntriesByHex: new Map([['0x000000000000abc1', 0xabc1n]]),
    has: (k) => k === 0xabc1n || k === '0x000000000000abc1',
    hasCachedWgslText: () => false,
    getWgsl: () => mockWgsl,
    releaseWgslText: () => true,
  };
  const processor = {
    wgslPackCache: mockPack,
    shaderModules: new Map(),
    _shaderModuleGenerations: new Map(),
    _pendingRangedPipelines: new Map(),
    _liveDeferredRangedShaderCount: 0,
    _compileShaderModuleEntry(_id, entry) {
      entry.module = { compiled: true };
      return entry;
    },
  };
  shaderModuleLruMod.attachShaderModuleLruToProcessor(processor, { maxLive: 2, maxWgslBytes: 4096 });
  const entry = {
    source: 'pack',
    module: { initial: true },
    hashHex: '0x000000000000abc1',
    code: mockWgsl,
    codeLen: 0,
  };
  processor.shaderModules.set(10, entry);
  assert.equal(shaderModuleLruMod.noteShaderModuleLiveForProcessor(processor, 10, entry), true);
  // Evict using maxLive: null and maxBytes: 0 (must honor null as unlimited count and evict via byte budget).
  const ev = shaderModuleLruMod.evictColdShaderModulesForProcessor(processor, null, 0);
  assert.equal(ev, 1);
  assert.equal(entry.module, null);
  assert.equal(entry.code, null, 'onEvict must release retained WGSL source string');
  assert.equal(entry.codeLen, mockWgsl.length, 'onEvict must preserve codeLen before clearing code');

  // Re-materialize: compiled succeeds, entry.code returns to null (zero source retention).
  const remat = shaderModuleLruMod.rematerializeEvictedShaderEntry(processor, null, 10, entry);
  assert.ok(remat && remat.module && remat.module.compiled === true);
  assert.equal(entry.code, null, 'rematerialize must not retain temporary WGSL source string');
  assert.equal(entry.codeLen, mockWgsl.length);
});

// =============================================================================
// 4. WgslPackCache: Per-Device onDeviceLost Isolation, Throw Cleanup & Prewarm Halt
// =============================================================================

test('#2419/#663 WgslPackCache isolates per-device onDeviceLost, releases WGSL text on compile throw, and halts prewarm during getCompilationInfo', async () => {
  const wgslA = '@vertex fn vs_a() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n';
  const wgslB = '@fragment fn fs_b() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n';
  const bytesA = encoder.encode(wgslA);
  const bytesB = encoder.encode(wgslB);
  const hashA = 0x7001n;
  const hashB = 0x7002n;
  const offA = 4096;
  const offB = 8192;
  const totalBytes = 16384;
  const toc = buildWgpkTocBuffer(
    [
      { hash: hashA, stage: SHADER_STAGE.VERTEX, offset: offA, length: bytesA.byteLength },
      { hash: hashB, stage: SHADER_STAGE.FRAGMENT, offset: offB, length: bytesB.byteLength },
    ],
    { version: 2 }
  );

  let releaseA = null;
  let aStarted = null;
  const aStartedPromise = new Promise((r) => { aStarted = r; });

  const { fetchImpl } = buildVirtualRangeFetch(
    toc,
    [
      { offset: offA, bytes: bytesA },
      { offset: offB, bytes: bytesB },
    ],
    totalBytes,
    {
      async onRequest({ rangeHeader }) {
        if (rangeHeader && rangeHeader.startsWith(`bytes=${offA}-`)) {
          if (aStarted) aStarted();
          await new Promise((r) => {
            releaseA = r;
          });
        }
        return null;
      },
    }
  );

  const cache = new WgslPackCache({ releaseSourceAfterCompile: true });
  await cache.loadIndexFromUrl('https://local.test/devloss.pack', { fetch: fetchImpl });

  const devA = makeMockDevice('devA');
  const devB = makeMockDevice('devB');

  // Start async ranged fetch+compile for hashA on devA.
  const pLostDevA = cache.getOrCreateShaderModuleAsync(devA, hashA);
  await aStartedPromise;
  // Losing devA while range fetch is in-flight must abort before calling devA.createShaderModule().
  cache.onDeviceLost(devA);
  releaseA();
  await assert.rejects(
    () => pLostDevA,
    (err) => err && err.name === 'AbortError' && err.code === 'WGPK_DEVICE_LOST'
  );
  assert.equal(devA.created.length, 0, 'must never call createShaderModule on a lost device');

  // Losing devB while devA fetches hashB must NOT discard or break healthy devA's cache!
  const devC = makeMockDevice('devC');
  let releaseB = null;
  let bStarted = null;
  const bStartedPromise = new Promise((r) => { bStarted = r; });
  const cache2 = new WgslPackCache();
  const net2 = buildVirtualRangeFetch(toc, [{ offset: offB, bytes: bytesB }], totalBytes, {
    async onRequest({ rangeHeader }) {
      if (rangeHeader && rangeHeader.startsWith(`bytes=${offB}-`)) {
        if (bStarted) bStarted();
        await new Promise((r) => { releaseB = r; });
      }
      return null;
    },
  });
  await cache2.loadIndexFromUrl('https://local.test/devloss2.pack', { fetch: net2.fetchImpl });
  const pHealthyC = cache2.getOrCreateShaderModuleAsync(devC, hashB);
  await bStartedPromise;
  cache2.onDeviceLost(devB); // different device lost!
  releaseB();
  const modC = await pHealthyC;
  assert.ok(modC);
  assert.equal(cache2.getStats().cachedModules, 1, 'healthy device module must still be cached');
  // Calling again hits cache with 0 extra compiles.
  assert.strictEqual(await cache2.getOrCreateShaderModuleAsync(devC, hashB), modC);
  assert.equal(devC.created.length, 1);

  // Unknown hash lookup must not leak an empty Map entry in _deviceModules.
  const devUnknown = makeMockDevice('devUnknown');
  assert.throws(() => cache2.getOrCreateShaderModule(devUnknown, 0x9999n), /not found/i);
  assert.equal(cache2._deviceModules.has(devUnknown), false);

  // Buffer pack: throwing device.createShaderModule still releases decoded WGSL text in finally!
  const buf = buildWgslPackBuffer([{ hash: hashA, stage: 'vertex', wgsl: wgslA }], { version: 2 });
  const throwCache = new WgslPackCache({ lazyDecode: true, releaseSourceAfterCompile: 'auto' });
  throwCache.loadPackBuffer(buf, 'buf-throw');
  const throwingDev = makeMockDevice('throwing', {
    createShaderModule() {
      throw new Error('simulated createShaderModule failure');
    },
  });
  assert.throws(() => throwCache.getOrCreateShaderModule(throwingDev, hashA), /simulated/);
  assert.equal(
    throwCache.hasCachedWgslText(hashA),
    false,
    'decoded WGSL text must be released even when createShaderModule throws'
  );

  // prewarm() halts cleanly if onDeviceLost() fires while getCompilationInfo() is pending & rejects.
  const prewarmBuf = buildWgslPackBuffer(
    [
      { hash: hashA, stage: 'vertex', wgsl: wgslA },
      { hash: hashB, stage: 'fragment', wgsl: wgslB },
    ],
    { version: 2 }
  );
  const prewarmCache = new WgslPackCache();
  prewarmCache.loadPackBuffer(prewarmBuf, 'pw');
  const devPrewarm = makeMockDevice('devPrewarm', {
    createShaderModule(desc) {
      return {
        label: desc.label,
        async getCompilationInfo() {
          prewarmCache.onDeviceLost(devPrewarm);
          throw new Error('device lost during getCompilationInfo');
        },
      };
    },
  });
  const pwRes = await prewarmCache.prewarm(devPrewarm, null, { concurrency: 1, awaitCompilationInfo: true });
  assert.equal(pwRes.compiled, 1, 'prewarm must halt cleanly on device lost during getCompilationInfo');
  cache.destroy();
  cache2.destroy();
  throwCache.destroy();
  prewarmCache.destroy();
});
