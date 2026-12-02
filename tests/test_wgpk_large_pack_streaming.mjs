import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

import {
  WGPK_VERSION_V2,
  WGPK_HEADER_BYTES,
  WGPK_ENTRY_BYTES_V2,
  SHADER_STAGE,
  DEFAULT_MAX_COALESCE_SPAN_BYTES,
  fnv1a64,
  formatHashHex,
  coalesceEntryRanges,
  buildWgpkTocBuffer,
  buildWgslPackBuffer,
  parseWgslPackIndex,
  loadIndexFromUrl,
  loadFromUrl,
  WgslPackCache,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));
const binaryFormatMod = require('../web/workers/wgpk_binary_format.js');
const rangeFetcherMod = require('../web/workers/wgpk_range_fetcher.js');

const enc = new TextEncoder();

function makeComputeWgslOfByteSize(tag, targetBytes) {
  const header = `// large-3d-compute-${tag}\n@group(0) @binding(0) var<storage, read_write> out_${tag}: array<u32>;\n@compute @workgroup_size(64, 1, 1)\nfn cs_${tag}(@builtin(global_invocation_id) gid: vec3<u32>) {\n  out_${tag}[gid.x] = gid.x;\n  /* `;
  const footer = ' */\n}\n';
  const headerLen = enc.encode(header).byteLength;
  const footerLen = enc.encode(footer).byteLength;
  const padLen = targetBytes - headerLen - footerLen;
  assert.ok(padLen >= 0, `targetBytes ${targetBytes} too small for WGSL template`);
  const chunk = `${tag}_0123456789abcdef_`;
  const repeated = chunk.repeat(Math.ceil(padLen / chunk.length)).slice(0, padLen);
  const wgsl = `${header}${repeated}${footer}`;
  assert.equal(enc.encode(wgsl).byteLength, targetBytes);
  return wgsl;
}

function readHeaderCI(headers, name) {
  if (!headers) return null;
  if (typeof headers.get === 'function') return headers.get(name);
  const target = name.toLowerCase();
  for (const [k, v] of Object.entries(headers)) {
    if (k.toLowerCase() === target) return String(v);
  }
  return null;
}

/**
 * Sparse virtual >4 GiB HTTP 206 Range server mock that never allocates multi-GiB buffers.
 * Supports optional server-side HTTP 206 chunk size capping (`maxChunkBytes`), `Content-Range: *`,
 * mutable ETag/state swaps for stale-index reload tests, and request interception.
 */
function createVirtualLargePackServer(initialConfig) {
  const state = {
    url: initialConfig.url,
    indexBytes: new Uint8Array(initialConfig.indexBytes),
    totalBytes: initialConfig.totalBytes,
    etag: initialConfig.etag ?? '"large-v2-etag-1"',
    omitTotalInContentRange: Boolean(initialConfig.omitTotalInContentRange),
    maxChunkBytes: initialConfig.maxChunkBytes ?? Infinity,
    payloadsByOffset: new Map(),
    beforeResponse: initialConfig.beforeResponse ?? null,
  };
  for (const [off, payload] of initialConfig.payloadsByOffset.entries()) {
    state.payloadsByOffset.set(off, typeof payload === 'string' ? enc.encode(payload) : payload);
  }

  const requests = [];

  const fetchImpl = async (url, init = {}) => {
    const method = (init && init.method ? String(init.method) : 'GET').toUpperCase();
    const range = readHeaderCI(init && init.headers, 'Range');

    if (state.beforeResponse) {
      const override = await state.beforeResponse({ url, method, range, init, requests, state });
      if (override) {
        requests.push({ url, method, range, status: override.status, start: null, end: null, bytesSent: 0 });
        return override;
      }
    }

    assert.equal(url, state.url, `unexpected URL ${url}`);

    if (method === 'HEAD') {
      requests.push({ url, method, range: null, status: 200, start: null, end: null, bytesSent: 0 });
      return {
        ok: true,
        status: 200,
        statusText: 'OK',
        headers: new Headers({
          'Content-Length': String(state.totalBytes),
          'Accept-Ranges': 'bytes',
          ETag: state.etag,
        }),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    assert.ok(range, `refusing un-ranged GET on virtual ${state.totalBytes}-byte pack`);
    const m = /^bytes=(\d+)-(\d+)$/i.exec(range.trim());
    assert.ok(m, `malformed Range header: ${range}`);
    const reqStart = Number(m[1]);
    const reqEnd = Number(m[2]);
    assert.ok(Number.isSafeInteger(reqStart) && reqStart >= 0, `unsafe start ${reqStart}`);
    assert.ok(Number.isSafeInteger(reqEnd) && reqEnd >= reqStart, `unsafe end ${reqEnd}`);

    if (reqStart >= state.totalBytes) {
      requests.push({ url, method, range, status: 416, start: reqStart, end: reqEnd, bytesSent: 0 });
      return {
        ok: false,
        status: 416,
        statusText: 'Range Not Satisfiable',
        headers: new Headers({
          'Content-Range': `bytes */${state.totalBytes}`,
          ETag: state.etag,
        }),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    const cappedEnd = Math.min(reqEnd, state.totalBytes - 1, reqStart + state.maxChunkBytes - 1);
    const spanLen = cappedEnd - reqStart + 1;
    const out = new Uint8Array(spanLen);

    if (reqStart < state.indexBytes.byteLength) {
      const tocEnd = Math.min(state.indexBytes.byteLength, cappedEnd + 1);
      out.set(state.indexBytes.subarray(reqStart, tocEnd), 0);
    }

    for (const [off, payload] of state.payloadsByOffset.entries()) {
      const pEnd = off + payload.byteLength;
      const overlapStart = Math.max(reqStart, off);
      const overlapEnd = Math.min(cappedEnd + 1, pEnd);
      if (overlapStart < overlapEnd) {
        out.set(payload.subarray(overlapStart - off, overlapEnd - off), overlapStart - reqStart);
      }
    }

    const totalTag = state.omitTotalInContentRange ? '*' : String(state.totalBytes);
    requests.push({
      url,
      method,
      range,
      status: 206,
      start: reqStart,
      end: cappedEnd,
      bytesSent: out.byteLength,
    });

    return {
      ok: true,
      status: 206,
      statusText: 'Partial Content',
      headers: new Headers({
        'Content-Range': `bytes ${reqStart}-${cappedEnd}/${totalTag}`,
        'Content-Length': String(out.byteLength),
        'Accept-Ranges': 'bytes',
        ETag: state.etag,
      }),
      async arrayBuffer() {
        return out.buffer;
      },
    };
  };

  return { fetch: fetchImpl, requests, state };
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
    Headers,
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
// 1. >2 GiB / >4 GiB / 64-bit Offset Arithmetic (53-bit & BigInt Safe)
// =============================================================================

test('WGPK v2 64-bit/53-bit offset helpers handle >2 GiB, >4 GiB, and 12 GiB BigInt/Number offsets without 32-bit truncation', async () => {
  const OFF_2G = 0x8000_0000; // exact 2 GiB (signed i32 would be -2147483648)
  const OFF_4G = 0x1_0000_0000; // exact 4 GiB (u32 low bits == 0)
  const OFF_12G = 0x3_0000_0000; // 12 GiB
  const TOTAL_12_5G = 0x3_2000_0000n;

  assert.equal(binaryFormatMod.normalizeSafeOffset(BigInt(OFF_2G)), OFF_2G);
  assert.equal(binaryFormatMod.normalizeSafeOffset(BigInt(OFF_4G)), OFF_4G);
  assert.equal(binaryFormatMod.normalizeSafeOffset(BigInt(OFF_12G)), OFF_12G);
  assert.throws(
    () => binaryFormatMod.normalizeSafeOffset(BigInt(Number.MAX_SAFE_INTEGER) + 1n),
    RangeError
  );
  assert.throws(() => binaryFormatMod.normalizeSafeOffset(-1n), RangeError);
  assert.throws(() => binaryFormatMod.normalizeSafeOffset(1e20), RangeError);

  // Unsafe float-integer options must be rejected by option validators
  assert.throws(() => rangeFetcherMod.validateMaxCachedWgslBytes(1e20), RangeError);
  assert.throws(() => rangeFetcherMod.validateMaxFullFallbackBytes(1e20), RangeError);
  assert.throws(() => rangeFetcherMod.validateStreamThresholdBytes(1e20), RangeError);

  // coalesceEntryRanges accepts both Number and BigInt >4 GiB offsets accurately
  const spans = coalesceEntryRanges(
    [
      { id: '12g-b', offset: BigInt(OFF_12G + 1024), length: 512n },
      { id: '2g', offset: BigInt(OFF_2G), length: 256 },
      { id: '12g-a', offset: BigInt(OFF_12G), length: 512 },
    ],
    { maxCoalesceGapBytes: 2048, maxCoalesceSpanBytes: 8192 }
  );
  assert.equal(spans.length, 2);
  assert.equal(spans[0].start, OFF_2G);
  assert.equal(spans[0].end, OFF_2G + 256);
  assert.equal(spans[0].rangeEnd, OFF_2G + 255);
  assert.equal(spans[1].start, OFF_12G);
  assert.equal(spans[1].end, OFF_12G + 1536);
  assert.equal(spans[1].rangeEnd, OFF_12G + 1535);
  assert.deepEqual(
    spans[1].entries.map((e) => e.id),
    ['12g-a', '12g-b']
  );

  // Compact TOC & index parsers accept BigInt totalSize > 12 GiB
  const h2g = fnv1a64('offset-2g');
  const h4g = fnv1a64('offset-4g');
  const h12g = fnv1a64('offset-12g');
  const wgsl2g = makeComputeWgslOfByteSize('at2g', 1024);
  const wgsl4g = makeComputeWgslOfByteSize('at4g', 2048);
  const wgsl12g = makeComputeWgslOfByteSize('at12g', 4096);

  const toc = buildWgpkTocBuffer(
    [
      { hash: h2g, stage: SHADER_STAGE.COMPUTE, offset: BigInt(OFF_2G), length: 1024 },
      { hash: h4g, stage: SHADER_STAGE.COMPUTE, offset: BigInt(OFF_4G), length: 2048 },
      { hash: h12g, stage: SHADER_STAGE.COMPUTE, offset: BigInt(OFF_12G), length: 4096 },
    ],
    { version: WGPK_VERSION_V2 }
  );

  const compact = binaryFormatMod.parseWgpkTocCompact(toc, { totalSize: TOTAL_12_5G });
  assert.equal(compact.entryCount, 3);
  assert.equal(compact.lookupByHash(h2g).offset, OFF_2G);
  assert.equal(compact.lookupByHash(h4g).offset, OFF_4G);
  assert.equal(compact.lookupByHash(h12g).offset, OFF_12G);

  // Direct parseWgpkEntryTable rejects non-safe totalFileBytes
  const hdr = binaryFormatMod.parseWgpkHeader(toc);
  assert.throws(() => binaryFormatMod.parseWgpkEntryTable(toc, hdr, 1e20), RangeError);
  assert.throws(() => binaryFormatMod.parseWgpkEntryTable(toc, hdr, -1), RangeError);

  // End-to-end ranged HTTP 206 streaming across 2 GiB, 4 GiB, and 12 GiB offsets
  const server = createVirtualLargePackServer({
    url: '/packs/gta6-12gib.wgsl.pack',
    indexBytes: toc,
    totalBytes: Number(TOTAL_12_5G),
    payloadsByOffset: new Map([
      [OFF_2G, wgsl2g],
      [OFF_4G, wgsl4g],
      [OFF_12G, wgsl12g],
    ]),
  });

  const pack = await loadIndexFromUrl('/packs/gta6-12gib.wgsl.pack', { fetch: server.fetch });
  assert.equal(pack.version, 2);
  assert.equal(pack.totalSize, Number(TOTAL_12_5G));

  assert.equal(await pack.getWgslAsync(h2g), wgsl2g);
  assert.equal(await pack.getWgslAsync(h4g), wgsl4g);
  assert.equal(await pack.getWgslAsync(h12g), wgsl12g);

  const ranges = server.requests.slice(1).map((r) => r.range);
  assert.deepEqual(ranges, [
    `bytes=${OFF_2G}-${OFF_2G + 1023}`,
    `bytes=${OFF_4G}-${OFF_4G + 2047}`,
    `bytes=${OFF_12G}-${OFF_12G + 4095}`,
  ]);

  // decodeWgpkRangeEntrySlice works with BigInt >4 GiB offsets
  const dec = binaryFormatMod.decodeWgpkRangeEntrySlice(enc.encode(wgsl12g), {
    status: 206,
    spanStart: BigInt(OFF_12G),
    entryStart: BigInt(OFF_12G),
    entryLength: 4096n,
    checkCorruption: true,
  });
  assert.equal(dec.wgsl, wgsl12g);
  assert.equal(dec.corrupted, false);
});

// =============================================================================
// 2. Large Single-Shader Payloads (>1 MiB / >2.25 MiB WGSL) & 206 Continuation
// =============================================================================

test('large un-collapsed 1.5 MiB & 2.25 MiB 3D compute shaders at >2 GiB / >5 GiB stream intact in single-shot and server-capped 256 KiB HTTP 206 chunks', async () => {
  const SIZE_1_5_MIB = 1536 * 1024; // 1.5 MiB (> 512 KiB legacy prefetch span)
  const SIZE_2_25_MIB = 2304 * 1024; // 2.25 MiB (> 2 MiB DEFAULT_MAX_COALESCE_SPAN_BYTES!)
  assert.ok(SIZE_2_25_MIB > DEFAULT_MAX_COALESCE_SPAN_BYTES);

  const hBig1 = fnv1a64('rdna2-compute-1.5mib');
  const hBig2 = fnv1a64('rdna2-compute-2.25mib');
  const wgslBig1 = makeComputeWgslOfByteSize('big15m', SIZE_1_5_MIB);
  const wgslBig2 = makeComputeWgslOfByteSize('big225m', SIZE_2_25_MIB);

  const OFF_BIG1 = 0x9000_0000; // 2.25 GiB
  const OFF_BIG2 = 0x1_5000_0000; // 5.25 GiB
  const TOTAL = 0x1_6000_0000; // 5.5 GiB

  const toc = buildWgpkTocBuffer(
    [
      { hash: hBig1, stage: SHADER_STAGE.COMPUTE, offset: OFF_BIG1, length: SIZE_1_5_MIB },
      { hash: hBig2, stage: SHADER_STAGE.COMPUTE, offset: OFF_BIG2, length: SIZE_2_25_MIB },
    ],
    { version: WGPK_VERSION_V2 }
  );

  // A. Server caps every HTTP 206 response to 256 KiB (6 chunks for 1.5 MiB, 9 chunks for 2.25 MiB!)
  const cappedServer = createVirtualLargePackServer({
    url: '/packs/uncollapsed-compute.wgsl.pack',
    indexBytes: toc,
    totalBytes: TOTAL,
    maxChunkBytes: 256 * 1024,
    payloadsByOffset: new Map([
      [OFF_BIG1, wgslBig1],
      [OFF_BIG2, wgslBig2],
    ]),
  });

  const pack = await loadIndexFromUrl('/packs/uncollapsed-compute.wgsl.pack', {
    fetch: cappedServer.fetch,
    maxCachedWgslBytes: 8 * 1024 * 1024,
  });

  // Single-shader getWgslAsync streams 1.5 MiB across 6 x 256 KiB HTTP 206 chunks cleanly!
  const fetched1 = await pack.getWgslAsync(hBig1);
  assert.equal(fetched1, wgslBig1);
  assert.equal(pack.stats().staleIndexReloads, 0);
  // 1 TOC fetch + 6 continuation chunks for 1.5 MiB
  assert.equal(cappedServer.requests.length, 1 + 6);
  assert.equal(cappedServer.requests[1].range, `bytes=${OFF_BIG1}-${OFF_BIG1 + SIZE_1_5_MIB - 1}`);
  assert.equal(
    cappedServer.requests[2].range,
    `bytes=${OFF_BIG1 + 256 * 1024}-${OFF_BIG1 + SIZE_1_5_MIB - 1}`
  );
  assert.equal(
    cappedServer.requests[6].range,
    `bytes=${OFF_BIG1 + 5 * 256 * 1024}-${OFF_BIG1 + SIZE_1_5_MIB - 1}`
  );

  // prefetchHashes streams 2.25 MiB shader (exceeds 2 MiB maxCoalesceSpanBytes!) intact across 9 x 256 KiB chunks!
  const pfRes = await pack.prefetchHashes([hBig2]);
  assert.equal(pfRes.prefetched, 1);
  assert.equal(pfRes.batches, 1);
  assert.equal(pfRes.bytesFetched, SIZE_2_25_MIB);
  assert.equal(cappedServer.requests.length, 1 + 6 + 9);
  assert.equal(await pack.getWgslAsync(hBig2), wgslBig2);
  // Cached in LRU -> zero extra HTTP requests!
  assert.equal(cappedServer.requests.length, 1 + 6 + 9);
  assert.equal(pack.stats().cachedWgslBytes, SIZE_1_5_MIB + SIZE_2_25_MIB);
  assert.equal(
    pack.stats().rangeBytesFetched,
    cappedServer.requests[0].bytesSent + SIZE_1_5_MIB + SIZE_2_25_MIB
  );

  // B. Mid-continuation ETag change triggers clean 1x stale-index reload and recovers fresh 1.25 MiB shader!
  const SIZE_1_25_MIB = 1280 * 1024;
  const wgslBig1V2 = makeComputeWgslOfByteSize('big125m_v2', SIZE_1_25_MIB);
  const OFF_BIG1_V2 = 0x1_7000_0000;
  const TOTAL_V2 = 0x1_8000_0000;
  const tocV2 = buildWgpkTocBuffer(
    [{ hash: hBig1, stage: SHADER_STAGE.COMPUTE, offset: OFF_BIG1_V2, length: SIZE_1_25_MIB }],
    { version: WGPK_VERSION_V2 }
  );

  let dataChunksServed = 0;
  const staleMidServer = createVirtualLargePackServer({
    url: '/packs/stale-mid-chunk.wgsl.pack',
    indexBytes: toc,
    totalBytes: TOTAL,
    etag: '"etag-gen1"',
    maxChunkBytes: 512 * 1024,
    payloadsByOffset: new Map([[OFF_BIG1, wgslBig1]]),
    beforeResponse: ({ range, state }) => {
      if (range && !range.startsWith('bytes=0-')) {
        dataChunksServed += 1;
        if (dataChunksServed === 2) {
          // Swap server file mid-continuation after chunk 1 already succeeded!
          state.indexBytes = new Uint8Array(tocV2);
          state.totalBytes = TOTAL_V2;
          state.etag = '"etag-gen2"';
          state.payloadsByOffset = new Map([[OFF_BIG1_V2, enc.encode(wgslBig1V2)]]);
        }
      }
      return null;
    },
  });

  const stalePack = await loadIndexFromUrl('/packs/stale-mid-chunk.wgsl.pack', {
    fetch: staleMidServer.fetch,
  });
  const recovered = await stalePack.getWgslAsync(hBig1);
  assert.equal(recovered, wgslBig1V2);
  assert.equal(stalePack.stats().staleIndexReloads, 1);

  // C. Genuine EOF truncation (server hits totalBytes before entry end) must NOT loop infinitely
  const eofShortServer = createVirtualLargePackServer({
    url: '/packs/eof-short.wgsl.pack',
    indexBytes: toc,
    totalBytes: TOTAL,
    payloadsByOffset: new Map([[OFF_BIG1, wgslBig1]]),
    beforeResponse: ({ range }) => {
      if (range && !range.startsWith('bytes=0-')) {
        // Claim file actually ends right after 1024 bytes (EOF!)
        const shortBytes = new Uint8Array(1024).fill(0x20);
        return {
          ok: true,
          status: 206,
          statusText: 'Partial Content',
          headers: new Headers({
            'Content-Range': `bytes ${OFF_BIG1}-${OFF_BIG1 + 1023}/${OFF_BIG1 + 1024}`,
            'Content-Length': '1024',
            ETag: '"large-v2-etag-1"',
          }),
          async arrayBuffer() {
            return shortBytes.buffer;
          },
        };
      }
      return null;
    },
  });
  const eofPack = await loadIndexFromUrl('/packs/eof-short.wgsl.pack', {
    fetch: eofShortServer.fetch,
  });
  await assert.rejects(() => eofPack.getWgslAsync(hBig1), /stale|truncated/i);
});

// =============================================================================
// 3. Bounded Byte-Budget WGSL LRU Cache Under Large 1–2 MiB Compute Shaders
// =============================================================================

test('ranged WGSL LRU cache strictly enforces byte budget over twenty 1 MiB compute shaders and never evicts warm cache for oversized >budget shaders', async () => {
  const ONE_MIB = 1024 * 1024;
  const FIVE_MIB = 5 * 1024 * 1024;
  const CACHE_BUDGET = 4 * ONE_MIB; // Holds at most 4 x 1 MiB shaders

  const hashes = [];
  const wgsls = [];
  const tocDescriptors = [];
  const payloadsByOffset = new Map();

  let cursor = 0x8000_0000; // Start above 2 GiB
  for (let i = 0; i < 20; i += 1) {
    const h = fnv1a64(`compute-1mib-${i}`);
    const wgsl = makeComputeWgslOfByteSize(`c${i}`, ONE_MIB);
    hashes.push(h);
    wgsls.push(wgsl);
    tocDescriptors.push({ hash: h, stage: SHADER_STAGE.COMPUTE, offset: cursor, length: ONE_MIB });
    payloadsByOffset.set(cursor, wgsl);
    cursor += ONE_MIB;
  }

  // Also add one oversized 5 MiB shader (> 4 MiB cache budget)
  const hOversized = fnv1a64('compute-5mib-oversized');
  const wgslOversized = makeComputeWgslOfByteSize('big5m', FIVE_MIB);
  tocDescriptors.push({
    hash: hOversized,
    stage: SHADER_STAGE.COMPUTE,
    offset: cursor,
    length: FIVE_MIB,
  });
  payloadsByOffset.set(cursor, wgslOversized);
  cursor += FIVE_MIB;

  const toc = buildWgpkTocBuffer(tocDescriptors, { version: WGPK_VERSION_V2 });
  const server = createVirtualLargePackServer({
    url: '/packs/twenty-1mib.wgsl.pack',
    indexBytes: toc,
    totalBytes: cursor,
    payloadsByOffset,
  });

  const pack = await loadIndexFromUrl('/packs/twenty-1mib.wgsl.pack', {
    fetch: server.fetch,
    maxCachedWgslBytes: CACHE_BUDGET,
  });

  // Stream all 20 x 1 MiB shaders sequentially and verify byte budget holds at EVERY step!
  for (let i = 0; i < 20; i += 1) {
    const got = await pack.getWgslAsync(hashes[i]);
    assert.equal(got, wgsls[i]);
    const st = pack.stats();
    assert.ok(
      st.cachedWgslBytes <= CACHE_BUDGET,
      `cachedWgslBytes ${st.cachedWgslBytes} exceeded ${CACHE_BUDGET} at shader ${i}`
    );
  }

  const after20 = pack.stats();
  assert.equal(after20.cachedWgslBytes, CACHE_BUDGET);
  assert.equal(after20.cachedWgslEntries, 4);
  assert.equal(after20.lruEvictions, 16);

  // Most recent 4 shaders (16..19) hit LRU with zero HTTP traffic
  const reqsBeforeHotCheck = server.requests.length;
  for (let i = 16; i < 20; i += 1) {
    assert.equal(await pack.getWgslAsync(hashes[i]), wgsls[i]);
  }
  assert.equal(server.requests.length, reqsBeforeHotCheck);
  assert.equal(pack.stats().lruHits, 4);

  // Fetching oversized 5 MiB shader (> 4 MiB cap) returns full WGSL cleanly WITHOUT evicting the 4 warm 1 MiB shaders!
  assert.equal(await pack.getWgslAsync(hOversized), wgslOversized);
  assert.equal(pack.stats().cachedWgslBytes, CACHE_BUDGET);
  assert.equal(pack.stats().cachedWgslEntries, 4);
  assert.equal(pack.stats().lruEvictions, 16);
  // Warm shaders 16..19 are STILL resident!
  const reqsAfterOversized = server.requests.length;
  assert.equal(await pack.getWgslAsync(hashes[19]), wgsls[19]);
  assert.equal(server.requests.length, reqsAfterOversized);

  // WgpkHotLruCache measures exact UTF-8 bytes for multibyte strings & sanitizes invalid byteLength
  const lru = new rangeFetcherMod.WgpkHotLruCache({ maxCacheBytes: 32 });
  const utf8Str = '// 日本語 🚀'; // '// ' (3) + 3*3 (9) + ' ' (1) + 4 (4) = 17 UTF-8 bytes (len = 9 UTF-16 code units)
  const expectedUtf8Bytes = enc.encode(utf8Str).byteLength;
  assert.equal(expectedUtf8Bytes, 17);
  assert.equal(binaryFormatMod.measureUtf8ByteLength(utf8Str), expectedUtf8Bytes);
  lru.put(1n, utf8Str);
  assert.equal(lru.cachedBytes, expectedUtf8Bytes);
  lru.put(2n, 'safe', -999);
  assert.equal(lru.cachedBytes, expectedUtf8Bytes);
  lru.put(3n, 'nan', Number.NaN);
  assert.equal(lru.cachedBytes, expectedUtf8Bytes);
});

// =============================================================================
// 4. Concurrent Coalescing, Error Recovery, Reset/Teardown & OOM/Timeout Guards
// =============================================================================

test('concurrent large-shader fetches coalesce across 206 continuations, recover from transient chunk failures, and reset({ keepPinned }) preserves pins & cancels waiters cleanly', async () => {
  const ONE_MIB = 1024 * 1024;
  const hPin = fnv1a64('coalesce-pinned-1mib');
  const hFail = fnv1a64('coalesce-fail-1mib');
  const hWait = fnv1a64('coalesce-wait-1mib');
  const wgslPin = makeComputeWgslOfByteSize('pin1m', ONE_MIB);
  const wgslFail = makeComputeWgslOfByteSize('fail1m', ONE_MIB);
  const wgslWait = makeComputeWgslOfByteSize('wait1m', ONE_MIB);

  const OFF_PIN = 0x1_0000_0000; // 4 GiB
  const OFF_FAIL = 0x1_1000_0000;
  const OFF_WAIT = 0x1_2000_0000;
  const TOTAL = 0x1_3000_0000;

  const toc = buildWgpkTocBuffer(
    [
      { hash: hPin, stage: SHADER_STAGE.COMPUTE, offset: OFF_PIN, length: ONE_MIB },
      { hash: hFail, stage: SHADER_STAGE.COMPUTE, offset: OFF_FAIL, length: ONE_MIB },
      { hash: hWait, stage: SHADER_STAGE.COMPUTE, offset: OFF_WAIT, length: ONE_MIB },
    ],
    { version: WGPK_VERSION_V2 }
  );

  let failChunkCalls = 0;
  let holdPinGate = null;
  let gatePin = false;
  let failPinHard = false;

  const server = createVirtualLargePackServer({
    url: '/packs/coalesce-recovery.wgsl.pack',
    indexBytes: toc,
    totalBytes: TOTAL,
    maxChunkBytes: 512 * 1024, // 2 x 512 KiB chunks per 1 MiB shader
    payloadsByOffset: new Map([
      [OFF_PIN, wgslPin],
      [OFF_FAIL, wgslFail],
      [OFF_WAIT, wgslWait],
    ]),
    beforeResponse: async ({ range }) => {
      if (gatePin && range && range.startsWith(`bytes=${OFF_PIN}-`)) {
        gatePin = false;
        await new Promise((resolve) => {
          holdPinGate = resolve;
        });
      }
      if (failPinHard && range && range.startsWith(`bytes=${OFF_PIN}-`)) {
        failPinHard = false;
        throw new TypeError('Failed to fetch');
      }
      if (range && range.startsWith(`bytes=${OFF_FAIL + 512 * 1024}-`)) {
        failChunkCalls += 1;
        if (failChunkCalls === 1) {
          // Transient 503 on 2nd continuation chunk -> retries cleanly!
          return {
            ok: false,
            status: 503,
            statusText: 'Service Unavailable',
            headers: new Headers(),
            async arrayBuffer() {
              return new ArrayBuffer(0);
            },
          };
        }
      }
      return null;
    },
  });

  const sleepCalls = [];
  const pack = await loadIndexFromUrl('/packs/coalesce-recovery.wgsl.pack', {
    fetch: server.fetch,
    maxConcurrentRangeFetches: 1,
    maxRangeFetchRetries: 2,
    rangeRetryDelayMs: 5,
    sleepFn: async (ms) => {
      sleepCalls.push(ms);
    },
  });

  // 1. Concurrent getWgslAsync + prefetchHashes burst on hPin coalesces onto 1 multi-chunk sequence
  gatePin = true;
  const p1 = pack.getWgslAsync(hPin);
  const p2 = pack.getWgslAsync(formatHashHex(hPin));
  const p3 = pack.prefetchHashes([hPin]);
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(typeof holdPinGate, 'function');
  assert.equal(pack.stats().inFlightCount, 1);
  assert.equal(pack.stats().inFlightCoalesced, 2);
  holdPinGate();

  const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
  assert.equal(r1, wgslPin);
  assert.equal(r2, wgslPin);
  assert.equal(r3.inFlight, 1);
  assert.equal(pack.stats().inFlightCount, 0);

  // 2. Transient 503 on the 2nd continuation chunk of hFail retries with backoff and succeeds!
  const gotFail = await pack.getWgslAsync(hFail);
  assert.equal(gotFail, wgslFail);
  assert.deepEqual(sleepCalls, [5]);
  assert.equal(pack.stats().rangeFetchRetries, 1);

  // 3. Hard failure (with retries=0) clears _inFlightFetches BEFORE .catch() runs so retry succeeds
  const noRetryPack = await loadIndexFromUrl('/packs/coalesce-recovery.wgsl.pack', {
    fetch: server.fetch,
    maxRangeFetchRetries: 0,
  });
  failPinHard = true;
  let inFlightInCatch = -1;
  const recoveredAfterHardFail = await noRetryPack.getWgslAsync(hPin).catch(async () => {
    inFlightInCatch = noRetryPack.stats().inFlightCount;
    return noRetryPack.getWgslAsync(hPin);
  });
  assert.equal(inFlightInCatch, 0);
  assert.equal(recoveredAfterHardFail, wgslPin);

  // 4. pack.reset({ keepPinned: true }) preserves pinned cache, rejects queued waiters, and
  //    prevents pre-reset in-flight fetches from repopulating cache or corrupting active slots!
  pack.pinHashes([hPin]);
  assert.equal(pack.hasCachedWgslText(hPin), true);
  assert.equal(pack.hasCachedWgslText(hFail), true);

  // Start a gated fetch on hWait (holds slot 1) + a second queued fetch on hFail after clearing unpinned
  pack.clearWgslCache({ keepPinned: true });
  assert.equal(pack.hasCachedWgslText(hPin), true, 'clearWgslCache({ keepPinned: true }) must keep pinned');
  assert.equal(pack.hasCachedWgslText(hFail), false);

  let releaseInFlightWait = null;
  server.state.beforeResponse = async ({ range }) => {
    if (range && range.startsWith(`bytes=${OFF_WAIT}-`)) {
      await new Promise((resolve) => {
        releaseInFlightWait = resolve;
      });
    }
    return null;
  };

  const pInFlight = pack.getWgslAsync(hWait);
  const pQueued = pack.getWgslAsync(hFail); // queued in _rangeFetchWaiters behind slot 1
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(typeof releaseInFlightWait, 'function');
  assert.equal(pack._activeRangeFetches, 1);
  assert.equal(pack._rangeFetchWaiters.length, 1);

  // Reset with keepPinned: true while pInFlight is active and pQueued is waiting!
  pack.reset({ keepPinned: true });

  // Queued waiter rejects immediately; pinned hPin stays resident!
  await assert.rejects(() => pQueued, (err) => err && (err.name === 'AbortError' || err.code === 'ABORT_ERR'));
  assert.equal(pack.hasCachedWgslText(hPin), true, 'reset({ keepPinned: true }) must preserve pinned cache');
  assert.equal(pack.isPinned(hPin), true);
  assert.equal(pack._activeRangeFetches, 0);
  assert.equal(pack._rangeFetchWaiters.length, 0);

  // Now start a new post-reset fetch AND release the orphaned pre-reset fetch:
  // pre-reset fetch must reject with AbortError, NOT populate cache, and NOT decrement post-reset slot count!
  server.state.beforeResponse = null;
  releaseInFlightWait();
  await assert.rejects(() => pInFlight, (err) => err && (err.name === 'AbortError' || err.code === 'ABORT_ERR'));
  assert.equal(pack.hasCachedWgslText(hWait), false, 'late-settling pre-reset fetch must not pollute cache');
  assert.equal(pack._activeRangeFetches, 0);

  // Post-reset fetch works cleanly
  assert.equal(await pack.getWgslAsync(hWait), wgslWait);
  assert.equal(pack._activeRangeFetches, 0);
});

test('OOM and timeout guards protect chunked 200 OK without Content-Length, unknown-totalSize (*) >256 MiB packs, WgslPackCache option forwarding, and TOC continuation timeouts', async () => {
  // 1. Chunked 200 OK without Content-Length cancels stream as soon as maxFullFallbackBytes is exceeded
  let streamCancelled = false;
  let chunksPulled = 0;
  const chunked200Fetch = async () => ({
    ok: true,
    status: 200,
    headers: new Headers(), // No Content-Length!
    body: {
      getReader() {
        return {
          async read() {
            chunksPulled += 1;
            return { done: false, value: new Uint8Array(32 * 1024) };
          },
          cancel() {
            streamCancelled = true;
            return Promise.resolve();
          },
          releaseLock() {},
        };
      },
    },
    async arrayBuffer() {
      throw new Error('must not call arrayBuffer() on chunked 200 OK');
    },
  });

  // Verify WgslPackCache forwards maxFullFallbackBytes cleanly!
  const cache = new WgslPackCache({
    fetch: chunked200Fetch,
    maxFullFallbackBytes: 64 * 1024,
  });
  await assert.rejects(
    () => cache.loadIndexFromUrl('/packs/chunked-2gib.wgsl.pack'),
    (err) => err && err.code === 'WGPK_FULL_FALLBACK_REJECTED'
  );
  assert.equal(streamCancelled, true);
  assert.equal(chunksPulled, 3, 'should abort on the 3rd 32 KiB chunk (> 64 KiB cap)');

  // 2. Unknown-totalSize (*) >256 MiB ranged pack still enforces requirePartialContent using TOC byteLength
  const hHigh = fnv1a64('star-total-oom-guard');
  const offHigh = 0x9000_0000; // 2.25 GiB (> 256 MiB default cap)
  const tocStar = buildWgpkTocBuffer(
    [{ hash: hHigh, stage: SHADER_STAGE.COMPUTE, offset: offHigh, length: 64 }],
    { version: WGPK_VERSION_V2 }
  );
  let fallbackBodyCanceled = false;
  const starServer = createVirtualLargePackServer({
    url: '/packs/star-2gib.wgsl.pack',
    indexBytes: tocStar,
    totalBytes: offHigh + 64,
    omitTotalInContentRange: true,
    payloadsByOffset: new Map(),
    beforeResponse: ({ range }) => {
      if (range && !range.startsWith('bytes=0-')) {
        // Proxy strips Range and returns 200 OK without Content-Length!
        return {
          ok: true,
          status: 200,
          headers: new Headers(),
          body: {
            cancel() {
              fallbackBodyCanceled = true;
              return Promise.resolve();
            },
          },
          async arrayBuffer() {
            throw new Error('must not buffer 2.25 GiB 200 OK');
          },
        };
      }
      return null;
    },
  });

  const starPack = await loadIndexFromUrl('/packs/star-2gib.wgsl.pack', {
    fetch: starServer.fetch,
    initialRangeBytes: tocStar.byteLength,
  });
  assert.equal(starPack.totalSize, null);
  assert.equal(starPack.byteLength, offHigh + 64);
  await assert.rejects(
    () => starPack.getWgslAsync(hHigh),
    (err) => err && err.code === 'WGPK_FULL_FALLBACK_REJECTED'
  );
  assert.equal(fallbackBodyCanceled, true);

  // 3. TOC continuation request honors caller's rangeFetchTimeoutMs
  const twoEntryBuf = buildWgslPackBuffer(
    [
      { hash: 1n, stage: 'vertex', wgsl: '@vertex fn v() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }' },
      { hash: 2n, stage: 'fragment', wgsl: '@fragment fn f() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }' },
    ],
    { version: WGPK_VERSION_V2 }
  );
  const twoEntryBytes = new Uint8Array(twoEntryBuf);
  let contCalls = 0;
  const slowContFetch = async (_url, init = {}) => {
    const range = readHeaderCI(init.headers, 'Range');
    if (range === 'bytes=0-15') {
      const slice = twoEntryBytes.slice(0, 16);
      return {
        ok: true,
        status: 206,
        headers: new Headers({
          'Content-Range': `bytes 0-15/${twoEntryBytes.byteLength}`,
          'Content-Length': '16',
        }),
        async arrayBuffer() {
          return slice.buffer;
        },
      };
    }
    contCalls += 1;
    // Hang forever on continuation until aborted by rangeFetchTimeoutMs!
    return new Promise((_resolve, reject) => {
      if (init.signal) {
        init.signal.addEventListener(
          'abort',
          () => {
            const e = new Error('aborted');
            e.name = 'AbortError';
            reject(e);
          },
          { once: true }
        );
      }
    });
  };

  await assert.rejects(
    () =>
      loadIndexFromUrl('/packs/slow-toc.wgsl.pack', {
        fetch: slowContFetch,
        initialRangeBytes: WGPK_HEADER_BYTES,
        rangeFetchTimeoutMs: 25,
        maxRangeFetchRetries: 0,
      }),
    (err) => err && err.code === 'WGPK_RANGE_FETCH_TIMEOUT'
  );
  assert.equal(contCalls, 1);

  // 4. loadFromUrl Range probe (when HEAD returns 405) honors caller's rangeFetchTimeoutMs
  let probeCalls = 0;
  const slowProbeFetch = async (_url, init = {}) => {
    if ((init.method || 'GET').toUpperCase() === 'HEAD') {
      return { ok: false, status: 405, statusText: 'Method Not Allowed', headers: new Headers() };
    }
    probeCalls += 1;
    return new Promise((_resolve, reject) => {
      if (init.signal) {
        init.signal.addEventListener(
          'abort',
          () => {
            const e = new Error('aborted');
            e.name = 'AbortError';
            reject(e);
          },
          { once: true }
        );
      }
    });
  };

  await assert.rejects(
    () =>
      loadFromUrl('/packs/slow-probe.wgsl.pack', {
        fetch: slowProbeFetch,
        streamThresholdBytes: 1024,
        rangeFetchTimeoutMs: 25,
        maxRangeFetchRetries: 0,
      }),
    (err) => err && err.code === 'WGPK_RANGE_FETCH_TIMEOUT'
  );
  assert.equal(probeCalls, 1);
});

// =============================================================================
// 5. Classic Web Worker VM (importScripts) & Isolated VM Dual Compatibility
// =============================================================================

test('classic Web Worker VM and isolated VM execute hardened 64-bit offsets, UTF-8 byte sizing, and bounded LRU cleanly', () => {
  // Classic Web Worker with importScripts
  const { ctx } = createWorkerVm({ withImportScripts: true });
  ctx.importScripts('./wgpk_binary_format.js', './wgpk_range_fetcher.js');

  const bin = ctx.PlayGta6WgpkBinaryFormat;
  const rf = ctx.PlayGta6WgpkRangeFetcher;
  assert.ok(bin && typeof bin.measureUtf8ByteLength === 'function');
  assert.ok(rf && typeof rf.fetchRangeSpanCompleteOnPack === 'function');

  const off6G = 0x1_8000_0000n;
  assert.equal(bin.normalizeSafeOffset(off6G), 0x1_8000_0000);
  assert.equal(bin.measureUtf8ByteLength('fn main() {}'), 12);
  assert.equal(bin.measureUtf8ByteLength('// 日本語 🚀'), 17);

  const spans = rf.coalesceEntryRanges([
    { offset: off6G + 2048n, length: 1024n },
    { offset: off6G, length: 1024n },
  ]);
  assert.equal(spans.length, 1);
  assert.equal(spans[0].start, 0x1_8000_0000);
  assert.equal(spans[0].end, 0x1_8000_0000 + 3072);

  // Bare isolated VM without importScripts or require (standalone fallbacks)
  const { ctx: bareCtx } = createWorkerVm({ withImportScripts: false });
  vm.runInContext(readFileSync(path.join(WORKERS_DIR, 'wgpk_range_fetcher.js'), 'utf8'), bareCtx, {
    filename: 'wgpk_range_fetcher.js',
  });
  const bareRf = bareCtx.PlayGta6WgpkRangeFetcher;
  const bareSpans = bareRf.coalesceEntryRanges([{ offset: 0x2_0000_0000n, length: 1048576n }]);
  assert.equal(bareSpans.length, 1);
  assert.equal(bareSpans[0].start, 0x2_0000_0000);
  assert.equal(bareSpans[0].rangeEnd, 0x2_0000_0000 + 1048576 - 1);

  const bareLru = new bareRf.WgpkHotLruCache({ maxCacheBytes: 20 });
  bareLru.put(1n, '// 日本語 🚀'); // 17 UTF-8 bytes
  assert.equal(bareLru.cachedBytes, 17);
  bareLru.put(2n, 'abcdef'); // 6 bytes -> evicts 1n
  assert.equal(bareLru.has(1n), false);
  assert.equal(bareLru.has(2n), true);
  assert.equal(bareLru.cachedBytes, 6);
});
