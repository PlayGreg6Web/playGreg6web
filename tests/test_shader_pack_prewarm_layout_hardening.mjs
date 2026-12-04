import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import {
  WgslPack,
  WgslPackCache,
  parseWgslPack,
  parseWgslPackIndex,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const WORKERS_DIR = path.join(REPO_ROOT, 'web', 'workers');

const wgpkFormat = require(path.join(WORKERS_DIR, 'wgpk_binary_format.js'));
const wgpkFetcher = require(path.join(WORKERS_DIR, 'wgpk_range_fetcher.js'));
const prewarmBridgeMod = require(path.join(WORKERS_DIR, 'prewarm_bridge.js'));
const psoPrewarmerMod = require(path.join(WORKERS_DIR, 'pso_prewarmer.js'));
const compileGateMod = require(path.join(WORKERS_DIR, 'compile_concurrency_gate.js'));
const bindGroupCacheMod = require(path.join(WORKERS_DIR, 'bind_group_cache.js'));
const diagSummaryMod = require(path.join(WORKERS_DIR, 'wgpu_diagnostics_summary.js'));

const encoder = new TextEncoder();

// WGPK v2 header: magic("WGPK", 4) + version(2, u32) + count(u32) + flags(0, u32) = 16 bytes
// WGPK v2 entry (24 bytes): hash(u64 LE) + stage(u8) + reserved(3B=0) + length(u32 LE) + offset(u64 LE)
function writeWgpkV2Header(out, count) {
  out[0] = 0x57; // 'W'
  out[1] = 0x47; // 'G'
  out[2] = 0x50; // 'P'
  out[3] = 0x4b; // 'K'
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  view.setUint32(4, wgpkFormat.WGPK_VERSION_V2, true);
  view.setUint32(8, count >>> 0, true);
  view.setUint32(12, 0, true);
  return view;
}

function writeWgpkV2Entry(view, index, hash, stage, offset, length) {
  const base = wgpkFormat.WGPK_HEADER_BYTES + index * wgpkFormat.WGPK_ENTRY_BYTES_V2;
  const h = BigInt.asUintN(64, hash);
  view.setUint32(base + 0, Number(h & 0xffffffffn), true);
  view.setUint32(base + 4, Number((h >> 32n) & 0xffffffffn), true);
  view.setUint8(base + 8, stage & 0xff);
  view.setUint8(base + 9, 0);
  view.setUint8(base + 10, 0);
  view.setUint8(base + 11, 0);
  view.setUint32(base + 12, length >>> 0, true);
  const off = BigInt(offset);
  view.setUint32(base + 16, Number(off & 0xffffffffn), true);
  view.setUint32(base + 20, Number((off >> 32n) & 0xffffffffn), true);
}

function buildInMemoryWgpkV2(entries) {
  const encoded = entries.map((e) => ({
    hash: BigInt.asUintN(64, e.hash),
    stage: e.stage || wgpkFormat.SHADER_STAGE.COMPUTE,
    bytes: encoder.encode(e.wgsl),
  }));
  const tocLen =
    wgpkFormat.WGPK_HEADER_BYTES + encoded.length * wgpkFormat.WGPK_ENTRY_BYTES_V2;
  let totalLen = tocLen;
  for (const item of encoded) {
    totalLen += item.bytes.byteLength;
  }
  const out = new Uint8Array(totalLen);
  const view = writeWgpkV2Header(out, encoded.length);
  let cursor = tocLen;
  for (let i = 0; i < encoded.length; i += 1) {
    const item = encoded[i];
    writeWgpkV2Entry(view, i, item.hash, item.stage, cursor, item.bytes.byteLength);
    out.set(item.bytes, cursor);
    cursor += item.bytes.byteLength;
  }
  return out;
}

function buildSyntheticWgpkV2Toc(entries) {
  const tocLen =
    wgpkFormat.WGPK_HEADER_BYTES + entries.length * wgpkFormat.WGPK_ENTRY_BYTES_V2;
  const out = new Uint8Array(tocLen);
  const view = writeWgpkV2Header(out, entries.length);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    writeWgpkV2Entry(
      view,
      i,
      e.hash,
      e.stage || wgpkFormat.SHADER_STAGE.COMPUTE,
      e.offset,
      e.length
    );
  }
  return out;
}

function createVirtualRangeFetch(tocBytes, segments, totalSize, options = {}) {
  const requests = [];
  const etag = options.etag || '"wgpk-v2-hardening-1"';
  const maxServerSlice = options.maxServerSlice || Infinity;
  const customHook = typeof options.onRequest === 'function' ? options.onRequest : null;

  const fetchImpl = async (url, init = {}) => {
    const signal = init && init.signal;
    if (signal && signal.aborted) {
      const err = new Error('aborted');
      err.name = 'AbortError';
      throw err;
    }
    const headers = (init && init.headers) || {};
    const rangeHeader = headers.Range || headers.range || '';
    const match = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader);
    assert.ok(match, `expected HTTP Range header, got "${rangeHeader}"`);
    const reqStart = Number(match[1]);
    const reqEnd = Number(match[2]);
    requests.push({ url, start: reqStart, end: reqEnd, length: reqEnd - reqStart + 1, signal });

    if (customHook) {
      const customResp = await customHook({ url, init, reqStart, reqEnd, requestIndex: requests.length - 1 });
      if (customResp) {
        return customResp;
      }
    }

    const clampedEnd = Math.min(reqEnd, totalSize - 1, reqStart + maxServerSlice - 1);
    const sliceLen = Math.max(0, clampedEnd - reqStart + 1);
    const out = new Uint8Array(sliceLen);

    if (reqStart < tocBytes.byteLength) {
      const copyEnd = Math.min(clampedEnd + 1, tocBytes.byteLength);
      out.set(tocBytes.subarray(reqStart, copyEnd), 0);
    }

    for (const seg of segments) {
      const segStart = seg.offset;
      const segEnd = seg.offset + seg.bytes.byteLength;
      const ovStart = Math.max(reqStart, segStart);
      const ovEnd = Math.min(clampedEnd + 1, segEnd);
      if (ovStart < ovEnd) {
        out.set(
          seg.bytes.subarray(ovStart - segStart, ovEnd - segStart),
          ovStart - reqStart
        );
      }
    }

    return {
      ok: true,
      status: 206,
      headers: {
        get(name) {
          const lower = String(name).toLowerCase();
          if (lower === 'content-range') {
            return `bytes ${reqStart}-${clampedEnd}/${totalSize}`;
          }
          if (lower === 'etag') {
            return etag;
          }
          if (lower === 'content-length') {
            return String(out.byteLength);
          }
          return null;
        },
      },
      async arrayBuffer() {
        return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
      },
    };
  };

  return { fetchImpl, requests };
}

function makeFakeDevice() {
  let resolveLost = null;
  const lost = new Promise((resolve) => {
    resolveLost = resolve;
  });
  let createdBindGroups = 0;
  let createdModules = 0;
  let createdRenderPipelines = 0;
  let createdComputePipelines = 0;
  const device = {
    lost,
    createBindGroup(desc) {
      createdBindGroups += 1;
      return { __bgId: createdBindGroups, label: desc && desc.label };
    },
    createShaderModule(desc) {
      createdModules += 1;
      return { __modId: createdModules, codeLength: desc && desc.code ? desc.code.length : 0 };
    },
    async createRenderPipelineAsync(desc) {
      createdRenderPipelines += 1;
      return { __rpId: createdRenderPipelines, desc };
    },
    async createComputePipelineAsync(desc) {
      createdComputePipelines += 1;
      return { __cpId: createdComputePipelines, desc };
    },
    createRenderPipeline(desc) {
      createdRenderPipelines += 1;
      return { __rpId: createdRenderPipelines, desc };
    },
    createComputePipeline(desc) {
      createdComputePipelines += 1;
      return { __cpId: createdComputePipelines, desc };
    },
    triggerLost(reason = 'destroyed', message = 'simulated device lost') {
      if (resolveLost) {
        const fn = resolveLost;
        resolveLost = null;
        fn({ reason, message });
      }
    },
    get counts() {
      return {
        bindGroups: createdBindGroups,
        modules: createdModules,
        renderPipelines: createdRenderPipelines,
        computePipelines: createdComputePipelines,
      };
    },
  };
  return device;
}

function makeFakePrewarmWasmModule(taskSpecs) {
  const memBuf = new ArrayBuffer(64 * 1024);
  const heapU8 = new Uint8Array(memBuf);
  const view = new DataView(memBuf);
  let nextAlloc = 256;
  const remaining = taskSpecs.slice();
  const completed = [];

  return {
    HEAPU8: heapU8,
    completed,
    _malloc(size) {
      const ptr = nextAlloc;
      nextAlloc = (nextAlloc + Number(size) + 15) & ~15;
      return ptr;
    },
    _free() {},
    _playgta6_prewarm_take(outPtr, maxTasks) {
      const ptr = Number(outPtr);
      const count = Math.min(Number(maxTasks), remaining.length);
      for (let i = 0; i < count; i += 1) {
        const task = remaining.shift();
        const base = ptr + i * prewarmBridgeMod.PREWARM_TASK_BYTES;
        view.setUint32(base + 0, task.id >>> 0, true);
        view.setUint32(base + 4, task.kind >>> 0, true);
        const k0 = BigInt.asUintN(64, task.key0 || 1n);
        const k1 = BigInt.asUintN(64, task.key1 || 0n);
        view.setUint32(base + 8, Number(k0 & 0xffffffffn), true);
        view.setUint32(base + 12, Number((k0 >> 32n) & 0xffffffffn), true);
        view.setUint32(base + 16, Number(k1 & 0xffffffffn), true);
        view.setUint32(base + 20, Number((k1 >> 32n) & 0xffffffffn), true);
        view.setUint32(base + 24, 0, true);
        view.setUint32(base + 28, 0, true);
      }
      return count;
    },
    _playgta6_prewarm_complete(id, ok, buildNs) {
      completed.push({ id: Number(id), ok: Boolean(ok), buildNs: Number(buildNs) });
      return 1;
    },
  };
}

// ============================================================================
// 1. Shader-Pack Loading Hardening (wgsl_pack_loader + wgpk_range_fetcher)
// ============================================================================

test('#2419/#663 WGPK v2 64-bit offsets across 3.17 GiB (>2 GiB) & 5.5 GiB (>4 GiB) stream byte-exact and reject safe-int overflow', async () => {
  const offset317GiB = Math.floor(3.17 * 1024 * 1024 * 1024); // ~3.403 GiB (live merged.wgsl.pack scale)
  const offset550GiB = Math.floor(5.5 * 1024 * 1024 * 1024); // > 4 GiB (u32 overflow boundary)
  const wgslA = '@compute @workgroup_size(64) fn cs_317gib() { /* 3.17 GiB shader */ }\n';
  const wgslB = '@fragment fn fs_550gib() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n';
  const bytesA = encoder.encode(wgslA);
  const bytesB = encoder.encode(wgslB);
  const hashA = 0x1122334455667788n;
  const hashB = 0x8877665544332211n;
  const totalSize = offset550GiB + bytesB.byteLength + 4096;

  const toc = buildSyntheticWgpkV2Toc([
    { hash: hashA, stage: wgpkFormat.SHADER_STAGE.COMPUTE, offset: offset317GiB, length: bytesA.byteLength },
    { hash: hashB, stage: wgpkFormat.SHADER_STAGE.FRAGMENT, offset: offset550GiB, length: bytesB.byteLength },
  ]);

  const { fetchImpl, requests } = createVirtualRangeFetch(
    toc,
    [
      { offset: offset317GiB, bytes: bytesA },
      { offset: offset550GiB, bytes: bytesB },
    ],
    totalSize
  );

  const pack = await WgslPack.loadIndexFromUrl('https://local.test/merged.wgsl.pack', {
    fetch: fetchImpl,
  });

  assert.equal(pack.version, 2);
  assert.equal(pack.size, 2);
  assert.equal(pack.totalSize, totalSize);

  const gotA = await pack.getWgslAsync(hashA);
  const gotB = await pack.getWgslAsync(hashB);
  assert.equal(gotA, wgslA);
  assert.equal(gotB, wgslB);

  // Confirm no 32-bit truncation happened in Range headers.
  assert.ok(
    requests.some((r) => r.start === offset317GiB && r.end === offset317GiB + bytesA.byteLength - 1),
    'expected exact 3.17 GiB range request'
  );
  assert.ok(
    requests.some((r) => r.start === offset550GiB && r.end === offset550GiB + bytesB.byteLength - 1),
    'expected exact 5.5 GiB range request'
  );

  // Safe-integer overflow (> Number.MAX_SAFE_INTEGER) must be rejected deterministically.
  const overflowToc = buildSyntheticWgpkV2Toc([
    { hash: 0xdeadbeefn, offset: BigInt(Number.MAX_SAFE_INTEGER) + 4096n, length: 64 },
  ]);
  assert.throws(
    () => parseWgslPackIndex(overflowToc, { totalSize: Number.MAX_SAFE_INTEGER }),
    /safe integer|MAX_SAFE_INTEGER|overflow/i
  );

  pack.destroy();
});

test('#2419/#663 >4 MiB un-collapsed 3D compute shader streams in bounded HTTP 206 Range chunks and guards infinite continuation loops', async () => {
  // Build a > 4 MiB valid WGSL compute shader (~5.25 MiB).
  const bodyLine = '  let v = fma(1.0, 2.0, 3.0);\n'; // 30 bytes
  const repeatCount = Math.ceil((5.25 * 1024 * 1024) / bodyLine.length);
  const bigWgsl = `@compute @workgroup_size(8, 8, 1)\nfn cs_big_3d() {\n${bodyLine.repeat(repeatCount)}}\n`;
  const bigBytes = encoder.encode(bigWgsl);
  assert.ok(bigBytes.byteLength > 5 * 1024 * 1024, 'synthetic compute shader must exceed 5 MiB');

  const shaderOffset = 1024 * 1024;
  const totalSize = shaderOffset + bigBytes.byteLength + 1024;
  const hashBig = 0xabcdef0123456789n;
  const toc = buildSyntheticWgpkV2Toc([
    { hash: hashBig, offset: shaderOffset, length: bigBytes.byteLength },
  ]);

  // 1) Default 4 MiB cap splits 5.25 MiB into 2 bounded requests (4 MiB + remainder).
  const v1 = createVirtualRangeFetch(toc, [{ offset: shaderOffset, bytes: bigBytes }], totalSize);
  const packDefault = await WgslPack.loadIndexFromUrl('https://local.test/big_default.pack', {
    fetch: v1.fetchImpl,
  });
  const gotDefault = await packDefault.getWgslAsync(hashBig);
  assert.equal(gotDefault.length, bigWgsl.length);
  assert.equal(gotDefault, bigWgsl);
  const shaderReqsDefault = v1.requests.filter((r) => r.start >= shaderOffset);
  assert.equal(shaderReqsDefault.length, 2, 'default 4 MiB bound should split 5.25 MiB shader into 2 requests');
  for (const r of shaderReqsDefault) {
    assert.ok(
      r.length <= wgpkFetcher.DEFAULT_MAX_RANGE_CHUNK_BYTES,
      `range request ${r.length} must not exceed DEFAULT_MAX_RANGE_CHUNK_BYTES`
    );
  }
  packDefault.destroy();

  // 2) Explicit 1.5 MiB cap splits 5.25 MiB into 4 bounded requests.
  const customCap = 1536 * 1024;
  const v2 = createVirtualRangeFetch(toc, [{ offset: shaderOffset, bytes: bigBytes }], totalSize);
  const packCustom = await WgslPack.loadIndexFromUrl('https://local.test/big_custom.pack', {
    fetch: v2.fetchImpl,
    maxRangeChunkBytes: customCap,
  });
  const gotCustom = await packCustom.getWgslAsync(hashBig);
  assert.equal(gotCustom, bigWgsl);
  const shaderReqsCustom = v2.requests.filter((r) => r.start >= shaderOffset);
  assert.equal(shaderReqsCustom.length, Math.ceil(bigBytes.byteLength / customCap));
  for (const r of shaderReqsCustom) {
    assert.ok(r.length <= customCap, `range request ${r.length} exceeded custom cap ${customCap}`);
  }
  packCustom.destroy();

  // 3) maxContinuationChunks safety guard stops broken servers returning tiny slices forever.
  const broken = createVirtualRangeFetch(
    toc,
    [{ offset: shaderOffset, bytes: bigBytes }],
    totalSize,
    { maxServerSlice: 16 }
  );
  const packBroken = await WgslPack.loadIndexFromUrl('https://local.test/broken.pack', {
    fetch: broken.fetchImpl,
    maxContinuationChunks: 4,
  });
  await assert.rejects(
    () => packBroken.getWgslAsync(hashBig),
    /exceeded maximum chunk count/i
  );
  packBroken.destroy();
});

test('#2419/#663 WgslPack.destroy() aborts in-flight fetch & retry timers cleanly without falling back to globalThis.fetch', async () => {
  const wgsl = '@vertex fn vs_cancel() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n';
  const bytes = encoder.encode(wgsl);
  const hash1 = 0x1001n;
  const hash2 = 0x1002n;
  const off1 = 4096;
  const off2 = 8192;
  const totalSize = 16384;
  const toc = buildSyntheticWgpkV2Toc([
    { hash: hash1, stage: wgpkFormat.SHADER_STAGE.VERTEX, offset: off1, length: bytes.byteLength },
    { hash: hash2, stage: wgpkFormat.SHADER_STAGE.VERTEX, offset: off2, length: bytes.byteLength },
  ]);

  let inFlightSignal = null;
  let resolveRequestStarted = null;
  const requestStarted = new Promise((r) => { resolveRequestStarted = r; });

  const base = createVirtualRangeFetch(
    toc,
    [
      { offset: off1, bytes },
      { offset: off2, bytes },
    ],
    totalSize,
    {
      onRequest({ reqStart, init }) {
        if (reqStart === off1) {
          inFlightSignal = init.signal;
          if (resolveRequestStarted) resolveRequestStarted();
          return new Promise((_resolve, reject) => {
            init.signal.addEventListener('abort', () => {
              const err = new Error('in-flight aborted');
              err.name = 'AbortError';
              reject(err);
            }, { once: true });
          });
        }
        return null;
      },
    }
  );

  const pack = await WgslPack.loadIndexFromUrl('https://local.test/cancel.pack', {
    fetch: base.fetchImpl,
  });

  const pendingFetch = pack.getWgslAsync(hash1);
  await requestStarted;
  assert.ok(inFlightSignal, 'expected lifecycle AbortSignal to be wired into fetchImpl');
  assert.equal(inFlightSignal.aborted, false);

  pack.destroy();
  assert.equal(inFlightSignal.aborted, true, 'destroy() must abort in-flight fetch AbortSignal');
  await assert.rejects(() => pendingFetch, (err) => err && err.name === 'AbortError');

  // Post-destroy calls must reject immediately with AbortError (never touching globalThis.fetch).
  await assert.rejects(
    () => pack.getWgslAsync(hash2),
    (err) => err && err.name === 'AbortError'
  );
  await assert.rejects(
    () => pack.prefetchHashes([hash2]),
    (err) => err && err.name === 'AbortError'
  );

  // Also test aborting during retry backoff sleep timer (503 -> long backoff -> destroy()).
  let backoffAttempts = 0;
  let backoffEntered = null;
  const backoffReady = new Promise((r) => { backoffEntered = r; });
  const retryFetch = createVirtualRangeFetch(
    toc,
    [{ offset: off1, bytes }],
    totalSize,
    {
      onRequest({ reqStart }) {
        if (reqStart === off1) {
          backoffAttempts += 1;
          if (backoffEntered) backoffEntered();
          return Promise.resolve({
            ok: false,
            status: 503,
            headers: { get: () => null },
            async arrayBuffer() { return new ArrayBuffer(0); },
          });
        }
        return null;
      },
    }
  );

  const packRetry = await WgslPack.loadIndexFromUrl('https://local.test/retry.pack', {
    fetch: retryFetch.fetchImpl,
    retryCount: 3,
    retryBaseDelayMs: 60_000, // 60s backoff would hang test if destroy() didn't cancel sleep timer!
  });

  const startMs = Date.now();
  const retryPromise = packRetry.getWgslAsync(hash1);
  await backoffReady;
  await new Promise((r) => setTimeout(r, 10));
  packRetry.destroy();
  await assert.rejects(() => retryPromise, (err) => err && err.name === 'AbortError');
  const elapsedMs = Date.now() - startMs;
  assert.equal(backoffAttempts, 1);
  assert.ok(elapsedMs < 2000, `destroy() must wake backoff timer immediately (took ${elapsedMs}ms)`);
});

test('#2419/#663 WgslPack hot-path zero-alloc lookup, bounded LRU eviction, and WgslPackCache.prewarm() device-lost halt', async () => {
  const entries = [];
  for (let i = 1; i <= 6; i += 1) {
    entries.push({
      hash: BigInt(0x2000 + i),
      wgsl: `@compute @workgroup_size(1) fn cs_${i}() { /* payload_${'x'.repeat(200)}_${i} */ }\n`,
    });
  }
  const packBytes = buildInMemoryWgpkV2(entries);
  const pack = parseWgslPack(packBytes, {
    maxCacheEntries: 3,
    maxCacheBytes: 1024,
  });

  const h1 = 0x2001n;
  const h1Hex = '0000000000002001';
  assert.equal(pack.has(h1), true);
  assert.ok(pack.getByHash(h1));

  // Verify hot shader-hash lookups perform zero JSON.stringify / Object.keys / Object.entries calls.
  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let forbiddenCalls = 0;
  JSON.stringify = (...args) => { forbiddenCalls += 1; return origStringify(...args); };
  Object.keys = (...args) => { forbiddenCalls += 1; return origKeys(...args); };
  Object.entries = (...args) => { forbiddenCalls += 1; return origEntries(...args); };
  try {
    for (let i = 0; i < 200; i += 1) {
      assert.equal(pack.has(h1), true);
      assert.equal(pack.has(h1Hex), true);
      assert.ok(pack.getByHash(h1));
      assert.ok(pack.getByHash(h1Hex));
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }
  assert.equal(forbiddenCalls, 0, 'hot shader-hash lookup must not call JSON.stringify / Object.keys / Object.entries');

  // Verify bounded LRU eviction on ranged pack WGSL cache (maxCacheEntries: 3).
  const rangedOffsets = [];
  const rangedSegs = [];
  let cursor = 4096;
  for (const e of entries) {
    const b = encoder.encode(e.wgsl);
    rangedOffsets.push({ hash: e.hash, offset: cursor, length: b.byteLength });
    rangedSegs.push({ offset: cursor, bytes: b });
    cursor += b.byteLength + 64;
  }
  const rangedToc = buildSyntheticWgpkV2Toc(rangedOffsets);
  const rangedNet = createVirtualRangeFetch(rangedToc, rangedSegs, cursor + 1024);
  const rangedPack = await WgslPack.loadIndexFromUrl('https://local.test/lru.pack', {
    fetch: rangedNet.fetchImpl,
    maxCacheEntries: 3,
    maxCacheBytes: 1024 * 1024,
  });
  for (const e of entries) {
    await rangedPack.getWgslAsync(e.hash);
  }
  const stats = rangedPack.getStats();
  assert.ok(stats.cachedWgslEntries <= 3, `expected cachedWgslEntries <= 3, got ${stats.cachedWgslEntries}`);
  assert.ok(stats.lruEvictions >= 3, `expected >= 3 LRU evictions, got ${stats.lruEvictions}`);
  rangedPack.destroy();

  // Verify WgslPackCache.prewarm() halts cleanly when onDeviceLost() triggers mid-loop.
  const cache = new WgslPackCache({ maxCompiledModules: 3 });
  cache.loadFromBuffer(packBytes, 'test-pack');
  const device = makeFakeDevice();
  let compiledCount = 0;
  const wrappedDevice = {
    ...device,
    createShaderModule(desc) {
      compiledCount += 1;
      if (compiledCount === 2) {
        cache.onDeviceLost();
      }
      return device.createShaderModule(desc);
    },
  };

  const prewarmResult = await cache.prewarm(
    wrappedDevice,
    entries.map((e) => e.hash),
    { yieldEvery: 1 }
  );
  assert.equal(compiledCount, 2, 'prewarm must halt immediately once onDeviceLost() bumps generation');
  assert.equal(prewarmResult.compiled, 1, 'shader created during device-lost transition must not be counted as committed');

  // Compiled module LRU must also stay bounded at maxCompiledModules (3).
  const device2 = makeFakeDevice();
  for (const e of entries) {
    cache.getOrCreateShaderModule(device2, e.hash);
  }
  const cacheStats = cache.getStats();
  assert.ok(cacheStats.cachedModules <= 3, `cachedModules ${cacheStats.cachedModules} must stay <= 3`);
  assert.ok(cacheStats.moduleLruEvictions >= 3, `expected >= 3 module LRU evictions, got ${cacheStats.moduleLruEvictions}`);
  cache.destroy();
});

// ============================================================================
// 2. Prewarm Scheduling Hardening (prewarm_bridge + pso_prewarmer + compile_concurrency_gate)
// ============================================================================

test('#2419/#663 attachPrewarmBridge yields behind render/present flags, stays Node 24/25 timer-safe, and cleans up on onDeviceLost/destroy', async () => {
  const device = makeFakeDevice();
  let compiled = 0;
  const proc = {
    device,
    _inRenderPass: true,
    _presentPending: false,
    _activePresent: false,
    _inFrame: false,
    _submitting: false,
    _compilingPipeline: false,
    shaderPack: {
      getShader(hash) {
        return {
          wgsl: `@compute @workgroup_size(1) fn main() { /* ${hash.toString(16)} */ }`,
          entryPoint: 'main',
        };
      },
    },
    pipelineCache: {
      async prewarmComputePipeline() {
        compiled += 1;
        return { ok: true };
      },
    },
  };

  const bridge = prewarmBridgeMod.attachPrewarmBridge(proc, {
    yieldRetryMs: 12,
  });

  // Start task while processor is in a render pass; clear flag after 30ms.
  // Because retryTimer is NOT .unref()ed, awaiting this promise will never be
  // cancelled by Node 24/25 event-loop termination even with no other handles.
  const clearTimer = setTimeout(() => {
    proc._inRenderPass = false;
  }, 30);

  const p1 = bridge.executeTask({
    id: 1,
    kind: prewarmBridgeMod.PREWARM_KIND_COMPUTE,
    key0: 0x1001n,
    key1: 0n,
  });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(compiled, 0, 'prewarm must not compile while _inRenderPass is true');
  const res1 = await p1;
  clearTimeout(clearTimer);
  assert.equal(compiled, 1);
  assert.equal(res1.ok, true);
  assert.ok(bridge.getStats().yieldCount >= 1, 'expected yieldCount >= 1');

  // Verify _presentPending also triggers yield, then onDeviceLost cancels cleanly without rejection.
  proc._presentPending = true;
  const p2 = bridge.executeTask({
    id: 2,
    kind: prewarmBridgeMod.PREWARM_KIND_COMPUTE,
    key0: 0x1002n,
    key1: 0n,
  });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(compiled, 1, 'prewarm must yield while _presentPending is true');
  bridge.onDeviceLost();
  const res2 = await p2;
  assert.equal(res2.ok, false);
  assert.equal(res2.error, 'prewarm device lost');
  assert.equal(bridge.getStats().queued, 0);

  // Verify destroy() leaves zero dangling timers or pending work.
  proc._activePresent = true;
  const p3 = bridge.executeTask({
    id: 3,
    kind: prewarmBridgeMod.PREWARM_KIND_COMPUTE,
    key0: 0x1003n,
    key1: 0n,
  });
  bridge.destroy();
  const res3 = await p3;
  assert.equal(res3.ok, false);
  assert.equal(res3.error, 'prewarm bridge destroyed');
});

test('#2419/#663 PrewarmBridge bounds concurrency (<= 4), handles Node 24/25-safe timeout, and resets on onDeviceLost()', async () => {
  const tasks = [];
  for (let i = 1; i <= 8; i += 1) {
    tasks.push({ id: i, kind: prewarmBridgeMod.PREWARM_KIND_COMPUTE, key0: BigInt(0x3000 + i), key1: 0n });
  }
  const wasmMod = makeFakePrewarmWasmModule(tasks);
  let peakInFlight = 0;

  const pb = new prewarmBridgeMod.PrewarmBridge({
    module: wasmMod,
    maxInFlight: 3,
    taskTimeoutMs: 40,
    buildTask: async (task) => {
      if (pb.inFlightCount > peakInFlight) peakInFlight = pb.inFlightCount;
      if (task.id === 2) {
        // Intentionally hang past taskTimeoutMs to verify ref'd timeout timer fires cleanly.
        await new Promise(() => {});
      }
      await new Promise((r) => setTimeout(r, 10));
      return { ok: true, buildNs: 1000 };
    },
  });

  // Pump until all 8 tasks settle (7 ok + 1 timed-out).
  for (let tick = 0; tick < 25 && wasmMod.completed.length < 8; tick += 1) {
    pb.pump();
    if (pb.inFlightCount > peakInFlight) peakInFlight = pb.inFlightCount;
    await new Promise((r) => setTimeout(r, 15));
  }

  assert.ok(peakInFlight <= 3, `peak concurrency ${peakInFlight} exceeded cap 3`);
  const diag = pb.getDiagnostics();
  assert.ok(diag.peakInFlight <= 3, `bridge peakInFlight ${diag.peakInFlight} exceeded cap 3`);
  const timedOut = wasmMod.completed.find((r) => r.id === 2);
  assert.ok(timedOut, 'expected timed-out task to report failure');
  assert.equal(timedOut.ok, false);
  const succeeded = wasmMod.completed.filter((r) => r.ok);
  assert.equal(succeeded.length, 7);
  assert.equal(diag.tasksTimedOut, 1);

  // onDeviceLost() must stop/clear cleanly without errors.
  pb.onDeviceLost();
  assert.equal(pb.inFlightCount, 0);
  pb.destroy();
});

test('#2419/#663 PsoPrewarmer yields on live render, bounds queue size, cancels on device.lost, and enforces terminal destroy()', async () => {
  const device = makeFakeDevice();
  let idle = false;
  let compilesStarted = 0;

  const prewarmer = new psoPrewarmerMod.PsoPrewarmer({
    device,
    maxConcurrency: 2,
    maxQueueSize: 1,
    isIdle: () => idle,
    yieldRetryMs: 10,
    compile: async (_kind, _descriptor, recipe) => {
      compilesStarted += 1;
      await new Promise((r) => setTimeout(r, 15));
      return { pipeline: recipe.key };
    },
  });

  const resolver = (recipe) => ({
    kind: 'compute',
    descriptor: { label: recipe.key },
  });

  // 1) Queue bound: with maxConcurrency=2 and maxQueueSize=1, 4 concurrent entries yield
  // 2 active + 1 queued = 3 compiled, and the 4th fails with prewarm_queue_full.
  const entries = [
    { kind: 'compute', csHash: '0x0000000000000001', computeEntry: 'cs_main', layoutKey: 'auto' },
    { kind: 'compute', csHash: '0x0000000000000002', computeEntry: 'cs_main', layoutKey: 'auto' },
    { kind: 'compute', csHash: '0x0000000000000003', computeEntry: 'cs_main', layoutKey: 'auto' },
    { kind: 'compute', csHash: '0x0000000000000004', computeEntry: 'cs_main', layoutKey: 'auto' },
  ];

  const releaseIdleTimer = setTimeout(() => { idle = true; }, 35);
  const pBatch = prewarmer.prewarm(entries, resolver);
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(compilesStarted, 0, 'PsoPrewarmer must yield while isIdle() is false');

  const summary = await pBatch;
  clearTimeout(releaseIdleTimer);
  assert.equal(summary.succeeded, 3);
  assert.equal(summary.failed, 1);
  assert.ok(
    summary.results.some((r) => r.status === 'failed' && r.error === 'prewarm_queue_full'),
    'expected 4th queued entry to fail with prewarm_queue_full'
  );

  // 2) Automatic device.lost subscription cancels yielded prewarm cleanly with zero leaked timers.
  idle = false;
  const lostBatch = prewarmer.prewarm(
    [{ kind: 'compute', csHash: '0x0000000000000011', computeEntry: 'cs_main', layoutKey: 'auto' }],
    resolver
  );
  await new Promise((r) => setTimeout(r, 15));
  device.triggerLost('destroyed', 'test device lost');
  const lostSummary = await lostBatch;
  assert.equal(lostSummary.cancelled, true);
  assert.equal(lostSummary.cancelledCount, 1);
  assert.equal(lostSummary.succeeded, 0);

  // 3) Terminal destroy() rejects post-destroy prewarm() with prewarmer_destroyed and blocks late loadFromStorage().
  let resolveStorage = null;
  const slowStorage = {
    async load() {
      return new Promise((r) => { resolveStorage = r; });
    },
    async save() {},
  };
  const prewarmer2 = new psoPrewarmerMod.PsoPrewarmer({
    device: makeFakeDevice(),
    storageAdapter: slowStorage,
  });
  const loadPromise = prewarmer2.loadFromStorage();
  prewarmer2.destroy();
  resolveStorage(JSON.stringify({ version: 1, entries: [entries[0]] }));
  const loadResult = await loadPromise;
  assert.equal(loadResult.ok, false, 'late loadFromStorage() must not repopulate destroyed prewarmer');
  assert.equal(loadResult.error, 'prewarmer_destroyed');
  assert.equal(loadResult.imported, 0);
  assert.equal(prewarmer2.getManifestSize(), 0);

  const afterDestroy = await prewarmer2.prewarm([entries[0]], resolver);
  assert.equal(afterDestroy.ok, false);
  assert.equal(afterDestroy.error, 'prewarmer_destroyed');
});

test('#2419/#663 CompileConcurrencyGate prioritizes live draws over prewarm, auto-resets on device.lost, and enforces terminal destroy()', async () => {
  const device = makeFakeDevice();
  const gate = new compileGateMod.CompileConcurrencyGate({ maxConcurrent: 1, device });

  let releaseFirst = null;
  const firstDone = gate.run('slot_0', () => new Promise((r) => { releaseFirst = r; }));
  const order = [];

  // Enqueue two speculative prewarm compiles, then one live draw (force: true).
  const pLow1 = gate.run('prewarm_1', async () => { order.push('prewarm_1'); return 1; }, { force: false });
  const pLow2 = gate.run('prewarm_2', async () => { order.push('prewarm_2'); return 2; }, { force: false });
  const pLive = gate.run('live_draw', async () => { order.push('live_draw'); return 99; }, { force: true });

  releaseFirst('slot_0_ok');
  await Promise.all([firstDone, pLow1, pLow2, pLive]);
  assert.equal(order[0], 'live_draw', 'live draw compile must jump ahead of queued prewarm compiles');

  // Verify automatic device.lost reset clears queued waiters cleanly.
  let releaseHold = null;
  const pHold = gate.run('hold', () => new Promise((r) => { releaseHold = r; }));
  const pQueued = gate.run('queued_before_lost', async () => 'should-not-run');
  device.triggerLost();
  const queuedRes = await pQueued;
  assert.equal(queuedRes, null, 'queued compile must resolve null on device.lost');
  releaseHold('done');
  await pHold;

  // Verify terminal destroy().
  gate.destroy();
  const afterDestroy = await gate.run('after_destroy', async () => 'nope');
  assert.equal(afterDestroy, null, 'post-destroy run() must resolve null cleanly');
});

// ============================================================================
// 3. Pipeline-Layout / Bind-Group Cache & layoutOverLimit Telemetry Hardening
// ============================================================================

test('#2419/#663 BindGroupCache enforces strict LRU bound, zero-alloc hot lookup, and automatic device.lost invalidation', async () => {
  const device = makeFakeDevice();
  const cache = new bindGroupCacheMod.BindGroupCache({
    device,
    maxEntries: 4,
  });

  const layout = { __layout: 1 };
  const buffers = Array.from({ length: 6 }, (_, i) => ({ __buf: i + 1 }));

  // Insert 6 distinct bind groups into a maxEntries=4 cache -> strict LRU eviction.
  const bgs = buffers.map((buf) =>
    cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buf, offset: 0, size: 256 } }])
  );
  assert.equal(cache.size, 4, 'BindGroupCache must strictly bound size to maxEntries');
  assert.equal(cache.getStats().evictions, 2);
  // Evicted oldest entry (buffers[0]) must miss on re-lookup while newest (buffers[5]) hits.
  const hitNewest = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buffers[5], offset: 0, size: 256 } }]);
  assert.equal(hitNewest, bgs[5]);
  assert.equal(cache.lastLookupHit, true);

  // Hot-path zero-alloc check: steady-state cache hits must NOT call JSON.stringify / Object.keys / Object.entries.
  const hotEntryList = [{ binding: 0, resource: { buffer: buffers[5], offset: 0, size: 256 } }];
  const origStringify = JSON.stringify;
  const origKeys = Object.keys;
  const origEntries = Object.entries;
  let forbiddenCalls = 0;
  JSON.stringify = (...args) => { forbiddenCalls += 1; return origStringify(...args); };
  Object.keys = (...args) => { forbiddenCalls += 1; return origKeys(...args); };
  Object.entries = (...args) => { forbiddenCalls += 1; return origEntries(...args); };
  try {
    for (let i = 0; i < 500; i += 1) {
      const hit = cache.getOrCreate(layout, hotEntryList);
      assert.equal(hit, bgs[5]);
      assert.equal(cache.lastLookupHit, true);
    }
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origKeys;
    Object.entries = origEntries;
  }
  assert.equal(forbiddenCalls, 0, 'BindGroupCache steady-state hit must not invoke JSON.stringify / Object.keys / Object.entries');

  // Re-lookup evicted entry must miss and recreate (proving strict LRU eviction).
  const recreatedOldest = cache.getOrCreate(layout, [{ binding: 0, resource: { buffer: buffers[0], offset: 0, size: 256 } }]);
  assert.equal(cache.lastLookupHit, false, 'evicted LRU entry must miss on subsequent lookup');
  assert.notEqual(recreatedOldest, bgs[0]);
  assert.equal(cache.size, 4);

  // Resource invalidation marks bind group immediately invalid.
  cache.invalidateResource(buffers[0]);
  assert.equal(cache.isBindGroupValid(recreatedOldest), false);

  // Automatic device.lost invalidation.
  device.triggerLost('destroyed', 'simulated gpu reset');
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(cache.size, 0, 'device.lost must clear BindGroupCache immediately');
  assert.equal(cache.isBindGroupValid(bgs[5]), false, 'bind groups from lost device must be marked invalid');

  cache.destroy();
  assert.equal(cache.size, 0);
});

test('#2419/#663 WgpuDiagnosticsTracker layoutOverLimit counts BGL & pipeline layouts accurately without cap double-counting and resets on onDeviceLost/destroy', () => {
  const tracker = new diagSummaryMod.WgpuDiagnosticsTracker();

  // Record direct pipeline-layout over-limit, BGL over-limit, and pipeline-level over-limit events.
  tracker.recordLayoutOverLimit({
    vsHash: '0x0000000000000101',
    fsHash: '0x0000000000000102',
    reason: 'maxDynamicUniformBuffersPerPipelineLayout',
    isPipelineLayout: true,
    pipelines: 1,
  });
  tracker.recordLayoutOverLimit({
    csHash: '0x0000000000000103',
    reason: 'maxSampledTexturesPerShaderStage',
    isBindGroupLayout: true,
  });
  tracker.recordLayoutOverLimit({
    csHash: '0x0000000000000104',
    reason: 'maxStorageBuffersPerShaderStage',
  });

  const direct = tracker.getLayoutOverLimitSummary();
  assert.equal(direct.overLimitPipelineLayouts, 1);
  assert.equal(direct.overLimitBindGroupLayouts, 1);
  assert.equal(direct.layoutOverLimitPipelines, 2);

  // Build a processor whose bindGroupLayouts exceeds the 1024 dedupe cap and
  // warnings exceeds the 256 dedupe cap; polling getLayoutOverLimitSummary()
  // repeatedly must NOT double-count entries beyond the cap.
  const bglMap = new Map();
  for (let i = 1; i <= 1100; i += 1) {
    bglMap.set(i, {
      overLimits: true,
      overLimitsReason: 'vertex stage needs 20 sampled textures (limit 16)',
    });
  }
  const remapWarnings = [];
  for (let i = 1; i <= 300; i += 1) {
    remapWarnings.push(
      `auto-layout remap (render:${i}) skipped: fragment stage needs ${17 + (i % 10)} sampled textures (limit 16)`
    );
  }
  const fakeProcessor = {
    extension: {
      bindGroupLayouts: bglMap,
      telemetry: {
        warnings: remapWarnings,
        overLimitBindGroupLayouts: 1100,
        overLimitPipelineLayouts: 5,
      },
    },
    pipelineCache: {
      getStats: () => ({
        overLimitBindGroupLayouts: 0,
        overLimitPipelineLayouts: 2,
      }),
    },
  };

  const poll1 = tracker.getLayoutOverLimitSummary({ processor: fakeProcessor });
  const poll2 = tracker.getLayoutOverLimitSummary({ processor: fakeProcessor });
  const poll3 = tracker.getLayoutOverLimitSummary({ processor: fakeProcessor });

  assert.equal(poll1.overLimitBindGroupLayouts, 1100);
  assert.equal(poll2.overLimitBindGroupLayouts, 1100, 'repeated polling past 1024 cap must not double-count BGLs');
  assert.equal(poll3.overLimitBindGroupLayouts, 1100);
  assert.equal(poll1.overLimitPipelineLayouts, 7);
  assert.equal(poll2.overLimitPipelineLayouts, 7);
  assert.ok(poll1.rows.length <= 64, 'layoutOverLimit rows must stay capped at 64');
  assert.equal(poll2.layoutOverLimitPipelines, poll1.layoutOverLimitPipelines, 'repeated polling must not inflate layoutOverLimitPipelines');
  assert.equal(poll3.layoutOverLimitPipelines, poll1.layoutOverLimitPipelines);

  // Verify onDeviceLost() and destroy() reset cleanly.
  tracker.onDeviceLost();
  const afterLost = tracker.getLayoutOverLimitSummary();
  assert.equal(afterLost.overLimitBindGroupLayouts, 0);
  assert.equal(afterLost.overLimitPipelineLayouts, 0);
  assert.equal(afterLost.layoutOverLimitPipelines, 0);
  assert.equal(afterLost.rows.length, 0);

  tracker.destroy();
  const afterDestroy = tracker.getLayoutOverLimitSummary();
  assert.equal(afterDestroy.rows.length, 0);
});

// ============================================================================
// 4. Classic Web Worker (importScripts + globalThis.PlayGta6*) + Node CJS Dual Compat
// ============================================================================

test('#2419/#663 All 7 hardened UMD modules load cleanly in classic Web Worker VM via importScripts (double-load safe, zero leakage)', () => {
  const modulesToCheck = [
    { file: 'wgpk_binary_format.js', globalName: 'PlayGta6WgpkBinaryFormat', cjs: wgpkFormat },
    { file: 'wgpk_range_fetcher.js', globalName: 'PlayGta6WgpkRangeFetcher', cjs: wgpkFetcher },
    { file: 'prewarm_bridge.js', globalName: 'PlayGta6PrewarmBridge', cjs: prewarmBridgeMod },
    { file: 'pso_prewarmer.js', globalName: 'PlayGta6PsoPrewarmer', cjs: psoPrewarmerMod },
    { file: 'compile_concurrency_gate.js', globalName: 'PlayGta6CompileConcurrencyGate', cjs: compileGateMod },
    { file: 'bind_group_cache.js', globalName: 'PlayGta6BindGroupCache', cjs: bindGroupCacheMod },
    { file: 'wgpu_diagnostics_summary.js', globalName: 'PlayGta6WgpuDiagnosticsSummary', cjs: diagSummaryMod },
  ];

  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    AbortController,
    AbortSignal,
    TextDecoder,
    TextEncoder,
    URL,
    performance,
    Date,
    Math,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Uint8Array,
    Int32Array,
    Uint32Array,
    Float64Array,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    BigInt,
    Error,
    TypeError,
    RangeError,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;

  const ctx = vm.createContext(sandbox);
  sandbox.importScripts = (...scripts) => {
    for (const rel of scripts) {
      const base = path.basename(String(rel));
      const full = path.join(WORKERS_DIR, base);
      const src = fs.readFileSync(full, 'utf8');
      vm.runInContext(src, ctx, { filename: full });
    }
  };

  const baselineKeys = new Set(Object.keys(sandbox));
  const expectedGlobals = new Set(modulesToCheck.map((m) => m.globalName));
  // wgpk_range_fetcher.js importScripts its siblings wgpk_fetch_stats.js and wgpk_demand_coalescer.js,
  // which register their own namespaces.
  expectedGlobals.add('PlayGta6WgpkFetchStats');
  expectedGlobals.add('PlayGta6WgpkDemandCoalescer');

  for (const mod of modulesToCheck) {
    sandbox.importScripts(mod.file);
    const exported = sandbox[mod.globalName];
    assert.ok(exported && typeof exported === 'object', `expected globalThis.${mod.globalName} after importScripts(${mod.file})`);

    // Every Node CommonJS export key must exist on the classic Web Worker global.
    for (const key of Object.keys(mod.cjs)) {
      assert.ok(
        key in exported,
        `classic Web Worker globalThis.${mod.globalName} missing CJS export "${key}"`
      );
    }
  }

  // Double-load idempotency: loading every script a second time must not throw or break exports.
  for (const mod of modulesToCheck) {
    sandbox.importScripts(mod.file);
    const second = sandbox[mod.globalName];
    assert.ok(second && typeof second === 'object');
    for (const key of Object.keys(mod.cjs)) {
      assert.ok(key in second, `after double importScripts, ${mod.globalName} missing "${key}"`);
    }
  }

  // Verify zero unexpected global leakage beyond the expected PlayGta6* namespace objects.
  for (const key of Object.keys(sandbox)) {
    if (!baselineKeys.has(key) && !expectedGlobals.has(key)) {
      assert.fail(`unexpected global leaked in classic Web Worker sandbox: "${key}"`);
    }
  }
});
