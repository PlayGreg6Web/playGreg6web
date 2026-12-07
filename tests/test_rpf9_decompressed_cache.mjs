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

const cacheMod = require('../web/workers/rpf9_decompressed_cache.js');
const rpfMod = require('../web/workers/rpf9_vfs.js');

const {
  DEFAULT_MAX_BYTES,
  DEFAULT_MAX_ENTRIES,
  Rpf9DecompressedCache,
  createDecompressedCache,
} = cacheMod;

const {
  RpfArchiveVfs,
  RpfVfsMountTable,
  buildSyntheticRpf9Buffer,
  RPF_ENCRYPTION_AES,
} = rpfMod;

function makePatternBytes(length, seed = 19) {
  const out = new Uint8Array(length);
  for (let i = 0; i < length; i += 1) {
    out[i] = (Math.imul(i, 73) + seed) & 0xff;
  }
  return out;
}

function createTrackingRangeReader(buffer) {
  const reads = [];
  async function readRange(offset, length) {
    reads.push({ offset, length });
    if (offset >= buffer.byteLength || length <= 0) {
      return new Uint8Array(0);
    }
    const end = Math.min(buffer.byteLength, offset + length);
    return buffer.slice(offset, end);
  }
  return { reads, readRange };
}

test('UMD + CommonJS loading and classic Web Worker graceful fallback', async () => {
  // 1. CommonJS exports surface.
  assert.equal(typeof Rpf9DecompressedCache, 'function');
  assert.equal(typeof createDecompressedCache, 'function');
  assert.equal(DEFAULT_MAX_BYTES, 16 * 1024 * 1024);
  assert.equal(DEFAULT_MAX_ENTRIES, 64);
  assert.equal(globalThis.PlayGta6Rpf9DecompressedCache, cacheMod);

  const cacheSrc = fs.readFileSync(
    path.join(repoRoot, 'web', 'workers', 'rpf9_decompressed_cache.js'),
    'utf8'
  );
  const vfsSrc = fs.readFileSync(
    path.join(repoRoot, 'web', 'workers', 'rpf9_vfs.js'),
    'utf8'
  );

  // 2. Classic Web Worker with preloaded rpf9_decompressed_cache.js + rpf9_vfs.js.
  const workerCtx = {
    TextDecoder,
    TextEncoder,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    DataView,
    ArrayBuffer,
    BigInt,
    Map,
    Set,
    Promise,
  };
  workerCtx.self = workerCtx;
  workerCtx.globalThis = workerCtx;
  vm.runInNewContext(cacheSrc, workerCtx, { filename: 'rpf9_decompressed_cache.js' });
  vm.runInNewContext(vfsSrc, workerCtx, { filename: 'rpf9_vfs.js' });

  assert.ok(workerCtx.PlayGta6Rpf9DecompressedCache);
  assert.equal(typeof workerCtx.PlayGta6Rpf9DecompressedCache.Rpf9DecompressedCache, 'function');
  assert.ok(workerCtx.PlayGta6Rpf9Vfs);

  const payload = makePatternBytes(8192, 7);
  const stored = makePatternBytes(256, 3);
  const archive = workerCtx.PlayGta6Rpf9Vfs.buildSyntheticRpf9Buffer([
    {
      path: 'data/chunked.bin',
      data: stored,
      isCompressed: true,
      uncompressedSize: payload.byteLength,
      compressedSize: stored.byteLength,
    },
  ]);
  let decompCalls = 0;
  const workerVfs = await workerCtx.PlayGta6Rpf9Vfs.RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressEntry: () => {
        decompCalls += 1;
        return payload.slice();
      },
    }
  );
  const c0 = await workerVfs.readFileRange('data/chunked.bin', 0, 4096);
  const c1 = await workerVfs.readFileRange('data/chunked.bin', 4096, 4096);
  assert.equal(decompCalls, 1);
  assert.deepEqual(c0, payload.subarray(0, 4096));
  assert.deepEqual(c1, payload.subarray(4096, 8192));
  assert.equal(workerVfs.getStats().compressedCacheMisses, 1);
  assert.equal(workerVfs.getStats().compressedCacheHits, 1);
  assert.equal(workerVfs.getStats().compressedCacheBytes, 8192);

  // 3. Classic Web Worker with ONLY rpf9_vfs.js (no preloaded cache, no importScripts, no require)
  //    must degrade gracefully with zero crash.
  const standaloneCtx = {
    TextDecoder,
    TextEncoder,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    DataView,
    ArrayBuffer,
    BigInt,
    Map,
    Set,
    Promise,
  };
  standaloneCtx.self = standaloneCtx;
  standaloneCtx.globalThis = standaloneCtx;
  vm.runInNewContext(vfsSrc, standaloneCtx, { filename: 'rpf9_vfs.js' });

  let standaloneDecompCalls = 0;
  let lastReturned = null;
  const standaloneVfs = await standaloneCtx.PlayGta6Rpf9Vfs.RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressEntry: () => {
        standaloneDecompCalls += 1;
        lastReturned = payload.slice();
        return lastReturned;
      },
    }
  );
  const full = await standaloneVfs.readFile('data/chunked.bin');
  assert.equal(standaloneDecompCalls, 1);
  assert.equal(full, lastReturned);
  assert.equal(standaloneVfs.getStats().compressedCacheBytes, 0);
  assert.equal(standaloneVfs.getStats().compressedCacheHits, 0);
  assert.equal(standaloneVfs.getStats().compressedCacheMisses, 0);

  // 4. Classic Web Worker with importScripts auto-loads sibling rpf9_decompressed_cache.js.
  const importedScripts = [];
  const autoImportCtx = {
    TextDecoder,
    TextEncoder,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    DataView,
    ArrayBuffer,
    BigInt,
    Map,
    Set,
    Promise,
    importScripts(url) {
      importedScripts.push(url);
      if (url === './rpf9_decompressed_cache.js') {
        vm.runInNewContext(cacheSrc, autoImportCtx, { filename: 'rpf9_decompressed_cache.js' });
      }
    },
  };
  autoImportCtx.self = autoImportCtx;
  autoImportCtx.globalThis = autoImportCtx;
  vm.runInNewContext(vfsSrc, autoImportCtx, { filename: 'rpf9_vfs.js' });

  let autoDecompCalls = 0;
  const autoVfs = await autoImportCtx.PlayGta6Rpf9Vfs.RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressEntry: () => {
        autoDecompCalls += 1;
        return payload.slice();
      },
    }
  );
  await autoVfs.readFileRange('data/chunked.bin', 0, 2048);
  await autoVfs.readFileRange('data/chunked.bin', 2048, 2048);
  assert.deepEqual(importedScripts, ['./rpf9_decompressed_cache.js']);
  assert.equal(autoDecompCalls, 1);
  assert.equal(autoVfs.getStats().compressedCacheHits, 1);
});

test('Sequential chunked reads (4x 4 KiB) of compressed RPF9 entry invoke range read, decrypt, and decompress only once', async () => {
  const chunkSize = 4096;
  const totalSize = chunkSize * 4; // 16 KiB uncompressed
  const uncompressed = makePatternBytes(totalSize, 41);
  const storedCompressed = makePatternBytes(1024, 99);

  // XOR-encrypt file payload so we also verify decryptBlock is skipped on cache hits.
  const xorKey = 0x5a;
  const xorTransform = (bytes) => {
    const out = bytes.slice();
    for (let i = 0; i < out.byteLength; i += 1) out[i] ^= xorKey;
    return out;
  };

  const archive = buildSyntheticRpf9Buffer(
    [
      {
        path: 'common/data/streamed_cfg.bin',
        data: storedCompressed,
        isCompressed: true,
        isEncrypted: true,
        uncompressedSize: totalSize,
        compressedSize: storedCompressed.byteLength,
      },
    ],
    {
      encryptionTag: RPF_ENCRYPTION_AES,
      encryptBlock: (bytes) => xorTransform(bytes),
    }
  );

  const tracker = createTrackingRangeReader(archive);
  let decryptFileCalls = 0;
  let decompressCalls = 0;

  const vfs = await RpfArchiveVfs.open(tracker.readRange, archive.byteLength, {
    decryptBlock: (bytes, ctx) => {
      if (ctx.region === 'file') decryptFileCalls += 1;
      return xorTransform(bytes);
    },
    decompressEntry: (compressedBytes) => {
      decompressCalls += 1;
      assert.deepEqual(compressedBytes, storedCompressed);
      return uncompressed.slice();
    },
  });

  const readsAfterOpen = tracker.reads.length;
  const reassembled = new Uint8Array(totalSize);
  for (let i = 0; i < 4; i += 1) {
    const chunk = await vfs.readFileRange('common/data/streamed_cfg.bin', i * chunkSize, chunkSize);
    assert.equal(chunk.byteLength, chunkSize);
    reassembled.set(chunk, i * chunkSize);
  }

  assert.deepEqual(reassembled, uncompressed);
  assert.equal(tracker.reads.length - readsAfterOpen, 1, 'underlying _readRange must run only once');
  assert.equal(decryptFileCalls, 1, 'decryptBlock(file) must run only once');
  assert.equal(decompressCalls, 1, 'decompressEntry must run only once');

  const stats = vfs.getStats();
  assert.equal(stats.compressedEntriesRead, 4);
  assert.equal(stats.compressedCacheMisses, 1);
  assert.equal(stats.compressedCacheHits, 3);
  assert.equal(stats.compressedCacheBytes, totalSize);
  assert.equal(stats.bytesRead, totalSize);
});

test('Rpf9DecompressedCache enforces byte-budget LRU eviction, MRU promotion, and entry-count cap', () => {
  const cache = new Rpf9DecompressedCache({
    maxBytes: 1000,
    maxEntries: 8,
    maxSingleEntryBytes: 500,
  });

  const a = makePatternBytes(400, 1);
  const b = makePatternBytes(400, 2);
  const c = makePatternBytes(400, 3);
  const d = makePatternBytes(400, 4);

  assert.equal(cache.set('a', a), true);
  assert.equal(cache.set('b', b), true);
  assert.equal(cache.currentBytes, 800);
  assert.equal(cache.entryCount, 2);

  // Touch 'a' so 'a' is promoted to MRU and 'b' becomes LRU.
  assert.equal(cache.get('a'), a);
  assert.equal(cache.hits, 1);
  assert.equal(cache.misses, 0);

  // Inserting 'c' (400 B) exceeds 1000 B -> must evict LRU 'b', keeping 'a' and 'c'.
  assert.equal(cache.set('c', c), true);
  assert.equal(cache.currentBytes, 800);
  assert.equal(cache.entryCount, 2);
  assert.equal(cache.evictions, 1);
  assert.equal(cache.has('b'), false);
  assert.equal(cache.has('a'), true);
  assert.equal(cache.has('c'), true);

  // Miss on evicted 'b'.
  assert.equal(cache.get('b'), null);
  assert.equal(cache.misses, 1);

  // Touch 'c' (already MRU fast path), then insert 'd' -> evicts 'a'.
  assert.equal(cache.get('c'), c);
  assert.equal(cache.set('d', d), true);
  assert.equal(cache.has('a'), false);
  assert.equal(cache.has('c'), true);
  assert.equal(cache.has('d'), true);
  assert.equal(cache.currentBytes, 800);
  assert.equal(cache.evictions, 2);

  // Replacing an existing key updates byte accounting accurately without leaking bytes.
  const cSmall = makePatternBytes(200, 33);
  assert.equal(cache.set('c', cSmall), true);
  assert.equal(cache.currentBytes, 600);
  assert.equal(cache.entryCount, 2);

  // Entry larger than maxSingleEntryBytes (500) or empty (0) is rejected cleanly.
  assert.equal(cache.set('tooBig', makePatternBytes(501, 9)), false);
  assert.equal(cache.set('empty', new Uint8Array(0)), false);
  assert.equal(cache.set('nullish', null), false);
  assert.equal(cache.currentBytes, 600);

  // Verify getStats() shape and strict numeric values.
  const stats = cache.getStats();
  assert.deepEqual(stats, {
    hits: 2,
    misses: 1,
    evictions: 2,
    bytes: 600,
    entries: 2,
    maxBytes: 1000,
  });

  // Entry-count cap test (maxEntries = 2 even though byte budget has room).
  const countLimited = new Rpf9DecompressedCache({
    maxBytes: 1024 * 1024,
    maxEntries: 2,
  });
  assert.equal(countLimited.set('k1', makePatternBytes(16, 1)), true);
  assert.equal(countLimited.set('k2', makePatternBytes(16, 2)), true);
  assert.equal(countLimited.set('k3', makePatternBytes(16, 3)), true);
  assert.equal(countLimited.entryCount, 2);
  assert.equal(countLimited.currentBytes, 32);
  assert.equal(countLimited.has('k1'), false);
  assert.equal(countLimited.evictions, 1);

  // Non-tight subarray view is copied to detach from huge parent ArrayBuffer.
  const hugeParent = new Uint8Array(10000);
  hugeParent.fill(0xab, 100, 164);
  const sub = hugeParent.subarray(100, 164);
  assert.equal(countLimited.set('sub', sub), true);
  const storedSub = countLimited.get('sub');
  assert.equal(storedSub.byteLength, 64);
  assert.equal(storedSub.byteOffset, 0);
  assert.equal(storedSub.buffer.byteLength, 64);
  assert.notEqual(storedSub.buffer, hugeParent.buffer);

  // clear() resets entries and currentBytes cleanly.
  cache.clear();
  assert.equal(cache.entryCount, 0);
  assert.equal(cache.currentBytes, 0);
  assert.equal(cache.getStats().bytes, 0);
  assert.equal(cache.getStats().entries, 0);
});

test('Caller mutating returned Uint8Array never corrupts cached decompressed data', async () => {
  const original = makePatternBytes(4096, 77);
  const stored = makePatternBytes(512, 12);
  const archive = buildSyntheticRpf9Buffer([
    {
      path: 'textures/palette.bin',
      data: stored,
      isCompressed: true,
      uncompressedSize: original.byteLength,
      compressedSize: stored.byteLength,
    },
  ]);

  let decompCalls = 0;
  const vfs = await RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressEntry: () => {
        decompCalls += 1;
        return original.slice();
      },
    }
  );

  // 1. Mutate buffer returned from the initial miss read.
  const firstRead = await vfs.readFile('textures/palette.bin');
  assert.deepEqual(firstRead, original);
  firstRead.fill(0xff);

  // 2. Subsequent hit read must still return uncorrupted original bytes.
  const secondRead = await vfs.readFile('textures/palette.bin');
  assert.equal(decompCalls, 1);
  assert.deepEqual(secondRead, original);

  // 3. Mutate buffer returned from the hit read and re-read a sub-range.
  secondRead.fill(0x00);
  const thirdSlice = await vfs.readFileRange('textures/palette.bin', 1024, 512);
  assert.equal(decompCalls, 1);
  assert.deepEqual(thirdSlice, original.subarray(1024, 1536));
  assert.equal(vfs.getStats().compressedCacheMisses, 1);
  assert.equal(vfs.getStats().compressedCacheHits, 2);
});

test('Oversized entry bypasses cache and returns tight Uint8Array with zero redundant slice copy', async () => {
  const largeSize = 2048; // > default maxSingleEntryBytes (512) when maxBytes = 1024
  const largePayload = makePatternBytes(largeSize, 13);
  const stored = makePatternBytes(256, 5);
  const archive = buildSyntheticRpf9Buffer([
    {
      path: 'levels/big_chunk.bin',
      data: stored,
      isCompressed: true,
      uncompressedSize: largeSize,
      compressedSize: stored.byteLength,
    },
  ]);

  let decompCalls = 0;
  let lastTightOutput = null;
  const vfs = await RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressedCacheMaxBytes: 1024, // maxSingleEntryBytes = 512
      decompressEntry: () => {
        decompCalls += 1;
        lastTightOutput = largePayload.slice();
        return lastTightOutput;
      },
    }
  );

  // 1. Full-entry read on oversized entry: NOT cached AND zero redundant .slice() copy!
  const fullOut = await vfs.readFile('levels/big_chunk.bin');
  assert.equal(decompCalls, 1);
  assert.equal(fullOut, lastTightOutput, 'must return tight decompressed Uint8Array directly');
  assert.equal(fullOut.buffer, lastTightOutput.buffer, 'must not allocate a duplicate ArrayBuffer');
  assert.equal(vfs.getStats().compressedCacheBytes, 0);
  assert.equal(vfs.getStats().compressedCacheMisses, 1);
  assert.equal(vfs.getStats().compressedCacheHits, 0);

  // 2. Partial read on oversized entry still returns exact slice.
  const partialOut = await vfs.readFileRange('levels/big_chunk.bin', 256, 512);
  assert.equal(decompCalls, 2);
  assert.notEqual(partialOut, lastTightOutput);
  assert.deepEqual(partialOut, largePayload.subarray(256, 768));

  // 3. Full read when decompressEntry returns a non-tight subarray over a larger buffer MUST slice.
  const oversizedParent = new Uint8Array(largeSize + 128);
  oversizedParent.set(largePayload, 64);
  const nonTightVfs = await RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressedCacheMaxBytes: 1024,
      decompressEntry: () => oversizedParent.subarray(64, 64 + largeSize),
    }
  );
  const tightCopy = await nonTightVfs.readFile('levels/big_chunk.bin');
  assert.equal(tightCopy.byteOffset, 0);
  assert.equal(tightCopy.byteLength, largeSize);
  assert.equal(tightCopy.buffer.byteLength, largeSize);
  assert.notEqual(tightCopy.buffer, oversizedParent.buffer);
  assert.deepEqual(tightCopy, largePayload);
});

test('decompressedCacheMaxBytes: 0 disables caching and archive close/destroy + mount unmount/reload clear cache bytes to 0', async () => {
  const payloadA = makePatternBytes(2048, 21);
  const payloadB = makePatternBytes(2048, 22);
  const storedA = makePatternBytes(128, 31);
  const storedB = makePatternBytes(128, 32);

  const archive = buildSyntheticRpf9Buffer([
    {
      path: 'scripts/a.ysc',
      data: storedA,
      isCompressed: true,
      uncompressedSize: payloadA.byteLength,
      compressedSize: storedA.byteLength,
    },
    {
      path: 'scripts/b.ysc',
      data: storedB,
      isCompressed: true,
      uncompressedSize: payloadB.byteLength,
      compressedSize: storedB.byteLength,
    },
  ]);

  // 1. Disabled cache (decompressedCacheMaxBytes: 0).
  let disabledDecompCalls = 0;
  let lastDisabledOut = null;
  const disabledVfs = await RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressedCacheMaxBytes: 0,
      decompressEntry: (_bytes, entry) => {
        disabledDecompCalls += 1;
        lastDisabledOut = entry.name === 'a.ysc' ? payloadA.slice() : payloadB.slice();
        return lastDisabledOut;
      },
    }
  );
  const d1 = await disabledVfs.readFile('scripts/a.ysc');
  assert.equal(d1, lastDisabledOut, 'disabled cache full read avoids redundant slice copy');
  const d2 = await disabledVfs.readFileRange('scripts/a.ysc', 0, 512);
  assert.deepEqual(d2, payloadA.subarray(0, 512));
  assert.equal(disabledDecompCalls, 2);
  assert.equal(disabledVfs.getStats().compressedCacheHits, 0);
  assert.equal(disabledVfs.getStats().compressedCacheMisses, 0);
  assert.equal(disabledVfs.getStats().compressedCacheBytes, 0);

  // 2. Archive close() / destroy() / reset() clear cached bytes to 0.
  const closeVfs = await RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressEntry: (_bytes, entry) =>
        entry.name === 'a.ysc' ? payloadA.slice() : payloadB.slice(),
    }
  );
  await closeVfs.readFileRange('scripts/a.ysc', 0, 512);
  assert.equal(closeVfs.getStats().compressedCacheBytes, 2048);
  closeVfs.close();
  assert.equal(closeVfs.getStats().compressedCacheBytes, 0);
  assert.equal(closeVfs.getStats().compressedCacheHits, 0);
  assert.equal(closeVfs.getStats().compressedCacheMisses, 0);

  // 3. RpfVfsMountTable unmount() and reload() clear mounted archive decompressed caches.
  const mountVfs1 = await RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressEntry: (_bytes, entry) =>
        entry.name === 'a.ysc' ? payloadA.slice() : payloadB.slice(),
    }
  );
  const mountVfs2 = await RpfArchiveVfs.open(
    createTrackingRangeReader(archive).readRange,
    archive.byteLength,
    {
      decompressEntry: (_bytes, entry) =>
        entry.name === 'a.ysc' ? payloadA.slice() : payloadB.slice(),
    }
  );

  const table = new RpfVfsMountTable();
  const m1 = table.mount('x64/base', mountVfs1);
  const m2 = table.mount('x64/patch', mountVfs2);

  await table.readFileRange('x64/base/scripts/a.ysc', 0, 1024);
  await table.readFileRange('x64/base/scripts/a.ysc', 1024, 1024);
  assert.equal(mountVfs1.getStats().compressedCacheBytes, 2048);
  assert.equal(mountVfs1.getStats().compressedCacheHits, 1);

  await table.readFileRange('x64/patch/scripts/b.ysc', 0, 1024);
  assert.equal(mountVfs2.getStats().compressedCacheBytes, 2048);

  // reload() clears target mount's decompressed cache.
  assert.equal(table.reload(m2.id), true);
  assert.equal(mountVfs2.getStats().compressedCacheBytes, 0);
  assert.equal(mountVfs1.getStats().compressedCacheBytes, 2048);

  // unmount() clears unmounted archive's decompressed cache to 0.
  assert.equal(table.unmount(m1.id), true);
  assert.equal(mountVfs1.getStats().compressedCacheBytes, 0);

  // table.destroy() clears any remaining mounted archive decompressed cache to 0.
  await table.readFileRange('x64/patch/scripts/b.ysc', 0, 1024);
  assert.equal(mountVfs2.getStats().compressedCacheBytes, 2048);
  table.destroy();
  assert.equal(mountVfs2.getStats().compressedCacheBytes, 0);
});
