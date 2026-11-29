import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const mailboxMod = require('../web/workers/httpfs_mailbox.js');
const rangeCacheMod = require('../web/workers/range_cache.js');

const {
  HTTPFS_HEADER_BYTES,
  HTTPFS_PAYLOAD_BYTES,
  HttpfsStatus,
  HttpfsOp,
  HttpfsOffsets,
  normalizeRelPath,
  HttpfsLruChunkCache,
  createHttpfsMailboxBuffer,
  createHttpfsMailboxPool,
  HttpfsMailboxHost,
  HttpfsMailboxClient,
  HttpfsMailboxPoolHost,
  HttpfsMailboxPoolClient,
} = mailboxMod;

const { RangeCache } = rangeCacheMod;

function makePatternBytes(length, seed = 0x5a) {
  const out = new Uint8Array(length);
  for (let i = 0; i < length; i += 1) {
    out[i] = ((i * 131) ^ ((i >> 5) * 37) ^ ((i >> 11) * 17) ^ seed) & 0xff;
  }
  return out;
}

function createMockRangeFetch(urlBytesMap) {
  const requests = [];
  async function fetchImpl(url, init = {}) {
    const method = (init && init.method) || 'GET';
    const rangeHeader = (init && init.headers && (init.headers.Range || init.headers.range)) || null;
    requests.push({ method, url, rangeHeader });
    const data = urlBytesMap.get(url);
    if (!data) {
      return {
        ok: false,
        status: 404,
        headers: new Map(),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }
    if (!rangeHeader) {
      return {
        ok: true,
        status: 200,
        headers: new Map([['Content-Length', String(data.byteLength)]]),
        async arrayBuffer() {
          return data.slice().buffer;
        },
      };
    }
    const match = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader);
    assert.ok(match, `Unexpected Range header: ${rangeHeader}`);
    const reqStart = Number(match[1]);
    const reqEnd = Number(match[2]);
    if (reqStart >= data.byteLength) {
      return {
        ok: false,
        status: 416,
        headers: new Map([['Content-Range', `bytes */${data.byteLength}`]]),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }
    const actualEnd = Math.min(reqEnd, data.byteLength - 1);
    const slice = data.slice(reqStart, actualEnd + 1);
    return {
      ok: true,
      status: 206,
      headers: new Map([
        ['Content-Range', `bytes ${reqStart}-${actualEnd}/${data.byteLength}`],
        ['Content-Length', String(slice.byteLength)],
      ]),
      async arrayBuffer() {
        return slice.buffer;
      },
    };
  }
  return { fetchImpl, requests };
}

function submitRawRead(sab, handle, offsetBig, lengthBig) {
  const statusView = new Int32Array(sab, 0, 1);
  const headerView = new DataView(sab, 0, HTTPFS_HEADER_BYTES);
  headerView.setUint32(HttpfsOffsets.OP, HttpfsOp.Read, true);
  headerView.setInt32(HttpfsOffsets.HANDLE, handle, true);
  headerView.setBigUint64(HttpfsOffsets.OFFSET, offsetBig, true);
  headerView.setBigUint64(HttpfsOffsets.LENGTH, lengthBig, true);
  headerView.setBigInt64(HttpfsOffsets.RESULT, -1n, true);
  Atomics.store(statusView, 0, HttpfsStatus.RequestReady);
}

function readRawResult(sab) {
  const statusView = new Int32Array(sab, 0, 1);
  const headerView = new DataView(sab, 0, HTTPFS_HEADER_BYTES);
  const payloadView = new Uint8Array(sab, HTTPFS_HEADER_BYTES, sab.byteLength - HTTPFS_HEADER_BYTES);
  const status = Atomics.load(statusView, 0);
  const result = headerView.getBigInt64(HttpfsOffsets.RESULT, true);
  const bytes =
    status === HttpfsStatus.ResponseReady && result > 0n
      ? payloadView.slice(0, Number(result))
      : new Uint8Array(0);
  Atomics.store(statusView, 0, HttpfsStatus.Idle);
  return { status, result, bytes };
}

// ---------------------------------------------------------------------------
// 1. Exact byte-for-byte parity across OPEN, STAT, READ, CLOSE, multi-chunk,
//    EOF clamping, 64-bit offsets/sizes, and normalizeRelPath edge cases
// ---------------------------------------------------------------------------

test('exact byte-for-byte parity across OPEN, STAT, multi-chunk READ, EOF clamping, 64-bit values, and CLOSE', () => {
  const fileA = makePatternBytes(HTTPFS_PAYLOAD_BYTES * 2 + 1379, 0x21); // 132,451 bytes (3 chunks)
  const fileSmall = makePatternBytes(37, 0x9c);
  const bigStatSize = 5 * 1024 * 1024 * 1024 + 12345; // > 4 GiB (tests 64-bit hi/lo encoding)
  const bigOffset = 4294967296 + 777; // > 2^32 (tests 64-bit offset hi/lo encoding)

  const files = new Map([
    ['update/x64/dlc.rpf', fileA],
    ['shaders/tiny.wgsl', fileSmall],
  ]);
  const openHandles = new Map();
  let nextHandle = 1;
  let observedBigOffset = -1;

  const sab = createHttpfsMailboxBuffer(HTTPFS_PAYLOAD_BYTES);
  const host = new HttpfsMailboxHost(sab, {
    readAhead: false,
    open(relPath) {
      if (relPath === 'big/virtual.rpf') {
        const h = nextHandle++;
        openHandles.set(h, { path: relPath, big: true });
        return h;
      }
      if (!files.has(relPath)) return -2;
      const h = nextHandle++;
      openHandles.set(h, { path: relPath, big: false });
      return h;
    },
    stat(relPath) {
      if (relPath === 'big/virtual.rpf') return bigStatSize;
      const buf = files.get(relPath);
      return buf ? buf.byteLength : -2;
    },
    read(handle, offset, reqLen) {
      const entry = openHandles.get(handle);
      if (!entry) return undefined;
      if (entry.big) {
        observedBigOffset = offset;
        return makePatternBytes(Math.min(reqLen, 32), 0xee);
      }
      const buf = files.get(entry.path);
      if (offset >= buf.byteLength) return new Uint8Array(0);
      return buf.subarray(offset, Math.min(buf.byteLength, offset + reqLen));
    },
    close(handle) {
      return openHandles.delete(handle);
    },
  });

  const client = new HttpfsMailboxClient(sab, () => {
    const dispatched = host._dispatchOnce();
    assert.equal(dispatched, true, 'Sync custom backend _dispatchOnce() must return boolean true');
  });

  try {
    // STAT exact & missing & > 4 GiB 64-bit size
    assert.equal(client.stat('update/x64/dlc.rpf'), fileA.byteLength);
    assert.equal(client.stat('shaders/tiny.wgsl'), fileSmall.byteLength);
    assert.equal(client.stat('big/virtual.rpf'), bigStatSize);
    assert.equal(client.stat('does/not/exist.rpf'), -2);
    assert.equal(client.stat('../escape.rpf'), -22);
    assert.equal(client.stat(''), -22);

    // OPEN + multi-chunk READ (> 2 * 64 KiB) + EOF clamp + past-EOF + 0-byte read
    const hA = client.open('update/x64/dlc.rpf');
    assert.ok(hA >= 1);

    const fullOut = new Uint8Array(fileA.byteLength + 500);
    const totalRead = client.read(hA, 0, fullOut, fullOut.byteLength);
    assert.equal(totalRead, fileA.byteLength);
    assert.deepEqual(fullOut.subarray(0, fileA.byteLength), fileA);

    // Non-aligned mid-file read spanning chunk boundary
    const midOff = HTTPFS_PAYLOAD_BYTES - 513;
    const midLen = 4099;
    const midOut = new Uint8Array(midLen);
    assert.equal(client.read(hA, midOff, midOut, midLen), midLen);
    assert.deepEqual(midOut, fileA.subarray(midOff, midOff + midLen));

    // Past-EOF & 0-byte read
    const eofOut = new Uint8Array(64);
    assert.equal(client.read(hA, fileA.byteLength + 100, eofOut, 64), 0);
    assert.equal(client.read(hA, 0, eofOut, 0), 0);

    // Tiny <= 64B read
    const hSmall = client.open('shaders/tiny.wgsl');
    const tinyOut = new Uint8Array(37);
    assert.equal(client.read(hSmall, 0, tinyOut, 37), 37);
    assert.deepEqual(tinyOut, fileSmall);

    // > 4 GiB offset read (verifies 64-bit hi/lo write + host decode)
    const hBig = client.open('big/virtual.rpf');
    const bigOut = new Uint8Array(32);
    assert.equal(client.read(hBig, bigOffset, bigOut, 32), 32);
    assert.equal(observedBigOffset, bigOffset);
    assert.deepEqual(bigOut, makePatternBytes(32, 0xee));

    // CLOSE + EBADF on closed handle
    assert.equal(client.close(hA), true);
    assert.equal(client.close(hA), false);
    assert.equal(client.read(hA, 0, tinyOut, 16), -9);
    assert.equal(client.close(hSmall), true);
    assert.equal(client.close(hBig), true);

    // normalizeRelPath strict validation parity
    assert.equal(normalizeRelPath('///update/x64/dlc.rpf'), 'update/x64/dlc.rpf');
    assert.equal(normalizeRelPath('a/.../b.rpf'), 'a/.../b.rpf');
    for (const bad of ['', '/', '///', 'a//b', 'a/b/', 'a/./b', 'a/../b', 'a\\b', 'a\0b', '.', '..']) {
      assert.throws(() => normalizeRelPath(bad), `normalizeRelPath must reject ${JSON.stringify(bad)}`);
    }
  } finally {
    client.destroy();
    host.destroy();
  }
});

// ---------------------------------------------------------------------------
// 2. SAB-safe ASCII fast path (zero TextDecoder/TextEncoder/subarray) &
//    UTF-8 multi-byte paths on SharedArrayBuffer (reusable non-shared scratch)
// ---------------------------------------------------------------------------

test('SAB-safe ASCII path fast path avoids TextEncoder/TextDecoder/subarray and UTF-8 paths reuse non-shared scratch', () => {
  const sab = createHttpfsMailboxBuffer(256);
  const pathsSeen = [];
  const utf8Paths = [
    'packs/café/données.rpf',
    'packs/日本語/データ.rpf',
    'packs/emoji/🚀_4k_stream.bk2',
    'packs/mixed/αβγ_naïve_测试_🎮.bin',
  ];
  const asciiPath = 'update/x64/dlcpacks/mp2026/dlc.rpf';
  const sizeByPath = new Map([
    [asciiPath, 4096],
    ...utf8Paths.map((p, idx) => [p, 1000 + idx]),
  ]);

  const host = new HttpfsMailboxHost(sab, {
    readAhead: false,
    open(relPath) {
      pathsSeen.push(relPath);
      return sizeByPath.has(relPath) ? 1 : -2;
    },
    stat(relPath) {
      pathsSeen.push(relPath);
      return sizeByPath.has(relPath) ? sizeByPath.get(relPath) : -2;
    },
    read() {
      return new Uint8Array(0);
    },
    close() {
      return true;
    },
  });

  const client = new HttpfsMailboxClient(sab, () => {
    assert.equal(host._dispatchOnce(), true);
  });

  const origDecode = TextDecoder.prototype.decode;
  const origEncode = TextEncoder.prototype.encode;
  const origSubarray = Uint8Array.prototype.subarray;
  const origSlice = Uint8Array.prototype.slice;

  let decodeCalls = 0;
  let encodeCalls = 0;
  let subarrayCalls = 0;
  let sliceCalls = 0;

  try {
    // A. Pure-ASCII OPEN + STAT on SAB: ZERO TextDecoder, ZERO TextEncoder.encode, ZERO subarray/slice!
    TextDecoder.prototype.decode = function wrappedDecode(input, ...rest) {
      // Enforce browser SAB restriction explicitly in test too!
      if (input && typeof SharedArrayBuffer !== 'undefined' && input.buffer instanceof SharedArrayBuffer) {
        throw new TypeError('The provided ArrayBufferView value must not be shared.');
      }
      decodeCalls += 1;
      return origDecode.call(this, input, ...rest);
    };
    TextEncoder.prototype.encode = function wrappedEncode(...args) {
      encodeCalls += 1;
      return origEncode.apply(this, args);
    };
    Uint8Array.prototype.subarray = function wrappedSubarray(...args) {
      subarrayCalls += 1;
      return origSubarray.apply(this, args);
    };
    Uint8Array.prototype.slice = function wrappedSlice(...args) {
      sliceCalls += 1;
      return origSlice.apply(this, args);
    };

    for (let i = 0; i < 20; i += 1) {
      assert.equal(client.open(asciiPath), 1);
      assert.equal(client.stat(asciiPath), 4096);
    }

    assert.equal(decodeCalls, 0, 'Pure-ASCII SAB OPEN/STAT must not invoke TextDecoder.decode');
    assert.equal(encodeCalls, 0, 'Pure-ASCII SAB OPEN/STAT must not invoke TextEncoder.encode');
    assert.equal(subarrayCalls, 0, 'Pure-ASCII SAB OPEN/STAT must not allocate subarray views');
    assert.equal(sliceCalls, 0, 'Pure-ASCII SAB OPEN/STAT must not allocate slice copies');
    assert.equal(host._pathDecodeScratch, null, 'Pure-ASCII path must not allocate UTF-8 decode scratch');
    assert.equal(client._encodeScratch, null, 'Pure-ASCII path must not allocate UTF-8 encode scratch');

    // B. Multi-byte UTF-8 paths on SAB: must round-trip byte-for-byte without SAB TypeError
    //    and reuse the same non-shared scratch buffer across repeated UTF-8 calls!
    for (let i = 0; i < utf8Paths.length; i += 1) {
      const p = utf8Paths[i];
      assert.equal(client.open(p), 1);
      assert.equal(client.stat(p), 1000 + i);
    }
    const firstDecodeScratch = host._pathDecodeScratch;
    const firstEncodeScratch = client._encodeScratch;
    assert.ok(firstDecodeScratch instanceof Uint8Array);
    assert.ok(firstEncodeScratch instanceof Uint8Array);
    assert.ok(!(firstDecodeScratch.buffer instanceof SharedArrayBuffer), 'Decode scratch must be non-shared');
    assert.ok(!(firstEncodeScratch.buffer instanceof SharedArrayBuffer), 'Encode scratch must be non-shared');

    for (let i = 0; i < utf8Paths.length; i += 1) {
      const p = utf8Paths[i];
      assert.equal(client.stat(p), 1000 + i);
    }
    assert.equal(host._pathDecodeScratch, firstDecodeScratch, 'Host must reuse non-shared UTF-8 decode scratch');
    assert.equal(client._encodeScratch, firstEncodeScratch, 'Client must reuse non-shared UTF-8 encode scratch');
    assert.equal(encodeCalls, 0, 'UTF-8 client paths must use encodeInto scratch instead of TextEncoder.encode');

    // C. UTF-8 path overflowing payloadCapacity (256B) rejects cleanly before acquiring lane!
    const hugeUtf8 = 'é'.repeat(200); // 400 UTF-8 bytes > 256 cap (even though .length === 200 <= 256!)
    assert.equal(client.open(hugeUtf8), -1);
    assert.equal(client.stat(hugeUtf8), -22);
    assert.equal(Atomics.load(new Int32Array(sab, 0, 1), 0), HttpfsStatus.Idle);

    // Verify all decoded paths matched exact UTF-8 strings
    for (const p of utf8Paths) {
      assert.ok(pathsSeen.includes(p), `Host should have received exact UTF-8 path ${p}`);
    }
  } finally {
    TextDecoder.prototype.decode = origDecode;
    TextEncoder.prototype.encode = origEncode;
    Uint8Array.prototype.subarray = origSubarray;
    Uint8Array.prototype.slice = origSlice;
    client.destroy();
    host.destroy();
  }
});

// ---------------------------------------------------------------------------
// 3. Zero-copy sync L1 fast path returns synchronous boolean `true` with zero
//    per-request buffer allocations across HttpfsLruChunkCache, RangeCache,
//    and custom readInto/tryReadIntoSync backends
// ---------------------------------------------------------------------------

test('Issue #2192: sync L1 hit returns boolean true with zero slice/subarray/URL allocations on HttpfsLruChunkCache', async () => {
  const chunkSize = 8192;
  const fileBytes = makePatternBytes(chunkSize * 3 + 500, 0x73);
  const url = 'http://127.0.0.1:8080/game/x64a.rpf';
  const mock = createMockRangeFetch(new Map([[url, fileBytes]]));

  const sab = createHttpfsMailboxBuffer(chunkSize);
  const host = new HttpfsMailboxHost(sab, {
    baseUrl: 'http://127.0.0.1:8080',
    fetchImpl: mock.fetchImpl,
    chunkSize,
    cacheMaxBytes: 128 * 1024,
    readAheadChunks: 0,
    probeOnOpen: false,
  });

  const client = new HttpfsMailboxClient(sab);

  try {
    // Open handle synchronously via processOnce
    host.start();
    const handle = await client.openAsync('x64a.rpf');
    assert.ok(handle >= 1);

    // Cold async reads to warm all 4 chunks into HttpfsLruChunkCache
    const warmBuf = new Uint8Array(fileBytes.byteLength);
    assert.equal(await client.readAsync(handle, 0, warmBuf, fileBytes.byteLength), fileBytes.byteLength);
    assert.deepEqual(warmBuf, fileBytes);

    // Stop background loop so we can invoke host._dispatchOnce() directly & synchronously!
    await host.stop();
    Atomics.store(new Int32Array(sab, 0, 1), 0, HttpfsStatus.Idle);

    // Warm up one repeated partial-slice offset (1024..5120) so its slice view is cached
    submitRawRead(sab, handle, 1024n, 4096n);
    assert.equal(host._dispatchOnce(), true);
    assert.deepEqual(readRawResult(sab).bytes, fileBytes.subarray(1024, 5120));

    // Instrument slice(), subarray(), and URL constructor across hot sync L1 hits!
    const origSlice = Uint8Array.prototype.slice;
    const origSubarray = Uint8Array.prototype.subarray;
    const OrigURL = globalThis.URL;
    let sliceCalls = 0;
    let subarrayCalls = 0;
    let urlCtorCalls = 0;

    Uint8Array.prototype.slice = function wrappedSlice(...args) {
      sliceCalls += 1;
      return origSlice.apply(this, args);
    };
    Uint8Array.prototype.subarray = function wrappedSubarray(...args) {
      subarrayCalls += 1;
      return origSubarray.apply(this, args);
    };
    globalThis.URL = class InstrumentedURL extends OrigURL {
      constructor(...args) {
        urlCtorCalls += 1;
        super(...args);
      }
    };

    try {
      const payloadView = new Uint8Array(sab, HTTPFS_HEADER_BYTES, chunkSize);
      const statusView = new Int32Array(sab, 0, 1);
      const headerView = new DataView(sab, 0, HTTPFS_HEADER_BYTES);

      // 1. Full-chunk L1 hit (8192B at chunk 0): 0 slice, 0 subarray, 0 URL, sync boolean true!
      for (let i = 0; i < 10; i += 1) {
        submitRawRead(sab, handle, 0n, BigInt(chunkSize));
        const ret = host._dispatchOnce();
        assert.strictEqual(ret, true, '_dispatchOnce() MUST return synchronous boolean true on L1 hit');
        assert.equal(Atomics.load(statusView, 0), HttpfsStatus.ResponseReady);
        assert.equal(headerView.getBigInt64(HttpfsOffsets.RESULT, true), BigInt(chunkSize));
        assert.equal(payloadView[0], fileBytes[0]);
        assert.equal(payloadView[chunkSize - 1], fileBytes[chunkSize - 1]);
        Atomics.store(statusView, 0, HttpfsStatus.Idle);
      }

      // 2. Tiny <= 64B L1 hit at unaligned offset: 0 slice, 0 subarray, sync boolean true!
      for (let i = 0; i < 10; i += 1) {
        submitRawRead(sab, handle, 777n, 48n);
        assert.strictEqual(host._dispatchOnce(), true);
        assert.equal(headerView.getBigInt64(HttpfsOffsets.RESULT, true), 48n);
        assert.equal(payloadView[0], fileBytes[777]);
        assert.equal(payloadView[47], fileBytes[777 + 47]);
        Atomics.store(statusView, 0, HttpfsStatus.Idle);
      }

      // 3. Repeated partial-slice L1 hit (1024..5120): cached slice view -> 0 subarray, 0 slice!
      for (let i = 0; i < 10; i += 1) {
        submitRawRead(sab, handle, 1024n, 4096n);
        assert.strictEqual(host._dispatchOnce(), true);
        assert.equal(headerView.getBigInt64(HttpfsOffsets.RESULT, true), 4096n);
        assert.equal(payloadView[0], fileBytes[1024]);
        assert.equal(payloadView[4095], fileBytes[1024 + 4095]);
        Atomics.store(statusView, 0, HttpfsStatus.Idle);
      }

      // 4. Multi-chunk tiny cross-boundary L1 hit: 0 slice, 0 subarray, sync boolean true!
      submitRawRead(sab, handle, BigInt(chunkSize - 16), 32n);
      assert.strictEqual(host._dispatchOnce(), true);
      assert.equal(headerView.getBigInt64(HttpfsOffsets.RESULT, true), 32n);
      assert.equal(payloadView[0], fileBytes[chunkSize - 16]);
      assert.equal(payloadView[31], fileBytes[chunkSize + 15]);
      Atomics.store(statusView, 0, HttpfsStatus.Idle);

      assert.equal(sliceCalls, 0, 'Warm sync L1 hits must perform 0 Uint8Array.slice() calls');
      assert.equal(subarrayCalls, 0, 'Warm full/tiny/repeated sync L1 hits must perform 0 Uint8Array.subarray() calls');
      assert.equal(urlCtorCalls, 0, 'Warm sync L1 hits must not invoke new URL() via isCacheableUrl');
    } finally {
      Uint8Array.prototype.slice = origSlice;
      Uint8Array.prototype.subarray = origSubarray;
      globalThis.URL = OrigURL;
    }
  } finally {
    client.destroy();
    await host.destroy();
  }
});

test('HttpfsMailboxHost wires RangeCache readCachedRangeInto/readInto and custom tryReadIntoSync/readInto directly into SAB payload', async () => {
  // Part A: Real RangeCache wired directly into HttpfsMailboxHost
  const chunkSize = 4096;
  const payload = makePatternBytes(chunkSize * 2 + 333, 0x44);
  const mock = createMockRangeFetch(new Map([['/data/direct.bin', payload]]));
  const rangeCache = new RangeCache({
    dataBase: '/data/',
    chunkSize,
    maxBytes: 64 * 1024,
    fetchImpl: mock.fetchImpl,
  });

  let rcReadCalls = 0;
  let rcReadIntoCalls = 0;
  let rcReadCachedIntoCalls = 0;
  const origRead = rangeCache.read.bind(rangeCache);
  const origReadInto = rangeCache.readInto.bind(rangeCache);
  const origReadCachedInto = rangeCache.readCachedRangeInto.bind(rangeCache);
  rangeCache.read = (...args) => {
    rcReadCalls += 1;
    return origRead(...args);
  };
  rangeCache.readInto = (...args) => {
    rcReadIntoCalls += 1;
    return origReadInto(...args);
  };
  rangeCache.readCachedRangeInto = (...args) => {
    rcReadCachedIntoCalls += 1;
    return origReadCachedInto(...args);
  };

  const sab = createHttpfsMailboxBuffer(16384);
  const host = new HttpfsMailboxHost(sab, {
    rangeCache,
    probeOnOpen: false,
    readAhead: false,
  });
  const client = new HttpfsMailboxClient(sab);

  try {
    host.start();
    const h = await client.openAsync('direct.bin');
    assert.ok(h >= 1);

    // Cold miss -> must use rangeCache.readInto (NOT rangeCache.read)
    const out1 = new Uint8Array(5000);
    assert.equal(await client.readAsync(h, 500, out1, 5000), 5000);
    assert.deepEqual(out1, payload.subarray(500, 5500));
    assert.equal(rcReadCalls, 0, 'Direct RangeCache SAB reads must never fall back to rangeCache.read()');
    assert.equal(rcReadIntoCalls, 1);

    // Warm L1 hit -> _dispatchOnce() returns synchronous boolean true via readCachedRangeInto!
    await host.stop();
    Atomics.store(new Int32Array(sab, 0, 1), 0, HttpfsStatus.Idle);

    submitRawRead(sab, h, 1000n, 3500n);
    const syncRet = host._dispatchOnce();
    assert.strictEqual(syncRet, true, 'Warm RangeCache L1 hit must return synchronous boolean true');
    const raw = readRawResult(sab);
    assert.equal(raw.result, 3500n);
    assert.deepEqual(raw.bytes, payload.subarray(1000, 4500));
    assert.ok(rcReadCachedIntoCalls >= 2);
  } finally {
    client.destroy();
    await host.destroy();
  }

  // Part B: Custom backend exposing tryReadIntoSync + async readInto (no .read needed)
  const sabB = createHttpfsMailboxBuffer(4096);
  const customData = makePatternBytes(6000, 0x88);
  let customSyncHits = 0;
  let customAsyncMisses = 0;
  let warm = false;

  const hostB = new HttpfsMailboxHost(sabB, {
    readAhead: false,
    open(relPath) {
      return relPath === 'custom.bin' ? 7 : -2;
    },
    tryReadIntoSync(handle, offset, reqLen, dst, dstOffset) {
      if (handle !== 7 || !warm) return -1;
      customSyncHits += 1;
      const avail = Math.max(0, customData.byteLength - offset);
      const n = Math.min(reqLen, avail);
      dst.set(customData.subarray(offset, offset + n), dstOffset);
      return n;
    },
    async readInto(handle, offset, reqLen, dst, dstOffset) {
      if (handle !== 7) return -9;
      customAsyncMisses += 1;
      warm = true;
      const avail = Math.max(0, customData.byteLength - offset);
      const n = Math.min(reqLen, avail);
      dst.set(customData.subarray(offset, offset + n), dstOffset);
      return n;
    },
    close() {
      return true;
    },
  });
  const clientB = new HttpfsMailboxClient(sabB);

  try {
    hostB.start();
    assert.equal(await clientB.openAsync('custom.bin'), 7);

    // Cold read -> custom readInto (async)
    const b1 = new Uint8Array(2048);
    assert.equal(await clientB.readAsync(7, 100, b1, 2048), 2048);
    assert.deepEqual(b1, customData.subarray(100, 2148));
    assert.equal(customAsyncMisses, 1);

    // Warm read -> custom tryReadIntoSync (synchronous boolean true!)
    await hostB.stop();
    Atomics.store(new Int32Array(sabB, 0, 1), 0, HttpfsStatus.Idle);
    submitRawRead(sabB, 7, 500n, 1024n);
    assert.strictEqual(hostB._dispatchOnce(), true);
    const resB = readRawResult(sabB);
    assert.equal(resB.result, 1024n);
    assert.deepEqual(resB.bytes, customData.subarray(500, 1524));
    assert.equal(customSyncHits, 1);
  } finally {
    clientB.destroy();
    await hostB.destroy();
  }
});

test('HttpfsMailboxClient zero-alloc sync read() eliminates subarray/slice churn across full, tiny, and repeated partial reads', () => {
  const cap = 4096;
  const sab = createHttpfsMailboxBuffer(cap);
  const fileBytes = makePatternBytes(cap * 3 + 500, 0x33);

  const host = new HttpfsMailboxHost(sab, {
    readAhead: false,
    open: () => 1,
    tryReadIntoSync: (_handle, offset, reqLen, dst, dstOffset) => {
      const avail = Math.max(0, fileBytes.byteLength - offset);
      const n = Math.min(reqLen, avail);
      for (let i = 0; i < n; i += 1) {
        dst[dstOffset + i] = fileBytes[offset + i];
      }
      return n;
    },
    close: () => true,
  });

  const client = new HttpfsMailboxClient(sab, () => {
    assert.strictEqual(host._dispatchOnce(), true);
  });

  try {
    const h = client.open('game/zero_alloc_client.rpf');
    assert.equal(h, 1);

    const outFull = new Uint8Array(cap * 2);
    const outTiny = new Uint8Array(40);
    const outPartial = new Uint8Array(1024);

    // Prime the 1024-byte partial payload view cache once
    assert.equal(client.read(h, 0, outPartial, 1024), 1024);

    const origSubarray = Uint8Array.prototype.subarray;
    const origSlice = Uint8Array.prototype.slice;
    let subarrayCalls = 0;
    let sliceCalls = 0;
    Uint8Array.prototype.subarray = function wrappedSubarray(...args) {
      subarrayCalls += 1;
      return origSubarray.apply(this, args);
    };
    Uint8Array.prototype.slice = function wrappedSlice(...args) {
      sliceCalls += 1;
      return origSlice.apply(this, args);
    };

    try {
      for (let i = 0; i < 20; i += 1) {
        // Multi-chunk full-capacity reads (2 * 4096B)
        assert.equal(client.read(h, 0, outFull, cap * 2), cap * 2);
        // Tiny <= 64B read
        assert.equal(client.read(h, 123, outTiny, 40), 40);
        // Repeated partial-size read (1024B)
        assert.equal(client.read(h, 512, outPartial, 1024), 1024);
      }
    } finally {
      Uint8Array.prototype.subarray = origSubarray;
      Uint8Array.prototype.slice = origSlice;
    }

    assert.equal(subarrayCalls, 0, 'Warm full/tiny/repeated-partial client reads must perform 0 subarray() calls');
    assert.equal(sliceCalls, 0, 'Warm client reads must perform 0 slice() calls');
    assert.deepEqual(outFull, fileBytes.subarray(0, cap * 2));
    assert.deepEqual(outTiny, fileBytes.subarray(123, 163));
    assert.deepEqual(outPartial, fileBytes.subarray(512, 1536));
  } finally {
    client.destroy();
    host.destroy();
  }
});

test('HttpfsMailboxHost O(1) manifest index serves repeated OPEN/STAT accurately without linear rescans', () => {
  const manifest = { files: [] };
  for (let i = 0; i < 500; i += 1) {
    manifest.files.push({ path: `/packs/archive_${i}.rpf`, size: (i + 1) * 4096 });
  }
  const sab = createHttpfsMailboxBuffer(1024);
  const host = new HttpfsMailboxHost(sab, {
    manifest,
    rangeCache: { read: () => new Uint8Array(0) },
    probeOnOpen: false,
    readAhead: false,
  });
  const client = new HttpfsMailboxClient(sab, () => {
    assert.strictEqual(host._dispatchOnce(), true);
  });

  try {
    assert.equal(client.stat('packs/archive_0.rpf'), 4096);
    assert.equal(client.stat('packs/archive_499.rpf'), 500 * 4096);
    assert.equal(client.stat('packs/missing.rpf'), -2);

    const cachedIndex = host._shared.manifestIndex;
    assert.ok(cachedIndex instanceof Map);
    assert.equal(cachedIndex.size, 500);

    for (let i = 0; i < 50; i += 1) {
      assert.equal(client.stat(`packs/archive_${i * 10}.rpf`), (i * 10 + 1) * 4096);
    }
    assert.equal(host._shared.manifestIndex, cachedIndex, 'Manifest index must be reused across calls');

    // Appending a new entry invalidates and rebuilds the manifest index automatically
    manifest.files.push({ path: 'packs/archive_500.rpf', size: 501 * 4096 });
    assert.equal(client.stat('packs/archive_500.rpf'), 501 * 4096);
    assert.equal(host._shared.manifestIndex.size, 501);
  } finally {
    client.destroy();
    host.destroy();
  }
});

// ---------------------------------------------------------------------------
// 4. 8-lane concurrent pool dispatch & clean stop()/destroy() teardown
// ---------------------------------------------------------------------------

test('8-lane concurrent pool dispatch (O(1) slot ring & waiter queue) + clean stop()/destroy() teardown', async () => {
  const laneCount = 8;
  const chunkSize = 8192;
  const fileA = makePatternBytes(chunkSize * 4 + 777, 0x11);
  const fileB = makePatternBytes(chunkSize * 3 + 555, 0x22);
  const mock = createMockRangeFetch(
    new Map([
      ['/game/lane_a.rpf', fileA],
      ['/game/lane_b.rpf', fileB],
    ]),
  );

  // Repeat 2 full create -> start -> 8-lane burst -> stop -> destroy cycles to verify leak-free teardown.
  for (let cycle = 0; cycle < 2; cycle += 1) {
    const slots = createHttpfsMailboxPool(laneCount, 8192);
    const poolHost = new HttpfsMailboxPoolHost(slots, {
      fetchImpl: mock.fetchImpl,
      chunkSize,
      cacheMaxBytes: 512 * 1024,
      readAheadChunks: 2,
      probeOnOpen: false,
      readAhead: false,
    });
    const poolClient = new HttpfsMailboxPoolClient(slots);

    poolHost.start();
    assert.equal(poolHost.isRunning, true);
    assert.equal(poolClient.slotCount, 8);
    assert.equal(poolClient.availableSlots, 8);

    const [hA, hB] = await Promise.all([
      poolClient.openAsync('lane_a.rpf'),
      poolClient.openAsync('lane_b.rpf'),
    ]);
    assert.ok(hA >= 1 && hB >= 1);

    // Issue 24 concurrent reads (> 8 lanes) to exercise both O(1) free ring and O(1) waiter queue!
    const descs = [];
    for (let i = 0; i < 24; i += 1) {
      const useA = i % 2 === 0;
      const src = useA ? fileA : fileB;
      const off = (i * 1024) % (src.byteLength - 2048);
      descs.push({
        handle: useA ? hA : hB,
        offset: off,
        len: 2048,
        expected: src.subarray(off, off + 2048),
      });
    }

    const results = await poolClient.readBatchAsync(descs);
    assert.equal(results.length, 24);
    for (let i = 0; i < results.length; i += 1) {
      assert.equal(results[i].bytesRead, 2048);
      assert.deepEqual(results[i].dst, descs[i].expected);
    }

    const clientStats = poolClient.getStats();
    assert.equal(clientStats.availableSlots, 8);
    assert.ok(clientStats.queuedAcquires >= 1, '24 concurrent reads across 8 lanes must exercise waiter queue');

    // Close handles
    assert.equal(await poolClient.closeAsync(hA), true);
    assert.equal(await poolClient.closeAsync(hB), true);

    // stop() preserves stats for inspection while cleanly stopping all 8 lane loops
    await poolHost.stop();
    assert.equal(poolHost.isRunning, false);
    const hostStatsAfterStop = poolHost.getStats();
    assert.ok(hostStatsAfterStop.totalRequests >= 28);

    // destroy() tears down shared handles, records, caches, and client caches cleanly (and is idempotent)
    await poolHost.destroy();
    await poolHost.destroy();
    poolClient.destroy();
    poolClient.destroy();

    assert.equal(poolHost._shared.handles.size, 0);
    assert.equal(poolHost._shared.handleRecords.size, 0);
    assert.equal(poolHost._shared.closedOrder.length, 0);
    assert.equal(poolHost.chunkCache.cacheBytes, 0);
    assert.equal(poolClient.availableSlots, 0);
  }
});

// ---------------------------------------------------------------------------
// 5. Classic Web Worker VM (importScripts) + Node CJS dual compatibility
// ---------------------------------------------------------------------------

test('classic Web Worker VM execution exposes PlayGta6HttpfsMailbox and runs zero-alloc roundtrip + destroy', () => {
  const sourcePath = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../web/workers/httpfs_mailbox.js');
  const code = fs.readFileSync(sourcePath, 'utf8');

  const sandbox = {
    console,
    TextEncoder,
    TextDecoder,
    SharedArrayBuffer,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Int32Array,
    BigInt,
    Atomics,
    Map,
    Set,
    URL,
    Math,
    Number,
    String,
    Boolean,
    Object,
    Array,
    Error,
    TypeError,
    RangeError,
    Promise,
    setTimeout,
    clearTimeout,
    performance,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;

  vm.runInNewContext(code, sandbox, { filename: 'httpfs_mailbox.js' });

  const api = sandbox.PlayGta6HttpfsMailbox;
  assert.ok(api, 'Classic Web Worker context must expose globalThis.PlayGta6HttpfsMailbox');
  assert.equal(typeof api.HttpfsMailboxHost, 'function');
  assert.equal(typeof api.HttpfsMailboxClient, 'function');
  assert.equal(typeof api.HttpfsMailboxPoolHost, 'function');
  assert.equal(typeof api.HttpfsMailboxPoolClient, 'function');
  assert.equal(typeof api.HttpfsLruChunkCache, 'function');

  // Execute a full OPEN -> STAT -> READ -> CLOSE -> destroy() cycle inside the Worker VM context!
  const sab = api.createHttpfsMailboxBuffer(4096);
  const sample = makePatternBytes(1500, 0xaa);
  const host = new api.HttpfsMailboxHost(sab, {
    readAhead: false,
    open: (p) => (p === 'worker/café.rpf' ? 3 : -2),
    stat: (p) => (p === 'worker/café.rpf' ? sample.byteLength : -2),
    tryReadIntoSync: (h, off, len, dst, dstOff) => {
      if (h !== 3) return -9;
      const n = Math.min(len, Math.max(0, sample.byteLength - off));
      dst.set(sample.subarray(off, off + n), dstOff);
      return n;
    },
    close: (h) => h === 3,
  });
  const client = new api.HttpfsMailboxClient(sab, () => {
    assert.strictEqual(host._dispatchOnce(), true);
  });

  try {
    assert.equal(client.stat('worker/café.rpf'), sample.byteLength);
    assert.equal(client.open('worker/café.rpf'), 3);
    const out = new Uint8Array(sample.byteLength);
    assert.equal(client.read(3, 0, out, sample.byteLength), sample.byteLength);
    assert.deepEqual(out, sample);
    assert.equal(client.close(3), true);
  } finally {
    client.destroy();
    host.destroy();
  }
});
