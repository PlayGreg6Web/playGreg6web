import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const rpf9VfsMod = require('../web/workers/rpf9_vfs.js');
const adaptiveSlabMod = require('../web/workers/io_adaptive_slab.js');
const pgimHandoffMod = require('../web/workers/io_pgim_handoff.js');
const prewarmBridgeMod = require('../web/workers/prewarm_bridge.js');
const perfProfileMod = require('../web/workers/perf_profile.js');

const {
  RPF9_HEADER_SIZE,
  RPF9_ENTRY_STRIDE,
  RPF_SECTOR_SIZE,
  RPF_ENTRY_FLAG_DIRECTORY,
  RPF_ENTRY_FLAG_COMPRESSED,
  RPF_ENTRY_FLAG_ENCRYPTED,
  RPF_ENTRY_FLAG_OFFSET_SHIFT9,
  RPF_ENCRYPTION_NONE,
  RPF_ENCRYPTION_AES,
  RpfFormatError,
  EncryptedArchiveError,
  RpfTocCache,
  RpfArchiveVfs,
  buildSyntheticRpf9Buffer,
} = rpf9VfsMod;

const { AdaptiveSlabPolicy, DEFAULT_MAX_TRACKED_URLS } = adaptiveSlabMod;

const {
  PreloadedPgimHandoffStore,
  isValidPgimHeaderPrefix,
} = pgimHandoffMod;

const {
  PREWARM_KIND_GRAPHICS,
  PREWARM_KIND_COMPUTE,
  PREWARM_HARD_MAX_IN_FLIGHT,
  PREWARM_TASK_BYTES,
  PREWARM_PROGRESS_BYTES,
  PREWARM_MSG_REQUEST,
  PREWARM_MSG_RESULT,
  parseWarmList,
  serializeWarmList,
  PrewarmListStore,
  PrewarmBridge,
  attachPrewarmBridge,
} = prewarmBridgeMod;

const {
  MiB,
  GiB,
  PERF_PROFILES,
  computeDisplayNativeBounds,
  resolvePerfProfile,
} = perfProfileMod;

const utf8Encoder = new TextEncoder();

function detachArrayBuffer(buf) {
  if (typeof buf.transfer === 'function') {
    buf.transfer();
    return buf;
  }
  structuredClone(buf, { transfer: [buf] });
  return buf;
}

function buildValidPgimBytes(totalBytes = 64) {
  const buf = new ArrayBuffer(totalBytes);
  const bytes = new Uint8Array(buf);
  const view = new DataView(buf);
  bytes[0] = 0x50; // P
  bytes[1] = 0x47; // G
  bytes[2] = 0x49; // I
  bytes[3] = 0x4d; // M
  view.setUint32(4, 1, true); // version
  view.setUint32(8, 64, true); // header_bytes
  view.setUint32(12, 64, true); // section_entry_bytes
  view.setUint32(16, 0, true); // flags
  view.setUint32(20, 4096, true); // page_size
  view.setBigUint64(24, 0x140000000n, true);
  view.setUint32(32, 0x1000, true);
  view.setUint32(36, 0x1000, true);
  view.setUint32(40, 0, true);
  view.setUint32(44, 0, true);
  view.setUint32(48, 0, true);
  view.setUint32(52, 0, true);
  view.setBigUint64(56, BigInt(totalBytes), true);
  return bytes;
}

/**
 * Builds a virtual multi-GiB (>4 GiB / >1 TiB) RPF9 archive header + TOC + names table
 * backed by sparse virtual payloads so unit tests can exercise >32-bit offsets with tiny RAM.
 */
function buildVirtualSparseRpf9(fileSpecs, totalArchiveSize) {
  const entries = [
    { kind: 'directory', name: '', firstChildIndex: 1, childCount: fileSpecs.length, flags: RPF_ENTRY_FLAG_DIRECTORY },
    ...fileSpecs.map((spec) => ({
      kind: 'file',
      name: spec.name,
      dataOffset: spec.dataOffset,
      payload: spec.payload,
      flags: spec.flags ?? (spec.useSector ? RPF_ENTRY_FLAG_OFFSET_SHIFT9 : 0),
      isCompressed: Boolean(spec.isCompressed),
      uncompressedSize: spec.uncompressedSize ?? spec.payload.byteLength,
      compressedSize: spec.compressedSize ?? (spec.isCompressed ? spec.payload.byteLength : 0),
    })),
  ];

  const nameChunks = [];
  let namesSize = 0;
  for (const e of entries) {
    e.nameOffset = namesSize;
    const enc = utf8Encoder.encode(e.name);
    const chunk = new Uint8Array(enc.byteLength + 1);
    chunk.set(enc, 0);
    chunk[enc.byteLength] = 0;
    nameChunks.push(chunk);
    namesSize += chunk.byteLength;
  }

  const tocBytesLen = entries.length * RPF9_ENTRY_STRIDE;
  const headerAndIndex = new Uint8Array(RPF9_HEADER_SIZE + tocBytesLen + namesSize);
  const dv = new DataView(headerAndIndex.buffer);

  // Little-endian real RAGE FourCC "9FPR"
  headerAndIndex[0] = 0x39;
  headerAndIndex[1] = 0x46;
  headerAndIndex[2] = 0x50;
  headerAndIndex[3] = 0x52;
  dv.setUint32(4, entries.length, true);
  dv.setUint32(8, namesSize, true);
  dv.setUint32(12, RPF_ENCRYPTION_NONE, true);
  dv.setUint32(16, 0, true);
  dv.setUint32(20, 0, true);

  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const base = RPF9_HEADER_SIZE + i * RPF9_ENTRY_STRIDE;
    const w0 = (((e.flags & 0xff) << 24) | (e.nameOffset & 0x00ffffff)) >>> 0;
    dv.setUint32(base, w0, true);
    if (e.kind === 'directory') {
      dv.setUint32(base + 4, e.firstChildIndex, true);
      dv.setUint32(base + 8, e.childCount, true);
      dv.setUint32(base + 12, 0, true);
    } else {
      const useSector = (e.flags & RPF_ENTRY_FLAG_OFFSET_SHIFT9) !== 0;
      const offsetWord = useSector ? e.dataOffset / RPF_SECTOR_SIZE : e.dataOffset;
      assert.ok(Number.isSafeInteger(offsetWord) && offsetWord >= 0 && offsetWord <= 0xffffffff);
      dv.setUint32(base + 4, offsetWord, true);
      dv.setUint32(base + 8, e.uncompressedSize, true);
      dv.setUint32(base + 12, e.compressedSize, true);
    }
  }

  let nameCursor = RPF9_HEADER_SIZE + tocBytesLen;
  for (const chunk of nameChunks) {
    headerAndIndex.set(chunk, nameCursor);
    nameCursor += chunk.byteLength;
  }

  const readLog = [];
  const rangeReader = async (offset, length) => {
    readLog.push({ offset, length });
    assert.ok(Number.isSafeInteger(offset) && offset >= 0, `offset must be safe integer: ${offset}`);
    assert.ok(Number.isSafeInteger(length) && length >= 0, `length must be safe integer: ${length}`);
    if (offset + length <= headerAndIndex.byteLength) {
      return headerAndIndex.slice(offset, offset + length);
    }
    for (const spec of fileSpecs) {
      const end = spec.dataOffset + spec.payload.byteLength;
      if (offset >= spec.dataOffset && offset + length <= end) {
        const rel = offset - spec.dataOffset;
        return spec.payload.slice(rel, rel + length);
      }
    }
    throw new Error(`Unexpected virtual range read [${offset}..${offset + length}) in ${totalArchiveSize}-byte archive`);
  };

  return { rangeReader, readLog, totalArchiveSize };
}

function createMockWasmPrewarmMod() {
  const memory = new WebAssembly.Memory({ initial: 2 });
  let bump = 1024;
  const slots = [];
  const queue = [];
  const completeCalls = [];
  let inFlightCount = 0;

  const mod = {
    wasmMemory: memory,
    _malloc(size) {
      const n = Math.max(8, Math.ceil(Number(size) / 8) * 8);
      const off = bump;
      bump += n;
      return BigInt(off);
    },
    _free() {},
    _playgta6_prewarm_load_list(ptr, size) {
      const slice = new Uint8Array(memory.buffer, Number(ptr), Number(size)).slice();
      const parsed = parseWarmList(slice);
      if (!parsed.ok) return -1;
      for (const e of parsed.entries) {
        const id = slots.length + 1;
        slots.push({ id, kind: e.kind, key0: e.key0, key1: e.key1, state: 'queued' });
        queue.push(id);
      }
      return parsed.entries.length;
    },
    _playgta6_prewarm_take(ptr, max) {
      const off = Number(ptr);
      const reqMax = Number(max);
      const dv = new DataView(memory.buffer, off, reqMax * PREWARM_TASK_BYTES);
      let written = 0;
      while (written < reqMax && inFlightCount < 4 && queue.length > 0) {
        const id = queue.shift();
        const s = slots[id - 1];
        s.state = 'in_flight';
        inFlightCount += 1;
        const base = written * PREWARM_TASK_BYTES;
        dv.setUint32(base, s.id, true);
        dv.setUint32(base + 4, s.kind, true);
        dv.setBigUint64(base + 8, s.key0, true);
        dv.setBigUint64(base + 16, s.key1, true);
        written += 1;
      }
      return written;
    },
    _playgta6_prewarm_complete(id, ok, buildNs) {
      const taskId = Number(id);
      const okBool = Number(ok) !== 0;
      completeCalls.push({ id: taskId, ok: okBool, buildNs: BigInt(buildNs) });
      const s = slots[taskId - 1];
      if (!s || s.state !== 'in_flight') return 0;
      s.state = okBool ? 'done' : 'failed';
      inFlightCount -= 1;
      return 1;
    },
    _playgta6_prewarm_progress(ptr) {
      const dv = new DataView(memory.buffer, Number(ptr), PREWARM_PROGRESS_BYTES);
      dv.setUint32(0, slots.length, true);
      dv.setUint32(4, queue.length, true);
      dv.setUint32(8, inFlightCount, true);
      dv.setUint32(12, slots.filter((s) => s.state === 'done').length, true);
      dv.setUint32(16, slots.filter((s) => s.state === 'failed').length, true);
      dv.setUint32(20, 0, true);
      dv.setUint32(24, 0, true);
      dv.setUint32(28, 0, true);
      dv.setBigUint64(32, 0n, true);
      dv.setBigUint64(40, 0n, true);
    },
  };

  return { mod, completeCalls, slots };
}

// ============================================================================
// 1. rpf9_vfs.js: >4 GiB / >1 TiB archive offsets, detached buffers, TOC cache
// ============================================================================

test('rpf9_vfs: >2 GiB unshifted, >4 GiB and >1 TiB sector-shifted offsets stream byte-exact without 32-bit truncation', async () => {
  const payload25 = utf8Encoder.encode('DATA_AT_2.5_GIB_UNSHIFTED');
  const payload6 = utf8Encoder.encode('WORLD_CHUNK_AT_6_GIB_OFFSET_XYZ');
  const payload1T = utf8Encoder.encode('DEEP_ARCHIVE_ASSET_AT_1_TIB');

  const off25GiB = 2.5 * GiB; // > 2 GiB (tests signed i32 bit 31)
  const off6GiB = 6 * GiB; // > 4 GiB (tests u32 wraparound)
  const off1TiB = 1024 * GiB; // 1 TiB (tests 512-byte sector shift9)
  const totalSize = off1TiB + 1024 * 1024;

  const { rangeReader, readLog } = buildVirtualSparseRpf9(
    [
      { name: 'mid_25gib.bin', dataOffset: off25GiB, payload: payload25, useSector: false },
      { name: 'world_6gib.ydr', dataOffset: off6GiB, payload: payload6, useSector: true },
      { name: 'deep_1tib.ytd', dataOffset: off1TiB, payload: payload1T, useSector: true },
    ],
    totalSize,
  );

  const vfs = await RpfArchiveVfs.open(rangeReader, totalSize, { archivePath: 'x64_huge.rpf' });

  const st25 = vfs.stat('mid_25gib.bin');
  const st6 = vfs.stat('world_6gib.ydr');
  const st1T = vfs.stat('deep_1tib.ytd');
  assert.equal(st25.dataOffset, off25GiB);
  assert.equal(st6.dataOffset, off6GiB);
  assert.equal(st1T.dataOffset, off1TiB);

  const got25 = await vfs.readFileRange('mid_25gib.bin', 5, 10);
  assert.equal(new TextDecoder().decode(got25), 'AT_2.5_GIB');

  const got6 = await vfs.readFileRange('world_6gib.ydr', 6, 15);
  assert.equal(new TextDecoder().decode(got6), 'CHUNK_AT_6_GIB_');

  const got1T = await vfs.readFile('deep_1tib.ytd');
  assert.equal(new TextDecoder().decode(got1T), 'DEEP_ARCHIVE_ASSET_AT_1_TIB');

  // Verify exact 64-bit offsets were sent to the underlying range reader
  assert.ok(readLog.some((r) => r.offset === off25GiB + 5 && r.length === 10));
  assert.ok(readLog.some((r) => r.offset === off6GiB + 6 && r.length === 15));
  assert.ok(readLog.some((r) => r.offset === off1TiB && r.length === payload1T.byteLength));
});

test('rpf9_vfs: rejects detached ArrayBuffers, unsafe integer sizes/offsets, TOC cache size mismatches, and short compressed reads', async () => {
  // Detached buffer rejection
  const detachedBuf = detachArrayBuffer(new ArrayBuffer(64));
  assert.throws(
    () => rpf9VfsMod.parseRpfHeader(detachedBuf),
    (err) => err instanceof RpfFormatError && err.code === 'DETACHED_BUFFER',
  );
  const viewOnDetached = new Uint8Array(new ArrayBuffer(64));
  detachArrayBuffer(viewOnDetached.buffer);
  assert.throws(
    () => rpf9VfsMod.parseRpfHeader(viewOnDetached),
    (err) => err instanceof RpfFormatError && err.code === 'DETACHED_BUFFER',
  );

  // TOC cache must still validate totalSize and reject mismatched totalSize on cache hit
  const bufSmall = buildSyntheticRpf9Buffer([{ path: 'a.txt', data: 'hello' }]);
  const bufLarge = buildSyntheticRpf9Buffer([{ path: 'a.txt', data: 'hello world updated' }]);
  const tocCache = new RpfTocCache({ capacity: 4 });
  const v1 = await RpfArchiveVfs.open(
    async (o, l) => bufSmall.slice(o, o + l),
    bufSmall.byteLength,
    { tocCache, tocCacheKey: 'shared-key' },
  );
  assert.equal(v1.stat('a.txt').size, 5);

  // Invalid totalSize must throw SIZE_OVERFLOW even when key exists in tocCache
  await assert.rejects(
    () => RpfArchiveVfs.open(async (o, l) => bufSmall.slice(o, o + l), Number.MAX_SAFE_INTEGER + 1, {
      tocCache,
      tocCacheKey: 'shared-key',
    }),
    (err) => err instanceof RpfFormatError && err.code === 'SIZE_OVERFLOW',
  );

  // Different totalSize with same custom tocCacheKey must NOT return stale TOC
  const v2 = await RpfArchiveVfs.open(
    async (o, l) => bufLarge.slice(o, o + l),
    bufLarge.byteLength,
    { tocCache, tocCacheKey: 'shared-key' },
  );
  assert.equal(v2.stat('a.txt').size, 19);

  // Encrypted compressed entry must fail BEFORE issuing a network range read
  const compPayload = utf8Encoder.encode('COMPRESSED_BYTES');
  const encCompBuf = buildSyntheticRpf9Buffer(
    [
      {
        path: 'secret.dat',
        data: compPayload,
        isCompressed: true,
        isEncrypted: true,
        uncompressedSize: 32,
      },
    ],
    { encryptionTag: RPF_ENCRYPTION_NONE },
  );
  let rangeReadCount = 0;
  const encVfs = await RpfArchiveVfs.open(
    async (o, l) => {
      rangeReadCount += 1;
      return encCompBuf.slice(o, o + l);
    },
    encCompBuf.byteLength,
    { decompressEntry: (b) => b },
  );
  const readsAfterOpen = rangeReadCount;
  await assert.rejects(
    () => encVfs.readFile('secret.dat'),
    (err) => err instanceof EncryptedArchiveError && err.code === 'ENCRYPTED_ARCHIVE',
  );
  assert.equal(rangeReadCount, readsAfterOpen, 'must not issue Range read when decryptBlock is missing');

  // Truncated compressed read throws TRUNCATED_ARCHIVE cleanly
  const compBuf = buildSyntheticRpf9Buffer([
    { path: 'c.dat', data: compPayload, isCompressed: true, uncompressedSize: 32 },
  ]);
  const shortVfs = await RpfArchiveVfs.open(
    async (o, l) => (o === 0 || o === RPF9_HEADER_SIZE ? compBuf.slice(o, o + l) : new Uint8Array(2)),
    compBuf.byteLength,
    { decompressEntry: (b) => b },
  );
  await assert.rejects(
    () => shortVfs.readFile('c.dat'),
    (err) => err instanceof RpfFormatError && err.code === 'TRUNCATED_ARCHIVE',
  );

  // buildSyntheticRpf9Buffer rejects > u32 sizes instead of silent >>> 0 truncation
  assert.throws(
    () =>
      buildSyntheticRpf9Buffer([
        { path: 'huge.bin', data: new Uint8Array(4), uncompressedSize: 0x100000005 },
      ]),
    (err) => err instanceof RpfFormatError && err.code === 'SIZE_OVERFLOW',
  );
});

// ============================================================================
// 2. io_adaptive_slab.js: >4 GiB safety, 1-4 MiB DirectStorage promotion & LRU
// ============================================================================

test('io_adaptive_slab: safe >4 GiB / >1 TiB offsets, fast 1-4 MiB sequential promotion, and true LRU eviction', () => {
  const SLAB = 2 * MiB;
  const CHUNK = 64 * 1024;
  const policy = new AdaptiveSlabPolicy({ maxTrackedUrls: 3 });

  // >4 GiB & >1 TiB sequential 1 MiB DirectStorage reads promote on 2nd contiguous read (2 MiB total >= 1 slab)
  const hugeUrl = '/game/x64_world_10gib.rpf';
  const base6GiB = 6 * GiB;
  const t1 = policy.classifyRead(hugeUrl, base6GiB, 1 * MiB, SLAB, CHUNK);
  assert.equal(t1, 'chunk', 'isolated 1 MiB read stays chunk-tier to avoid 2x amplification');
  assert.equal(policy.isUrlInSlabTier(hugeUrl), false);

  const t2 = policy.classifyRead(hugeUrl, base6GiB + 1 * MiB, 1 * MiB, SLAB, CHUNK);
  assert.equal(t2, 'slab', '2nd contiguous 1 MiB DirectStorage read promotes immediately to slab tier');
  assert.equal(policy.isUrlInSlabTier(hugeUrl), true);

  // Sequential 4 MiB streaming at >1 TiB offset stays in slab tier cleanly
  const t3 = policy.classifyRead(hugeUrl, 1024 * GiB, 4 * MiB, SLAB, CHUNK);
  assert.equal(t3, 'slab', 'aligned 4 MiB read at 1 TiB offset routes cleanly to slab without 32-bit truncation');

  // Invalid / unsafe / negative / overflow ranges fall back safely to 'chunk' without polluting _urls
  assert.equal(policy.classifyRead('/game/bad.rpf', -1, 4096, SLAB, CHUNK), 'chunk');
  assert.equal(policy.classifyRead('/game/bad.rpf', Number.MAX_SAFE_INTEGER, 4096, SLAB, CHUNK), 'chunk');
  assert.equal(policy.classifyRead('/game/bad.rpf', NaN, 4096, SLAB, CHUNK), 'chunk');
  assert.equal(policy.classifyRead('/game/bad.rpf', 0, 0, SLAB, CHUNK), 'chunk');
  assert.equal(policy.classifyRead(null, 0, 4096, SLAB, CHUNK), 'chunk');
  assert.equal(policy.getStats().trackedUrls, 1, 'invalid range reads must not pollute tracked URL map');
  assert.equal(policy.getStats().invalidRangeReads, 5);

  // True LRU eviction: keep hugeUrl hot while probing cold URLs beyond maxTrackedUrls (3)
  const hotUrl = '/game/hot_city.rpf';
  policy.classifyRead(hotUrl, 0, 2 * MiB, SLAB, CHUNK);
  policy.classifyRead(hotUrl, 2 * MiB, 2 * MiB, SLAB, CHUNK);
  assert.equal(policy.isUrlInSlabTier(hotUrl), true);

  for (let i = 0; i < 8; i += 1) {
    // Touch hotUrl via observeHit so it stays MRU while cold URLs churn
    policy.observeHit(hotUrl, (4 + i) * 64 * 1024, 64 * 1024, CHUNK, SLAB);
    policy.classifyRead(`/game/cold_${i}.rpf`, 0, 16 * 1024, SLAB, CHUNK);
  }
  assert.equal(policy.isUrlInSlabTier(hotUrl), true, 'true LRU must preserve hot streaming archive over cold probes');
  assert.ok(policy.getStats().trackedUrls <= 3);
  assert.ok(policy.getStats().evictions >= 6);
  assert.equal(DEFAULT_MAX_TRACKED_URLS, 512);

  // delete() and resetStats()
  assert.equal(policy.delete(hotUrl), true);
  assert.equal(policy.isUrlInSlabTier(hotUrl), false);
  policy.resetStats();
  assert.equal(policy.getStats().evictions, 0);
  assert.equal(policy.getStats().invalidRangeReads, 0);
});

// ============================================================================
// 3. io_pgim_handoff.js: detached/resized buffers, tightened configure(), reset
// ============================================================================

test('io_pgim_handoff: guards detached & resized buffers, enforces tightened configure() bounds, and resets cleanly', () => {
  let now = 1000;
  const store = new PreloadedPgimHandoffStore({
    maxEntryBytes: 1024,
    maxTotalBytes: 2048,
    maxEntries: 4,
    ttlMs: 30000,
    nowFn: () => now,
  });

  // 1. Detached ArrayBuffer rejected on seed & header check
  const detached = buildValidPgimBytes(64);
  detachArrayBuffer(detached.buffer);
  assert.equal(isValidPgimHeaderPrefix(detached), false);
  assert.equal(
    store.seedExplicitBuffer({ url: '/boot/detached.pgim', buffer: detached.buffer }),
    false,
  );

  // 2. Buffer detached AFTER seeding is detected and cleaned up on peekSize & consume
  const live1 = buildValidPgimBytes(64);
  assert.equal(store.seedExplicitBuffer({ url: '/boot/a.pgim', buffer: live1.buffer }), true);
  assert.equal(store.peekSize('/boot/a.pgim'), 64);
  detachArrayBuffer(live1.buffer);
  assert.equal(store.peekSize('/boot/a.pgim'), null);
  assert.equal(store.getStats().activeBytes, 0);
  assert.equal(store.getStats().activeEntries, 0);

  const live2 = buildValidPgimBytes(64);
  assert.equal(store.seedExplicitBuffer({ url: '/boot/b.pgim', buffer: live2.buffer }), true);
  detachArrayBuffer(live2.buffer);
  assert.equal(store.consume('/boot/b.pgim'), null);
  assert.equal(store.getStats().activeBytes, 0);

  // 3. Resizable ArrayBuffer grown/shrunk after seeding is caught cleanly
  if (typeof ArrayBuffer.prototype.resize === 'function') {
    const rab = new ArrayBuffer(64, { maxByteLength: 256 });
    const src = buildValidPgimBytes(64);
    new Uint8Array(rab).set(src);
    if (store.seedExplicitBuffer({ url: '/boot/rab.pgim', buffer: rab })) {
      rab.resize(128);
      assert.equal(store.consume('/boot/rab.pgim'), null);
      assert.equal(store.getStats().activeBytes, 0);
    }
  }

  // 4. configure() tightening limits immediately evicts excess stored entries
  const e1 = buildValidPgimBytes(128);
  const e2 = buildValidPgimBytes(256);
  const e3 = buildValidPgimBytes(128);
  assert.equal(store.seedExplicitBuffer({ url: '/boot/e1.pgim', buffer: e1.buffer }), true);
  assert.equal(store.seedExplicitBuffer({ url: '/boot/e2.pgim', buffer: e2.buffer }), true);
  assert.equal(store.seedExplicitBuffer({ url: '/boot/e3.pgim', buffer: e3.buffer }), true);
  assert.equal(store.getStats().activeBytes, 512);

  // Lower maxEntryBytes to 128 -> e2 (256 bytes) must be evicted immediately
  store.configure({ maxEntryBytes: 128, maxTotalBytes: 128, maxEntries: 1 });
  assert.equal(store.getStats().activeEntries, 1);
  assert.equal(store.getStats().activeBytes, 128);
  assert.equal(store.peekSize('/boot/e2.pgim'), null);

  // 5. reset() and destroy() release memory and clear stats cleanly
  const freed = store.reset();
  assert.equal(freed, 128);
  assert.equal(store.getStats().activeEntries, 0);
  assert.equal(store.getStats().seeded, 0);
  store.destroy();
});

// ============================================================================
// 4. prewarm_bridge.js: detached buffers, timeout recovery, reset/device-lost, perfProfile
// ============================================================================

test('prewarm_bridge: rejects detached ArrayBuffers, enforces bounded store memory, and handles OPFS/IDB aborts', async () => {
  const valid = serializeWarmList([{ kind: PREWARM_KIND_COMPUTE, key0: 0x1234n }]);
  const detachedCopy = valid.slice();
  detachArrayBuffer(detachedCopy.buffer);

  assert.deepEqual(parseWarmList(detachedCopy), { ok: false, error: 'warm list buffer detached' });
  assert.deepEqual(parseWarmList(detachedCopy.buffer), { ok: false, error: 'warm list buffer detached' });

  // Bounded PrewarmListStore in-memory fallback (maxMemoryEntries = 2)
  const store = new PrewarmListStore({
    navigator: null,
    indexedDB: null,
    maxMemoryEntries: 2,
    maxMemoryBytes: 1024,
  });
  await store.save('k1', valid);
  await store.save('k2', valid);
  await store.save('k3', valid);
  assert.equal(await store.load('k1'), null, 'oldest memory entry must be evicted when cap exceeded');
  assert.ok(await store.load('k2'));
  assert.ok(await store.load('k3'));

  // OPFS write failure calls writable.abort()
  let abortCalled = false;
  const failingOpfsNav = {
    storage: {
      async getDirectory() {
        return {
          async getDirectoryHandle() {
            return {
              async getFileHandle() {
                return {
                  async createWritable() {
                    return {
                      async write() {
                        throw new Error('disk full');
                      },
                      async close() {},
                      async abort() {
                        abortCalled = true;
                      },
                    };
                  },
                };
              },
            };
          },
        };
      },
    },
  };
  const opfsStore = new PrewarmListStore({ navigator: failingOpfsNav, indexedDB: null });
  const saveRes = await opfsStore.save('k_abort', valid);
  assert.equal(abortCalled, true, 'OPFS writable.abort() must be called when write() throws');
  assert.equal(saveRes.ok, true);
  assert.equal(saveRes.backend, 'memory');

  // IndexedDB tx.onabort rejects cleanly instead of leaking an unsettled promise
  const abortingIdb = {
    open() {
      const req = {
        result: {
          objectStoreNames: { contains: () => true },
          close() {},
          transaction() {
            const tx = {
              error: new Error('aborted'),
              oncomplete: null,
              onerror: null,
              onabort: null,
              objectStore() {
                return {
                  get() {
                    const r = { onsuccess: null, onerror: null };
                    queueMicrotask(() => tx.onabort && tx.onabort());
                    return r;
                  },
                  delete() {
                    queueMicrotask(() => tx.onabort && tx.onabort());
                  },
                };
              },
            };
            return tx;
          },
        },
        onsuccess: null,
        onerror: null,
      };
      queueMicrotask(() => req.onsuccess && req.onsuccess());
      return req;
    },
  };
  const idbStore = new PrewarmListStore({ navigator: null, indexedDB: abortingIdb });
  assert.equal(await idbStore.load('missing'), null);
  assert.equal(await idbStore.clear('missing'), false);
});

test('attachPrewarmBridge: reset/detach never leak pending promises, timeout recovers hung compiles, and perfProfile tunes concurrency', async () => {
  const pendingResolvers = [];
  const replies = [];
  const bridge = attachPrewarmBridge(
    {},
    {
      maxInFlight: 1,
      maxQueueSize: 2,
      taskTimeoutMs: 25,
      postMessage: (m) => replies.push(m),
      buildTask: (task) =>
        new Promise((resolve) => {
          pendingResolvers.push({ task, resolve });
        }),
    },
  );

  // Launch 1 in-flight + 2 queued + 1 overflow (rejected immediately by maxQueueSize=2)
  const p1 = bridge.executeTask({ id: 1, kind: PREWARM_KIND_COMPUTE, key0: 0x11n });
  const p2 = bridge.executeTask({ id: 2, kind: PREWARM_KIND_COMPUTE, key0: 0x22n });
  const p3 = bridge.executeTask({ id: 3, kind: PREWARM_KIND_COMPUTE, key0: 0x33n });
  const pOverflow = await bridge.executeTask({ id: 4, kind: PREWARM_KIND_COMPUTE, key0: 0x44n });
  assert.equal(pOverflow.ok, false);
  assert.equal(pOverflow.error, 'prewarm queue full');
  assert.equal(bridge.getStats().inFlight, 1);
  assert.equal(bridge.getStats().queued, 2);

  // Device-lost reset() must immediately settle p1, p2, p3 (zero leaked promises!) and reset inFlight to 0
  bridge.reset();
  const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
  assert.equal(r1.ok, false);
  assert.equal(r1.error, 'prewarm bridge reset');
  assert.equal(r2.ok, false);
  assert.equal(r2.error, 'prewarm bridge reset');
  assert.equal(r3.ok, false);
  assert.equal(r3.error, 'prewarm bridge reset');
  assert.equal(bridge.getStats().inFlight, 0);
  assert.equal(bridge.getStats().queued, 0);

  // Late settlement of pre-reset task 1 must NOT corrupt post-reset state or emit a stale reply
  const repliesBeforeStale = replies.length;
  pendingResolvers[0].resolve({ ok: true, buildNs: 100 });
  await Promise.resolve();
  assert.equal(replies.length, repliesBeforeStale);
  assert.equal(bridge.getStats().inFlight, 0);

  // applyPerfProfile raises maxInFlight from 1 -> 3 (PERF_PROFILES.high.prewarmMaxInFlight)
  bridge.applyPerfProfile(PERF_PROFILES.high);
  assert.equal(bridge.getStats().maxInFlight, PERF_PROFILES.high.prewarmMaxInFlight);
  bridge.setMaxInFlight(99);
  assert.equal(bridge.getStats().maxInFlight, PREWARM_HARD_MAX_IN_FLIGHT);

  // Hung compile times out cleanly and frees the slot
  const pHung = bridge.executeTask({ id: 10, kind: PREWARM_KIND_GRAPHICS, key0: 0xa1n });
  const rHung = await pHung;
  assert.equal(rHung.ok, false);
  assert.equal(rHung.error, 'prewarm task timed out');
  assert.equal(bridge.getStats().inFlight, 0);
  assert.equal(bridge.getStats().timedOut, 1);

  bridge.detach();
});

test('PrewarmBridge: taskTimeoutMs recovers stuck worker tasks and reset() isolates stale promises', async () => {
  const rt = createMockWasmPrewarmMod();
  const posted = [];
  const bridge = new PrewarmBridge({
    module: rt.mod,
    maxInFlight: 1,
    taskTimeoutMs: 25,
    gpuWorker: {
      postMessage(msg) {
        posted.push(msg);
      },
    },
  });

  const warm = serializeWarmList([
    { kind: PREWARM_KIND_COMPUTE, key0: 0x101n },
    { kind: PREWARM_KIND_COMPUTE, key0: 0x202n },
  ]);
  assert.equal(bridge.loadWarmList(warm).queued, 2);

  // Start bridge: task 1 dispatches, worker never replies -> task 1 times out, reports failure, pumps task 2
  bridge.start();
  assert.equal(posted.length, 1);
  assert.equal(posted[0].type, PREWARM_MSG_REQUEST);
  assert.equal(posted[0].task.id, 1);

  for (let i = 0; i < 40 && rt.completeCalls.length < 1; i += 1) {
    await new Promise((r) => setTimeout(r, 15));
  }
  assert.ok(rt.completeCalls.some((c) => c.id === 1 && c.ok === false), 'timed-out task must report failure to Wasm');
  assert.equal(bridge.getDiagnostics().tasksTimedOut >= 1, true);
  assert.equal(posted.length, 2, 'timeout recovery must pump next queued task');

  // Complete task 2 normally
  bridge.handleWorkerMessage({ type: PREWARM_MSG_RESULT, id: 2, ok: true, buildNs: 500_000 });
  assert.equal(bridge.inFlightCount, 0);
  assert.ok(rt.completeCalls.some((c) => c.id === 2 && c.ok === true));

  // applyPerfProfile updates maxInFlight cleanly
  bridge.applyPerfProfile(PERF_PROFILES.balanced);
  assert.equal(bridge.maxInFlight, 2);
  bridge.destroy();
});

// ============================================================================
// 5. perf_profile.js: lossless quality & safe numeric/concurrency sanitization
// ============================================================================

test('perf_profile: enforces 100% lossless presets and rejects bogus coercions / extreme concurrency overrides', () => {
  // All presets preserve 100% full visual/audio quality with monotonically scaling budgets
  assert.equal(PERF_PROFILES.low.textureMipCap, 0);
  assert.equal(PERF_PROFILES.balanced.textureMipCap, 0);
  assert.equal(PERF_PROFILES.high.textureMipCap, 0);
  assert.equal(PERF_PROFILES.low.dprCap, null);
  assert.equal(PERF_PROFILES.balanced.dprCap, null);
  assert.equal(PERF_PROFILES.high.dprCap, null);
  assert.equal(PERF_PROFILES.low.preserveFullQuality, true);
  assert.equal(PERF_PROFILES.balanced.preserveFullQuality, true);
  assert.equal(PERF_PROFILES.high.preserveFullQuality, true);

  assert.ok(PERF_PROFILES.low.ioSlabCacheBytes < PERF_PROFILES.balanced.ioSlabCacheBytes);
  assert.ok(PERF_PROFILES.balanced.ioSlabCacheBytes < PERF_PROFILES.high.ioSlabCacheBytes);
  assert.ok(PERF_PROFILES.low.ioMaxConcurrentLanes < PERF_PROFILES.balanced.ioMaxConcurrentLanes);
  assert.ok(PERF_PROFILES.balanced.ioMaxConcurrentLanes < PERF_PROFILES.high.ioMaxConcurrentLanes);
  assert.ok(PERF_PROFILES.low.prewarmMaxInFlight < PERF_PROFILES.balanced.prewarmMaxInFlight);
  assert.ok(PERF_PROFILES.balanced.prewarmMaxInFlight < PERF_PROFILES.high.prewarmMaxInFlight);

  // Bogus boolean / empty-string / array / unsafe-integer inputs must NOT coerce to 0 or 1
  const sanitized = resolvePerfProfile({
    preset: 'high',
    deviceMemoryGb: true, // previously coerced to 1 -> false low!
    hardwareConcurrency: '', // previously coerced to 0
    ioMaxConcurrentLanes: true, // previously coerced to 1!
    rtPoolMaxIdleFrames: '', // previously coerced to 0!
    rtPoolMaxBytes: 1e30, // non-safe integer!
    textureMipCap: false,
    prewarmMaxInFlight: 999, // clamped to <= 4
    shaderCompileConcurrency: 999, // clamped to <= 16
    gcDeferFrames: 999, // clamped to <= 16
  });
  assert.equal(sanitized.ioMaxConcurrentLanes, PERF_PROFILES.high.ioMaxConcurrentLanes);
  assert.equal(sanitized.rtPoolMaxIdleFrames, PERF_PROFILES.high.rtPoolMaxIdleFrames);
  assert.equal(sanitized.rtPoolMaxBytes, PERF_PROFILES.high.rtPoolMaxBytes);
  assert.equal(sanitized.textureMipCap, 0);
  assert.equal(sanitized.hardware.deviceMemoryGb, null);
  assert.equal(sanitized.prewarmMaxInFlight, 4);
  assert.equal(sanitized.shaderCompileConcurrency, 16);
  assert.equal(sanitized.gcDeferFrames, 16);

  // Overflowing display dimensions return null instead of Infinity
  assert.equal(computeDisplayNativeBounds({ screenWidth: 1e308, screenHeight: 1080, devicePixelRatio: 10 }), null);
  assert.equal(computeDisplayNativeBounds({ screenWidth: true, screenHeight: 1080 }), null);
});

// ============================================================================
// 6. Classic Web Worker VM dual compatibility (importScripts + globalThis)
// ============================================================================

test('all 5 hardened worker modules load cleanly twice via importScripts in a classic Web Worker VM', () => {
  const files = [
    ['perf_profile.js', 'PlayGta6PerfProfile'],
    ['io_adaptive_slab.js', 'PlayGta6IoAdaptiveSlab'],
    ['io_pgim_handoff.js', 'PlayGta6IoPgimHandoff'],
    ['prewarm_bridge.js', 'PlayGta6PrewarmBridge'],
    ['rpf9_vfs.js', 'PlayGta6Rpf9Vfs'],
  ];

  const sandbox = {
    console,
    TextDecoder,
    TextEncoder,
    URL,
    URLSearchParams,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    performance,
    structuredClone,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const src = fs.readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };

  assert.doesNotThrow(() => {
    for (const [file] of files) {
      ctx.importScripts(`./${file}`);
      ctx.importScripts(`./${file}`);
    }
  });

  for (const [, globalName] of files) {
    assert.ok(ctx[globalName] && typeof ctx[globalName] === 'object', `expected globalThis.${globalName}`);
  }

  // Smoke exercise inside the classic Worker VM
  const policy = new ctx.PlayGta6IoAdaptiveSlab.AdaptiveSlabPolicy({ maxTrackedUrls: 4 });
  assert.equal(policy.classifyRead('/game/x64a.rpf', 6 * GiB, 2 * MiB, 2 * MiB, 64 * 1024), 'slab');

  const prof = ctx.PlayGta6PerfProfile.resolvePerfProfile({ preset: 'balanced' });
  assert.equal(prof.preserveFullQuality, true);
  assert.equal(prof.textureMipCap, 0);

  const handoff = new ctx.PlayGta6IoPgimHandoff.PreloadedPgimHandoffStore();
  assert.equal(handoff.getStats().activeEntries, 0);
  handoff.destroy();

  const warm = ctx.PlayGta6PrewarmBridge.serializeWarmList([{ kind: 1, key0: 0x42n }]);
  assert.equal(ctx.PlayGta6PrewarmBridge.parseWarmList(warm).ok, true);

  const synthetic = ctx.PlayGta6Rpf9Vfs.buildSyntheticRpf9Buffer([{ path: 'boot/test.bin', data: 'ok' }]);
  assert.equal(ctx.PlayGta6Rpf9Vfs.parseRpfHeader(synthetic).version, 9);
});
