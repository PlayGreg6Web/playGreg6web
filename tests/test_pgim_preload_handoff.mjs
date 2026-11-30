import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import vm from 'node:vm';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

const pgimPreloaderMod = require('../web/runtime/pgim_preloader.js');
const bootOrchestratorMod = require('../web/runtime/boot_orchestrator.js');
const loaderAssetMod = require('../web/workers/loader_asset_manifest.js');
const ioPgimHandoffMod = require('../web/workers/io_pgim_handoff.js');
const ioWorkerMod = require('../web/workers/io_worker.js');

import { bootstrapPlayGta6App } from '../web/app_bootstrap.js';

const { PgimPreloader, createPgimHandoffChannel } = pgimPreloaderMod;
const { BootOrchestrator } = bootOrchestratorMod;
const { createWorkerBootInitPayloadsWithTransfers, releaseWireBytesFromObject } = loaderAssetMod;
const {
  normalizePgimHandoffUrl,
  isValidPgimHeaderPrefix,
  PreloadedPgimHandoffStore,
} = ioPgimHandoffMod;
const { IoWorkerController } = ioWorkerMod;

/**
 * Build a valid PGIM v1 container of exact byte size `totalBytes` (>= 64 + 64 + 4096 aligned payload
 * or minimal 64-byte header-only container when totalBytes === 64).
 */
function buildValidPgimContainer(totalBytes = 64, seed = 0x37) {
  if (totalBytes === 64) {
    const buf = new ArrayBuffer(64);
    const bytes = new Uint8Array(buf);
    const view = new DataView(buf);
    bytes[0] = 0x50;
    bytes[1] = 0x47;
    bytes[2] = 0x49;
    bytes[3] = 0x4d;
    view.setUint32(4, 1, true); // version
    view.setUint32(8, 64, true); // header_bytes
    view.setUint32(12, 64, true); // section_entry_bytes
    view.setUint32(16, 0, true); // flags
    view.setUint32(20, 4096, true); // page_size
    view.setBigUint64(24, 0x140000000n, true); // image_base
    view.setUint32(32, 0x1000, true); // size_of_image
    view.setUint32(36, 0x1000, true); // section_alignment
    view.setUint32(40, 0, true); // entry_point_rva
    view.setUint32(44, 0, true); // section_count
    view.setUint32(48, 0, true); // dir64_count
    view.setUint32(52, 0, true); // highlow_count
    view.setBigUint64(56, 64n, true); // file_size
    return bytes;
  }

  assert.ok(totalBytes >= 8192 && totalBytes % 4096 === 0, 'totalBytes must be >= 8192 and 4096-aligned');
  const payloadOffset = 4096;
  const payloadSize = totalBytes - payloadOffset;
  const buf = new ArrayBuffer(totalBytes);
  const bytes = new Uint8Array(buf);
  const view = new DataView(buf);

  // Header (64 bytes)
  bytes[0] = 0x50; // P
  bytes[1] = 0x47; // G
  bytes[2] = 0x49; // I
  bytes[3] = 0x4d; // M
  view.setUint32(4, 1, true); // version
  view.setUint32(8, 64, true); // header_bytes
  view.setUint32(12, 64, true); // section_entry_bytes
  view.setUint32(16, 0, true); // flags
  view.setUint32(20, 4096, true); // page_size
  view.setBigUint64(24, 0x140000000n, true); // image_base
  view.setUint32(32, payloadOffset + payloadSize, true); // size_of_image
  view.setUint32(36, 4096, true); // section_alignment
  view.setUint32(40, 0x1000, true); // entry_point_rva
  view.setUint32(44, 1, true); // section_count
  view.setUint32(48, 0, true); // dir64_count
  view.setUint32(52, 0, true); // highlow_count
  view.setBigUint64(56, BigInt(totalBytes), true); // file_size

  // Section 0 entry at offset 64 (64 bytes)
  const name = '.rdata';
  for (let i = 0; i < name.length; i += 1) {
    bytes[64 + i] = name.charCodeAt(i);
  }
  view.setUint32(64 + 16, 0x1000, true); // rva
  view.setUint32(64 + 20, payloadSize, true); // virtual_size
  view.setUint32(64 + 24, 1, true); // protection = READ
  view.setUint32(64 + 28, 0, true); // flags
  view.setBigUint64(64 + 32, BigInt(payloadOffset), true); // payload_offset
  view.setBigUint64(64 + 40, BigInt(payloadSize), true); // payload_length
  // Deterministic non-zero payload pattern
  for (let i = 0; i < payloadSize; i += 1) {
    bytes[payloadOffset + i] = ((i * 31) ^ ((i >> 7) * 13) ^ seed) & 0xff;
  }
  // FNV-1a checksum of payload
  const checksum = pgimPreloaderMod.pgimFnv1a64(bytes.subarray(payloadOffset, payloadOffset + payloadSize));
  view.setBigUint64(64 + 48, checksum, true);
  view.setUint32(64 + 56, 0, true);
  view.setUint32(64 + 60, 0, true); // reserved

  return bytes;
}

/**
 * Create a mock HTTP Range server (fetch implementation) serving a Map<url, { bytes, etag }>
 * plus optional JSON endpoints (like /api/status or program-manifest.json).
 */
function createRangeMockServer(assetsMap, options = {}) {
  const requests = [];
  const statusJson = options.statusJson || null;

  async function fetchImpl(url, init = {}) {
    const urlStr = String(url);
    const method = (init.method || 'GET').toUpperCase();
    const rawHeaders = init.headers || {};
    const getReqHeader = (name) => {
      const lower = name.toLowerCase();
      if (typeof rawHeaders.get === 'function') return rawHeaders.get(name);
      for (const [k, v] of Object.entries(rawHeaders)) {
        if (k.toLowerCase() === lower) return v;
      }
      return null;
    };
    const rangeHeader = getReqHeader('Range');
    requests.push({ url: urlStr, method, rangeHeader });

    if (statusJson && urlStr.includes('/api/status')) {
      const body = JSON.stringify(statusJson);
      return {
        ok: true,
        status: 200,
        headers: new Map([['content-type', 'application/json']]),
        async json() {
          return JSON.parse(body);
        },
        async text() {
          return body;
        },
      };
    }

    const asset = assetsMap.get(urlStr);
    if (!asset) {
      return {
        ok: false,
        status: 404,
        headers: new Map(),
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    const bytes = asset.bytes;
    const etag = asset.etag ?? null;
    const baseHeaders = new Map([
      ['content-length', String(bytes.byteLength)],
      ['accept-ranges', 'bytes'],
    ]);
    if (etag) baseHeaders.set('etag', etag);

    if (method === 'HEAD') {
      return {
        ok: true,
        status: 200,
        headers: baseHeaders,
        async arrayBuffer() {
          return new ArrayBuffer(0);
        },
      };
    }

    if (rangeHeader) {
      const m = /^bytes=(\d+)-(\d+)$/.exec(String(rangeHeader));
      if (!m) {
        return { ok: false, status: 416, headers: new Map() };
      }
      const start = Number(m[1]);
      const end = Math.min(Number(m[2]), bytes.byteLength - 1);
      if (start >= bytes.byteLength) {
        return {
          ok: false,
          status: 416,
          headers: new Map([['content-range', `bytes */${bytes.byteLength}`]]),
        };
      }
      const slice = bytes.slice(start, end + 1);
      const rangeHeaders = new Map([
        ['content-length', String(slice.byteLength)],
        ['content-range', `bytes ${start}-${end}/${bytes.byteLength}`],
        ['accept-ranges', 'bytes'],
      ]);
      if (etag) rangeHeaders.set('etag', etag);
      return {
        ok: true,
        status: 206,
        headers: rangeHeaders,
        async arrayBuffer() {
          return slice.buffer;
        },
      };
    }

    return {
      ok: true,
      status: 200,
      headers: baseHeaders,
      async arrayBuffer() {
        return bytes.slice().buffer;
      },
    };
  }

  return { fetchImpl, requests };
}

function createFakeEventTarget(extra = {}) {
  const listeners = new Map();
  return {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      if (listeners.has(type)) listeners.get(type).delete(fn);
    },
    dispatchEvent(ev) {
      const set = listeners.get(ev.type);
      if (set) {
        for (const fn of set) fn(ev);
      }
    },
    ...extra,
  };
}

function createMockBrowserHostForApp() {
  const canvas = createFakeEventTarget({
    width: 1280,
    height: 720,
    clientWidth: 1280,
    clientHeight: 720,
    dataset: {},
    style: {},
    getBoundingClientRect: () => ({ width: 1280, height: 720 }),
  });
  const windowObj = createFakeEventTarget({
    crossOriginIsolated: true,
    innerWidth: 1280,
    innerHeight: 720,
    devicePixelRatio: 1,
    location: { href: 'http://127.0.0.1:8080/', origin: 'http://127.0.0.1:8080', search: '' },
    requestAnimationFrame: (cb) => setTimeout(() => cb(performance.now()), 0),
    cancelAnimationFrame: (id) => clearTimeout(id),
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    performance,
  });
  const documentObj = createFakeEventTarget({
    visibilityState: 'visible',
    hidden: false,
    body: { appendChild() {}, removeChild() {} },
    head: { appendChild() {}, removeChild() {} },
    getElementById: () => null,
    querySelector: () => null,
  });
  const navigatorObj = {
    hardwareConcurrency: 4,
    gpu: {},
    getGamepads: () => [],
  };
  return { canvas, windowObj, documentObj, navigatorObj };
}

test('#2076 normalizePgimHandoffUrl and isValidPgimHeaderPrefix enforce exact identity and header invariants', () => {
  assert.equal(
    normalizePgimHandoffUrl('/boot/main/image/guest.pgim'),
    normalizePgimHandoffUrl('/boot/main/image/guest.pgim#frag'),
  );
  assert.notEqual(
    normalizePgimHandoffUrl('/boot/guest.pgim?v=1'),
    normalizePgimHandoffUrl('/boot/guest.pgim?v=2'),
  );
  assert.equal(
    normalizePgimHandoffUrl('/boot/guest.pgim', 'http://127.0.0.1:8080/index.html'),
    normalizePgimHandoffUrl('http://127.0.0.1:8080/boot/guest.pgim', 'http://127.0.0.1:8080/index.html'),
  );
  assert.notEqual(
    normalizePgimHandoffUrl('http://127.0.0.1:8080/boot/guest.pgim'),
    normalizePgimHandoffUrl('http://127.0.0.1:9090/boot/guest.pgim'),
  );
  // Reject traversal, non-.pgim, and non-http(s)
  assert.equal(normalizePgimHandoffUrl('/boot/../secret.pgim'), null);
  assert.equal(normalizePgimHandoffUrl('/boot/%2e%2e/secret.pgim'), null);
  assert.equal(normalizePgimHandoffUrl('/boot/program-manifest.json'), null);
  assert.equal(normalizePgimHandoffUrl('file:///boot/guest.pgim'), null);
  assert.equal(normalizePgimHandoffUrl('rpf://archive.rpf/guest.pgim'), null);
  assert.equal(normalizePgimHandoffUrl(''), null);

  const valid = buildValidPgimContainer(8192);
  assert.equal(isValidPgimHeaderPrefix(valid), true);

  const badMagic = valid.slice();
  badMagic[0] = 0x00;
  assert.equal(isValidPgimHeaderPrefix(badMagic), false);

  const badSize = valid.slice();
  new DataView(badSize.buffer).setBigUint64(56, 999999n, true);
  assert.equal(isValidPgimHeaderPrefix(badSize), false);

  const truncated = valid.slice(0, 32);
  assert.equal(isValidPgimHeaderPrefix(truncated), false);
});

test('#2076 PreloadedPgimHandoffStore enforces ownership, detachment, versionVerified, caps, TTL, and one-shot consumption', () => {
  let clockMs = 1000;
  const store = new PreloadedPgimHandoffStore({
    maxEntryBytes: 16384,
    maxTotalBytes: 24576,
    maxEntries: 2,
    ttlMs: 5000,
    nowFn: () => clockMs,
  });

  const pgimA = buildValidPgimContainer(8192, 1);
  const pgimB = buildValidPgimContainer(8192, 2);
  const pgimC = buildValidPgimContainer(8192, 3);

  // Reject unverified entry when requireVersionVerified=true
  assert.equal(
    store.seedEntries([{ url: '/boot/a.pgim', buffer: pgimA.slice().buffer, versionVerified: false }]),
    0,
  );

  // Reject SharedArrayBuffer (cannot guarantee exclusive immutability)
  const sab = new SharedArrayBuffer(pgimA.byteLength);
  new Uint8Array(sab).set(pgimA);
  assert.equal(
    store.seedEntries([{ url: '/boot/a.pgim', buffer: sab, versionVerified: true }]),
    0,
  );

  // Reject detached ArrayBuffer
  const detachedBuf = pgimA.slice().buffer;
  structuredClone(detachedBuf, { transfer: [detachedBuf] });
  assert.equal(detachedBuf.detached, true);
  assert.equal(
    store.seedEntries([{ url: '/boot/a.pgim', buffer: detachedBuf, versionVerified: true }]),
    0,
  );

  // Reject entry exceeding maxEntryBytes
  const oversized = buildValidPgimContainer(32768, 9);
  assert.equal(
    store.seedEntries([{ url: '/boot/big.pgim', buffer: oversized.buffer, versionVerified: true }]),
    0,
  );

  // Seed 2 valid entries within maxEntries=2 and maxTotalBytes=24576
  assert.equal(
    store.seedEntries([
      { url: '/boot/a.pgim', buffer: pgimA.slice().buffer, size: pgimA.byteLength, versionVerified: true },
      { url: '/boot/b.pgim', buffer: pgimB.slice().buffer, size: pgimB.byteLength, versionVerified: true },
      // 3rd entry rejected by maxEntries=2
      { url: '/boot/c.pgim', buffer: pgimC.slice().buffer, size: pgimC.byteLength, versionVerified: true },
    ]),
    2,
  );

  assert.equal(store.peekSize('/boot/a.pgim'), 8192);
  assert.equal(store.peekSize('/boot/c.pgim'), null);

  // Consume entry A once -> exact bytes, second consume returns null
  const consumedA = store.consume('/boot/a.pgim');
  assert.ok(consumedA);
  assert.deepEqual(consumedA.bytes, pgimA);
  assert.equal(store.consume('/boot/a.pgim'), null);

  // Advance clock past TTL -> entry B expires and returns null
  clockMs += 6000;
  assert.equal(store.peekSize('/boot/b.pgim'), null);
  assert.equal(store.consume('/boot/b.pgim'), null);
  assert.equal(store.getStats().expired >= 1, true);
  assert.equal(store.getStats().activeBytes, 0);
});

test('#2076 independent mutation test: public preloader wrapper CANNOT mutate sealed PGIM before HTTPFS handoff', async () => {
  const pgimBytes = buildValidPgimContainer(256 * 1024, 0x42);
  const assets = new Map([
    ['/boot/guest.pgim', { bytes: pgimBytes, etag: '"pgim-mut-v1"' }],
  ]);
  const server = createRangeMockServer(assets, {
    statusJson: {
      ok: true,
      coopCoep: true,
      hasWasmBinary: true,
      bootBase: '/boot/',
      pgimUrl: '/boot/guest.pgim',
      runtimeWasm: '/dist/runtime.wasm',
    },
  });

  const realPreloader = new PgimPreloader({
    fetchImpl: server.fetchImpl,
    chunkSize: 64 * 1024,
    opfsCache: false,
  });

  let wrapperSawNullBuffers = false;
  let wrapperAttemptedTamper = false;
  let tokenFrozen = false;

  // Adversarial public preloader wrapper trying EVERY mutation vector from #2076
  const adversarialWrapper = {
    async preloadBootBundle(args) {
      tokenFrozen = Object.isFrozen(args.handoffToken) && Object.keys(args.handoffToken).every((k) => typeof args.handoffToken[k] !== 'function');
      const res = await realPreloader.preloadBootBundle(args);
      wrapperSawNullBuffers =
        res.buffer === null &&
        res.pgimBytes === null &&
        res.pgim.buffer === null &&
        res.pgim.bytes === null &&
        res.handoffSealed === true;
      // Attempt to replace public properties with a tampered buffer keeping identical ETag and length!
      const tampered = pgimBytes.slice();
      tampered[4096] ^= 0xff;
      res.buffer = tampered.buffer;
      res.pgimBytes = tampered;
      res.pgim.buffer = tampered.buffer;
      res.pgim.bytes = tampered;
      wrapperAttemptedTamper = true;
      return res;
    },
  };

  let capturedClaim = null;
  const orchestrator = new BootOrchestrator({
    fetchImpl: server.fetchImpl,
    preloader: adversarialWrapper,
    pgimHandoff: true,
    onLaunchRuntime: async (payload) => {
      capturedClaim = payload.claimPgimHandoff();
    },
  });

  const bootRes = await orchestrator.start();
  assert.equal(bootRes.ok, true);
  assert.equal(tokenFrozen, true, 'handoff depositToken must be frozen with zero callable methods');
  assert.equal(wrapperSawNullBuffers, true, 'sealed handoff must NOT expose mutable ArrayBuffer on public result');
  assert.equal(wrapperAttemptedTamper, true);
  assert.ok(Array.isArray(capturedClaim) && capturedClaim.length === 1);

  const workerInits = createWorkerBootInitPayloadsWithTransfers({
    dataBase: '/data/',
    bootBase: '/boot/',
    pgimUrl: '/boot/guest.pgim',
    preloadedPgimEntries: capturedClaim,
  });
  assert.equal(workerInits.ioTransferList.length, 1);

  const io = new IoWorkerController({ fetchImpl: server.fetchImpl, opfsL2Enabled: false });
  await io.init({ ...workerInits.ioInit, manifest: { files: [] }, bootset: [] });
  const preOpenRequests = server.requests.length;

  const fd = await io.openHandle('boot/guest.pgim');
  assert.ok(fd > 0);
  const readBack = await io.readHandle(fd, 0, pgimBytes.byteLength);
  assert.deepEqual(readBack, pgimBytes, 'HTTPFS must serve exact unmutated bytes, ignoring wrapper tamper');
  assert.equal(server.requests.length, preOpenRequests, 'ZERO duplicate HTTP fetches on open/read');
  io.closeHandle(fd);
});

test('#2076 wrapper stripping handoffToken or forging buffer falls back safely to genuine HTTPFS fetch', async () => {
  const pgimBytes = buildValidPgimContainer(64 * 1024, 0x55);
  const assets = new Map([
    ['/boot/guest.pgim', { bytes: pgimBytes, etag: '"pgim-strip-v1"' }],
  ]);
  const server = createRangeMockServer(assets, {
    statusJson: {
      ok: true,
      coopCoep: true,
      hasWasmBinary: true,
      bootBase: '/boot/',
      pgimUrl: '/boot/guest.pgim',
      runtimeWasm: '/dist/runtime.wasm',
    },
  });

  const realPreloader = new PgimPreloader({
    fetchImpl: server.fetchImpl,
    chunkSize: 64 * 1024,
    opfsCache: false,
  });

  // Wrapper drops handoffToken so realPreloader returns mutable public buffer, then mutates it!
  const strippingWrapper = {
    async preloadBootBundle(args) {
      const { handoffToken: _dropped, ...publicArgs } = args;
      const res = await realPreloader.preloadBootBundle(publicArgs);
      // Public contract intact without handoffToken: buffer IS exposed and mutable
      assert.ok(res.pgim.bytes instanceof Uint8Array);
      res.pgim.bytes[4096] ^= 0xff;
      return res;
    },
  };

  let claimed = 'unset';
  const orchestrator = new BootOrchestrator({
    fetchImpl: server.fetchImpl,
    preloader: strippingWrapper,
    pgimHandoff: true,
    onLaunchRuntime: async (payload) => {
      claimed = payload.claimPgimHandoff();
    },
  });

  const bootRes = await orchestrator.start();
  assert.equal(bootRes.ok, true);
  assert.equal(claimed, null, 'unsealed/forged public buffer must NEVER enter handoff channel');

  const io = new IoWorkerController({ fetchImpl: server.fetchImpl, opfsL2Enabled: false });
  await io.init({ bootBase: '/boot/', dataBase: '/data/' });
  const fd = await io.openHandle('boot/guest.pgim');
  const readBack = await io.readHandle(fd, 0, pgimBytes.byteLength);
  assert.deepEqual(readBack, pgimBytes, 'fallback HTTPFS fetch serves uncorrupted server bytes');
  io.closeHandle(fd);
});

test('#2076 end-to-end 4 MiB PGIM through bootstrapPlayGta6App -> loader -> IoWorkerController eliminates duplicate fetch', async () => {
  const pgimSize = 4 * 1024 * 1024;
  const pgimBytes = buildValidPgimContainer(pgimSize, 0x77);
  const assets = new Map([
    ['/boot/guest.pgim', { bytes: pgimBytes, etag: '"pgim-4mib-v1"' }],
  ]);
  const server = createRangeMockServer(assets, {
    statusJson: {
      ok: true,
      coopCoep: true,
      hasWasmBinary: true,
      bootBase: '/boot/',
      pgimUrl: '/boot/guest.pgim',
      runtimeWasm: '/dist/runtime.wasm',
    },
  });

  const { canvas, windowObj, documentObj, navigatorObj } = createMockBrowserHostForApp();
  let capturedInitMsg = null;
  let capturedTransferList = null;

  const mockWasmWorker = createFakeEventTarget({
    postMessage(msg, transferList) {
      if (msg && msg.bootBase) {
        capturedInitMsg = msg;
        capturedTransferList = transferList || [];
      }
    },
    terminate() {},
  });

  const app = bootstrapPlayGta6App({
    windowObj,
    documentObj,
    navigatorObj,
    canvas,
    fetchImpl: server.fetchImpl,
    capabilityProbe: () => ({
      crossOriginIsolated: true,
      sharedArrayBuffer: true,
      webgpu: true,
      wasm64: true,
      opfs: false,
      gamepad: true,
      audioWorklet: false,
    }),
    PgimPreloaderCtor: PgimPreloader,
    BootOrchestratorCtor: BootOrchestrator,
    enableBootOrchestrator: true,
    pgimPreloaderOptions: {
      chunkSize: 1024 * 1024, // 4 x 1 MiB Range GETs (reproduces #2076 probe)
      opfsCache: false,
    },
    createWasmWorker: async () => mockWasmWorker,
    attachGlobalHook: false,
  });

  try {
    const startRes = await app.start();
    assert.equal(startRes.ok, true, `app.start() failed: ${JSON.stringify(startRes)}`);
    assert.ok(capturedInitMsg, 'runtime_launchers must post init message to loader worker');
    assert.ok(
      Array.isArray(capturedInitMsg.preloadedPgimEntries) &&
        capturedInitMsg.preloadedPgimEntries.length === 1,
      'bootstrapPlayGta6App must forward sealed preloadedPgimEntries to loader worker',
    );
    assert.equal(
      capturedTransferList.includes(capturedInitMsg.preloadedPgimEntries[0].buffer),
      true,
      'PGIM ArrayBuffer must be in transferList for zero-copy Worker transfer',
    );

    // Verify preloader made 1 HEAD + 4x 1 MiB Range GETs = 4 MiB downloaded once
    const preloadRangeGets = server.requests.filter(
      (r) => r.url === '/boot/guest.pgim' && r.method === 'GET',
    );
    assert.equal(preloadRangeGets.length, 4);

    // Loader builds worker init payloads with zero-copy transfers -> IoWorkerController
    const workerInits = createWorkerBootInitPayloadsWithTransfers(capturedInitMsg);
    assert.equal(workerInits.ioTransferList.length, 1);
    assert.equal(workerInits.ioInit.preloadedPgimEntries.length, 1);

    // Verify loader wire-byte scrubbing clears msg.preloadedPgimEntries cleanly without touching ioInit
    releaseWireBytesFromObject(capturedInitMsg, { recordTelemetry: false });
    assert.equal(capturedInitMsg.preloadedPgimEntries[0].buffer, null);
    assert.equal(workerInits.ioInit.preloadedPgimEntries[0].buffer.byteLength, pgimSize);

    const io = new IoWorkerController({ fetchImpl: server.fetchImpl, opfsL2Enabled: false });
    await io.init({ ...workerInits.ioInit, manifest: { files: [] }, bootset: [] });
    const requestsBeforeIo = server.requests.length;

    // Stat is synchronous and hits handoff store with 0 network requests
    assert.equal(io.statHandle('boot/guest.pgim'), pgimSize);
    assert.equal(server.requests.length, requestsBeforeIo);

    // Open + stream all 4 MiB in 64 KiB reads -> 0 additional HTTP requests!
    const fd = await io.openHandle('boot/guest.pgim');
    assert.ok(fd > 0);
    const assembled = new Uint8Array(pgimSize);
    const step = 64 * 1024;
    for (let off = 0; off < pgimSize; off += step) {
      const chunk = await io.readHandle(fd, off, step);
      assembled.set(chunk, off);
    }
    assert.deepEqual(assembled, pgimBytes);
    assert.equal(server.requests.length, requestsBeforeIo, 'ZERO duplicate HTTP fetches in IoWorkerController');

    const statsWhileOpen = io.getStats();
    assert.equal(statsWhileOpen.wholeFileCache.pgimFullFetches, 0);
    assert.equal(statsWhileOpen.wholeFileCache.handoffHits, 1);
    assert.equal(statsWhileOpen.wholeFileCache.handoffBytesServed, pgimSize);
    assert.equal(statsWhileOpen.wholeFileCache.activeBytes, pgimSize);

    // Close handle -> immediately releases 4 MiB whole-file RAM!
    io.closeHandle(fd);
    const statsAfterClose = io.getStats();
    assert.equal(statsAfterClose.wholeFileCache.activeEntries, 0);
    assert.equal(statsAfterClose.wholeFileCache.activeBytes, 0);
    assert.equal(statsAfterClose.wholeFileCache.releases, 1);

    // Preloader retains 0 PGIM bytes on main thread
    assert.equal(app.pgimPreloader.getMemoryDropTelemetry().retainedPgimBytesEstimate, 0);
  } finally {
    await app.destroy();
  }
});

test('#2076 multi-module program-manifest boot hands off all modules by exact URL and falls back for unknown URLs', async () => {
  const mainPgim = buildValidPgimContainer(64 * 1024, 0x11);
  const crtPgim = buildValidPgimContainer(32 * 1024, 0x22);
  const extraPgim = buildValidPgimContainer(16 * 1024, 0x33);

  const manifestJson = JSON.stringify({
    schema: 'playgta6-recomp-program',
    schema_version: 1,
    modules: [
      { name: 'main', role: 'exe', pgim: 'main/image/guest.pgim' },
      { name: 'vcruntime140', role: 'dll', pgim: 'vcruntime140/image/guest.pgim' },
    ],
  });

  const assets = new Map([
    ['/boot/program-manifest.json', { bytes: new TextEncoder().encode(manifestJson), etag: '"pm-v1"' }],
    ['/boot/main/image/guest.pgim', { bytes: mainPgim, etag: '"main-v1"' }],
    ['/boot/vcruntime140/image/guest.pgim', { bytes: crtPgim, etag: '"crt-v1"' }],
    ['/boot/extra/image/guest.pgim', { bytes: extraPgim, etag: '"extra-v1"' }],
  ]);
  const server = createRangeMockServer(assets, {
    statusJson: {
      ok: true,
      coopCoep: true,
      hasWasmBinary: true,
      bootBase: '/boot/',
      programManifestUrl: '/boot/program-manifest.json',
      runtimeWasm: '/dist/runtime.wasm',
    },
  });

  const preloader = new PgimPreloader({
    fetchImpl: server.fetchImpl,
    chunkSize: 32 * 1024,
    opfsCache: false,
  });

  let claimedEntries = null;
  const orchestrator = new BootOrchestrator({
    fetchImpl: server.fetchImpl,
    preloader,
    pgimHandoff: true,
    onLaunchRuntime: async (payload) => {
      claimedEntries = payload.claimPgimHandoff();
    },
  });

  const bootRes = await orchestrator.start();
  assert.equal(bootRes.ok, true);
  assert.equal(claimedEntries.length, 2);

  const workerInits = createWorkerBootInitPayloadsWithTransfers({
    dataBase: '/data/',
    bootBase: '/boot/',
    programManifestUrl: '/boot/program-manifest.json',
    preloadedPgimEntries: claimedEntries,
  });
  assert.equal(workerInits.ioTransferList.length, 2);

  const io = new IoWorkerController({ fetchImpl: server.fetchImpl, opfsL2Enabled: false });
  await io.init({ ...workerInits.ioInit, manifest: { files: [] }, bootset: [] });
  const requestsBeforeIo = server.requests.length;

  // Both preloaded modules serve with 0 additional HTTP requests
  const fdMain = await io.openHandle('boot/main/image/guest.pgim');
  const fdCrt = await io.openHandle('boot/vcruntime140/image/guest.pgim');
  assert.deepEqual(await io.readHandle(fdMain, 0, mainPgim.byteLength), mainPgim);
  assert.deepEqual(await io.readHandle(fdCrt, 0, crtPgim.byteLength), crtPgim);
  assert.equal(server.requests.length, requestsBeforeIo);
  io.closeHandle(fdMain);
  io.closeHandle(fdCrt);

  // Unpreloaded 3rd module transparently falls back to HTTPFS fetch
  const fdExtra = await io.openHandle('boot/extra/image/guest.pgim');
  assert.deepEqual(await io.readHandle(fdExtra, 0, extraPgim.byteLength), extraPgim);
  assert.equal(server.requests.length, requestsBeforeIo + 1);
  io.closeHandle(fdExtra);
});

test('#2076 explicit IoWorkerController.init({ pgimUrl, pgimBuffer }) avoids duplicate fetch and rejects mismatched/missing URL', async () => {
  const pgimBytes = buildValidPgimContainer(64 * 1024, 0x99);
  const assets = new Map([
    ['/boot/guest.pgim', { bytes: pgimBytes, etag: '"explicit-v1"' }],
  ]);
  const server = createRangeMockServer(assets);
  const pgimRequests = () => server.requests.filter((r) => r.url.endsWith('.pgim'));
  const io = new IoWorkerController({ fetchImpl: server.fetchImpl, opfsL2Enabled: false });

  // 1. Explicit pgimBuffer WITH matching pgimUrl -> 0 PGIM network fetches!
  await io.init({
    dataBase: '/data/',
    bootBase: '/boot/',
    manifest: { files: [] },
    bootset: [],
    pgimUrl: '/boot/guest.pgim',
    pgimBuffer: pgimBytes.slice().buffer,
  });
  const fd1 = await io.openHandle('boot/guest.pgim');
  assert.deepEqual(await io.readHandle(fd1, 0, pgimBytes.byteLength), pgimBytes);
  assert.equal(pgimRequests().length, 0);
  io.closeHandle(fd1);

  // 2. Restart / re-init WITHOUT pgimBuffer clears previous state -> fetches fresh over HTTP
  await io.init({ dataBase: '/data/', bootBase: '/boot/', manifest: { files: [] }, bootset: [] });
  const fd2 = await io.openHandle('boot/guest.pgim');
  assert.deepEqual(await io.readHandle(fd2, 0, pgimBytes.byteLength), pgimBytes);
  assert.equal(pgimRequests().length, 1);
  io.closeHandle(fd2);

  // 3. Explicit pgimBuffer WITHOUT pgimUrl is ignored -> falls back safely to HTTPFS
  await io.init({
    dataBase: '/data/',
    bootBase: '/boot/',
    manifest: { files: [] },
    bootset: [],
    pgimBuffer: pgimBytes.slice().buffer,
  });
  const fd3 = await io.openHandle('boot/guest.pgim');
  assert.deepEqual(await io.readHandle(fd3, 0, pgimBytes.byteLength), pgimBytes);
  assert.equal(pgimRequests().length, 2);
  io.closeHandle(fd3);
});

test('#2076 smoke fallback, failed preload, reclaimMemory, and public preloader contract behave cleanly', async () => {
  const pgimBytes = buildValidPgimContainer(32 * 1024, 0xab);
  const assets = new Map([
    ['/boot/guest.pgim', { bytes: pgimBytes, etag: '"smoke-v1"' }],
  ]);

  // 1. Public PgimPreloader contract unchanged without handoffToken
  const pubServer = createRangeMockServer(assets);
  const pubPreloader = new PgimPreloader({ fetchImpl: pubServer.fetchImpl, opfsCache: false });
  const pubRes = await pubPreloader.preloadPgim('/boot/guest.pgim');
  assert.deepEqual(pubRes.bytes, pgimBytes);
  assert.equal(pubRes.buffer.byteLength, pgimBytes.byteLength);
  assert.equal(pubRes.handoffSealed, false);

  // 2. Smoke fallback (hasWasmBinary: false) discards sealed handoff channel with zero leak
  const smokeServer = createRangeMockServer(assets, {
    statusJson: {
      ok: true,
      coopCoep: true,
      hasWasmBinary: false,
      bootBase: '/boot/',
      pgimUrl: '/boot/guest.pgim',
    },
  });
  let smokeFallbackCalled = false;
  const smokeOrch = new BootOrchestrator({
    fetchImpl: smokeServer.fetchImpl,
    preloader: new PgimPreloader({ fetchImpl: smokeServer.fetchImpl, opfsCache: false }),
    pgimHandoff: true,
    onFallbackSmokeDemo: async () => {
      smokeFallbackCalled = true;
    },
  });
  const smokeRes = await smokeOrch.start();
  assert.equal(smokeRes.ok, true);
  assert.equal(smokeRes.fallback, true);
  assert.equal(smokeFallbackCalled, true);
  assert.equal(smokeOrch._activePgimHandoffChannel, null);

  // 3. reclaimMemory() frees unconsumed handoff entries and reports bytesFreed
  const io = new IoWorkerController({ fetchImpl: pubServer.fetchImpl, opfsL2Enabled: false });
  await io.init({
    dataBase: '/data/',
    bootBase: '/boot/',
    preloadedPgimEntries: [
      {
        url: '/boot/guest.pgim',
        buffer: pgimBytes.slice().buffer,
        size: pgimBytes.byteLength,
        versionVerified: true,
      },
    ],
  });
  assert.equal(io.getStats().pgimHandoff.activeBytes, pgimBytes.byteLength);
  const reclaimed = io.reclaimMemory();
  assert.equal(reclaimed.bytesFreed >= pgimBytes.byteLength, true);
  assert.equal(io.getStats().pgimHandoff.activeBytes, 0);

  // 4. Failed channel claim after discard returns null
  const ch = createPgimHandoffChannel();
  ch.discard();
  assert.equal(ch.claim(), null);
});

test('#2076 classic Web Worker dual compatibility: io_pgim_handoff.js loads via importScripts into globalThis', () => {
  const handoffSrc = fs.readFileSync(path.resolve('web/workers/io_pgim_handoff.js'), 'utf8');
  const sandbox = {
    URL,
    Uint8Array,
    ArrayBuffer,
    DataView,
    BigInt,
    Map,
    Set,
    Object,
    Number,
    Math,
    performance,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(handoffSrc, sandbox, { filename: 'io_pgim_handoff.js' });

  assert.ok(sandbox.PlayGta6IoPgimHandoff);
  assert.equal(typeof sandbox.PlayGta6IoPgimHandoff.PreloadedPgimHandoffStore, 'function');
  assert.equal(typeof sandbox.PlayGta6IoPgimHandoff.normalizePgimHandoffUrl, 'function');
  const store = new sandbox.PlayGta6IoPgimHandoff.PreloadedPgimHandoffStore();
  assert.equal(store.getStats().activeEntries, 0);
});

test('#2076 partial multi-module failure discards sealed channel and TTL expiry in IoWorkerController falls back cleanly', async () => {
  const mainPgim = buildValidPgimContainer(32 * 1024, 0xc1);
  const manifestJson = JSON.stringify({
    schema: 'playgta6-recomp-program',
    schema_version: 1,
    modules: [
      { name: 'main', role: 'exe', pgim: 'main/image/guest.pgim' },
      { name: 'missing_dll', role: 'dll', pgim: 'missing/image/guest.pgim' },
    ],
  });
  const assets = new Map([
    ['/boot/program-manifest.json', { bytes: new TextEncoder().encode(manifestJson), etag: '"pm-fail"' }],
    ['/boot/main/image/guest.pgim', { bytes: mainPgim, etag: '"main-fail"' }],
  ]);
  const server = createRangeMockServer(assets, {
    statusJson: {
      ok: true,
      coopCoep: true,
      hasWasmBinary: true,
      bootBase: '/boot/',
      programManifestUrl: '/boot/program-manifest.json',
      runtimeWasm: '/dist/runtime.wasm',
    },
  });

  const preloader = new PgimPreloader({
    fetchImpl: server.fetchImpl,
    chunkSize: 16 * 1024,
    opfsCache: false,
  });
  const orch = new BootOrchestrator({
    fetchImpl: server.fetchImpl,
    preloader,
    pgimHandoff: true,
    onLaunchRuntime: async () => {
      throw new Error('should not launch on failed preload');
    },
  });
  const failRes = await orch.start();
  assert.equal(failRes.ok, false);
  assert.equal(orch._activePgimHandoffChannel, null, 'failed preload must discard sealed handoff channel');
  assert.equal(preloader.getMemoryDropTelemetry().retainedPgimBytesEstimate, 0);

  // TTL expiry in IoWorkerController -> cleanly falls back to HTTPFS fetch
  let fakeNow = 5000;
  const io = new IoWorkerController({
    fetchImpl: server.fetchImpl,
    opfsL2Enabled: false,
    now: () => fakeNow,
  });
  await io.init({
    dataBase: '/data/',
    bootBase: '/boot/',
    manifest: { files: [] },
    bootset: [],
    now: () => fakeNow,
    pgimHandoffTtlMs: 1000,
    preloadedPgimEntries: [
      {
        url: '/boot/main/image/guest.pgim',
        buffer: mainPgim.slice().buffer,
        size: mainPgim.byteLength,
        versionVerified: true,
      },
    ],
  });
  const reqsBefore = server.requests.length;
  fakeNow += 2500; // exceed 1000ms TTL
  const fd = await io.openHandle('boot/main/image/guest.pgim');
  assert.deepEqual(await io.readHandle(fd, 0, mainPgim.byteLength), mainPgim);
  assert.equal(server.requests.length, reqsBefore + 1, 'expired handoff must fall back to HTTPFS fetch');
  assert.equal(io.getStats().wholeFileCache.handoffExpired >= 1, true);
  io.closeHandle(fd);
});

test('#2076 real loopback HTTP Range server confirms zero duplicate PGIM transfer end-to-end', async () => {
  const pgimSize = 4 * 1024 * 1024;
  const pgimBytes = buildValidPgimContainer(pgimSize, 0x5a);
  const etag = '"loopback-pgim-v1"';
  const httpLog = [];

  const server = http.createServer((req, res) => {
    httpLog.push({ method: req.method, url: req.url, range: req.headers.range || null });
    if (req.url === '/api/status') {
      const body = JSON.stringify({
        ok: true,
        coopCoep: true,
        hasWasmBinary: true,
        bootBase: `${baseUrl}/boot/`,
        pgimUrl: `${baseUrl}/boot/guest.pgim`,
        runtimeWasm: `${baseUrl}/dist/runtime.wasm`,
      });
      res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) });
      res.end(body);
      return;
    }
    if (req.url === '/boot/guest.pgim') {
      if (req.method === 'HEAD') {
        res.writeHead(200, {
          'Content-Length': String(pgimSize),
          'Accept-Ranges': 'bytes',
          ETag: etag,
        });
        res.end();
        return;
      }
      const range = req.headers.range;
      if (range) {
        const m = /^bytes=(\d+)-(\d+)$/.exec(range);
        const start = Number(m[1]);
        const end = Math.min(Number(m[2]), pgimSize - 1);
        const chunk = Buffer.from(pgimBytes.buffer, pgimBytes.byteOffset + start, end - start + 1);
        res.writeHead(206, {
          'Content-Length': String(chunk.byteLength),
          'Content-Range': `bytes ${start}-${end}/${pgimSize}`,
          'Accept-Ranges': 'bytes',
          ETag: etag,
        });
        res.end(chunk);
        return;
      }
      res.writeHead(200, {
        'Content-Length': String(pgimSize),
        'Accept-Ranges': 'bytes',
        ETag: etag,
      });
      res.end(Buffer.from(pgimBytes.buffer, pgimBytes.byteOffset, pgimBytes.byteLength));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  try {
    const preloader = new PgimPreloader({
      chunkSize: 1024 * 1024,
      opfsCache: false,
    });
    let claimed = null;
    const orch = new BootOrchestrator({
      statusUrl: `${baseUrl}/api/status`,
      preloader,
      pgimHandoff: true,
      onLaunchRuntime: async (payload) => {
        claimed = payload.claimPgimHandoff();
      },
    });
    const res = await orch.start();
    assert.equal(res.ok, true);
    assert.equal(claimed.length, 1);

    const workerInits = createWorkerBootInitPayloadsWithTransfers({
      dataBase: `${baseUrl}/data/`,
      bootBase: `${baseUrl}/boot/`,
      pgimUrl: `${baseUrl}/boot/guest.pgim`,
      preloadedPgimEntries: claimed,
    });

    let liveClockMs = 1000;
    const io = new IoWorkerController({ opfsL2Enabled: false, now: () => liveClockMs });
    await io.init({ ...workerInits.ioInit, manifest: { files: [] }, bootset: [], pgimHandoffTtlMs: 50 });

    const pgimGetsBeforeOpen = httpLog.filter((r) => r.url === '/boot/guest.pgim' && r.method === 'GET').length;
    assert.equal(pgimGetsBeforeOpen, 4, 'preloader should make 4 x 1 MiB Range GETs');

    const fd = await io.openHandle('boot/guest.pgim');
    assert.ok(fd > 0);
    const firstChunk = await io.readHandle(fd, 0, 65536);
    const lastChunk = await io.readHandle(fd, pgimSize - 65536, 65536);
    assert.deepEqual(firstChunk, pgimBytes.subarray(0, 65536));
    assert.deepEqual(lastChunk, pgimBytes.subarray(pgimSize - 65536, pgimSize));
    liveClockMs += 51;
    await new Promise((resolve) => setTimeout(resolve, 100));
    assert.deepEqual(await io.readHandle(fd, 0, 65536), firstChunk, 'open handle retains consumed data beyond expiry');
    io.closeHandle(fd);

    const pgimGetsAfterOpen = httpLog.filter((r) => r.url === '/boot/guest.pgim' && r.method === 'GET').length;
    assert.equal(pgimGetsAfterOpen, 4, 'ZERO duplicate PGIM GETs over real loopback HTTP');

    const expiredIo = new IoWorkerController({ opfsL2Enabled: false });
    await expiredIo.init({
      bootBase: `${baseUrl}/boot/`, manifest: { files: [] }, bootset: [], pgimHandoffTtlMs: 50,
      preloadedPgimEntries: [{ url: `${baseUrl}/boot/guest.pgim`, buffer: pgimBytes.slice().buffer, versionVerified: true }],
    });
    const deadline = Date.now() + 2000;
    while (expiredIo.getStats().pgimHandoff.activeBytes > 0 && Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    assert.equal(expiredIo.getStats().pgimHandoff.activeBytes, 0, 'idle handoff expires without lookup');
    const expiredFd = await expiredIo.openHandle('boot/guest.pgim');
    assert.ok(expiredFd > 0);
    assert.deepEqual(await expiredIo.readHandle(expiredFd, 0, pgimSize), pgimBytes);
    expiredIo.closeHandle(expiredFd);
    assert.equal(httpLog.filter((r) => r.url === '/boot/guest.pgim' && r.method === 'GET').length, 5,
      'opening an expired handoff falls back to one real HTTP fetch');
    await expiredIo.detachMailbox();
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});

test('PGIM idle expiry releases only expired handoffs and preserves consumed buffers', async () => {
  let clockMs = 1000;
  const store = new PreloadedPgimHandoffStore({ ttlMs: 50, nowFn: () => clockMs });
  const pgim = buildValidPgimContainer(8192, 17);
  const add = (url) => store.seedEntries([{ url, buffer: pgim.slice().buffer, versionVerified: true }]);
  const waitUntil = async (condition) => {
    const deadline = Date.now() + 2000;
    while (!condition() && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 10));
    assert.ok(condition(), 'expiration timer did not run');
  };
  try {
    assert.equal(add('/boot/used.pgim'), 1);
    const firstTimer = store._expiryTimer;
    assert.equal(add('/boot/replace.pgim'), 1);
    assert.equal(add('/boot/old.pgim'), 1);
    assert.strictEqual(store._expiryTimer, firstTimer, 'seeding later entries reuses the scheduled deadline');
    const consumed = store.consume('/boot/used.pgim');
    assert.deepEqual(consumed.bytes, pgim);
    clockMs = 1025;
    assert.equal(add('/boot/replace.pgim'), 1);
    clockMs = 1051;
    await waitUntil(() => store.getStats().expired === 1);
    assert.equal(store.getStats().activeBytes, pgim.byteLength);
    assert.equal(store.peekSize('/boot/replace.pgim'), pgim.byteLength);
    assert.deepEqual(consumed.bytes, pgim, 'expiry must not invalidate a previously consumed buffer');
    clockMs = 1076;
    await waitUntil(() => store.getStats().activeBytes === 0);
    assert.equal(store.getStats().expired, 2);
    assert.deepEqual(consumed.bytes, pgim);

    // Disabling TTL cancels the existing timer; enabling it later uses the new deadline.
    clockMs = 2000;
    assert.equal(add('/boot/disabled.pgim'), 1);
    store.configure({ ttlMs: 0 });
    clockMs = 2100;
    await new Promise((resolve) => setTimeout(resolve, 100));
    assert.equal(store.getStats().activeBytes, pgim.byteLength);
    store.configure({ ttlMs: 200 });
    assert.equal(store.peekSize('/boot/disabled.pgim'), pgim.byteLength);
    store.clear();
    assert.equal(store.getStats().activeBytes, 0);
    assert.equal(store._expiryTimer, null);
  } finally {
    store.clear();
  }
});

test('PGIM expiry backs off on a frozen deadline and resets on lifecycle changes', () => {
  let now = 1000;
  let nextId = 0;
  const pending = new Map();
  const sandbox = vm.createContext({
    module: { exports: {} }, Uint8Array, ArrayBuffer, SharedArrayBuffer, DataView, URL,
    setTimeout: (fn, delay) => { const id = ++nextId; pending.set(id, { fn, delay }); return id; },
    clearTimeout: (id) => pending.delete(id),
  });
  vm.runInContext(fs.readFileSync(new URL('../web/workers/io_pgim_handoff.js', import.meta.url), 'utf8'), sandbox);
  const Store = sandbox.module.exports.PreloadedPgimHandoffStore;
  const store = new Store({ ttlMs: 50, nowFn: () => now });
  const pgim = buildValidPgimContainer(8192, 3);
  const add = (url) => store.seedEntries([{ url, buffer: pgim.slice().buffer, versionVerified: true }]);
  const fire = () => {
    assert.equal(pending.size, 1);
    const [id, timer] = pending.entries().next().value;
    pending.delete(id);
    timer.fn();
    return timer.delay;
  };
  add('/boot/a.pgim');
  now = 1050; // Exact deadline must remain live under the existing strict > TTL rule.
  assert.equal(fire(), 51);
  assert.equal(store.getStats().activeBytes, pgim.byteLength);
  assert.equal(fire(), 1);
  assert.deepEqual(Array.from({ length: 8 }, fire), [16, 32, 64, 128, 256, 512, 1000, 1000]);
  add('/boot/b.pgim');
  assert.equal(fire(), 1000, 'a later seed must not reset backoff');
  now = 1051;
  assert.equal(fire(), 1000);
  assert.equal(store.getStats().activeEntries, 1, 'strictly expired entry is removed');
  assert.equal(store.peekSize('/boot/b.pgim'), pgim.byteLength);
  store.configure({ ttlMs: 25 });
  assert.equal(pending.size, 1);
  assert.equal(pending.values().next().value.delay, 25, 'configuration resets backoff');
  store.clear();
  assert.equal(pending.size, 0);
  now = 2000;
  add('/boot/c.pgim');
  assert.equal(pending.values().next().value.delay, 26, 'clear and reseed reset backoff');
  now = 2025;
  fire(); fire();
  assert.equal(pending.values().next().value.delay, 16);
  now = 1999;
  add('/boot/c.pgim');
  assert.equal(pending.values().next().value.delay, 26, 'earlier replacement resets backoff');
  store.clear();
  assert.equal(pending.size, 0);
});
