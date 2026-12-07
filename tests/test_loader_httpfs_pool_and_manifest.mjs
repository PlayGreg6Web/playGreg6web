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

const LOADER_PATH = path.join(repoRoot, 'web/loader.js');
const ASSET_MANIFEST_PATH = path.join(repoRoot, 'web/workers/loader_asset_manifest.js');
const MAILBOX_PATH = path.join(repoRoot, 'web/workers/httpfs_mailbox.js');
const assetManifest = require('../web/workers/loader_asset_manifest.js');
const mailboxMod = require('../web/workers/httpfs_mailbox.js');
const ioRangeCacheMod = require('../web/workers/io_range_cache.js');

const { createHttpfsMailboxBuffer, createHttpfsMailboxPool } = mailboxMod;

function createMockBroadcastBus() {
  const channels = new Map();
  class BusBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.closed = false;
      this.onmessage = null;
      if (!channels.has(name)) {
        channels.set(name, new Set());
      }
      channels.get(name).add(this);
    }
    postMessage(data) {
      if (this.closed) return;
      for (const peer of Array.from(channels.get(this.name) || [])) {
        if (peer !== this && !peer.closed && typeof peer.onmessage === 'function') {
          peer.onmessage({ data });
        }
      }
    }
    close() {
      this.closed = true;
      const set = channels.get(this.name);
      if (set) set.delete(this);
    }
  }
  return {
    BusBroadcastChannel,
    openCount(name) {
      const set = channels.get(name);
      return set ? set.size : 0;
    },
  };
}

function createBaseVmGlobals(overrides = {}) {
  const base = {
    console: { log() {}, warn() {}, error() {} },
    Uint8Array,
    Int32Array,
    Uint32Array,
    Float32Array,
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
    Proxy,
    Symbol,
    WebAssembly,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    indexedDB: null,
    fetch: async () => ({ ok: false, status: 404 }),
    ...overrides,
  };
  if (!base.self) base.self = base;
  base.globalThis = base;
  return base;
}

/**
 * Loads `web/loader.js` in a bare VM where `loader_wasm_imports.js` is intentionally
 * blocked so `PlayGta6Loader.bootstrapEmscriptenPthreadWorker` and
 * `PlayGta6Loader.isPthreadBootstrapControlMessage` exercise the inline implementations
 * in `web/loader.js` (the exact code path used by real browser `em-pthread-*` workers).
 */
function loadInlineLoaderVm() {
  const vmGlobals = createBaseVmGlobals({
    importScripts(scriptPath) {
      if (
        scriptPath.includes('loader_wasm_imports.js') ||
        scriptPath.includes('loader_env_helpers.js')
      ) {
        throw new Error(`blocked for inline test: ${scriptPath}`);
      }
      const resolved = path.resolve(repoRoot, 'web', scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), ctx, { filename: resolved });
    },
  });
  const ctx = vm.createContext(vmGlobals);
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), ctx, { filename: LOADER_PATH });
  return ctx.PlayGta6Loader;
}

// ---------------------------------------------------------------------------
// 1. Inline bootstrapEmscriptenPthreadWorker multi-lane pool + fallback
// ---------------------------------------------------------------------------

test('web/loader.js inline bootstrapEmscriptenPthreadWorker attaches __playgta6_httpfs_sabs pool, prevents downgrades, and cleans up', () => {
  const inlineLoader = loadInlineLoaderVm();
  const pool8 = createHttpfsMailboxPool(8, 1024);

  const createdPoolClients = [];
  const destroyedClients = [];
  class MockPoolClient {
    constructor(sabs, opts) {
      this.sabs = sabs;
      this.preferredLane = opts ? opts.preferredLane : 0;
      this.destroyed = false;
      createdPoolClients.push(this);
    }
    stat() {
      return 1234;
    }
    destroy() {
      this.destroyed = true;
      destroyedClients.push(this);
    }
  }
  class MockSingleClient {
    constructor(sab) {
      this.sab = sab;
      this.destroyed = false;
    }
    destroy() {
      this.destroyed = true;
      destroyedClients.push(this);
    }
  }

  const bus = createMockBroadcastBus();
  const listeners = [];
  let stoppedCount = 0;
  const scope = {
    name: 'em-pthread-2',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    WebAssembly: { Instance: WebAssembly.Instance },
    addEventListener(type, fn) {
      if (type === 'message') listeners.push(fn);
    },
    removeEventListener(type, fn) {
      const idx = listeners.indexOf(fn);
      if (idx >= 0) listeners.splice(idx, 1);
    },
  };

  const handle = inlineLoader.bootstrapEmscriptenPthreadWorker({
    scope,
    importScriptsFn: () => {},
    BroadcastChannelCtor: bus.BusBroadcastChannel,
    httpfsMailboxApi: {
      HttpfsMailboxClient: MockSingleClient,
      HttpfsMailboxSyncPoolClient: MockPoolClient,
    },
  });

  // Channel opens while waiting for SAB.
  assert.equal(bus.openCount(inlineLoader.PTHREAD_HTTPFS_SAB_CHANNEL_NAME), 1);

  // Deliver full 8-SAB pool + preferredLane = 3 via Worker.postMessage.
  for (const fn of listeners.slice()) {
    fn({
      data: {
        __playgta6_httpfs_sab: pool8[0],
        __playgta6_httpfs_lane_sab: pool8[3],
        __playgta6_httpfs_lane: 3,
        __playgta6_httpfs_sabs: pool8,
      },
      stopImmediatePropagation() {
        stoppedCount += 1;
      },
    });
  }

  assert.equal(stoppedCount, 1);
  assert.equal(handle.hasHttpfsSab(), true);
  assert.equal(handle.getHttpfsSab(), pool8[3]);
  assert.deepEqual(Array.from(handle.getHttpfsSabs()), pool8);
  assert.ok(handle.getHttpfsClient() instanceof MockPoolClient);
  assert.equal(handle.getHttpfsClient().preferredLane, 3);
  assert.equal(bus.openCount(inlineLoader.PTHREAD_HTTPFS_SAB_CHANNEL_NAME), 0);
  assert.equal(createdPoolClients.length, 1);

  // Re-delivering identical pool + lane must deduplicate (no new client, no destroy).
  const activeClient = handle.getHttpfsClient();
  for (const fn of listeners.slice()) {
    fn({
      data: {
        __playgta6_httpfs_sabs: pool8.slice(),
        __playgta6_httpfs_lane: 3,
      },
      stopImmediatePropagation() {},
    });
  }
  assert.strictEqual(handle.getHttpfsClient(), activeClient);
  assert.equal(createdPoolClients.length, 1);
  assert.equal(activeClient.destroyed, false);

  // Late single-SAB message MUST NOT downgrade the attached 8-lane pool.
  for (const fn of listeners.slice()) {
    fn({
      data: { __playgta6_httpfs_sab: pool8[0] },
      stopImmediatePropagation() {},
    });
  }
  assert.strictEqual(handle.getHttpfsClient(), activeClient);
  assert.equal(activeClient.destroyed, false);

  // Cleanup destroys the pool client and clears all references.
  handle.cleanup();
  assert.equal(activeClient.destroyed, true);
  assert.equal(handle.hasHttpfsSab(), false);
  assert.equal(handle.getHttpfsSab(), null);
  assert.deepEqual(Array.from(handle.getHttpfsSabs()), []);
  assert.equal(handle.getHttpfsClient(), null);
  assert.equal(listeners.length, 0);
});

test('web/loader.js inline bootstrap supports direct options, BroadcastChannel pool delivery, supportsLanePool, and legacy single-SAB fallback', () => {
  const inlineLoader = loadInlineLoaderVm();
  const pool8 = createHttpfsMailboxPool(8, 512);
  const bus = createMockBroadcastBus();

  // A. Direct options.httpfsMailboxSabs attaches immediately without opening BroadcastChannel.
  const directCtorCalls = [];
  class SupportsPoolClient {
    constructor(sabs, opts) {
      this.sabs = sabs;
      this.preferredLane = opts ? opts.preferredLane : 0;
      directCtorCalls.push({ sabs, opts });
    }
    destroy() {}
  }
  SupportsPoolClient.supportsLanePool = true;

  const directHandle = inlineLoader.bootstrapEmscriptenPthreadWorker({
    scope: { name: 'em-pthread-direct', WebAssembly: { Instance: WebAssembly.Instance } },
    importScriptsFn: () => {},
    BroadcastChannelCtor: bus.BusBroadcastChannel,
    httpfsMailboxSabs: pool8,
    httpfsPreferredLane: 6,
    httpfsMailboxApi: { HttpfsMailboxClient: SupportsPoolClient },
  });
  assert.equal(bus.openCount(inlineLoader.PTHREAD_HTTPFS_SAB_CHANNEL_NAME), 0);
  assert.equal(directHandle.getHttpfsSab(), pool8[6]);
  assert.deepEqual(Array.from(directHandle.getHttpfsSabs()), pool8);
  assert.equal(directHandle.getHttpfsClient().preferredLane, 6);
  directHandle.cleanup();

  // B. BroadcastChannel fallback recovers preferredLane from msg.lane or msg.sab index.
  const bcHandle = inlineLoader.bootstrapEmscriptenPthreadWorker({
    scope: { name: 'em-pthread-bc', WebAssembly: { Instance: WebAssembly.Instance } },
    importScriptsFn: () => {},
    BroadcastChannelCtor: bus.BusBroadcastChannel,
    httpfsMailboxApi: { HttpfsMailboxClient: SupportsPoolClient },
  });
  const sender = new bus.BusBroadcastChannel(inlineLoader.PTHREAD_HTTPFS_SAB_CHANNEL_NAME);
  sender.postMessage({ type: 'httpfs-sab', sab: pool8[4], sabs: pool8 });
  assert.equal(bcHandle.getHttpfsSab(), pool8[4]);
  assert.equal(bcHandle.getHttpfsClient().preferredLane, 4);
  assert.equal(bcHandle.channels.httpfs, null);
  sender.close();
  bcHandle.cleanup();

  // C. Pre-PR #2833 / legacy single-SAB HttpfsMailboxClient gracefully receives single preferred SAB.
  const legacyReceived = [];
  class LegacySingleClient {
    constructor(sab) {
      legacyReceived.push(sab);
      this.sab = sab;
    }
  }
  const legacyListeners = [];
  const legacyHandle = inlineLoader.bootstrapEmscriptenPthreadWorker({
    scope: {
      name: 'em-pthread-legacy',
      WebAssembly: { Instance: WebAssembly.Instance },
      addEventListener(type, fn) {
        if (type === 'message') legacyListeners.push(fn);
      },
      removeEventListener() {},
    },
    importScriptsFn: () => {},
    BroadcastChannelCtor: null,
    httpfsMailboxApi: { HttpfsMailboxClient: LegacySingleClient },
  });
  for (const fn of legacyListeners.slice()) {
    fn({
      data: {
        __playgta6_httpfs_sab: pool8[0],
        __playgta6_httpfs_lane_sab: pool8[5],
        __playgta6_httpfs_lane: 5,
        __playgta6_httpfs_sabs: pool8,
      },
      stopImmediatePropagation() {},
    });
  }
  assert.equal(legacyReceived.length, 1);
  assert.strictEqual(legacyReceived[0], pool8[5], 'Legacy client must receive single preferred lane SAB');
  assert.equal(legacyHandle.getHttpfsSab(), pool8[5]);
  assert.deepEqual(Array.from(legacyHandle.getHttpfsSabs()), [pool8[5]]);
  legacyHandle.cleanup();

  // D. Upgrading single-SAB client -> multi-lane pool destroys superseded client cleanly.
  let supersededDestroyed = false;
  class TrackedSingleClient {
    constructor(sab) {
      this.sab = sab;
    }
    destroy() {
      supersededDestroyed = true;
    }
  }
  const upgListeners = [];
  const upgHandle = inlineLoader.bootstrapEmscriptenPthreadWorker({
    scope: {
      name: 'em-pthread-upgrade',
      WebAssembly: { Instance: WebAssembly.Instance },
      addEventListener(type, fn) {
        if (type === 'message') upgListeners.push(fn);
      },
      removeEventListener() {},
    },
    importScriptsFn: () => {},
    BroadcastChannelCtor: null,
    httpfsMailboxApi: {
      HttpfsMailboxClient: TrackedSingleClient,
      HttpfsMailboxSyncPoolClient: SupportsPoolClient,
    },
  });
  for (const fn of upgListeners.slice()) {
    fn({ data: { __playgta6_httpfs_sab: pool8[0] }, stopImmediatePropagation() {} });
  }
  assert.equal(supersededDestroyed, false);
  for (const fn of upgListeners.slice()) {
    fn({
      data: { __playgta6_httpfs_sabs: pool8, __playgta6_httpfs_lane: 2 },
      stopImmediatePropagation() {},
    });
  }
  assert.equal(supersededDestroyed, true, 'Superseded single-SAB client must be destroyed on pool upgrade');
  assert.equal(upgHandle.getHttpfsSab(), pool8[2]);
  assert.equal(upgHandle.getHttpfsSabs().length, 8);
  upgHandle.cleanup();
});

// ---------------------------------------------------------------------------
// 2. Real em-pthread-* early-return fast-path in web/loader.js VM
// ---------------------------------------------------------------------------

test('web/loader.js em-pthread early-return fast-path wires __playgta6_httpfs_sabs without importing loader_wasm_imports.js', () => {
  const pool8 = createHttpfsMailboxPool(8, 512);
  const imported = [];
  const messageListeners = [];
  const poolClientConstructs = [];
  const statCalls = [];

  class FakeSyncPoolClient {
    constructor(sabs, opts) {
      this.sabs = sabs;
      this.preferredLane = opts ? opts.preferredLane : 0;
      poolClientConstructs.push({ count: sabs.length, preferredLane: this.preferredLane });
    }
    stat(relPath) {
      statCalls.push(relPath);
      return 4096;
    }
    destroy() {}
  }

  let capturedWasmInstance = null;
  const pthreadSelf = {
    name: 'em-pthread-4',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    onmessage: null,
    postMessage() {},
    addEventListener(type, fn) {
      if (type === 'message') messageListeners.push(fn);
    },
    removeEventListener(type, fn) {
      const idx = messageListeners.indexOf(fn);
      if (idx >= 0) messageListeners.splice(idx, 1);
    },
  };

  class FakeWasmInstance {
    constructor(mod, imports) {
      this.mod = mod;
      this.imports = imports;
      this.exports = {};
      capturedWasmInstance = this;
    }
  }

  const vmGlobals = createBaseVmGlobals({
    self: pthreadSelf,
    WebAssembly: {
      Module: WebAssembly.Module,
      Instance: FakeWasmInstance,
      Memory: WebAssembly.Memory,
    },
    importScripts(scriptPath) {
      imported.push(scriptPath);
      if (scriptPath === './workers/httpfs_mailbox.js') {
        pthreadSelf.PlayGta6HttpfsMailbox = {
          HttpfsMailboxClient: mailboxMod.HttpfsMailboxClient,
          HttpfsMailboxSyncPoolClient: FakeSyncPoolClient,
        };
        return;
      }
      if (scriptPath === './dist/runtime.js') {
        const mem = new WebAssembly.Memory({ initial: 1, maximum: 1 });
        new pthreadSelf.WebAssembly.Instance({}, { env: { memory: mem } });
        return;
      }
      throw new Error(`Unexpected importScripts on em-pthread fast-path: ${scriptPath}`);
    },
  });
  pthreadSelf.WebAssembly = vmGlobals.WebAssembly;
  const ctx = vm.createContext(vmGlobals);
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), ctx, { filename: LOADER_PATH });

  assert.deepEqual(imported, ['./workers/httpfs_mailbox.js', './dist/runtime.js']);
  assert.ok(capturedWasmInstance, 'runtime.js must instantiate Wasm through the shimmed Instance');

  // Deliver __playgta6_httpfs_sabs bootstrap message as PR #2833 coordinator does.
  for (const fn of messageListeners.slice()) {
    fn({
      data: {
        __playgta6_httpfs_sab: pool8[0],
        __playgta6_httpfs_lane_sab: pool8[3],
        __playgta6_httpfs_lane: 3,
        __playgta6_httpfs_sabs: pool8,
      },
      stopImmediatePropagation() {},
    });
  }
  assert.deepEqual(poolClientConstructs, [{ count: 8, preferredLane: 3 }]);

  // Invoke host_httpfs_stat through shimmed env import -> reaches FakeSyncPoolClient.
  const memBuf = capturedWasmInstance.imports.env.memory.buffer;
  const pathBytes = new TextEncoder().encode('game/test.rpf');
  new Uint8Array(memBuf).set(pathBytes, 128);
  const rc = capturedWasmInstance.imports.env.host_httpfs_stat(128n, BigInt(pathBytes.byteLength));
  assert.equal(rc, 4096n);
  assert.deepEqual(statCalls, ['game/test.rpf']);
});

// ---------------------------------------------------------------------------
// 3. Coordinator BroadcastChannel lane + pool client + bcpack / teardown hygiene
// ---------------------------------------------------------------------------

test('web/loader.js coordinator broadcasts lane+sabs, pools coordinator httpfsClient, releases bcpack buffers, and cleans up on teardown', () => {
  const bus = createMockBroadcastBus();
  const poolClientEvents = [];
  const mainMessages = [];

  class MockWorker {
    constructor(script, opts) {
      this.script = script;
      this.opts = opts;
      this.posted = [];
      this.onmessage = null;
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {}
  }

  class MockCoordPoolClient {
    constructor(sabs, opts) {
      this.sabs = sabs;
      this.preferredLane = opts ? opts.preferredLane : 0;
      this.destroyed = false;
      poolClientEvents.push({ type: 'create', lanes: sabs.length, preferredLane: this.preferredLane });
    }
    destroy() {
      this.destroyed = true;
      poolClientEvents.push({ type: 'destroy' });
    }
  }

  const workerSelf = {
    name: '',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    Worker: MockWorker,
    onmessage: null,
    postMessage(msg) {
      mainMessages.push(msg);
    },
  };

  const vmGlobals = createBaseVmGlobals({
    self: workerSelf,
    Worker: MockWorker,
    BroadcastChannel: bus.BusBroadcastChannel,
    importScripts(scriptPath) {
      const resolved = path.resolve(repoRoot, 'web', scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), ctx, { filename: resolved });
      if (scriptPath === './workers/httpfs_mailbox.js') {
        ctx.PlayGta6HttpfsMailbox.HttpfsMailboxSyncPoolClient = MockCoordPoolClient;
      }
    },
  });
  const ctx = vm.createContext(vmGlobals);
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), ctx, { filename: LOADER_PATH });

  // Initialize coordinator with 16-lane pool.
  workerSelf.onmessage({
    data: { canvas: { id: 'c0' }, width: 1280, height: 720, dataBase: '/data/' },
  });
  assert.deepEqual(poolClientEvents, [{ type: 'create', lanes: 16, preferredLane: 0 }]);

  // Request SABs over BroadcastChannel: replies must include sab, lane (0..15), and full 16-element sabs.
  const bcReplies = [];
  const reqCh = new bus.BusBroadcastChannel(ctx.PlayGta6Loader.PTHREAD_HTTPFS_SAB_CHANNEL_NAME);
  reqCh.onmessage = (ev) => {
    if (ev && ev.data && ev.data.type === 'httpfs-sab') {
      bcReplies.push(ev.data);
    }
  };
  for (let i = 0; i < 17; i += 1) {
    reqCh.postMessage({ type: 'request-httpfs-sab' });
  }
  reqCh.close();
  assert.equal(bcReplies.length, 17);
  for (let i = 0; i < 17; i += 1) {
    assert.equal(bcReplies[i].lane, i % 16);
    assert.equal(Array.isArray(bcReplies[i].sabs), true);
    assert.equal(bcReplies[i].sabs.length, 16);
    assert.strictEqual(bcReplies[i].sab, bcReplies[i].sabs[i % 16]);
  }

  // load-bcpack-tables must release raw buffer reference from msg immediately.
  const bcpackMsg = {
    type: 'load-bcpack-tables',
    id: 42,
    buffer: new Uint8Array(16).buffer,
  };
  workerSelf.onmessage({ data: bcpackMsg });
  assert.equal(bcpackMsg.buffer, null, 'load-bcpack-tables must drop msg.buffer reference');
  const bcpackReply = mainMessages.find((m) => m && m.type === 'bcpack-tables-loaded' && m.id === 42);
  assert.ok(bcpackReply);

  // Teardown must destroy coordinator httpfsClient and clear mailbox lanes cleanly.
  workerSelf.onmessage({ data: { type: 'teardown' } });
  assert.deepEqual(poolClientEvents, [
    { type: 'create', lanes: 16, preferredLane: 0 },
    { type: 'destroy' },
  ]);
  assert.equal(ctx.PlayGta6Loader.getLoaderStatus().httpfsMailboxLanes, 0);
});

// ---------------------------------------------------------------------------
// 4. loader_asset_manifest.js: bounded RAM/adaptive-slab config & merged.wgsl.pack
// ---------------------------------------------------------------------------

test('loader_asset_manifest.js bounds IO RAM/adaptive-slab config, propagates low-RAM caps, and preserves merged.wgsl.pack', () => {
  const MiB = 1024 * 1024;

  // Null/undefined input is safe.
  const fromNull = assetManifest.createWorkerBootInitPayloads(null);
  assert.equal(fromNull.ioInit.init, true);
  assert.equal(fromNull.ioInit.adaptiveSlabSizing, true);
  assert.equal(fromNull.gpuInit.enableResourceReplay, true);
  assert.equal(fromNull.gpuInit.enableShadowBufferReplay, false);

  // Default payload stays clean with zero spurious keys.
  const def = assetManifest.createWorkerBootInitPayloads({
    canvas: 'c',
    width: 1280,
    height: 720,
    dataBase: '/data/',
  });
  assert.deepEqual(def.ioInit, {
    init: true,
    dataBase: '/data/',
    adaptiveSlabSizing: true,
  });

  // Low-RAM memoryProfile automatically bounds IO slab RAM to 64 MiB while keeping adaptiveSlabSizing=true.
  for (const lowProfile of ['low', 'low-ram', '16gb', ' LOW ']) {
    const res = assetManifest.createWorkerBootInitPayloads({
      dataBase: '/data/',
      memoryProfile: lowProfile,
    });
    assert.equal(res.gpuInit.memoryProfile, lowProfile.trim().toLowerCase());
    assert.equal(res.ioInit.slabMaxBytes, 64 * MiB);
    assert.equal(res.ioInit.adaptiveSlabSizing, true);
  }

  // Explicit slab/RAM options are strictly clamped to safe upper/lower bounds.
  const clamped = assetManifest.createWorkerBootInitPayloads({
    dataBase: '/data/',
    memoryProfile: 'low',
    slabMaxBytes: 9999 * MiB, // over 256 MiB cap -> clamped to 256 MiB
    immutableCacheMaxBytes: 512 * MiB, // over 256 MiB cap -> clamped to 256 MiB
    slabSize: 100 * MiB, // over 16 MiB cap -> clamped to 16 MiB
    slabProfile: 'fast-boot',
    slabCacheEnabled: true,
    prefetchAheadSlabs: 99, // over 8 cap -> clamped to 8
    maxConcurrentSlabFetches: 64, // over 16 cap -> clamped to 16
    sequentialThresholdReads: 500, // over 64 cap -> clamped to 64
    opfsL2MaxBytes: 10 * 1024 * MiB, // over 2 GiB cap -> clamped to 2 GiB
    perfProfile: {
      name: 'high',
      ioSlabCacheBytes: 999 * MiB,
      ioMaxConcurrentLanes: 99,
    },
  });
  assert.equal(clamped.ioInit.slabMaxBytes, 256 * MiB);
  assert.equal(clamped.ioInit.immutableCacheMaxBytes, 256 * MiB);
  assert.equal(clamped.ioInit.slabSize, 16 * MiB);
  assert.equal(clamped.ioInit.slabProfile, 'fast-boot');
  assert.equal(clamped.ioInit.slabCacheEnabled, true);
  assert.equal(clamped.ioInit.prefetchAheadSlabs, 8);
  assert.equal(clamped.ioInit.maxConcurrentSlabFetches, 16);
  assert.equal(clamped.ioInit.sequentialThresholdReads, 64);
  assert.equal(clamped.ioInit.opfsL2MaxBytes, 2 * 1024 * MiB);
  assert.deepEqual(clamped.ioInit.perfProfile, {
    name: 'high',
    ioSlabCacheBytes: 256 * MiB,
    ioMaxConcurrentLanes: 16,
  });

  // Invalid / negative / NaN / Infinity / unknown profiles are ignored cleanly.
  const invalid = assetManifest.createWorkerBootInitPayloads({
    dataBase: '/data/',
    slabMaxBytes: -10,
    immutableCacheMaxBytes: Number.NaN,
    slabSize: 0,
    slabProfile: '../../evil',
    prefetchAheadSlabs: -1,
    maxConcurrentSlabFetches: Number.POSITIVE_INFINITY,
    sequentialThresholdReads: -5,
    opfsL2MaxBytes: -1,
    perfProfile: 'invalid-profile',
  });
  assert.equal('slabMaxBytes' in invalid.ioInit, false);
  assert.equal('immutableCacheMaxBytes' in invalid.ioInit, false);
  assert.equal('slabSize' in invalid.ioInit, false);
  assert.equal('slabProfile' in invalid.ioInit, false);
  assert.equal('prefetchAheadSlabs' in invalid.ioInit, false);
  assert.equal('maxConcurrentSlabFetches' in invalid.ioInit, false);
  assert.equal('sequentialThresholdReads' in invalid.ioInit, false);
  assert.equal('opfsL2MaxBytes' in invalid.ioInit, false);
  assert.equal('perfProfile' in invalid.ioInit, false);

  // Verify ioInit feeds directly into ImmutableHttpfsCache with bounded RAM.
  const cache = new ioRangeCacheMod.ImmutableHttpfsCache({
    ...clamped.ioInit,
    slabMaxBytes: 64 * MiB,
    slabSize: 2 * MiB,
    immutableCacheMaxBytes: undefined,
  });
  assert.equal(cache.adaptiveSlabSizing, true);
  assert.ok(cache.slabMaxBytes + cache.maxBytes <= 64 * MiB + 2 * MiB);

  // Ensure merged.wgsl.pack is never overridden to splash.wgsl.pack and auto-enables 64 MiB Range streaming.
  const mergedPack = assetManifest.createWorkerBootInitPayloads({
    canvas: 'c',
    width: 1920,
    height: 1080,
    dataBase: '/data/',
    shaderPackUrl: '/shaders/merged.wgsl.pack',
  });
  assert.equal(mergedPack.ioInit.shaderPackUrl, '/shaders/merged.wgsl.pack');
  assert.equal(mergedPack.gpuInit.shaderPackUrl, '/shaders/merged.wgsl.pack');
  assert.equal(mergedPack.gpuInit.streamThresholdBytes, 64 * MiB);
  assert.equal(
    fs.readFileSync(ASSET_MANIFEST_PATH, 'utf8').includes('splash.wgsl.pack'),
    false,
    'loader_asset_manifest.js must contain zero hardcoded splash.wgsl.pack assumptions',
  );
});

test('loader_asset_manifest.js dual-compat classic Web Worker VM reload and zero-copy transfer list hygiene', () => {
  const vmGlobals = createBaseVmGlobals();
  const ctx = vm.createContext(vmGlobals);
  const src = fs.readFileSync(ASSET_MANIFEST_PATH, 'utf8');

  vm.runInContext(src, ctx, { filename: ASSET_MANIFEST_PATH });
  assert.doesNotThrow(() => {
    vm.runInContext(src, ctx, { filename: ASSET_MANIFEST_PATH });
  }, 'Idempotent importScripts reload must not throw');

  const api = ctx.PlayGta6LoaderAssetManifest;
  assert.ok(api);

  // Fast-path without transferable buffers returns empty transfer lists cleanly.
  const noTransfer = api.createWorkerBootInitPayloadsWithTransfers({
    dataBase: '/data/',
    shaderPackUrl: '/shaders/merged.wgsl.pack',
    memoryProfile: '16gb',
  });
  assert.equal(noTransfer.ioTransferList.length, 0);
  assert.equal(noTransfer.gpuTransferList.length, 0);
  assert.equal(noTransfer.transferredArrayBufferCount, 0);
  assert.equal(noTransfer.ioInit.slabMaxBytes, 64 * 1024 * 1024);
  assert.equal(noTransfer.gpuInit.shaderPackUrl, '/shaders/merged.wgsl.pack');

  // With PGIM + shaderPack ArrayBuffers, both are queued once for zero-copy transfer.
  const pgimBuf = new ArrayBuffer(32);
  const shaderBuf = new ArrayBuffer(64);
  const withTransfer = api.createWorkerBootInitPayloadsWithTransfers({
    canvas: { id: 'c-tx' },
    dataBase: '/data/',
    pgimBuffer: pgimBuf,
    shaderPackBuffer: shaderBuf,
  });
  assert.equal(withTransfer.ioTransferList.length, 1);
  assert.strictEqual(withTransfer.ioTransferList[0], pgimBuf);
  assert.equal(withTransfer.gpuTransferList.length, 2);
  assert.strictEqual(withTransfer.gpuTransferList[1], shaderBuf);
  assert.equal(withTransfer.transferredArrayBufferCount, 2);
});
