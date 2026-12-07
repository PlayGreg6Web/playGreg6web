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
const require = createRequire(import.meta.url);

const LOADER_PATH = path.join(repoRoot, 'web', 'loader.js');
const loader = require('../web/loader.js');

function createCoordinatorVm({ fetchImpl, runtimeModuleFactory, preRunInvoke = true }) {
  const mainMessages = [];
  const progressMessages = [];
  const workers = [];
  let runtimeBootResolved = false;

  class MockWorker {
    constructor(script) {
      this.script = script;
      this.posted = [];
      this.onmessage = null;
      this.onerror = null;
      workers.push(this);
    }
    postMessage(msg) {
      this.posted.push(msg);
      if (msg && msg.init) {
        queueMicrotask(() => {
          if (typeof this.onmessage === 'function') {
            this.onmessage({ data: { ready: true, detail: 'mock' } });
          }
        });
      }
    }
    terminate() {}
  }

  class MockBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.onmessage = null;
    }
    postMessage(msg) {
      if (this.name === loader.PROGRESS_CHANNEL_NAME) {
        progressMessages.push(msg);
      }
    }
    close() {}
  }

  const wrappedFetch = async (url, init) => {
    if (String(url).includes('dist/runtime.js')) {
      return { ok: true, status: 200, headers: { get: () => null } };
    }
    return fetchImpl(url, init);
  };

  const workerSelf = {
    name: '',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    Worker: MockWorker,
    BroadcastChannel: MockBroadcastChannel,
    onmessage: null,
    postMessage(msg) {
      mainMessages.push(msg);
    },
    createRuntimeModule: async (moduleConfig) => {
      const mod = runtimeModuleFactory ? runtimeModuleFactory(moduleConfig) : {};
      if (preRunInvoke && moduleConfig && Array.isArray(moduleConfig.preRun)) {
        for (const fn of moduleConfig.preRun) {
          if (typeof fn === 'function') fn(mod);
        }
      }
      queueMicrotask(() => {
        runtimeBootResolved = true;
      });
      return mod;
    },
  };

  const sandbox = {
    self: workerSelf,
    globalThis: null,
    console: { log() {}, warn() {}, error() {} },
    performance: { now: () => 0 },
    Worker: MockWorker,
    BroadcastChannel: MockBroadcastChannel,
    fetch: wrappedFetch,
    indexedDB: null,
    Uint8Array,
    Int32Array,
    Uint32Array,
    BigUint64Array,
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
    queueMicrotask,
  };
  sandbox.globalThis = sandbox;
  let ctx = null;
  sandbox.importScripts = (scriptPath) => {
    if (String(scriptPath).includes('dist/runtime.js')) {
      return;
    }
    const resolved = path.resolve(repoRoot, 'web', scriptPath);
    vm.runInContext(fs.readFileSync(resolved, 'utf8'), ctx, { filename: resolved });
  };
  ctx = vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(LOADER_PATH, 'utf8'), ctx, { filename: LOADER_PATH });
  return {
    workerSelf,
    mainMessages,
    progressMessages,
    workers,
    ctx,
    isBootDone: () => runtimeBootResolved,
  };
}

function makeMockWasmModule({ loadReturn = 1, loadThrows = null, omitExport = false } = {}) {
  const memory = new ArrayBuffer(64 * 1024);
  const mod = {
    HEAPU8: new Uint8Array(memory),
    _malloc: () => 1024n,
    _free: () => {},
  };
  if (!omitExport) {
    mod._pg6_wasm_load_bcpack_tables = () => {
      if (loadThrows) throw loadThrows;
      return loadReturn;
    };
  }
  return mod;
}

async function bootCoordinator(vmEnv, extraInit = {}) {
  vmEnv.workerSelf.onmessage({
    data: {
      canvas: { id: 'c0' },
      width: 1280,
      height: 720,
      dataBase: '/data/',
      disableGpuRing: true,
      ...extraInit,
    },
  });
  for (let i = 0; i < 60; i += 1) {
    await new Promise((r) => setTimeout(r, 5));
    if (vmEnv.isBootDone()) break;
  }
  // Allow one more tick for post-createRuntimeModule fallback path to run.
  await new Promise((r) => setTimeout(r, 10));
  return vmEnv.progressMessages
    .filter((m) => m && typeof m.label === 'string')
    .map((m) => m.label);
}

test('formatBcpackWarning formats concise sanitized basename+status warnings and strips URLs, secrets, and host paths', () => {
  assert.equal(typeof loader.formatBcpackWarning, 'function');

  assert.equal(
    loader.formatBcpackWarning('fetch', '/data/custom.pg6bcpak', { ok: false, status: 404, reason: 'not_found' }),
    'BCPack tables warning: failed to fetch custom.pg6bcpak (HTTP 404, not_found)',
  );
  assert.equal(
    loader.formatBcpackWarning('fetch', '/data/sub/tables.pg6bcpak', { ok: false, status: 500, reason: 'http_500' }),
    'BCPack tables warning: failed to fetch tables.pg6bcpak (HTTP 500)',
  );
  assert.equal(
    loader.formatBcpackWarning('fetch', '/data/huge.pg6bcpak', { ok: false, status: 200, reason: 'too_large' }),
    'BCPack tables warning: failed to fetch huge.pg6bcpak (HTTP 200, exceeds 4 MiB cap)',
  );
  assert.equal(
    loader.formatBcpackWarning('load', '/data/bad.pg6bcpak', { ok: false, supported: true, result: 0 }),
    'BCPack tables warning: failed to load bad.pg6bcpak (status=0)',
  );
  assert.equal(
    loader.formatBcpackWarning('load', '/data/bad.pg6bcpak', { ok: false, supported: true, result: -22 }),
    'BCPack tables warning: failed to load bad.pg6bcpak (status=-22)',
  );
  assert.equal(
    loader.formatBcpackWarning('load', '/data/missing_sym.pg6bcpak', { ok: false, supported: false, reason: 'no_export' }),
    'BCPack tables warning: failed to load missing_sym.pg6bcpak (no_export)',
  );
  assert.equal(
    loader.formatBcpackWarning('load', null, { ok: false, supported: true, reason: 'too_large' }),
    'BCPack tables warning: failed to load bcpack.pg6bcpak (exceeds 4 MiB cap)',
  );

  // Never leak full URLs, credentials, query secrets, or host paths
  const fromUrl = loader.formatBcpackWarning(
    'fetch',
    'https://alice:topsecret@internal.corp/private/dir/t.pg6bcpak?api_key=SECRET123#frag',
    { ok: false, status: 0, reason: 'TypeError: Failed to fetch https://alice:topsecret@internal.corp/private/dir/t.pg6bcpak?api_key=SECRET123' },
  );
  assert.equal(fromUrl, 'BCPack tables warning: failed to fetch t.pg6bcpak (fetch_error)');
  for (const forbidden of ['https://', 'alice', 'topsecret', 'internal.corp', 'private', 'api_key', 'SECRET123', '#frag']) {
    assert.equal(fromUrl.includes(forbidden), false, `leaked ${forbidden}: ${fromUrl}`);
  }

  const fromOriginOnly = loader.formatBcpackWarning('fetch', 'https://alice:topsecret@internal.corp', { ok: false, status: 403, reason: 'http_403' });
  assert.equal(fromOriginOnly, 'BCPack tables warning: failed to fetch bcpack.pg6bcpak (HTTP 403)');

  const fromWinPath = loader.formatBcpackWarning(
    'load',
    'C:\\Users\\alice\\Downloads\\my_tables.pg6bcpak',
    { ok: false, supported: true, reason: 'Error: failed opening C:\\Users\\alice\\Downloads\\my_tables.pg6bcpak' },
  );
  assert.equal(fromWinPath, 'BCPack tables warning: failed to load my_tables.pg6bcpak (load_error)');
  assert.equal(fromWinPath.includes('Users'), false);
  assert.equal(fromWinPath.includes('alice'), false);
  assert.equal(fromWinPath.includes('C:'), false);

  const fromDataScheme = loader.formatBcpackWarning('fetch', 'data:text/plain;base64,SECRET', { ok: false, status: 0, reason: 'unavailable' });
  assert.equal(fromDataScheme, 'BCPack tables warning: failed to fetch bcpack.pg6bcpak (unavailable)');
});

test('web/loader.js reports sanitized warnings on ?bcpackTables= fetch 404, 500, >4 MiB cap, and network errors', async () => {
  const cases = [
    {
      name: '404 not found',
      bcpackTables: '/data/missing.pg6bcpak',
      fetchImpl: async (url) => {
        if (url === '/data/missing.pg6bcpak') return { ok: false, status: 404, headers: { get: () => null } };
        return { ok: false, status: 404, headers: { get: () => null } };
      },
      expectSubstrings: ['BCPack tables warning:', 'missing.pg6bcpak', 'HTTP 404', 'not_found'],
    },
    {
      name: '500 server error',
      bcpackTables: '/data/broken.pg6bcpak',
      fetchImpl: async (url) => {
        if (url === '/data/broken.pg6bcpak') return { ok: false, status: 500, headers: { get: () => null } };
        return { ok: false, status: 404, headers: { get: () => null } };
      },
      expectSubstrings: ['BCPack tables warning:', 'broken.pg6bcpak', 'HTTP 500'],
    },
    {
      name: 'exceeds 4 MiB Content-Length cap',
      bcpackTables: '/data/oversized_hdr.pg6bcpak',
      fetchImpl: async (url) => {
        if (url === '/data/oversized_hdr.pg6bcpak') {
          return {
            ok: true,
            status: 200,
            headers: { get: (k) => (k.toLowerCase() === 'content-length' ? String(4 * 1024 * 1024 + 1) : null) },
            arrayBuffer: async () => new ArrayBuffer(16),
          };
        }
        return { ok: false, status: 404, headers: { get: () => null } };
      },
      expectSubstrings: ['BCPack tables warning:', 'oversized_hdr.pg6bcpak', '4 MiB'],
    },
    {
      name: 'exceeds 4 MiB body cap',
      bcpackTables: '/data/oversized_body.pg6bcpak',
      fetchImpl: async (url) => {
        if (url === '/data/oversized_body.pg6bcpak') {
          return {
            ok: true,
            status: 200,
            headers: { get: () => null },
            arrayBuffer: async () => new ArrayBuffer(4 * 1024 * 1024 + 1),
          };
        }
        return { ok: false, status: 404, headers: { get: () => null } };
      },
      expectSubstrings: ['BCPack tables warning:', 'oversized_body.pg6bcpak', '4 MiB'],
    },
    {
      name: 'network error strips secret URL/path from exception',
      bcpackTables: '/data/neterr.pg6bcpak',
      fetchImpl: async (url) => {
        if (url === '/data/neterr.pg6bcpak') {
          throw new TypeError('Failed to fetch https://secret-host.local/Users/alice/neterr.pg6bcpak?token=TOPSECRET');
        }
        return { ok: false, status: 404, headers: { get: () => null } };
      },
      expectSubstrings: ['BCPack tables warning:', 'neterr.pg6bcpak', 'fetch_error'],
      forbidSubstrings: ['secret-host.local', 'TOPSECRET', '/Users/alice', 'https://'],
    },
  ];

  for (const tc of cases) {
    const env = createCoordinatorVm({
      fetchImpl: tc.fetchImpl,
      runtimeModuleFactory: () => makeMockWasmModule({ loadReturn: 1 }),
    });
    const labels = await bootCoordinator(env, { bcpackTables: tc.bcpackTables });
    const warn = labels.find((l) => l.includes('BCPack tables warning:'));
    assert.ok(warn, `${tc.name}: expected BCPack warning in labels, got ${JSON.stringify(labels)}`);
    for (const sub of tc.expectSubstrings) {
      assert.ok(warn.includes(sub), `${tc.name}: expected ${JSON.stringify(sub)} in ${JSON.stringify(warn)}`);
    }
    for (const bad of tc.forbidSubstrings || []) {
      assert.equal(warn.includes(bad), false, `${tc.name}: leaked ${JSON.stringify(bad)} in ${JSON.stringify(warn)}`);
    }
    assert.equal(warn.includes('/data/'), false, `${tc.name}: should log basename only, got ${JSON.stringify(warn)}`);
  }
});

test('web/loader.js reports sanitized warnings when pg6_wasm_load_bcpack_tables fails, throws, or is missing (preRun, fallback, and message)', async () => {
  const validFetch = async (url) => {
    if (String(url).endsWith('.pg6bcpak')) {
      return {
        ok: true,
        status: 200,
        headers: { get: () => '32' },
        arrayBuffer: async () => new Uint8Array(32).buffer,
      };
    }
    return { ok: false, status: 404, headers: { get: () => null } };
  };

  // 1) preRun load returns 0 (error)
  {
    const env = createCoordinatorVm({
      fetchImpl: validFetch,
      runtimeModuleFactory: () => makeMockWasmModule({ loadReturn: 0 }),
      preRunInvoke: true,
    });
    const labels = await bootCoordinator(env, { bcpackTables: '/data/bad_table.pg6bcpak' });
    const warn = labels.find((l) => l.includes('BCPack tables warning:'));
    assert.equal(warn, 'BCPack tables warning: failed to load bad_table.pg6bcpak (status=0)');
  }

  // 2) post-createRuntimeModule fallback path when preRun does not invoke hooks
  {
    const env = createCoordinatorVm({
      fetchImpl: validFetch,
      runtimeModuleFactory: () => makeMockWasmModule({ loadReturn: -1 }),
      preRunInvoke: false,
    });
    const labels = await bootCoordinator(env, { bcpackTables: '/data/fallback_err.pg6bcpak' });
    const warn = labels.find((l) => l.includes('BCPack tables warning:'));
    assert.equal(warn, 'BCPack tables warning: failed to load fallback_err.pg6bcpak (status=-1)');
  }

  // 3) pg6_wasm_load_bcpack_tables throws with host path -> sanitized to load_error
  {
    const env = createCoordinatorVm({
      fetchImpl: validFetch,
      runtimeModuleFactory: () =>
        makeMockWasmModule({ loadThrows: new Error('wasm trap at C:\\Users\\alice\\secret.pg6bcpak') }),
      preRunInvoke: true,
    });
    const labels = await bootCoordinator(env, { bcpackTables: '/data/trapped.pg6bcpak' });
    const warn = labels.find((l) => l.includes('BCPack tables warning:'));
    assert.equal(warn, 'BCPack tables warning: failed to load trapped.pg6bcpak (load_error)');
  }

  // 4) Missing pg6_wasm_load_bcpack_tables export -> no_export
  {
    const env = createCoordinatorVm({
      fetchImpl: validFetch,
      runtimeModuleFactory: () => makeMockWasmModule({ omitExport: true }),
      preRunInvoke: true,
    });
    const labels = await bootCoordinator(env, { bcpackTables: '/data/no_sym.pg6bcpak' });
    const warn = labels.find((l) => l.includes('BCPack tables warning:'));
    assert.equal(warn, 'BCPack tables warning: failed to load no_sym.pg6bcpak (no_export)');
  }

  // 5) Happy path (fetch 200 OK + load returns 1) -> ZERO warnings
  {
    const env = createCoordinatorVm({
      fetchImpl: validFetch,
      runtimeModuleFactory: () => makeMockWasmModule({ loadReturn: 1 }),
      preRunInvoke: true,
    });
    const labels = await bootCoordinator(env, { bcpackTables: '/data/ok.pg6bcpak' });
    assert.equal(labels.some((l) => l.includes('BCPack tables warning:')), false);

    // Subsequent load-bcpack-tables message with oversized buffer reports warning + replies ok:false
    env.workerSelf.onmessage({
      data: { type: 'load-bcpack-tables', id: 99, buffer: new ArrayBuffer(4 * 1024 * 1024 + 1) },
    });
    const reply = env.mainMessages.find((m) => m && m.type === 'bcpack-tables-loaded' && m.id === 99);
    assert.ok(reply);
    assert.equal(reply.ok, false);
    assert.equal(reply.reason, 'too_large');
    const warnMsg = env.progressMessages.find((m) => m && typeof m.label === 'string' && m.label.includes('exceeds 4 MiB cap'));
    assert.ok(warnMsg, 'expected report() warning for oversized load-bcpack-tables message');
  }

  // 6) Default / disabled (?bcpackTables=0) -> zero fetches and zero warnings
  {
    const fetched = [];
    const env = createCoordinatorVm({
      fetchImpl: async (url) => {
        fetched.push(url);
        return { ok: false, status: 404, headers: { get: () => null } };
      },
      runtimeModuleFactory: () => makeMockWasmModule({ loadReturn: 1 }),
    });
    const labels = await bootCoordinator(env, { bcpackTables: false });
    assert.equal(fetched.some((u) => String(u).includes('bcpack')), false);
    assert.equal(labels.some((l) => l.includes('BCPack tables warning:')), false);
  }
});
