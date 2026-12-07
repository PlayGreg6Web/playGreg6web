import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { Worker as NodeWorker } from 'node:worker_threads';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const mailboxPath = path.resolve(__dirname, '../web/workers/httpfs_mailbox.js');
const { createHttpfsMailboxPool, HttpfsMailboxSyncPoolClient } = require(mailboxPath);

const LANES = 8;
const CAP = 4096;

function pattern(size, seed) {
  const out = new Uint8Array(size);
  for (let i = 0; i < size; i += 1) out[i] = ((i * 73) ^ ((i >>> 4) * 29) ^ seed) & 0xff;
  return out;
}

// The HTTPFS host runs in its own thread (readv blocks the calling thread like a pthread does);
// its fetch takes 20 ms and counts how many are in flight at once.
const HOST_SOURCE = `
const { workerData, parentPort } = require('node:worker_threads');
const { HttpfsMailboxPoolHost } = require(workerData.mailboxPath);
const files = new Map(workerData.files.map(([p, bytes]) => [p, bytes]));
let active = 0;
let peak = 0;
const fetchImpl = async (url, init = {}) => {
  const bytes = files.get(String(url));
  active += 1;
  peak = Math.max(peak, active);
  try {
    await new Promise((r) => setTimeout(r, 20));
    const m = /^bytes=(\\d+)-(\\d+)$/.exec(init.headers.Range || init.headers.range);
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), bytes.byteLength - 1);
    const slice = bytes.slice(start, end + 1);
    return {
      ok: true,
      status: 206,
      headers: new Map([
        ['Content-Range', 'bytes ' + start + '-' + end + '/' + bytes.byteLength],
        ['Content-Length', String(slice.byteLength)],
      ]),
      async arrayBuffer() { return slice.buffer; },
    };
  } finally {
    active -= 1;
  }
};
const host = new HttpfsMailboxPoolHost(workerData.sabs, {
  fetchImpl,
  manifest: { files: workerData.files.map(([p, bytes]) => ({ path: p.slice(1), size: bytes.byteLength })) },
  probeOnOpen: false,
  cacheMaxBytes: 0,
  readAhead: false,
});
host.start();
parentPort.postMessage({ ready: true });
parentPort.on('message', (msg) => {
  if (msg === 'stats') parentPort.postMessage({ peak });
  if (msg === 'stop') { host.destroy(); process.exit(0); }
});
`;

test('HttpfsMailboxSyncPoolClient.readv keeps several range requests in flight and reads exact bytes', async () => {
  const sabs = createHttpfsMailboxPool(LANES, CAP);
  const fileA = pattern(40000, 0x11);
  const fileB = pattern(9000, 0x22);
  const worker = new NodeWorker(HOST_SOURCE, {
    eval: true,
    workerData: {
      mailboxPath,
      sabs,
      files: [
        ['/game/a.bin', fileA],
        ['/game/b.bin', fileB],
      ],
    },
  });
  const nextMessage = () => new Promise((resolve) => worker.once('message', resolve));
  await nextMessage();
  const client = new HttpfsMailboxSyncPoolClient(sabs, { preferredLane: 0, timeoutMs: 10000 });
  try {
    const ha = client.open('game/a.bin');
    const hb = client.open('game/b.bin');
    assert.ok(ha >= 0 && hb >= 0);

    const items = [
      { handle: ha, offset: 100, dst: new Uint8Array(10000), len: 10000, result: -1 }, // 3 chunks
      { handle: hb, offset: 0, dst: new Uint8Array(5000), len: 5000, result: -1 }, // 2 chunks
      { handle: ha, offset: 30000, dst: new Uint8Array(3000), len: 3000, result: -1 }, // 1 chunk
      { handle: hb, offset: 8000, dst: new Uint8Array(3000), len: 3000, result: -1 }, // EOF: 1000 bytes
    ];
    const t0 = Date.now();
    client.readv(items);
    const elapsed = Date.now() - t0;

    assert.deepEqual(items.map((it) => it.result), [10000, 5000, 3000, 1000]);
    assert.deepEqual(items[0].dst, fileA.subarray(100, 10100));
    assert.deepEqual(items[1].dst, fileB.subarray(0, 5000));
    assert.deepEqual(items[2].dst, fileA.subarray(30000, 33000));
    assert.deepEqual(items[3].dst.subarray(0, 1000), fileB.subarray(8000, 9000));

    // 7 chunks over 8 lanes: capped to half the pool (4 lanes) so competing threads keep free lanes.
    const statsP = nextMessage();
    worker.postMessage('stats');
    const { peak } = await statsP;
    assert.ok(peak >= 4, `expected >= 4 concurrent fetches, saw ${peak}`);
    assert.ok(elapsed < 7 * 20, `readv took ${elapsed} ms, not concurrent`);

    // A single small item takes the plain read() path and gives the same answer.
    const one = [{ handle: ha, offset: 5, dst: new Uint8Array(64), len: 64, result: -1 }];
    client.readv(one);
    assert.equal(one[0].result, 64);
    assert.deepEqual(one[0].dst, fileA.subarray(5, 69));
  } finally {
    client.destroy();
    worker.postMessage('stop');
    await new Promise((resolve) => worker.once('exit', resolve));
  }
});

test('web/loader.js pthread bootstrap patches env.host_httpfs_readv without loader_wasm_imports.js', () => {
  const fs = require('node:fs');
  const vm = require('node:vm');
  const loaderSrc = fs.readFileSync(path.resolve(__dirname, '../web/loader.js'), 'utf8');

  let capturedReadv = null;
  let capturedImportEnv = null;
  const memBuf = new ArrayBuffer(4096);
  const view = new DataView(memBuf);
  // Item 0: handle=7, offset=128, dst=512, len=16, result=-1
  view.setInt32(64, 7, true);
  view.setBigUint64(64 + 8, 128n, true);
  view.setBigUint64(64 + 16, 512n, true);
  view.setBigUint64(64 + 24, 16n, true);
  view.setBigInt64(64 + 32, -1n, true);

  const recursiveStub = function _host_httpfs_readv() {
    throw new RangeError('Maximum call stack size exceeded');
  };
  recursiveStub.stub = true;
  const fakeRuntimeImports = {
    env: {
      memory: { buffer: memBuf },
      host_httpfs_readv: recursiveStub,
    },
  };

  function FakeInstance(mod, imports) {
    capturedImportEnv = imports.env;
    this.exports = { memory: { buffer: memBuf } };
  }
  function FakeModule() {}
  FakeModule.imports = () => [{ module: 'env', name: 'host_httpfs_readv', kind: 'function' }];

  const sab = new SharedArrayBuffer(64);
  class FakeBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.onmessage = null;
    }
    postMessage(msg) {
      if (msg && msg.type === 'request-httpfs-sab' && typeof this.onmessage === 'function') {
        this.onmessage({ data: { type: 'httpfs-sab', sab, sabs: [sab], lane: 0 } });
      }
    }
    close() {}
  }

  const scope = {
    name: 'em-pthread-1',
    location: { href: 'http://127.0.0.1:8141/loader.js' },
    BroadcastChannel: FakeBroadcastChannel,
    WebAssembly: { Module: FakeModule, Instance: FakeInstance },
    PlayGta6HttpfsMailbox: {
      HttpfsMailboxSyncPoolClient: class {
        readv(items) {
          capturedReadv = items;
          items[0].dst.fill(0xab);
          items[0].result = 16;
        }
      },
      isHttpfsMailboxSab: () => true,
      isHttpfsMailboxPoolPayload: () => true,
    },
    postMessage() {},
    addEventListener() {},
    removeEventListener() {},
    console,
    TextDecoder,
    TextEncoder,
    Uint8Array,
    Int32Array,
    BigInt64Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Map,
    Set,
    WeakMap,
    Reflect,
    Proxy,
    Symbol,
    Object,
    Array,
    Number,
    BigInt,
    Math,
    Error,
    TypeError,
    RangeError,
    Promise,
    URL,
    setTimeout,
    clearTimeout,
  };
  scope.self = scope;
  scope.globalThis = scope;
  scope.importScripts = (url) => {
    if (String(url).includes('runtime.js')) {
      scope.onmessage?.({ data: { httpfsMailboxSabs: [new SharedArrayBuffer(64)] } });
      new scope.WebAssembly.Instance(new scope.WebAssembly.Module(), fakeRuntimeImports);
    }
  };

  vm.runInNewContext(loaderSrc, scope, { filename: 'web/loader.js' });
  assert.ok(capturedImportEnv && typeof capturedImportEnv.host_httpfs_readv === 'function');
  assert.notEqual(capturedImportEnv.host_httpfs_readv, recursiveStub);
  assert.notEqual(fakeRuntimeImports.env.host_httpfs_readv, recursiveStub);

  const rc = capturedImportEnv.host_httpfs_readv(64n, 1n);
  assert.equal(rc, 0);
  assert.ok(capturedReadv && capturedReadv.length === 1);
  assert.equal(capturedReadv[0].handle, 7);
  assert.equal(capturedReadv[0].offset, 128);
  assert.equal(capturedReadv[0].len, 16);
  assert.equal(view.getBigInt64(64 + 32, true), 16n);
  assert.equal(new Uint8Array(memBuf, 512, 16)[0], 0xab);
});
