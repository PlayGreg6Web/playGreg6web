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

    // 7 chunks over 8 lanes: one wave of ~20 ms instead of seven sequential ones.
    const statsP = nextMessage();
    worker.postMessage('stats');
    const { peak } = await statsP;
    assert.ok(peak >= 6, `expected >= 6 concurrent fetches, saw ${peak}`);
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
