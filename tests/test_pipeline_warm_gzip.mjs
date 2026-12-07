// #2419: pipeline warm-list saves gzip in a helper worker (web/workers/pipeline_warm_gzip.js), with an
// in-thread fallback when the helper fails.
import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { createWorkerGzip, gzipBytes } = require('../web/workers/pipeline_warm_gzip.js');
const { encodeWarmList, encodeWarmListAsync, KIND_COMPUTE } = require('../web/workers/pipeline_warm_list.js');

const entries = [
  { kind: KIND_COMPUTE, key: '0123456789abcdef', detail: '{"synthetic":1}', age: 0 },
  { kind: KIND_COMPUTE, key: 'fedcba9876543210', detail: '{"synthetic":2}', age: 1 },
];

// A helper worker in-process: answers like the real one, asynchronously.
function fakeWorker({ fail = false } = {}) {
  const w = {
    posted: 0,
    terminated: false,
    postMessage({ id, bytes }, transfer) {
      w.posted += 1;
      assert.deepEqual(transfer, [bytes.buffer]);
      setImmediate(() => {
        if (fail) {
          w.onerror({ preventDefault() {} });
          return;
        }
        gzipBytes(bytes).then((out) => w.onmessage({ data: { id, bytes: out } }));
      });
    },
    terminate() {
      w.terminated = true;
    },
  };
  return w;
}

test('a save hands the exact encoded list to the off-thread gzip', async () => {
  const seen = [];
  const out = await encodeWarmListAsync(entries, {
    compress: true,
    gzip: async (bytes) => {
      seen.push(Uint8Array.from(bytes));
      return new Uint8Array([1, 2, 3]);
    },
  });
  assert.deepEqual([...out], [1, 2, 3]);
  assert.equal(seen.length, 1);
  assert.deepEqual(seen[0], encodeWarmList(entries));
  // compress off: no gzip call, plain bytes.
  const plain = await encodeWarmListAsync(entries, { compress: false, gzip: () => assert.fail('no gzip') });
  assert.deepEqual(plain, encodeWarmList(entries));
});

test('a failing off-thread gzip falls back to compressing in this thread', async () => {
  const out = await encodeWarmListAsync(entries, { compress: true, gzip: () => Promise.reject(new Error('x')) });
  assert.deepEqual(new Uint8Array(zlib.gunzipSync(out)), encodeWarmList(entries));
});

test('createWorkerGzip round-trips through one lazily started helper', async () => {
  let made = 0;
  const worker = fakeWorker();
  const gzip = createWorkerGzip({ makeWorker: () => ((made += 1), worker) });
  assert.equal(made, 0);
  const raw = encodeWarmList(entries);
  const [a, b] = await Promise.all([gzip(Uint8Array.from(raw)), gzip(Uint8Array.from(raw))]);
  assert.equal(made, 1);
  assert.equal(worker.posted, 2);
  assert.deepEqual(new Uint8Array(zlib.gunzipSync(a)), raw);
  assert.deepEqual(new Uint8Array(zlib.gunzipSync(b)), raw);
});

test('after a helper error every call rejects so the caller compresses itself', async () => {
  const worker = fakeWorker({ fail: true });
  const gzip = createWorkerGzip({ makeWorker: () => worker });
  await assert.rejects(gzip(new Uint8Array(8)), /helper worker error/);
  assert.equal(worker.terminated, true);
  await assert.rejects(gzip(new Uint8Array(8)), /unavailable/);
  assert.equal(worker.posted, 1);
  const none = createWorkerGzip({ makeWorker: () => null });
  await assert.rejects(none(new Uint8Array(8)), /unavailable/);
});

test('without Worker support there is no off-thread gzip', () => {
  assert.equal(typeof Worker === 'function' && typeof location !== 'undefined', false);
  assert.equal(createWorkerGzip(), null);
});
