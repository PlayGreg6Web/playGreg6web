import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

const { IoRangeBatchClient } = require('../web/workers/io_range_batch_client.js');
const { IoWorkerController } = require('../web/workers/io_worker.js');

function makePatternBytes(size, seed = 1) {
  const out = new Uint8Array(size);
  for (let i = 0; i < size; i += 1) {
    out[i] = ((i * 73) ^ ((i >>> 6) * 29) ^ seed) & 0xff;
  }
  return out;
}

function findPythonExecutable() {
  const candidates = process.platform === 'win32'
    ? ['python', 'python3', 'py']
    : ['python3', 'python'];
  return candidates;
}

async function startRealServeLocal(dirs) {
  const serverScript = [
    'import json, sys, pathlib',
    'root = pathlib.Path(sys.argv[1])',
    'sys.path.insert(0, str(root))',
    'from server import serve_local',
    'httpd = serve_local.create_server(',
    '    "127.0.0.1", 0,',
    '    pathlib.Path(sys.argv[2]),',
    '    pathlib.Path(sys.argv[3]),',
    '    game_root=pathlib.Path(sys.argv[4]),',
    '    boot_root=pathlib.Path(sys.argv[5]),',
    '    quiet=True,',
    ')',
    'print(json.dumps({"port": httpd.server_address[1]}), flush=True)',
    'try:',
    '    httpd.serve_forever()',
    'finally:',
    '    httpd.server_close()',
  ].join('\n');

  let lastErr = null;
  for (const exe of findPythonExecutable()) {
    const args = exe === 'py'
      ? ['-3', '-u', '-c', serverScript, rootDir, dirs.web, dirs.data, dirs.game, dirs.boot]
      : ['-u', '-c', serverScript, rootDir, dirs.web, dirs.data, dirs.game, dirs.boot];

    try {
      const proc = spawn(exe, args, { stdio: ['ignore', 'pipe', 'pipe'] });
      let stderr = '';
      proc.stderr.on('data', (chunk) => { stderr += chunk.toString('utf8'); });

      const port = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          reject(new Error(`Timed out starting serve_local via ${exe}: ${stderr}`));
        }, 10000);
        const rl = readline.createInterface({ input: proc.stdout });
        rl.once('line', (line) => {
          clearTimeout(timer);
          rl.close();
          try {
            const parsed = JSON.parse(line);
            resolve(parsed.port);
          } catch (err) {
            reject(new Error(`Invalid startup JSON (${line}): ${err.message}; stderr=${stderr}`));
          }
        });
        proc.once('error', (err) => {
          clearTimeout(timer);
          rl.close();
          reject(err);
        });
        proc.once('exit', (code) => {
          clearTimeout(timer);
          rl.close();
          reject(new Error(`serve_local exited early (${code}): ${stderr}`));
        });
      });

      return {
        origin: `http://127.0.0.1:${port}`,
        async close() {
          if (proc.exitCode === null) {
            proc.kill();
            await new Promise((resolve) => {
              const t = setTimeout(resolve, 2000);
              proc.once('exit', () => {
                clearTimeout(t);
                resolve();
              });
            });
          }
        },
      };
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error('Failed to launch Python serve_local server');
}

test('JS client sends canonical {path, start, length} schema (no end) in Node and Web Worker VM', async () => {
  const seenBodies = [];
  const mockFetch = async (url, init = {}) => {
    if (init.method === 'POST') seenBodies.push(JSON.parse(init.body));
    return { ok: false, status: 404, headers: new Map(), async arrayBuffer() { return new ArrayBuffer(0); } };
  };

  // Node CommonJS check
  const client = new IoRangeBatchClient({ fetchImpl: mockFetch });
  await Promise.all([
    client.enqueueRange('/game/a.rpf', 0, 511),
    client.enqueueRange('/game/a.rpf', 1024, 1024),
    client.enqueueRange('/data/b.bin', 100, 355),
  ]);
  assert.equal(seenBodies.length, 1);
  assert.deepEqual(seenBodies[0], {
    ranges: [
      { path: '/game/a.rpf', start: 0, length: 512 },
      { path: '/game/a.rpf', start: 1024, length: 1 },
      { path: '/data/b.bin', start: 100, length: 256 },
    ],
  });
  for (const r of seenBodies[0].ranges) {
    assert.equal('end' in r, false, 'canonical wire payload must use length, not end');
  }
  client.destroy();

  // Classic Web Worker VM check
  const src = fs.readFileSync(path.resolve(rootDir, 'web/workers/io_range_batch_client.js'), 'utf8');
  const vmBodies = [];
  const sandbox = {
    globalThis: {},
    Uint8Array, ArrayBuffer, DataView, Map, Promise, Error, RangeError, TypeError,
    Object, Array, Number, Math, JSON, String, RegExp, queueMicrotask,
  };
  sandbox.self = sandbox.globalThis;
  vm.runInNewContext(src, sandbox, { filename: 'io_range_batch_client.js' });
  const vmClient = new sandbox.globalThis.PlayGta6IoRangeBatchClient.IoRangeBatchClient({
    fetchImpl: async (url, init = {}) => {
      if (init.method === 'POST') vmBodies.push(JSON.parse(init.body));
      return { ok: false, status: 404, headers: new Map(), async arrayBuffer() { return new ArrayBuffer(0); } };
    },
  });
  await Promise.all([
    vmClient.enqueueRange('/game/x64a.rpf', 4096, 8191),
    vmClient.enqueueRange('/game/x64b.rpf', 64, 127),
  ]);
  assert.equal(vmBodies.length, 1);
  assert.deepEqual(vmBodies[0], {
    ranges: [
      { path: '/game/x64a.rpf', start: 4096, length: 4096 },
      { path: '/game/x64b.rpf', start: 64, length: 64 },
    ],
  });
  vmClient.destroy();
});

test('End-to-end JS IoRangeBatchClient <-> real Python serve_local POST /__pg6_range_batch round-trip parity', async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-range-batch-parity-'));
  const dirs = {
    web: path.join(tmpRoot, 'web'),
    data: path.join(tmpRoot, 'data'),
    game: path.join(tmpRoot, 'game'),
    boot: path.join(tmpRoot, 'boot'),
  };
  for (const d of Object.values(dirs)) fs.mkdirSync(d, { recursive: true });

  const gameA = makePatternBytes(256 * 1024, 0x11);
  const gameB = makePatternBytes(96 * 1024, 0x22);
  const dataC = makePatternBytes(10_000, 0x33);
  const bootPgim = makePatternBytes(4096, 0x44);

  fs.writeFileSync(path.join(dirs.web, 'index.html'), '<!doctype html><html></html>');
  fs.writeFileSync(path.join(dirs.game, 'x64a.rpf'), gameA);
  fs.writeFileSync(path.join(dirs.game, 'x64b.rpf'), gameB);
  fs.writeFileSync(path.join(dirs.data, 'common.bin'), dataC);
  fs.writeFileSync(path.join(dirs.boot, 'guest.pgim'), bootPgim);
  fs.writeFileSync(path.join(dirs.boot, 'disallowed.exe'), Buffer.from('MZ-NOPE'));

  const server = await startRealServeLocal(dirs);
  try {
    const httpStatuses = [];
    const postPayloads = [];
    const spyFetch = async (url, init = {}) => {
      if ((init.method || 'GET').toUpperCase() === 'POST') {
        postPayloads.push(JSON.parse(init.body));
      }
      const res = await fetch(url, init);
      httpStatuses.push({ method: (init.method || 'GET').toUpperCase(), url: String(url), status: res.status });
      return res;
    };

    const client = new IoRangeBatchClient({ fetchImpl: spyFetch });

    // 1. Mixed multi-file batch with out-of-order offsets, 1-byte range, partial EOF,
    //    exact EOF, past-EOF 416, 404 missing, and 403 disallowed boot file.
    const mixedResults = await Promise.all([
      client.enqueueRange(`${server.origin}/game/x64a.rpf`, 131072, 135167),          // 4096 B
      client.enqueueRange(`${server.origin}/game/x64b.rpf`, 512, 2559),               // 2048 B
      client.enqueueRange(`${server.origin}/game/x64a.rpf`, 0, 0),                    // 1 B
      client.enqueueRange(`${server.origin}/data/common.bin`, 9900, 10499),           // partial EOF: 100 B
      client.enqueueRange(`${server.origin}/data/common.bin`, 9500, 9999),            // exact EOF: 500 B
      client.enqueueRange(`${server.origin}/game/x64b.rpf`, gameB.byteLength, gameB.byteLength + 63), // 416
      client.enqueueRange(`${server.origin}/game/missing.rpf`, 0, 63),                // 404
      client.enqueueRange(`${server.origin}/boot/disallowed.exe`, 0, 15),             // 403
      client.enqueueRange(`${server.origin}/boot/guest.pgim`, 128, 383),              // 256 B
    ]);

    assert.equal(postPayloads.length, 1, 'Expected exactly 1 POST /__pg6_range_batch');
    assert.equal(httpStatuses.length, 1, 'Expected zero fallback GETs');
    assert.equal(httpStatuses[0].status, 200, 'Expected HTTP 200 from real server (zero 400s)');
    for (const entry of postPayloads[0].ranges) {
      assert.equal(typeof entry.path, 'string');
      assert.equal(Number.isInteger(entry.start), true);
      assert.equal(Number.isInteger(entry.length), true);
      assert.equal('end' in entry, false);
    }

    assert.equal(mixedResults[0].status, 206);
    assert.equal(mixedResults[0].fromBatch, true);
    assert.equal(mixedResults[0].actualStart, 131072);
    assert.equal(mixedResults[0].actualEnd, 135167);
    assert.deepEqual(mixedResults[0].bytes, gameA.subarray(131072, 135168));

    assert.equal(mixedResults[1].status, 206);
    assert.equal(mixedResults[1].fromBatch, true);
    assert.deepEqual(mixedResults[1].bytes, gameB.subarray(512, 2560));

    assert.equal(mixedResults[2].status, 206);
    assert.equal(mixedResults[2].actualStart, 0);
    assert.equal(mixedResults[2].actualEnd, 0);
    assert.deepEqual(mixedResults[2].bytes, gameA.subarray(0, 1));

    // Partial EOF read: server returns clamped 100 bytes with flags=0; client infers EOF + knownTotal!
    assert.equal(mixedResults[3].status, 206);
    assert.equal(mixedResults[3].fromBatch, true);
    assert.equal(mixedResults[3].reachedEof, true);
    assert.equal(mixedResults[3].actualStart, 9900);
    assert.equal(mixedResults[3].actualEnd, 9999);
    assert.equal(mixedResults[3].knownTotal, dataC.byteLength);
    assert.deepEqual(mixedResults[3].bytes, dataC.subarray(9900, 10000));

    // Exact EOF read
    assert.equal(mixedResults[4].status, 206);
    assert.equal(mixedResults[4].fromBatch, true);
    assert.deepEqual(mixedResults[4].bytes, dataC.subarray(9500, 10000));

    // Past-EOF 416
    assert.equal(mixedResults[5].status, 416);
    assert.equal(mixedResults[5].ok, false);
    assert.equal(mixedResults[5].reachedEof, true);
    assert.equal(mixedResults[5].bytes.byteLength, 0);

    // 404 missing & 403 disallowed
    assert.equal(mixedResults[6].status, 404);
    assert.equal(mixedResults[6].ok, false);
    assert.equal(mixedResults[7].status, 403);
    assert.equal(mixedResults[7].ok, false);

    // Allowed boot file
    assert.equal(mixedResults[8].status, 206);
    assert.deepEqual(mixedResults[8].bytes, bootPgim.subarray(128, 384));

    // 2. Multi-chunk batch (40 concurrent ranges -> 2 POSTs of 32 + 8, zero 400s, zero GET fallbacks)
    const batch40 = [];
    for (let i = 0; i < 40; i += 1) {
      const start = i * 4096;
      batch40.push(client.enqueueRange(`${server.origin}/game/x64a.rpf`, start, start + 1023));
    }
    const res40 = await Promise.all(batch40);
    assert.equal(res40.length, 40);
    for (let i = 0; i < 40; i += 1) {
      assert.equal(res40[i].status, 206);
      assert.equal(res40[i].fromBatch, true);
      assert.deepEqual(res40[i].bytes, gameA.subarray(i * 4096, i * 4096 + 1024));
    }

    // 3. Explicit fetchRangesBatch
    const explicit = await client.fetchRangesBatch([
      { url: `${server.origin}/game/x64a.rpf`, start: 8192, end: 9215 },
      { url: `${server.origin}/game/x64b.rpf`, start: 4096, end: 5119 },
    ]);
    assert.equal(explicit.length, 2);
    assert.equal(explicit[0].fromBatch, true);
    assert.deepEqual(explicit[0].bytes, gameA.subarray(8192, 9216));
    assert.equal(explicit[1].fromBatch, true);
    assert.deepEqual(explicit[1].bytes, gameB.subarray(4096, 5120));

    const stats = client.getStats();
    assert.equal(stats.batchesSent, 4);
    assert.equal(stats.batchedRangesSent, 9 + 40 + 2);
    assert.equal(stats.batchFallbacks, 0, 'Zero batch fallbacks allowed against real server');
    assert.equal(stats.singleGetFetches, 0, 'Zero single GET fallbacks allowed');
    assert.equal(stats.frameDecodeErrors, 0);
    client.destroy();

    // 4. Full IoWorkerController.readBatch integration against real Python server
    const ctrlStatuses = [];
    const controller = new IoWorkerController({
      fetchImpl: async (url, init = {}) => {
        const res = await fetch(url, init);
        ctrlStatuses.push({ method: (init.method || 'GET').toUpperCase(), status: res.status });
        return res;
      },
      opfsDir: null,
      slabSize: 32 * 1024,
      slabMaxBytes: 512 * 1024,
      prefetchAheadSlabs: 0,
      rangeBatchEnabled: true,
    });
    await controller.init({
      dataBase: `${server.origin}/data/`,
      bootBase: `${server.origin}/boot/`,
      gameBase: `${server.origin}/game/`,
    });
    const readRes = await controller.readBatch([
      { id: 'r1', path: 'game/x64a.rpf', offset: 0, length: 4096 },
      { id: 'r2', path: 'game/x64a.rpf', offset: 128 * 1024, length: 4096 },
      { id: 'r3', path: 'game/x64b.rpf', offset: 64 * 1024, length: 2048 },
    ]);
    assert.equal(readRes.ok, true);
    assert.equal(readRes.succeeded, 3);
    assert.deepEqual(readRes.results[0].bytes, gameA.subarray(0, 4096));
    assert.deepEqual(readRes.results[1].bytes, gameA.subarray(128 * 1024, 128 * 1024 + 4096));
    assert.deepEqual(readRes.results[2].bytes, gameB.subarray(64 * 1024, 64 * 1024 + 2048));
    assert.ok(
      ctrlStatuses.some((s) => s.method === 'POST' && s.status === 200),
      'IoWorkerController.readBatch must succeed via POST /__pg6_range_batch HTTP 200',
    );
    assert.equal(
      ctrlStatuses.filter((s) => s.status === 400).length,
      0,
      'IoWorkerController.readBatch must produce zero HTTP 400 errors',
    );
    controller.destroy();
  } finally {
    await server.close();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
