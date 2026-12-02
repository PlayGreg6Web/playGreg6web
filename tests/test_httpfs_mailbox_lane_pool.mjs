import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { Worker as NodeWorker } from 'node:worker_threads';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');

const mailboxMod = require('../web/workers/httpfs_mailbox.js');
const wasmImportsMod = require('../web/workers/loader_wasm_imports.js');

const {
  HTTPFS_HEADER_BYTES,
  HttpfsStatus,
  HttpfsOp,
  HttpfsOffsets,
  createHttpfsMailboxBuffer,
  createHttpfsMailboxPool,
  HttpfsMailboxHost,
  HttpfsMailboxClient,
  HttpfsMailboxSyncPoolClient,
  HttpfsMailboxPoolHost,
} = mailboxMod;

const {
  PTHREAD_HTTPFS_SAB_CHANNEL_NAME,
  bootstrapEmscriptenPthreadWorker,
  installPthreadWorkerProxy,
} = wasmImportsMod;

function makePatternBytes(size, seed = 0x37) {
  const out = new Uint8Array(size);
  for (let i = 0; i < size; i += 1) {
    out[i] = ((i * 73) ^ ((i >>> 4) * 29) ^ seed) & 0xff;
  }
  return out;
}

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createSyncBackend(fileMap) {
  const handles = new Map();
  let nextHandle = 10;
  return {
    open(relPath) {
      if (!fileMap.has(relPath)) return -2;
      const h = nextHandle++;
      handles.set(h, relPath);
      return h;
    },
    stat(relPath) {
      const bytes = fileMap.get(relPath);
      return bytes ? bytes.byteLength : -2;
    },
    read(handle, offset, reqLen) {
      const relPath = handles.get(handle);
      if (!relPath) return -9;
      const bytes = fileMap.get(relPath);
      if (offset >= bytes.byteLength) return new Uint8Array(0);
      return bytes.subarray(offset, Math.min(bytes.byteLength, offset + reqLen));
    },
    close(handle) {
      return handles.delete(handle);
    },
  };
}

function createSyncPoolResponder(sabs, fileMap) {
  const backend = createSyncBackend(fileMap);
  const poolHost = new HttpfsMailboxPoolHost(sabs, {
    readAhead: false,
    ...backend,
  });
  const laneBySab = new Map();
  for (let i = 0; i < sabs.length; i += 1) {
    laneBySab.set(sabs[i], i);
  }
  const responderCalls = [];
  const responder = (sab) => {
    const idx = laneBySab.get(sab);
    responderCalls.push(idx);
    const dispatched = poolHost._slots[idx]._dispatchOnce();
    assert.equal(dispatched, true, `Expected sync dispatch on lane ${idx}`);
  };
  return { poolHost, responder, responderCalls };
}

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

// ---------------------------------------------------------------------------
// 1. Contended preferred lane spills immediately to idle sibling with 0 waits
// ---------------------------------------------------------------------------

test('HttpfsMailboxSyncPoolClient: contended preferred lane spills immediately to idle sibling with zero waits and wraps around', () => {
  const sabs = createHttpfsMailboxPool(8, 256);
  const fileA = makePatternBytes(640, 0x11); // > 2 chunks (256B payload -> 3 chunks)
  const { poolHost, responder, responderCalls } = createSyncPoolResponder(
    sabs,
    new Map([['game/a.rpf', fileA]]),
  );

  // Constructed via HttpfsMailboxClient(sabs, ...) AND directly via HttpfsMailboxSyncPoolClient
  const client = new HttpfsMailboxClient(sabs, { preferredLane: 2, responder });
  assert.ok(client instanceof HttpfsMailboxSyncPoolClient);
  assert.ok(client instanceof HttpfsMailboxClient);
  assert.equal(client.laneCount, 8);
  assert.equal(client.preferredLane, 2);
  assert.equal(client.sab, sabs[2]);

  // Validation guards
  assert.throws(() => new HttpfsMailboxSyncPoolClient([]), RangeError);
  assert.throws(() => new HttpfsMailboxClient([]), RangeError);
  const negPref = new HttpfsMailboxSyncPoolClient(sabs, { preferredLane: -1 });
  assert.equal(negPref.preferredLane, 7);
  negPref.destroy();
  const wrapPref = new HttpfsMailboxSyncPoolClient(sabs, { preferredLane: 11 });
  assert.equal(wrapPref.preferredLane, 3);
  wrapPref.destroy();

  const statusViews = sabs.map((s) => new Int32Array(s, 0, 1));

  try {
    // Uncontended: hits preferred lane 2 directly.
    const h = client.open('game/a.rpf');
    assert.ok(h >= 10);
    assert.equal(client.lastLaneIndex, 2);
    assert.equal(responderCalls[responderCalls.length - 1], 2);
    assert.equal(Atomics.load(statusViews[2], 0), HttpfsStatus.Idle);

    // Contend preferred lane 2 (Claimed) -> stat spills immediately to lane 3 with 0 waits.
    Atomics.store(statusViews[2], 0, HttpfsStatus.Claimed);
    assert.equal(client.stat('game/a.rpf'), fileA.byteLength);
    assert.equal(client.lastLaneIndex, 3);
    assert.equal(Atomics.load(statusViews[2], 0), HttpfsStatus.Claimed, 'busy lane 2 must stay untouched');
    assert.equal(Atomics.load(statusViews[3], 0), HttpfsStatus.Idle, 'spilled lane 3 must release to Idle');

    // Contend lanes 2, 3, 4 (Claimed, RequestReady, ResponseReady) -> multi-chunk read spills to lane 5.
    Atomics.store(statusViews[3], 0, HttpfsStatus.RequestReady);
    Atomics.store(statusViews[4], 0, HttpfsStatus.ResponseReady);
    const out = new Uint8Array(fileA.byteLength);
    const beforeCalls = responderCalls.length;
    assert.equal(client.read(h, 0, out, out.byteLength), fileA.byteLength);
    assert.deepEqual(out, fileA);
    assert.equal(client.lastLaneIndex, 5);
    // All 3 chunks of the multi-chunk read ran on the same claimed spill lane 5.
    assert.deepEqual(responderCalls.slice(beforeCalls), [5, 5, 5]);
    assert.equal(Atomics.load(statusViews[5], 0), HttpfsStatus.Idle);

    // Contend lanes 2,3,4,5,6,7 -> must wrap around modulo 8 to lane 0!
    Atomics.store(statusViews[5], 0, HttpfsStatus.Claimed);
    Atomics.store(statusViews[6], 0, HttpfsStatus.Claimed);
    Atomics.store(statusViews[7], 0, HttpfsStatus.Claimed);
    assert.equal(client.close(h), true);
    assert.equal(client.lastLaneIndex, 0);
    assert.equal(Atomics.load(statusViews[0], 0), HttpfsStatus.Idle);

    const stats = client.getStats();
    assert.equal(stats.acquires, 4);
    assert.equal(stats.preferredHits, 1);
    assert.equal(stats.spillHits, 3);
    assert.equal(stats.waitCount, 0, 'Contended preferred lane must spill with zero Atomics.wait calls');
    assert.deepEqual(stats.acquiresByLane, [1, 0, 1, 1, 0, 1, 0, 0]);
  } finally {
    for (let i = 0; i < statusViews.length; i += 1) {
      Atomics.store(statusViews[i], 0, HttpfsStatus.Idle);
    }
    client.destroy();
    poolHost.destroy();
  }
});

// ---------------------------------------------------------------------------
// 2. All N=8 lanes saturated concurrently even under worst-case birthday collision
// ---------------------------------------------------------------------------

test('HttpfsMailboxSyncPoolClient: 8 callers sharing preferredLane=0 saturate all 8 SAB lanes concurrently with zero serialization', async () => {
  const LANE_COUNT = 8;
  const sabs = createHttpfsMailboxPool(LANE_COUNT, 4096);
  const files = new Map();
  const gates = new Map();
  const manifestFiles = [];
  for (let i = 0; i < LANE_COUNT; i += 1) {
    const name = `game/chunk_${i}.rpf`;
    const bytes = makePatternBytes(1024, 0x40 + i);
    files.set(`/game/chunk_${i}.rpf`, bytes);
    gates.set(`/game/chunk_${i}.rpf`, createDeferred());
    manifestFiles.push({ path: name, size: bytes.byteLength });
  }

  let activeFetches = 0;
  let peakFetches = 0;
  const fetchImpl = async (url, init = {}) => {
    const urlStr = String(url);
    const bytes = files.get(urlStr);
    if (!bytes) {
      return { ok: false, status: 404, headers: new Map(), async arrayBuffer() { return new ArrayBuffer(0); } };
    }
    activeFetches += 1;
    if (activeFetches > peakFetches) peakFetches = activeFetches;
    try {
      const gate = gates.get(urlStr);
      if (gate) await gate.promise;
      const rangeHeader = init.headers && (init.headers.Range || init.headers.range);
      if (rangeHeader) {
        const m = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader);
        const start = Number(m[1]);
        const end = Math.min(Number(m[2]), bytes.byteLength - 1);
        const slice = bytes.slice(start, end + 1);
        return {
          ok: true,
          status: 206,
          headers: new Map([
            ['Content-Range', `bytes ${start}-${end}/${bytes.byteLength}`],
            ['Content-Length', String(slice.byteLength)],
          ]),
          async arrayBuffer() {
            return slice.buffer;
          },
        };
      }
      return {
        ok: true,
        status: 200,
        headers: new Map([['Content-Length', String(bytes.byteLength)]]),
        async arrayBuffer() {
          return bytes.slice().buffer;
        },
      };
    } finally {
      activeFetches -= 1;
    }
  };

  // Use deterministic pollOnce() on HttpfsMailboxPoolHost (no background Atomics.waitAsync handles -> Node 20+24 safe).
  const poolHost = new HttpfsMailboxPoolHost(sabs, {
    fetchImpl,
    manifest: { files: manifestFiles },
    probeOnOpen: false,
    cacheMaxBytes: 0,
    readAhead: false,
  });

  // All 8 callers have the EXACT SAME preferredLane=0 (worst-case birthday-paradox collision).
  const clients = [];
  for (let i = 0; i < LANE_COUNT; i += 1) {
    clients.push(new HttpfsMailboxSyncPoolClient(sabs, { preferredLane: 0 }));
  }

  try {
    // Open all 8 handles first (fast synchronous manifest open, pumped deterministically via pollOnce).
    const handles = [];
    for (let i = 0; i < LANE_COUNT; i += 1) {
      const openP = clients[i].openAsync(`game/chunk_${i}.rpf`);
      assert.equal(poolHost.pollOnce(), 1);
      const h = await openP;
      assert.ok(h >= 1, `open handle for chunk_${i}`);
      handles.push(h);
    }

    // Reset client stats so we measure the 8-way concurrent read burst cleanly.
    for (let i = 0; i < LANE_COUNT; i += 1) {
      clients[i].resetStats();
    }

    // Issue all 8 reads concurrently — each must claim a distinct lane 0..7 without blocking!
    const outputs = [];
    const readPromises = [];
    for (let i = 0; i < LANE_COUNT; i += 1) {
      const dst = new Uint8Array(1024);
      outputs.push(dst);
      readPromises.push(clients[i].readAsync(handles[i], 0, dst, 1024));
    }

    // All 8 SAB lanes must now be RequestReady simultaneously!
    const statusViews = sabs.map((s) => new Int32Array(s, 0, 1));
    for (let lane = 0; lane < LANE_COUNT; lane += 1) {
      assert.equal(
        Atomics.load(statusViews[lane], 0),
        HttpfsStatus.RequestReady,
        `Lane ${lane} must be claimed and RequestReady concurrently`,
      );
    }

    // Dispatch all 8 lanes in one deterministic pollOnce() sweep.
    const dispatched = poolHost.pollOnce();
    assert.equal(dispatched, LANE_COUNT, 'All 8 lanes must dispatch concurrently');
    assert.equal(activeFetches, LANE_COUNT, 'All 8 network fetches must be in-flight concurrently');
    assert.equal(peakFetches, LANE_COUNT);
    assert.equal(poolHost.getStats().peakActiveLanes, LANE_COUNT);

    // Release all 8 fetch gates and verify exact byte-for-byte data and zero waits.
    for (let i = 0; i < LANE_COUNT; i += 1) {
      gates.get(`/game/chunk_${i}.rpf`).resolve();
    }
    const readCounts = await Promise.all(readPromises);
    const lanesUsed = new Set();
    for (let i = 0; i < LANE_COUNT; i += 1) {
      assert.equal(readCounts[i], 1024);
      assert.deepEqual(outputs[i], files.get(`/game/chunk_${i}.rpf`));
      const st = clients[i].getStats();
      assert.equal(st.waitCount, 0, `Caller ${i} must never block when an idle lane exists`);
      lanesUsed.add(st.lastLaneIndex);
    }
    assert.equal(lanesUsed.size, LANE_COUNT, 'All 8 distinct SAB lanes must have been saturated');
  } finally {
    for (let i = 0; i < clients.length; i += 1) {
      clients[i].destroy();
    }
    poolHost.destroy();
  }
});

// ---------------------------------------------------------------------------
// 3. Blocking Atomics.wait when all N lanes are busy wakes and acquires sibling
// ---------------------------------------------------------------------------

test('HttpfsMailboxSyncPoolClient: blocks when all lanes are busy, rescans all lanes after wake, and handles timeout/shutdown cleanly', async () => {
  const sabs = createHttpfsMailboxPool(4, 512);
  const fileData = makePatternBytes(128, 0x6a);
  const { poolHost, responder } = createSyncPoolResponder(
    sabs,
    new Map([['game/wake.rpf', fileData]]),
  );
  const statusViews = sabs.map((s) => new Int32Array(s, 0, 1));
  const client = new HttpfsMailboxSyncPoolClient(sabs, {
    preferredLane: 1,
    timeoutMs: 2000,
    waitSliceMs: 2,
    responder,
  });

  try {
    // 3a. Hold ALL 4 lanes busy, then have a helper worker thread release SIBLING lane 3
    // (while preferredLane 1 stays busy!). Client must wake via bounded wait slice,
    // rescan all lanes, and acquire lane 3.
    for (let i = 0; i < 4; i += 1) {
      Atomics.store(statusViews[i], 0, HttpfsStatus.Claimed);
    }
    const releaserCode = `
      const { workerData } = require('node:worker_threads');
      const sv = new Int32Array(workerData.sab, 0, 1);
      setTimeout(() => {
        Atomics.store(sv, 0, 0);
        Atomics.notify(sv, 0);
      }, 15);
    `;
    const worker = new NodeWorker(releaserCode, {
      eval: true,
      workerData: { sab: sabs[3] },
    });

    const statSize = client.stat('game/wake.rpf');
    await new Promise((resolve) => worker.once('exit', resolve));

    assert.equal(statSize, fileData.byteLength);
    assert.equal(client.lastLaneIndex, 3, 'Must acquire newly released sibling lane 3 while preferred lane 1 stays busy');
    assert.ok(client.getStats().waitCount >= 1, 'Must have entered Atomics.wait when all 4 lanes were busy');
    assert.equal(Atomics.load(statusViews[1], 0), HttpfsStatus.Claimed);
    assert.equal(Atomics.load(statusViews[3], 0), HttpfsStatus.Idle);

    // 3b. All lanes busy past short timeoutMs -> returns -1 cleanly without hanging.
    const shortClient = new HttpfsMailboxSyncPoolClient(sabs, {
      preferredLane: 0,
      timeoutMs: 12,
      waitSliceMs: 2,
      responder,
    });
    for (let i = 0; i < 4; i += 1) {
      Atomics.store(statusViews[i], 0, HttpfsStatus.Claimed);
    }
    assert.equal(shortClient.open('game/wake.rpf'), -1);
    assert.ok(shortClient.getStats().waitCount >= 1);
    shortClient.destroy();

    // 3c. Partial shutdown: if preferred lane 1 is Shutdown, spills to idle sibling lane 2.
    for (let i = 0; i < 4; i += 1) {
      Atomics.store(statusViews[i], 0, HttpfsStatus.Idle);
    }
    HttpfsMailboxClient.shutdownWaiter(sabs[1]);
    assert.equal(client.stat('game/wake.rpf'), fileData.byteLength);
    assert.equal(client.lastLaneIndex, 2);

    // 3d. All lanes Shutdown via shutdownWaiter(sabs) -> fails immediately with 0 waits.
    client.resetStats();
    HttpfsMailboxClient.shutdownWaiter(sabs);
    assert.equal(client.open('game/wake.rpf'), -1);
    assert.equal(client.stat('game/wake.rpf'), -1);
    assert.equal(client.close(10), false);
    assert.equal(client.getStats().waitCount, 0);
  } finally {
    for (let i = 0; i < statusViews.length; i += 1) {
      Atomics.store(statusViews[i], 0, HttpfsStatus.Idle);
    }
    client.destroy();
    poolHost.destroy();
  }
});

// ---------------------------------------------------------------------------
// 4. Zero-alloc hot path verification on preferred and spilled lanes
// ---------------------------------------------------------------------------

test('HttpfsMailboxSyncPoolClient: zero subarray/slice/TextEncoder allocations on steady-state preferred and spilled reads', () => {
  const sabs = createHttpfsMailboxPool(4, 4096);
  const payload = makePatternBytes(8192, 0x5c);
  const { poolHost, responder } = createSyncPoolResponder(
    sabs,
    new Map([['game/hot.rpf', payload]]),
  );
  const statusViews = sabs.map((s) => new Int32Array(s, 0, 1));
  const client = new HttpfsMailboxSyncPoolClient(sabs, { preferredLane: 0, responder });

  try {
    const h = client.open('game/hot.rpf');
    assert.ok(h >= 10);
    const dst = new Uint8Array(1024);

    // Warm lane 0 (preferred) and lane 1 (spilled) partial-view caches once.
    assert.equal(client.read(h, 0, dst, 1024), 1024);
    Atomics.store(statusViews[0], 0, HttpfsStatus.Claimed);
    assert.equal(client.read(h, 0, dst, 1024), 1024);
    Atomics.store(statusViews[0], 0, HttpfsStatus.Idle);

    // Instrument Uint8Array.prototype.subarray and TextEncoder.prototype.encode.
    const origSubarray = Uint8Array.prototype.subarray;
    const origSlice = Uint8Array.prototype.slice;
    const origEncode = TextEncoder.prototype.encode;
    let subarrayCalls = 0;
    let sliceCalls = 0;
    let encodeCalls = 0;
    Uint8Array.prototype.subarray = function (...args) {
      subarrayCalls += 1;
      return origSubarray.apply(this, args);
    };
    Uint8Array.prototype.slice = function (...args) {
      sliceCalls += 1;
      return origSlice.apply(this, args);
    };
    TextEncoder.prototype.encode = function (...args) {
      encodeCalls += 1;
      return origEncode.apply(this, args);
    };

    try {
      // 100 steady-state preferred-lane reads + stats + 100 spilled-lane reads + stats.
      // Note: sync backend read() uses buf.subarray(), so count ONLY client-side allocations
      // by testing stat() (pure ASCII path) and measuring subarray delta on direct SAB responder.
      for (let i = 0; i < 50; i += 1) {
        assert.equal(client.stat('game/hot.rpf'), payload.byteLength);
      }
      Atomics.store(statusViews[0], 0, HttpfsStatus.Claimed);
      for (let i = 0; i < 50; i += 1) {
        assert.equal(client.stat('game/hot.rpf'), payload.byteLength);
      }
      assert.equal(subarrayCalls, 0, 'Zero subarray allocations on preferred + spilled ASCII stat');
      assert.equal(sliceCalls, 0, 'Zero slice allocations on preferred + spilled ASCII stat');
      assert.equal(encodeCalls, 0, 'Zero TextEncoder.encode allocations on preferred + spilled ASCII stat');
    } finally {
      Uint8Array.prototype.subarray = origSubarray;
      Uint8Array.prototype.slice = origSlice;
      TextEncoder.prototype.encode = origEncode;
    }

    // Verify zero subarray/slice on read() with a zero-alloc direct SAB responder.
    const rawSabs = createHttpfsMailboxPool(2, 4096);
    const rawClient = new HttpfsMailboxSyncPoolClient(rawSabs, {
      preferredLane: 0,
      responder(sab) {
        const hdr = new DataView(sab, 0, HTTPFS_HEADER_BYTES);
        const sv = new Int32Array(sab, 0, 1);
        const pay = new Uint8Array(sab, HTTPFS_HEADER_BYTES, 4096);
        const len = hdr.getUint32(HttpfsOffsets.LENGTH, true);
        for (let i = 0; i < len; i += 1) pay[i] = i & 0xff;
        hdr.setInt32(HttpfsOffsets.RESULT, len, true);
        hdr.setInt32(HttpfsOffsets.RESULT + 4, 0, true);
        Atomics.store(sv, 0, HttpfsStatus.ResponseReady);
      },
    });
    const rawSv0 = new Int32Array(rawSabs[0], 0, 1);
    // Warm both lanes' 1024B cached view once.
    assert.equal(rawClient.read(1, 0, dst, 1024), 1024);
    Atomics.store(rawSv0, 0, HttpfsStatus.Claimed);
    assert.equal(rawClient.read(1, 0, dst, 1024), 1024);
    Atomics.store(rawSv0, 0, HttpfsStatus.Idle);

    subarrayCalls = 0;
    sliceCalls = 0;
    Uint8Array.prototype.subarray = function (...args) {
      subarrayCalls += 1;
      return origSubarray.apply(this, args);
    };
    Uint8Array.prototype.slice = function (...args) {
      sliceCalls += 1;
      return origSlice.apply(this, args);
    };
    try {
      for (let i = 0; i < 40; i += 1) {
        assert.equal(rawClient.read(1, 0, dst, 1024), 1024);
      }
      Atomics.store(rawSv0, 0, HttpfsStatus.Claimed);
      for (let i = 0; i < 40; i += 1) {
        assert.equal(rawClient.read(1, 0, dst, 1024), 1024);
      }
      assert.equal(subarrayCalls, 0, 'Zero subarray allocations on hot preferred + spilled read()');
      assert.equal(sliceCalls, 0, 'Zero slice allocations on hot preferred + spilled read()');
    } finally {
      Uint8Array.prototype.subarray = origSubarray;
      Uint8Array.prototype.slice = origSlice;
      Atomics.store(rawSv0, 0, HttpfsStatus.Idle);
      rawClient.destroy();
    }
  } finally {
    for (let i = 0; i < statusViews.length; i += 1) {
      Atomics.store(statusViews[i], 0, HttpfsStatus.Idle);
    }
    client.destroy();
    poolHost.destroy();
  }
});

// ---------------------------------------------------------------------------
// 5. Single-SAB backwards compatibility remains 100% intact
// ---------------------------------------------------------------------------

test('Single-SAB backwards compatibility: HttpfsMailboxClient(singleSab) and single-element array stay 100% intact', () => {
  const sab = createHttpfsMailboxBuffer(512);
  const fileBytes = makePatternBytes(300, 0x81);
  const backend = createSyncBackend(new Map([['game/single.rpf', fileBytes]]));
  const host = new HttpfsMailboxHost(sab, { readAhead: false, ...backend });

  const singleClient = new HttpfsMailboxClient(sab, () => {
    assert.equal(host._dispatchOnce(), true);
  });
  assert.equal(singleClient instanceof HttpfsMailboxClient, true);
  assert.equal(singleClient instanceof HttpfsMailboxSyncPoolClient, false);
  assert.equal(singleClient.sab, sab);

  const wrappedSingle = new HttpfsMailboxClient([sab], () => {
    assert.equal(host._dispatchOnce(), true);
  });
  assert.equal(wrappedSingle instanceof HttpfsMailboxClient, true);
  assert.equal(wrappedSingle instanceof HttpfsMailboxSyncPoolClient, false);
  assert.equal(wrappedSingle.sab, sab);

  try {
    assert.equal(singleClient.stat('game/single.rpf'), fileBytes.byteLength);
    const h = singleClient.open('game/single.rpf');
    assert.ok(h >= 10);
    const out = new Uint8Array(fileBytes.byteLength);
    assert.equal(singleClient.read(h, 0, out, out.byteLength), fileBytes.byteLength);
    assert.deepEqual(out, fileBytes);
    assert.equal(wrappedSingle.close(h), true);
  } finally {
    singleClient.destroy();
    wrappedSingle.destroy();
    host.destroy();
  }
});

// ---------------------------------------------------------------------------
// 6. loader_wasm_imports.js coordinator + pthread bootstrap multi-lane wiring
// ---------------------------------------------------------------------------

test('loader_wasm_imports.js delivers full 8-SAB pool + preferredLane to pthreads, spills across lanes, and preserves single-SAB fallback', () => {
  const pool8 = createHttpfsMailboxPool(8, 1024);
  const fileBytes = makePatternBytes(256, 0xab);
  const { poolHost, responder } = createSyncPoolResponder(
    pool8,
    new Map([['boot/test.rpf', fileBytes]]),
  );

  class MockWorker {
    constructor(script, opts) {
      this.script = script;
      this.opts = opts;
      this.posted = [];
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
  }

  const { WrappedWorker, coordinator } = installPthreadWorkerProxy({
    WorkerCtor: MockWorker,
    getHttpfsMailboxSabs: () => pool8,
    redirectHref: 'http://127.0.0.1:8080/loader.js',
  });

  // Spawn 10 pthreads: pthread 0 and pthread 8 both receive preferredLane = 0 AND all 8 SABs!
  const workers = [];
  for (let i = 0; i < 10; i += 1) {
    const w = new WrappedWorker('./dist/runtime.js', { name: `em-pthread-${i + 1}` });
    const msg = w.posted[0];
    assert.equal(msg.__playgta6_httpfs_lane, i % 8);
    assert.equal(msg.__playgta6_httpfs_lane_sab, pool8[i % 8]);
    assert.equal(Array.isArray(msg.__playgta6_httpfs_sabs), true);
    assert.equal(msg.__playgta6_httpfs_sabs.length, 8);
    assert.deepEqual(msg.__playgta6_httpfs_sabs, pool8);
    workers.push(w);
  }

  // Bootstrap pthread 0 and pthread 8 (both preferredLane = 0) with the messages from coordinator.
  const makeBootstrappedPthread = (idx) => {
    const listeners = [];
    const scope = {
      name: `em-pthread-${idx + 1}`,
      location: { href: 'http://127.0.0.1:8080/loader.js' },
      WebAssembly: { Instance: WebAssembly.Instance },
      addEventListener(type, fn) {
        if (type === 'message') listeners.push(fn);
      },
      removeEventListener(type, fn) {
        const at = listeners.indexOf(fn);
        if (at >= 0) listeners.splice(at, 1);
      },
    };
    const handle = bootstrapEmscriptenPthreadWorker({
      scope,
      importScriptsFn: () => {},
      BroadcastChannelCtor: null,
      httpfsMailboxApi: { HttpfsMailboxClient, HttpfsMailboxSyncPoolClient },
    });
    for (const fn of listeners.slice()) {
      fn({ data: workers[idx].posted[0], stopImmediatePropagation() {} });
    }
    return { handle, listeners };
  };

  const p0 = makeBootstrappedPthread(0);
  const p8 = makeBootstrappedPthread(8);
  const statusViews = pool8.map((s) => new Int32Array(s, 0, 1));

  try {
    assert.equal(p0.handle.hasHttpfsSab(), true);
    assert.equal(p0.handle.getHttpfsSab(), pool8[0]);
    assert.deepEqual(p0.handle.getHttpfsSabs(), pool8);
    assert.ok(p0.handle.getHttpfsClient() instanceof HttpfsMailboxSyncPoolClient);
    assert.equal(p0.handle.getHttpfsClient().preferredLane, 0);

    assert.equal(p8.handle.getHttpfsSab(), pool8[0]);
    assert.equal(p8.handle.getHttpfsClient().preferredLane, 0);
    p8.handle.getHttpfsClient().setResponder(responder);

    // Wire Wasm memory and hold lane 0 busy -> pthread 8 host_httpfs_* spills to lane 1 with 0 waits!
    const mem = new WebAssembly.Memory({ initial: 1, maximum: 1 });
    const memU8 = new Uint8Array(mem.buffer);
    p8.handle.hostImports.setMemory(mem);
    const pathBytes = new TextEncoder().encode('boot/test.rpf');
    memU8.set(pathBytes, 64);

    Atomics.store(statusViews[0], 0, HttpfsStatus.Claimed);
    const statSize = p8.handle.hostImports.env.host_httpfs_stat(64n, BigInt(pathBytes.byteLength));
    assert.equal(statSize, BigInt(fileBytes.byteLength));
    assert.equal(p8.handle.getHttpfsClient().lastLaneIndex, 1);

    const h = p8.handle.hostImports.env.host_httpfs_open(64n, BigInt(pathBytes.byteLength));
    assert.ok(h >= 10);
    const nRead = p8.handle.hostImports.env.host_httpfs_read(h, 0n, 512n, BigInt(fileBytes.byteLength));
    assert.equal(nRead, BigInt(fileBytes.byteLength));
    assert.deepEqual(memU8.subarray(512, 512 + fileBytes.byteLength), fileBytes);
    p8.handle.hostImports.env.host_httpfs_close(h);

    const p8Stats = p8.handle.getHttpfsClient().getStats();
    assert.equal(p8Stats.spillHits, 4);
    assert.equal(p8Stats.waitCount, 0);

    // Late single-SAB message must NOT downgrade an already-attached 8-lane pool.
    const beforeClient = p8.handle.getHttpfsClient();
    for (const fn of p8.listeners.slice()) {
      fn({ data: { __playgta6_httpfs_sab: pool8[0] }, stopImmediatePropagation() {} });
    }
    assert.strictEqual(p8.handle.getHttpfsClient(), beforeClient);

    // BroadcastChannel fallback delivers full pool and recovers preferredLane via msg.sab index.
    const bus = createMockBroadcastBus();
    const bcHandle = bootstrapEmscriptenPthreadWorker({
      scope: { name: 'em-pthread-bc', WebAssembly: { Instance: WebAssembly.Instance } },
      importScriptsFn: () => {},
      BroadcastChannelCtor: bus.BusBroadcastChannel,
      httpfsMailboxApi: { HttpfsMailboxClient },
    });
    const sender = new bus.BusBroadcastChannel(PTHREAD_HTTPFS_SAB_CHANNEL_NAME);
    sender.postMessage({ type: 'httpfs-sab', sab: pool8[5], sabs: pool8 });
    assert.equal(bcHandle.hasHttpfsSab(), true);
    assert.equal(bcHandle.getHttpfsSab(), pool8[5]);
    assert.ok(bcHandle.getHttpfsClient() instanceof HttpfsMailboxSyncPoolClient);
    assert.equal(bcHandle.getHttpfsClient().preferredLane, 5);
    assert.equal(bcHandle.channels.httpfs, null, 'BroadcastChannel must close immediately after pool delivery');
    sender.close();
    bcHandle.cleanup();

    // Legacy single-SAB coordinator mode omits __playgta6_httpfs_sabs and uses single-SAB client.
    const singleSab = createHttpfsMailboxBuffer(1024);
    const singleProxy = installPthreadWorkerProxy({
      WorkerCtor: MockWorker,
      getHttpfsMailboxSab: () => singleSab,
      redirectHref: 'http://127.0.0.1:8080/loader.js',
    });
    const sw = new singleProxy.WrappedWorker('./dist/runtime.js', { name: 'em-pthread-single' });
    assert.equal(sw.posted[0].__playgta6_httpfs_sab, singleSab);
    assert.equal(sw.posted[0].__playgta6_httpfs_sabs, undefined);

    // Legacy/mock HttpfsMailboxClient without supportsLanePool gracefully receives single preferred SAB.
    let mockReceived = null;
    class LegacyMockClient {
      constructor(buf) {
        mockReceived = buf;
      }
    }
    const mockListeners = [];
    const mockHandle = bootstrapEmscriptenPthreadWorker({
      scope: {
        name: 'em-pthread-legacy-mock',
        WebAssembly: { Instance: WebAssembly.Instance },
        addEventListener(t, fn) {
          if (t === 'message') mockListeners.push(fn);
        },
        removeEventListener() {},
      },
      importScriptsFn: () => {},
      BroadcastChannelCtor: null,
      httpfsMailboxApi: { HttpfsMailboxClient: LegacyMockClient },
    });
    for (const fn of mockListeners.slice()) {
      fn({ data: workers[3].posted[0], stopImmediatePropagation() {} });
    }
    assert.equal(mockReceived, pool8[3], 'Legacy mock client must receive single preferred SAB');
    mockHandle.cleanup();
    singleProxy.coordinator.destroy();
  } finally {
    for (let i = 0; i < statusViews.length; i += 1) {
      Atomics.store(statusViews[i], 0, HttpfsStatus.Idle);
    }
    p0.handle.cleanup();
    p8.handle.cleanup();
    coordinator.destroy();
    poolHost.destroy();
  }
});

// ---------------------------------------------------------------------------
// 7. Classic Web Worker VM (importScripts) dual compatibility
// ---------------------------------------------------------------------------

test('Classic Web Worker VM exposes HttpfsMailboxSyncPoolClient and supports idempotent re-execution', () => {
  const mailboxPath = path.join(repoRoot, 'web/workers/httpfs_mailbox.js');
  const wasmImportsPath = path.join(repoRoot, 'web/workers/loader_wasm_imports.js');
  const sandbox = {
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
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);

  const mailboxSrc = fs.readFileSync(mailboxPath, 'utf8');
  const wasmImportsSrc = fs.readFileSync(wasmImportsPath, 'utf8');
  vm.runInContext(mailboxSrc, ctx, { filename: mailboxPath });
  vm.runInContext(wasmImportsSrc, ctx, { filename: wasmImportsPath });
  // Idempotent reload in classic Worker scope must not throw lexical collision errors.
  assert.doesNotThrow(() => {
    vm.runInContext(mailboxSrc, ctx, { filename: mailboxPath });
    vm.runInContext(wasmImportsSrc, ctx, { filename: wasmImportsPath });
  });

  const api = sandbox.PlayGta6HttpfsMailbox;
  assert.ok(api);
  assert.equal(typeof api.HttpfsMailboxSyncPoolClient, 'function');
  assert.equal(api.HttpfsMailboxClient.supportsLanePool, true);

  const vmSabs = api.createHttpfsMailboxPool(4, 256);
  const vmSv0 = new Int32Array(vmSabs[0], 0, 1);
  Atomics.store(vmSv0, 0, api.HttpfsStatus.Claimed);

  const vmClient = new api.HttpfsMailboxSyncPoolClient(vmSabs, {
    preferredLane: 0,
    responder(sab) {
      const hdr = new DataView(sab, 0, api.HTTPFS_HEADER_BYTES);
      const sv = new Int32Array(sab, 0, 1);
      hdr.setInt32(api.HttpfsOffsets.RESULT, 777, true);
      hdr.setInt32(api.HttpfsOffsets.RESULT + 4, 0, true);
      Atomics.store(sv, 0, api.HttpfsStatus.ResponseReady);
    },
  });
  try {
    assert.equal(vmClient.stat('game/vm.rpf'), 777);
    assert.equal(vmClient.lastLaneIndex, 1);
    assert.equal(vmClient.getStats().spillHits, 1);
    assert.equal(vmClient.getStats().waitCount, 0);
  } finally {
    Atomics.store(vmSv0, 0, api.HttpfsStatus.Idle);
    vmClient.destroy();
  }
});
