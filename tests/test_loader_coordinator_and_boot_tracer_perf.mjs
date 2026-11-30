import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import {
  ALL_BOOT_MILESTONES,
  BootTracer,
  TRAP_KIND,
  isFaultRecordLine as tracerIsFaultRecordLine,
  parseFaultRecordLine as tracerParseFaultRecordLine,
  parseLogLine,
} from '../web/telemetry/boot_tracer.js';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');

const faultDiag = require('../web/workers/loader_fault_diagnostics.js');
const envHelpers = require('../web/workers/loader_env_helpers.js');
const wasmImports = require('../web/workers/loader_wasm_imports.js');
const splashMod = require('../web/ui/splash_overlay.js');

const {
  sanitizeFaultText,
  isFaultRecordLine,
  parseFaultRecordLine,
  normalizeShaderHashHex,
  sanitizeMissingShadersList,
  sanitizeFallbackStats,
  sanitizeRenderStateStats,
  sanitizeGpuMemoryStats,
  sanitizeFrameStats,
  isGpuTelemetryMessage,
  sanitizeGpuAdapterForTelemetry,
  pickTelemetryBoolean,
  pickTelemetryBooleanOrNull,
  pickTelemetryNumberOrNull,
  pickTelemetryFiniteNumber,
  applySwapchainProbeTelemetryFields,
  sanitizeIoWorkerStats,
} = faultDiag;

const {
  sanitizeHttpfsRelPath,
  normalizeBootHttpfsPath,
  isEmscriptenPthreadWorkerName,
  sanitizeWasmMetrics,
  parseGuestManifest,
} = envHelpers;

const {
  createPthreadPoolCoordinator,
  installPthreadWorkerProxy,
  bootstrapEmscriptenPthreadWorker,
  stripWireBytesFromPthreadMessage,
} = wasmImports;

const { SplashOverlayController } = splashMod;

// ---------------------------------------------------------------------------
// Helpers for mock Worker, MessageChannel, BroadcastChannel, and Spy DOM
// ---------------------------------------------------------------------------

class FakeWorker {
  constructor(url, opts) {
    this.url = url;
    this.opts = opts;
    this.name = opts && opts.name ? opts.name : '';
    this.posted = [];
    this.terminated = false;
    this._listeners = new Map();
    this.onmessage = null;
    this.onerror = null;
  }

  addEventListener(type, fn) {
    let set = this._listeners.get(type);
    if (!set) {
      set = new Set();
      this._listeners.set(type, set);
    }
    set.add(fn);
  }

  removeEventListener(type, fn) {
    const set = this._listeners.get(type);
    if (set) {
      set.delete(fn);
    }
  }

  postMessage(msg, transfer) {
    this.posted.push({ msg, transfer });
  }

  emitMessage(data) {
    const ev = { data };
    if (typeof this.onmessage === 'function') {
      this.onmessage(ev);
    }
    const set = this._listeners.get('message');
    if (set) {
      for (const fn of Array.from(set)) {
        fn(ev);
      }
    }
  }

  emitError(err) {
    const ev = { message: String(err || 'worker error') };
    if (typeof this.onerror === 'function') {
      this.onerror(ev);
    }
    const set = this._listeners.get('error');
    if (set) {
      for (const fn of Array.from(set)) {
        fn(ev);
      }
    }
  }

  terminate() {
    this.terminated = true;
  }

  listenerCount(type) {
    const set = this._listeners.get(type);
    return set ? set.size : 0;
  }
}

function createFakeMessageChannelCtor() {
  const createdPorts = [];
  class FakePort {
    constructor() {
      this.peer = null;
      this.onmessage = null;
      this.closed = false;
      this.sent = [];
      createdPorts.push(this);
    }
    postMessage(data, transfer) {
      if (this.closed) {
        throw new Error('port closed');
      }
      this.sent.push({ data, transfer });
      if (this.peer && !this.peer.closed && typeof this.peer.onmessage === 'function') {
        this.peer.onmessage({ data });
      }
    }
    close() {
      this.closed = true;
      this.onmessage = null;
    }
  }
  class FakeMessageChannel {
    constructor() {
      this.port1 = new FakePort();
      this.port2 = new FakePort();
      this.port1.peer = this.port2;
      this.port2.peer = this.port1;
    }
  }
  return { FakeMessageChannel, createdPorts };
}

function createSpyDom() {
  const counters = {
    textWrites: 0,
    attrWrites: 0,
    attrRemoves: 0,
    styleWrites: 0,
    hiddenWrites: 0,
    classMutations: 0,
  };
  const resetCounters = () => {
    counters.textWrites = 0;
    counters.attrWrites = 0;
    counters.attrRemoves = 0;
    counters.styleWrites = 0;
    counters.hiddenWrites = 0;
    counters.classMutations = 0;
  };
  const totalWrites = () =>
    counters.textWrites +
    counters.attrWrites +
    counters.attrRemoves +
    counters.styleWrites +
    counters.hiddenWrites +
    counters.classMutations;

  class SpyElement {
    constructor(tagName) {
      this.tagName = String(tagName || 'div').toUpperCase();
      this.children = [];
      this.parentNode = null;
      this._attrs = new Map();
      this._listeners = new Map();
      this._textContent = '';
      this._innerHTML = '';
      this._hidden = false;
      this._className = '';
      const classes = new Set();
      this._classes = classes;
      this.classList = {
        add: (...names) => {
          counters.classMutations += 1;
          for (const n of names) classes.add(n);
          this._className = Array.from(classes).join(' ');
        },
        remove: (...names) => {
          counters.classMutations += 1;
          for (const n of names) classes.delete(n);
          this._className = Array.from(classes).join(' ');
        },
        contains: (n) => classes.has(n),
      };
      const styleBacking = Object.create(null);
      this.style = new Proxy(styleBacking, {
        set(target, prop, value) {
          counters.styleWrites += 1;
          target[prop] = value;
          return true;
        },
        get(target, prop) {
          if (prop === 'setProperty') {
            return (k, v) => {
              counters.styleWrites += 1;
              target[k] = v;
            };
          }
          return target[prop] || '';
        },
      });
    }

    get className() {
      return this._className;
    }
    set className(val) {
      this._className = String(val || '');
      this._classes.clear();
      for (const tok of this._className.split(/\s+/)) {
        if (tok) this._classes.add(tok);
      }
    }

    get textContent() {
      return this._textContent;
    }
    set textContent(val) {
      counters.textWrites += 1;
      this._textContent = String(val ?? '');
    }

    get innerHTML() {
      return this._innerHTML;
    }
    set innerHTML(val) {
      this._innerHTML = String(val ?? '');
    }

    get hidden() {
      return this._hidden;
    }
    set hidden(val) {
      counters.hiddenWrites += 1;
      this._hidden = Boolean(val);
    }

    setAttribute(name, value) {
      counters.attrWrites += 1;
      this._attrs.set(String(name), String(value));
    }
    getAttribute(name) {
      return this._attrs.has(String(name)) ? this._attrs.get(String(name)) : null;
    }
    removeAttribute(name) {
      counters.attrRemoves += 1;
      this._attrs.delete(String(name));
    }

    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
      return child;
    }
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) {
        this.children.splice(idx, 1);
        child.parentNode = null;
      }
      return child;
    }

    addEventListener(type, fn) {
      let set = this._listeners.get(type);
      if (!set) {
        set = new Set();
        this._listeners.set(type, set);
      }
      set.add(fn);
    }
    removeEventListener(type, fn) {
      const set = this._listeners.get(type);
      if (set) set.delete(fn);
    }

    querySelector(selector) {
      const cls = selector.startsWith('.') ? selector.slice(1) : null;
      const walk = (node) => {
        for (const child of node.children) {
          if (cls && child.classList.contains(cls)) return child;
          const found = walk(child);
          if (found) return found;
        }
        return null;
      };
      return walk(this);
    }
  }

  const head = new SpyElement('head');
  const body = new SpyElement('body');
  const docListeners = new Map();
  const doc = {
    head,
    body,
    createElement: (tag) => new SpyElement(tag),
    querySelector: () => null,
    addEventListener(type, fn) {
      let set = docListeners.get(type);
      if (!set) {
        set = new Set();
        docListeners.set(type, set);
      }
      set.add(fn);
    },
    removeEventListener(type, fn) {
      const set = docListeners.get(type);
      if (set) set.delete(fn);
    },
    listenerCount(type) {
      const set = docListeners.get(type);
      return set ? set.size : 0;
    },
  };

  return { doc, counters, resetCounters, totalWrites, SpyElement };
}

// ---------------------------------------------------------------------------
// 1. loader_fault_diagnostics.js: 60 Hz zero-churn & strict redaction parity
// ---------------------------------------------------------------------------

test('loader_fault_diagnostics: 60 Hz sanitizeFrameStats, isGpuTelemetryMessage, missingShaders, fallbackStats, and pickTelemetry* parity', () => {
  // isGpuTelemetryMessage
  assert.equal(isGpuTelemetryMessage(null), false);
  assert.equal(isGpuTelemetryMessage([]), false);
  assert.equal(isGpuTelemetryMessage({ type: 'log', text: 'hello' }), false);
  assert.equal(isGpuTelemetryMessage({ type: 'gpu-stats' }), true);
  assert.equal(isGpuTelemetryMessage({ type: 'frame-presented', frame: 1 }), true);
  assert.equal(isGpuTelemetryMessage({ missingShaders: [] }), true);
  assert.equal(isGpuTelemetryMessage({ frameStats: { framesPresented: 10 } }), true);
  assert.equal(isGpuTelemetryMessage({ gpuMemory: { liveBufferBytes: 1024 } }), true);

  // sanitizeMissingShadersList reuses shared frozen empty array when absent/empty/all-invalid
  const emptyA = sanitizeMissingShadersList([]);
  const emptyB = sanitizeMissingShadersList(null);
  const emptyC = sanitizeMissingShadersList([null, { hash: 'not-hex', stage: 'vs' }]);
  assert.strictEqual(emptyA, emptyB);
  assert.strictEqual(emptyA, emptyC);
  assert.deepEqual(emptyA, []);
  assert.equal(Object.isFrozen(emptyA), true);

  // Already-canonical hash string fast path preserves exact string reference
  const canonicalHash = '0x0123456789abcdef';
  assert.strictEqual(normalizeShaderHashHex(canonicalHash), canonicalHash);
  assert.equal(normalizeShaderHashHex('0xAB'), '0x00000000000000ab');
  assert.equal(normalizeShaderHashHex(255), '0x00000000000000ff');
  assert.equal(normalizeShaderHashHex(0xdeadbeefn), '0x00000000deadbeef');
  assert.equal(normalizeShaderHashHex('0x10000000000000000'), null);
  assert.equal(normalizeShaderHashHex(-1), null);

  // Non-array iterable works without Array.from intermediate allocation and handles throwing iterables
  const shaderSet = new Set([
    { hash: canonicalHash, stage: 'ps', hits: 7, firstSeenMs: 12.5, lastSeenMs: 42 },
    { shaderHash: 0x10, stage: 3, drawCount: 2 },
  ]);
  const sanitizedList = sanitizeMissingShadersList(shaderSet);
  assert.deepEqual(sanitizedList, [
    { hash: canonicalHash, stage: 'fragment', hits: 7, firstSeenMs: 12.5, lastSeenMs: 42 },
    { hash: '0x0000000000000010', stage: 'compute', hits: 2 },
  ]);
  const throwingIter = {
    [Symbol.iterator]() {
      return {
        next() {
          throw new Error('iter-boom');
        },
      };
    },
  };
  assert.strictEqual(sanitizeMissingShadersList(throwingIter), emptyA);

  // sanitizeFallbackStats returns null when absent and exact values when present
  assert.equal(sanitizeFallbackStats(null), null);
  assert.equal(sanitizeFallbackStats(undefined), null);
  assert.deepEqual(sanitizeFallbackStats({ packHits: 80, fallbackHits: 15, builtinHits: 5 }), {
    totalLookups: 100,
    packHits: 80,
    fallbackHits: 15,
    builtinHits: 5,
    hitRatePct: 80,
    overflowMissingCount: 0,
  });

  // sanitizeRenderStateStats core + optional parity
  assert.equal(sanitizeRenderStateStats(null), null);
  assert.equal(sanitizeRenderStateStats([]), null);
  assert.deepEqual(
    sanitizeRenderStateStats({
      computeDispatchCount: 12,
      computePipelineCount: 4,
      autoLayoutFallbacks: 1,
      bindGroupKindMismatches: 0,
      dynamicOffsetRemaps: 9,
      remappedBindGroupEvictions: 2,
    }),
    {
      computeDispatchCount: 12,
      computePipelineCount: 4,
      autoLayoutFallbacks: 1,
      bindGroupKindMismatches: 0,
      dynamicOffsetRemaps: 9,
      remappedBindGroupEvictions: 2,
    },
  );

  // sanitizeFrameStats with nested + flat gpuMemory fallback parity
  const frameOut = sanitizeFrameStats({
    type: 'gpu-stats',
    frameStats: {
      framesPresented: 120,
      droppedFrames: 2,
      drawCalls: 450,
      realPackDrawCount: 440,
      fallbackDrawCount: 10,
      computeDispatches: 32,
      packetsProcessed: 1500,
    },
    liveBufferBytes: 1000,
    liveTextureBytes: 2000,
    stagingPoolBytes: 500,
  });
  assert.deepEqual(frameOut, {
    framesPresented: 120,
    droppedFrames: 2,
    drawCalls: 450,
    realPackDrawCount: 440,
    fallbackDrawCount: 10,
    computeDispatches: 32,
    packetCount: 1500,
    packetsProcessed: 1500,
    vramBytes: 3500,
    gpuMemory: {
      liveBufferBytes: 1000,
      liveTextureBytes: 2000,
      stagingPoolBytes: 500,
      totalLiveGpuBytes: 3500,
    },
  });

  // Direct sanitizeGpuMemoryStats parity
  assert.equal(sanitizeGpuMemoryStats(null, []), null);
  assert.deepEqual(sanitizeGpuMemoryStats({ liveBufferBytes: 64, customMetric: 12 }, null), {
    liveBufferBytes: 64,
    customMetric: 12,
    totalLiveGpuBytes: 64,
  });

  // pickTelemetry* frozen sentinel identity reuse (zero miss/boolean/null allocs)
  const miss1 = pickTelemetryFiniteNumber([{}], ['x']);
  const miss2 = pickTelemetryBoolean([{}], ['y']);
  assert.strictEqual(miss1, miss2);
  assert.deepEqual(miss1, { found: false, value: undefined });
  assert.strictEqual(
    pickTelemetryBoolean([{ a: true }], ['a']),
    pickTelemetryBooleanOrNull([{ a: true }], ['a']),
  );
  assert.strictEqual(
    pickTelemetryBooleanOrNull([{ a: null }], ['a']),
    pickTelemetryNumberOrNull([{ a: null }], ['a']),
  );

  // applySwapchainProbeTelemetryFields parity (camelCase + snake_case)
  const probeTarget = {};
  applySwapchainProbeTelemetryFields(probeTarget, [
    { swapchain_probe_count: 5, swapchainProbeInFlight: false },
    { swapchain_probe_supported: true, swapchainProbeErrorCount: 1, swapchain_probe_timeout_count: 2 },
  ]);
  assert.deepEqual(probeTarget, {
    swapchainProbeCount: 5,
    swapchainProbeInFlight: false,
    swapchainProbeSupported: true,
    swapchainProbeErrorCount: 1,
    swapchainProbeTimeoutCount: 2,
  });

  // sanitizeGpuAdapterForTelemetry & sanitizeIoWorkerStats parity
  assert.deepEqual(
    sanitizeGpuAdapterForTelemetry({ vendor: 'amd', architecture: 'rdna2', isFallbackAdapter: false, extra: 1 }),
    { vendor: 'amd', architecture: 'rdna2', isFallbackAdapter: false },
  );
  const ioStats = sanitizeIoWorkerStats(null, { mailboxAttached: true, mailboxLanes: 8 });
  assert.equal(ioStats.mailboxAttached, true);
  assert.equal(ioStats.mailboxLanes, 8);
  assert.equal(ioStats.readsCompleted, 0);
});

test('loader_fault_diagnostics: sanitizeFaultText & isFaultRecordLine preserve strict host-path/control-char redaction and clean-string fast path', () => {
  // Clean strings (including colons in timestamps/JSON and guest virtual paths) are preserved exactly
  const cleanMsg = '[boot] stage: FIRST_PRESENT at 00:01:23 va=0x140001000';
  assert.strictEqual(sanitizeFaultText(cleanMsg), cleanMsg);
  assert.equal(
    sanitizeFaultText('guest open /data/bootset.json /userdata/slot0.sav /pg6_dump/p.json https://localhost:8080/data/x'),
    'guest open /data/bootset.json /userdata/slot0.sav /pg6_dump/p.json https://localhost:8080/data/x',
  );

  // Strict redaction of Windows drive, UNC, device, POSIX host, tilde, file:// URLs, and control chars
  const leaky = [
    'win=C:\\Users\\alice\\secret\\game.rpf',
    'winSlash=D:/home/secret/key.bin',
    'unc=\\\\fileserver\\share\\dump.bin',
    'dev=\\\\?\\C:\\Users\\alice\\x',
    'devPosix=//./pipe/secret',
    'posix=/Users/alice/Desktop/foo.bin',
    'linux=/home/bob/.ssh/id_rsa',
    'tilde=~/secrets/token.txt',
    'url=file:///C:/Users/alice/keys.json',
    'urlMixed=File:///home/bob/keys.json',
    'ctrl=abc\x00def\x07ghi\x1bjkl',
  ].join(' ');
  const redacted = sanitizeFaultText(leaky, 4096);
  assert.doesNotMatch(redacted, /alice|bob|fileserver|id_rsa|token\.txt|keys\.json|C:\\|D:\/|file:\/\//i);
  assert.ok(redacted.includes('<host-path>'));
  assert.ok(redacted.includes('ctrl=abcdefghijkl'));

  // isFaultRecordLine fast-path parity
  assert.equal(isFaultRecordLine('[wasm] [fault-record] {"kind":"trap"}'), true);
  assert.equal(isFaultRecordLine('[WASM] [FAULT-RECORD] kind=trap va=0x10'), true);
  assert.equal(isFaultRecordLine('[wasm] normal log line'), false);
  assert.equal(isFaultRecordLine('plain text without brackets'), false);
  assert.equal(isFaultRecordLine('[short]'), false);

  // parseFaultRecordLine KV + JSON parity
  const kvRec = parseFaultRecordLine('[wasm] [fault-record] kind=unimplemented_com va=0x140001000 com_slot=71 thread=4');
  assert.equal(kvRec.kind, 'unimplemented_com');
  assert.equal(kvRec.va, '0x140001000');
  assert.equal(kvRec.com_slot, 71);
  assert.equal(kvRec.thread, 4);
});

test('loader_env_helpers: zero-alloc HTTPFS path sanitization, routing, and manifest helpers parity', () => {
  assert.equal(isEmscriptenPthreadWorkerName('em-pthread'), true);
  assert.equal(isEmscriptenPthreadWorkerName('em-pthread-52'), true);
  assert.equal(isEmscriptenPthreadWorkerName('wgpu_worker'), false);

  assert.equal(sanitizeHttpfsRelPath('///data/bootset.json'), 'data/bootset.json');
  assert.equal(sanitizeHttpfsRelPath('update/update.rpf'), 'update/update.rpf');
  assert.throws(() => sanitizeHttpfsRelPath(''), /non-empty/);
  assert.throws(() => sanitizeHttpfsRelPath('a/../b'), /Invalid HTTPFS path segment/);
  assert.throws(() => sanitizeHttpfsRelPath('a//b'), /Invalid HTTPFS path segment/);
  assert.throws(() => sanitizeHttpfsRelPath('a\\b'), /Invalid HTTPFS path/);
  assert.throws(() => sanitizeHttpfsRelPath('a\0b'), /Invalid HTTPFS path/);

  const routeOpts = { dataBase: '/data/', bootBase: '/boot/', gameBase: '/game/' };
  assert.equal(normalizeBootHttpfsPath('data-manifest.json', routeOpts), '/data/data-manifest.json');
  assert.equal(normalizeBootHttpfsPath('boot/guest.pgim', routeOpts), '/boot/guest.pgim');
  assert.equal(normalizeBootHttpfsPath('program-manifest.json', routeOpts), '/boot/program-manifest.json');
  assert.equal(normalizeBootHttpfsPath('G:\\update\\update.rpf', routeOpts), '/game/update/update.rpf');
  assert.equal(normalizeBootHttpfsPath('game/MicrosoftGame.Config', routeOpts), '/game/MicrosoftGame.Config');
  assert.equal(normalizeBootHttpfsPath('common.rpf', routeOpts), '/game/common.rpf');

  const manifest = parseGuestManifest({
    indirect_dispatch: 'shard',
    side_modules: ['guest_part_0.wasm', 'guest_part_1.wasm'],
    wasm_metrics: { total_table_size: 4096, total_got_func_imports: 12, shard_count: 2 },
  });
  assert.equal(manifest.indirectDispatch, 'shard');
  assert.equal(manifest.sideModuleCount, 2);
  assert.equal(manifest.wasmMetrics.totalTableSize, 4096);
  assert.equal(manifest.wasmMetrics.shardCount, 2);
  assert.equal(sanitizeWasmMetrics(null, 0, null), null);
});

// ---------------------------------------------------------------------------
// 2. Pthread coordinator: 52-pthread burst, O(1) queue drain, #731 hygiene, destroy()
// ---------------------------------------------------------------------------

test('pthread coordinator: 52-pthread burst FIFO drain, O(1) hydration, zero-churn steady-state postMessage, and clean destroy()', () => {
  const sabPool = Array.from({ length: 8 }, () => new SharedArrayBuffer(64));
  const { FakeMessageChannel, createdPorts } = createFakeMessageChannelCtor();
  const txMessages = [];
  let hydrationCount = 0;

  const { WrappedWorker, coordinator } = installPthreadWorkerProxy({
    WorkerCtor: FakeWorker,
    redirectHref: 'http://localhost:8080/dist/runtime.js',
    maxConcurrentPthreadLoads: 4,
    httpfsMailboxSabs: sabPool,
    MessageChannelCtor: FakeMessageChannel,
    onPthreadTxMessage: (msg, workerName) => txMessages.push({ msg, workerName }),
    onInitialPthreadsHydrated: () => {
      hydrationCount += 1;
    },
  });

  // Non-pthread worker passes straight through untouched
  const gpuWorker = new WrappedWorker('./workers/wgpu_worker.js', { name: 'wgpu-worker' });
  assert.equal(gpuWorker.url, './workers/wgpu_worker.js');
  assert.equal(coordinator.getTrackedCount(), 0);

  // Spawn 52 pthreads in a tight burst and post CMD_LOAD + CMD_RUN + CMD_OBJECT_TRANSFER
  const workers = [];
  const loadOrder = [];
  for (let i = 1; i <= 52; i += 1) {
    const w = new WrappedWorker('./loader.js', { name: `em-pthread-${i}` });
    assert.equal(w.url, 'http://localhost:8080/dist/runtime.js');
    // Pre-CMD_LOAD bootstrap message delivered immediately with lane SAB + txPort
    assert.equal(w.posted.length, 1);
    assert.equal(w.posted[0].msg.__playgta6_httpfs_lane, (i - 1) % 8);
    assert.ok(w.posted[0].msg.__playgta6_tx_port);

    w.postMessage({ cmd: 'load', id: i });
    w.postMessage({ cmd: 'run', id: i, seq: 1 });
    w.postMessage({ cmd: 'objectTransfer', id: i, seq: 2 });
    workers.push(w);
  }

  const midStats = coordinator.getTelemetry();
  assert.equal(midStats.pthreadSpawnedCount, 52);
  assert.equal(midStats.pthreadActiveLoads, 4);
  assert.equal(midStats.pthreadLoadQueueDepth, 48);
  assert.equal(midStats.httpfsMailboxLanes, 8);
  assert.equal(hydrationCount, 0);

  // Drain all 52 workers in FIFO waves; verify strict CMD_LOAD -> CMD_LOADED -> CMD_RUN -> CMD_OBJECT_TRANSFER ordering
  let completed = 0;
  while (completed < 52) {
    let progressed = false;
    for (let i = 0; i < workers.length; i += 1) {
      const w = workers[i];
      if (w._done) continue;
      // Bootstrap is posted[0]; CMD_LOAD is posted[1] once dispatched
      if (w.posted.length >= 2 && w.posted[1].msg.cmd === 'load') {
        assert.equal(w.posted.length, 2, 'CMD_RUN must NOT be delivered before CMD_LOADED');
        loadOrder.push(w.posted[1].msg.id);
        w._done = true;
        completed += 1;
        w.emitMessage({ cmd: 'loaded' });
        assert.equal(w.posted.length, 4);
        assert.equal(w.posted[2].msg.cmd, 'run');
        assert.equal(w.posted[2].msg.seq, 1);
        assert.equal(w.posted[3].msg.cmd, 'objectTransfer');
        assert.equal(w.posted[3].msg.seq, 2);
        progressed = true;
      }
    }
    assert.equal(progressed, true, 'Queue must drain without deadlock');
  }

  assert.deepEqual(
    loadOrder,
    Array.from({ length: 52 }, (_, idx) => idx + 1),
    '52-pthread load queue must drain in exact FIFO order',
  );
  assert.equal(hydrationCount, 1, 'onInitialPthreadsHydrated must fire exactly once after all 52 load');

  // Steady-state clean postMessage after loaded passes directly with zero wire-byte stripping
  const steadyBuf = new ArrayBuffer(16);
  workers[0].postMessage({ cmd: 'run', arg: 42 }, [steadyBuf]);
  assert.equal(workers[0].posted.length, 5);
  assert.deepEqual(workers[0].posted[4].transfer, [steadyBuf]);

  // Wire-byte stripping still strips forbidden buffers and prunes transferList
  const rawWire = new ArrayBuffer(32);
  const stripOut = stripWireBytesFromPthreadMessage(
    { cmd: 'load', sideModuleBytes: rawWire },
    [rawWire, steadyBuf],
  );
  assert.equal(stripOut.droppedBuffers, 1);
  assert.equal(stripOut.releasedBytes, 32);
  assert.deepEqual(stripOut.transferList, [steadyBuf]);

  // Clean coordinator.destroy() releases all tracked workers, hooks, listeners, and TX ports
  coordinator.destroy();
  const afterDestroy = coordinator.getTelemetry();
  assert.equal(coordinator.getTrackedCount(), 0);
  assert.equal(afterDestroy.pthreadActiveCount, 0);
  assert.equal(afterDestroy.pthreadLoadQueueDepth, 0);
  assert.equal(afterDestroy.pthreadActiveLoads, 0);
  assert.equal(afterDestroy.pthreadActiveTxPorts, 0);
  for (const w of workers) {
    assert.equal(w.listenerCount('message'), 0);
    assert.equal(w.listenerCount('error'), 0);
    assert.equal(Object.prototype.hasOwnProperty.call(w, 'postMessage'), false);
    assert.equal(Object.prototype.hasOwnProperty.call(w, 'terminate'), false);
  }
  // Coordinator-side ports (port1 of every MessageChannel) must all be closed
  const coordPorts = createdPorts.filter((_, idx) => idx % 2 === 0);
  assert.equal(coordPorts.length, 52);
  assert.equal(coordPorts.every((p) => p.closed), true);
});

test('bootstrapEmscriptenPthreadWorker: preserves Issue #731 zero-open-BroadcastChannel hygiene', () => {
  const openChannels = new Set();
  class TrackingBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.closed = false;
      this.onmessage = null;
      openChannels.add(this);
    }
    postMessage() {}
    close() {
      this.closed = true;
      openChannels.delete(this);
    }
  }

  const fakeScope = {
    name: 'em-pthread-1',
    location: { href: 'http://localhost:8080/loader.js' },
    BroadcastChannel: TrackingBroadcastChannel,
    addEventListener(type, fn) {
      this._msgFn = type === 'message' ? fn : this._msgFn;
    },
    removeEventListener(type, fn) {
      if (type === 'message' && this._msgFn === fn) this._msgFn = null;
    },
  };
  const sab = new SharedArrayBuffer(64);
  const boot = bootstrapEmscriptenPthreadWorker({
    scope: fakeScope,
    BroadcastChannelCtor: TrackingBroadcastChannel,
    httpfsMailboxApi: {
      HttpfsMailboxClient: class FakeClient {
        constructor(s) {
          this.sab = s;
        }
      },
    },
    importScriptsFn: () => {},
  });

  // Temporary httpfs handshake channel opens until SAB arrives, then closes immediately
  assert.equal(openChannels.size, 1);
  fakeScope._msgFn({ data: { __playgta6_httpfs_sab: sab }, stopImmediatePropagation() {} });
  assert.equal(openChannels.size, 0, 'Issue #731: BroadcastChannel must close immediately once SAB arrives');
  assert.equal(boot.hasHttpfsSab(), true);

  // Sending progress over BroadcastChannel fallback must leave 0 open channels
  boot.hostImports.host_log_str && boot.hostImports.host_log_str('hello');
  assert.equal(openChannels.size, 0);

  boot.cleanup();
  assert.equal(openChannels.size, 0);
  assert.equal(fakeScope._msgFn, null);
});

// ---------------------------------------------------------------------------
// 3. BootTracer.ingestLogLine & parseLogLine fast-path milestone parsing parity
// ---------------------------------------------------------------------------

test('BootTracer: fast-path ingestLogLine & parseLogLine match all 14 milestones, traps, fault records, and reject noise', () => {
  let clock = 100;
  const tracer = new BootTracer({ now: () => (clock += 10), startMs: 100, emitConsoleError: false });

  // High-volume noise lines (no brackets, non-boot tags, clean [wasm] lines) must return null cleanly
  const noiseLines = [
    '',
    'plain text log without tags',
    '[rpf] mounted update.rpf 4194304 bytes',
    '[audio] drained 480 samples',
    '[wasm] VirtualAlloc addr=0x20000000 size=65536',
    '[wasm] D3D12CreateCommittedResource ok',
    '[boot] failed to load PGIM_LOAD due to error',
    '[boot] timeout waiting for FIRST_PRESENT',
    '[wasm] [fault-record] invalid-no-kind',
  ];
  for (const line of noiseLines) {
    assert.equal(parseLogLine(line), null, `Expected null for noise line: ${line}`);
    assert.equal(tracer.ingestLogLine(line), null);
  }
  assert.equal(tracer.getSummary().milestonesReached, 0);

  // Natural-language heuristic + explicit token parity for all 14 milestones
  const milestoneLines = [
    ['PGIM_LOAD', '[boot] PGIM image loaded cleanly'],
    ['TLS_INIT', '[wasm] TLS callbacks initialized'],
    ['CRT_INITTERM', '[wasm] running _initterm_e'],
    ['ENTRY_CALL', '[boot] calling guest entry point mainCRTStartup'],
    ['XMEM_INIT', '[wasm] XMemSetAllocationHooks ok'],
    ['GDK_INIT', '[wasm] XGameRuntimeInitialize complete'],
    ['D3D12_CREATE_DEVICE', '[wasm] D3D12XboxCreateDevice succeeded'],
    ['BINK_OPEN', '[wasm] BinkOpen stream opened'],
    ['FIRST_PRESENT', '[boot] first swapchain frame presented'],
    ['FIRST_VISIBLE_FRAME', '[boot] first non-black frame detected'],
    ['START_SCREEN', '[boot] press any button start screen'],
    ['INTRO_VIDEO', '[boot] intro video playback active'],
    ['MAIN_MENU', '[boot] main menu interactive'],
    ['IN_GAME', '[boot] gameplay started in world loaded'],
  ];

  for (const [expected, line] of milestoneLines) {
    const res = tracer.ingestLogLine(line);
    assert.ok(res && res.type === 'milestone', `Expected milestone for ${expected}: ${line}`);
    assert.ok(
      res.milestones.some((m) => m.milestone === expected),
      `Expected ${expected} in ${JSON.stringify(res.milestones)}`,
    );
  }

  const summary = tracer.getSummary();
  assert.equal(summary.milestonesReached, ALL_BOOT_MILESTONES.length);
  assert.equal(summary.stage, 'IN_GAME');
  assert.equal(summary.progressPct, 100);
  assert.equal(summary.readyForSplash, true);

  // Explicit multi-milestone token line
  const multi = parseLogLine('2026-11-30 [BOOT] reached PGIM_LOAD and TLS_INIT');
  assert.deepEqual(multi.milestones, ['PGIM_LOAD', 'TLS_INIT']);

  // Traps and structured fault records
  const wasmTrap = tracer.ingestLogLine('[wasm] RuntimeError: unreachable at 0x140004000');
  assert.equal(wasmTrap.type, 'trap');
  assert.equal(wasmTrap.trap.kind, TRAP_KIND.WASM_TRAP);
  assert.equal(wasmTrap.trap.guestVa, '0x140004000');

  const unimpl = tracer.ingestLogLine('[unimpl] opcode 0x0f38 at va=0x140005000');
  assert.equal(unimpl.trap.kind, TRAP_KIND.UNIMPLEMENTED_OPCODE);

  const imp = tracer.ingestLogLine('[import] unresolved kernelbase.dll!GetSystemTimeAsFileTime slot=12 va=0x140006000');
  assert.equal(imp.trap.kind, TRAP_KIND.UNRESOLVED_IMPORT);
  assert.equal(imp.trap.dll, 'kernelbase.dll');
  assert.equal(imp.trap.symbol, 'GetSystemTimeAsFileTime');

  assert.equal(tracerIsFaultRecordLine('[wasm] [fault-record] {"kind":"com_unimpl","va":"0x140007000"}'), true);
  assert.equal(tracerParseFaultRecordLine('[wasm] [fault-record] kind=com_unimpl va=0x140007000').kind, 'com_unimpl');
  const faultRes = tracer.ingestLogLine('[wasm] [fault-record] {"kind":"com_unimpl","va":"0x140007000"}');
  assert.equal(faultRes.type, 'fault_record');
  assert.equal(faultRes.faultRecord.kind, 'com_unimpl');
  assert.equal(faultRes.faultRecord.va, '0x140007000');

  // Live telemetry update parity
  const live = tracer.recordLiveTelemetry({
    io: { mailboxLanes: 8, activeMailboxLanes: 3, rangeCacheHitRatePct: 91.2 },
    audio: { outputState: 'running', guestRingAttached: true, guestFramesDrained: 2048 },
    opfs: { opfsHits: 9, opfsMisses: 1 },
  });
  assert.equal(live.httpfs.mailboxLanes, 8);
  assert.equal(live.httpfs.peakMailboxLanes, 3);
  assert.equal(live.audio.outputState, 'active');
  assert.equal(live.opfs.opfsHitRatePct, 90);
});

// ---------------------------------------------------------------------------
// 4. SplashOverlayController: dirty-checked DOM write elision & teardown
// ---------------------------------------------------------------------------

test('SplashOverlayController: dirty-checked DOM writes skip redundant mutations and destroy() tears down cleanly', () => {
  const { doc, counters, resetCounters, totalWrites } = createSpyDom();
  let now = 1000;
  const activeTimers = new Set();
  const activeIntervals = new Set();
  let nextTimerId = 1;

  const ctrl = new SplashOverlayController({
    documentObj: doc,
    nowFn: () => now,
    holdUntilVisible: true,
    reducedMotion: false,
    setTimeout: (fn) => {
      const id = nextTimerId++;
      activeTimers.add(id);
      return id;
    },
    clearTimeout: (id) => {
      activeTimers.delete(id);
    },
    setInterval: (fn) => {
      const id = nextTimerId++;
      activeIntervals.add(id);
      return id;
    },
    clearInterval: (id) => {
      activeIntervals.delete(id);
    },
  });

  // Move into a stable state first
  ctrl.updateBootState({
    stage: 'D3D12_CREATE_DEVICE',
    progressPct: 78,
    elapsedMs: 4200,
    streamingProgress: { pct: 50 },
    statusText: 'Creating D3D12 device',
  });

  // Reset DOM spy counters and replay 60 identical 60 Hz updates within the same elapsed second
  resetCounters();
  for (let i = 0; i < 60; i += 1) {
    now = 1000 + 4200 + i * 5; // stays in "00:04"
    ctrl.updateBootState({
      stage: 'D3D12_CREATE_DEVICE',
      progressPct: 78,
      elapsedMs: 4200 + i * 5,
      streamingProgress: { pct: 50 },
      statusText: 'Creating D3D12 device',
    });
  }
  assert.equal(
    totalWrites(),
    0,
    `Expected 0 redundant DOM writes across 60 identical updates, got ${JSON.stringify(counters)}`,
  );

  // Changing ONLY the status text writes only stage text + root aria-label
  resetCounters();
  ctrl.updateBootState({
    stage: 'D3D12_CREATE_DEVICE',
    progressPct: 78,
    elapsedMs: 4500,
    streamingProgress: { pct: 50 },
    statusText: 'Compiling pipeline cache',
  });
  assert.equal(counters.textWrites, 1);
  assert.equal(counters.attrWrites, 1);
  assert.equal(counters.styleWrites, 0);
  assert.equal(counters.hiddenWrites, 0);
  assert.equal(counters.classMutations, 0);

  // Advancing into the next elapsed second updates elapsed readout cleanly
  resetCounters();
  now = 1000 + 5100;
  ctrl.updateBootState({
    stage: 'D3D12_CREATE_DEVICE',
    progressPct: 78,
    elapsedMs: 5100,
    streamingProgress: { pct: 50 },
    statusText: 'Compiling pipeline cache',
  });
  assert.equal(counters.textWrites, 1);
  assert.equal(doc.body.children[0].querySelector('.pg6-splash__elapsed').textContent, '00:05');

  // Entering holdUntilVisible via onFirstPresent arms fallback timer, then repeated identical loading updates do 0 DOM writes
  ctrl.onFirstPresent({ message: 'Streaming archives...' });
  assert.equal(activeTimers.size, 1);
  resetCounters();
  for (let i = 0; i < 30; i += 1) {
    ctrl.setLoadingAssetsProgress({
      presents: 5,
      realPackDraws: 0,
      progressPct: 92,
      message: 'Streaming archives...',
    });
  }
  // Only the first call shifts pct from 90 -> 92 (which has no bar in default DOM) and keeps everything else unchanged
  assert.equal(counters.textWrites, 0);
  assert.equal(counters.classMutations, 0);

  // Clean destroy() cancels all timers/intervals, removes keydown listener, detaches root, and is idempotent
  assert.equal(doc.listenerCount('keydown'), 1);
  assert.equal(doc.body.children.length, 1);
  ctrl.destroy();
  ctrl.destroy();

  assert.equal(activeTimers.size, 0, 'destroy() must cancel hold fallback & fade timers');
  assert.equal(activeIntervals.size, 0, 'destroy() must cancel elapsed interval timer');
  assert.equal(doc.listenerCount('keydown'), 0, 'destroy() must remove document keydown listener');
  assert.equal(doc.body.children.length, 0, 'destroy() must detach root element');
  assert.equal(ctrl.getState().destroyed, true);
  assert.equal(ctrl.getState().visible, false);
  assert.equal(ctrl.getStats().destroyed, true);

  // Post-destroy mutations are safe no-ops
  resetCounters();
  ctrl.updateBootState({ stage: 'FIRST_PRESENT', progressPct: 100 });
  ctrl.setLoadingAssetsProgress({ presents: 100 });
  ctrl.show({ reset: true });
  ctrl.dismiss();
  assert.equal(totalWrites(), 0);
});

// ---------------------------------------------------------------------------
// 5. Classic Web Worker VM (importScripts) + Node CJS dual compatibility
// ---------------------------------------------------------------------------

test('classic Web Worker VM (importScripts) + Node CJS dual compatibility for all worker & UMD modules', () => {
  const vmGlobal = {
    URL,
    URLSearchParams,
    TextDecoder,
    TextEncoder,
    SharedArrayBuffer,
    ArrayBuffer,
    Uint8Array,
    Int32Array,
    DataView,
    BigInt,
    WebAssembly,
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
  };
  vmGlobal.self = vmGlobal;
  vmGlobal.globalThis = vmGlobal;

  const ctx = vm.createContext(vmGlobal);
  const scripts = [
    'web/workers/loader_env_helpers.js',
    'web/workers/loader_fault_diagnostics.js',
    'web/workers/loader_wasm_imports.js',
    'web/ui/splash_overlay.js',
  ];

  for (const relPath of scripts) {
    const absPath = path.join(repoRoot, relPath);
    const code = fs.readFileSync(absPath, 'utf8');
    vm.runInContext(code, ctx, { filename: absPath });
  }

  assert.ok(vmGlobal.PlayGta6LoaderEnvHelpers, 'PlayGta6LoaderEnvHelpers global exposed in Worker VM');
  assert.ok(vmGlobal.PlayGta6LoaderFaultDiagnostics, 'PlayGta6LoaderFaultDiagnostics global exposed in Worker VM');
  assert.ok(vmGlobal.PlayGta6LoaderWasmImports, 'PlayGta6LoaderWasmImports global exposed in Worker VM');
  assert.ok(vmGlobal.PlayGta6SplashOverlay, 'PlayGta6SplashOverlay global exposed in Worker VM');

  // Functional spot-checks inside classic Worker VM context
  assert.equal(
    vmGlobal.PlayGta6LoaderFaultDiagnostics.sanitizeFaultText('C:\\Users\\dev\\secret.rpf'),
    '<host-path>',
  );
  assert.equal(
    vmGlobal.PlayGta6LoaderEnvHelpers.sanitizeHttpfsRelPath('/data/bootset.json'),
    'data/bootset.json',
  );
  const vmCoord = vmGlobal.PlayGta6LoaderWasmImports.createPthreadPoolCoordinator({
    maxConcurrentPthreadLoads: 2,
  });
  assert.equal(typeof vmCoord.destroy, 'function');
  vmCoord.destroy();
  assert.equal(vmCoord.getTrackedCount(), 0);
});
