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

const envHelpers = require('../web/workers/loader_env_helpers.js');
const wasmImports = require('../web/workers/loader_wasm_imports.js');
const loader = require('../web/loader.js');

const ENV_HELPERS_PATH = path.join(repoRoot, 'web/workers/loader_env_helpers.js');

function buildMinimalWasmModule(tagByte = 1) {
  // Valid Wasm binary: magic + version + 1-byte custom section "t" + tagByte.
  const bytes = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, // \0asm
    0x01, 0x00, 0x00, 0x00, // version 1
    0x00,                   // custom section id
    0x03,                   // section byte length
    0x01, 0x74,             // name length=1, "t"
    tagByte & 0xff,         // payload tag
  ]);
  return new WebAssembly.Module(bytes);
}

// Simulates a real browser Worker where `onmessage` / `onerror` live as prototype
// accessors (like DedicatedWorker / Worker.prototype) alongside EventTarget listeners.
class PrototypeAccessorMockWorker {
  constructor(name) {
    this.name = name;
    this._onmessage = null;
    this._onerror = null;
    this.listeners = { message: [], error: [] };
    this.received = [];
    this.terminated = false;
  }

  get onmessage() {
    return this._onmessage;
  }

  set onmessage(fn) {
    this._onmessage = typeof fn === 'function' ? fn : null;
  }

  get onerror() {
    return this._onerror;
  }

  set onerror(fn) {
    this._onerror = typeof fn === 'function' ? fn : null;
  }

  addEventListener(type, fn) {
    if (!this.listeners[type]) {
      this.listeners[type] = [];
    }
    this.listeners[type].push(fn);
  }

  removeEventListener(type, fn) {
    const list = this.listeners[type];
    if (!list) return;
    const idx = list.indexOf(fn);
    if (idx >= 0) {
      list.splice(idx, 1);
    }
  }

  postMessage(msg, transfer) {
    if (this.terminated) return;
    this.received.push({ msg, transfer });
  }

  emitMessage(data, { viaEventTarget = true, viaOnMessage = true } = {}) {
    const ev = { data };
    if (viaEventTarget) {
      for (const fn of this.listeners.message.slice()) {
        fn.call(this, ev);
      }
    }
    if (viaOnMessage && typeof this._onmessage === 'function') {
      this._onmessage.call(this, ev);
    }
  }

  terminate() {
    this.terminated = true;
  }
}

test('loader_env_helpers: numeric Emscripten 7.0.1 (1/2/3) and string pthread command classification', () => {
  assert.equal(envHelpers.PTHREAD_CMD_LOAD, 'load');
  assert.equal(envHelpers.PTHREAD_CMD_LOADED, 'loaded');
  assert.equal(envHelpers.PTHREAD_CMD_RUN, 'run');
  assert.equal(envHelpers.PTHREAD_CMD_OBJECT_TRANSFER, 'objectTransfer');
  assert.equal(envHelpers.PTHREAD_CMD_LOAD_NUMERIC, 1);
  assert.equal(envHelpers.PTHREAD_CMD_RUN_NUMERIC, 2);
  assert.equal(envHelpers.PTHREAD_CMD_LOADED_NUMERIC, 3);

  // CMD_LOAD: numeric 1 + legacy string forms
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 1 }), true);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 'load' }), true);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 'CMD_LOAD' }), true);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 2 }), false);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 3 }), false);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 0 }), false);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: '1' }), false);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: true }), false);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 'run' }), false);
  assert.equal(envHelpers.isPthreadLoadMessage({ cmd: 'loaded' }), false);
  assert.equal(envHelpers.isPthreadLoadMessage(null), false);
  assert.equal(envHelpers.isPthreadLoadMessage(undefined), false);
  assert.equal(envHelpers.isPthreadLoadMessage(1), false);

  // CMD_LOADED: numeric 3 + legacy string forms
  assert.equal(envHelpers.isPthreadLoadedMessage({ cmd: 3 }), true);
  assert.equal(envHelpers.isPthreadLoadedMessage({ cmd: 'loaded' }), true);
  assert.equal(envHelpers.isPthreadLoadedMessage({ cmd: 'CMD_LOADED' }), true);
  assert.equal(envHelpers.isPthreadLoadedMessage({ cmd: 1 }), false);
  assert.equal(envHelpers.isPthreadLoadedMessage({ cmd: 2 }), false);
  assert.equal(envHelpers.isPthreadLoadedMessage({ cmd: '3' }), false);
  assert.equal(envHelpers.isPthreadLoadedMessage({ cmd: 'load' }), false);
  assert.equal(envHelpers.isPthreadLoadedMessage(null), false);

  // Post-load commands: numeric 2 (CMD_RUN) + legacy string forms
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 2 }), true);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 'run' }), true);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 'CMD_RUN' }), true);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 'objectTransfer' }), true);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 'CMD_OBJECT_TRANSFER' }), true);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 1 }), false);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 3 }), false);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: '2' }), false);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 'load' }), false);
  assert.equal(envHelpers.isPthreadPostLoadMessage({ cmd: 'loaded' }), false);
  assert.equal(envHelpers.isPthreadPostLoadMessage(null), false);

  // Bootstrap control messages (including multi-lane HTTPFS SAB pool fields)
  assert.equal(envHelpers.isPthreadBootstrapControlMessage({ __playgta6_httpfs_sab: {} }), true);
  assert.equal(envHelpers.isPthreadBootstrapControlMessage({ __playgta6_httpfs_sabs: [] }), true);
  assert.equal(envHelpers.isPthreadBootstrapControlMessage({ __playgta6_httpfs_lane_sab: {} }), true);
  assert.equal(envHelpers.isPthreadBootstrapControlMessage({ __playgta6_tx_port: {} }), true);
  assert.equal(envHelpers.isPthreadBootstrapControlMessage({ cmd: 1 }), false);
  assert.equal(envHelpers.isPthreadBootstrapControlMessage(null), false);
});

test('loader_env_helpers: classic Worker VM exposes numeric pthread command helpers', () => {
  const sandbox = {
    Object,
    Array,
    String,
    Number,
    Boolean,
    BigInt,
    Math,
    Set,
    Map,
    URL,
    ArrayBuffer,
    SharedArrayBuffer,
    Uint8Array,
    Int32Array,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(ENV_HELPERS_PATH, 'utf8'), ctx, { filename: ENV_HELPERS_PATH });

  const helpers = sandbox.PlayGta6LoaderEnvHelpers;
  assert.ok(helpers, 'expected globalThis.PlayGta6LoaderEnvHelpers in classic Worker VM');
  assert.equal(helpers.PTHREAD_CMD_LOAD_NUMERIC, 1);
  assert.equal(helpers.PTHREAD_CMD_RUN_NUMERIC, 2);
  assert.equal(helpers.PTHREAD_CMD_LOADED_NUMERIC, 3);
  assert.equal(helpers.isPthreadLoadMessage({ cmd: 1 }), true);
  assert.equal(helpers.isPthreadPostLoadMessage({ cmd: 2 }), true);
  assert.equal(helpers.isPthreadLoadedMessage({ cmd: 3 }), true);
  assert.equal(helpers.isPthreadLoadMessage({ cmd: 'load' }), true);
  assert.equal(helpers.isPthreadPostLoadMessage({ cmd: 'run' }), true);
  assert.equal(helpers.isPthreadLoadedMessage({ cmd: 'loaded' }), true);
});

test('end-to-end wrappedPthreadPostMessage + onWorkerMessage drains numeric cmd:1 -> cmd:3 without deadlock and preserves sharedModules dict', () => {
  const mod0 = buildMinimalWasmModule(10);
  const mod1 = buildMinimalWasmModule(20);
  const mod2 = buildMinimalWasmModule(30);

  let hydratedSnapshots = [];
  const coordinator = wasmImports.createPthreadPoolCoordinator({
    maxConcurrentPthreadLoads: 2,
    getSharedModules: () => [mod0, mod1, mod2],
    getSharedModuleNames: () => ['guest_part_0.wasm', 'guest_part_1.wasm', 'guest_part_2.wasm'],
    onInitialPthreadsHydrated: (telemetry) => {
      hydratedSnapshots.push(telemetry);
    },
  });

  // Register a temporary wire-bytes staging map to verify releasePreloadedWireBytes() runs on hydration.
  const stagingMap = new Map([['guest_part_0.wasm', new Uint8Array(1024)]]);
  coordinator.registerTemporaryStagingMap(stagingMap);

  const workers = [];
  const emscriptenLoadedIds = [];
  for (let i = 1; i <= 6; i += 1) {
    const w = new PrototypeAccessorMockWorker(`em-pthread-${i}`);
    coordinator.registerWorker(w, { name: w.name });
    // Emscripten sets `worker.onmessage = ...` after constructing the worker.
    w.onmessage = (ev) => {
      if (ev && ev.data && ev.data.cmd === 3) {
        emscriptenLoadedIds.push(i);
      }
    };
    workers.push(w);
  }

  // Post numeric CMD_LOAD=1 (with plain-object sharedModules dict) followed immediately by numeric CMD_RUN=2.
  for (let i = 0; i < workers.length; i += 1) {
    workers[i].postMessage({
      cmd: 1,
      sharedModules: { 'guest_part_0.wasm': mod0 },
      threadIndex: i + 1,
    });
    workers[i].postMessage({
      cmd: 2,
      threadInfoStruct: 0x1000 + i * 0x100,
    });
  }

  // Cap is 2 -> exactly 2 in flight, 4 queued; CMD_RUN=2 buffered on every worker.
  let stats = coordinator.getTelemetry();
  assert.equal(stats.pthreadSpawnedCount, 6);
  assert.equal(stats.pthreadActiveLoads, 2);
  assert.equal(stats.pthreadLoadQueueDepth, 4);
  assert.equal(stats.pthreadLoadedCount, 0);
  assert.equal(workers[0].received.length, 1);
  assert.equal(workers[1].received.length, 1);
  assert.equal(workers[2].received.length, 0);
  assert.equal(workers[5].received.length, 0);

  // Drain all 6 pthreads, alternating pure onmessage delivery vs EventTarget delivery
  // to prove BOTH addEventListener('message') and hookWorkerEventProperty('onmessage')
  // reliably observe { cmd: 3 } and decrement activeLoads without stalling queued pthreads.
  for (let i = 0; i < workers.length; i += 1) {
    const w = workers[i];
    assert.equal(w.received.length, 1, `worker ${w.name} must have received CMD_LOAD=1 before CMD_LOADED=3`);
    const loadMsg = w.received[0].msg;
    assert.equal(loadMsg.cmd, 1);
    assert.equal(
      Array.isArray(loadMsg.sharedModules),
      false,
      `worker ${w.name} msg.sharedModules MUST stay a plain object dictionary`,
    );
    assert.equal(loadMsg.sharedModules['guest_part_0.wasm'], mod0);
    assert.equal(loadMsg.sharedModules['guest_part_1.wasm'], mod1);
    assert.equal(loadMsg.sharedModules['guest_part_2.wasm'], mod2);
    assert.deepEqual(Object.keys(loadMsg.sharedModules).sort(), [
      'guest_part_0.wasm',
      'guest_part_1.wasm',
      'guest_part_2.wasm',
    ]);

    const deliveryOpts =
      i % 3 === 0
        ? { viaEventTarget: false, viaOnMessage: true }
        : i % 3 === 1
          ? { viaEventTarget: true, viaOnMessage: false }
          : { viaEventTarget: true, viaOnMessage: true };
    w.emitMessage({ cmd: 3 }, deliveryOpts);

    // Buffered CMD_RUN=2 must flush immediately after CMD_LOADED=3.
    assert.equal(w.received.length, 2, `worker ${w.name} must flush buffered CMD_RUN=2 after CMD_LOADED=3`);
    assert.equal(w.received[1].msg.cmd, 2);
  }

  stats = coordinator.getTelemetry();
  assert.equal(stats.pthreadSpawnedCount, 6);
  assert.equal(stats.pthreadLoadedCount, 6);
  assert.equal(stats.pthreadActiveLoads, 0, 'in-flight activeLoads must drain cleanly to 0');
  assert.equal(stats.pthreadLoadQueueDepth, 0, 'load queue must drain cleanly to 0');
  assert.equal(stats.pthreadPeakConcurrentLoads, 2);
  assert.equal(stats.pthreadSharedModulesDelivered, 18);

  // Hydration callback fires exactly once and releases preloaded wire bytes from staging maps.
  assert.equal(hydratedSnapshots.length, 1);
  assert.equal(hydratedSnapshots[0].pthreadLoadedCount, 6);
  assert.equal(stagingMap.size, 0, 'releasePreloadedWireBytes() must clear temporary staging map on hydration');

  // Workers delivered via onmessage (i=0,2,3,5) all also reached Emscripten's user onmessage handler.
  assert.deepEqual(emscriptenLoadedIds, [1, 3, 4, 6]);
});

test('dual throttle interoperability: Emscripten runtime.js _maxLoads=2 + loader_wasm_imports maxConcurrentPthreadLoads never deadlock on numeric 1/2/3', () => {
  const mod0 = buildMinimalWasmModule(41);
  const mod1 = buildMinimalWasmModule(42);

  for (const loaderCap of [1, 2, 4]) {
    let hydratedCount = 0;
    const coordinator = loader.createPthreadPoolCoordinator({
      maxConcurrentPthreadLoads: loaderCap,
      getSharedModules: () => [mod0, mod1],
      getSharedModuleNames: () => ['guest_part_0.wasm', 'guest_part_1.wasm'],
      onInitialPthreadsHydrated: () => {
        hydratedCount += 1;
      },
    });

    // Simulate Emscripten runtime.js's outer `_maxLoads = 2` throttle wrapping worker.postMessage.
    const PThread = {
      _loadQueue: [],
      _activeLoads: 0,
      _dispatchCmdLoad() {
        while (PThread._activeLoads < 2 && PThread._loadQueue.length > 0) {
          const next = PThread._loadQueue.shift();
          PThread._activeLoads += 1;
          next();
        }
      },
    };

    const workers = [];
    for (let i = 1; i <= 5; i += 1) {
      const w = new PrototypeAccessorMockWorker(`em-pthread-${i}`);
      coordinator.registerWorker(w, { name: w.name });
      w.onmessage = (ev) => {
        const d = ev && ev.data;
        if (d && d.cmd === 3) {
          // Matches runtime.js `case CMD_LOADED:` loaded_hook.
          if (PThread._activeLoads > 0) PThread._activeLoads -= 1;
          PThread._dispatchCmdLoad();
        }
      };

      // Matches tools/build_guest_wasm.py's injected outer throttle around CMD_LOAD=1.
      const hasOwnPost = Object.prototype.hasOwnProperty.call(w, 'postMessage');
      const origPost = w.postMessage;
      const pending = [];
      let dispatched = false;
      const loadArgs = [{ cmd: 1, sharedModules: { 'guest_part_0.wasm': mod0 } }];
      const sendLoad = () => {
        if (dispatched) return;
        dispatched = true;
        if (hasOwnPost) {
          w.postMessage = origPost;
        } else {
          delete w.postMessage;
        }
        origPost.apply(w, loadArgs);
        for (let k = 0; k < pending.length; k += 1) {
          origPost.apply(w, pending[k]);
        }
        pending.length = 0;
      };
      w.postMessage = (...args) => {
        if (dispatched) return origPost.apply(w, args);
        pending.push(args);
        return undefined;
      };
      PThread._loadQueue.push(sendLoad);
      PThread._dispatchCmdLoad();

      // Immediately enqueue numeric CMD_RUN=2 while outer/inner throttles are active.
      w.postMessage({ cmd: 2, threadId: i });
      workers.push(w);
    }

    // Drain every worker that currently has CMD_LOAD=1 delivered until all 5 finish.
    const completed = new Set();
    let guard = 0;
    while (completed.size < workers.length && guard < 50) {
      guard += 1;
      let progressed = false;
      for (let i = 0; i < workers.length; i += 1) {
        const w = workers[i];
        if (!completed.has(i) && w.received.length >= 1 && w.received[0].msg.cmd === 1) {
          assert.equal(Array.isArray(w.received[0].msg.sharedModules), false);
          assert.equal(w.received[0].msg.sharedModules['guest_part_0.wasm'], mod0);
          assert.equal(w.received[0].msg.sharedModules['guest_part_1.wasm'], mod1);
          completed.add(i);
          w.emitMessage({ cmd: 3 });
          progressed = true;
        }
      }
      assert.equal(
        progressed,
        true,
        `deadlock detected with runtime _maxLoads=2 and loader cap=${loaderCap} (completed=${completed.size}/${workers.length})`,
      );
    }

    assert.equal(completed.size, workers.length);
    assert.equal(PThread._activeLoads, 0);
    assert.equal(PThread._loadQueue.length, 0);
    const telem = coordinator.getTelemetry();
    assert.equal(telem.pthreadLoadedCount, workers.length);
    assert.equal(telem.pthreadActiveLoads, 0);
    assert.equal(telem.pthreadLoadQueueDepth, 0);
    assert.equal(hydratedCount, 1, `onInitialPthreadsHydrated must fire for loaderCap=${loaderCap}`);
    for (const w of workers) {
      assert.equal(w.received.length, 2);
      assert.equal(w.received[0].msg.cmd, 1);
      assert.equal(w.received[1].msg.cmd, 2);
    }
  }
});
