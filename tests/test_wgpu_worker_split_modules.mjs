// Unit tests for the modular split of web/workers/wgpu_worker.js into 6 cohesive
// <= 1,500-line UMD sibling modules:
//   - wgpu_worker_resolvers.js       (PlayGta6WgpuWorkerResolvers)
//   - wgpu_shader_pack_bridge.js     (PlayGta6WgpuShaderPackBridge)
//   - wgpu_telemetry_snapshot.js     (PlayGta6WgpuTelemetrySnapshot)
//   - wgpu_processor_lifecycle.js    (PlayGta6WgpuProcessorLifecycle)
//   - wgpu_worker_init.js            (PlayGta6WgpuWorkerInit)
//   - wgpu_worker_message_handler.js (PlayGta6WgpuWorkerMessageHandler)

import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKERS_DIR = path.resolve(__dirname, '..', 'web', 'workers');
const SMOKE_DEMO_PATH = path.resolve(__dirname, '..', 'web', 'demo', 'run_smoke_demo.js');

const require = createRequire(import.meta.url);

const SPLIT_MODULES = [
  { file: 'wgpu_worker_resolvers.js', globalKey: 'PlayGta6WgpuWorkerResolvers' },
  { file: 'wgpu_shader_pack_bridge.js', globalKey: 'PlayGta6WgpuShaderPackBridge' },
  { file: 'wgpu_telemetry_snapshot.js', globalKey: 'PlayGta6WgpuTelemetrySnapshot' },
  { file: 'wgpu_processor_lifecycle.js', globalKey: 'PlayGta6WgpuProcessorLifecycle' },
  { file: 'wgpu_worker_init.js', globalKey: 'PlayGta6WgpuWorkerInit' },
  { file: 'wgpu_worker_message_handler.js', globalKey: 'PlayGta6WgpuWorkerMessageHandler' },
];

function readWorkerSource(fileName) {
  return readFileSync(path.join(WORKERS_DIR, fileName), 'utf8');
}

function createClassicWorkerContext() {
  const loaded = [];
  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    performance,
    Promise,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    BigUint64Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    Map,
    Set,
    WeakMap,
    Error,
    TypeError,
    RangeError,
    TextEncoder,
    TextDecoder,
    postMessage() {},
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const base = path.basename(String(rel));
      loaded.push(base);
      const src = readWorkerSource(base);
      vm.runInContext(src, ctx, { filename: base });
    }
  };
  const ctx = vm.createContext(sandbox);
  return { ctx, loaded };
}

test('all 6 extracted wgpu_worker sibling modules stay <= 1,500 lines and wgpu_worker.js stays < 5,000 lines', () => {
  const workerLines = readWorkerSource('wgpu_worker.js').split('\n').length;
  assert.ok(
    workerLines < 5000,
    `expected wgpu_worker.js to stay < 5,000 lines after modular split, got ${workerLines}`
  );
  for (const { file } of SPLIT_MODULES) {
    const lines = readWorkerSource(file).split('\n').length;
    assert.ok(
      lines <= 1500,
      `expected ${file} to stay <= 1,500 lines, got ${lines}`
    );
    assert.ok(
      lines >= 200,
      `expected cohesive non-trivial module in ${file}, got ${lines} lines`
    );
  }
});

test('all 6 extracted sibling modules have zero ES module syntax and support idempotent double importScripts in classic Web Worker VM', () => {
  const esSyntaxRe = /^\s*(import\s+[\s{*]|export\s+(default|const|let|var|function|class|\{))/m;

  for (const { file, globalKey } of SPLIT_MODULES) {
    const src = readWorkerSource(file);
    assert.equal(
      esSyntaxRe.test(src),
      false,
      `${file} must not contain ES module import/export statements`
    );
    const { ctx } = createClassicWorkerContext();
    assert.doesNotThrow(() => {
      vm.runInContext(src, ctx, { filename: file });
      vm.runInContext(src, ctx, { filename: file });
    }, `${file} must load twice cleanly in classic WorkerGlobalScope`);
    assert.ok(ctx[globalKey], `${file} must register globalThis.${globalKey}`);
  }
});

test('wgpu_worker.js preserves exact === re-export identity with extracted sibling modules in Node CJS', () => {
  const wgpuWorker = require(path.join(WORKERS_DIR, 'wgpu_worker.js'));
  const resolvers = require(path.join(WORKERS_DIR, 'wgpu_worker_resolvers.js'));
  const shaderPackBridge = require(path.join(WORKERS_DIR, 'wgpu_shader_pack_bridge.js'));
  const telemetrySnapshot = require(path.join(WORKERS_DIR, 'wgpu_telemetry_snapshot.js'));
  const messageHandler = require(path.join(WORKERS_DIR, 'wgpu_worker_message_handler.js'));

  assert.strictEqual(wgpuWorker.createWgpuWorkerHandler, messageHandler.createWgpuWorkerHandler);
  assert.strictEqual(wgpuWorker.buildGpuTelemetrySnapshot, telemetrySnapshot.buildGpuTelemetrySnapshot);
  assert.strictEqual(wgpuWorker.DEFAULT_TELEMETRY_INTERVAL_MS, telemetrySnapshot.DEFAULT_TELEMETRY_INTERVAL_MS);
  assert.strictEqual(wgpuWorker.DEFAULT_TELEMETRY_MISSING_LIMIT, telemetrySnapshot.DEFAULT_TELEMETRY_MISSING_LIMIT);
  assert.strictEqual(wgpuWorker.InlineWgslPackCache, shaderPackBridge.InlineWgslPackCache);
  assert.strictEqual(wgpuWorker.parseHashOnlyShaderPayload, shaderPackBridge.parseHashOnlyShaderPayload);
  assert.strictEqual(
    wgpuWorker.resolveShaderPackStreamThresholdBytes,
    shaderPackBridge.resolveShaderPackStreamThresholdBytes
  );
  assert.strictEqual(wgpuWorker.resolveGpuRingBuffer, resolvers.resolveGpuRingBuffer);
  assert.strictEqual(wgpuWorker.resolveWgpuStagingPoolApi, resolvers.resolveWgpuStagingPoolApi);
  assert.strictEqual(wgpuWorker.resolveWgpuPresentSurfaceApi, resolvers.resolveWgpuPresentSurfaceApi);
  assert.strictEqual(wgpuWorker.resolveWgpuResourceOpsApi, resolvers.resolveWgpuResourceOpsApi);
  assert.strictEqual(wgpuWorker.resolveWgpuPassDispatchApi, resolvers.resolveWgpuPassDispatchApi);
});

test('run_smoke_demo.js side-effect-imports all 6 newly extracted sibling modules before wgpu_worker.js', () => {
  const smokeSrc = readFileSync(SMOKE_DEMO_PATH, 'utf8');
  const wgpuIdx = smokeSrc.indexOf("import '../workers/wgpu_worker.js'");
  assert.ok(wgpuIdx > 0, 'run_smoke_demo.js must import wgpu_worker.js');
  for (const { file } of SPLIT_MODULES) {
    const idx = smokeSrc.indexOf(`import '../workers/${file}'`);
    assert.ok(
      idx > 0 && idx < wgpuIdx,
      `run_smoke_demo.js must import ${file} before wgpu_worker.js`
    );
  }
});

test('classic Web Worker VM loads wgpu_worker.js cleanly via importScripts across all 6 new sibling modules', () => {
  const { ctx, loaded } = createClassicWorkerContext();
  const src = readWorkerSource('wgpu_worker.js');
  assert.doesNotThrow(() => {
    vm.runInContext(src, ctx, { filename: 'wgpu_worker.js' });
  });
  assert.ok(ctx.PlayGta6Wgpu && typeof ctx.PlayGta6Wgpu.WgpuCommandProcessor === 'function');
  assert.ok(typeof ctx.PlayGta6Wgpu.createWgpuWorkerHandler === 'function');
  assert.ok(typeof ctx.onmessage === 'function');
  for (const { file, globalKey } of SPLIT_MODULES) {
    assert.ok(loaded.includes(file), `expected wgpu_worker.js to importScripts ${file}`);
    assert.ok(ctx[globalKey], `expected globalThis.${globalKey} in worker VM`);
  }
});
