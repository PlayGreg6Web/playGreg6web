import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const loaderPath = path.join(repoRoot, 'web', 'loader.js');

// (i64 items, i64 count) -> i32, imported as env.host_httpfs_readv and re-exported via `readv`.
function readvImportModuleBytes() {
  const name = Buffer.from('host_httpfs_readv');
  const importBody = [0x01, 0x03, ...Buffer.from('env'), name.length, ...name, 0x00, 0x00];
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x07, 0x01, 0x60, 0x02, 0x7e, 0x7e, 0x01, 0x7f,
    0x02, importBody.length, ...importBody,
    0x03, 0x02, 0x01, 0x00,
    0x07, 0x09, 0x01, 0x05, ...Buffer.from('readv'), 0x00, 0x01,
    0x0a, 0x0a, 0x01, 0x08, 0x00, 0x20, 0x00, 0x20, 0x01, 0x10, 0x00, 0x0b,
  ]);
}

// Mimics Emscripten MAIN_MODULE: an import the main module leaves undefined becomes a stub that
// calls `wasmImports[name]`, i.e. itself until the loader's pthread shim replaces it (#2419).
const FAKE_RUNTIME_JS = `
var wasmImports = {};
function _host_httpfs_readv(...args) { return wasmImports['host_httpfs_readv'](...args); }
_host_httpfs_readv.stub = true;
wasmImports.host_httpfs_readv = _host_httpfs_readv;
var instance = new WebAssembly.Instance(new WebAssembly.Module(self.__readvModuleBytes), { env: wasmImports });
self.__readvResult = { stub: _host_httpfs_readv, wasmImports, instance };
`;

test('pthread loader.js wires host_httpfs_readv instead of leaving the self-calling stub', () => {
  const workerSelf = {
    name: 'em-pthread-1',
    location: { href: 'http://127.0.0.1:8080/loader.js' },
    __readvModuleBytes: readvImportModuleBytes(),
    WebAssembly: {
      Module: WebAssembly.Module,
      Instance: WebAssembly.Instance,
      instantiate: WebAssembly.instantiate,
    },
    addEventListener() {},
    postMessage() {},
  };
  const sandbox = {
    self: workerSelf,
    URL,
    Uint8Array, Int32Array, Uint32Array, BigInt64Array, BigUint64Array, DataView, ArrayBuffer,
    SharedArrayBuffer, Atomics, BigInt, TextEncoder, TextDecoder, Map, Set, WeakMap, Promise,
    Error, RangeError, TypeError, Number, Math, Date, Object, Array, Proxy, Reflect, JSON,
    setTimeout, clearTimeout, console,
    fetch: async () => ({ ok: false, status: 404 }),
    importScripts(scriptPath) {
      if (scriptPath.endsWith('runtime.js')) {
        vm.runInContext(FAKE_RUNTIME_JS, context, { filename: 'fake_runtime.js' });
        return;
      }
      const resolved = path.resolve(repoRoot, 'web', scriptPath);
      vm.runInContext(fs.readFileSync(resolved, 'utf8'), context, { filename: resolved });
    },
  };
  // In a real worker `self === globalThis`, so runtime.js sees the WebAssembly the shim patched.
  sandbox.WebAssembly = workerSelf.WebAssembly;
  sandbox.globalThis = sandbox;
  const context = vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(loaderPath, 'utf8'), context, { filename: loaderPath });

  const result = workerSelf.__readvResult;
  assert.ok(result, 'fake runtime.js did not run in the pthread worker');
  assert.notEqual(result.wasmImports.host_httpfs_readv, result.stub, 'stub left in wasmImports');
  assert.equal(result.wasmImports.host_httpfs_readv.name, 'host_httpfs_readv');
  // No httpfs client attached yet: the real import reports "batch unavailable" (-1), no recursion.
  assert.equal(result.instance.exports.readv(0n, 1n), -1);
});

test('pthread env patching falls back for optional host imports the host env lacks', () => {
  const { createPatchedPthreadEnv } = require('../web/loader.js');
  const wasmImports = {};
  const stub = (...args) => wasmImports.host_httpfs_readv(...args);
  stub.stub = true;
  wasmImports.host_httpfs_readv = stub;
  const statStub = (...args) => wasmImports.host_httpfs_stat(...args);
  statStub.stub = true;
  wasmImports.host_httpfs_stat = statStub;

  const patched = createPatchedPthreadEnv(
    wasmImports,
    { host_log() {} },
    new Set(['host_httpfs_readv', 'host_httpfs_stat']),
  );
  assert.equal(wasmImports.host_httpfs_readv(0n, 1n), -1);
  assert.equal(patched.host_httpfs_readv(0n, 1n), -1);
  assert.equal(wasmImports.host_httpfs_stat(0n, 0n), -38n);
});
