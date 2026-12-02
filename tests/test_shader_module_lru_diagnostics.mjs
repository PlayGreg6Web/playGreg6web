import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const WORKERS_DIR = path.join(REPO_ROOT, 'web', 'workers');

const lruMod = require('../web/workers/shader_module_lru.js');
const diagMod = require('../web/workers/wgpu_diagnostics_summary.js');

const {
  ShaderModuleLru,
  attachShaderModuleLruToProcessor,
  noteShaderModuleLiveForProcessor,
  evictColdShaderModulesForProcessor,
} = lruMod;
const { WgpuDiagnosticsTracker, buildShaderModuleLruSummary } = diagMod;

function resolvePythonBin() {
  for (const bin of ['python', 'python3']) {
    try {
      execFileSync(bin, ['--version'], { stdio: 'pipe' });
      return bin;
    } catch (_) {
      // Try next binary.
    }
  }
  return null;
}

test('#2419/#663 ShaderModuleLru getStats/getTelemetry and buildShaderModuleLruSummary expose canonical Browser LRU metrics while preserving legacy keys', () => {
  const mockPack = {
    has: (h) => typeof h === 'string' && h.startsWith('0x'),
    hasCachedWgslText: () => true,
    getWgsl: (h) => `// wgsl ${h}`,
  };
  const processor = {
    wgslPackCache: mockPack,
    shaderModules: new Map(),
    _shaderModuleGenerations: new Map(),
    _pendingRangedPipelines: new Map(),
    _liveDeferredRangedShaderCount: 0,
    _shaderModuleLruHits: 0,
    _shaderModuleLruMisses: 0,
  };

  const lru = attachShaderModuleLruToProcessor(processor, {
    maxLive: 3,
    maxWgslBytes: 4096,
  });

  // Add 4 compiled pack entries whose entry.code was cleared after setting _compiledWgslBytes.
  for (let i = 1; i <= 4; i += 1) {
    const entry = {
      source: 'pack',
      module: { id: i },
      hashHex: `0x000000000000000${i}`,
      code: null,
      _compiledWgslBytes: 1000,
    };
    processor.shaderModules.set(i, entry);
    assert.equal(noteShaderModuleLiveForProcessor(processor, i, entry), true);
  }
  // Pin shader 2, then evict down to capacity 3 (evicts oldest unpinned: shader 1).
  lru.pin(2);
  assert.equal(evictColdShaderModulesForProcessor(processor), 1);
  // Touch live shader 3 (hit) and re-materialize evicted shader 1.
  const entry3 = processor.shaderModules.get(3);
  assert.equal(noteShaderModuleLiveForProcessor(processor, 3, entry3), true);
  const entry1 = processor.shaderModules.get(1);
  entry1.module = { id: 1, remat: true };
  assert.equal(noteShaderModuleLiveForProcessor(processor, 1, entry1), true);
  // Evict down to capacity 3 again (skips pinned 2, evicts 4).
  assert.equal(evictColdShaderModulesForProcessor(processor), 1);

  // 1) Legacy enumerable keys on getStats() stay unchanged while canonical aliases are readable.
  const stats = lru.getStats();
  assert.deepEqual(Object.keys(stats).sort(), [
    'evictedPendingCount',
    'evictions',
    'liveCount',
    'maxLive',
    'peakLiveCount',
    'pinnedCount',
    'rematerializations',
  ]);
  assert.equal(stats.live, 3);
  assert.equal(stats.capacity, 3);
  assert.equal(stats.peak, 4);
  assert.equal(stats.pinned, 1);
  assert.equal(stats.wgslBytes, 3000);
  assert.equal(stats.maxWgslBytes, 4096);

  // 2) getTelemetry() exposes all enumerable canonical & legacy fields.
  const tel = lru.getTelemetry();
  assert.equal(tel.live, 3);
  assert.equal(tel.capacity, 3);
  assert.equal(tel.peak, 4);
  assert.equal(tel.pinned, 1);
  assert.equal(tel.evictions, 2);
  assert.equal(tel.rematerializations, 1);
  assert.equal(tel.wgslBytes, 3000);
  assert.equal(tel.maxWgslBytes, 4096);

  // 3) buildShaderModuleLruSummary & WgpuDiagnosticsTracker.buildSummary expose exact canonical + legacy shape.
  const tracker = new WgpuDiagnosticsTracker({ processor });
  const summary = tracker.buildSummary();
  const lruSummary = summary.shaderModuleLru;
  assert.deepEqual(lruSummary, buildShaderModuleLruSummary(processor));

  assert.equal(lruSummary.live, 3);
  assert.equal(lruSummary.capacity, 3);
  assert.equal(lruSummary.peak, 4);
  assert.equal(lruSummary.pinned, 1);
  assert.equal(lruSummary.evictions, 2);
  assert.equal(lruSummary.rematerializations, 1);
  assert.equal(lruSummary.wgslBytes, 3000);
  assert.equal(lruSummary.maxWgslBytes, 4096);

  // Legacy fields preserved identically:
  assert.equal(lruSummary.evicted, 2);
  assert.equal(lruSummary.maxEntries, 3);
  assert.equal(lruSummary.maxLive, 3);
  assert.equal(lruSummary.liveCount, 3);
  assert.equal(lruSummary.peakLive, 4);
  assert.equal(lruSummary.peakLiveCount, 4);
  assert.equal(lruSummary.pinnedCount, 1);
  assert.equal(lruSummary.liveWgslBytes, 3000);
});

test('#2419/#663 buildShaderModuleLruSummary handles disabled Infinity bounds and legacy getStats-only mocks', () => {
  const disabledLru = new ShaderModuleLru({ disableShaderModuleLru: true });
  disabledLru.touch(1, 512);
  const disabledSummary = buildShaderModuleLruSummary({ _shaderModuleLru: disabledLru });
  assert.equal(disabledSummary.live, 1);
  assert.equal(disabledSummary.capacity, null);
  assert.equal(disabledSummary.maxEntries, null);
  assert.equal(disabledSummary.maxWgslBytes, null);
  assert.equal(disabledSummary.wgslBytes, 512);
  assert.equal(disabledSummary.peak, 1);

  // Custom mock exposing only getStats() without tracked resident bytes falls back to scanning shaderModules.
  const mockEntries = new Map([[10, 0], [20, 0]]);
  const mockProc = {
    _shaderModuleLru: {
      _entries: mockEntries,
      getStats: () => ({
        maxLive: 16,
        liveCount: 2,
        peakLiveCount: 5,
        pinnedCount: 1,
        evictions: 3,
        rematerializations: 1,
      }),
    },
    shaderModules: new Map([
      [10, { _compiledWgslBytes: 1200 }],
      [20, { code: 'x'.repeat(800) }],
    ]),
  };
  const mockSummary = buildShaderModuleLruSummary(mockProc);
  assert.equal(mockSummary.live, 2);
  assert.equal(mockSummary.capacity, 16);
  assert.equal(mockSummary.peak, 5);
  assert.equal(mockSummary.pinned, 1);
  assert.equal(mockSummary.evictions, 3);
  assert.equal(mockSummary.rematerializations, 1);
  assert.equal(mockSummary.wgslBytes, 2000);
  assert.equal(mockSummary.liveWgslBytes, 2000);
  assert.equal(mockSummary.maxWgslBytes, null);
});

test('#2419/#663 shader_module_lru.js + wgpu_diagnostics_summary.js load cleanly via classic Web Worker importScripts', () => {
  const sandbox = {
    console,
    Map,
    Set,
    WeakMap,
    BigInt,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
    RegExp,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...rels) => {
    for (const rel of rels) {
      const full = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: full });
    }
  };

  assert.doesNotThrow(() => {
    ctx.importScripts('./shader_module_lru.js', './wgpu_diagnostics_summary.js');
  });

  const out = vm.runInContext(
    `(() => {
      const lru = new PlayGta6ShaderModuleLru.ShaderModuleLru({ maxLive: 4, maxWgslBytes: 8192 });
      lru.touch(1, 2048);
      lru.touch(2, 1024);
      lru.pin(2);
      const tracker = new PlayGta6WgpuDiagnosticsSummary.WgpuDiagnosticsTracker({
        processor: { _shaderModuleLru: lru },
      });
      return tracker.buildSummary().shaderModuleLru;
    })()`,
    ctx
  );

  assert.equal(out.live, 2);
  assert.equal(out.capacity, 4);
  assert.equal(out.peak, 2);
  assert.equal(out.pinned, 1);
  assert.equal(out.evictions, 0);
  assert.equal(out.rematerializations, 0);
  assert.equal(out.wgslBytes, 3072);
  assert.equal(out.maxWgslBytes, 8192);
});

test('#2419/#663 end-to-end JS buildShaderModuleLruSummary -> Python browser_boot_diagnostics prefers live Browser LRU over C++ 0/0 stub', (t) => {
  const py = resolvePythonBin();
  if (!py) {
    t.skip('python interpreter unavailable');
    return;
  }
  const lru = new ShaderModuleLru({ maxLive: 32, maxWgslBytes: 8 * 1024 * 1024 });
  for (let i = 1; i <= 35; i += 1) {
    lru.touch(i, 128 * 1024);
  }
  lru.pin(34);
  lru.pin(35);
  lru.evictIfNeeded();
  lru.recordRematerialization(1, 128 * 1024);
  lru.evictIfNeeded();

  const browserLruSummary = buildShaderModuleLruSummary({ _shaderModuleLru: lru });

  const probe = {
    bootState: {
      runtimeDiagnostics: {
        // Inactive C++ native-executor stub emitted on Browser Wasm64:
        shader_module_lru: {
          live_count: 0,
          max_live: 0,
          peak_live_count: 0,
          pinned_count: 0,
          evictions: 0,
          rematerializations: 0,
        },
      },
      gpu: {
        pipelineDiagnostics: {
          shaderModuleLru: browserLruSummary,
        },
      },
    },
  };

  const script = [
    'import json, sys',
    `sys.path.insert(0, ${JSON.stringify(path.join(REPO_ROOT, 'tools'))})`,
    'import browser_boot_diagnostics as bbd',
    'payload = json.loads(sys.stdin.read())',
    'summary = bbd.summarize_runtime_diagnostics(payload)',
    'digest = bbd.format_runtime_diagnostics_digest(summary)',
    'print(json.dumps({"summary": summary, "digest": digest}))',
  ].join('\n');

  const rawOut = execFileSync(py, ['-c', script], {
    input: JSON.stringify(probe),
    encoding: 'utf8',
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  const parsed = JSON.parse(rawOut);
  const pyLru = parsed.summary.shader_module_lru;

  assert.equal(pyLru.live_count, 32);
  assert.equal(pyLru.max_live, 32);
  assert.equal(pyLru.peak_live_count, 35);
  assert.equal(pyLru.pinned_count, 2);
  assert.equal(pyLru.evictions, 4);
  assert.equal(pyLru.rematerializations, 1);
  assert.equal(pyLru.wgsl_bytes, 32 * 128 * 1024);
  assert.equal(pyLru.max_wgsl_bytes, 8 * 1024 * 1024);

  const digestText = parsed.digest.join('\n');
  assert.ok(
    digestText.includes(
      'shader_module_lru: live=32/32 (peak 35, pinned=2), evictions=4, rematerializations=1, wgsl=4.00/8.00MB'
    ),
    `unexpected digest:\n${digestText}`
  );
});
