import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import {
  RT_BVH_PRELUDE_VERSION,
  RT_BVH_PRELUDE_WGSL,
  MAX_RT_BVH_PRELUDE_CACHE_ENTRIES,
  needsRtBvhPrelude,
  applyRtBvhPrelude,
  clearRtBvhPreludeCache,
  clearCaches as clearRtPreludeCaches,
  reset as resetRtPreludeCache,
  getRtBvhPreludeCacheStats,
} from '../web/workers/rt_bvh_prelude.js';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const WORKERS_DIR = path.join(REPO_ROOT, 'web', 'workers');

const presentSurface = require('../web/workers/wgpu_present_surface.js');
const fallbackShaders = require('../web/workers/wgpu_fallback_shaders.js');
const clampShaders = require('../web/workers/indirect_clamp_shaders.js');
const assetManifest = require('../web/workers/loader_asset_manifest.js');

const CLASSIC_WORKER_MODULES = [
  { file: 'wgpu_present_surface.js', globalName: 'PlayGta6WgpuPresentSurface' },
  { file: 'wgpu_fallback_shaders.js', globalName: 'PlayGta6WgpuFallbackShaders' },
  { file: 'indirect_clamp_shaders.js', globalName: 'PlayGta6IndirectClampShaders' },
  { file: 'loader_asset_manifest.js', globalName: 'PlayGta6LoaderAssetManifest' },
];

function createClassicWorkerContext() {
  const ctx = {
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    URL,
    TextEncoder,
    TextDecoder,
    Uint8Array,
    Uint32Array,
    Int32Array,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    WebAssembly,
    Map,
    Set,
    WeakMap,
    BigInt,
    performance,
  };
  ctx.self = ctx;
  ctx.globalThis = ctx;
  vm.createContext(ctx);
  ctx.importScripts = (...urls) => {
    for (const u of urls) {
      const fullPath = path.join(WORKERS_DIR, path.basename(String(u)));
      const src = fs.readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };
  return ctx;
}

// ---------------------------------------------------------------------------
// 1. Classic Web Worker VM (double importScripts) + Node CommonJS dual compat
// ---------------------------------------------------------------------------

test('Dual compat: all 4 classic worker modules load twice via importScripts with zero lexical leaks and match Node CJS exports', () => {
  const cjsExports = {
    'wgpu_present_surface.js': presentSurface,
    'wgpu_fallback_shaders.js': fallbackShaders,
    'indirect_clamp_shaders.js': clampShaders,
    'loader_asset_manifest.js': assetManifest,
  };

  for (const { file, globalName } of CLASSIC_WORKER_MODULES) {
    const ctx = createClassicWorkerContext();
    const beforeKeys = new Set(Object.keys(ctx));
    // Load twice via importScripts — would throw SyntaxError if any top-level const/let/class leaked.
    ctx.importScripts(`./${file}`);
    const firstApi = ctx[globalName];
    assert.ok(firstApi && typeof firstApi === 'object', `${file} must publish globalThis.${globalName}`);

    ctx.importScripts(`./${file}`);
    const secondApi = ctx[globalName];
    assert.ok(secondApi && typeof secondApi === 'object', `${file} must survive double importScripts`);

    const addedKeys = Object.keys(ctx).filter((k) => !beforeKeys.has(k));
    assert.deepEqual(
      addedKeys,
      [globalName],
      `${file} must only expose globalThis.${globalName} (found: ${addedKeys.join(', ')})`
    );

    const cjsKeys = Object.keys(cjsExports[file]).sort();
    const vmKeys = Object.keys(secondApi).sort();
    assert.deepEqual(vmKeys, cjsKeys, `${file} Worker global exports must match Node CJS exports`);
  }
});

// ---------------------------------------------------------------------------
// 2. wgpu_present_surface.js: lossless 4K resize, zero-alloc present/telemetry, teardown
// ---------------------------------------------------------------------------

test('wgpu_present_surface: lossless 4K resize, zero-alloc acquirePresentTarget & sRGB view descriptors, zero-alloc telemetry, and clean teardown', () => {
  const viewDescs = [];
  const canvasTex = {
    width: 3840,
    height: 2160,
    createView(desc) {
      viewDescs.push(desc);
      return { kind: 'canvasView', desc };
    },
  };
  const canvas = { width: 1920, height: 1080 };
  const ctx = {
    canvas,
    configureCalls: [],
    configure(cfg) {
      this.configureCalls.push(cfg);
    },
    getCurrentTexture() {
      return canvasTex;
    },
  };
  const destroyedResources = [];
  const mockDevice = {
    createBuffer(desc) {
      const buf = {
        ...desc,
        destroyed: false,
        mapAsync: () => Promise.resolve(),
        getMappedRange: () => new ArrayBuffer(desc.size),
        unmap() {},
        destroy() {
          this.destroyed = true;
          destroyedResources.push(buf);
        },
      };
      return buf;
    },
  };

  const surface = new presentSurface.WgpuPresentSurface({
    device: mockDevice,
    ctx,
    canvas,
    format: 'bgra8unorm',
    width: 1920,
    height: 1080,
  });

  // Lossless 4K resize: never downscales
  const resizeRes = surface.resize(3840, 2160);
  assert.equal(resizeRes.width, 3840);
  assert.equal(resizeRes.height, 2160);
  assert.equal(canvas.width, 3840);
  assert.equal(canvas.height, 2160);

  // sRGB view format path reuses frozen SWAPCHAIN_VIEW_FORMAT_DESCS with zero per-present descriptor allocation
  surface._swapchainViewFormat = 'bgra8unorm-srgb';
  const out = {};
  for (let i = 0; i < 10; i += 1) {
    const acquired = surface.acquirePresentTarget(null, null, out);
    assert.strictEqual(acquired, out);
    assert.strictEqual(acquired.canvasTexture, canvasTex);
    assert.strictEqual(acquired.swapchainTexture, canvasTex);
  }
  assert.equal(viewDescs.length, 10);
  assert.strictEqual(viewDescs[0], presentSurface.SWAPCHAIN_VIEW_FORMAT_DESCS['bgra8unorm-srgb']);
  assert.strictEqual(viewDescs[0], viewDescs[9]);
  assert.ok(Object.isFrozen(viewDescs[0]));

  // Zero-alloc resolveSwapchainTelemetry & getStats with `out` scratch reuse
  surface._streamSwapchainFormat = 'bgra8unorm-srgb';
  const telScratch = {};
  const t1 = presentSurface.resolveSwapchainTelemetry(surface, { blitCount: 4 }, telScratch);
  const t2 = presentSurface.resolveSwapchainTelemetry(surface, { blitCount: 5 }, telScratch);
  assert.strictEqual(t1, telScratch);
  assert.strictEqual(t2, telScratch);
  assert.equal(t2.swapchainFormat, 'bgra8unorm-srgb');
  assert.equal(t2.canvasFormat, 'bgra8unorm');
  assert.equal(t2.blitCount, 5);

  const statsScratch = {};
  const s1 = surface.getStats(statsScratch);
  const s2 = surface.getStats(statsScratch);
  assert.strictEqual(s1, statsScratch);
  assert.strictEqual(s2, statsScratch);
  assert.equal(s2.width, 3840);
  assert.equal(s2.height, 2160);
  assert.equal(s2.resizeCount, 1);

  // Clean reset() and destroy() release probe buffers & scratch GPU references
  const probeBuf = surface.ensureSwapchainProbeBuffer(surface);
  assert.ok(probeBuf);
  surface._probeCopySrcScratch.texture = canvasTex;
  surface._probeCopyDstScratch.buffer = probeBuf;
  surface._recordedReadbacks.push({ staging: probeBuf });

  surface.reset();
  assert.equal(surface.isDestroyed, false);
  assert.equal(surface._swapchainProbeBuffer, null);
  assert.equal(surface._probeCopySrcScratch.texture, null);
  assert.equal(surface._probeCopyDstScratch.buffer, null);
  assert.equal(surface._recordedReadbacks.length, 0);
  assert.ok(probeBuf.destroyed);

  surface.destroy();
  assert.equal(surface.isDestroyed, true);
  assert.equal(surface.device, null);
  assert.equal(surface.ctx, null);
  assert.equal(surface.canvas, null);
  assert.equal(surface._swapchain, null);
  assert.equal(surface._displayBounds, null);
  // Idempotent second destroy
  assert.doesNotThrow(() => surface.destroy());
});

// ---------------------------------------------------------------------------
// 3. wgpu_fallback_shaders.js: zero-alloc profile selection, bit-exact hash/entry, caching, teardown
// ---------------------------------------------------------------------------

test('wgpu_fallback_shaders: zero-alloc profile selection, FNV-1a ASCII/UTF-8 parity, frozen descriptors, RT prelude cache & reset/destroy', () => {
  fallbackShaders.clearCaches();

  // 1. selectFallbackShaderProfile across Map, Array, and plain-object collections
  const mapBgCbv = new Map([[0, { hasCbv: true, hasTexture: false }]]);
  const mapBgTex = new Map([[0, { entries: [{ type: 'sampled-texture' }] }]]);
  const mapVb24 = new Map([[0, { stride: 24 }]]);

  for (let i = 0; i < 500; i += 1) {
    assert.equal(
      fallbackShaders.selectFallbackShaderProfile({ vertexCount: 3, bindGroups: mapBgCbv }),
      fallbackShaders.FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV
    );
    assert.equal(
      fallbackShaders.selectFallbackShaderProfile({
        vertexCount: 6,
        bindGroups: mapBgTex,
        vertexBuffers: mapVb24,
      }),
      fallbackShaders.FALLBACK_PROFILE.TEXTURED_QUAD_24B
    );
    assert.equal(
      fallbackShaders.selectFallbackShaderProfile({ vertexCount: 6, bindGroups: { g0: {} } }),
      fallbackShaders.FALLBACK_PROFILE.DEFAULT
    );
  }

  // 2. fnv1a64Hex bit-exact parity for ASCII and multi-byte UTF-8
  const refFnv1a = (str) => {
    const bytes = new TextEncoder().encode(str);
    let h = fallbackShaders.FNV1A_64_OFFSET_BASIS;
    for (let i = 0; i < bytes.length; i += 1) {
      h ^= BigInt(bytes[i]);
      h = (h * fallbackShaders.FNV1A_64_PRIME) & fallbackShaders.U64_MASK;
    }
    return `0x${h.toString(16).padStart(16, '0')}`;
  };
  for (const sample of ['', 'empty:vertex:42', 'shader_hash_0xdeadbeef', 'café_λ_🚀_wgsl']) {
    assert.equal(fallbackShaders.fnv1a64Hex(sample), refFnv1a(sample));
  }

  // 3. extractWgslEntryPoint hoisted regexes
  const sampleWgsl = '@vertex fn vs_custom() {} @fragment fn fs_custom() {} @compute @workgroup_size(8) fn cs_custom() {}';
  assert.equal(fallbackShaders.extractWgslEntryPoint(sampleWgsl, 0), 'vs_custom');
  assert.equal(fallbackShaders.extractWgslEntryPoint(sampleWgsl, 1), 'fs_custom');
  assert.equal(fallbackShaders.extractWgslEntryPoint(sampleWgsl, 2), 'cs_custom');

  // 4. Frozen descriptor constants
  assert.ok(Object.isFrozen(fallbackShaders.FALLBACK_VERTEX_BUFFERS_24B));
  assert.ok(Object.isFrozen(fallbackShaders.FALLBACK_VERTEX_BUFFERS_SPLASH_RECT_24B));
  assert.ok(Object.isFrozen(fallbackShaders.FALLBACK_SYNTH_SAMPLER_BINDING_1));
  assert.ok(Object.isFrozen(fallbackShaders.FALLBACK_SYNTH_SAMPLER_BINDING_2));

  // 5. Inline RT BVH prelude caching & parity with rt_bvh_prelude.js
  assert.equal(fallbackShaders.INLINE_RT_BVH_PRELUDE_VERSION, RT_BVH_PRELUDE_VERSION);
  assert.equal(fallbackShaders.INLINE_RT_BVH_PRELUDE_WGSL, RT_BVH_PRELUDE_WGSL);
  const rtShader = 'enable f16;\n@compute @workgroup_size(64) fn cs() { _ = pg6_load32(vec2<u32>(0u)); }';
  const plainShader = '@compute @workgroup_size(64) fn cs() { let x = 1u; }';

  assert.strictEqual(fallbackShaders.applyRtBvhPreludeInline(plainShader), plainShader);
  assert.equal(fallbackShaders.getCacheStats().inlineRtPreludeCacheEntries, 0);

  const injected1 = fallbackShaders.applyRtBvhPreludeInline(rtShader);
  const injected2 = fallbackShaders.applyRtBvhPreludeInline(rtShader);
  assert.strictEqual(injected1, injected2);
  assert.equal(injected1, applyRtBvhPrelude(rtShader));
  assert.equal(fallbackShaders.getCacheStats().inlineRtPreludeCacheHits, 1);
  assert.equal(fallbackShaders.getCacheStats().inlineRtPreludeCacheMisses, 1);

  // 6. WgpuFallbackShaders.reset / destroy clears all GPU maps and module caches
  const coord = fallbackShaders.createWgpuFallbackShaders();
  const mockProc = {
    _specializedFallbackPipelines: new Map([['1|textured_quad_24b', { pipeline: {} }]]),
    _specializedFallbackBindGroups: new Map([['1|textured_quad_24b|2', {}]]),
    _specializedFallbackShaderModules: new Map([['vertex:textured_quad_24b', { module: {} }]]),
    _defaultFallbackSamplers: new Map([['filtering', {}]]),
    _explicitFallbackDrawContext: { vertexCount: 3 },
    _pendingCommandStreamShaderProfiles: new Map([[1, 'textured_quad_24b']]),
    _pendingCommandStreamScanned: true,
  };
  coord.destroy(mockProc);
  assert.equal(mockProc._specializedFallbackPipelines.size, 0);
  assert.equal(mockProc._specializedFallbackBindGroups.size, 0);
  assert.equal(mockProc._specializedFallbackShaderModules.size, 0);
  assert.equal(mockProc._defaultFallbackSamplers.size, 0);
  assert.equal(mockProc._explicitFallbackDrawContext, null);
  assert.equal(mockProc._pendingCommandStreamShaderProfiles, null);
  assert.equal(mockProc._pendingCommandStreamScanned, false);
  assert.equal(fallbackShaders.getCacheStats().inlineRtPreludeCacheEntries, 0);
  assert.equal(fallbackShaders.getCacheStats().varRefReCacheSize, 0);
});

// ---------------------------------------------------------------------------
// 4. indirect_clamp_shaders.js: memoized WGSL, frozen layout entries, bounded LRU, reset/destroy
// ---------------------------------------------------------------------------

test('indirect_clamp_shaders: frozen layout entries, bounded WGSL LRU cache, zero-alloc stats, and clean reset/destroy', () => {
  clampShaders.clearCaches();

  // 1. Frozen immutable bind group layout entries (identical reference across calls)
  const e1 = clampShaders.buildClampBindGroupLayoutEntries();
  const e2 = clampShaders.buildClampBindGroupLayoutEntries();
  assert.strictEqual(e1, e2);
  assert.strictEqual(e1, clampShaders.CLAMP_BIND_GROUP_LAYOUT_ENTRIES);
  assert.ok(Object.isFrozen(e1));
  assert.ok(Object.isFrozen(e1[0]));
  assert.ok(Object.isFrozen(e1[0].buffer));

  // 2. WGSL memoization & bounded LRU eviction
  const kinds = Object.values(clampShaders.INDIRECT_CLAMP_KIND);
  for (const kind of kinds) {
    const w1 = clampShaders.generateIndirectClampWgsl(kind, { workgroupSize: 64 });
    const w2 = clampShaders.generateIndirectClampWgsl(kind, { workgroupSize: 64 });
    assert.strictEqual(w1, w2);
    assert.ok(w1.includes('@compute @workgroup_size(64)'));
    assert.ok(w1.endsWith('}\n'));
  }
  assert.equal(clampShaders.getCacheStats().wgslCacheHits, kinds.length);
  assert.equal(clampShaders.getCacheStats().wgslCacheMisses, kinds.length);

  // Fill beyond MAX_WGSL_CACHE_ENTRIES and verify cache stays strictly bounded
  for (let wg = 1; wg <= clampShaders.MAX_WGSL_CACHE_ENTRIES + 20; wg += 1) {
    clampShaders.generateIndirectClampWgsl(clampShaders.INDIRECT_CLAMP_KIND.DRAW, {
      workgroupSize: wg,
    });
  }
  assert.ok(clampShaders.getCacheStats().wgslCacheSize <= clampShaders.MAX_WGSL_CACHE_ENTRIES);

  // 3. GpuIndirectClampPass encodeClamp + getStats(out) + reset() + destroy() teardown
  const createdBuffers = [];
  const makeMockDevice = () => ({
    features: new Set(),
    limits: { maxComputeWorkgroupsPerDimension: 65535 },
    queue: { writeBuffer() {} },
    createShaderModule: (d) => ({ kind: 'shader', ...d }),
    createBindGroupLayout: (d) => ({ kind: 'bgl', ...d }),
    createPipelineLayout: (d) => ({ kind: 'pl', ...d }),
    createComputePipeline: (d) => ({ kind: 'pipe', destroyed: false, ...d }),
    createBindGroup: (d) => ({ kind: 'bg', destroyed: false, label: d.label }),
    createBuffer: (d) => {
      const b = {
        ...d,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      createdBuffers.push(b);
      return b;
    },
  });
  const dev1 = makeMockDevice();
  const clampPass = new clampShaders.GpuIndirectClampPass({ device: dev1 });
  const srcBuf = { size: 256, destroyed: false };
  const mockPass = {
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups() {},
  };
  const outRes = {};
  const res = clampPass.clampDrawIndirect(mockPass, { srcBuffer: srcBuf, commandCount: 4 }, outRes);
  assert.strictEqual(res, outRes);
  assert.equal(res.ok, true);
  assert.equal(res.encoded, true);

  const statsOut = {};
  assert.strictEqual(clampPass.getStats(statsOut), statsOut);
  assert.equal(statsOut.gpuClampPassesEncoded, 1);

  // reset() releases GPU buffers/caches without destroying executor
  clampPass.reset();
  assert.equal(clampPass.destroyed, false);
  assert.equal(clampPass._paramsBuffer, null);
  assert.equal(clampPass._outputRingBuffer, null);
  assert.equal(clampPass._bgCache.size, 0);
  assert.equal(clampPass._bgDescriptor.layout, null);
  for (let i = 0; i < 4; i += 1) {
    assert.equal(clampPass._bgEntries[i].resource.buffer, null);
  }
  assert.equal(clampPass._scratchResult.dstBuffer, null);
  assert.ok(createdBuffers.every((b) => b.destroyed));

  // Works again after reset(), then destroy() cleanly releases everything
  const res2 = clampPass.clampDispatchIndirect(mockPass, { srcBuffer: srcBuf, commandCount: 2 }, outRes);
  assert.equal(res2.ok, true);
  clampPass.destroy();
  assert.equal(clampPass.destroyed, true);
  assert.equal(clampPass._paramsBuffer, null);
  assert.equal(clampPass._outputRingBuffer, null);
  assert.equal(clampPass._bgDescriptor.layout, null);
  for (let i = 0; i < 4; i += 1) {
    assert.equal(clampPass._bgEntries[i].resource.buffer, null);
  }

  clampShaders.clearCaches(dev1);
  assert.equal(clampShaders.getCacheStats().wgslCacheSize, 0);
});

// ---------------------------------------------------------------------------
// 5. rt_bvh_prelude.js: SIMD pre-check, bounded LRU cache, bit-exact injection, clearCaches
// ---------------------------------------------------------------------------

test('rt_bvh_prelude: non-RT fast rejection, bounded LRU cache hits/eviction, directives/BOM/comments parity, and reset', () => {
  clearRtBvhPreludeCache();
  assert.strictEqual(clearRtPreludeCaches, clearRtBvhPreludeCache);
  assert.strictEqual(resetRtPreludeCache, clearRtBvhPreludeCache);

  const nonRt = '@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  assert.equal(needsRtBvhPrelude(nonRt), false);
  assert.strictEqual(applyRtBvhPrelude(nonRt), nonRt);
  // Non-RT shaders must NOT pollute the LRU cache
  assert.equal(getRtBvhPreludeCacheStats().entries, 0);
  assert.equal(getRtBvhPreludeCacheStats().misses, 0);

  const rtWithDirectives =
    '\uFEFF/* outer /* nested */ comment */\nenable f16;\ndiagnostic(off, derivative_uniformity);\n@compute @workgroup_size(64) fn main() { _ = pg6_bvh_intersect(vec4<u32>(0u), vec2<u32>(0u), 1.0, vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(1.0)); }';
  const out1 = applyRtBvhPrelude(rtWithDirectives);
  const out2 = applyRtBvhPrelude(rtWithDirectives);
  assert.strictEqual(out1, out2);
  assert.ok(!out1.startsWith('\uFEFF'));
  assert.ok(out1.indexOf('enable f16;') < out1.indexOf(RT_BVH_PRELUDE_WGSL));
  // Strict idempotency
  assert.equal(applyRtBvhPrelude(out1), out1);
  assert.equal(getRtBvhPreludeCacheStats().hits, 1);

  // Comment-only reference does NOT inject prelude
  const commentOnly = '// pg6_load32(vec2<u32>(0u));\n/* pg6_bvh_intersect() */\n@compute @workgroup_size(1) fn main() {}';
  assert.equal(needsRtBvhPrelude(commentOnly), false);
  assert.strictEqual(applyRtBvhPrelude(commentOnly), commentOnly);

  // Eviction stays strictly bounded by MAX_RT_BVH_PRELUDE_CACHE_ENTRIES
  clearRtBvhPreludeCache();
  for (let i = 0; i < MAX_RT_BVH_PRELUDE_CACHE_ENTRIES + 16; i += 1) {
    const wgsl = `@compute @workgroup_size(1) fn main_${i}() { let a = pg6_load32(vec2<u32>(${i}u, 0u)); }`;
    applyRtBvhPrelude(wgsl);
  }
  const st = getRtBvhPreludeCacheStats();
  assert.ok(st.entries <= MAX_RT_BVH_PRELUDE_CACHE_ENTRIES);

  clearRtBvhPreludeCache();
  assert.equal(getRtBvhPreludeCacheStats().entries, 0);
  assert.equal(getRtBvhPreludeCacheStats().cachedChars, 0);
});

// ---------------------------------------------------------------------------
// 6. loader_asset_manifest.js: strict host-path/URL sanitization, URL memoization, C-string & IO hot paths
// ---------------------------------------------------------------------------

test('loader_asset_manifest: strict host-path/URL sanitization, bounded URL cache, C-string SAB/non-SAB parity, and IO telemetry reuse', async () => {
  const vmCtx = createClassicWorkerContext();
  vmCtx.importScripts('./loader_asset_manifest.js');
  const standalone = vmCtx.PlayGta6LoaderAssetManifest;
  standalone.clearCaches();

  // 1. sanitizeAssetUrl rejects host paths, dangerous schemes, protocol-relative URLs, traversals, and control chars
  const unsafeUrls = [
    '',
    '   ',
    'file:///C:/Users/secret/game.wasm',
    'file:///etc/passwd',
    'javascript:alert(1)',
    'data:application/wasm;base64,AGFzbQEAAA==',
    'C:\\Users\\secret\\guest_part_0.wasm',
    'C:/Users/secret/guest_part_0.wasm',
    '\\\\server\\share\\guest_part_0.wasm',
    '//evil.example.com/guest_part_0.wasm',
    '../../etc/passwd',
    'dist/%2e%2e/secret.wasm',
    'dist/bad\x00name.wasm',
    'dist/bad\nname.wasm',
  ];
  for (const bad of unsafeUrls) {
    assert.equal(standalone.sanitizeAssetUrl(bad), null, `expected sanitizeAssetUrl(${JSON.stringify(bad)}) === null`);
  }
  assert.equal(standalone.sanitizeAssetUrl('./dist/guest_part_0.wasm'), './dist/guest_part_0.wasm');
  assert.equal(
    standalone.sanitizeAssetUrl('https://127.0.0.1:8080/dist/guest_part_0.wasm'),
    'https://127.0.0.1:8080/dist/guest_part_0.wasm'
  );

  // 2. loadGuestManifest rejects unsafe URLs without calling fetchFn
  let fetchCalled = false;
  for (const bad of ['file:///etc/passwd', 'javascript:alert(1)', 'C:\\secret\\manifest.json', '../../secret.json']) {
    const res = await standalone.loadGuestManifest({
      url: bad,
      fetchFn: async () => {
        fetchCalled = true;
        return { ok: true, json: async () => ({}) };
      },
    });
    assert.equal(res, null);
  }
  assert.equal(fetchCalled, false);

  // 3. Standalone loadGuestManifest filters unsafe side_modules & runtime_script_url and strips non-numeric wasmMetrics
  const parsedManifest = await standalone.loadGuestManifest({
    url: './dist/guest_manifest.json',
    fetchFn: async () => ({
      ok: true,
      json: async () => ({
        indirect_dispatch: 'shard',
        runtime_script_url: 'file:///C:/Users/secret/runtime.js',
        side_modules: [
          'dist/guest_part_0.wasm',
          'dist/guest_part_0.wasm', // duplicate
          'file:///C:/Users/secret/guest_part_1.wasm',
          '../../escape.wasm',
          'javascript:alert(1).wasm',
          'dist/not_a_wasm.txt',
        ],
        wasm_metrics: {
          total_table_size: 4096,
          leakedHostPath: 'C:\\Users\\secret\\build',
        },
      }),
    }),
  });
  assert.ok(parsedManifest);
  assert.deepEqual(Array.from(parsedManifest.sideModules), ['dist/guest_part_0.wasm']);
  assert.equal(parsedManifest.runtimeScriptUrl, null);
  assert.equal(parsedManifest.wasmMetrics.totalTableSize, 4096);
  assert.equal(parsedManifest.wasmMetrics.leakedHostPath, undefined);

  // 4. compileWasmModuleStreaming rejects unsafe URL strings without leaking path in error message
  await assert.rejects(
    () =>
      standalone.compileWasmModuleStreaming('file:///C:/Users/secret/guest_part_0.wasm', {
        fetchFn: async () => {
          throw new Error('should not fetch');
        },
      }),
    /Rejected unsafe Wasm module URL/
  );

  // 5. createRuntimeLocateFile caches resolved URLs and rejects unsafe inputs
  const locateFile = standalone.createRuntimeLocateFile('http://127.0.0.1:8080/dist/runtime.js');
  assert.equal(locateFile('file:///C:/Users/secret/x.wasm'), '');
  assert.equal(locateFile('../../escape.wasm'), '');
  const resolvedA = locateFile('guest_part_0.wasm');
  const resolvedB = locateFile('guest_part_0.wasm');
  assert.equal(resolvedA, 'http://127.0.0.1:8080/dist/guest_part_0.wasm');
  assert.strictEqual(resolvedA, resolvedB);
  locateFile.clearCache();
  standalone.clearCaches();
  assert.equal(standalone.getCacheStats().resolvedUrlCacheSize, 0);

  // 6. readWasmCString handles both non-SAB ArrayBuffer (zero-copy) and SharedArrayBuffer (copy-safe) with BigInt pointers
  const enc = new TextEncoder().encode('/userdata/saves/slot_utf8_é');
  const ab = new ArrayBuffer(128);
  new Uint8Array(ab, 32).set(enc);
  assert.equal(standalone.readWasmCString({ HEAPU8: new Uint8Array(ab) }, 32n), '/userdata/saves/slot_utf8_é');

  const sab = new SharedArrayBuffer(128);
  new Uint8Array(sab, 16).set(enc);
  assert.equal(standalone.readWasmCString({ HEAPU8: new Uint8Array(sab) }, 16n), '/userdata/saves/slot_utf8_é');

  // 7. createSharedWasmModuleCache incremental largestSideModuleBytes + reset()
  const minimalWasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  const modCache = standalone.createSharedWasmModuleCache();
  const compiledMod = await WebAssembly.compile(minimalWasm);
  assert.equal(modCache.setModule('guest_part_0.wasm', compiledMod, 4096), true);
  assert.equal(modCache.setModule('guest_part_1.wasm', compiledMod, 16384), true);
  assert.equal(modCache.getStats().largestSideModuleBytes, 16384);
  modCache.reset();
  assert.equal(modCache.size, 0);
  assert.equal(modCache.getStats().largestSideModuleBytes, 0);

  // 8. handleIoWorkerMessage scratch reuse across bursts
  const ioState = { mailboxAttached: false, mailboxLanes: 0, lastStats: null };
  let receivedCount = 0;
  for (let i = 0; i < 100; i += 1) {
    assert.equal(
      standalone.handleIoWorkerMessage(
        { stats: { mailboxAttached: true, mailboxLanes: 8, reads: i } },
        {
          state: ioState,
          postToMain: (msg) => {
            assert.equal(msg.type, 'io-stats');
            assert.equal(msg.mailboxLanes, 8);
            receivedCount += 1;
          },
        }
      ),
      true
    );
  }
  assert.equal(receivedCount, 100);
});
