import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import * as wgslPackLoader from '../web/workers/wgsl_pack_loader.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const workersDir = path.join(repoRoot, 'web/workers');
const require = createRequire(import.meta.url);

const pipelineCacheMod = require('../web/workers/pipeline_cache.js');
const psoPrewarmerMod = require('../web/workers/pso_prewarmer.js');
const rtPoolMod = require('../web/workers/rt_pool.js');

const { WebGpuPipelineCache, hashDescriptorKey } = pipelineCacheMod;
const { PsoPrewarmer, computeRecipeKey, sanitizePsoRecipe, fnv1a64Hex } = psoPrewarmerMod;
const { RenderTargetPool, TEXTURE_USAGE } = rtPoolMod;
const {
  WgslPackCache,
  buildWgslPackBuffer,
  fnv1a64,
  formatHashHex,
  parseWgslPack,
} = wgslPackLoader;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createClassicWorkerVm({ withImportScripts = true, extraGlobals = {} } = {}) {
  const imported = [];
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    performance,
    TextEncoder,
    TextDecoder,
    AbortController,
    setTimeout,
    clearTimeout,
    ...extraGlobals,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);

  if (withImportScripts) {
    sandbox.importScripts = (...urls) => {
      for (const rel of urls) {
        imported.push(rel);
        const fullPath = path.resolve(workersDir, rel);
        const src = fs.readFileSync(fullPath, 'utf8');
        vm.runInContext(src, sandbox, { filename: fullPath });
      }
    };
  }

  return { sandbox, imported };
}

function runWorkerScript(sandbox, filename) {
  const fullPath = path.join(workersDir, filename);
  const src = fs.readFileSync(fullPath, 'utf8');
  vm.runInContext(src, sandbox, { filename: fullPath });
}

function createMockGpuDevice(options = {}) {
  let nextId = 1;
  const calls = {
    render: 0,
    renderAsync: 0,
    compute: 0,
    computeAsync: 0,
    shaderModule: 0,
    createTexture: 0,
    createView: 0,
    destroyTexture: 0,
  };
  const createdTextures = [];
  const lostDeferred = options.withLostPromise ? createDeferred() : null;

  const device = {
    calls,
    createdTextures,
    ...(options.limits ? { limits: options.limits } : {}),
    ...(options.features ? { features: options.features } : {}),
    ...(lostDeferred ? { lost: lostDeferred.promise } : {}),
    createShaderModule(desc) {
      calls.shaderModule += 1;
      return {
        kind: 'GPUShaderModule',
        id: nextId++,
        label: desc.label || '',
        code: desc.code || '',
        getCompilationInfo: async () => ({ messages: [] }),
      };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', id: nextId++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', id: nextId++, desc };
    },
    createRenderPipeline(desc) {
      calls.render += 1;
      return { kind: 'GPURenderPipeline', id: nextId++, desc };
    },
    async createRenderPipelineAsync(desc) {
      calls.renderAsync += 1;
      if (options.renderAsyncImpl) {
        return options.renderAsyncImpl(desc, nextId++);
      }
      return { kind: 'GPURenderPipeline', id: nextId++, desc, async: true };
    },
    createComputePipeline(desc) {
      calls.compute += 1;
      return { kind: 'GPUComputePipeline', id: nextId++, desc };
    },
    async createComputePipelineAsync(desc) {
      calls.computeAsync += 1;
      if (options.computeAsyncImpl) {
        return options.computeAsyncImpl(desc, nextId++);
      }
      return { kind: 'GPUComputePipeline', id: nextId++, desc, async: true };
    },
    createTexture(desc) {
      calls.createTexture += 1;
      const texId = nextId++;
      const tex = {
        id: texId,
        label: desc.label,
        desc,
        destroyed: false,
        destroyCount: 0,
        viewCount: 0,
        createView(viewDesc) {
          calls.createView += 1;
          this.viewCount += 1;
          return { kind: 'GPUTextureView', texId, viewId: nextId++, viewDesc: viewDesc || null };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
          calls.destroyTexture += 1;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
  };

  return { device, calls, createdTextures, lostDeferred };
}

function makeRenderRecipe(n, overrides = {}) {
  return {
    kind: 'render',
    vsHash: `0x${(0x10000 + n).toString(16).padStart(16, '0')}`,
    psHash: `0x${(0x20000 + n).toString(16).padStart(16, '0')}`,
    vertexEntry: 'vs_main',
    fragmentEntry: 'fs_main',
    targetFormats: ['bgra8unorm', 'rgba16float'],
    blendStates: [
      {
        color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
        alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
        writeMask: 0xf,
      },
      null,
    ],
    depthStencil: {
      format: 'depth32float-stencil8',
      depthWriteEnabled: true,
      depthCompare: 'less-equal',
      depthBias: 2,
      depthBiasSlopeScale: 1.5,
      depthBiasClamp: 0.25,
      stencilReadMask: 0xff,
      stencilWriteMask: 0x0f,
      stencilFront: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'replace' },
      stencilBack: { compare: 'equal', failOp: 'zero', depthFailOp: 'invert', passOp: 'keep' },
    },
    primitive: {
      topology: 'triangle-list',
      frontFace: 'ccw',
      cullMode: 'back',
      unclippedDepth: false,
    },
    multisample: { count: 4, mask: 0xffffffff, alphaToCoverageEnabled: false },
    vertexBuffers: [
      {
        arrayStride: 24,
        stepMode: 'vertex',
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x4' },
          { shaderLocation: 1, offset: 16, format: 'float32x2' },
        ],
      },
      null,
    ],
    layoutKey: 'auto',
    ...overrides,
  };
}

// =============================================================================
// 1. PsoPrewarmer: Zero-JSON.stringify bit-exact key hashing, collision resistance,
//    bounded _compiledCache LRU, O(1) waiter queue, and clean reset()/destroy()
// =============================================================================

test('PsoPrewarmer.computeRecipeKey is zero-JSON.stringify, bit-exact with legacy JSON digest, and collision-resistant', () => {
  const base = sanitizePsoRecipe(makeRenderRecipe(1));
  const legacyDigest = (recipe) =>
    fnv1a64Hex(
      JSON.stringify({
        kind: recipe.kind,
        vsHash: recipe.vsHash,
        psHash: recipe.psHash,
        csHash: recipe.csHash,
        vertexEntry: recipe.vertexEntry,
        fragmentEntry: recipe.fragmentEntry,
        computeEntry: recipe.computeEntry,
        targetFormats: recipe.targetFormats,
        blendStates: recipe.blendStates,
        depthStencil: recipe.depthStencil,
        primitive: recipe.primitive,
        multisample: recipe.multisample,
        vertexBuffers: recipe.vertexBuffers,
        layoutKey: recipe.layoutKey,
      })
    );

  // Verify bit-exact parity across rich render, minimal render, and compute recipes BEFORE patching JSON.stringify.
  const variants = [
    base,
    sanitizePsoRecipe(makeRenderRecipe(2)),
    sanitizePsoRecipe(makeRenderRecipe(1, { psHash: null, fragmentEntry: null, targetFormats: [], blendStates: [] })),
    sanitizePsoRecipe(makeRenderRecipe(1, { targetFormats: ['rgba8unorm-srgb', 'rgba16float'] })),
    sanitizePsoRecipe(makeRenderRecipe(1, { primitive: { topology: 'triangle-strip', stripIndexFormat: 'uint16', cullMode: 'none' } })),
    sanitizePsoRecipe(makeRenderRecipe(1, { multisample: { count: 1, mask: 0xff, alphaToCoverageEnabled: true } })),
    sanitizePsoRecipe(makeRenderRecipe(1, { layoutKey: '0x000000000000abcd' })),
    sanitizePsoRecipe(makeRenderRecipe(1, { depthStencil: null })),
    sanitizePsoRecipe(makeRenderRecipe(1, { vertexBuffers: [] })),
    sanitizePsoRecipe({ kind: 'compute', csHash: '0x000000000000c0de', computeEntry: 'cs_main', layoutKey: 'auto' }),
    sanitizePsoRecipe({ kind: 'compute', csHash: '0x000000000000c0df', computeEntry: 'cs_main', layoutKey: 'auto' }),
    sanitizePsoRecipe({ kind: 'compute', csHash: '0x000000000000c0de', computeEntry: 'cs_alt', layoutKey: 'auto' }),
  ];

  const expectedDigests = variants.map((v) => legacyDigest(v));
  const uniqueKeys = new Set();

  // Now forbid JSON.stringify completely on sanitizePsoRecipe + computeRecipeKey + record!
  const origStringify = JSON.stringify;
  JSON.stringify = () => {
    throw new Error('JSON.stringify must not be called in PsoPrewarmer key/record hot paths');
  };
  try {
    const prewarmer = new PsoPrewarmer();
    for (let i = 0; i < variants.length; i += 1) {
      const k = computeRecipeKey(variants[i]);
      assert.equal(k, expectedDigests[i], `variant ${i} must match legacy JSON digest bit-for-bit`);
      assert.equal(variants[i].key, k);
      uniqueKeys.add(k);
      const rec = prewarmer.record(variants[i]);
      assert.ok(rec);
      assert.equal(rec.key, k);
    }
    assert.equal(uniqueKeys.size, variants.length, 'every distinct PSO recipe variant must hash to a unique key');
  } finally {
    JSON.stringify = origStringify;
  }
});

test('PsoPrewarmer enforces bounded _compiledCache LRU, O(1) waiter queue under concurrency, and clean reset/destroy', async () => {
  const deferreds = [];
  const { device } = createMockGpuDevice({
    renderAsyncImpl: (_desc, id) => {
      const d = createDeferred();
      deferreds.push({ d, id });
      return d.promise;
    },
  });

  const prewarmer = new PsoPrewarmer({
    device,
    maxEntries: 8,
    maxCompiledEntries: 3,
    maxConcurrency: 2,
  });

  const recipes = [];
  for (let i = 0; i < 6; i += 1) {
    recipes.push(sanitizePsoRecipe(makeRenderRecipe(100 + i)));
  }

  const resolver = (recipe) => ({
    layout: 'auto',
    vertex: { module: { hashHex: recipe.vsHash }, entryPoint: recipe.vertexEntry },
    fragment: {
      module: { hashHex: recipe.psHash },
      entryPoint: recipe.fragmentEntry,
      targets: [{ format: 'bgra8unorm' }],
    },
  });

  const runPromise = prewarmer.prewarm(recipes.slice(0, 5), resolver);

  // Drain all 5 compiles through bounded concurrency=2 queue
  let resolved = 0;
  while (resolved < 5) {
    await new Promise((r) => setTimeout(r, 1));
    while (deferreds.length > 0) {
      const item = deferreds.shift();
      item.d.resolve({ kind: 'GPURenderPipeline', id: item.id });
      resolved += 1;
    }
  }

  const summary = await runPromise;
  assert.equal(summary.succeeded, 5);
  // Standalone _compiledCache is strictly bounded to maxCompiledEntries = 3!
  assert.equal(prewarmer._compiledCache.size, 3);
  assert.equal(prewarmer.hasCompiled(recipes[0].key), false, 'oldest compiled entry evicted');
  assert.equal(prewarmer.hasCompiled(recipes[1].key), false, '2nd oldest compiled entry evicted');
  assert.equal(prewarmer.hasCompiled(recipes[2].key), true);
  assert.equal(prewarmer.hasCompiled(recipes[3].key), true);
  assert.equal(prewarmer.hasCompiled(recipes[4].key), true);

  // Touch recipes[2] via getCompiledPipeline -> becomes MRU so recipes[3] is evicted next!
  const p2 = prewarmer.getCompiledPipeline(recipes[2].key);
  assert.ok(p2);
  // Consecutive MRU read skips re-insertion and keeps same reference
  assert.strictEqual(prewarmer.getCompiledPipeline(recipes[2].key), p2);

  const p5Run = prewarmer.prewarm([recipes[5]], resolver);
  while (deferreds.length === 0) {
    await new Promise((r) => setTimeout(r, 1));
  }
  deferreds.shift().d.resolve({ kind: 'GPURenderPipeline', id: 999 });
  await p5Run;
  assert.equal(prewarmer._compiledCache.size, 3);
  assert.equal(prewarmer.hasCompiled(recipes[2].key), true, 'MRU touched entry must survive eviction');
  assert.equal(prewarmer.hasCompiled(recipes[3].key), false, 'LRU untouched entry must be evicted');
  assert.equal(prewarmer.hasCompiled(recipes[5].key), true);

  // Record entries and verify reset() vs destroy()
  prewarmer.record(recipes[0]);
  assert.equal(prewarmer.getManifestSize(), 1);
  const epochAfterReset = prewarmer.reset({ clearManifest: false, resetStats: false });
  assert.equal(epochAfterReset, 1);
  assert.equal(prewarmer._compiledCache.size, 0);
  assert.equal(prewarmer.getManifestSize(), 1, 'reset({ clearManifest: false }) preserves manifest');

  const epochAfterDestroy = prewarmer.destroy({ resetStats: true });
  assert.equal(epochAfterDestroy, 2);
  assert.equal(prewarmer.getManifestSize(), 0);
  assert.equal(prewarmer._compiledCache.size, 0);
  assert.equal(prewarmer.getStats().prewarmSucceeded, 0);
});

// =============================================================================
// 2. WebGpuPipelineCache: zero-JSON.stringify standalone fallback, MRU hit ordering,
//    automatic device.lost invalidation, and clean entry teardown
// =============================================================================

test('WebGpuPipelineCache standalone bare-VM fallback is zero-JSON.stringify, key-order invariant, and BigInt-safe', () => {
  const { sandbox } = createClassicWorkerVm({ withImportScripts: false });
  runWorkerScript(sandbox, 'pipeline_cache.js');

  vm.runInContext(
    `JSON.stringify = () => { throw new Error('JSON.stringify must not be called in standalone pipeline_cache.js fallback'); };`,
    sandbox
  );
  const api = sandbox.PlayGta6PipelineCache;
  const opaqueA = {};
  const opaqueB = {};
  const d1 = { a: 1, b: 0x123456789abcdef0n, nested: { x: 'foo', y: true }, mod: opaqueA };
  const d2 = { mod: opaqueA, nested: { y: true, x: 'foo' }, b: 0x123456789abcdef0n, a: 1 };
  const d3 = { a: 1, b: 0x123456789abcdef0n, nested: { x: 'foo', y: true }, mod: opaqueB };

  const k1 = api.hashDescriptorKey(d1);
  const k2 = api.hashDescriptorKey(d2);
  const k3 = api.hashDescriptorKey(d3);
  assert.match(k1, /^0x[0-9a-f]{16}$/);
  assert.equal(k1, k2, 'reordered keys must hash identically');
  assert.notEqual(k1, k3, 'distinct opaque objects must not collide');
});

test('WebGpuPipelineCache auto-invalidates on device.lost promise, preserves LRU with MRU skip, and clears alive flags', async () => {
  const { device, calls, lostDeferred } = createMockGpuDevice({ withLostPromise: true });
  const cache = new WebGpuPipelineCache({
    device,
    maxRenderPipelines: 3,
    maxFastLookupEntries: 16,
  });

  const vs1 = device.createShaderModule({ label: 'wgpk:vertex:0x0000000000000001' });
  const vs2 = device.createShaderModule({ label: 'wgpk:vertex:0x0000000000000002' });
  const vs3 = device.createShaderModule({ label: 'wgpk:vertex:0x0000000000000003' });
  const vs4 = device.createShaderModule({ label: 'wgpk:vertex:0x0000000000000004' });
  const fsMod = device.createShaderModule({ label: 'wgpk:fragment:0x00000000000000ff' });

  const mkDesc = (vs) => ({
    layout: 'auto',
    vertex: { module: vs, entryPoint: 'vs_main' },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });

  const d1 = mkDesc(vs1);
  const d2 = mkDesc(vs2);
  const d3 = mkDesc(vs3);
  const d4 = mkDesc(vs4);

  const origStringify = JSON.stringify;
  JSON.stringify = () => {
    throw new Error('JSON.stringify must not be called on WebGpuPipelineCache hot path');
  };
  let p1;
  let p2;
  let p3;
  try {
    p1 = cache.getOrCreateRenderPipeline(d1, 1);
    p2 = cache.getOrCreateRenderPipeline(d2, 2);
    p3 = cache.getOrCreateRenderPipeline(d3, 3);

    // Consecutive MRU hits on p3, then promote p1 to MRU -> p2 must become oldest!
    assert.strictEqual(cache.getFastRenderPipeline(3), p3);
    assert.strictEqual(cache.getFastRenderPipeline(3), p3);
    assert.strictEqual(cache.getFastRenderPipeline(1), p1);
    assert.strictEqual(cache.getFastRenderPipeline(1), p1);

    // Insert d4 -> evicts LRU (p2), preserving p1 and p3!
    const p4 = cache.getOrCreateRenderPipeline(d4, 4);
    assert.ok(p4);
    assert.equal(cache.getFastRenderPipeline(2), null, 'LRU p2 must be evicted');
    assert.strictEqual(cache.getFastRenderPipeline(1), p1, 'recently touched p1 must remain');
    assert.strictEqual(cache.getFastRenderPipeline(3), p3, 'p3 must remain');
    assert.strictEqual(cache.getFastRenderPipeline(4), p4);
    assert.equal(calls.render, 4);
  } finally {
    JSON.stringify = origStringify;
  }

  // Trigger real WebGPU device.lost promise resolution -> automatic cache invalidation!
  const epochBefore = cache.getPrewarmStats().epoch;
  lostDeferred.resolve({ reason: 'unknown', message: 'GPU reset' });
  await new Promise((r) => setTimeout(r, 5));

  assert.equal(cache.getStats().renderCount, 0, 'device.lost must clear cached render pipelines');
  assert.equal(cache.getFastRenderPipeline(1), null, 'device.lost must invalidate fast lookups');
  assert.equal(cache.getFastRenderPipeline(d4), null, 'device.lost must invalidate WeakMap descriptor memo');
  assert.equal(cache.getPrewarmStats().epoch, epochBefore + 1, 'device.lost must bump prewarmer epoch');
});

// =============================================================================
// 3. WgslPack & WgslPackCache: fast hex/BigInt lookup, concurrent Range coalescing,
//    bounded LRU eviction, stale pack stamp release, and clean reset/destroy
// =============================================================================

test('WgslPack & WgslPackCache: fast hex lookup, concurrent Range coalescing, bounded LRU, and clean teardown', async () => {
  const wgslA = '@vertex fn vs_a() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const wgslB = '@fragment fn fs_b() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
  const wgslC = '@compute @workgroup_size(1) fn cs_c() {}';
  const hA = fnv1a64('perf_shader_a');
  const hB = fnv1a64('perf_shader_b');
  const hC = fnv1a64('perf_shader_c');
  const hexA = formatHashHex(hA);
  const hexB = formatHashHex(hB);
  const hexC = formatHashHex(hC);

  const packBuf = buildWgslPackBuffer(
    [
      { hash: hA, stage: 'vertex', wgsl: wgslA },
      { hash: hB, stage: 'fragment', wgsl: wgslB },
      { hash: hC, stage: 'compute', wgsl: wgslC },
    ],
    { version: 2 }
  );
  const packBytes = new Uint8Array(packBuf);

  // 1. Buffer pack fast lookup + zero-wrapper getShaderSource + reset/destroy
  const bufPack = parseWgslPack(packBuf);
  assert.equal(bufPack.size, 3);
  assert.equal(bufPack.has(hexA), true);
  assert.equal(bufPack.getByHash(hexA).wgsl, wgslA);
  assert.equal(bufPack.getSource(hexB), wgslB);
  bufPack.registerDynamicShader(hC, 'compute', '// dynamic override', { override: true });
  assert.equal(bufPack.getByHash(hexC).wgsl, '// dynamic override');
  assert.equal(bufPack.has(hexC), true);
  bufPack.reset();
  assert.equal(bufPack.hasDynamicShader(hC), false);
  assert.equal(bufPack.getByHash(hexC).wgsl, wgslC);
  bufPack.destroy();

  // 2. Ranged pack: concurrent Range coalescing + bounded WGSL LRU + stale-generation guard
  let rangeFetchCount = 0;
  let releaseShaderA = null;
  let holdShaderA = true;

  const mockFetch = async (_url, init = {}) => {
    rangeFetchCount += 1;
    const rangeHeader = init.headers && (init.headers.Range || init.headers.range);
    const m = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader || '');
    assert.ok(m, `Expected HTTP Range header, got ${rangeHeader}`);
    const start = Number(m[1]);
    const end = Math.min(Number(m[2]), packBytes.byteLength - 1);
    const slice = packBytes.slice(start, end + 1);

    // Hold the first payload fetch (after TOC fetch) to test concurrent coalescing
    if (rangeFetchCount === 2 && holdShaderA) {
      await new Promise((resolve) => {
        releaseShaderA = resolve;
      });
    }

    return {
      ok: true,
      status: 206,
      headers: {
        'content-range': `bytes ${start}-${end}/${packBytes.byteLength}`,
        etag: '"perf-v2"',
      },
      async arrayBuffer() {
        return slice.buffer;
      },
    };
  };

  const cache = new WgslPackCache({
    fetch: mockFetch,
    maxCacheEntries: 2,
    maxCompiledModules: 2,
  });

  const rangedPack = await cache.loadIndexFromUrl('/perf.wgsl.pack', { packName: 'main' });
  assert.equal(rangeFetchCount, 1);
  assert.equal(cache.hasShader(hexA), true);
  assert.equal(cache.hasShader(hexB, 'fragment'), true);
  assert.equal(cache.hasShader(hexB, 'vertex'), false);

  const { device, calls } = createMockGpuDevice();

  // Burst 4 concurrent requests for shader A (mixed BigInt & hex string, WGSL + GPUShaderModule)
  const pWgsl1 = cache.getWgslAsync(hexA);
  const pWgsl2 = cache.getWgslAsync(hA);
  const pMod1 = cache.getOrCreateShaderModuleAsync(device, hexA);
  const pMod2 = cache.getOrCreateShaderModuleAsync(device, hA);

  await new Promise((r) => setTimeout(r, 10));
  assert.equal(typeof releaseShaderA, 'function');
  assert.equal(rangeFetchCount, 2, 'all 4 concurrent callers must coalesce into 1 HTTP Range fetch');
  releaseShaderA();

  const [s1, s2, mod1, mod2] = await Promise.all([pWgsl1, pWgsl2, pMod1, pMod2]);
  assert.equal(s1, wgslA);
  assert.equal(s2, wgslA);
  assert.strictEqual(mod1, mod2, 'concurrent async module compiles must return identical GPUShaderModule');
  assert.equal(calls.shaderModule, 1, 'device.createShaderModule must run exactly once');
  assert.equal(cache.getStats().inFlightCoalesced, 3);

  // Populate B and C -> bounded maxCacheEntries=2 and maxCompiledModules=2 evict A cleanly!
  holdShaderA = false;
  const modB = await cache.getOrCreateShaderModuleAsync(device, hexB);
  const modC = await cache.getOrCreateShaderModuleAsync(device, hexC);
  assert.ok(modB);
  assert.ok(modC);
  assert.equal(cache.getStats().cachedModules, 2, 'compiled module LRU must stay <= maxCompiledModules');
  assert.equal(cache.getStats().moduleLruEvictions, 1);
  assert.equal(rangedPack.getStats().cachedWgslEntries, 2, 'WGSL LRU must stay <= maxCacheEntries');
  assert.equal(rangedPack.getStats().lruEvictions, 1);

  // Batch pinHashes + unpinHashes
  assert.equal(cache.pinHashes([hexA, hexB]), 2);
  assert.equal(cache.isPinned(hexA), true);
  assert.equal(cache.isPinned(hexB), true);
  assert.equal(cache.unpinHashes([hexA, hexB]), 2);
  assert.equal(cache.isPinned(hexA), false);

  // onDeviceLost evicts only that device's modules while preserving loaded pack index
  assert.equal(cache.onDeviceLost(device), 2);
  assert.equal(cache.getStats().cachedModules, 0);
  assert.equal(cache.hasShader(hexA), true);

  // Replacing a pack & clear() / destroy() immediately releases stale _cachedPackStamps references
  cache.getStats();
  assert.ok(Array.isArray(cache._cachedPackStamps) && cache._cachedPackStamps.length === 1);
  cache.loadPackBuffer(packBuf, 'main');
  assert.equal(cache._cachedPackStamps, null, 'replacing pack must immediately drop stale telemetry pack stamps');
  assert.equal(cache.getShaderSource(hexA), wgslA);

  cache.getStats();
  cache.destroy({ resetStats: true });
  assert.equal(cache._cachedPackStamps, null, 'destroy() must drop telemetry pack stamps');
  assert.equal(cache.getStats().packCount, 0);
  assert.equal(cache.getStats().shaderCount, 0);
  assert.equal(cache.getStats().cachedModules, 0);
});

// =============================================================================
// 4. RenderTargetPool (rt_pool.js): steady-state reuse, O(1) MRU bucket unlink,
//    intra-frame aliasing, trim(), and clean reset() / destroy()
// =============================================================================

test('RenderTargetPool steady-state reuse, O(1) MRU bucket preservation, intra-frame aliasing, trim(), and reset()/destroy()', () => {
  const { device, calls, createdTextures } = createMockGpuDevice();
  const targetBytes = 256 * 256 * 4; // 256 KiB per rgba8unorm 256x256
  const pool = new RenderTargetPool({
    device,
    maxPoolBytes: targetBytes * 4,
    idleFrameTtl: 3,
  });

  const colorDesc = {
    width: 256,
    height: 256,
    format: 'rgba8unorm',
    usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING,
  };
  const copyColorDesc = {
    width: 256,
    height: 256,
    format: 'rgba8unorm',
    usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_SRC,
  };
  const msaaDesc = {
    width: 256,
    height: 256,
    format: 'rgba8unorm',
    sampleCount: 4,
  };

  // Frame 0: allocate 3 identical color targets (tests multi-entry doubly-linked bucket)
  const a1 = pool.acquire(colorDesc, 'a1');
  const a2 = pool.acquire(colorDesc, 'a2');
  const a3 = pool.acquire(colorDesc, 'a3');
  assert.equal(calls.createTexture, 3);
  assert.equal(calls.createView, 3);

  // Release in order a1 -> a2 -> a3 (bucket MRU tail is a3, LRU head is a1)
  assert.equal(pool.release(a1), true);
  assert.equal(pool.release(a2), true);
  assert.equal(pool.release(a3), true);

  // Trigger budget eviction of a1 (oldest in _idleLru, head of bucket!) by acquiring a4 + a5
  const b1 = pool.acquire(copyColorDesc, 'b1');
  assert.equal(calls.createTexture, 4);
  const b2 = pool.acquire({ width: 256, height: 256, format: 'bgra8unorm' }, 'b2');
  assert.equal(calls.createTexture, 5);
  assert.equal(createdTextures[0].destroyed, true, 'LRU a1 must be evicted from head of bucket');

  // Re-acquiring colorDesc MUST pop MRU tail (a3), then a2 — exact MRU order preserved after O(1) unlink!
  assert.equal(pool.release(b1), true);
  assert.equal(pool.release(b2), true);
  const popped1 = pool.acquire(colorDesc);
  assert.equal(popped1.reused, true);
  assert.equal(popped1.id, a3.id, 'MRU tail a3 must be popped first after head eviction');
  const popped2 = pool.acquire(colorDesc);
  assert.equal(popped2.reused, true);
  assert.equal(popped2.id, a2.id, 'a2 must be popped second');
  assert.equal(pool.release(popped1), true);
  assert.equal(pool.release(popped2), true);

  // Intra-frame transient aliasing with superset usage via O(1) alias linked list
  const superset = pool.acquire(copyColorDesc, 'superset');
  assert.equal(superset.reused, true);
  assert.equal(pool.releaseTransient(superset), true);
  // Request subset usage (RENDER_ATTACHMENT only) -> must alias superset in same frame!
  const aliased = pool.acquire({
    width: 256,
    height: 256,
    format: 'rgba8unorm',
    usage: TEXTURE_USAGE.RENDER_ATTACHMENT,
  });
  assert.equal(aliased.reused, true);
  assert.equal(aliased.id, superset.id);
  assert.equal(pool.release(aliased), true);

  // Exact sampleCount isolation: MSAA 4x never reuses sampleCount=1 target
  const msaaBudgetPool = new RenderTargetPool({ device, maxPoolBytes: targetBytes * 8 });
  const rt1x = msaaBudgetPool.acquire(colorDesc);
  msaaBudgetPool.release(rt1x);
  const rt4x = msaaBudgetPool.acquire(msaaDesc);
  assert.equal(rt4x.reused, false, 'sampleCount=4 must never alias sampleCount=1');
  assert.equal(rt4x.desc.sampleCount, 4);
  msaaBudgetPool.release(rt4x);

  // Steady-state 50-frame reuse loop: 0 extra createTexture / createView calls!
  const texCountBefore = calls.createTexture;
  const viewCountBefore = calls.createView;
  for (let frame = 0; frame < 50; frame += 1) {
    const c = msaaBudgetPool.acquire(colorDesc);
    const m = msaaBudgetPool.acquire(msaaDesc);
    assert.equal(c.reused, true);
    assert.equal(m.reused, true);
    assert.strictEqual(c.getView(), c.view);
    assert.strictEqual(msaaBudgetPool.getView(c), c.view);
    assert.equal(msaaBudgetPool.release(m), true);
    assert.equal(msaaBudgetPool.release(c), true);
    msaaBudgetPool.endFrame();
  }
  assert.equal(calls.createTexture, texCountBefore, 'steady-state reuse must allocate 0 textures');
  assert.equal(calls.createView, viewCountBefore, 'steady-state reuse must allocate 0 views');

  // trim() alias evicts oldest idle target (4x MSAA = 4*targetBytes) leaving 1x colorDesc (targetBytes)
  const trimmed = msaaBudgetPool.trim(targetBytes);
  assert.equal(trimmed.evictedCount, 1);
  assert.equal(msaaBudgetPool.getStats().totalBytes, targetBytes);

  // reset() destroys all textures, resets occupancy, and allows rebinding a fresh device!
  const activeBeforeReset = msaaBudgetPool.acquire(colorDesc);
  assert.equal(activeBeforeReset.reused, true);
  const { device: device2, calls: calls2 } = createMockGpuDevice();
  const resetDestroyed = msaaBudgetPool.reset({ device: device2, resetStats: true });
  assert.equal(resetDestroyed, 1);
  assert.equal(msaaBudgetPool.isDestroyed, false);
  assert.equal(msaaBudgetPool.getStats().activeCount, 0);
  assert.equal(msaaBudgetPool.getStats().idleCount, 0);
  assert.equal(msaaBudgetPool.getStats().hits, 0);

  const postResetRt = msaaBudgetPool.acquire(colorDesc);
  assert.equal(postResetRt.reused, false);
  assert.equal(calls2.createTexture, 1);

  // destroy() is idempotent and releases all textures
  msaaBudgetPool.destroy();
  msaaBudgetPool.destroy();
  assert.equal(msaaBudgetPool.isDestroyed, true);
  assert.equal(calls2.destroyTexture, 1);
  pool.destroy();
});

// =============================================================================
// 5. Classic Web Worker VM (importScripts + globalThis.PlayGta6*) + Node CJS
//    dual compatibility across all 4 subsystems
// =============================================================================

test('Classic Web Worker VM + Node CJS dual compatibility with zero global leakage across all worker modules', async () => {
  const { sandbox } = createClassicWorkerVm({ withImportScripts: true });

  // Load all classic Worker UMD modules (and verify double-import idempotence)
  sandbox.importScripts('./pso_prewarmer.js');
  sandbox.importScripts('./pipeline_cache.js');
  sandbox.importScripts('./rt_pool.js');
  sandbox.importScripts('./wgpk_binary_format.js');
  sandbox.importScripts('./wgpk_range_fetcher.js');

  assert.doesNotThrow(() => {
    sandbox.importScripts('./pso_prewarmer.js');
    sandbox.importScripts('./pipeline_cache.js');
    sandbox.importScripts('./rt_pool.js');
    sandbox.importScripts('./wgpk_binary_format.js');
    sandbox.importScripts('./wgpk_range_fetcher.js');
  });

  // Verify expected globalThis.PlayGta6* surfaces exist and internal helpers did not leak
  assert.equal(typeof sandbox.PlayGta6PsoPrewarmer.PsoPrewarmer, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelineCache.WebGpuPipelineCache, 'function');
  assert.equal(typeof sandbox.PlayGta6RenderTargetPool.RenderTargetPool, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpkBinaryFormat.buildWgslPackBuffer, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpkRangeFetcher.coalesceEntryRanges, 'function');

  assert.equal(sandbox.RECIPE_KEY_HASH_STATE, undefined);
  assert.equal(sandbox.HANDLE_STATE, undefined);
  assert.equal(sandbox.STANDALONE_HASH_STATE, undefined);

  // Verify key parity between classic Worker VM and Node CommonJS (create VM-realm objects)
  const sampleRecipe = makeRenderRecipe(42);
  const vmSampleRecipe = vm.runInContext(`(${JSON.stringify(sampleRecipe)})`, sandbox);
  const vmSanitized = sandbox.PlayGta6PsoPrewarmer.sanitizePsoRecipe(vmSampleRecipe);
  const nodeSanitized = sanitizePsoRecipe(sampleRecipe);
  assert.equal(vmSanitized.key, nodeSanitized.key);

  const vmDesc = vm.runInContext(
    `({
      layout: 'auto',
      vertex: { module: { label: 'wgpk:vertex:0x000000000000abcd' }, entryPoint: 'vs_main' },
      fragment: {
        module: { label: 'wgpk:fragment:0x000000000000ef01' },
        entryPoint: 'fs_main',
        targets: [{ format: 'bgra8unorm' }],
      },
    })`,
    sandbox
  );
  const nodeDesc = {
    layout: 'auto',
    vertex: { module: { label: 'wgpk:vertex:0x000000000000abcd' }, entryPoint: 'vs_main' },
    fragment: {
      module: { label: 'wgpk:fragment:0x000000000000ef01' },
      entryPoint: 'fs_main',
      targets: [{ format: 'bgra8unorm' }],
    },
  };
  assert.equal(
    sandbox.PlayGta6PipelineCache.hashDescriptorKey(vmDesc),
    hashDescriptorKey(nodeDesc)
  );

  // End-to-end RenderTargetPool + WebGpuPipelineCache inside classic Worker VM
  const { device } = createMockGpuDevice();
  const vmPool = new sandbox.PlayGta6RenderTargetPool.RenderTargetPool({ device });
  const rt = vmPool.acquire({ width: 128, height: 128, format: 'rgba16float' });
  assert.ok(rt.texture);
  assert.ok(rt.view);
  assert.equal(vmPool.release(rt), true);
  assert.equal(vmPool.trim(0).evictedCount, 1);
  vmPool.reset();
  vmPool.destroy();

  const vmCache = new sandbox.PlayGta6PipelineCache.WebGpuPipelineCache({ device });
  const p = vmCache.getOrCreateRenderPipeline(vmDesc, 7);
  assert.strictEqual(vmCache.getFastRenderPipeline(7), p);
  assert.equal(vmCache.exportPsoManifest().count, 1);
  vmCache.destroy();
});
