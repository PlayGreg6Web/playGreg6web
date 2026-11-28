import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const psoPrewarmerMod = require('../web/workers/pso_prewarmer.js');
const pipelineCacheMod = require('../web/workers/pipeline_cache.js');

const {
  PSO_MANIFEST_VERSION,
  PSO_MANIFEST_FORMAT,
  DEFAULT_MAX_MANIFEST_ENTRIES,
  DEFAULT_MAX_CONCURRENCY,
  RECIPE_FIELD_ALLOWLIST,
  normalizeShaderHash,
  extractShaderHashFromModule,
  sanitizePsoRecipe,
  buildSanitizedRecipeFromDescriptor,
  PsoPrewarmer,
} = psoPrewarmerMod;

const { WebGpuPipelineCache, registerShaderModuleId } = pipelineCacheMod;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createMockDevice({
  withAsync = true,
  renderAsyncImpl = null,
  renderSyncImpl = null,
  computeAsyncImpl = null,
  computeSyncImpl = null,
} = {}) {
  let nextId = 1;
  const calls = {
    createRenderPipeline: [],
    createRenderPipelineAsync: [],
    createComputePipeline: [],
    createComputePipelineAsync: [],
    createShaderModule: [],
  };

  const device = {
    calls,
    createShaderModule(desc) {
      const id = nextId++;
      const mod = {
        id,
        label: desc.label || '',
        getCompilationInfo: async () => ({ messages: [] }),
      };
      calls.createShaderModule.push({ id, desc, mod });
      return mod;
    },
    createRenderPipeline(desc) {
      const id = nextId++;
      const pipeline = renderSyncImpl
        ? renderSyncImpl(desc, id)
        : { kind: 'GPURenderPipeline', id, async: false, desc };
      calls.createRenderPipeline.push({ id, desc, pipeline });
      return pipeline;
    },
    createComputePipeline(desc) {
      const id = nextId++;
      const pipeline = computeSyncImpl
        ? computeSyncImpl(desc, id)
        : { kind: 'GPUComputePipeline', id, async: false, desc };
      calls.createComputePipeline.push({ id, desc, pipeline });
      return pipeline;
    },
  };

  if (withAsync) {
    device.createRenderPipelineAsync = async (desc) => {
      const id = nextId++;
      calls.createRenderPipelineAsync.push({ id, desc });
      if (renderAsyncImpl) {
        return renderAsyncImpl(desc, id);
      }
      return { kind: 'GPURenderPipeline', id, async: true, desc };
    };
    device.createComputePipelineAsync = async (desc) => {
      const id = nextId++;
      calls.createComputePipelineAsync.push({ id, desc });
      if (computeAsyncImpl) {
        return computeAsyncImpl(desc, id);
      }
      return { kind: 'GPUComputePipeline', id, async: true, desc };
    };
  }

  return device;
}

function makeRenderRecipe(n, overrides = {}) {
  const vsHex = `0x${(0x1000 + n).toString(16).padStart(16, '0')}`;
  const psHex = `0x${(0x2000 + n).toString(16).padStart(16, '0')}`;
  return {
    kind: 'render',
    vsHash: vsHex,
    psHash: psHex,
    vertexEntry: 'vs_main',
    fragmentEntry: 'fs_main',
    targetFormats: ['bgra8unorm'],
    blendStates: [
      {
        color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
        alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        writeMask: 0xf,
      },
    ],
    depthStencil: {
      format: 'depth32float',
      depthWriteEnabled: true,
      depthCompare: 'less-equal',
    },
    primitive: {
      topology: 'triangle-list',
      frontFace: 'ccw',
      cullMode: 'back',
    },
    multisample: { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false },
    vertexBuffers: [
      {
        arrayStride: 24,
        stepMode: 'vertex',
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x4' },
          { shaderLocation: 1, offset: 16, format: 'float32x2' },
        ],
      },
    ],
    layoutKey: 'auto',
    ...overrides,
  };
}

function makeComputeRecipe(n, overrides = {}) {
  const csHex = `0x${(0x3000 + n).toString(16).padStart(16, '0')}`;
  return {
    kind: 'compute',
    csHash: csHex,
    computeEntry: 'cs_main',
    layoutKey: 'auto',
    ...overrides,
  };
}

test('UMD export and classic Web Worker importScripts IIFE isolation with zero global leakage', () => {
  assert.equal(globalThis.PlayGta6PsoPrewarmer, psoPrewarmerMod);
  assert.equal(PSO_MANIFEST_VERSION, 1);
  assert.equal(PSO_MANIFEST_FORMAT, 'playgta6-pso-manifest');
  assert.equal(DEFAULT_MAX_MANIFEST_ENTRIES, 4096);
  assert.equal(DEFAULT_MAX_CONCURRENCY, 4);
  assert.equal(typeof PsoPrewarmer, 'function');

  const scriptPath = path.resolve(
    path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
    '../web/workers/pso_prewarmer.js'
  );
  const source = fs.readFileSync(scriptPath, 'utf8');
  const sandbox = { performance, Date };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(source, sandbox);

  assert.equal(typeof sandbox.PlayGta6PsoPrewarmer, 'object');
  assert.equal(typeof sandbox.PlayGta6PsoPrewarmer.PsoPrewarmer, 'function');
  assert.equal(sandbox.sanitizePsoRecipe, undefined);
  assert.equal(sandbox.fnv1a64UpdateString, undefined);
  assert.equal(sandbox.VALID_COLOR_TARGET_FORMATS, undefined);
});

test('strict sanitization strips unknown fields and rejects WGSL source, game strings, or binary leaks', () => {
  const secretWgsl = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const prewarmer = new PsoPrewarmer();

  // Extra fields (WGSL code, raw bytes, labels, game paths) must be completely stripped
  const recorded = prewarmer.record({
    ...makeRenderRecipe(1),
    code: secretWgsl,
    wgsl: secretWgsl,
    wgslSource: secretWgsl,
    source: 'TOP_SECRET_GAME_ASSET_STRING',
    binaryDump: new Uint8Array([0xde, 0xad, 0xbe, 0xef]),
    label: 'C:\\Games\\Secret\\player.rpf',
    extraGameField: 'should_never_persist',
  });

  assert.ok(recorded);
  assert.deepEqual(Object.keys(recorded).sort(), [...RECIPE_FIELD_ALLOWLIST].sort());
  const serialized = JSON.stringify(prewarmer.exportManifest());
  assert.equal(serialized.includes('@vertex'), false);
  assert.equal(serialized.includes('vec4'), false);
  assert.equal(serialized.includes('TOP_SECRET'), false);
  assert.equal(serialized.includes('player.rpf'), false);
  assert.equal(serialized.includes('should_never_persist'), false);

  // Attempting to smuggle WGSL or arbitrary strings into allowed fields must be rejected
  assert.equal(sanitizePsoRecipe(makeRenderRecipe(2, { vsHash: secretWgsl })), null);
  assert.equal(sanitizePsoRecipe(makeRenderRecipe(2, { psHash: 'C:/secret/shader.wgsl' })), null);
  assert.equal(sanitizePsoRecipe(makeRenderRecipe(2, { vertexEntry: 'fn main() {}' })), null);
  assert.equal(sanitizePsoRecipe(makeRenderRecipe(2, { fragmentEntry: 'bad entry space' })), null);
  assert.equal(sanitizePsoRecipe(makeRenderRecipe(2, { targetFormats: ['not-a-webgpu-format'] })), null);
  assert.equal(sanitizePsoRecipe(makeRenderRecipe(2, { layoutKey: secretWgsl })), null);
  assert.equal(sanitizePsoRecipe(makeRenderRecipe(2, { key: 'bad key with spaces' })), null);
  assert.equal(sanitizePsoRecipe(makeComputeRecipe(2, { csHash: 'not_hex_at_all_secret' })), null);

  // Descriptor extraction must ignore `.code` / `.wgsl` / non-wgpk `.label`
  const modWithWgsl = {
    label: 'wgpk:vertex:0x000000000000cafe',
    code: secretWgsl,
    wgsl: secretWgsl,
    wgslSource: secretWgsl,
  };
  const psWithWgsl = {
    label: 'wgpk:fragment:0x000000000000babe',
    code: '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }',
  };
  const fromDesc = buildSanitizedRecipeFromDescriptor('render', {
    layout: 'auto',
    vertex: { module: modWithWgsl, entryPoint: 'vs_main' },
    fragment: { module: psWithWgsl, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });
  assert.ok(fromDesc);
  assert.equal(fromDesc.vsHash, '0x000000000000cafe');
  assert.equal(fromDesc.psHash, '0x000000000000babe');
  assert.equal(JSON.stringify(fromDesc).includes('@fragment'), false);
  assert.equal(JSON.stringify(fromDesc).includes('@vertex'), false);

  // Opaque module without any hash must NOT be recorded into persistent manifest
  const opaqueMod = { label: 'arbitrary_game_shader_name', code: secretWgsl };
  assert.equal(extractShaderHashFromModule(opaqueMod), null);
  assert.equal(
    buildSanitizedRecipeFromDescriptor('render', {
      layout: 'auto',
      vertex: { module: opaqueMod, entryPoint: 'vs_main' },
    }),
    null
  );
  assert.equal(normalizeShaderHash(0xdeadbeefn), '0x00000000deadbeef');
});

test('deterministic canonical export/import round-trip, corruption resilience, and storageAdapter', async () => {
  const prewarmerA = new PsoPrewarmer();
  const r1 = makeRenderRecipe(10);
  const r2 = makeRenderRecipe(2);
  const c1 = makeComputeRecipe(5);

  // Insert in different orders across two instances -> canonical exports must be byte-identical
  prewarmerA.record(r1);
  prewarmerA.record(c1);
  prewarmerA.record(r2);

  const prewarmerB = new PsoPrewarmer();
  prewarmerB.record(r2);
  prewarmerB.record(r1);
  prewarmerB.record(c1);

  const manifestA = prewarmerA.exportManifest();
  const manifestB = prewarmerB.exportManifest();
  assert.equal(manifestA.version, 1);
  assert.equal(manifestA.format, PSO_MANIFEST_FORMAT);
  assert.equal(manifestA.count, 3);
  assert.equal(JSON.stringify(manifestA), JSON.stringify(manifestB));

  // Round-trip via JSON string into a fresh instance
  const prewarmerC = new PsoPrewarmer();
  const importRes = prewarmerC.importManifest(JSON.stringify(manifestA));
  assert.equal(importRes.ok, true);
  assert.equal(importRes.imported, 3);
  assert.equal(importRes.rejected, 0);
  assert.equal(importRes.manifestSize, 3);
  assert.equal(JSON.stringify(prewarmerC.exportManifest()), JSON.stringify(manifestA));

  // Malformed / corrupt manifests are cleanly rejected without corrupting existing manifest
  assert.equal(prewarmerC.importManifest('{not valid json').ok, false);
  assert.equal(prewarmerC.importManifest(null).ok, false);
  assert.equal(prewarmerC.importManifest([]).ok, false);
  assert.equal(prewarmerC.importManifest({ version: 2, entries: [] }).ok, false);
  assert.equal(prewarmerC.importManifest({ version: 1, format: 'wrong', entries: [] }).ok, false);
  assert.equal(prewarmerC.importManifest({ version: 1, entries: 'not-an-array' }).ok, false);
  assert.equal(
    prewarmerC.importManifest(JSON.parse('{"version":1,"entries":[],"__proto__":{"polluted":true}}')).ok,
    false
  );
  // Existing 3 entries remain intact after rejected imports (even with replace: true!)
  assert.equal(prewarmerC.importManifest({ version: 99, entries: [] }, { replace: true }).ok, false);
  assert.equal(prewarmerC.getManifestSize(), 3);

  // Partially corrupt entries array: valid entries import, bad/WGSL-injected entries are rejected
  const partialRes = prewarmerC.importManifest(
    {
      version: 1,
      format: PSO_MANIFEST_FORMAT,
      entries: [
        makeRenderRecipe(99),
        { kind: 'render', vsHash: '@vertex fn hacked() {}' },
        { kind: 'bogus', csHash: '0x1234' },
        null,
      ],
    },
    { replace: true }
  );
  assert.equal(partialRes.ok, true);
  assert.equal(partialRes.imported, 1);
  assert.equal(partialRes.rejected, 3);
  assert.equal(prewarmerC.getManifestSize(), 1);

  // Pluggable async storageAdapter (OPFS/IndexedDB simulation)
  let persistedJson = null;
  const adapter = {
    async save(manifestObj) {
      persistedJson = JSON.stringify(manifestObj);
    },
    async load() {
      return persistedJson;
    },
  };
  prewarmerA.setStorageAdapter(adapter);
  const saveRes = await prewarmerA.saveToStorage();
  assert.equal(saveRes.ok, true);
  assert.equal(saveRes.saved, true);
  assert.equal(saveRes.count, 3);

  const restored = new PsoPrewarmer({ storageAdapter: adapter });
  const loadRes = await restored.loadFromStorage();
  assert.equal(loadRes.ok, true);
  assert.equal(loadRes.loaded, true);
  assert.equal(loadRes.imported, 3);
  assert.equal(JSON.stringify(restored.exportManifest()), JSON.stringify(manifestA));

  // Storage adapter error resilience
  const brokenAdapter = {
    async load() {
      throw new Error('OPFS read failed');
    },
    async save() {
      throw new Error('OPFS quota exceeded');
    },
  };
  restored.setStorageAdapter(brokenAdapter);
  assert.equal((await restored.loadFromStorage()).ok, false);
  assert.equal((await restored.saveToStorage()).ok, false);
});

test('manifest capacity enforces LRU + frequency prioritized eviction', () => {
  const prewarmer = new PsoPrewarmer({ maxEntries: 3 });
  const r1 = prewarmer.record(makeRenderRecipe(1));
  const r2 = prewarmer.record(makeRenderRecipe(2));
  const r3 = prewarmer.record(makeRenderRecipe(3));

  // Bump frequency of r1 so it outranks r2 and r3
  prewarmer.record(makeRenderRecipe(1));
  prewarmer.record(makeRenderRecipe(1));

  // Touch r2 so r3 is oldest among useCount=1? Wait: r2 now has useCount=2, r3 has useCount=1
  prewarmer.record(makeRenderRecipe(2));

  // Adding r4 must evict r3 (lowest frequency: useCount=1)
  const r4 = prewarmer.record(makeRenderRecipe(4));
  assert.equal(prewarmer.getManifestSize(), 3);
  assert.equal(prewarmer.hasRecipe(r1.key), true);
  assert.equal(prewarmer.hasRecipe(r2.key), true);
  assert.equal(prewarmer.hasRecipe(r3.key), false);
  assert.equal(prewarmer.hasRecipe(r4.key), true);

  // Adding r5 must evict r4 (useCount=1, lowest frequency)
  const r5 = prewarmer.record(makeRenderRecipe(5));
  assert.equal(prewarmer.getManifestSize(), 3);
  assert.equal(prewarmer.hasRecipe(r4.key), false);
  assert.equal(prewarmer.hasRecipe(r5.key), true);
  assert.equal(prewarmer.getStats().evictions, 2);
});

test('bounded concurrency, duplicate key coalescing, skip-cached, sync fallback, and error isolation', async () => {
  let active = 0;
  let peakActive = 0;
  const deferreds = [];

  const device = createMockDevice({
    renderAsyncImpl: (desc, id) => {
      active += 1;
      if (active > peakActive) peakActive = active;
      if (desc && desc.shouldFail) {
        active -= 1;
        return Promise.reject(new Error('simulated Tint validation failure'));
      }
      const d = createDeferred();
      deferreds.push({ d, id, desc });
      return d.promise.then((res) => {
        active -= 1;
        return res;
      });
    },
    computeAsyncImpl: (desc, id) => {
      active += 1;
      if (active > peakActive) peakActive = active;
      const d = createDeferred();
      deferreds.push({ d, id, desc });
      return d.promise.then((res) => {
        active -= 1;
        return res;
      });
    },
  });

  const prewarmer = new PsoPrewarmer({ device, maxConcurrency: 2 });
  const r1 = sanitizePsoRecipe(makeRenderRecipe(1));
  const r2 = sanitizePsoRecipe(makeRenderRecipe(2));
  const rBad = sanitizePsoRecipe(makeRenderRecipe(3));
  const c1 = sanitizePsoRecipe(makeComputeRecipe(4));
  const r5 = sanitizePsoRecipe(makeRenderRecipe(5));

  // Batch includes duplicate r1, a failing rBad, render & compute recipes
  const batch = [r1, r1, r2, rBad, c1, r5];
  const resolver = (recipe) => {
    if (recipe.key === rBad.key) {
      return { layout: 'auto', shouldFail: true, vertex: { module: {}, entryPoint: 'vs_main' } };
    }
    if (recipe.kind === 'compute') {
      return { layout: 'auto', compute: { module: { hashHex: recipe.csHash }, entryPoint: recipe.computeEntry } };
    }
    return {
      layout: 'auto',
      vertex: { module: { hashHex: recipe.vsHash }, entryPoint: recipe.vertexEntry },
      fragment: {
        module: { hashHex: recipe.psHash },
        entryPoint: recipe.fragmentEntry,
        targets: recipe.targetFormats.map((format) => ({ format })),
      },
    };
  };

  const prewarmPromise = prewarmer.prewarm(batch, resolver, { maxConcurrency: 2 });

  // Drain deferreds step by step while verifying concurrency never exceeds 2
  while (deferreds.length < 4) {
    await new Promise((r) => setTimeout(r, 1));
    assert.ok(active <= 2, `active concurrency ${active} exceeded maxConcurrency 2`);
    assert.ok(prewarmer.getStats().inFlight <= 2);
    if (deferreds.length > 0) {
      const item = deferreds.shift();
      item.d.resolve({ kind: 'Pipeline', id: item.id });
    }
    // Check if prewarm already finished
    if (device.calls.createRenderPipelineAsync.length + device.calls.createComputePipelineAsync.length >= 5) {
      break;
    }
  }
  while (deferreds.length > 0) {
    const item = deferreds.shift();
    item.d.resolve({ kind: 'Pipeline', id: item.id });
  }

  const summary = await prewarmPromise;
  assert.equal(summary.ok, true);
  assert.equal(peakActive, 2, 'should saturate up to maxConcurrency=2 and never exceed it');
  assert.equal(summary.succeeded, 4);
  assert.equal(summary.deduped, 1);
  assert.equal(summary.failed, 1);
  assert.equal(summary.cancelledCount, 0);
  // Duplicate r1 only compiled once!
  assert.equal(device.calls.createRenderPipelineAsync.length, 4); // r1, r2, rBad, r5
  assert.equal(device.calls.createComputePipelineAsync.length, 1); // c1

  // Re-running the same batch skips all 4 already-cached pipelines
  const secondRun = await prewarmer.prewarm([r1, r2, c1, r5], resolver);
  assert.equal(secondRun.skippedCached, 4);
  assert.equal(secondRun.succeeded, 0);
  assert.equal(device.calls.createRenderPipelineAsync.length, 4);
  assert.equal(device.calls.createComputePipelineAsync.length, 1);

  const stats = prewarmer.getStats();
  assert.equal(stats.prewarmAttempted, 10);
  assert.equal(stats.prewarmSucceeded, 4);
  assert.equal(stats.prewarmSkippedCached, 4);
  assert.equal(stats.prewarmFailed, 1);
  assert.equal(stats.prewarmDeduped, 1);
  assert.equal(stats.inFlight, 0);

  // Sync fallback when createRenderPipelineAsync / createComputePipelineAsync are absent
  const syncOnlyDevice = createMockDevice({ withAsync: false });
  const syncPrewarmer = new PsoPrewarmer({ device: syncOnlyDevice });
  const syncRes = await syncPrewarmer.prewarm([r1, c1], resolver);
  assert.equal(syncRes.ok, true);
  assert.equal(syncRes.succeeded, 2);
  assert.equal(syncOnlyDevice.calls.createRenderPipeline.length, 1);
  assert.equal(syncOnlyDevice.calls.createComputePipeline.length, 1);
});

test('device-lost / cancelAll mid-flight discards late-resolving epoch N promises and never poisons epoch N+1 cache', async () => {
  const epoch0ResolveDeferred = createDeferred();
  const epoch0RejectDeferred = createDeferred();
  let epoch0Calls = 0;

  const oldDevice = createMockDevice({
    renderAsyncImpl: () => {
      epoch0Calls += 1;
      return epoch0Calls === 1 ? epoch0ResolveDeferred.promise : epoch0RejectDeferred.promise;
    },
  });
  const newDevice = createMockDevice();

  const prewarmer = new PsoPrewarmer({ device: oldDevice, maxConcurrency: 2 });
  const r1 = sanitizePsoRecipe(makeRenderRecipe(1));
  const r2 = sanitizePsoRecipe(makeRenderRecipe(2));
  const r3 = sanitizePsoRecipe(makeRenderRecipe(3));

  const resolver = (recipe) => ({
    layout: 'auto',
    vertex: { module: { hashHex: recipe.vsHash }, entryPoint: recipe.vertexEntry },
    fragment: {
      module: { hashHex: recipe.psHash },
      entryPoint: recipe.fragmentEntry,
      targets: [{ format: 'bgra8unorm' }],
    },
  });

  // Start epoch 0 prewarm: r1 and r2 enter compile (in-flight), r3 waits in concurrency queue
  const epoch0Run = prewarmer.prewarm([r1, r2, r3], resolver);
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(prewarmer.getStats().inFlight, 2);
  assert.equal(prewarmer.getStats().epoch, 0);
  assert.equal(epoch0Calls, 2);

  // Simulate WebGPU device loss mid-flight and rebind to newDevice
  const newEpoch = prewarmer.onDeviceLost();
  assert.equal(newEpoch, 1);
  assert.equal(prewarmer.getStats().epoch, 1);
  assert.equal(prewarmer.getStats().inFlight, 0);

  // Epoch 0 prewarm resolves cleanly without hanging on lost device
  const epoch0Summary = await epoch0Run;
  assert.equal(epoch0Summary.cancelled, true);
  assert.equal(epoch0Summary.succeeded, 0);
  assert.equal(epoch0Summary.cancelledCount, 3);
  assert.equal(prewarmer.hasCompiled(r1.key), false);
  assert.equal(prewarmer.hasCompiled(r2.key), false);
  assert.equal(prewarmer.hasCompiled(r3.key), false);

  // Now rebind to newDevice (without bumping epoch again) and compile r1 on epoch 1
  prewarmer.setDevice(newDevice, { cancel: false });
  const epoch1Summary = await prewarmer.prewarm([r1], resolver);
  assert.equal(epoch1Summary.succeeded, 1);
  const newPipeline = prewarmer.getCompiledPipeline(r1.key);
  assert.ok(newPipeline);
  assert.equal(newDevice.calls.createRenderPipelineAsync.length, 1);

  // Now late-settle BOTH orphaned epoch 0 promises (one resolves stale pipeline, one rejects!)
  const staleOldPipeline = { kind: 'STALE_EPOCH0_PIPELINE' };
  epoch0ResolveDeferred.resolve(staleOldPipeline);
  epoch0RejectDeferred.reject(new Error('late device lost rejection'));
  await new Promise((r) => setTimeout(r, 10));

  // Epoch 1 cache MUST STILL hold newPipeline (NEVER poisoned by staleOldPipeline!)
  assert.equal(prewarmer.getCompiledPipeline(r1.key), newPipeline);
  assert.notEqual(prewarmer.getCompiledPipeline(r1.key), staleOldPipeline);
  assert.equal(prewarmer.hasCompiled(r2.key), false);
  assert.equal(prewarmer.hasCompiled(r3.key), false);
  assert.ok(prewarmer.getStats().prewarmCancelled >= 3);
});

test('classic Web Worker importScripts auto-wires PsoPrewarmer into WebGpuPipelineCache', async () => {
  const workersDir = path.resolve(
    path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
    '../web/workers'
  );
  const loadedScripts = [];
  const sandbox = { performance, Date, TextEncoder };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  sandbox.importScripts = (...urls) => {
    for (const u of urls) {
      loadedScripts.push(u);
      const src = fs.readFileSync(path.join(workersDir, path.basename(u)), 'utf8');
      vm.runInContext(src, sandbox);
    }
  };
  vm.createContext(sandbox);

  // Load only pipeline_cache.js; constructor should auto-load ./pso_prewarmer.js via importScripts
  sandbox.importScripts('./pipeline_cache.js');
  const dev = createMockDevice();
  const cache = new sandbox.PlayGta6PipelineCache.WebGpuPipelineCache({ device: dev });
  assert.ok(loadedScripts.includes('./pso_prewarmer.js'));
  assert.ok(cache.getPsoPrewarmer());

  const vs = dev.createShaderModule({ label: 'wgpk:vertex:0x0000000000007777', code: 'vs' });
  const fsMod = dev.createShaderModule({ label: 'wgpk:fragment:0x0000000000008888', code: 'fs' });
  cache.getOrCreateRenderPipeline({
    layout: 'auto',
    vertex: { module: vs, entryPoint: 'vs_main' },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });
  const manifest = cache.exportPsoManifest();
  assert.equal(manifest.version, 1);
  assert.equal(manifest.count, 1);
  assert.equal(manifest.entries[0].vsHash, '0x0000000000007777');
  assert.equal(manifest.entries[0].psHash, '0x0000000000008888');
});

test('integration with WebGpuPipelineCache: auto-record, export/import, prewarmFromManifest, and device-lost isolation', async () => {
  const device1 = createMockDevice();
  const cache1 = new WebGpuPipelineCache({ device: device1 });

  const vsMod = device1.createShaderModule({
    label: 'wgpk:vertex:0x000000000000a001',
    code: '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }',
  });
  const psMod = device1.createShaderModule({
    label: 'wgpk:fragment:0x000000000000b002',
    code: '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }',
  });
  const csMod = device1.createShaderModule({
    label: 'custom_compute_label',
    code: '@compute @workgroup_size(1) fn cs_main() {}',
  });
  registerShaderModuleId(csMod, 0x000000000000c003n);

  const renderDesc = {
    layout: 'auto',
    vertex: {
      module: vsMod,
      entryPoint: 'vs_main',
      buffers: [
        {
          arrayStride: 24,
          stepMode: 'vertex',
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 1, offset: 16, format: 'float32x2' },
          ],
        },
      ],
    },
    fragment: {
      module: psMod,
      entryPoint: 'fs_main',
      targets: [{ format: 'bgra8unorm' }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'back' },
  };
  const computeDesc = {
    layout: 'auto',
    compute: { module: csMod, entryPoint: 'cs_main' },
  };

  // Compiling render & compute pipelines automatically records sanitized recipes
  const rp1 = cache1.getOrCreateRenderPipeline(renderDesc);
  const cp1 = await cache1.getOrCreateComputePipelineAsync(computeDesc);
  assert.ok(rp1);
  assert.ok(cp1);

  const exported = cache1.exportPsoManifest();
  assert.equal(exported.version, 1);
  assert.equal(exported.count, 2);
  const exportedJson = JSON.stringify(exported);
  assert.equal(exportedJson.includes('@vertex'), false);
  assert.equal(exportedJson.includes('@fragment'), false);
  assert.equal(exportedJson.includes('@compute'), false);
  assert.equal(exportedJson.includes('custom_compute_label'), false);

  const renderRecipe = exported.entries.find((e) => e.kind === 'render');
  const computeRecipe = exported.entries.find((e) => e.kind === 'compute');
  assert.equal(renderRecipe.vsHash, '0x000000000000a001');
  assert.equal(renderRecipe.psHash, '0x000000000000b002');
  assert.equal(computeRecipe.csHash, '0x000000000000c003');

  // Cold-boot session 2: import manifest and prewarm on a brand-new WebGpuPipelineCache
  const device2 = createMockDevice();
  const cache2 = new WebGpuPipelineCache({ device: device2 });
  const imported = cache2.importPsoManifest(exportedJson);
  assert.equal(imported.ok, true);
  assert.equal(imported.imported, 2);

  const vsMod2 = device2.createShaderModule({ label: 'wgpk:vertex:0x000000000000a001', code: 'vs' });
  const psMod2 = device2.createShaderModule({ label: 'wgpk:fragment:0x000000000000b002', code: 'ps' });
  const csMod2 = device2.createShaderModule({ label: 'cs2', code: 'cs' });
  registerShaderModuleId(csMod2, 0x000000000000c003n);

  const shaderTable = new Map([
    ['0x000000000000a001', vsMod2],
    ['0x000000000000b002', psMod2],
    ['0x000000000000c003', csMod2],
  ]);

  const resolver2 = (recipe) => {
    if (recipe.kind === 'compute') {
      return {
        layout: recipe.layoutKey || 'auto',
        compute: { module: shaderTable.get(recipe.csHash), entryPoint: recipe.computeEntry },
      };
    }
    return {
      layout: recipe.layoutKey || 'auto',
      vertex: {
        module: shaderTable.get(recipe.vsHash),
        entryPoint: recipe.vertexEntry,
        buffers: recipe.vertexBuffers,
      },
      fragment: {
        module: shaderTable.get(recipe.psHash),
        entryPoint: recipe.fragmentEntry,
        targets: recipe.targetFormats.map((format) => ({ format })),
      },
      primitive: recipe.primitive || undefined,
    };
  };

  const prewarmRes = await cache2.prewarmFromManifest(null, resolver2, { maxConcurrency: 2 });
  assert.equal(prewarmRes.ok, true);
  assert.equal(prewarmRes.succeeded, 2);
  assert.equal(device2.calls.createRenderPipelineAsync.length, 1);
  assert.equal(device2.calls.createComputePipelineAsync.length, 1);

  // Subsequent draw/dispatch hits the prewarmed cache with ZERO additional GPU compiles!
  const hitRender = cache2.getOrCreateRenderPipeline(
    resolver2(renderRecipe),
    renderRecipe.key
  );
  const hitCompute = cache2.getOrCreateComputePipeline(
    resolver2(computeRecipe),
    computeRecipe.key
  );
  assert.ok(hitRender);
  assert.ok(hitCompute);
  assert.equal(device2.calls.createRenderPipeline.length, 0);
  assert.equal(device2.calls.createComputePipeline.length, 0);

  // Second prewarmFromManifest skips both as already cached
  const repeatRes = await cache2.prewarmFromManifest(exported, resolver2);
  assert.equal(repeatRes.skippedCached, 2);
  assert.equal(repeatRes.succeeded, 0);

  // Device loss / clear / destroy / setDevice cancels in-flight prewarm and prevents cache poisoning
  const stuckDeferred = createDeferred();
  const losingDevice = createMockDevice({
    renderAsyncImpl: () => stuckDeferred.promise,
  });
  const freshDevice = createMockDevice();
  const cache3 = new WebGpuPipelineCache({ device: losingDevice });
  const epochBefore = cache3.getPrewarmStats().epoch;

  const inflightPrewarm = cache3.prewarmFromManifest([renderRecipe], resolver2);
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(cache3.getPrewarmStats().inFlight, 1);

  cache3.onDeviceLost();
  assert.equal(cache3.getPrewarmStats().epoch, epochBefore + 1);
  assert.equal(cache3.getPrewarmStats().inFlight, 0);

  const cancelledSummary = await inflightPrewarm;
  assert.equal(cancelledSummary.cancelled, true);

  cache3.setDevice(freshDevice);
  assert.equal(cache3.getPrewarmStats().epoch, epochBefore + 2);

  // Resolving stale promise from lost device MUST NOT populate cache3 on freshDevice
  stuckDeferred.resolve({ kind: 'STALE_LOST_DEVICE_PIPELINE' });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(cache3.getStats().renderCount, 0);

  // clear() and destroy() also bump prewarmer epoch cleanly
  const ep = cache3.getPrewarmStats().epoch;
  cache3.clear();
  assert.equal(cache3.getPrewarmStats().epoch, ep + 1);
  cache3.destroy();
  assert.equal(cache3.getPrewarmStats().epoch, ep + 2);
});
