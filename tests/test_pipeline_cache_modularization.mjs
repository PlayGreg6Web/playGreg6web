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
const workersDir = path.join(repoRoot, 'web/workers');
const require = createRequire(import.meta.url);

const keyCodec = require('../web/workers/pipeline_key_codec.js');
const wgslCompat = require('../web/workers/pipeline_wgsl_compat.js');
const pipelineCache = require('../web/workers/pipeline_cache.js');

const KEY_CODEC_PATH = path.join(workersDir, 'pipeline_key_codec.js');
const WGSL_COMPAT_PATH = path.join(workersDir, 'pipeline_wgsl_compat.js');
const PIPELINE_CACHE_PATH = path.join(workersDir, 'pipeline_cache.js');

function createClassicWorkerVm(extraGlobals = {}) {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    performance,
    Date,
    Float64Array,
    Uint32Array,
    Uint8Array,
    Int32Array,
    ArrayBuffer,
    TextEncoder,
    TextDecoder,
    BigInt,
    Map,
    Set,
    WeakMap,
    Promise,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    RegExp,
    ...extraGlobals,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  return sandbox;
}

function runScriptInVm(sandbox, filePath) {
  const src = fs.readFileSync(filePath, 'utf8');
  vm.runInContext(src, sandbox, { filename: filePath });
}

test('UMD dual loading: pipeline_key_codec.js and pipeline_wgsl_compat.js load standalone in Node and classic Worker VMs with zero global leakage', () => {
  assert.strictEqual(globalThis.PlayGta6PipelineKeyCodec, keyCodec);
  assert.strictEqual(globalThis.PlayGta6PipelineWgslCompat, wgslCompat);
  assert.strictEqual(globalThis.PlayGta6PipelineCache, pipelineCache);

  // 1. Standalone classic Worker VM for pipeline_key_codec.js (no require, no importScripts)
  const keyVm = createClassicWorkerVm();
  runScriptInVm(keyVm, KEY_CODEC_PATH);
  assert.ok(keyVm.PlayGta6PipelineKeyCodec, 'expected globalThis.PlayGta6PipelineKeyCodec');
  assert.equal(typeof keyVm.PlayGta6PipelineKeyCodec.buildFastPipelineKey, 'function');
  assert.equal(typeof keyVm.PlayGta6PipelineKeyCodec.hashDescriptorKey, 'function');
  assert.equal(typeof keyVm.PlayGta6PipelineKeyCodec.normalizeRenderPipelineDescriptor, 'function');
  assert.equal(typeof keyVm.PlayGta6PipelineKeyCodec.normalizeComputePipelineDescriptor, 'function');
  // Zero leaked internal identifiers
  assert.equal(keyVm.SHADER_STAGE_BITS, undefined);
  assert.equal(keyVm.buildFastPipelineKey, undefined);
  assert.equal(keyVm.fnv1a64Hex, undefined);
  assert.equal(keyVm.normalizeRenderPipelineDescriptor, undefined);
  // Double-load safety (zero top-level const/let/class collisions)
  assert.doesNotThrow(() => runScriptInVm(keyVm, KEY_CODEC_PATH));

  // 2. Standalone classic Worker VM for pipeline_wgsl_compat.js (no require, no importScripts, no keyCodec)
  const compatVm = createClassicWorkerVm();
  runScriptInVm(compatVm, WGSL_COMPAT_PATH);
  assert.ok(compatVm.PlayGta6PipelineWgslCompat, 'expected globalThis.PlayGta6PipelineWgslCompat');
  assert.equal(typeof compatVm.PlayGta6PipelineWgslCompat.createRenderPipelineWithRetrySync, 'function');
  assert.equal(typeof compatVm.PlayGta6PipelineWgslCompat.createRenderPipelineWithRetryAsync, 'function');
  assert.equal(typeof compatVm.PlayGta6PipelineWgslCompat.patchInterstageWgsl, 'function');
  assert.equal(typeof compatVm.PlayGta6PipelineWgslCompat.sanitizePipelineErrorMessage, 'function');
  assert.equal(typeof compatVm.PlayGta6PipelineWgslCompat.formatPipelineErrorRecord, 'function');
  // Zero leaked internal identifiers
  assert.equal(compatVm.PIPELINE_FAILURE_REASON, undefined);
  assert.equal(compatVm.patchInterstageWgsl, undefined);
  assert.equal(compatVm.sanitizePipelineErrorMessage, undefined);
  // Double-load safety
  assert.doesNotThrow(() => runScriptInVm(compatVm, WGSL_COMPAT_PATH));

  // Standalone WGSL summary hash matches keyCodec.fnv1a64Hex bit-for-bit even without keyCodec loaded
  const sampleWgsl = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const standaloneSummary = compatVm.PlayGta6PipelineWgslCompat.extractShaderInterstageSummary(
    sampleWgsl,
    'vertex'
  );
  assert.equal(standaloneSummary.wgslHash, keyCodec.fnv1a64Hex(sampleWgsl));

  // 3. Combined classic Worker VM loading pipeline_cache.js via real importScripts
  const imported = [];
  const combinedVm = createClassicWorkerVm();
  combinedVm.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const resolved = path.resolve(workersDir, rel);
      runScriptInVm(combinedVm, resolved);
    }
  };
  runScriptInVm(combinedVm, PIPELINE_CACHE_PATH);

  assert.ok(imported.includes('./pipeline_key_codec.js'), 'pipeline_cache.js must auto-load ./pipeline_key_codec.js');
  assert.ok(imported.includes('./pipeline_wgsl_compat.js'), 'pipeline_cache.js must auto-load ./pipeline_wgsl_compat.js');
  assert.ok(combinedVm.PlayGta6PipelineKeyCodec);
  assert.ok(combinedVm.PlayGta6PipelineWgslCompat);
  assert.ok(combinedVm.PlayGta6PipelineCache);

  // Strict function identity inside classic Worker VM
  assert.strictEqual(
    combinedVm.PlayGta6PipelineCache.buildFastPipelineKey,
    combinedVm.PlayGta6PipelineKeyCodec.buildFastPipelineKey
  );
  assert.strictEqual(
    combinedVm.PlayGta6PipelineCache.hashDescriptorKey,
    combinedVm.PlayGta6PipelineKeyCodec.hashDescriptorKey
  );
  assert.strictEqual(
    combinedVm.PlayGta6PipelineCache.normalizeRenderPipelineDescriptor,
    combinedVm.PlayGta6PipelineKeyCodec.normalizeRenderPipelineDescriptor
  );
  assert.strictEqual(
    combinedVm.PlayGta6PipelineCache.patchInterstageWgsl,
    combinedVm.PlayGta6PipelineWgslCompat.patchInterstageWgsl
  );
  assert.strictEqual(
    combinedVm.PlayGta6PipelineCache.sanitizePipelineErrorMessage,
    combinedVm.PlayGta6PipelineWgslCompat.sanitizePipelineErrorMessage
  );
  assert.strictEqual(
    combinedVm.PlayGta6PipelineCache.classifyQuarantineReason,
    combinedVm.PlayGta6PipelineWgslCompat.classifyQuarantineReason
  );
});

test('Exact Node CommonJS export identity and parity between pipeline_cache.js and extracted modules', () => {
  const keyCodecSharedExports = [
    'DEFAULT_MAX_VERTEX_BUFFERS',
    'DEFAULT_MAX_VERTEX_ATTRIBUTES',
    'DEFAULT_MAX_VERTEX_BUFFER_STRIDE',
    'FRAME1_VERTEX_STRIDE_24B',
    'FRAME1_CBV_MIN_BINDING_SIZE',
    'SHADER_STAGE_BITS',
    'VERTEX_FORMAT_BYTE_SIZES',
    'FRAME1_VERTEX_LAYOUT_24B',
    'FALLBACK_BIND_GROUP_ENTRIES',
    'DEFAULT_SAMPLER_DESCRIPTORS',
    'fnv1a64Hex',
    'buildFastPipelineKey',
    'computeFastDescriptorHash',
    'hashDescriptorKey',
    'normalizeVisibility',
    'normalizeFallbackProfile',
    'normalizeDefaultSamplerKind',
    'buildDefaultSamplerDescriptor',
    'isSrgbColorFormat',
    'getVertexFormatByteSize',
    'buildVertexBufferLayoutForStride',
    'normalizeVertexBufferLayouts',
    'buildFallbackBindGroupLayoutDescriptor',
    'normalizeRenderPipelineDescriptor',
  ];

  for (const name of keyCodecSharedExports) {
    assert.strictEqual(
      pipelineCache[name],
      keyCodec[name],
      `pipelineCache.${name} must be strictly identical to pipeline_key_codec.${name}`
    );
  }

  const wgslCompatSharedExports = [
    'PIPELINE_FAILURE_REASON',
    'DEFAULT_MAX_RETAINED_WGSL_SOURCE_BYTES',
    'MAX_PIPELINE_ERROR_MESSAGE_LENGTH',
    'registerShaderModuleSource',
    'getRegisteredShaderModuleSource',
    'releaseShaderModuleSource',
    'getRegisteredShaderModuleSummary',
    'registerShaderModuleReflection',
    'getRegisteredShaderModuleReflection',
    'parseInterstageInterface',
    'computeInterstageLocationRemaps',
    'remapPsInputLocationsWgsl',
    'analyzeInterstageCompatibility',
    'patchInterstageWgsl',
    'sanitizePipelineErrorMessage',
    'classifyQuarantineReason',
  ];

  for (const name of wgslCompatSharedExports) {
    assert.strictEqual(
      pipelineCache[name],
      wgslCompat[name],
      `pipelineCache.${name} must be strictly identical to pipeline_wgsl_compat.${name}`
    );
  }
});

test('pipeline_key_codec: deterministic zero-JSON.stringify key canonicalization, W281 snapshots, and descriptor normalization', () => {
  const origStringify = JSON.stringify;
  JSON.stringify = () => {
    throw new Error('JSON.stringify must not be called on pipeline_key_codec hot paths');
  };

  try {
    const vs = { label: 'wgpk:vertex:0x0000000000001234' };
    const fsMod = { label: 'wgpk:fragment:0x0000000000005678' };
    const cs = { label: 'wgpk:compute:0x0000000000009abc' };

    const renderA = {
      layout: 'auto',
      vertex: {
        module: vs,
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
        module: fsMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'bgra8unorm-srgb', writeMask: 0xf }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
    };

    const renderB = {
      primitive: { frontFace: 'ccw', cullMode: 'back', topology: 'triangle-list' },
      fragment: {
        targets: [{ writeMask: 0xf, format: 'bgra8unorm-srgb' }],
        entryPoint: 'fs_main',
        module: fsMod,
      },
      vertex: {
        buffers: [
          {
            attributes: [
              { format: 'float32x4', offset: 0, shaderLocation: 0 },
              { format: 'float32x2', offset: 16, shaderLocation: 1 },
            ],
            stepMode: 'vertex',
            arrayStride: 24,
          },
        ],
        entryPoint: 'vs_main',
        module: vs,
      },
      layout: 'auto',
    };

    const keyA = keyCodec.buildFastPipelineKey(renderA);
    const keyB = keyCodec.buildFastPipelineKey(renderB);
    assert.equal(keyA, keyB);
    assert.equal(keyCodec.hashDescriptorKey(renderA), keyCodec.hashDescriptorKey(renderB));
    assert.match(keyCodec.hashDescriptorKey(renderA), /^0x[0-9a-f]{16}$/);

    // W281 53-bit int hash + structural snapshot match & mutation detection
    const hA = keyCodec.computeFastDescriptorHash(renderA);
    const hB = keyCodec.computeFastDescriptorHash(renderB);
    assert.equal(typeof hA, 'number');
    assert.equal(hA, hB);
    const snap = keyCodec.captureRenderSnapshot(renderA);
    assert.equal(keyCodec.matchesRenderSnapshot(renderB, snap), true);
    renderB.primitive.cullMode = 'front';
    assert.equal(keyCodec.matchesRenderSnapshot(renderB, snap), false);
    assert.notEqual(keyCodec.computeFastDescriptorHash(renderB), hA);

    // Compute normalization (missing layout -> 'auto') without mutating input
    const rawCompute = { compute: { module: cs, entryPoint: 'cs_main' } };
    const normCompute = keyCodec.normalizeComputePipelineDescriptor(rawCompute);
    assert.equal(normCompute.normalized, true);
    assert.equal(normCompute.layoutNormalized, true);
    assert.equal(normCompute.descriptor.layout, 'auto');
    assert.equal(rawCompute.layout, undefined);

    // Render normalization: strips stripIndexFormat on triangle-list and clamps non-blendable format
    const rawRender = {
      vertex: { module: vs, entryPoint: 'vs_main' },
      fragment: {
        module: fsMod,
        entryPoint: 'fs_main',
        targets: [
          {
            format: 'rgba32uint',
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list', stripIndexFormat: 'uint16' },
    };
    const normRender = keyCodec.normalizeRenderPipelineDescriptor(rawRender);
    assert.equal(normRender.normalized, true);
    assert.equal(normRender.descriptor.layout, 'auto');
    assert.equal(normRender.descriptor.primitive.stripIndexFormat, undefined);
    assert.equal(normRender.descriptor.fragment.targets[0].blend, undefined);
    // Original descriptor untouched
    assert.equal(rawRender.primitive.stripIndexFormat, 'uint16');
    assert.ok(rawRender.fragment.targets[0].blend);
  } finally {
    JSON.stringify = origStringify;
  }
});

test('pipeline_wgsl_compat: sync & async validation-error auto-layout retry helpers and diagnostic formatting', async () => {
  const customLayout = { kind: 'GPUPipelineLayout', id: 1 };
  const desc = {
    layout: customLayout,
    vertex: { module: { label: 'fallback:textured_quad_24b:vs' }, entryPoint: 'vs_main' },
    fragment: { module: { label: 'fallback:textured_quad_24b:fs' }, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  };

  assert.equal(wgslCompat.canRetryRenderWithAutoLayout(desc, { fallbackProfile: 'textured_quad_24b' }, null), true);
  assert.equal(wgslCompat.canRetryRenderWithAutoLayout({ ...desc, layout: 'auto' }, { fallbackProfile: 'textured_quad_24b' }, null), false);
  assert.equal(wgslCompat.canRetryRenderWithAutoLayout(desc, { fallbackProfile: null }, { retryWithAutoLayout: true }), true);
  assert.equal(wgslCompat.canRetryRenderWithAutoLayout(desc, { fallbackProfile: null }, null), false);

  const retryDesc = wgslCompat.buildAutoLayoutRetryDescriptor(desc);
  assert.equal(retryDesc.layout, 'auto');
  assert.equal(desc.layout, customLayout);

  // Sync retry: primary throws layout mismatch, auto-layout retry succeeds
  const seenSyncLayouts = [];
  const syncDevice = {
    createRenderPipeline(d) {
      seenSyncLayouts.push(d.layout);
      if (d.layout !== 'auto') {
        throw new Error('Tint validation error: bind group layout mismatch at C:\\Users\\dev\\shader.wgsl');
      }
      return { kind: 'GPURenderPipeline', layout: d.layout };
    },
  };
  const syncRes = wgslCompat.createRenderPipelineWithRetrySync(syncDevice, desc, { canRetryAutoLayout: true });
  assert.ok(syncRes.pipeline);
  assert.equal(syncRes.recovered, true);
  assert.equal(syncRes.quarantineError, null);
  assert.equal(syncRes.throwError, null);
  assert.deepEqual(seenSyncLayouts, [customLayout, 'auto']);
  assert.equal(syncRes.recordedErrors.length, 1);
  assert.equal(syncRes.recordedErrors[0].recovered, true);

  // Diagnostic formatting sanitizes host paths and classifies reason/type
  const formatted = wgslCompat.formatPipelineErrorRecord(
    7,
    'render',
    syncRes.recordedErrors[0].err,
    { key: '0x000000000000abcd', fallbackProfile: 'textured_quad_24b', recovered: true },
    123.5
  );
  assert.equal(formatted.seq, 7);
  assert.equal(formatted.kind, 'render');
  assert.equal(formatted.recovered, true);
  assert.equal(formatted.fallbackProfile, 'textured_quad_24b');
  assert.equal(formatted.timestampMs, 123.5);
  assert.ok(!formatted.message.includes('C:\\Users'), 'host path must be stripped');
  assert.ok(formatted.message.includes('<path>'));
  assert.equal(
    wgslCompat.classifyQuarantineReason(syncRes.recordedErrors[0].err),
    wgslCompat.PIPELINE_FAILURE_REASON.LAYOUT_MISMATCH
  );

  // Sync retry: both primary and retry fail -> records both errors and sets quarantineError + throwError
  const failingSyncDevice = {
    createRenderPipeline(d) {
      throw new Error(d.layout === 'auto' ? 'retry Tint error' : 'primary layout error');
    },
  };
  const syncFail = wgslCompat.createRenderPipelineWithRetrySync(failingSyncDevice, desc, { canRetryAutoLayout: true });
  assert.equal(syncFail.pipeline, null);
  assert.equal(syncFail.recovered, false);
  assert.equal(syncFail.recordedErrors.length, 2);
  assert.equal(syncFail.quarantineError.message, 'retry Tint error');
  assert.equal(syncFail.throwError.message, 'retry Tint error');

  // Async retry: primary rejects, auto-layout retry resolves
  const seenAsyncLayouts = [];
  const asyncDevice = {
    async createRenderPipelineAsync(d) {
      seenAsyncLayouts.push(d.layout);
      if (d.layout !== 'auto') {
        throw new Error('Dawn pipeline layout mismatch');
      }
      return { kind: 'GPURenderPipeline', async: true, layout: d.layout };
    },
  };
  const asyncRes = await wgslCompat.createRenderPipelineWithRetryAsync(asyncDevice, desc, { canRetryAutoLayout: true });
  assert.ok(asyncRes.pipeline);
  assert.equal(asyncRes.recovered, true);
  assert.equal(asyncRes.quarantineError, null);
  assert.equal(asyncRes.throwError, null);
  assert.deepEqual(seenAsyncLayouts, [customLayout, 'auto']);
  assert.equal(asyncRes.recordedErrors.length, 1);
  assert.equal(asyncRes.recordedErrors[0].recovered, true);

  // Async retry: empty pipeline return -> quarantined with empty error
  const emptyAsyncDevice = {
    async createRenderPipelineAsync() {
      return null;
    },
  };
  const emptyRes = await wgslCompat.createRenderPipelineWithRetryAsync(emptyAsyncDevice, desc, { canRetryAutoLayout: true });
  assert.equal(emptyRes.pipeline, null);
  assert.equal(emptyRes.recovered, false);
  assert.ok(emptyRes.quarantineError instanceof Error);
  assert.equal(emptyRes.throwError, null);
  assert.equal(
    wgslCompat.classifyQuarantineReason(emptyRes.quarantineError),
    wgslCompat.PIPELINE_FAILURE_REASON.NULL_PIPELINE
  );
});

test('pipeline_wgsl_compat: inter-stage WGSL patching, SPI_PS_INPUT_CNTL location remapping, and summary retention', () => {
  const vsWgsl = `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec4<f32>,
}
@vertex fn vs_main() -> VsOut {
  var o: VsOut;
  o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  o.color = vec4<f32>(1.0);
  o.uv = vec4<f32>(0.5);
  return o;
}
`;
  const psWgsl = `
struct PsIn {
  @location(0) @interpolate(flat) uv: vec4<f32>,
  @location(2) extra: vec4<f32>,
}
@fragment fn fs_main(in: PsIn) -> @location(0) vec4<f32> {
  return in.uv + in.extra;
}
`;

  const remaps = wgslCompat.computeInterstageLocationRemaps(
    [
      { semantic_reg: 0, location: 0 },
      { semantic_reg: 1, location: 1 },
    ],
    [{ semantic_reg: 1, location: 0 }]
  );
  assert.equal(remaps.length, 1);
  assert.equal(remaps[0].psLocation, 0);
  assert.equal(remaps[0].vsLocation, 1);

  const patched = wgslCompat.patchInterstageWgsl(vsWgsl, psWgsl, { locationRemaps: remaps });
  assert.equal(patched.patched, true);
  assert.equal(patched.locationRemapFixes, 1);
  assert.ok(patched.psCode.includes('@location(1)'), 'PS input @location(0) must remap to @location(1)');
  assert.equal(patched.flatFixes, 1, 'VS @location(1) must receive @interpolate(flat)');
  assert.equal(patched.missingLocationFixes, 1, 'Missing VS @location(2) must be synthesized');

  // Re-analyzing patched VS + PS reports zero mismatches
  const recheck = wgslCompat.analyzeInterstageCompatibility(patched.vsCode, patched.psCode);
  assert.equal(recheck.needsPatch, false);

  // WGSL source registration retains compact summary even after releasing raw source
  const mod = { label: 'wgpk:vertex:0x000000000000face' };
  wgslCompat.registerShaderModuleSource(mod, vsWgsl);
  assert.equal(wgslCompat.getRegisteredShaderModuleSource(mod), vsWgsl);
  const summaryBefore = wgslCompat.getRegisteredShaderModuleSummary(mod);
  assert.deepEqual(summaryBefore.vsOutputLocations, [0, 1]);
  assert.equal(wgslCompat.releaseShaderModuleSource(mod), true);
  assert.equal(wgslCompat.getRegisteredShaderModuleSource(mod), null);
  assert.deepEqual(wgslCompat.getRegisteredShaderModuleSummary(mod).vsOutputLocations, [0, 1]);
});

test('End-to-end parity: WebGpuPipelineCache works identically in Node and classic Worker importScripts VM', async () => {
  function createMockDevice() {
    let nextId = 1;
    const calls = { render: 0, renderAsync: 0, compute: 0, shaderModules: 0 };
    return {
      calls,
      createShaderModule(desc) {
        calls.shaderModules += 1;
        return { kind: 'GPUShaderModule', id: nextId++, label: desc.label, code: desc.code };
      },
      createBindGroupLayout(desc) {
        return { kind: 'GPUBindGroupLayout', id: nextId++, desc };
      },
      createPipelineLayout(desc) {
        return { kind: 'GPUPipelineLayout', id: nextId++, desc };
      },
      createRenderPipeline(desc) {
        calls.render += 1;
        if (desc.layout !== 'auto' && desc.layout && desc.layout.forceFail) {
          throw new Error('pipeline layout mismatch');
        }
        return { kind: 'GPURenderPipeline', id: nextId++, desc };
      },
      async createRenderPipelineAsync(desc) {
        calls.renderAsync += 1;
        if (desc.layout !== 'auto' && desc.layout && desc.layout.forceFail) {
          throw new Error('async pipeline layout mismatch');
        }
        return { kind: 'GPURenderPipeline', id: nextId++, desc, async: true };
      },
      createComputePipeline(desc) {
        calls.compute += 1;
        return { kind: 'GPUComputePipeline', id: nextId++, desc };
      },
    };
  }

  async function runScenario(api) {
    const dev = createMockDevice();
    const cache = new api.WebGpuPipelineCache({ device: dev });
    const vs = dev.createShaderModule({
      label: 'wgpk:vertex:0x0000000000aa0001',
      code: 'struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) c: vec4<f32> }\n@vertex fn vs_main() -> VsOut { var o: VsOut; o.pos = vec4<f32>(0.0); o.c = vec4<f32>(1.0); return o; }',
    });
    const fsMod = dev.createShaderModule({
      label: 'wgpk:fragment:0x0000000000bb0002',
      code: '@fragment fn fs_main(@location(0) @interpolate(flat) c: vec4<f32>) -> @location(0) vec4<f32> { return c; }',
    });
    cache.registerShaderModule(vs, 0x0000000000aa0001n, vs.code);
    cache.registerShaderModule(fsMod, 0x0000000000bb0002n, fsMod.code);

    const renderDesc = {
      layout: { kind: 'GPUPipelineLayout', forceFail: true },
      vertex: { module: vs, entryPoint: 'vs_main' },
      fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
    };

    const p1 = cache.getOrCreateRenderPipeline(renderDesc, undefined, { retryWithAutoLayout: true });
    const p2 = cache.getOrCreateRenderPipeline(renderDesc, undefined, { retryWithAutoLayout: true });
    assert.strictEqual(p1, p2);

    const pAsync = await cache.getOrCreateRenderPipelineAsync(
      { ...renderDesc, primitive: { topology: 'triangle-strip' } },
      undefined,
      { retryWithAutoLayout: true }
    );
    assert.ok(pAsync);

    const stats = cache.getStats();
    return {
      renderHits: stats.renderHits,
      renderMisses: stats.renderMisses,
      fallbackRecoveryCount: stats.fallbackRecoveryCount,
      interstagePatchedPipelines: stats.interstagePatchedPipelines,
      interstageFlatFixes: stats.interstageFlatFixes,
      shaderModulesCompiled: dev.calls.shaderModules,
      hasPrewarmer: Boolean(cache.getPsoPrewarmer()),
    };
  }

  // Run in Node CommonJS
  const nodeResult = await runScenario(pipelineCache);

  // Run in classic Worker VM with importScripts
  const workerVm = createClassicWorkerVm();
  workerVm.importScripts = (...urls) => {
    for (const rel of urls) {
      runScriptInVm(workerVm, path.resolve(workersDir, rel));
    }
  };
  runScriptInVm(workerVm, PIPELINE_CACHE_PATH);
  const vmResult = await runScenario(workerVm.PlayGta6PipelineCache);

  assert.deepEqual(vmResult, nodeResult);
  assert.equal(nodeResult.renderHits, 1);
  assert.equal(nodeResult.renderMisses, 2);
  assert.equal(nodeResult.fallbackRecoveryCount, 2);
  assert.equal(nodeResult.interstagePatchedPipelines, 2);
  assert.equal(nodeResult.interstageFlatFixes, 2);
  assert.equal(nodeResult.hasPrewarmer, true);
});
