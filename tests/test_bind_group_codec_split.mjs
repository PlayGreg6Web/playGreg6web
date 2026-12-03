// Unit tests for the modular split of web/workers/bind_group_packet_codec.js into 7 cohesive
// <= 1,500-line UMD sibling modules:
//   - wgsl_binding_parser.js           (PlayGta6WgslBindingParser)
//   - bind_group_fallback_resources.js (PlayGta6BindGroupFallbackResources)
//   - bind_group_layout_codec.js       (PlayGta6BindGroupLayoutCodec)
//   - bind_group_remap_picker.js       (PlayGta6BindGroupRemapPicker)
//   - bind_group_auto_remap.js         (PlayGta6BindGroupAutoRemap)
//   - bind_group_v2_entry_resolver.js  (PlayGta6BindGroupV2EntryResolver)
//   - bind_group_v2_builder.js         (PlayGta6BindGroupV2Builder)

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
const require = createRequire(import.meta.url);

const SPLIT_MODULES = [
  { file: 'wgsl_binding_parser.js', globalKey: 'PlayGta6WgslBindingParser' },
  { file: 'bind_group_fallback_resources.js', globalKey: 'PlayGta6BindGroupFallbackResources' },
  { file: 'bind_group_layout_codec.js', globalKey: 'PlayGta6BindGroupLayoutCodec' },
  { file: 'bind_group_remap_picker.js', globalKey: 'PlayGta6BindGroupRemapPicker' },
  { file: 'bind_group_auto_remap.js', globalKey: 'PlayGta6BindGroupAutoRemap' },
  { file: 'bind_group_v2_entry_resolver.js', globalKey: 'PlayGta6BindGroupV2EntryResolver' },
  { file: 'bind_group_v2_builder.js', globalKey: 'PlayGta6BindGroupV2Builder' },
];

const EXPECTED_PUBLIC_EXPORTS = [
  'CREATE_BIND_GROUP_LAYOUT_HEADER_BYTES',
  'CREATE_BIND_GROUP_LAYOUT_ENTRY_BYTES',
  'CREATE_PIPELINE_LAYOUT_HEADER_BYTES',
  'CREATE_BIND_GROUP2_HEADER_BYTES',
  'CREATE_BIND_GROUP2_ENTRY_BYTES',
  'SET_BIND_GROUP2_HEADER_BYTES',
  'MAX_LAYOUTS_BY_CONTENT',
  'BIND_RESOURCE_TYPE',
  'MANIFEST_REFERENCE_FLAG',
  'BINDING_ARRAYS_LAYOUT_FLAG',
  'BINDING_ARRAYS_BG_FLAG',
  'RT_ARENA_GROUP_INDEX',
  'RT_ARENA_BINDING_MIN',
  'RT_ARENA_BINDING_MAX',
  'gpuObjectId',
  'decodeCreateBindGroupLayoutHeader',
  'decodeCreatePipelineLayoutHeader',
  'decodeCreateBindGroup2Header',
  'decodeBindGroupLayoutEntry',
  'decodeSetBindGroup2Packet',
  'decodeSampler2Packet',
  'decodeTextureViewDesc',
  'sanitizeSamplerDescriptor',
  'normalizeDynamicOffsets',
  'dynamicOffsetIndicesForLayoutEntries',
  'buildTextureViewKey',
  'isBufferBindingResource',
  'isNonBufferBindingResource',
  'isSamplerResource',
  'isTextureViewResource',
  'isRtArenaBinding',
  'synthLayoutEntryForWgslBinding',
  'parseRemappedBgKeyPipeline',
  'parseRemappedBgKeyBindGroupId',
  'addRemappedBgIndexes',
  'removeRemappedBgFromPipelineIndex',
  'removeRemappedBgFromBindGroupIndex',
  'invalidateRemappedBindGroupsForPipeline',
  'invalidateRemappedBindGroupsForBindGroup',
  'cacheRemappedBindGroup',
  'cachePresentXBindGroup',
  'invalidatePresentXCacheForResource',
  'invalidatePresentXCache',
  'getOrCreatePresentXPlaneBindGroup',
  'createBindGroupLayout',
  'emptyBindGroupLayout',
  'createPipelineLayout',
  'layoutFor',
  'resolveBindGroupDescriptor',
  'getOrCreateRemappedBindGroup',
  'isPipelineAutoLayout',
  'extractBindingMinSize',
  'stripWgslCommentsAndStrings',
  'resolveWgslTypeLayout',
  'parseWgslStaticReachableBindings',
  'parseWgslGroupBufferMinBindingSizes',
  'resolvePipelineWgslBindingsForGroup',
  'synthesizeWgslBindingsFromAutoBgl',
  'refineBindingsAgainstAutoBgl',
  'remapBindGroupForAutoLayout',
  'remapComputeBindGroupForAutoLayout',
  'remapBufferResourceWithDynamicOffset',
  'remapPickResourceForBinding',
  'dummyResource',
  'fallbackResourceForLayoutEntry',
  'buildAllDummyEntriesForLayout',
  'acquireZeroPaddedBufferCopy',
  'createBindGroup',
  'evictPaddedBuffersForSource',
  'syncPaddedBuffersForWrite',
  'sanitizeExplicitDynamicOffsets',
  'rebuildStaleBindGroupForSetBindGroup',
  'setBindGroup',
  'createSampler',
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
    Float64Array,
    BigUint64Array,
    BigInt,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Error,
    TypeError,
    RangeError,
    TextEncoder,
    TextDecoder,
    URL,
    postMessage() {},
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const base = path.basename(String(rel));
      loaded.push(base);
      const src = readWorkerSource(base);
      vm.runInContext(src, ctx, { filename: base });
    }
  };
  return { ctx, loaded };
}

test('all 7 extracted bind_group_packet_codec sibling modules stay <= 1,500 lines and bind_group_packet_codec.js stays <= 2,000 lines', () => {
  const codecLines = readWorkerSource('bind_group_packet_codec.js').split('\n').length;
  assert.ok(
    codecLines <= 2000,
    `expected bind_group_packet_codec.js to stay <= 2,000 lines after split, got ${codecLines}`
  );
  for (const { file } of SPLIT_MODULES) {
    const lines = readWorkerSource(file).split('\n').length;
    assert.ok(lines <= 1500, `expected ${file} to stay <= 1,500 lines, got ${lines}`);
    assert.ok(lines >= 200, `expected cohesive non-trivial module in ${file}, got ${lines} lines`);
  }
});

test('all 7 extracted sibling modules and bind_group_packet_codec.js have zero ES syntax, frozen exports, double importScripts idempotency, and zero lexical leaks', () => {
  const esSyntaxRe = /^\s*(import\s+[\s{*]|export\s+(default|const|let|var|function|class|\{))/m;

  for (const { file, globalKey } of [
    ...SPLIT_MODULES,
    { file: 'bind_group_packet_codec.js', globalKey: 'PlayGta6BindGroupPacketCodec' },
  ]) {
    const src = readWorkerSource(file);
    assert.equal(
      esSyntaxRe.test(src),
      false,
      `${file} must not contain ES module import/export statements`
    );

    const { ctx } = createClassicWorkerContext();
    assert.doesNotThrow(() => {
      ctx.importScripts(`./${file}`);
      ctx.importScripts(`./${file}`);
    }, `${file} must load twice cleanly via importScripts in classic WorkerGlobalScope`);

    const api = ctx[globalKey];
    assert.ok(api && typeof api === 'object', `${file} must register globalThis.${globalKey}`);
    assert.equal(Object.isFrozen(api), true, `${file} exported API must be frozen`);

    // Confirm zero leaked top-level lexical bindings in WorkerGlobalScope.
    assert.doesNotThrow(() => {
      vm.runInContext(
        `
        const resolveSiblingModule = null;
        const exportedApi = {};
        const enums = null;
        const passCodec = null;
        const createBindGroup = null;
        const dummyResource = null;
        const stripWgslCommentsAndStrings = null;
        `,
        ctx
      );
    }, `${file} must not leak top-level lexical declarations`);
  }
});

test('bind_group_packet_codec.js loads all 7 sibling modules via importScripts in classic Web Worker VM and preserves 100% export parity', () => {
  const { ctx, loaded } = createClassicWorkerContext();
  assert.doesNotThrow(() => {
    ctx.importScripts('./bind_group_packet_codec.js');
    ctx.importScripts('./bind_group_packet_codec.js');
  });

  for (const { file, globalKey } of SPLIT_MODULES) {
    assert.ok(loaded.includes(file), `expected bind_group_packet_codec.js to importScripts ${file}`);
    assert.ok(ctx[globalKey], `expected globalThis.${globalKey} in worker VM`);
  }

  const workerCodec = ctx.PlayGta6BindGroupPacketCodec;
  assert.ok(workerCodec && Object.isFrozen(workerCodec));
  const nodeCodec = require(path.join(WORKERS_DIR, 'bind_group_packet_codec.js'));

  const workerKeys = Object.keys(workerCodec).sort();
  const nodeKeys = Object.keys(nodeCodec).sort();
  const expectedKeys = [...EXPECTED_PUBLIC_EXPORTS].sort();
  assert.deepEqual(nodeKeys, expectedKeys, 'Node CJS exports must match expected 74-key public surface');
  assert.deepEqual(workerKeys, expectedKeys, 'Classic Worker exports must match expected 74-key public surface');

  for (const key of expectedKeys) {
    assert.equal(
      typeof workerCodec[key],
      typeof nodeCodec[key],
      `export ${key} typeof must match between Worker VM and Node CJS`
    );
  }
});

test('Node CJS bind_group_packet_codec.js preserves exact === reference identity with every extracted sibling module', () => {
  const codec = require(path.join(WORKERS_DIR, 'bind_group_packet_codec.js'));
  const wgslParser = require(path.join(WORKERS_DIR, 'wgsl_binding_parser.js'));
  const fallbackRes = require(path.join(WORKERS_DIR, 'bind_group_fallback_resources.js'));
  const layoutCodec = require(path.join(WORKERS_DIR, 'bind_group_layout_codec.js'));
  const remapPicker = require(path.join(WORKERS_DIR, 'bind_group_remap_picker.js'));
  const autoRemap = require(path.join(WORKERS_DIR, 'bind_group_auto_remap.js'));
  const entryResolver = require(path.join(WORKERS_DIR, 'bind_group_v2_entry_resolver.js'));
  const v2Builder = require(path.join(WORKERS_DIR, 'bind_group_v2_builder.js'));

  // Dual globalThis + CJS identity for every module.
  assert.strictEqual(globalThis.PlayGta6WgslBindingParser, wgslParser);
  assert.strictEqual(globalThis.PlayGta6BindGroupFallbackResources, fallbackRes);
  assert.strictEqual(globalThis.PlayGta6BindGroupLayoutCodec, layoutCodec);
  assert.strictEqual(globalThis.PlayGta6BindGroupRemapPicker, remapPicker);
  assert.strictEqual(globalThis.PlayGta6BindGroupAutoRemap, autoRemap);
  assert.strictEqual(globalThis.PlayGta6BindGroupV2EntryResolver, entryResolver);
  assert.strictEqual(globalThis.PlayGta6BindGroupV2Builder, v2Builder);
  assert.strictEqual(globalThis.PlayGta6BindGroupPacketCodec, codec);

  const identityMap = [
    [wgslParser, [
      'extractBindingMinSize',
      'synthLayoutEntryForWgslBinding',
      'stripWgslCommentsAndStrings',
      'resolveWgslTypeLayout',
      'parseWgslStaticReachableBindings',
      'parseWgslGroupBufferMinBindingSizes',
    ]],
    [fallbackRes, [
      'gpuObjectId',
      'isBufferBindingResource',
      'isNonBufferBindingResource',
      'isSamplerResource',
      'isTextureViewResource',
      'isRtArenaBinding',
      'dummyResource',
      'fallbackResourceForLayoutEntry',
      'buildAllDummyEntriesForLayout',
      'acquireZeroPaddedBufferCopy',
      'evictPaddedBuffersForSource',
      'syncPaddedBuffersForWrite',
    ]],
    [layoutCodec, [
      'decodeCreateBindGroupLayoutHeader',
      'decodeCreatePipelineLayoutHeader',
      'decodeCreateBindGroup2Header',
      'parseRemappedBgKeyPipeline',
      'parseRemappedBgKeyBindGroupId',
      'addRemappedBgIndexes',
      'removeRemappedBgFromPipelineIndex',
      'removeRemappedBgFromBindGroupIndex',
      'invalidateRemappedBindGroupsForPipeline',
      'invalidateRemappedBindGroupsForBindGroup',
      'cacheRemappedBindGroup',
      'cachePresentXBindGroup',
      'invalidatePresentXCacheForResource',
      'invalidatePresentXCache',
      'getOrCreatePresentXPlaneBindGroup',
      'createBindGroupLayout',
      'emptyBindGroupLayout',
      'createPipelineLayout',
      'layoutFor',
      'createSampler',
    ]],
    [remapPicker, [
      'resolvePipelineWgslBindingsForGroup',
      'synthesizeWgslBindingsFromAutoBgl',
      'refineBindingsAgainstAutoBgl',
      'remapBufferResourceWithDynamicOffset',
      'remapPickResourceForBinding',
    ]],
    [autoRemap, [
      'resolveBindGroupDescriptor',
      'getOrCreateRemappedBindGroup',
      'isPipelineAutoLayout',
      'remapBindGroupForAutoLayout',
      'remapComputeBindGroupForAutoLayout',
    ]],
    [v2Builder, ['createBindGroup']],
  ];

  for (const [mod, keys] of identityMap) {
    assert.equal(Object.isFrozen(mod), true);
    for (const key of keys) {
      assert.strictEqual(
        codec[key],
        mod[key],
        `bind_group_packet_codec.${key} must === extracted sibling's ${key}`
      );
    }
  }
});

test('extracted sibling modules work cleanly when invoked directly via their public surfaces', () => {
  const wgslParser = require(path.join(WORKERS_DIR, 'wgsl_binding_parser.js'));
  const fallbackRes = require(path.join(WORKERS_DIR, 'bind_group_fallback_resources.js'));
  const layoutCodec = require(path.join(WORKERS_DIR, 'bind_group_layout_codec.js'));
  const entryResolver = require(path.join(WORKERS_DIR, 'bind_group_v2_entry_resolver.js'));

  // 1. wgsl_binding_parser
  const wgsl = `
    struct Params { a: vec4<f32>, b: mat4x4<f32> };
    @group(0) @binding(2) var<uniform> u_params: Params;
    @group(0) @binding(5) var<uniform> u_dead: vec4<f32>;
    @compute @workgroup_size(1) fn cs_main() { _ = u_params.a; }
  `;
  const reachable = wgslParser.parseWgslStaticReachableBindings(wgsl, 'compute', 'cs_main');
  const g0 = reachable.byGroup.get(0);
  assert.equal(g0.length, 1);
  assert.equal(g0[0].binding, 2);
  assert.equal(g0[0].kind, 'uniform');
  assert.equal(g0[0].minBindingSize, 80);

  // 2. bind_group_fallback_resources
  const objA = {};
  const objB = {};
  assert.ok(fallbackRes.gpuObjectId(objA) > 0);
  assert.equal(fallbackRes.gpuObjectId(objA), fallbackRes.gpuObjectId(objA));
  assert.notEqual(fallbackRes.gpuObjectId(objA), fallbackRes.gpuObjectId(objB));
  assert.equal(fallbackRes.isBufferBindingResource({ buffer: {} }), true);
  assert.equal(fallbackRes.isNonBufferBindingResource({ kind: 'GPUTextureView' }), true);
  assert.equal(fallbackRes.isRtArenaBinding(17), true);
  assert.equal(fallbackRes.isRtArenaBinding(0), false);

  // 3. bind_group_layout_codec
  assert.equal(layoutCodec.parseRemappedBgKeyPipeline('c:42:7'), 'c:42');
  assert.equal(layoutCodec.parseRemappedBgKeyBindGroupId('c:42:7@16'), 7);
  const bgBuf = new ArrayBuffer(16);
  const bgView = new DataView(bgBuf);
  bgView.setUint32(0, 11, true);
  bgView.setUint32(4, 22, true);
  bgView.setUint32(8, 0, true);
  bgView.setUint32(12, 0, true);
  const hdr = layoutCodec.decodeCreateBindGroup2Header(bgView, 0, 16);
  assert.deepEqual(hdr, { id: 11, layoutId: 22, count: 0, flags: 0, isBindingArrayBg: false });

  // 4. bind_group_v2_entry_resolver zero-alloc scratch lifecycle
  const ctx = entryResolver.createBindGroupEntryCtxScratch();
  const out = entryResolver.createBindGroupEntryOutScratch();
  const fakeSampler = { kind: 'GPUSampler' };
  ctx.handler = {
    telemetry: { fallbackSamplersBound: 0 },
    _resolveDefaultSamplerFromCache: () => fakeSampler,
  };
  ctx.resourceId = 0;
  ctx.type = 2; // SAMPLER
  ctx.layoutExpectsSampler = true;
  ctx.layoutEntry = { binding: 0, sampler: { type: 'filtering' } };
  entryResolver.resolveCreateBindGroupEntry(ctx, out);
  assert.strictEqual(out.entryResource, fakeSampler);
  assert.equal(out.entryUsedDummy, true);
  assert.equal(out.samplerComparison, false);
  entryResolver.clearBindGroupEntryScratch(ctx, out);
  assert.equal(ctx.handler, null);
  assert.equal(out.entryResource, null);
});
