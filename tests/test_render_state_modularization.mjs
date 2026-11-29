import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const enumTables = require('../web/workers/wgpu_enum_tables.js');
const packetCodec = require('../web/workers/render_pass_packet_codec.js');
const renderState = require('../web/workers/render_state_packets.js');

function readWorkerSource(filename) {
  return readFileSync(path.join(WORKERS_DIR, filename), 'utf8');
}

function createWorkerVm({ withImportScripts = true } = {}) {
  const imported = [];
  const sandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    BigUint64Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;

  if (withImportScripts) {
    ctx.importScripts = (...urls) => {
      for (const rel of urls) {
        imported.push(rel);
        const fullPath = path.resolve(WORKERS_DIR, rel);
        const src = readFileSync(fullPath, 'utf8');
        vm.runInContext(src, ctx, { filename: fullPath });
      }
    };
  }

  return { ctx, imported };
}

// ---------------------------------------------------------------------------
// 1. Standalone Node CommonJS & classic Web Worker VM loading / reload safety
// ---------------------------------------------------------------------------

test('#2295 wgpu_enum_tables.js: zero ES module syntax, clean Node + classic Worker VM load/reload, zero lexical leaks', () => {
  const src = readWorkerSource('wgpu_enum_tables.js');
  assert.equal(/^\s*(?:import|export)\b/m.test(src), false, 'must have zero ES import/export syntax');
  assert.equal(globalThis.PlayGta6WgpuEnumTables, enumTables);
  assert.equal(Object.isFrozen(enumTables), true, 'exported enum tables API must be frozen');

  const { ctx } = createWorkerVm({ withImportScripts: false });
  assert.doesNotThrow(() => {
    vm.runInContext(src, ctx, { filename: 'wgpu_enum_tables.js' });
    vm.runInContext(src, ctx, { filename: 'wgpu_enum_tables.js' });
  });

  assert.ok(ctx.PlayGta6WgpuEnumTables, 'must publish globalThis.PlayGta6WgpuEnumTables');
  assert.equal(ctx.PlayGta6WgpuEnumTables.V2_OPCODES.BEGIN_RENDER_PASS, 26);
  assert.equal(ctx.PlayGta6WgpuEnumTables.OPCODE_COPY_TEXTURE, 62);
  assert.equal(ctx.PlayGta6WgpuEnumTables.OPCODE_CLEAR_TEXTURE, 63);
  assert.equal(ctx.PlayGta6WgpuEnumTables.decodeTextureFormat(22), 'rgba8unorm');

  // Verify zero top-level lexical leaks in classic WorkerGlobalScope.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const TEXTURE_FORMAT_NAMES = [];
      const V2_OPCODES = {};
      const nameOf = null;
      const exportedApi = {};
      `,
      ctx
    );
  });
});

test('#2295 render_pass_packet_codec.js: standalone Node + classic Worker VM (auto importScripts & preloaded) + clear missing-dep error', () => {
  const codecSrc = readWorkerSource('render_pass_packet_codec.js');
  const enumSrc = readWorkerSource('wgpu_enum_tables.js');
  assert.equal(/^\s*(?:import|export)\b/m.test(codecSrc), false, 'must have zero ES import/export syntax');
  assert.equal(globalThis.PlayGta6RenderPassPacketCodec, packetCodec);
  assert.equal(Object.isFrozen(packetCodec), true, 'exported packet codec API must be frozen');

  // Case A: classic Worker with importScripts auto-loads ./wgpu_enum_tables.js
  const { ctx: autoCtx, imported } = createWorkerVm({ withImportScripts: true });
  assert.doesNotThrow(() => {
    autoCtx.importScripts('./render_pass_packet_codec.js');
    autoCtx.importScripts('./render_pass_packet_codec.js');
  });
  assert.ok(imported.includes('./wgpu_enum_tables.js'), 'codec must auto-import wgpu_enum_tables.js');
  assert.ok(autoCtx.PlayGta6RenderPassPacketCodec);
  assert.equal(typeof autoCtx.PlayGta6RenderPassPacketCodec.decodeBeginRenderPass, 'function');
  assert.equal(typeof autoCtx.PlayGta6RenderPassPacketCodec.decodeCopyTexturePacket, 'function');
  assert.equal(typeof autoCtx.PlayGta6RenderPassPacketCodec.decodeClearTexturePacket, 'function');

  // Zero leaked top-level lexical declarations.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const decodeBeginRenderPass = null;
      const sanitizeRenderPassAttachments = null;
      const createRenderStateScratch = null;
      const exportedApi = {};
      `,
      autoCtx
    );
  });

  // Case B: preloaded global without importScripts
  const { ctx: preloadedCtx } = createWorkerVm({ withImportScripts: false });
  vm.runInContext(enumSrc, preloadedCtx, { filename: 'wgpu_enum_tables.js' });
  assert.doesNotThrow(() => {
    vm.runInContext(codecSrc, preloadedCtx, { filename: 'render_pass_packet_codec.js' });
  });
  assert.equal(typeof preloadedCtx.PlayGta6RenderPassPacketCodec.decodeViewportPacket, 'function');

  // Case C: bare VM missing wgpu_enum_tables.js throws clear diagnostic
  const { ctx: bareCtx } = createWorkerVm({ withImportScripts: false });
  assert.throws(
    () => vm.runInContext(codecSrc, bareCtx, { filename: 'render_pass_packet_codec.js' }),
    /wgpu_enum_tables\.js/
  );
});

test('#2295 render_state_packets.js: classic Worker VM auto-imports both siblings and safely handles bare VM sandboxes', () => {
  const rsSrc = readWorkerSource('render_state_packets.js');
  const enumSrc = readWorkerSource('wgpu_enum_tables.js');
  const codecSrc = readWorkerSource('render_pass_packet_codec.js');

  // Case A: classic Worker with importScripts loads both sibling modules automatically.
  const { ctx: workerCtx, imported } = createWorkerVm({ withImportScripts: true });
  workerCtx.importScripts('./render_state_packets.js');
  workerCtx.importScripts('./render_state_packets.js');

  assert.ok(imported.includes('./wgpu_enum_tables.js'));
  assert.ok(imported.includes('./render_pass_packet_codec.js'));
  assert.equal(
    workerCtx.PlayGta6RenderState.TEXTURE_FORMAT_NAMES,
    workerCtx.PlayGta6WgpuEnumTables.TEXTURE_FORMAT_NAMES
  );
  assert.equal(
    workerCtx.PlayGta6RenderState.decodeBeginRenderPass,
    workerCtx.PlayGta6RenderPassPacketCodec.decodeBeginRenderPass
  );
  assert.equal(
    workerCtx.PlayGta6RenderState.decodeCopyTexturePacket,
    workerCtx.PlayGta6RenderPassPacketCodec.decodeCopyTexturePacket
  );
  assert.equal(
    workerCtx.PlayGta6RenderState.decodeClearTexturePacket,
    workerCtx.PlayGta6RenderPassPacketCodec.decodeClearTexturePacket
  );

  // Case B: bare VM sandbox (no importScripts, no require) loads cleanly, throws clearly if a
  // missing helper is called, and resolves lazily once sibling globals appear.
  const { ctx: bareCtx } = createWorkerVm({ withImportScripts: false });
  assert.doesNotThrow(() => {
    vm.runInContext(rsSrc, bareCtx, { filename: 'render_state_packets.js' });
  });
  assert.equal(typeof bareCtx.PlayGta6RenderState.decodeViewportPacket, 'function');
  assert.throws(
    () => bareCtx.PlayGta6RenderState.decodeViewportPacket(null),
    /PlayGta6RenderPassPacketCodec\.decodeViewportPacket is unavailable/
  );

  vm.runInContext(enumSrc, bareCtx, { filename: 'wgpu_enum_tables.js' });
  vm.runInContext(codecSrc, bareCtx, { filename: 'render_pass_packet_codec.js' });
  assert.equal(bareCtx.PlayGta6RenderState.decodeViewportPacket(null), null);
});

// ---------------------------------------------------------------------------
// 2. Frozen enum tables & out-of-range enum index validation
// ---------------------------------------------------------------------------

test('#2295 every enum lookup table, map, and set in wgpu_enum_tables.js is frozen and rejects mutation', () => {
  const frozenContainers = [
    'TEXTURE_FORMAT_NAMES',
    'TEXTURE_DIMENSION_NAMES',
    'VERTEX_FORMAT_NAMES',
    'BLEND_FACTOR_NAMES',
    'BLEND_OPERATION_NAMES',
    'COMPARE_FUNCTION_NAMES',
    'STENCIL_OPERATION_NAMES',
    'CULL_MODE_NAMES',
    'FRONT_FACE_NAMES',
    'PRIMITIVE_TOPOLOGY_NAMES',
    'INDEX_FORMAT_NAMES',
    'VERTEX_STEP_MODE_NAMES',
    'LOAD_OP_NAMES',
    'STORE_OP_NAMES',
    'TEXTURE_ASPECT_NAMES',
    'VIEW_DIMENSION_NAMES',
    'BINDING_LAYOUT_TYPE',
    'BUFFER_BINDING_TYPE_NAMES',
    'SAMPLER_BINDING_TYPE_NAMES',
    'TEXTURE_SAMPLE_TYPE_NAMES',
    'STORAGE_TEXTURE_ACCESS_NAMES',
    'ADDRESS_MODE_NAMES',
    'FILTER_MODE_NAMES',
    'BIND_RESOURCE_TYPE',
    'V2_OPCODES',
    'DEFAULT_ENTRY_POINTS',
    'SRGB_SIBLING_FORMATS',
    'FLOAT_READBACK_STORAGE_FORMATS',
    'NORM16_TO_FLOAT16_FALLBACK',
    'DUAL_SOURCE_BLEND_FACTORS',
    'ALPHA_LESS_COLOR_FORMATS',
    'CORE_READ_WRITE_STORAGE_FORMATS',
    'TIER2_READ_WRITE_STORAGE_FORMATS',
    'DEPTH_TEXTURE_FORMATS',
    'FLOAT32_TEXTURE_FORMATS',
    'CORE_STORAGE_TEXTURE_FORMATS',
    'TIER1_STORAGE_TEXTURE_FORMATS',
    'NON_RENDERABLE_CORE_FORMATS',
    'TIER1_RENDERABLE_FORMATS',
    'BLENDABLE_CORE_FORMATS',
    'NON_MULTISAMPLEABLE_CORE_FORMATS',
    'VERTEX_FORMAT_BYTE_SIZES',
    'EMPTY_DYNAMIC_OFFSETS',
    'EMPTY_WARNINGS',
    'EMPTY_TEXTURE_VIEW_DESC',
  ];

  for (const name of frozenContainers) {
    const table = enumTables[name];
    assert.ok(table !== undefined, `expected ${name} to be exported`);
    assert.equal(Object.isFrozen(table), true, `${name} must be frozen`);
    if (Array.isArray(table)) {
      assert.throws(() => {
        table[0] = 'mutated';
      }, TypeError);
      assert.throws(() => {
        table.push('extra');
      }, TypeError);
    } else if (!(table instanceof Set)) {
      assert.throws(() => {
        table.__mutated = 1;
      }, TypeError);
    }
  }
});

test('#2295 pure enum validators decode valid indices and cleanly reject out-of-range / invalid codes', () => {
  const { nameOf, decodeEnumName } = enumTables;

  // nameOf boundary & type rejection
  assert.equal(nameOf(enumTables.TEXTURE_FORMAT_NAMES, 22), 'rgba8unorm');
  assert.equal(nameOf(enumTables.TEXTURE_FORMAT_NAMES, 0), 'undefined');
  assert.equal(nameOf(enumTables.TEXTURE_FORMAT_NAMES, -1), undefined);
  assert.equal(nameOf(enumTables.TEXTURE_FORMAT_NAMES, enumTables.TEXTURE_FORMAT_NAMES.length), undefined);
  assert.equal(nameOf(enumTables.TEXTURE_FORMAT_NAMES, 255), undefined);
  assert.equal(nameOf(enumTables.TEXTURE_FORMAT_NAMES, 1.5), undefined);
  assert.equal(nameOf(enumTables.TEXTURE_FORMAT_NAMES, Number.NaN), undefined);
  assert.equal(nameOf(enumTables.TEXTURE_FORMAT_NAMES, '22'), undefined);
  assert.equal(nameOf(null, 0), undefined);

  // decodeEnumName rejects 'undefined' unless allowUndefinedZero is set
  assert.equal(decodeEnumName(enumTables.TEXTURE_FORMAT_NAMES, 0), undefined);
  assert.equal(decodeEnumName(enumTables.TEXTURE_FORMAT_NAMES, 0, { allowUndefinedZero: true }), 'undefined');

  const validatorCases = [
    ['decodeTextureFormat', 'TEXTURE_FORMAT_NAMES', 22, 'rgba8unorm', true],
    ['decodeVertexFormat', 'VERTEX_FORMAT_NAMES', 28, 'float32', true],
    ['decodeBlendFactor', 'BLEND_FACTOR_NAMES', 5, 'one-minus-src-alpha', false],
    ['decodeBlendOperation', 'BLEND_OPERATION_NAMES', 3, 'min', false],
    ['decodeCompareFunction', 'COMPARE_FUNCTION_NAMES', 2, 'less', true],
    ['decodeStencilOperation', 'STENCIL_OPERATION_NAMES', 2, 'replace', false],
    ['decodeCullMode', 'CULL_MODE_NAMES', 2, 'back', false],
    ['decodeFrontFace', 'FRONT_FACE_NAMES', 1, 'cw', false],
    ['decodePrimitiveTopology', 'PRIMITIVE_TOPOLOGY_NAMES', 0, 'triangle-list', false],
    ['decodeIndexFormat', 'INDEX_FORMAT_NAMES', 2, 'uint32', true],
    ['decodeVertexStepMode', 'VERTEX_STEP_MODE_NAMES', 1, 'vertex', false],
    ['decodeLoadOp', 'LOAD_OP_NAMES', 2, 'clear', true],
    ['decodeStoreOp', 'STORE_OP_NAMES', 1, 'store', true],
    ['decodeTextureAspect', 'TEXTURE_ASPECT_NAMES', 1, 'depth-only', false],
    ['decodeViewDimension', 'VIEW_DIMENSION_NAMES', 2, '2d', true],
    ['decodeTextureDimension', 'TEXTURE_DIMENSION_NAMES', 1, '2d', false],
    ['decodeAddressMode', 'ADDRESS_MODE_NAMES', 1, 'repeat', false],
    ['decodeFilterMode', 'FILTER_MODE_NAMES', 1, 'linear', false],
    ['decodeBufferBindingType', 'BUFFER_BINDING_TYPE_NAMES', 2, 'read-only-storage', false],
    ['decodeSamplerBindingType', 'SAMPLER_BINDING_TYPE_NAMES', 2, 'comparison', false],
    ['decodeTextureSampleType', 'TEXTURE_SAMPLE_TYPE_NAMES', 2, 'depth', false],
    ['decodeStorageTextureAccess', 'STORAGE_TEXTURE_ACCESS_NAMES', 2, 'read-write', false],
  ];

  for (const [fnName, tableName, validCode, expected, zeroIsUndefined] of validatorCases) {
    const fn = enumTables[fnName];
    const table = enumTables[tableName];
    assert.equal(typeof fn, 'function', `expected ${fnName}`);
    assert.equal(fn(validCode), expected, `${fnName}(${validCode})`);
    if (zeroIsUndefined) {
      assert.equal(fn(0), undefined, `${fnName}(0) should reject 'undefined' sentinel`);
    }
    assert.equal(fn(-1), undefined, `${fnName}(-1)`);
    assert.equal(fn(table.length), undefined, `${fnName}(${table.length})`);
    assert.equal(fn(999), undefined, `${fnName}(999)`);
    assert.equal(fn(Number.NaN), undefined, `${fnName}(NaN)`);
    assert.equal(fn(1.25), undefined, `${fnName}(1.25)`);
  }
});

// ---------------------------------------------------------------------------
// 3. Packet codecs: valid, malformed, truncated, and zero-alloc scratch parity
// ---------------------------------------------------------------------------

test('#2295 decodeCopyTexturePacket & decodeClearTexturePacket: valid, truncated, offset, and zero-alloc scratch parity', () => {
  const scratch = packetCodec.createRenderStateScratch();

  // CopyTexture (56 bytes) at non-zero offset
  const copyBuf = new ArrayBuffer(64);
  const copyView = new DataView(copyBuf);
  const off = 8;
  copyView.setUint32(off + 0, 101, true); // dstId
  copyView.setUint32(off + 4, 202, true); // srcId
  copyView.setUint32(off + 8, 1, true); // dstMip
  copyView.setUint32(off + 12, 2, true); // srcMip
  copyView.setUint32(off + 16, 4, true); // dstX
  copyView.setUint32(off + 20, 8, true); // dstY
  copyView.setUint32(off + 24, 3, true); // dstZ
  copyView.setUint32(off + 28, 12, true); // srcX
  copyView.setUint32(off + 32, 16, true); // srcY
  copyView.setUint32(off + 36, 5, true); // srcZ
  copyView.setUint32(off + 40, 256, true); // width
  copyView.setUint32(off + 44, 128, true); // height
  copyView.setUint32(off + 48, 2, true); // depthOrArrayLayers
  copyView.setUint32(off + 52, 0, true); // reserved

  const freshCopy = packetCodec.decodeCopyTexturePacket(copyView, off, 56);
  const scratchCopy = packetCodec.decodeCopyTexturePacket(copyView, off, 56, scratch.copyTexture);
  assert.equal(scratchCopy, scratch.copyTexture);
  assert.deepEqual(freshCopy, {
    dstId: 101,
    srcId: 202,
    dstMip: 1,
    srcMip: 2,
    dstX: 4,
    dstY: 8,
    dstZ: 3,
    srcX: 12,
    srcY: 16,
    srcZ: 5,
    width: 256,
    height: 128,
    depthOrArrayLayers: 2,
  });
  assert.deepEqual(scratchCopy, freshCopy);

  // 3-arg scratch overload (payloadBytes omitted)
  const scratchCopy3 = packetCodec.decodeCopyTexturePacket(copyView, off, scratch.copyTexture);
  assert.equal(scratchCopy3, scratch.copyTexture);
  assert.deepEqual(scratchCopy3, freshCopy);

  // Truncated / malformed CopyTexture
  assert.equal(packetCodec.decodeCopyTexturePacket(null, 0, 56), null);
  assert.equal(packetCodec.decodeCopyTexturePacket(copyView, -4, 56), null);
  assert.equal(packetCodec.decodeCopyTexturePacket(copyView, off, 55), null);
  assert.equal(packetCodec.decodeCopyTexturePacket(copyView, 12, 56), null);

  // ClearTexture (8 bytes) at non-zero offset
  const clearBuf = new ArrayBuffer(16);
  const clearView = new DataView(clearBuf);
  clearView.setUint32(4, 777, true);
  clearView.setUint32(8, 0x03, true);
  const freshClear = packetCodec.decodeClearTexturePacket(clearView, 4, 8);
  const scratchClear = packetCodec.decodeClearTexturePacket(clearView, 4, 8, scratch.clearTexture);
  assert.equal(scratchClear, scratch.clearTexture);
  assert.deepEqual(freshClear, { textureId: 777, flags: 3 });
  assert.deepEqual(scratchClear, freshClear);

  // Truncated / malformed ClearTexture
  assert.equal(packetCodec.decodeClearTexturePacket(null, 0, 8), null);
  assert.equal(packetCodec.decodeClearTexturePacket(clearView, -1, 8), null);
  assert.equal(packetCodec.decodeClearTexturePacket(clearView, 4, 7), null);
  assert.equal(packetCodec.decodeClearTexturePacket(clearView, 12, 8), null);
});

test('#2295 render-pass, state, texture2, sampler2, BGL, and PSO key codecs reject malformed/truncated inputs and match scratch parity', () => {
  const scratch = packetCodec.createRenderStateScratch();
  const tiny = new DataView(new ArrayBuffer(2));

  // Truncated / null checks across all binary decoders
  assert.equal(packetCodec.decodeViewportPacket(tiny, 0), null);
  assert.equal(packetCodec.decodeViewportPacket(null, 0), null);
  assert.equal(packetCodec.decodeScissorPacket(tiny, 0), null);
  assert.equal(packetCodec.decodeBlendConstantsPacket(tiny, 0), null);
  assert.equal(packetCodec.decodeStencilRefPacket(tiny, 0), null);
  assert.equal(packetCodec.decodePrimitiveTopologyPacket(tiny, 0), null);
  assert.equal(packetCodec.decodeBlendComponent(tiny, 0), null);
  assert.equal(packetCodec.decodeStencilFace(tiny, 0), null);
  assert.equal(packetCodec.decodeSetBindGroup2Packet(tiny, 0), null);
  assert.equal(packetCodec.decodeSampler2Packet(tiny, 0), null);
  assert.equal(packetCodec.decodeTextureViewDesc(tiny, 0), null);
  assert.equal(packetCodec.decodeBindGroupLayoutEntry(tiny, 0), null);
  assert.equal(packetCodec.decodeRenderPipelineKey(tiny, 0), null);
  assert.equal(packetCodec.decodeBeginRenderPass(tiny, 0), null);

  // CreateTexture2 malformed format / dimension / viewFormatCount / truncated
  const ctTrunc = packetCodec.decodeCreateTexture2(tiny, 0, 2);
  assert.match(ctTrunc.error, /payload 2 < 40/);

  const badCt = new DataView(new ArrayBuffer(40));
  badCt.setUint32(0, 42, true);
  badCt.setUint8(28, 1); // 2d
  badCt.setUint8(29, 250); // out-of-range format code
  const ctBadFmt = packetCodec.decodeCreateTexture2(badCt, 0, 40);
  assert.match(ctBadFmt.error, /invalid texture format code 250/);

  badCt.setUint8(29, 22); // rgba8unorm
  badCt.setUint8(28, 9); // out-of-range dimension
  const ctBadDim = packetCodec.decodeCreateTexture2(badCt, 0, 40);
  assert.match(ctBadDim.error, /invalid dimension 9/);

  badCt.setUint8(28, 1); // 2d
  badCt.setUint8(30, 9); // > MAX_TEXTURE_VIEW_FORMATS (8)
  const ctBadVfCount = packetCodec.decodeCreateTexture2(badCt, 0, 40);
  assert.match(ctBadVfCount.error, /view_format_count 9 > 8/);

  // BindGroupLayoutEntry malformed type / subtype / storage format
  const badBgl = new DataView(new ArrayBuffer(24));
  badBgl.setUint8(8, 99); // invalid type
  assert.equal(packetCodec.decodeBindGroupLayoutEntry(badBgl, 0), null);
  badBgl.setUint8(8, 0); // BUFFER
  badBgl.setUint8(9, 99); // invalid buffer subtype
  assert.equal(packetCodec.decodeBindGroupLayoutEntry(badBgl, 0), null);
  badBgl.setUint8(8, 3); // STORAGE_TEXTURE
  badBgl.setUint8(9, 0); // write-only
  badBgl.setUint8(10, 2); // 2d
  badBgl.setUint8(12, 0); // undefined format
  assert.equal(packetCodec.decodeBindGroupLayoutEntry(badBgl, 0), null);

  // Valid BeginRenderPass decode + scratch reuse parity
  const rpBuf = new ArrayBuffer(368);
  const rpView = new DataView(rpBuf);
  rpView.setUint32(0, 1, true); // 1 color attachment
  rpView.setUint32(8, 55, true); // textureId
  rpView.setUint8(12, 2); // loadOp = clear
  rpView.setUint8(13, 1); // storeOp = store
  rpView.setUint8(16, 22); // view.format = rgba8unorm
  rpView.setFloat32(32, 0.25, true);
  rpView.setFloat32(36, 0.5, true);
  rpView.setFloat32(40, 0.75, true);
  rpView.setFloat32(44, 1.0, true);
  rpView.setUint32(328, 66, true); // depthStencil textureId
  rpView.setUint8(332, 2); // depthLoadOp = clear
  rpView.setUint8(333, 1); // depthStoreOp = store
  rpView.setFloat32(352, 1.0, true); // depthClearValue

  const rpFresh = packetCodec.decodeBeginRenderPass(rpView, 0);
  const rpScratch = packetCodec.decodeBeginRenderPass(rpView, 0, scratch.beginRenderPass);
  assert.equal(rpScratch, scratch.beginRenderPass);
  assert.deepEqual(rpScratch, rpFresh);
  assert.equal(rpFresh.colors.length, 1);
  assert.equal(rpFresh.colors[0].textureId, 55);
  assert.equal(rpFresh.colors[0].loadOp, 'clear');
  assert.equal(rpFresh.colors[0].storeOp, 'store');
  assert.equal(rpFresh.colors[0].view.format, 'rgba8unorm');
  assert.equal(rpFresh.depthStencil.textureId, 66);

  // Blend constants NaN/Infinity/-0 sanitization
  const bcView = new DataView(new ArrayBuffer(16));
  bcView.setFloat32(0, Number.NaN, true);
  bcView.setFloat32(4, Number.POSITIVE_INFINITY, true);
  bcView.setFloat32(8, -0, true);
  bcView.setFloat32(12, 0.5, true);
  const bc = packetCodec.decodeBlendConstantsPacket(bcView, 0, scratch.blendConstants);
  assert.equal(Object.is(bc.r, 0), true);
  assert.equal(Object.is(bc.g, 0), true);
  assert.equal(Object.is(bc.b, 0), true);
  assert.equal(bc.a, 0.5);

  // Descriptor normalizer sanity checks (sampler + render pass attachments)
  const sanitizedSampler = packetCodec.sanitizeSamplerDescriptor({
    magFilter: 'nearest',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    lodMinClamp: -5,
    lodMaxClamp: Number.NaN,
    maxAnisotropy: 16,
    compare: 'undefined',
  });
  assert.equal(sanitizedSampler.lodMinClamp, 0);
  assert.equal(sanitizedSampler.lodMaxClamp, 32);
  assert.equal(sanitizedSampler.maxAnisotropy, 1);
  assert.equal('compare' in sanitizedSampler, false);

  const rpSan = packetCodec.sanitizeRenderPassAttachments({
    colorAttachments: [
      { view: { width: 1280, height: 720 }, loadOp: 'clear', storeOp: 'store', clearValue: { r: Number.NaN, g: 0, b: 0, a: 1 } },
    ],
    depthStencilAttachment: {
      view: { width: 1280, height: 720, format: 'depth32float' },
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
      depthClearValue: 2.5,
      stencilLoadOp: 'clear',
      stencilStoreOp: 'store',
    },
  });
  assert.equal(rpSan.sanitizedCount >= 3, true);
  assert.equal(rpSan.descriptor.colorAttachments[0].clearValue.r, 0);
  assert.equal(rpSan.descriptor.depthStencilAttachment.depthClearValue, 1);
  assert.equal('stencilLoadOp' in rpSan.descriptor.depthStencilAttachment, false);
});

// ---------------------------------------------------------------------------
// 4. Exact re-export parity on render_state_packets.js
// ---------------------------------------------------------------------------

test('#2295 render_state_packets.js re-exports every extracted symbol with direct reference identity', () => {
  const enumReExports = [
    'GPU_BUFFER_USAGE_INDEX',
    'GPU_BUFFER_USAGE_INDIRECT',
    'DEFAULT_ENTRY_POINTS',
    'DEPTH_TEXTURE_FORMATS',
    'BLENDABLE_CORE_FORMATS',
    'VERTEX_FORMAT_BYTE_SIZES',
    'V2_OPCODES',
    'OPCODE_COPY_TEXTURE',
    'COPY_TEXTURE_PAYLOAD_BYTES',
    'OPCODE_CLEAR_TEXTURE',
    'CLEAR_TEXTURE_PAYLOAD_BYTES',
    'SWAPCHAIN_TEXTURE_ID',
    'BINDING_ARRAYS_LAYOUT_FLAG',
    'BINDING_ARRAYS_BG_FLAG',
    'RT_ARENA_GROUP_INDEX',
    'RT_ARENA_BINDING_MIN',
    'RT_ARENA_BINDING_MAX',
    'TEXTURE_FORMAT_NAMES',
    'TEXTURE_DIMENSION_NAMES',
    'VERTEX_FORMAT_NAMES',
    'BLEND_FACTOR_NAMES',
    'BLEND_OPERATION_NAMES',
    'COMPARE_FUNCTION_NAMES',
    'STENCIL_OPERATION_NAMES',
    'CULL_MODE_NAMES',
    'FRONT_FACE_NAMES',
    'PRIMITIVE_TOPOLOGY_NAMES',
    'INDEX_FORMAT_NAMES',
    'VERTEX_STEP_MODE_NAMES',
    'LOAD_OP_NAMES',
    'STORE_OP_NAMES',
    'TEXTURE_ASPECT_NAMES',
    'VIEW_DIMENSION_NAMES',
    'getMaxComputeWorkgroupsPerDimension',
    'deviceHasFeature',
    'isBcCompressedFormat',
    'isSrgbTextureFormat',
    'getSrgbSiblingFormat',
    'isViewFormatCompatible',
    'resolveCompatibleViewFormats',
    'hasDepthAspect',
    'hasStencilAspect',
    'isDepthOrStencilTextureFormat',
    'isFloat32TextureFormat',
    'isIntegerTextureFormat',
    'isBlendableTextureFormat',
    'isStorageBindingSupported',
    'resolveStorageTextureFormat',
    'isRenderAttachmentSupported',
    'isMultisampleSupported',
    'resolveTextureSampleType',
    'resolveEffectiveViewFormat',
    'isTextureSampleTypeCompatible',
    'isStorageAccessCompatible',
    'computeMaxMipLevels',
  ];

  for (const key of enumReExports) {
    assert.ok(key in renderState, `render_state_packets.js must export ${key}`);
    assert.equal(renderState[key], enumTables[key], `render_state_packets.${key} must === wgpu_enum_tables.${key}`);
  }

  const codecReExports = [
    'createRenderStateScratch',
    'decodeViewportPacket',
    'decodeScissorPacket',
    'decodeBlendConstantsPacket',
    'decodeStencilRefPacket',
    'decodePrimitiveTopologyPacket',
    'decodeBlendComponent',
    'decodeStencilFace',
    'decodeSetBindGroup2Packet',
    'decodeSampler2Packet',
    'decodeRenderPipelineKey',
    'decodeBeginRenderPass',
    'decodeTextureViewDesc',
    'decodeBindGroupLayoutEntry',
    'decodeCreateTexture2',
    'decodeCopyTexturePacket',
    'decodeClearTexturePacket',
    'clampViewportToTarget',
    'clampScissorToTarget',
    'sanitizeTextureDescriptor',
    'sanitizeColorTargetBlendState',
    'sanitizeRenderPassAttachments',
    'sanitizeSamplerDescriptor',
    'validateIndirectCommand',
    'validateComputeDispatch',
    'validateVertexBufferLayouts',
  ];

  for (const key of codecReExports) {
    assert.ok(key in renderState, `render_state_packets.js must export ${key}`);
    assert.equal(
      renderState[key],
      packetCodec[key],
      `render_state_packets.${key} must === render_pass_packet_codec.${key}`
    );
  }

  // Own exports remaining in render_state_packets.js
  for (const ownKey of [
    'RenderStatePackets',
    'installRenderStatePackets',
    'resolveShaderEntryPoint',
    'findWgslStageEntryPoints',
    'parseWgslFragmentOutputLocations',
    'parseWgslGroup0Bindings',
    'isExplicitLayoutCompatibleWithWgsl',
  ]) {
    assert.equal(typeof renderState[ownKey], 'function', `render_state_packets.${ownKey} must be a function`);
  }
});
