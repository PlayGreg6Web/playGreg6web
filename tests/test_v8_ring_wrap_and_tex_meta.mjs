import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
// Spy on bind_group_layout_guards BEFORE loading render_state_packets / entry_resolver so
// getLayoutGuards() picks up the instrumented wrapper.
const rawLayoutGuards = require('../web/workers/bind_group_layout_guards.js');
let evalDimCalls = 0;
globalThis.PlayGta6BindGroupLayoutGuards = {
  ...rawLayoutGuards,
  evaluateViewDimensionCompatibility(...args) {
    evalDimCalls += 1;
    return rawLayoutGuards.evaluateViewDimensionCompatibility(...args);
  },
};

const { GpuRingBuffer } = require('../web/workers/gpu_ring.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { RenderStatePackets } = require('../web/workers/render_state_packets.js');
const entryResolver = require('../web/workers/bind_group_v2_entry_resolver.js');
const enums = require('../web/workers/wgpu_enum_tables.js');

const {
  resolveTextureViewBindGroupEntry,
  createBindGroupEntryCtxScratch,
  createBindGroupEntryOutScratch,
  resetBindGroupEntryOut,
} = entryResolver;
const {
  GPU_TEXTURE_USAGE_TEXTURE_BINDING,
  GPU_TEXTURE_USAGE_STORAGE_BINDING,
  EMPTY_TEXTURE_VIEW_DESC,
} = enums;

function makePacket(opcode, payloadBytes, fillByte) {
  const buf = new Uint8Array(8 + payloadBytes);
  const dv = new DataView(buf.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, 0, true);
  dv.setUint32(4, payloadBytes, true);
  for (let i = 0; i < payloadBytes; i++) buf[8 + i] = (fillByte + i) & 0xff;
  return buf;
}

function makeInstrumentedTexture(props, desc = null) {
  const counts = Object.create(null);
  const tracked = [
    'width', 'height', 'depthOrArrayLayers', 'mipLevelCount',
    'sampleCount', 'format', 'usage', 'dimension', 'desc',
  ];
  const obj = {
    destroyed: false,
    createView(vDesc) { return { __viewOf: obj, vDesc: vDesc || null }; },
  };
  for (const key of tracked) {
    Object.defineProperty(obj, key, {
      enumerable: true,
      configurable: true,
      get() {
        counts[key] = (counts[key] || 0) + 1;
        return key === 'desc' ? desc : props[key];
      },
    });
  }
  const totalGetterCalls = () => Object.values(counts).reduce((a, b) => a + b, 0);
  return { texture: obj, counts, totalGetterCalls };
}

function makeBindGroupEntryBytes({ swizzleCode = 0, viewDescWords = [0, 0, 0, 0] } = {}) {
  const buf = new ArrayBuffer(48);
  const dv = new DataView(buf);
  dv.setUint16(14, swizzleCode, true);
  dv.setUint32(32, viewDescWords[0] >>> 0, true);
  dv.setUint32(36, viewDescWords[1] >>> 0, true);
  dv.setUint32(40, viewDescWords[2] >>> 0, true);
  dv.setUint32(44, viewDescWords[3] >>> 0, true);
  return dv;
}

function makeResolverHandler({ texturesMap, textureMetaMap, deviceFeatures = [] } = {}) {
  const warnings = [];
  const seenWarningKeys = new Set();
  const featureSet = new Set(deviceFeatures);
  let resolveTexFormatCalls = 0;
  let texViewCalls = 0;
  let metaGetCalls = 0;
  let texGetCalls = 0;
  const handler = {
    device: { features: featureSet },
    textureMeta: { get(id) { metaGetCalls += 1; return textureMetaMap.get(id); } },
    processor: { textures: { get(id) { texGetCalls += 1; return texturesMap.get(id); } } },
    _seenWarningKeys: seenWarningKeys,
    _packetError: null,
    telemetry: {
      missingResourceFallbacks: 0,
      bindGroupKindMismatches: 0,
      unfilterableFloatFallbacks: 0,
      viewDimCoercions: 0,
      bindGroupValidationFallbackReasons: {},
    },
    _resolveTextureFormat() {
      resolveTexFormatCalls += 1;
      throw new Error('resolveTextureViewBindGroupEntry should not call _resolveTextureFormat');
    },
    _resolveActualTextureDimension(texture, meta) {
      return RenderStatePackets.prototype._resolveActualTextureDimension.call(this, texture, meta);
    },
    _resolveStorageFormat(fmt) {
      return { supportsStorageBinding: true, storageFormat: fmt, needsLinearSiblingView: false };
    },
    _textureView(resourceId, desc) {
      texViewCalls += 1;
      return { __tag: 'real-view', resourceId, desc };
    },
    _dummyResource(layoutEntry) { return { __tag: 'dummy', layoutEntry }; },
    _fallbackResourceForLayoutEntry(layoutEntry) { return { __tag: 'fallback', layoutEntry }; },
    _recordTelemetryWarningOnce(key, message) {
      if (seenWarningKeys.has(key)) return;
      seenWarningKeys.add(key);
      warnings.push({ key, message });
    },
  };
  return {
    handler,
    warnings,
    seenWarningKeys,
    getCounts: () => ({ resolveTexFormatCalls, texViewCalls, metaGetCalls, texGetCalls }),
  };
}

test('WgpuCommandProcessor enables stopAtWrap:true and drains multi-packet wrap seam zero-copy in one drainRing', () => {
  const proc = new WgpuCommandProcessor();
  assert.equal(proc._zeroAllocDrainOpts.reuseResult, true);
  assert.equal(proc._zeroAllocDrainOpts.directView, true);
  assert.equal(proc._zeroAllocDrainOpts.stopAtWrap, true);

  const ring = GpuRingBuffer.create(512);
  proc.attachRing(ring);
  proc.device = {};
  proc.ctx = {};

  // Advance cursor to offset 384 (128 bytes left before 512B wrap).
  assert.equal(ring.writeBytes(makePacket(OPCODES.NOP, 376, 1)), true);
  ring.drainBatchZeroAlloc(() => {}, { reuseResult: true, directView: true });
  assert.equal(ring.availableBytes(), 0);

  // 3 pre-wrap packets (108B) + 1 straddling packet (48B) + 3 post-wrap packets (120B).
  const expectedPackets = [
    makePacket(OPCODES.NOP, 28, 0x10),
    makePacket(OPCODES.NOP, 28, 0x20),
    makePacket(OPCODES.NOP, 28, 0x30),
    makePacket(OPCODES.NOP, 40, 0x40),
    makePacket(OPCODES.NOP, 32, 0x50),
    makePacket(OPCODES.NOP, 32, 0x60),
    makePacket(OPCODES.NOP, 32, 0x70),
  ];
  const expectedAll = new Uint8Array(expectedPackets.reduce((n, p) => n + p.byteLength, 0));
  let pos = 0;
  for (const p of expectedPackets) {
    assert.equal(ring.writeBytes(p), true);
    expectedAll.set(p, pos);
    pos += p.byteLength;
  }

  const wrapCopyCalls = [];
  const origCopy = ring._copyWrappedToScratch.bind(ring);
  ring._copyWrappedToScratch = (startOffset, byteLength) => {
    wrapCopyCalls.push({ startOffset, byteLength });
    return origCopy(startOffset, byteLength);
  };

  const receivedChunks = [];
  const spanMeta = [];
  proc._onZeroAllocDrainSpan = (bytesView, byteOffset, byteLength, span) => {
    proc._zeroAllocDrainSpanBytes = byteLength;
    receivedChunks.push(bytesView.slice(byteOffset, byteOffset + byteLength));
    spanMeta.push({ byteLength, packets: span.packets, wrapped: span.wrapped, zeroCopy: span.zeroCopy });
  };

  const drainRes = proc.drainRing();

  // Single drainRing() immediately drains pre-wrap, straddling, and post-wrap batches with 0 bytes left.
  assert.equal(ring.availableBytes(), 0);
  assert.equal(drainRes.bytesDrained, expectedAll.byteLength);
  assert.equal(spanMeta.length, 3);
  assert.deepEqual(spanMeta[0], { byteLength: 108, packets: 3, wrapped: false, zeroCopy: true });
  assert.deepEqual(spanMeta[1], { byteLength: 48, packets: 1, wrapped: true, zeroCopy: false });
  assert.deepEqual(spanMeta[2], { byteLength: 120, packets: 3, wrapped: false, zeroCopy: true });

  // _copyWrappedToScratch called ONLY ONCE for the single 48B straddling packet.
  assert.equal(wrapCopyCalls.length, 1);
  assert.equal(wrapCopyCalls[0].byteLength, 48);

  const actualAll = new Uint8Array(receivedChunks.reduce((n, c) => n + c.byteLength, 0));
  let outPos = 0;
  for (const c of receivedChunks) { actualAll.set(c, outPos); outPos += c.byteLength; }
  assert.deepEqual(actualAll, expectedAll);
});

test('GpuRingBuffer._copyWrappedToScratch preserves byte parity across <=64B, unaligned 65-256B, and >256B splits', () => {
  const cases = [
    [512, 439, 73, 119],   // both 65..256 unaligned
    [512, 499, 13, 97],    // <=64 first, 65..256 second
    [512, 381, 131, 19],   // 65..256 unaligned first, <=64 second
    [1024, 701, 323, 300], // both >256 unaligned
  ];
  for (const [cap, startOffset, firstLen, secondLen] of cases) {
    const ring = GpuRingBuffer.create(cap);
    const totalLen = firstLen + secondLen;
    for (let i = 0; i < cap; i++) ring._data[i] = ((i * 37) ^ (i >>> 3) ^ 0xa5) & 0xff;
    const expected = new Uint8Array(totalLen);
    for (let i = 0; i < firstLen; i++) expected[i] = ring._data[startOffset + i];
    for (let i = 0; i < secondLen; i++) expected[firstLen + i] = ring._data[i];
    const scratch = ring._copyWrappedToScratch(startOffset, totalLen);
    assert.deepEqual(scratch.subarray(0, totalLen), expected);
  }
});

test('_resolveTextureMetaFull and _resolveActualTextureDimension make 0 WebIDL getter calls when meta is populated', () => {
  const texMap = new Map();
  const handler = new RenderStatePackets({ textures: texMap });
  const { texture, counts, totalGetterCalls } = makeInstrumentedTexture(
    {
      width: 1920, height: 1080, depthOrArrayLayers: 2, mipLevelCount: 5,
      sampleCount: 1, format: 'rgba16float', usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING, dimension: '2d',
    },
    { sampleCount: 1, format: 'rgba16float', usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING, dimension: '2d' }
  );
  texMap.set(42, texture);
  handler.textureMeta.set(42, {
    width: 1920, height: 1080, depthOrArrayLayers: 2, mipLevelCount: 5,
    sampleCount: 1, format: 'rgba16float', usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING, dimension: '2d',
  });

  const scratch = {};
  const full = handler._resolveTextureMetaFull(42, scratch);
  assert.equal(full, scratch);
  assert.equal(full.width, 1920);
  assert.equal(full.height, 1080);
  assert.equal(full.depthOrArrayLayers, 2);
  assert.equal(full.mipLevelCount, 5);
  assert.equal(full.sampleCount, 1);
  assert.equal(full.format, 'rgba16float');
  assert.equal(full.usage, GPU_TEXTURE_USAGE_TEXTURE_BINDING);
  assert.equal(full.dimension, '2d');
  assert.equal(totalGetterCalls(), 0, `expected 0 WebIDL getter calls, got ${JSON.stringify(counts)}`);

  assert.equal(handler._resolveActualTextureDimension(texture, handler.textureMeta.get(42)), '2d');
  assert.equal(totalGetterCalls(), 0);
});

test('_resolveTextureMetaFull and _resolveActualTextureDimension fall back cleanly with at most 1 getter call per missing field', () => {
  const texMap = new Map();
  const handler = new RenderStatePackets({ textures: texMap });

  const fullFallback = makeInstrumentedTexture(
    {
      width: 512, height: 256, depthOrArrayLayers: 4, mipLevelCount: 3,
      sampleCount: undefined, format: 'bgra8unorm', usage: 0x10, dimension: '2d',
    },
    { sampleCount: 4, dimension: '2d' }
  );
  texMap.set(7, fullFallback.texture);
  const res1 = handler._resolveTextureMetaFull(7);
  assert.equal(res1.width, 512);
  assert.equal(res1.height, 256);
  assert.equal(res1.depthOrArrayLayers, 4);
  assert.equal(res1.mipLevelCount, 3);
  assert.equal(res1.sampleCount, 4);
  assert.equal(res1.format, 'bgra8unorm');
  assert.equal(res1.usage, 0x10);
  assert.equal(res1.dimension, '2d');
  for (const [prop, cnt] of Object.entries(fullFallback.counts)) {
    assert.equal(cnt, 1, `expected single read for ${prop}, got ${cnt}`);
  }

  // Partial meta: usage:0 must be preserved without falling back to texture.usage.
  const partialFallback = makeInstrumentedTexture({
    width: 64, height: 64, depthOrArrayLayers: 1, mipLevelCount: 2,
    sampleCount: 1, format: 'rgba8unorm', usage: 0xff, dimension: '2d',
  });
  texMap.set(8, partialFallback.texture);
  handler.textureMeta.set(8, { width: 64, height: 64, format: 'rgba8unorm', usage: 0, dimension: '2d' });
  const res2 = handler._resolveTextureMetaFull(8);
  assert.equal(res2.usage, 0);
  assert.equal(res2.mipLevelCount, 2);
  assert.equal(res2.sampleCount, 1);
  assert.equal(partialFallback.counts.width || 0, 0);
  assert.equal(partialFallback.counts.height || 0, 0);
  assert.equal(partialFallback.counts.format || 0, 0);
  assert.equal(partialFallback.counts.usage || 0, 0);
  assert.equal(partialFallback.counts.dimension || 0, 0);
  assert.equal(partialFallback.counts.mipLevelCount, 1);
  assert.equal(partialFallback.counts.sampleCount, 1);

  const descOnly = makeInstrumentedTexture({ dimension: undefined }, { dimension: '3d' });
  assert.equal(handler._resolveActualTextureDimension(descOnly.texture, null), '3d');
  assert.equal(descOnly.counts.dimension, 1);
  assert.equal(descOnly.counts.desc, 1);
  assert.equal(handler._resolveActualTextureDimension(null, null), null);
});

test('resolveTextureViewBindGroupEntry trivial-2D fast path does 1 Map lookup, 0 WebIDL reads, and skips evaluateViewDimensionCompatibility', () => {
  const { texture, counts, totalGetterCalls } = makeInstrumentedTexture({
    width: 256, height: 256, depthOrArrayLayers: 1, mipLevelCount: 1,
    sampleCount: 1, format: 'rgba8unorm', usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING, dimension: '2d',
  });
  const texturesMap = new Map([[10, texture]]);
  const textureMetaMap = new Map([[10, {
    width: 256, height: 256, depthOrArrayLayers: 1, mipLevelCount: 1,
    sampleCount: 1, format: 'rgba8unorm', usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING, dimension: '2d',
  }]]);
  const { handler, getCounts } = makeResolverHandler({ texturesMap, textureMetaMap });
  const evalBefore = evalDimCalls;

  const ctx = createBindGroupEntryCtxScratch();
  const out = createBindGroupEntryOutScratch();
  resetBindGroupEntryOut(out);
  ctx.handler = handler;
  ctx.view = makeBindGroupEntryBytes();
  ctx.o = 0;
  ctx.id = 1;
  ctx.layoutId = 2;
  ctx.binding = 3;
  ctx.effectiveBinding = 3;
  ctx.resourceId = 10;
  ctx.layoutEntry = { binding: 3, texture: { sampleType: 'float', viewDimension: '2d', multisampled: false } };
  ctx.kindMismatch = false;
  ctx.scratchViewDesc = {};
  ctx.sampleTypeNonIntegers = [];
  ctx.sampleTypeNonIntPool = [];

  resolveTextureViewBindGroupEntry(ctx, out);

  assert.equal(out.entryUsedDummy, false);
  assert.equal(out.entryUsedTwin, false);
  assert.equal(out.realResource, out.entryResource);
  assert.equal(out.entryResource.__tag, 'real-view');
  assert.equal(out.textureFormat, 'rgba8unorm');
  assert.equal(out.textureViewDimension, '2d');
  assert.equal(out.textureViewDescUsed, EMPTY_TEXTURE_VIEW_DESC);
  assert.equal(ctx.sampleTypeNonIntegers.length, 1);
  assert.equal(ctx.sampleTypeNonIntegers[0].format, 'rgba8unorm');

  const c = getCounts();
  assert.equal(c.metaGetCalls, 1);
  assert.equal(c.texGetCalls, 1);
  assert.equal(c.resolveTexFormatCalls, 0);
  assert.equal(c.texViewCalls, 1);
  assert.equal(evalDimCalls - evalBefore, 0);
  assert.equal(totalGetterCalls(), 0, `expected 0 WebIDL getter calls, got ${JSON.stringify(counts)}`);
});

test('resolveTextureViewBindGroupEntry keeps exact full path for depth, norm16/twin, uint, float32, swizzle, MSAA, array, storage, and warning gating', () => {
  const makeTex = () => ({ destroyed: false, createView: () => ({ __v: true }) });
  const texturesMap = new Map([1, 2, 3, 4, 5, 6, 7, 8, 9].map((id) => [id, makeTex()]));
  const textureMetaMap = new Map([
    [1, { format: 'depth24plus-stencil8', dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING }],
    [2, { format: 'r16unorm', dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING }],
    [3, { format: 'r32uint', dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING }],
    [4, { format: 'rgba32float', dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING }],
    [5, { format: 'rgba8unorm', dimension: '2d', depthOrArrayLayers: 1, sampleCount: 4, usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING }],
    [6, { format: 'rgba8unorm', dimension: '2d', depthOrArrayLayers: 4, sampleCount: 1, usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING }],
    [7, { format: 'rgba8unorm', dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, usage: GPU_TEXTURE_USAGE_STORAGE_BINDING }],
    [8, { format: 'rgba8unorm', dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, usage: 0 }],
    [9, { format: 'rgba8unorm', dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING }],
  ]);

  let twinCalls = 0;
  const textureTwins = {
    canCreateTwinForFormat(texFmt, effFmt, expType) {
      return (texFmt === 'r16unorm' || effFmt === 'r32uint') && expType === 'float';
    },
    getOrCreateTwinView(resourceId) {
      twinCalls += 1;
      return { view: { __tag: 'twin-view', resourceId, destroyed: false }, format: 'rgba16float', sampleType: 'float' };
    },
    markTextureWritten() {},
  };

  const { handler } = makeResolverHandler({ texturesMap, textureMetaMap });
  const runCase = (resourceId, layoutEntry, opts = {}) => {
    const ctx = createBindGroupEntryCtxScratch();
    const out = createBindGroupEntryOutScratch();
    resetBindGroupEntryOut(out);
    ctx.handler = handler;
    ctx.view = makeBindGroupEntryBytes(opts);
    ctx.o = 0; ctx.id = 10; ctx.layoutId = 20; ctx.binding = 0; ctx.effectiveBinding = 0;
    ctx.resourceId = resourceId;
    ctx.layoutEntry = layoutEntry;
    ctx.kindMismatch = false;
    ctx.scratchViewDesc = {};
    ctx.textureTwins = opts.noTwins ? null : textureTwins;
    ctx.sampleTypeNonIntegers = opts.nonIntList || null;
    ctx.sampleTypeNonIntPool = opts.nonIntList ? [] : null;
    resolveTextureViewBindGroupEntry(ctx, out);
    return { ctx, out };
  };

  // 1) Depth-stencil -> coerces aspect to depth-only on full path.
  const dRes = runCase(1, { texture: { sampleType: 'depth', viewDimension: '2d' } });
  assert.equal(dRes.out.entryUsedDummy, false);
  assert.equal(dRes.out.textureViewDescUsed.aspect, 'depth-only');
  assert.equal(dRes.out.textureFormat, 'depth24plus');

  // 2) norm16 (r16unorm) bound as float -> takes full path and acquires twin.
  const n16Res = runCase(2, { texture: { sampleType: 'float', viewDimension: '2d' } });
  assert.equal(n16Res.out.entryUsedTwin, true);
  assert.equal(n16Res.out.entryResource.__tag, 'twin-view');
  assert.equal(twinCalls, 1);

  // 3) r32uint as float without twins -> dummy + sampleTypeDummies; as uint -> fast path.
  const u32Mismatch = runCase(3, { texture: { sampleType: 'float', viewDimension: '2d' } }, { noTwins: true });
  assert.equal(u32Mismatch.out.entryUsedDummy, true);
  assert.equal(u32Mismatch.ctx.sampleTypeDummies.length, 1);
  const nonInts = [];
  const evalBeforeUint = evalDimCalls;
  const u32Match = runCase(3, { texture: { sampleType: 'uint', viewDimension: '2d' } }, { nonIntList: nonInts });
  assert.equal(u32Match.out.entryUsedDummy, false);
  assert.equal(u32Match.out.entryResource.__tag, 'real-view');
  assert.equal(evalDimCalls, evalBeforeUint);
  assert.equal(nonInts.length, 0);

  // 4) rgba32float as float without float32-filterable -> unfilterableFloatFallbacks.
  const f32Res = runCase(4, { texture: { sampleType: 'float', viewDimension: '2d' } });
  assert.equal(f32Res.out.entryUsedDummy, true);
  assert.equal(handler.telemetry.unfilterableFloatFallbacks, 1);

  // 5) MSAA 4x -> mismatch vs non-multisampled, valid for multisampled.
  assert.equal(runCase(5, { texture: { sampleType: 'float', viewDimension: '2d', multisampled: false } }).out.entryUsedDummy, true);
  const msaaOk = runCase(5, { texture: { sampleType: 'float', viewDimension: '2d', multisampled: true } });
  assert.equal(msaaOk.out.entryUsedDummy, false);
  assert.equal(msaaOk.out.textureMultisampled, true);

  // 6) 2D array & non-identity swizzle -> run full path & call evaluateViewDimensionCompatibility.
  const evalBeforeArr = evalDimCalls;
  const arrRes = runCase(6, { texture: { sampleType: 'float', viewDimension: '2d-array' } });
  assert.equal(arrRes.out.entryUsedDummy, false);
  assert.equal(arrRes.out.textureViewDimension, '2d-array');
  assert.equal(evalDimCalls - evalBeforeArr, 1);

  const evalBeforeSwz = evalDimCalls;
  const swzRes = runCase(9, { texture: { sampleType: 'float', viewDimension: '2d' } }, { swizzleCode: 0x0688 });
  assert.equal(swzRes.out.entryUsedDummy, false);
  assert.equal(evalDimCalls - evalBeforeSwz, 1);

  // 7) Storage texture -> takes storage branch cleanly.
  const stRes = runCase(7, { storageTexture: { format: 'rgba8unorm', viewDimension: '2d', access: 'write-only' } });
  assert.equal(stRes.out.entryUsedDummy, false);
  assert.deepEqual(stRes.ctx.writableStorageTexIds, [7]);

  // 8) Usage mismatch + warning gating: second call skips _recordTelemetryWarningOnce.
  let warnCalls = 0;
  const origWarn = handler._recordTelemetryWarningOnce.bind(handler);
  handler._recordTelemetryWarningOnce = (k, m) => { warnCalls += 1; return origWarn(k, m); };
  assert.equal(runCase(8, { texture: { sampleType: 'float', viewDimension: '2d' } }).out.entryUsedDummy, true);
  assert.equal(runCase(8, { texture: { sampleType: 'float', viewDimension: '2d' } }).out.entryUsedDummy, true);
  assert.equal(warnCalls, 1);
});
