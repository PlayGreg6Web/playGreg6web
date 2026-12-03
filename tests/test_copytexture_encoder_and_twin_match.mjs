// Unit tests for:
//   Fix 1: Eliminate `[CommandEncoder] is already finished` errors in CopyTexture (opcode 62),
//          detile compute passes, and post-submitSplit / mid-frame submit-chunk encoder paths.
//   Fix 2: Strict `expectedSampleType` matching for texture twins (eliminates R32Float -> Depth
//          and Depth32Float -> Float mismatches in entry resolver and auto-layout remap picker).

import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const fallbackRes = require('../web/workers/bind_group_fallback_resources.js');
const entryResolver = require('../web/workers/bind_group_v2_entry_resolver.js');
const remapPicker = require('../web/workers/bind_group_remap_picker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const { TextureTwinManager } = require('../web/workers/wgpu_texture_twins.js');

const OPCODE_SUBMIT_SPLIT = 58;
const OPCODE_COPY_TEXTURE = 62;
const COPY_TEXTURE_FLAG_TRANSCODE = 1;

function createStrictMockGpu({ features = [] } = {}) {
  const encoders = [];
  const submitted = [];
  const validationErrors = [];
  const featureSet = new Set(features);

  function assertOpenEncoder(enc, opName) {
    if (enc.finished) {
      const msg = `[CommandEncoder #${enc.id}] is already finished during ${opName}`;
      validationErrors.push(msg);
      throw new Error(msg);
    }
  }

  function makeEncoder() {
    const enc = {
      id: encoders.length + 1,
      finished: false,
      ops: [],
      beginRenderPass(desc) {
        assertOpenEncoder(enc, 'beginRenderPass');
        enc.ops.push({ op: 'beginRenderPass', desc });
        return {
          setPipeline() {},
          setBindGroup() {},
          setVertexBuffer() {},
          setIndexBuffer() {},
          setViewport() {},
          setScissorRect() {},
          setBlendConstant() {},
          setStencilReference() {},
          draw() {},
          drawIndexed() {},
          end() {
            enc.ops.push({ op: 'endRenderPass' });
          },
        };
      },
      beginComputePass(desc) {
        assertOpenEncoder(enc, 'beginComputePass');
        enc.ops.push({ op: 'beginComputePass', desc });
        return {
          setPipeline() {},
          setBindGroup() {},
          dispatchWorkgroups(x, y, z) {
            enc.ops.push({ op: 'dispatchWorkgroups', x, y, z });
          },
          end() {
            enc.ops.push({ op: 'endComputePass' });
          },
        };
      },
      copyTextureToTexture(src, dst, extent) {
        assertOpenEncoder(enc, 'copyTextureToTexture');
        enc.ops.push({ op: 'copyTextureToTexture', src, dst, extent });
      },
      copyTextureToBuffer(src, dst, extent) {
        assertOpenEncoder(enc, 'copyTextureToBuffer');
        enc.ops.push({ op: 'copyTextureToBuffer', src, dst, extent });
      },
      copyBufferToTexture(src, dst, extent) {
        assertOpenEncoder(enc, 'copyBufferToTexture');
        enc.ops.push({ op: 'copyBufferToTexture', src, dst, extent });
      },
      copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
        assertOpenEncoder(enc, 'copyBufferToBuffer');
        enc.ops.push({ op: 'copyBufferToBuffer', src, srcOff, dst, dstOff, size });
      },
      finish() {
        assertOpenEncoder(enc, 'finish');
        enc.finished = true;
        return { encoderId: enc.id, ops: enc.ops };
      },
    };
    encoders.push(enc);
    return enc;
  }

  let nextTexId = 1;
  let nextViewId = 1;
  let nextBufId = 1;
  let nextBgId = 1;

  const device = {
    features: featureSet,
    limits: {
      maxBindGroups: 4,
      maxBufferSize: 256 * 1024 * 1024,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    createCommandEncoder: makeEncoder,
    createBuffer(desc) {
      return {
        id: nextBufId++,
        size: desc.size,
        usage: desc.usage,
        desc,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createTexture(desc) {
      const size = desc.size || {};
      const tex = {
        id: nextTexId++,
        format: desc.format,
        dimension: desc.dimension || '2d',
        width: size.width || 1,
        height: size.height || 1,
        depthOrArrayLayers: size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        usage: desc.usage || 0,
        desc,
        destroyed: false,
        createView(viewDesc = {}) {
          return {
            id: nextViewId++,
            texture: tex,
            format: (viewDesc && viewDesc.format) || desc.format,
            viewDesc,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc = {}) {
      return { kind: 'GPUSampler', desc, destroyed: false };
    },
    createShaderModule(desc) {
      return { desc };
    },
    createBindGroupLayout(desc) {
      return { desc, entries: desc.entries || [] };
    },
    createPipelineLayout(desc) {
      return { desc };
    },
    createRenderPipeline(desc) {
      return { desc, destroyed: false };
    },
    createComputePipeline(desc) {
      return { desc, destroyed: false };
    },
    createBindGroup(desc) {
      return { id: nextBgId++, desc, layout: desc.layout, entries: desc.entries, destroyed: false };
    },
    queue: {
      submit(cbs) {
        submitted.push(...cbs);
      },
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
  };

  const swapchainView = { kind: 'swapchainView', destroyed: false };
  const swapchainTexture = {
    width: 64,
    height: 64,
    format: 'bgra8unorm',
    createView: () => swapchainView,
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => swapchainTexture,
    canvas: { width: 64, height: 64 },
  };

  return { device, ctx, encoders, submitted, validationErrors };
}

function writePacketHeader(view, offset, opcode, payloadBytes) {
  view.setUint16(offset, opcode, true);
  view.setUint16(offset + 2, 0, true);
  view.setUint32(offset + 4, payloadBytes, true);
}

function buildCopyTexturePacket(fields) {
  const buf = new ArrayBuffer(8 + 56);
  const view = new DataView(buf);
  writePacketHeader(view, 0, OPCODE_COPY_TEXTURE, 56);
  const o = 8;
  view.setUint32(o + 0, fields.dstId, true);
  view.setUint32(o + 4, fields.srcId, true);
  view.setUint32(o + 8, fields.dstMip || 0, true);
  view.setUint32(o + 12, fields.srcMip || 0, true);
  view.setUint32(o + 16, fields.dstX || 0, true);
  view.setUint32(o + 20, fields.dstY || 0, true);
  view.setUint32(o + 24, fields.dstZ || 0, true);
  view.setUint32(o + 28, fields.srcX || 0, true);
  view.setUint32(o + 32, fields.srcY || 0, true);
  view.setUint32(o + 36, fields.srcZ || 0, true);
  view.setUint32(o + 40, fields.width, true);
  view.setUint32(o + 44, fields.height, true);
  view.setUint32(o + 48, fields.depthOrArrayLayers || 1, true);
  view.setUint32(o + 52, fields.reserved || 0, true);
  return new Uint8Array(buf);
}

function buildSimplePacket(opcode, payloadBytes = 0, fillFn = null) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  writePacketHeader(view, 0, opcode, payloadBytes);
  if (fillFn) fillFn(view, 8);
  return new Uint8Array(buf);
}

function concatBytes(...chunks) {
  const total = chunks.reduce((s, c) => s + c.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

function registerTestTexture(processor, id, format, width = 16, height = 16, usage = 0x1f) {
  const tex = processor.device.createTexture({
    dimension: '2d',
    size: { width, height, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    sampleCount: 1,
    format,
    usage,
  });
  processor.textures.set(id, tex);
  processor._textureMeta.set(id, {
    width,
    height,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format,
    usage,
  });
  return tex;
}

// ============================================================================
// Fix 1 tests: CopyTexture & detile live-encoder resolution across splits
// ============================================================================

test('Fix 1: coalesced intermediate Present CopyTexture after mid-frame submit split encodes onto NEW encoder', () => {
  const gpu = createStrictMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    requireNonBlackFrame: false,
  });
  // Trigger a mid-frame submit chunk split after every 1 ended pass!
  processor._submitChunkMaxPasses = 1;

  const srcTex = registerTestTexture(processor, 10, 'rgba8unorm', 16, 16);
  const dstTex = registerTestTexture(processor, 11, 'rgba8unorm', 16, 16);
  const cp = gpu.device.createComputePipeline({ label: 'cp1' });
  processor.computePipelines.set(1, cp);

  // Build Frame 1: compute dispatch -> CopyTexture (causes _endPresentActivePass to split encoder!) -> Present
  // Build Frame 2: Present (so Frame 1 is executed via coalesceIntermediatePresent with coalescePresents: true)
  const frame1 = concatBytes(
    buildSimplePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 1, true)),
    buildSimplePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => {
      v.setUint32(o, 1, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 1, true);
    }),
    buildCopyTexturePacket({ dstId: 11, srcId: 10, width: 16, height: 16 }),
    buildSimplePacket(OPCODES.PRESENT, 0)
  );
  const frame2 = concatBytes(buildSimplePacket(OPCODES.PRESENT, 0));
  const stream = concatBytes(frame1, frame2);

  processor.executeCommandBuffer(stream, { coalescePresents: true });

  assert.equal(gpu.validationErrors.length, 0, `unexpected finished-encoder errors: ${gpu.validationErrors.join('; ')}`);
  assert.equal(processor.getStats().validationErrorCount || 0, 0);
  // Encoder #1 received the compute pass and was finished by _maybeFlushSubmitChunkAtPassBoundary.
  // Encoder #2 (the replacement ps.encoder) MUST receive the copyTextureToTexture!
  const copyEncoders = gpu.encoders.filter((e) => e.ops.some((op) => op.op === 'copyTextureToTexture'));
  assert.equal(copyEncoders.length, 1, 'expected exactly one copyTextureToTexture');
  assert.ok(copyEncoders[0].id >= 2, `CopyTexture must encode on replacement encoder >= #2, got #${copyEncoders[0].id}`);
  const copyOp = copyEncoders[0].ops.find((op) => op.op === 'copyTextureToTexture');
  assert.equal(copyOp.src.texture, srcTex);
  assert.equal(copyOp.dst.texture, dstTex);
});

test('Fix 1: flushPresent CopyTexture after mid-frame submit split encodes onto NEW encoder', () => {
  const gpu = createStrictMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    requireNonBlackFrame: false,
  });
  processor._submitChunkMaxPasses = 1;

  registerTestTexture(processor, 20, 'rgba8unorm', 8, 8);
  registerTestTexture(processor, 21, 'rgba8unorm', 8, 8);
  processor.computePipelines.set(2, gpu.device.createComputePipeline({ label: 'cp2' }));

  const stream = concatBytes(
    buildSimplePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 2, true)),
    buildSimplePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => {
      v.setUint32(o, 1, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 1, true);
    }),
    buildCopyTexturePacket({ dstId: 21, srcId: 20, width: 8, height: 8 }),
    buildSimplePacket(OPCODES.PRESENT, 0)
  );

  processor.executeCommandBuffer(stream, { coalescePresents: false });

  assert.equal(gpu.validationErrors.length, 0, `unexpected finished-encoder errors: ${gpu.validationErrors.join('; ')}`);
  assert.equal(processor.getStats().validationErrorCount || 0, 0);
  const copyEncoders = gpu.encoders.filter((e) => e.ops.some((op) => op.op === 'copyTextureToTexture'));
  assert.equal(copyEncoders.length, 1);
  assert.ok(copyEncoders[0].id >= 2, `CopyTexture must encode on replacement encoder >= #2, got #${copyEncoders[0].id}`);
});

test('Fix 1: CopyTexture immediately after SubmitSplit (opcode 58) encodes onto fresh live encoder', () => {
  const gpu = createStrictMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    requireNonBlackFrame: false,
  });

  registerTestTexture(processor, 30, 'rgba8unorm', 8, 8);
  registerTestTexture(processor, 31, 'rgba8unorm', 8, 8);
  processor.computePipelines.set(3, gpu.device.createComputePipeline({ label: 'cp3' }));

  const stream = concatBytes(
    buildSimplePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 3, true)),
    buildSimplePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => {
      v.setUint32(o, 1, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 1, true);
    }),
    buildSimplePacket(OPCODE_SUBMIT_SPLIT, 0),
    buildCopyTexturePacket({ dstId: 31, srcId: 30, width: 8, height: 8 }),
    buildSimplePacket(OPCODES.PRESENT, 0)
  );

  processor.executeCommandBuffer(stream, { coalescePresents: false });

  assert.equal(gpu.validationErrors.length, 0, `unexpected finished-encoder errors: ${gpu.validationErrors.join('; ')}`);
  assert.equal(processor.getStats().validationErrorCount || 0, 0);
  assert.ok(gpu.encoders.length >= 2);
  assert.equal(gpu.encoders[0].finished, true);
  const copyEnc = gpu.encoders.find((e) => e.ops.some((op) => op.op === 'copyTextureToTexture'));
  assert.ok(copyEnc && copyEnc.id > gpu.encoders[0].id, 'post-submitSplit CopyTexture must use new encoder');
});

test('Fix 1: encodeCopyTextureOnEncoder and writeTiledTextureToGpu resolve live ps.encoder over stale finished encoder', () => {
  const gpu = createStrictMockGpu();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    requireNonBlackFrame: false,
  });

  const srcTex = registerTestTexture(processor, 40, 'rgba8unorm', 8, 8);
  const dstTex = registerTestTexture(processor, 41, 'rgba8unorm', 8, 8);

  const staleEnc = gpu.device.createCommandEncoder();
  staleEnc.finish();
  const liveEnc = gpu.device.createCommandEncoder();

  processor._presentState.lastFinishedEncoder = staleEnc;
  processor._presentState.encoder = liveEnc;

  // Even if a caller passes the stale finished encoder, encodeCopyTextureOnEncoder uses ps.encoder!
  processor._encodeCopyTextureOnEncoder(staleEnc, {
    srcTexture: srcTex,
    dstTexture: dstTex,
    dstTextureId: 41,
    srcMip: 0,
    dstMip: 0,
    srcX: 0,
    srcY: 0,
    srcZ: 0,
    dstX: 0,
    dstY: 0,
    dstZ: 0,
    width: 8,
    height: 8,
    depthOrArrayLayers: 1,
  });

  assert.equal(gpu.validationErrors.length, 0);
  assert.equal(staleEnc.ops.length, 0, 'stale finished encoder must never be touched');
  assert.equal(liveEnc.ops.filter((o) => o.op === 'copyTextureToTexture').length, 1);

  // Also test transcode path (copyTextureToBuffer + copyBufferToTexture) against stale encoder:
  const bcTex = registerTestTexture(processor, 42, 'bc1-rgba-unorm', 8, 8);
  const r32Tex = registerTestTexture(processor, 43, 'rg32uint', 2, 2);
  processor._encodeCopyTextureOnEncoder(staleEnc, {
    transcode: true,
    srcTexture: r32Tex,
    dstTexture: bcTex,
    dstTextureId: 42,
    srcMip: 0,
    dstMip: 0,
    srcX: 0,
    srcY: 0,
    srcZ: 0,
    dstX: 0,
    dstY: 0,
    dstZ: 0,
    width: 2,
    height: 2,
    dstWidth: 8,
    dstHeight: 8,
    depthOrArrayLayers: 1,
    bytesPerRow: 256,
    rowsPerImage: 2,
    requiredBytes: 512,
  });
  assert.equal(gpu.validationErrors.length, 0);
  assert.equal(staleEnc.ops.length, 0);
  assert.equal(liveEnc.ops.filter((o) => o.op === 'copyTextureToBuffer').length, 1);
  assert.equal(liveEnc.ops.filter((o) => o.op === 'copyBufferToTexture').length, 1);

  // Also test detile compute pass with stale opts.encoder -> redirects to live ps.encoder:
  let detilerEncoderUsed = null;
  processor._gpuDetiler = {
    isDestroyed: false,
    canDetile: () => true,
    detileToTexture(enc) {
      detilerEncoderUsed = enc;
      const cp = enc.beginComputePass();
      cp.dispatchWorkgroups(1, 1, 1);
      cp.end();
      return { ok: true, bytesDetiled: 256, copiedToTexture: true };
    },
  };
  const detileRes = processor.writeTiledTextureToGpu(
    41,
    new Uint8Array(256),
    { format: 'rgba8unorm', width: 8, height: 8 },
    { encoder: staleEnc }
  );
  assert.equal(detileRes.ok, true);
  assert.equal(detileRes.usedGpu, true);
  assert.equal(detilerEncoderUsed, liveEnc, 'detile compute pass must use live ps.encoder, not finished encoder');
  assert.equal(gpu.validationErrors.length, 0);

  // If ps.encoder became null (replacement createCommandEncoder failed), skip instead of touching staleEnc:
  processor._presentState.encoder = null;
  processor._encodeCopyTextureOnEncoder(staleEnc, {
    srcTexture: srcTex,
    dstTexture: dstTex,
    dstTextureId: 41,
    srcMip: 0,
    dstMip: 0,
    srcX: 0,
    srcY: 0,
    srcZ: 0,
    dstX: 0,
    dstY: 0,
    dstZ: 0,
    width: 8,
    height: 8,
    depthOrArrayLayers: 1,
  });
  assert.equal(gpu.validationErrors.length, 0);
  assert.equal(staleEnc.ops.length, 0);
});

// ============================================================================
// Fix 2 tests: Strict expectedSampleType matching for texture twins
// ============================================================================

test('Fix 2: isTwinCompatibleWithExpectedSampleType enforces strict format & sampleType matrix', () => {
  const devNoF32 = { features: new Set() };
  const devWithF32 = { features: new Set(['float32-filterable']) };

  const r32Twin = { format: 'r32float', twinSampleType: 'float' };
  const r32MislabelledDepth = { format: 'r32float', twinSampleType: 'depth' };
  const depthTwin = { format: 'depth32float', twinSampleType: 'depth' };
  const depthTwinRecord = { view: { id: 99 }, format: 'depth32float', twinSampleType: 'depth' };
  const uintTwin = { format: 'r32uint', twinSampleType: 'uint' };
  const sintTwin = { format: 'r32sint', twinSampleType: 'sint' };

  // r32float twin: NEVER satisfies 'depth', 'uint', or 'sint'; satisfies 'unfilterable-float' always,
  // and satisfies 'float' ONLY when device has float32-filterable.
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(r32Twin, 'depth', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(r32Twin, 'depth', devNoF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(r32MislabelledDepth, 'depth', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(r32Twin, 'uint', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(r32Twin, 'sint', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(r32Twin, 'unfilterable-float', devNoF32), true);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(r32Twin, 'unfilterable-float', devWithF32), true);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(r32Twin, 'float', devNoF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(r32Twin, 'float', devWithF32), true);

  // depth32float twin: satisfies 'depth' and 'unfilterable-float' ONLY; NEVER 'float', 'uint', 'sint'.
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(depthTwin, 'depth', devNoF32), true);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(depthTwin, 'unfilterable-float', devNoF32), true);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(depthTwin, 'float', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(depthTwin, 'uint', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(depthTwin, 'sint', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(depthTwinRecord, 'depth', devNoF32), true);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(depthTwinRecord, 'float', devWithF32), false);
  assert.equal(fallbackRes.unwrapTwinView(depthTwinRecord), depthTwinRecord.view);

  // uint / sint twins: exact match ONLY.
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(uintTwin, 'uint', devWithF32), true);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(uintTwin, 'sint', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(uintTwin, 'depth', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(uintTwin, 'unfilterable-float', devWithF32), false);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(sintTwin, 'sint', devWithF32), true);
  assert.equal(fallbackRes.isTwinCompatibleWithExpectedSampleType(sintTwin, 'uint', devWithF32), false);
});

test('Fix 2: entry resolver rejects r32float twin for depth slot and accepts depth32float twin', () => {
  const gpu = createStrictMockGpu({ features: ['float32-filterable'] });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(processor);
  const srcR32Tex = registerTestTexture(processor, 100, 'r32float', 16, 16);
  handler.textureMeta.set(100, {
    width: 16,
    height: 16,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'r32float',
    usage: 0x1f,
  });

  const dummyDepthView = { id: 'dummy-depth', format: 'depth32float', isDummy: true };
  handler._dummyResource = () => dummyDepthView;

  const buf = new ArrayBuffer(64);
  const view = new DataView(buf);
  const ctx = entryResolver.createBindGroupEntryCtxScratch();
  const out = entryResolver.createBindGroupEntryOutScratch();

  // Case A: buggy twin manager returns an r32float twin for expectedSampleType === 'depth' -> MUST BE REJECTED!
  const badR32TwinView = { id: 'bad-r32-twin', format: 'r32float', twinSampleType: 'float' };
  ctx.handler = handler;
  ctx.view = view;
  ctx.id = 1;
  ctx.layoutId = 1;
  ctx.o = 0;
  ctx.binding = 0;
  ctx.effectiveBinding = 0;
  ctx.type = 1; // TEXTURE_VIEW
  ctx.resourceId = 100;
  ctx.layoutEntry = { binding: 0, texture: { sampleType: 'depth', viewDimension: '2d', multisampled: false } };
  ctx.kindMismatch = false;
  ctx.textureTwins = {
    canCreateTwinForFormat: () => true,
    getOrCreateTwinView: () => badR32TwinView,
  };

  entryResolver.resolveCreateBindGroupEntry(ctx, out);
  assert.equal(out.entryUsedDummy, true, 'r32float twin must be rejected for depth slot');
  assert.equal(out.entryUsedTwin, false);
  assert.equal(out.entryResource, dummyDepthView);
  assert.notEqual(out.entryResource, badR32TwinView);

  // Case B: valid depth32float twin returned for expectedSampleType === 'depth' -> ACCEPTED!
  const goodDepthTwinView = { id: 'good-depth-twin', format: 'depth32float', twinSampleType: 'depth' };
  ctx.textureTwins = {
    canCreateTwinForFormat: () => true,
    getOrCreateTwinView: () => goodDepthTwinView,
  };
  entryResolver.resolveCreateBindGroupEntry(ctx, out);
  assert.equal(out.entryUsedDummy, false);
  assert.equal(out.entryUsedTwin, true);
  assert.equal(out.entryResource, goodDepthTwinView);
  assert.equal(out.twinSampleType, 'depth');
  assert.equal(out.twinFormat, 'depth32float');

  // Case C: real TextureTwinManager creates depth32float twin for r32float -> depth, and
  // r32float twin for depth32float -> float (with float32-filterable), never cross-binding!
  const realTwins = new TextureTwinManager(gpu.device);
  ctx.textureTwins = realTwins;
  entryResolver.resolveCreateBindGroupEntry(ctx, out);
  assert.equal(out.entryUsedDummy, false);
  assert.equal(out.entryUsedTwin, true);
  assert.equal(out.twinSampleType, 'depth');
  assert.equal(out.twinFormat, 'depth32float');
  assert.equal(out.entryResource.format, 'depth32float');
  assert.notEqual(out.entryResource.texture, srcR32Tex);
});

test('Fix 2: remapPickResourceForBinding rejects r32float twin for depth slot and depth32float twin for float slot', () => {
  const gpu = createStrictMockGpu({ features: ['float32-filterable'] });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(processor);
  const realTwins = new TextureTwinManager(gpu.device);
  handler._textureTwins = realTwins;
  processor._textureTwins = realTwins;

  // Texture 200: r32float source
  const r32Tex = registerTestTexture(processor, 200, 'r32float', 16, 16);
  handler.textureMeta.set(200, {
    width: 16,
    height: 16,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'r32float',
    usage: 0x1f,
  });
  // Texture 201: depth32float source
  const depthTex = registerTestTexture(processor, 201, 'depth32float', 16, 16);
  handler.textureMeta.set(201, {
    width: 16,
    height: 16,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'depth32float',
    usage: 0x1f,
  });

  // 1) Candidate is an r32float twin (`isTwinView: true, twinSampleType: 'float', twinFormat: 'r32float'`)
  //    of an r32float texture; shader slot expects 'depth'. Must NOT reuse the r32float twin!
  //    Must acquire a matching depth32float twin instead.
  const staleFloatTwinView = { id: 'r32-twin', format: 'r32float', twinSampleType: 'float', destroyed: false };
  const avail1 = [
    {
      binding: 0,
      kind: 'texture',
      resource: staleFloatTwinView,
      isDummy: false,
      isTwinView: true,
      twinSampleType: 'float',
      twinFormat: 'r32float',
      planeTextureId: 200,
      textureObj: r32Tex,
      textureFormat: 'r32float',
      viewDimension: '2d',
      textureDimension: '2d',
      depthOrArrayLayers: 1,
      multisampled: false,
    },
  ];
  const pickedDepth = remapPicker.remapPickResourceForBinding(
    handler,
    { binding: 0, kind: 'texture', sampleType: 'depth', viewDimension: '2d', multisampled: false },
    avail1,
    new Set(),
    [],
    1,
    true
  );
  assert.notEqual(pickedDepth, staleFloatTwinView, 'must NOT reuse r32float twin for depth slot');
  assert.equal(pickedDepth.format, 'depth32float', 'must bind depth32float twin for depth slot');

  // 2) Candidate is a depth32float twin (`isTwinView: true, twinSampleType: 'depth', twinFormat: 'depth32float'`)
  //    of an r32float texture; shader slot expects 'float' (with float32-filterable).
  //    Must NOT bind the depth32float twin to a 'float' slot — must resolve a raw r32float source view!
  const depthTwinView = realTwins.getOrCreateTwinView(200, r32Tex, handler.textureMeta.get(200), { dimension: '2d' }, 'depth');
  assert.equal(depthTwinView.format, 'depth32float');
  const avail2 = [
    {
      binding: 0,
      kind: 'texture',
      resource: depthTwinView,
      isDummy: false,
      isTwinView: true,
      twinSampleType: 'depth',
      twinFormat: 'depth32float',
      planeTextureId: 200,
      textureObj: r32Tex,
      textureFormat: 'r32float',
      viewDimension: '2d',
      textureDimension: '2d',
      depthOrArrayLayers: 1,
      multisampled: false,
    },
  ];
  const pickedFloat = remapPicker.remapPickResourceForBinding(
    handler,
    { binding: 0, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
    avail2,
    new Set(),
    [],
    2,
    true
  );
  assert.notEqual(pickedFloat, depthTwinView, 'must NOT bind depth32float twin to float slot');
  assert.equal(pickedFloat.format, 'r32float');
  assert.equal(pickedFloat.texture, r32Tex);

  // 3) Candidate has NO textureFormat and NO planeTextureId, only r32float twin metadata ->
  //    MUST be rejected for 'depth' slot (returns dummy) and ACCEPTED for 'unfilterable-float' slot!
  const orphanR32Twin = { id: 'orphan-r32-twin', format: 'r32float', destroyed: false };
  const avail3 = [
    {
      binding: 0,
      kind: 'texture',
      resource: orphanR32Twin,
      isDummy: false,
      isTwinView: true,
      twinSampleType: 'unfilterable-float',
      twinFormat: 'r32float',
      viewDimension: '2d',
      textureDimension: '2d',
      depthOrArrayLayers: 1,
      multisampled: false,
    },
  ];
  const dummySentinel = { id: 'dummy-sentinel', format: 'depth32float' };
  const origDummy = handler._dummyResource.bind(handler);
  handler._dummyResource = () => dummySentinel;
  try {
    const pickedForDepth = remapPicker.remapPickResourceForBinding(
      handler,
      { binding: 0, kind: 'texture', sampleType: 'depth', viewDimension: '2d', multisampled: false },
      avail3,
      new Set(),
      [],
      3,
      true
    );
    assert.equal(pickedForDepth, dummySentinel, 'orphan r32float twin must be rejected for depth slot');

    const pickedForUnfilt = remapPicker.remapPickResourceForBinding(
      handler,
      { binding: 0, kind: 'texture', sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false },
      avail3,
      new Set(),
      [],
      3,
      true
    );
    assert.equal(pickedForUnfilt, orphanR32Twin, 'orphan r32float twin must be accepted for unfilterable-float slot');
  } finally {
    handler._dummyResource = origDummy;
  }

  // 4) Candidate is an r32float twin of a depth32float texture; shader slot expects 'depth' ->
  //    must resolve a raw depth32float view, NEVER the r32float twin!
  const floatTwinOfDepth = realTwins.getOrCreateTwinView(201, depthTex, handler.textureMeta.get(201), { dimension: '2d' }, 'float');
  assert.equal(floatTwinOfDepth.format, 'r32float');
  const avail4 = [
    {
      binding: 0,
      kind: 'texture',
      resource: floatTwinOfDepth,
      isDummy: false,
      isTwinView: true,
      twinSampleType: 'float',
      twinFormat: 'r32float',
      planeTextureId: 201,
      textureObj: depthTex,
      textureFormat: 'depth32float',
      viewDimension: '2d',
      textureDimension: '2d',
      depthOrArrayLayers: 1,
      multisampled: false,
    },
  ];
  const pickedRawDepth = remapPicker.remapPickResourceForBinding(
    handler,
    { binding: 0, kind: 'texture', sampleType: 'depth', viewDimension: '2d', multisampled: false },
    avail4,
    new Set(),
    [],
    4,
    true
  );
  assert.notEqual(pickedRawDepth, floatTwinOfDepth, 'must NOT bind r32float twin to depth slot');
  assert.equal(pickedRawDepth.format, 'depth32float');
  assert.equal(pickedRawDepth.texture, depthTex);
});

test('Fix 2: CreateBindGroup2 propagates twinSampleType/twinFormat into bindGroupDescriptors for auto-remap', () => {
  const gpu = createStrictMockGpu({ features: ['float32-filterable'] });
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    format: 'bgra8unorm',
    requireNonBlackFrame: false,
  });
  const handler = installRenderStatePackets(processor);
  const realTwins = new TextureTwinManager(gpu.device);
  handler._textureTwins = realTwins;
  processor._textureTwins = realTwins;

  const r32Tex = registerTestTexture(processor, 300, 'r32float', 16, 16);
  handler.textureMeta.set(300, {
    width: 16,
    height: 16,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'r32float',
    usage: 0x1f,
  });

  // Register explicit BGL 10 expecting a 'depth' 2d texture at binding 0.
  const bglEntry = {
    binding: 0,
    visibility: 0x7,
    texture: { sampleType: 'depth', viewDimension: '2d', multisampled: false },
  };
  const bglObj = gpu.device.createBindGroupLayout({ entries: [bglEntry] });
  handler.bindGroupLayouts.set(10, {
    id: 10,
    layout: bglObj,
    entries: [bglEntry],
    entryByBinding: new Map([[0, bglEntry]]),
    dynamicOffsetIndices: new Map(),
  });

  // Build CreateBindGroup2 packet: header(16B) + 1 entry(48B) = 64B payload.
  const payload = new ArrayBuffer(64);
  const dv = new DataView(payload);
  dv.setUint32(0, 50, true); // bg id = 50
  dv.setUint32(4, 10, true); // layoutId = 10
  dv.setUint32(8, 1, true); // count = 1
  dv.setUint32(12, 0, true); // flags = 0
  // Entry 0 at offset 16: binding=0, type=1 (TEXTURE_VIEW), resourceId=300, rest zeroed
  dv.setUint32(16, 0, true);
  dv.setUint32(20, 1, true);
  dv.setUint32(24, 300, true);

  const ok = handler.handlePacket(OPCODES.CREATE_BIND_GROUP2, dv, 0, 64);
  assert.equal(ok, true);
  const bgDesc = handler.bindGroupDescriptors.get(50);
  assert.ok(bgDesc && bgDesc.resources.length === 1);
  const res0 = bgDesc.resources[0];
  assert.equal(res0.isTwinView, true);
  assert.equal(res0.twinSampleType, 'depth');
  assert.equal(res0.twinFormat, 'depth32float');
  assert.equal(res0.boundResource.format, 'depth32float');

  // Now auto-remap this bind group for a float-expecting slot -> must NOT reuse depth32float twin!
  const pickedFloat = remapPicker.remapPickResourceForBinding(
    handler,
    { binding: 0, kind: 'texture', sampleType: 'float', viewDimension: '2d', multisampled: false },
    bgDesc.resources,
    new Set(),
    [],
    50,
    true
  );
  assert.equal(pickedFloat.format, 'r32float');
  assert.equal(pickedFloat.texture, r32Tex);
});
