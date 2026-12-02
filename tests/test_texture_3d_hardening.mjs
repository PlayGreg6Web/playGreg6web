import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const __dirname = dirname(fileURLToPath(import.meta.url));
const WORKERS_DIR = resolve(__dirname, '../web/workers');

const tf = require('../web/workers/texture_formats.js');
const tp = require('../web/workers/texture_packets.js');
const tc = require('../web/workers/texture_copy_transcode.js');
const gd = require('../web/workers/gpu_detiler.js');
const { WgpuCommandProcessor } = require('../web/workers/wgpu_worker.js');

function makePattern(size, seed = 1) {
  const out = new Uint8Array(size);
  let x = (seed ^ 0x9e3779b9) >>> 0;
  for (let i = 0; i < size; i += 1) {
    x = (x ^ ((x << 13) >>> 0)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ ((x << 5) >>> 0)) >>> 0;
    out[i] = (x ^ Math.imul(i, 97)) & 0xff;
  }
  return out;
}

function createTexture2Packet({
  id = 1,
  width = 16,
  height = 16,
  layers = 1,
  mips = 1,
  samples = 1,
  usage = 0x06,
  dimension = 1,
  format = 22,
  viewFormats = [],
}) {
  const buf = new ArrayBuffer(8 + 40);
  const view = new DataView(buf);
  view.setUint16(0, tp.CREATE_TEXTURE2, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, 40, true);
  view.setUint32(8, id, true);
  view.setUint32(12, width, true);
  view.setUint32(16, height, true);
  view.setUint32(20, layers, true);
  view.setUint32(24, mips, true);
  view.setUint32(28, samples, true);
  view.setUint32(32, usage, true);
  view.setUint8(36, dimension);
  view.setUint8(37, format);
  view.setUint8(38, viewFormats.length);
  view.setUint8(39, 0);
  for (let i = 0; i < viewFormats.length; i += 1) {
    view.setUint8(40 + i, viewFormats[i]);
  }
  return new Uint8Array(buf);
}

function writeTexturePacket({
  textureId = 1,
  mipLevel = 0,
  originX = 0,
  originY = 0,
  originZ = 0,
  width = 4,
  height = 4,
  layers = 1,
  bytesPerRow = 0,
  rowsPerImage = 0,
  data = new Uint8Array(0),
}) {
  const payloadLen = 48 + data.byteLength;
  const buf = new ArrayBuffer(8 + payloadLen);
  const view = new DataView(buf);
  view.setUint16(0, tp.WRITE_TEXTURE, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadLen, true);
  const p = 8;
  view.setUint32(p, textureId, true);
  view.setUint32(p + 4, mipLevel, true);
  view.setUint32(p + 8, originX, true);
  view.setUint32(p + 12, originY, true);
  view.setUint32(p + 16, originZ, true);
  view.setUint32(p + 20, width, true);
  view.setUint32(p + 24, height, true);
  view.setUint32(p + 28, layers, true);
  view.setUint32(p + 32, bytesPerRow, true);
  view.setUint32(p + 36, rowsPerImage, true);
  view.setUint32(p + 40, data.byteLength, true);
  view.setUint32(p + 44, 0, true);
  new Uint8Array(buf, p + 48, data.byteLength).set(data);
  return new Uint8Array(buf);
}

function createStrictMockGpu({ features = new Set(['texture-compression-bc']) } = {}) {
  const calls = [];
  const buffers = [];
  const device = {
    features,
    limits: { maxTextureDimension2D: 8192, maxStorageBufferBindingSize: 128 * 1024 * 1024 },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        desc,
        format: desc.format,
        dimension: desc.dimension || '2d',
        width: desc.size.width,
        height: desc.size.height || 1,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        usage: desc.usage,
        createView(vd) {
          return { kind: 'GPUTextureView', tex, vd };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      calls.push({ op: 'createTexture', desc: { ...desc, size: { ...desc.size } } });
      return tex;
    },
    createBuffer(desc) {
      const b = {
        kind: 'GPUBuffer',
        size: desc.size,
        usage: desc.usage,
        _storage: new ArrayBuffer(desc.size),
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      buffers.push(b);
      return b;
    },
    createCommandEncoder() {
      const encOps = [];
      return {
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          assert.ok(srcOff + size <= src.size, `copyBufferToBuffer out of bounds: ${srcOff}+${size} > ${src.size}`);
          assert.ok(dstOff + size <= dst.size, `copyBufferToBuffer dst out of bounds`);
          new Uint8Array(dst._storage, dstOff, size).set(new Uint8Array(src._storage, srcOff, size));
          encOps.push({ op: 'copyBufferToBuffer', srcOff, dstOff, size });
        },
        copyBufferToTexture(src, dst, copySize) {
          if (copySize.depthOrArrayLayers > 1) {
            assert.ok(
              Number.isInteger(src.rowsPerImage) && src.rowsPerImage >= 1,
              `WebGPU requires rowsPerImage when depthOrArrayLayers=${copySize.depthOrArrayLayers}`
            );
          }
          if (src.bytesPerRow !== undefined) {
            assert.equal(src.bytesPerRow % 256, 0, 'copyBufferToTexture bytesPerRow must be 256B aligned');
          }
          calls.push({
            op: 'copyBufferToTexture',
            src: { ...src },
            dst: { ...dst, origin: dst.origin ? { ...dst.origin } : undefined },
            copySize: { ...copySize },
          });
          encOps.push({ op: 'copyBufferToTexture' });
        },
        finish() {
          return { kind: 'GPUCommandBuffer', encOps };
        },
      };
    },
    queue: {
      writeBuffer(buf, off, data) {
        const src = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        new Uint8Array(buf._storage, off, src.byteLength).set(src);
      },
      writeTexture(dst, data, layout, size) {
        const d = size.depthOrArrayLayers || 1;
        if (d > 1) {
          assert.ok(
            Number.isInteger(layout.rowsPerImage) && layout.rowsPerImage >= 1,
            `queue.writeTexture requires rowsPerImage when depthOrArrayLayers=${d}`
          );
        }
        calls.push({
          op: 'writeTexture',
          dst: { ...dst, origin: dst.origin ? { ...dst.origin } : undefined },
          layout: { ...layout },
          size: { ...size },
          bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice(),
        });
      },
      submit() {},
    },
  };
  const ctx = {
    getCurrentTexture() {
      return { createView: () => ({ kind: 'GPUTextureView' }) };
    },
  };
  return { device, ctx, calls, buffers };
}

// =============================================================================
// 1. texture_formats.js: stencil8 isDepth, 1D/BC validation, depth/stencil & typeless SRV views
// =============================================================================

test('texture_formats: stencil8 isDepth=false and validateTextureDimensionAndFormat enforces 1D & BC block rules', () => {
  const st8 = tf.getWebGpuFormatInfo('stencil8');
  assert.equal(st8.isDepth, false, 'stencil8 is stencil-only, never depth');
  assert.equal(st8.hasStencil, true);
  assert.equal(st8.aspect, 'stencil-only');
  assert.equal(st8.channels, 1);
  assert.equal(st8.componentType, 'stencil');

  const st8Caps = tf.describeTextureFormatCapabilities('stencil8');
  assert.equal(st8Caps.isDepth, false);
  assert.equal(st8Caps.hasStencil, true);
  assert.equal(st8Caps.supports3d, false);

  // 1D textures must have height=1, depthOrArrayLayers=1, mipLevelCount=1.
  assert.equal(
    tf.validateTextureDimensionAndFormat({ format: 'rgba8unorm', dimension: '1d', width: 256, height: 4 }).reason,
    '1d-invalid-extent'
  );
  assert.equal(
    tf.validateTextureDimensionAndFormat({ format: 'rgba8unorm', dimension: '1d', width: 256, height: 1, depthOrArrayLayers: 2 }).reason,
    '1d-invalid-extent'
  );
  assert.equal(
    tf.validateTextureDimensionAndFormat({ format: 'rgba8unorm', dimension: '1d', width: 256, height: 1, mipLevelCount: 3 }).reason,
    '1d-invalid-mip-levels'
  );
  assert.equal(
    tf.validateTextureDimensionAndFormat({ format: 'rgba8unorm', dimension: '1d', width: 256, height: 1, mipLevelCount: 1 }).valid,
    true
  );

  // Compressed BCn mip-0 dimensions must be multiples of 4x4.
  const bcFeat = { deviceFeatures: new Set([tf.TEXTURE_COMPRESSION_BC_FEATURE]) };
  assert.equal(
    tf.validateTextureDimensionAndFormat({ format: 'bc7-rgba-unorm', width: 6, height: 8 }, bcFeat).reason,
    'compressed-extent-not-block-aligned'
  );
  assert.equal(
    tf.validateTextureDimensionAndFormat({ format: 'bc6h-rgb-ufloat', width: 8, height: 2 }, bcFeat).reason,
    'compressed-extent-not-block-aligned'
  );
  assert.equal(
    tf.validateTextureDimensionAndFormat({ format: 'bc7-rgba-unorm', width: 12, height: 8 }, bcFeat).valid,
    true
  );
});

test('texture_formats: resolveTextureViewFormatAndAspect handles depth/stencil sub-aspects and typeless DXGI SRV aliases', () => {
  const scratch = {};

  // depth24plus-stencil8 (R24G8_TYPELESS) depth-only vs stencil-only vs attachment
  const d24Depth = tf.resolveTextureViewFormatAndAspect(
    'depth24plus-stencil8',
    tf.DXGI_FORMAT.R24_UNORM_X8_TYPELESS,
    null,
    scratch
  );
  assert.strictEqual(d24Depth, scratch);
  assert.equal(d24Depth.valid, true);
  assert.equal(d24Depth.aspect, 'depth-only');
  assert.equal(d24Depth.viewFormat, 'depth24plus');
  assert.equal(d24Depth.sampleable, true);
  assert.equal(d24Depth.attachable, false);

  const d24Stencil = tf.resolveTextureViewFormatAndAspect(
    'depth24plus-stencil8',
    tf.DXGI_FORMAT.X24_TYPELESS_G8_UINT
  );
  assert.equal(d24Stencil.valid, true);
  assert.equal(d24Stencil.aspect, 'stencil-only');
  assert.equal(d24Stencil.viewFormat, 'stencil8');
  assert.equal(d24Stencil.sampleable, true);

  const d24All = tf.resolveTextureViewFormatAndAspect(
    'depth24plus-stencil8',
    tf.DXGI_FORMAT.D24_UNORM_S8_UINT,
    { forAttachment: true }
  );
  assert.equal(d24All.valid, true);
  assert.equal(d24All.aspect, 'all');
  assert.equal(d24All.viewFormat, 'depth24plus-stencil8');
  assert.equal(d24All.sampleable, false);
  assert.equal(d24All.attachable, true);

  // depth32float-stencil8 (R32G8X24_TYPELESS) depth-only -> depth32float, stencil-only -> stencil8
  const d32s8Depth = tf.resolveTextureViewFormatAndAspect(
    'depth32float-stencil8',
    tf.DXGI_FORMAT.R32_FLOAT_X8X24_TYPELESS
  );
  assert.equal(d32s8Depth.valid, true);
  assert.equal(d32s8Depth.aspect, 'depth-only');
  assert.equal(d32s8Depth.viewFormat, 'depth32float');

  const d32s8Stencil = tf.resolveTextureViewFormatAndAspect(
    'depth32float-stencil8',
    tf.DXGI_FORMAT.X32_TYPELESS_G8X24_UINT
  );
  assert.equal(d32s8Stencil.valid, true);
  assert.equal(d32s8Stencil.aspect, 'stencil-only');
  assert.equal(d32s8Stencil.viewFormat, 'stencil8');

  // depth32float (R32_TYPELESS) sampled as R32_FLOAT -> needsDepthTwin=true; stencil-only rejected
  const d32AsR32f = tf.resolveTextureViewFormatAndAspect('depth32float', tf.DXGI_FORMAT.R32_FLOAT);
  assert.equal(d32AsR32f.valid, true);
  assert.equal(d32AsR32f.aspect, 'depth-only');
  assert.equal(d32AsR32f.viewFormat, 'depth32float');
  assert.equal(d32AsR32f.needsDepthTwin, true);

  const d32BadStencil = tf.resolveTextureViewFormatAndAspect('depth32float', null, { aspect: 'stencil-only' });
  assert.equal(d32BadStencil.valid, false);
  assert.equal(d32BadStencil.reason, 'no-stencil-aspect');

  // stencil8 rejects depth-only
  const st8BadDepth = tf.resolveTextureViewFormatAndAspect('stencil8', null, { aspect: 'depth-only' });
  assert.equal(st8BadDepth.valid, false);
  assert.equal(st8BadDepth.reason, 'no-depth-aspect');

  // Typeless color formats: R8G8B8A8_TYPELESS, BC7_TYPELESS, R16G16B16A16_TYPELESS, R11G11B10_FLOAT
  const rgbaSrgb = tf.resolveTextureViewFormatAndAspect(
    tf.DXGI_FORMAT.R8G8B8A8_TYPELESS,
    tf.DXGI_FORMAT.R8G8B8A8_UNORM_SRGB
  );
  assert.equal(rgbaSrgb.valid, true);
  assert.equal(rgbaSrgb.viewFormat, 'rgba8unorm-srgb');
  assert.equal(rgbaSrgb.needsViewFormatList, true);

  const bc7Srgb = tf.resolveTextureViewFormatAndAspect(
    tf.DXGI_FORMAT.BC7_TYPELESS,
    tf.DXGI_FORMAT.BC7_UNORM_SRGB
  );
  assert.equal(bc7Srgb.valid, true);
  assert.equal(bc7Srgb.viewFormat, 'bc7-rgba-unorm-srgb');
  assert.equal(bc7Srgb.needsViewFormatList, true);

  const rgba16Alias = tf.resolveTextureViewFormatAndAspect(
    tf.DXGI_FORMAT.R16G16B16A16_TYPELESS,
    tf.DXGI_FORMAT.R16G16B16A16_UINT
  );
  assert.equal(rgba16Alias.valid, true);
  assert.equal(rgba16Alias.requiresBitcastOrTwin, true);

  const rg11 = tf.resolveTextureViewFormatAndAspect(
    tf.DXGI_FORMAT.R11G11B10_FLOAT,
    'rg11b10ufloat'
  );
  assert.equal(rg11.valid, true);
  assert.equal(rg11.viewFormat, 'rg11b10ufloat');
  assert.equal(rg11.aspect, 'all');

  const incompatible = tf.resolveTextureViewFormatAndAspect('rgba8unorm', 'rgba16float');
  assert.equal(incompatible.valid, false);
  assert.equal(incompatible.reason, 'incompatible-view-format');
});

// =============================================================================
// 2. texture_packets.js: multi-slice padded rowsPerImage, writeTexture/copyBufferToTexture, MSAA & Tier-1
// =============================================================================

test('texture_packets: multi-slice cubemap/3D padded rowsPerImage with tight final slice never throws and preserves exact bytes', () => {
  // 6-face BC7 cubemap mip: 16x16 (4x4 blocks -> 64 B/row unaligned!), rowsPerImage=6 (2 padding rows/face).
  // Final face only supplies 4 block rows with tight last row = 64 B -> WebGPU §22.5.1 minimum = (5*6 + 3)*64 + 64 = 2176 B.
  const bpr = 64;
  const rpi = 6;
  const rowsInSlice = 4;
  const faces = 6;
  const minBytes = (faces - 1) * rpi * bpr + (rowsInSlice - 1) * bpr + bpr;
  const src = makePattern(minBytes, 314);

  // 1) Pure repackRowsTo256 with rowsInSlice
  const repacked = tp.repackRowsTo256(src, bpr, rpi, faces, {
    lastRowBytes: bpr,
    rowsInSlice,
  });
  assert.equal(repacked.bytesPerRow, 256);
  assert.equal(repacked.rowCount, rpi * faces);
  assert.equal(repacked.data.byteLength, 256 * rpi * faces);
  // Check slice 0..5 real rows match byte-for-byte, and trailing 2 padded rows of face 5 are zeroed.
  for (let z = 0; z < faces; z += 1) {
    for (let r = 0; r < rowsInSlice; r += 1) {
      const srcOff = (z * rpi + r) * bpr;
      const dstOff = (z * rpi + r) * 256;
      assert.deepEqual(repacked.data.subarray(dstOff, dstOff + bpr), src.subarray(srcOff, srcOff + bpr));
    }
  }
  const padStart = ((faces - 1) * rpi + rowsInSlice) * 256;
  assert.ok(repacked.data.subarray(padStart).every((b) => b === 0));

  // 2) Staged handleWriteTexture with tight final slice and padded rowsPerImage
  const gpu = createStrictMockGpu();
  const stagedUploads = [];
  const fakeStagingPool = {
    _destroyed: false,
    stageTextureUpload(_enc, texture, data, layout) {
      stagedUploads.push({ texture, data: data.slice(), layout: { ...layout } });
    },
    prepareSubmit() {},
  };
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { stagingPool: fakeStagingPool });
  const handler = tp.installTexturePackets(proc);
  proc.executeCommandBuffer(
    createTexture2Packet({ id: 901, width: 16, height: 16, layers: 6, mips: 1, format: 62, usage: 0x06 })
  );
  proc.executeCommandBuffer(
    writeTexturePacket({
      textureId: 901,
      width: 16,
      height: 16,
      layers: 6,
      bytesPerRow: bpr,
      rowsPerImage: rpi,
      data: src,
    })
  );
  assert.equal(handler.getStats().errors, 0, handler.lastError);
  assert.equal(stagedUploads.length, 1);
  assert.equal(stagedUploads[0].layout.bytesPerRow, 256);
  assert.equal(stagedUploads[0].layout.rowsPerImage, rpi);
  assert.equal(stagedUploads[0].layout.depthOrArrayLayers, 6);

  // 3) GPU-buffer-only copyBufferToTexture: aligned 3D volume missing rowsPerImage + unaligned padded multi-slice clamp
  const gpuBufAligned = gpu.device.createBuffer({ size: 256 * 4 * 4, usage: 0x0c });
  const tex3d = gpu.device.createTexture({
    size: { width: 8, height: 4, depthOrArrayLayers: 4 },
    dimension: '3d',
    format: 'rgba8unorm',
    mipLevelCount: 1,
    usage: 0x06,
  });
  const enc1 = gpu.device.createCommandEncoder();
  handler.copyBufferToTexture(
    enc1,
    { buffer: gpuBufAligned, offset: 0, bytesPerRow: 256 },
    { texture: tex3d, mipLevel: 0 },
    { width: 8, height: 4, depthOrArrayLayers: 4 }
  );
  const c2tCall = gpu.calls.find((c) => c.op === 'copyBufferToTexture');
  assert.ok(c2tCall);
  assert.equal(c2tCall.src.rowsPerImage, 4, 'multi-slice GPU buffer copy must populate rowsPerImage');

  // Unaligned GPU buffer with tight final slice (rowsPerImage=6 > blocksY=4, srcBuffer.size = minBytes)
  const gpuBufTight = gpu.device.createBuffer({ size: minBytes, usage: 0x0c });
  new Uint8Array(gpuBufTight._storage).set(src);
  const enc2 = gpu.device.createCommandEncoder();
  const resGpuTight = handler.copyBufferToTexture(
    enc2,
    { buffer: gpuBufTight, offset: 0, bytesPerRow: bpr, rowsPerImage: rpi },
    { texture: proc.textures.get(901), mipLevel: 0 },
    { width: 16, height: 16, depthOrArrayLayers: 6 }
  );
  assert.equal(resGpuTight.repacked, true);
  assert.equal(handler.getStats().errors, 0, handler.lastError);
});

test('texture_packets: writeTexture multi-slice rowsPerImage, uncompressed bad bytesPerRow rejection, MSAA & Tier-1 usage sanitization', () => {
  const tier1Gpu = createStrictMockGpu({
    features: new Set(['texture-compression-bc', 'texture-formats-tier1', 'rg11b10ufloat-renderable']),
  });
  const proc = new WgpuCommandProcessor(tier1Gpu.device, tier1Gpu.ctx);
  const handler = tp.installTexturePackets(proc);

  // 1) writeTexture on 3D volume omitting rowsPerImage auto-fills rowsPerImage = height (4)
  const volTex = tier1Gpu.device.createTexture({
    size: { width: 8, height: 4, depthOrArrayLayers: 3 },
    dimension: '3d',
    format: 'rgba16float',
    mipLevelCount: 1,
    usage: 0x06,
  });
  const volBytes = makePattern(256 * 4 * 3, 7);
  const wRes = handler.writeTexture(
    { texture: volTex, mipLevel: 0 },
    volBytes,
    { bytesPerRow: 256 },
    { width: 8, height: 4, depthOrArrayLayers: 3 }
  );
  assert.equal(wRes.uploaded, true);
  const lastWrite = tier1Gpu.calls.filter((c) => c.op === 'writeTexture').pop();
  assert.equal(lastWrite.layout.rowsPerImage, 4);

  // 2) Uncompressed multi-row WriteTexture with bytesPerRow < width * bpp is rejected cleanly
  proc.executeCommandBuffer(
    createTexture2Packet({ id: 910, width: 128, height: 128, format: 22, usage: 0x06 }) // rgba8unorm (512 B/row)
  );
  proc.executeCommandBuffer(
    writeTexturePacket({
      textureId: 910,
      width: 128,
      height: 4,
      bytesPerRow: 128, // invalid: 128 < 128 * 4 = 512!
      rowsPerImage: 4,
      data: new Uint8Array(128 * 4),
    })
  );
  assert.equal(handler.getStats().errors, 1);
  assert.match(handler.lastError, /bytesPerRow 128 < row bytes 512/);

  // 3) Tier-1 device preserves STORAGE_BINDING on r16float (9), rg11b10ufloat (32), rgb10a2unorm (31)
  //    and RENDER_ATTACHMENT on rgba16snorm (37).
  proc.executeCommandBuffer(createTexture2Packet({ id: 920, width: 32, height: 32, format: 9, usage: 0x0e }));
  proc.executeCommandBuffer(createTexture2Packet({ id: 921, width: 32, height: 32, format: 32, usage: 0x1e }));
  proc.executeCommandBuffer(createTexture2Packet({ id: 922, width: 32, height: 32, format: 37, usage: 0x16 }));
  assert.notEqual(proc.textures.get(920).desc.usage & 0x08, 0, 'tier1 r16float keeps STORAGE_BINDING');
  assert.notEqual(proc.textures.get(921).desc.usage & 0x08, 0, 'tier1 rg11b10ufloat keeps STORAGE_BINDING');
  assert.notEqual(proc.textures.get(921).desc.usage & 0x10, 0, 'rg11b10ufloat-renderable keeps RENDER_ATTACHMENT');
  assert.notEqual(proc.textures.get(922).desc.usage & 0x10, 0, 'tier1 rgba16snorm keeps RENDER_ATTACHMENT');

  // 4) MSAA sanitization:
  //    - r32float (16) & rgba32float (43) with samples=4 clamp to sampleCount=1
  //    - rgba16float (40) with samples=4 & STORAGE_BINDING keeps sampleCount=4, strips STORAGE_BINDING, adds RENDER_ATTACHMENT
  proc.executeCommandBuffer(createTexture2Packet({ id: 930, width: 32, height: 32, format: 16, samples: 4, usage: 0x14 }));
  proc.executeCommandBuffer(createTexture2Packet({ id: 931, width: 32, height: 32, format: 43, samples: 4, usage: 0x14 }));
  proc.executeCommandBuffer(createTexture2Packet({ id: 932, width: 32, height: 32, format: 40, samples: 4, usage: 0x0c }));
  assert.equal(proc.textures.get(930).desc.sampleCount, 1, 'r32float is not multisampleable -> clamped to 1');
  assert.equal(proc.textures.get(931).desc.sampleCount, 1, 'rgba32float is not multisampleable -> clamped to 1');
  assert.equal(proc.textures.get(932).desc.sampleCount, 4, 'rgba16float keeps 4x MSAA');
  assert.equal(proc.textures.get(932).desc.usage & 0x08, 0, 'MSAA strips illegal STORAGE_BINDING');
  assert.notEqual(proc.textures.get(932).desc.usage & 0x10, 0, 'MSAA ensures RENDER_ATTACHMENT');

  // 5) 3D BC fallback strips incompatible non-BC viewFormats (e.g. r32float = 16)
  proc.executeCommandBuffer(
    createTexture2Packet({
      id: 940,
      width: 8,
      height: 8,
      layers: 4,
      dimension: 2,
      format: 62, // bc7-rgba-unorm (no bc-sliced-3d on device)
      usage: 0x06,
      viewFormats: [16, 63], // incompatible r32float + bc7-srgb
    })
  );
  assert.equal(proc.textures.get(940).desc.format, 'rgba8unorm');
  assert.equal(proc.textures.get(940).desc.viewFormats, undefined);
});

// =============================================================================
// 3. texture_copy_transcode.js: cubemap/array small mips, uppercase DS, destroyed pool pruning
// =============================================================================

test('texture_copy_transcode: cubemap small mips, uppercase depth rejection, and destroyed buffer pruning', () => {
  // 6-face BC7 cubemap mip 2 (24x24 -> mip 2 logical 6x6 -> physical 8x8 = 2x2 blocks) -> rgba32uint 2x2x6
  const srcBc7Cube = {
    dimension: '2d',
    format: 'bc7-rgba-unorm',
    sampleCount: 1,
    usage: 0x01,
    mipLevelCount: 5,
    width: 24,
    height: 24,
    depthOrArrayLayers: 6,
  };
  const dstU32Cube = {
    dimension: '2d',
    format: 'rgba32uint',
    sampleCount: 1,
    usage: 0x02,
    mipLevelCount: 1,
    width: 2,
    height: 2,
    depthOrArrayLayers: 6,
  };
  const plannedCube = tc.planTextureCopyTranscode(dstU32Cube, srcBc7Cube, {
    dstId: 2,
    srcId: 1,
    dstMip: 0,
    srcMip: 2,
    dstX: 0,
    dstY: 0,
    dstZ: 0,
    srcX: 0,
    srcY: 0,
    srcZ: 0,
    width: 8,
    height: 8,
    depthOrArrayLayers: 6,
    reserved: 1,
  });
  assert.equal(plannedCube.status, 'valid');
  assert.equal(plannedCube.plan.dstWidth, 2);
  assert.equal(plannedCube.plan.dstHeight, 2);
  assert.equal(plannedCube.plan.bytesPerRow, 256);
  assert.equal(plannedCube.plan.rowsPerImage, 2);
  assert.equal(plannedCube.plan.requiredBytes, 256 * 2 * 6);

  // Uppercase depth format rejected with depth/stencil error message
  const badDepth = tc.planTextureCopyTranscode(
    { ...dstU32Cube, format: 'Depth32Float' },
    srcBc7Cube,
    {
      dstId: 2, srcId: 1, dstMip: 0, srcMip: 0, dstX: 0, dstY: 0, dstZ: 0,
      srcX: 0, srcY: 0, srcZ: 0, width: 4, height: 4, depthOrArrayLayers: 1, reserved: 1,
    }
  );
  assert.equal(badDepth.status, 'invalid');
  assert.match(badDepth.error, /2D color textures/);

  // Pool prunes externally destroyed buffers and guards invalid requiredBytes
  let nextId = 1;
  const dev = {
    createBuffer(desc) {
      return { id: nextId++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
    },
  };
  const pool = new tc.TextureCopyTranscodeScratchPool({ maxEntries: 4, maxTotalBytes: 32768, minBufferBytes: 4096 });
  assert.throws(() => pool.acquire(dev, NaN), RangeError);
  assert.throws(() => pool.acquire(dev, 0), RangeError);
  assert.throws(() => pool.acquire(dev, -256), RangeError);

  const bufA = pool.acquire(dev, 1024).buffer;
  const bufB = pool.acquire(dev, 6000).buffer;
  assert.notStrictEqual(bufA, bufB);
  // Simulate external destruction of bufA while bufB stays valid
  bufA.destroyed = true;
  const a2 = pool.acquire(dev, 1024);
  assert.strictEqual(a2.buffer, bufB, 'must prune destroyed bufA and return live best-fit bufB');
  assert.equal(a2.buffer.destroyed, false);
  assert.equal(pool.getStats().entries, 1);

  // encodeTextureCopyTranscodeOnEncoder rejects non-256-aligned bytesPerRow
  const fakeEncoder = { copyTextureToBuffer() {}, copyBufferToTexture() {} };
  assert.throws(
    () =>
      tc.encodeTextureCopyTranscodeOnEncoder(fakeEncoder, dev, {
        srcTexture: {}, dstTexture: {}, srcMip: 0, dstMip: 0,
        srcX: 0, srcY: 0, srcZ: 0, dstX: 0, dstY: 0, dstZ: 0,
        width: 4, height: 4, dstWidth: 1, dstHeight: 1, depthOrArrayLayers: 1,
        bytesPerRow: 16, rowsPerImage: 1, requiredBytes: 256,
      }),
    RangeError
  );
});

// =============================================================================
// 4. gpu_detiler.js: 3D thick S3 parity vs C++, mip-tail WGSL+JS, BCn small-mip alignment, deferred retire & limit cap
// =============================================================================

function parseCppEq3D(cppSource) {
  const re = /constexpr\s+BitEq\s+kEqStandard3D\[5\]\[16\]\s*=\s*\{([\s\S]*?)\};/;
  const match = re.exec(cppSource);
  assert.ok(match, 'kEqStandard3D must exist in runtime/gpu/gfx10_detile.cpp');
  const rows = [...match[1].matchAll(/\{([^}]+)\}/g)].map((m) =>
    m[1].split(',').map((t) => t.trim()).filter(Boolean)
  );
  assert.equal(rows.length, 5);
  return rows.map((row) =>
    row.map((tok) => {
      if (tok === '0') return 0;
      const xm = /^X\((\d+)\)$/.exec(tok);
      if (xm) return 0x10 | Number(xm[1]);
      const ym = /^Y\((\d+)\)$/.exec(tok);
      if (ym) return 0x20 | Number(ym[1]);
      const zm = /^Z\((\d+)\)$/.exec(tok);
      if (zm) return 0x30 | Number(zm[1]);
      throw new Error(`unexpected token ${tok}`);
    })
  );
}

test('gpu_detiler: 3D thick S3 equations match C++ kEqStandard3D bit-for-bit & round-trip 3D volumes + 6-face cubemaps', () => {
  const cppSource = readFileSync(resolve(__dirname, '../runtime/gpu/gfx10_detile.cpp'), 'utf8');
  const cppEq3D = parseCppEq3D(cppSource);
  const bpps = [1, 2, 4, 8, 16];

  for (const mode of [gd.GFX10_SWIZZLE_MODE.SW_4KB_S, gd.GFX10_SWIZZLE_MODE.SW_64KB_S, gd.GFX10_SWIZZLE_MODE.SW_64KB_S_X]) {
    const isXor = mode === gd.GFX10_SWIZZLE_MODE.SW_64KB_S_X;
    const pbx = isXor ? 0x5c : 0;
    for (let bppLog2 = 0; bppLog2 < bpps.length; bppLog2 += 1) {
      const bpp = bpps[bppLog2];
      const shape = gd.getGfx10TileShape3D(mode, bpp);
      assert.equal(shape.valid, true);
      assert.equal(shape.thick3D, true);
      assert.equal(shape.tileW * shape.tileH * shape.tileD * bpp, shape.blockBytes);

      const eqRow = cppEq3D[bppLog2];
      for (let z = 0; z < shape.tileD; z += 1) {
        for (let y = 0; y < shape.tileH; y += 2) {
          for (let x = 0; x < shape.tileW; x += 2) {
            let expected = 0;
            for (let i = 0; i < shape.blkSizeLog2; i += 1) {
              const term = eqRow[i];
              if (term === 0) continue;
              const axis = term >>> 4;
              const coord = axis === 1 ? x : axis === 2 ? y : z;
              if (((coord >>> (term & 0xf)) & 1) !== 0) expected |= 1 << i;
            }
            if (isXor) expected = gd.applyGfx10Xor64k(expected, pbx);
            const actual = gd.computeGfx10TiledByteOffset3D(mode, x, y, z, bpp, shape.tileW, shape.tileH, pbx);
            assert.equal(actual, expected, `3D S3 mismatch mode=${mode} bpp=${bpp} (${x},${y},${z})`);
          }
        }
      }
    }
  }

  // Round-trip 3D froxel volume (rgba16float 8B, 17x11x9) in SW_64KB_S_X and stacked SW_64KB_D_X
  for (const mode of [gd.GFX10_SWIZZLE_MODE.SW_64KB_S_X, gd.GFX10_SWIZZLE_MODE.SW_64KB_D_X]) {
    const bx = 17;
    const by = 11;
    const depth = 9;
    const bpb = 8;
    const linearIn = makePattern(bx * by * depth * bpb, mode + 100);
    const tiled = gd.tile3DReference({ swizzleMode: mode, blocksX: bx, blocksY: by, depth, bytesPerBlock: bpb, pipeBankXor: 0x33 }, linearIn);
    assert.equal(tiled.ok, true);
    const dstRowPitch = gd.alignBytesPerRow(bx * bpb);
    const detiled = gd.detile3DReference(
      { swizzleMode: mode, blocksX: bx, blocksY: by, depth, bytesPerBlock: bpb, pipeBankXor: 0x33, dstRowPitchBytes: dstRowPitch },
      tiled.tiledBytes
    );
    assert.equal(detiled.ok, true);
    assert.equal(detiled.rowsPerImage, by);
    for (let z = 0; z < depth; z += 1) {
      for (let y = 0; y < by; y += 1) {
        const expOff = (z * by + y) * bx * bpb;
        const actOff = (z * by + y) * dstRowPitch;
        assert.deepEqual(
          detiled.dstBytes.subarray(actOff, actOff + bx * bpb),
          linearIn.subarray(expOff, expOff + bx * bpb)
        );
      }
    }
  }

  // Round-trip 6-face BC7 cubemap (isArray: true) in SW_64KB_S
  const cubeLinear = makePattern(8 * 8 * 6 * 16, 808);
  const cubeTiled = gd.tile3DReference(
    { swizzleMode: gd.GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 8, blocksY: 8, depthOrArrayLayers: 6, bytesPerBlock: 16, isArray: true },
    cubeLinear
  );
  assert.equal(cubeTiled.ok, true);
  const cubeDetiled = gd.detile3DReference(
    { swizzleMode: gd.GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 8, blocksY: 8, depthOrArrayLayers: 6, bytesPerBlock: 16, isArray: true },
    cubeTiled.tiledBytes
  );
  assert.equal(cubeDetiled.ok, true);
  assert.deepEqual(cubeDetiled.dstBytes, cubeLinear);
});

test('gpu_detiler: mip-tail (tailX, tailY), BCn small-mip copy alignment, maxStorageBufferBindingSize cap, and deferred staging retire', () => {
  // 1) Mip-tail round-trip in detile2DReference / tile2DReference (SW_64KB_D_X, 16B BC7, 2x2 blocks at tailX=4, tailY=8)
  const tailLinear = makePattern(2 * 2 * 16, 404);
  const tailTiled = gd.tile2DReference(
    {
      swizzleMode: gd.GFX10_SWIZZLE_MODE.SW_64KB_D_X,
      blocksX: 2,
      blocksY: 2,
      bytesPerBlock: 16,
      pipeBankXor: 0x2b,
      tailX: 4,
      tailY: 8,
    },
    tailLinear
  );
  assert.equal(tailTiled.ok, true);
  assert.equal(tailTiled.footprintBytes, 65536);

  const tailDetiled = gd.detile2DReference(
    {
      swizzleMode: gd.GFX10_SWIZZLE_MODE.SW_64KB_D_X,
      blocksX: 2,
      blocksY: 2,
      bytesPerBlock: 16,
      pipeBankXor: 0x2b,
      tailX: 4,
      tailY: 8,
    },
    tailTiled.tiledBytes
  );
  assert.equal(tailDetiled.ok, true);
  assert.deepEqual(tailDetiled.dstBytes, tailLinear);

  // 2) GpuTextureDetiler: BCn small tail-mip alignment (2x2 -> 4x4), misaligned BC origin rejection,
  //    tailXY uniform packing, maxStorageBufferBindingSize staging cap, and onRetireBuffer deferred destroy.
  const copyCalls = [];
  const uniformUploads = [];
  const retiredBuffers = [];
  const device = {
    limits: {
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 8192, // tight 8 KiB storage binding limit
    },
    queue: {
      writeBuffer(_buf, _off, data) {
        uniformUploads.push(Array.from(new Uint32Array(data.buffer, data.byteOffset, data.byteLength / 4)));
      },
    },
    createShaderModule: () => ({ kind: 'GPUShaderModule' }),
    createBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
    createPipelineLayout: () => ({ kind: 'GPUPipelineLayout' }),
    createComputePipeline: () => ({ kind: 'GPUComputePipeline' }),
    createBuffer(desc) {
      return {
        kind: 'GPUBuffer',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createBindGroup: () => ({ kind: 'GPUBindGroup' }),
  };
  const encoder = {
    beginComputePass() {
      return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
    },
    copyBufferToTexture(src, dst, extent) {
      copyCalls.push({ src: { ...src }, dst: { ...dst, origin: { ...dst.origin } }, extent: { ...extent } });
    },
  };

  const detiler = new gd.GpuTextureDetiler({
    device,
    maxStagingBytes: 64 * 1024,
    onRetireBuffer: (buf, size) => retiredBuffers.push({ buf, size }),
  });

  const src4k = device.createBuffer({ size: 4096, usage: gd.BUFFER_USAGE.STORAGE });
  const dstTex = { kind: 'GPUTexture', format: 'bc7-rgba-unorm' };

  // BC7 tail mip: 2x2 logical -> must align copyWidth/copyHeight to 4x4, packs tailXY=(4 | 8<<16) in u[11]
  const tailRes = detiler.detileToTexture(encoder, {
    srcBuffer: src4k,
    dstTexture: dstTex,
    swizzleMode: gd.GFX10_SWIZZLE_MODE.SW_4KB_D,
    blocksX: 1,
    blocksY: 1,
    bytesPerBlock: 16,
    blockWidth: 4,
    blockHeight: 4,
    copyWidth: 2,
    copyHeight: 2,
    tailX: 4,
    tailY: 8,
    mipLevel: 6,
    arrayLayer: 3,
  });
  assert.equal(tailRes.ok, true);
  assert.equal(copyCalls.length, 1);
  assert.deepEqual(copyCalls[0].extent, { width: 4, height: 4, depthOrArrayLayers: 1 });
  assert.deepEqual(copyCalls[0].dst.origin, { x: 0, y: 0, z: 3 });
  assert.equal(uniformUploads[0][11], (4 | (8 << 16)) >>> 0);

  // Misaligned BC origin rejected cleanly BEFORE compute dispatch
  const dispatchesBeforeBad = detiler.getStats().gpuDetileDispatches;
  const badOrigin = detiler.detileToTexture(encoder, {
    srcBuffer: src4k,
    dstTexture: dstTex,
    swizzleMode: gd.GFX10_SWIZZLE_MODE.SW_4KB_D,
    blocksX: 1,
    blocksY: 1,
    bytesPerBlock: 16,
    blockWidth: 4,
    blockHeight: 4,
    origin: { x: 2, y: 0, z: 0 },
  });
  assert.equal(badOrigin.ok, false);
  assert.equal(badOrigin.fallback, true);
  assert.equal(detiler.getStats().gpuDetileDispatches, dispatchesBeforeBad);

  // Grow staging from 4096 -> 8192 (within maxStorageBufferBindingSize): old staging retired via hook, NOT destroyed synchronously!
  const firstStaging = tailRes.stagingBuffer;
  const growRes = detiler.detileToTexture(encoder, {
    srcBuffer: src4k,
    dstTexture: { kind: 'GPUTexture', format: 'rgba8unorm' },
    swizzleMode: gd.GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 64,
    blocksY: 32, // 256B * 32 = 8192 B
    bytesPerBlock: 4,
  });
  assert.equal(growRes.ok, true);
  assert.equal(growRes.stagingBuffer.size, 8192);
  assert.equal(retiredBuffers.length, 1);
  assert.strictEqual(retiredBuffers[0].buf, firstStaging);
  assert.equal(firstStaging.destroyed, false, 'onRetireBuffer must defer destruction until after submit');

  // Upload needing > maxStorageBufferBindingSize (8192) falls back cleanly without poisoning _stagingBuffer!
  const tooBig = detiler.detileToTexture(encoder, {
    srcBuffer: src4k,
    dstTexture: { kind: 'GPUTexture', format: 'rgba8unorm' },
    swizzleMode: gd.GFX10_SWIZZLE_MODE.SW_4KB_S,
    blocksX: 64,
    blocksY: 64, // 16384 B > 8192 limit
    bytesPerBlock: 4,
  });
  assert.equal(tooBig.ok, false);
  assert.equal(tooBig.fallback, true);
  assert.equal(detiler.getStats().stagingBufferBytes, 8192, 'staging buffer must stay within maxStorageBufferBindingSize');

  // Tiny <4B buffer and missing STORAGE usage fall back cleanly
  const tinyBuf = device.createBuffer({ size: 2, usage: gd.BUFFER_USAGE.STORAGE });
  const noStorageBuf = device.createBuffer({ size: 4096, usage: gd.BUFFER_USAGE.COPY_SRC });
  assert.equal(
    detiler.detileBufferToBuffer(encoder, {
      srcBuffer: tinyBuf,
      dstBuffer: src4k,
      swizzleMode: gd.GFX10_SWIZZLE_MODE.LINEAR,
      blocksX: 1,
      blocksY: 1,
      bytesPerBlock: 4,
    }).ok,
    false
  );
  assert.equal(
    detiler.detileBufferToBuffer(encoder, {
      srcBuffer: noStorageBuf,
      dstBuffer: src4k,
      swizzleMode: gd.GFX10_SWIZZLE_MODE.LINEAR,
      blocksX: 1,
      blocksY: 1,
      bytesPerBlock: 4,
    }).ok,
    false
  );

  detiler.destroy();
});

// =============================================================================
// 5. Classic Web Worker (importScripts) compatibility across all 4 modules
// =============================================================================

test('all 4 hardened texture/detiler modules load cleanly in classic Web Worker importScripts with zero lexical leaks', () => {
  const ctx = vm.createContext({
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Math,
    Number,
    Object,
    Array,
    RegExp,
    Error,
    TypeError,
    RangeError,
  });
  ctx.self = ctx;
  ctx.globalThis = ctx;
  const files = [
    'texture_formats.js',
    'texture_packets.js',
    'texture_copy_transcode.js',
    'gpu_detiler.js',
  ];
  for (const f of files) {
    const full = resolve(WORKERS_DIR, f);
    const code = readFileSync(full, 'utf8');
    vm.runInContext(code, ctx, { filename: full });
    // Second load must also be idempotent.
    vm.runInContext(code, ctx, { filename: full });
  }
  assert.equal(typeof ctx.PlayGta6TextureFormats.resolveTextureViewFormatAndAspect, 'function');
  assert.equal(typeof ctx.PlayGta6TexturePackets.installTexturePackets, 'function');
  assert.equal(typeof ctx.PlayGta6TextureCopyTranscode.planTextureCopyTranscode, 'function');
  assert.equal(typeof ctx.PlayGta6GpuDetiler.detile3DReference, 'function');
});
