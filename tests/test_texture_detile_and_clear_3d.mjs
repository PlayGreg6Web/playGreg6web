import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const texturePacketsMod = require('../web/workers/texture_packets.js');
const gpuDetilerMod = require('../web/workers/gpu_detiler.js');
const clearTrackerMod = require('../web/workers/texture_clear_tracker.js');

const {
  TexturePackets,
  TextureScratchPool,
  alignBytesPerRow256,
  repackRowsTo256,
  calcMipUploadLayout,
  DEFAULT_MAX_TRACKED_TEXTURES,
  DEFAULT_MAX_PENDING_STAGED_TEXTURES,
  TEXTURE_FORMAT_NAMES,
} = texturePacketsMod;

const {
  GFX10_SWIZZLE_MODE,
  BUFFER_USAGE,
  DETILE_UNIFORM_U32_COUNT,
  alignBytesPerRow,
  detile2DReference,
  tile2DReference,
  detile3DReference,
  tile3DReference,
  GpuTextureDetiler,
} = gpuDetilerMod;

const {
  DIRTY_BY,
  WRITE_CLEAR_ACTION,
  TEXTURE_USAGE_RENDER_ATTACHMENT,
  TEXTURE_USAGE_STORAGE_BINDING,
  PendingTextureClear,
  TextureClearTracker,
  createTextureClearTracker,
} = clearTrackerMod;

function makeDeterministicBytes(len, seed = 1) {
  const out = new Uint8Array(len);
  let x = (seed ^ 0x9e3779b9) >>> 0;
  for (let i = 0; i < len; i += 1) {
    x = (x ^ ((x << 13) >>> 0)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ ((x << 5) >>> 0)) >>> 0;
    out[i] = (x ^ Math.imul(i, 73)) & 0xff;
  }
  return out;
}

function v2FormatCode(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `unknown v2 format ${name}`);
  return idx;
}

function buildCreateTexture2Payload({
  id,
  width,
  height,
  depthOrArrayLayers = 1,
  mipLevelCount = 1,
  sampleCount = 1,
  usage = 0x06,
  dimension = 1,
  format = 'bc7-rgba-unorm',
}) {
  const buf = new ArrayBuffer(40);
  const dv = new DataView(buf);
  dv.setUint32(0, id, true);
  dv.setUint32(4, width, true);
  dv.setUint32(8, height, true);
  dv.setUint32(12, depthOrArrayLayers, true);
  dv.setUint32(16, mipLevelCount, true);
  dv.setUint32(20, sampleCount, true);
  dv.setUint32(24, usage, true);
  dv.setUint8(28, dimension);
  dv.setUint8(29, v2FormatCode(format));
  dv.setUint8(30, 0);
  return dv;
}

function buildWriteTexturePayload({
  textureId,
  mipLevel = 0,
  originX = 0,
  originY = 0,
  originZ = 0,
  width,
  height,
  depthOrArrayLayers = 1,
  bytesPerRow = 0,
  rowsPerImage = 0,
  bytes,
}) {
  const buf = new ArrayBuffer(48 + bytes.byteLength);
  const dv = new DataView(buf);
  dv.setUint32(0, textureId, true);
  dv.setUint32(4, mipLevel, true);
  dv.setUint32(8, originX, true);
  dv.setUint32(12, originY, true);
  dv.setUint32(16, originZ, true);
  dv.setUint32(20, width, true);
  dv.setUint32(24, height, true);
  dv.setUint32(28, depthOrArrayLayers, true);
  dv.setUint32(32, bytesPerRow, true);
  dv.setUint32(36, rowsPerImage, true);
  dv.setUint32(40, bytes.byteLength, true);
  new Uint8Array(buf, 48).set(bytes);
  return dv;
}

function createMockTextureProcessor() {
  let nextHandle = 1;
  let encoderSeq = 1;
  const directWrites = [];
  const stagedWrites = [];
  const createdTextures = [];
  let flushCount = 0;

  const device = {
    features: new Set(['texture-compression-bc']),
    queue: {
      writeTexture(dst, data, layout, size) {
        const bytes = data instanceof Uint8Array
          ? data.slice()
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
        directWrites.push({
          texture: dst.texture,
          mipLevel: dst.mipLevel,
          origin: { ...dst.origin },
          aspect: dst.aspect,
          layout: { ...layout },
          size: { ...size },
          bytes,
        });
      },
      writeBuffer() {},
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        dimension: desc.dimension || '2d',
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        createView() {
          return { kind: 'GPUTextureView', handle: nextHandle++ };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createBuffer(desc) {
      return { kind: 'GPUBuffer', handle: nextHandle++, size: desc.size, usage: desc.usage };
    },
    createCommandEncoder() {
      return {
        id: encoderSeq++,
        copyBufferToTexture() {},
        copyBufferToBuffer() {},
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
  };

  const processor = {
    device,
    textures: new Map(),
    textureViews: new Map(),
    _pendingEncoder: null,
    _hasPendingUploadCommands: false,
    stagingPool: {
      _destroyed: false,
      stageTextureUpload(encoder, texture, data, layout) {
        stagedWrites.push({
          encoder,
          texture,
          bytes: data.slice(),
          layout: {
            width: layout.width,
            height: layout.height,
            depthOrArrayLayers: layout.depthOrArrayLayers,
            mipLevel: layout.mipLevel,
            origin: { ...layout.origin },
            bytesPerRow: layout.bytesPerRow,
            rowsPerImage: layout.rowsPerImage,
            aspect: layout.aspect,
          },
        });
      },
    },
    _ensurePendingEncoder() {
      if (!this._pendingEncoder) {
        this._pendingEncoder = device.createCommandEncoder();
      }
      return this._pendingEncoder;
    },
    _flushPendingUploads() {
      flushCount += 1;
      this._pendingEncoder = null;
      this._hasPendingUploadCommands = false;
    },
    _destroyTextureIfPresent(id) {
      const existing = this.textures.get(id);
      if (existing) {
        existing.destroy();
        this.textures.delete(id);
      }
      this.textureViews.delete(id);
    },
  };

  return {
    processor,
    device,
    directWrites,
    stagedWrites,
    createdTextures,
    getFlushCount: () => flushCount,
  };
}

function createMockComputeDevice({ failCreateBuffer = false, failCreateBindGroup = false, limits = {} } = {}) {
  let nextId = 1;
  const buffers = [];
  const bindGroups = [];
  const pipelines = [];
  const dispatches = [];
  const copies = [];
  const uniformWrites = [];

  const device = {
    limits: {
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      ...limits,
    },
    queue: {
      writeBuffer(buffer, offset, data) {
        const u32 = new Uint32Array(data.buffer, data.byteOffset, data.byteLength >>> 2);
        uniformWrites.push({ buffer, offset, words: Array.from(u32) });
      },
    },
    createShaderModule(desc) {
      return { id: nextId++, label: desc.label, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { id: nextId++, label: desc.label, entries: desc.entries.slice() };
    },
    createPipelineLayout(desc) {
      return { id: nextId++, label: desc.label };
    },
    createComputePipeline(desc) {
      const p = { id: nextId++, label: desc.label };
      pipelines.push(p);
      return p;
    },
    createBuffer(desc) {
      if (failCreateBuffer) {
        throw new Error('simulated OOM');
      }
      const buf = {
        id: nextId++,
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroyCalls: 0,
        destroy() {
          this.destroyed = true;
          this.destroyCalls += 1;
        },
      };
      buffers.push(buf);
      return buf;
    },
    createBindGroup(desc) {
      if (failCreateBindGroup) {
        throw new Error('simulated bindGroup error');
      }
      const bg = {
        id: nextId++,
        label: desc.label,
        destroyed: false,
        entries: desc.entries.map((e) => ({ binding: e.binding, buffer: e.resource.buffer })),
      };
      bindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          let boundGroup = null;
          return {
            setPipeline() {},
            setBindGroup(_idx, bg) {
              boundGroup = bg;
            },
            dispatchWorkgroups(wx, wy, wz = 1) {
              dispatches.push({ boundGroup, wx, wy, wz });
            },
            end() {},
          };
        },
        copyBufferToTexture(src, dst, extent) {
          copies.push({
            src: { ...src },
            dst: { texture: dst.texture, mipLevel: dst.mipLevel, origin: { ...dst.origin }, aspect: dst.aspect },
            extent: { ...extent },
          });
        },
      };
    },
  };

  return { device, buffers, bindGroups, pipelines, dispatches, copies, uniformWrites };
}

test('3D world BC1-BC7 & HDR/depth uploads: exact 256B bytesPerRow alignment without corrupting tight blocks, full mip chains & 6-face cubemaps', () => {
  const { processor, directWrites, stagedWrites } = createMockTextureProcessor();
  const tp = new TexturePackets(processor, null);

  // 1) Full BC7 6-face cubemap with NPOT/tail mips (50x50 -> 25x25 -> 12x12 -> 6x6 -> 3x3 -> 1x1).
  const createCube = buildCreateTexture2Payload({
    id: 100,
    width: 50,
    height: 50,
    depthOrArrayLayers: 6,
    mipLevelCount: 6,
    usage: 0x06,
    format: 'bc7-rgba-unorm',
  });
  tp.handlePacket(35, createCube, 0, createCube.byteLength);
  assert.equal(tp.getStats().errors, 0);

  const mipDims = [50, 25, 12, 6, 3, 1];
  for (let mip = 0; mip < mipDims.length; mip += 1) {
    const dim = mipDims[mip];
    const layout = calcMipUploadLayout('bc7-rgba-unorm', dim, dim, 6);
    const tightSrc = makeDeterministicBytes(layout.tightTotalBytes, 100 + mip);
    const pkt = buildWriteTexturePayload({
      textureId: 100,
      mipLevel: mip,
      width: dim,
      height: dim,
      depthOrArrayLayers: 6,
      bytesPerRow: layout.unalignedBytesPerRow,
      rowsPerImage: layout.rowsPerImage,
      bytes: tightSrc,
    });
    const beforeStaged = stagedWrites.length;
    tp.handlePacket(13, pkt, 0, pkt.byteLength);
    assert.equal(stagedWrites.length, beforeStaged + 1, `mip ${mip} (${dim}x${dim}x6) should stage with 256B repack`);

    const call = stagedWrites[stagedWrites.length - 1];
    assert.equal(call.layout.mipLevel, mip);
    assert.equal(call.layout.width, layout.copyWidth, `BC7 mip ${mip} physical width must be 4-aligned`);
    assert.equal(call.layout.height, layout.copyHeight, `BC7 mip ${mip} physical height must be 4-aligned`);
    assert.equal(call.layout.depthOrArrayLayers, 6);
    assert.equal(call.layout.bytesPerRow % 256, 0);
    assert.equal(call.layout.bytesPerRow, alignBytesPerRow256(layout.unalignedBytesPerRow));
    assert.equal(call.layout.rowsPerImage, layout.rowsPerImage);

    // Verify 100% lossless bit-exact block preservation across every face and row, plus zero padding tails.
    const totalRows = layout.rowsPerImage * 6;
    for (let row = 0; row < totalRows; row += 1) {
      const srcOff = row * layout.unalignedBytesPerRow;
      const dstOff = row * call.layout.bytesPerRow;
      for (let b = 0; b < layout.unalignedBytesPerRow; b += 1) {
        assert.equal(
          call.bytes[dstOff + b],
          tightSrc[srcOff + b],
          `mip ${mip} row ${row} byte ${b} must match source exactly`
        );
      }
      for (let b = layout.unalignedBytesPerRow; b < call.layout.bytesPerRow; b += 1) {
        assert.equal(call.bytes[dstOff + b], 0, `mip ${mip} row ${row} padding byte ${b} must be zero`);
      }
    }
  }

  // 2) Uncompressed HDR (rgba16float 8B), R32F (4B), and depth32float (4B) uploads:
  //    both unaligned (repacked via staging) and 256B-aligned (zero-copy direct queue.writeTexture).
  const formats = [
    { id: 201, format: 'rgba16float', w: 19, h: 7, bpp: 8, expectDirect: false }, // 152B -> 256B
    { id: 202, format: 'rgba16float', w: 32, h: 8, bpp: 8, expectDirect: true }, // 256B aligned
    { id: 203, format: 'r32float', w: 30, h: 12, bpp: 4, expectDirect: false }, // 120B -> 256B
    { id: 204, format: 'depth32float', w: 64, h: 16, bpp: 4, expectDirect: true }, // 256B aligned
    { id: 205, format: 'bc1-rgba-unorm', w: 12, h: 12, bpp: 0, expectDirect: false }, // 3*8=24B -> 256B
  ];
  for (const tc of formats) {
    const cPkt = buildCreateTexture2Payload({
      id: tc.id,
      width: tc.w,
      height: tc.h,
      mipLevelCount: 1,
      usage: 0x06,
      format: tc.format,
    });
    tp.handlePacket(35, cPkt, 0, cPkt.byteLength);
    const l = calcMipUploadLayout(tc.format, tc.w, tc.h, 1);
    const src = makeDeterministicBytes(l.tightTotalBytes, tc.id);
    const wPkt = buildWriteTexturePayload({
      textureId: tc.id,
      width: tc.w,
      height: tc.h,
      bytesPerRow: l.unalignedBytesPerRow,
      rowsPerImage: l.rowsPerImage,
      bytes: src,
    });
    const dBefore = directWrites.length;
    const sBefore = stagedWrites.length;
    tp.handlePacket(13, wPkt, 0, wPkt.byteLength);
    if (tc.expectDirect) {
      assert.equal(directWrites.length, dBefore + 1, `${tc.format} ${tc.w}x${tc.h} should take direct path`);
      assert.deepEqual(directWrites[directWrites.length - 1].bytes, src);
    } else {
      assert.equal(stagedWrites.length, sBefore + 1, `${tc.format} ${tc.w}x${tc.h} should repack via staging`);
      const rec = stagedWrites[stagedWrites.length - 1];
      assert.equal(rec.layout.bytesPerRow, alignBytesPerRow256(l.unalignedBytesPerRow));
      for (let r = 0; r < l.rowsPerImage; r += 1) {
        assert.deepEqual(
          rec.bytes.subarray(r * rec.layout.bytesPerRow, r * rec.layout.bytesPerRow + l.unalignedBytesPerRow),
          src.subarray(r * l.unalignedBytesPerRow, (r + 1) * l.unalignedBytesPerRow)
        );
      }
    }
  }

  // 3) Verify word-copy fast path with non-zero byteOffset on source & scratch views (repackRowsTo256).
  const backing = new ArrayBuffer(128 + 192 * 8);
  const srcWithOffset = new Uint8Array(backing, 64, 192 * 8);
  srcWithOffset.set(makeDeterministicBytes(192 * 8, 777));
  const scratchBacking = new ArrayBuffer(128 + 256 * 8);
  const scratchWithOffset = new Uint8Array(scratchBacking, 32, 256 * 8);
  scratchWithOffset.fill(0xee);
  const repacked = repackRowsTo256(srcWithOffset, 192, 8, 1, scratchWithOffset);
  assert.equal(repacked.repacked, true);
  assert.equal(repacked.bytesPerRow, 256);
  for (let r = 0; r < 8; r += 1) {
    assert.deepEqual(
      repacked.data.subarray(r * 256, r * 256 + 192),
      srcWithOffset.subarray(r * 192, (r + 1) * 192)
    );
    for (let p = 192; p < 256; p += 1) {
      assert.equal(repacked.data[r * 256 + p], 0);
    }
  }

  tp.destroy();
});

test('TexturePackets: bounded tracking caps, encoder-scoped pending staged pruning, destroyResource, and onDeviceLost recovery', () => {
  const { processor, getFlushCount } = createMockTextureProcessor();
  let nextDeviceLostCalls = 0;
  const mockNext = {
    handlePacket() {
      return false;
    },
    destroyResource() {},
    onDeviceLost() {
      nextDeviceLostCalls += 1;
    },
    reset() {},
    destroy() {},
  };

  const tp = new TexturePackets(processor, mockNext, {
    maxTrackedTextures: 4,
    maxPendingStagedTextures: 3,
    maxScratchBytes: 4096,
  });

  assert.equal(DEFAULT_MAX_TRACKED_TEXTURES, 16384);
  assert.equal(DEFAULT_MAX_PENDING_STAGED_TEXTURES, 4096);
  assert.equal(tp.maxTrackedTextures, 4);

  // Stream 10 textures (> cap of 4): ID-keyed maps stay strictly bounded to 4.
  for (let id = 1; id <= 10; id += 1) {
    const pkt = buildCreateTexture2Payload({
      id,
      width: 16,
      height: 16,
      usage: 0x06,
      format: 'bc7-rgba-unorm',
    });
    tp.handlePacket(35, pkt, 0, pkt.byteLength);
    assert.ok(tp.trackedTextureCount <= 4, `trackedTextureCount must stay <= 4 (got ${tp.trackedTextureCount})`);
  }
  assert.equal(tp.trackedTextureCount, 4);
  assert.equal(tp.evictedTextureMetaCount, 6);
  assert.equal(tp.getCacheStats().trackedTextures, 4);
  assert.equal(tp.getCacheStats().trackedFormats, 4);

  // Staged uploads on textures 7, 8, 9, 10 cap _pendingStagedTextures to 3 on the active encoder.
  const bcBytes = makeDeterministicBytes(16 * 16, 42); // 4x4 blocks * 16B = 256B total (64B/row -> staged)
  for (const id of [7, 8, 9, 10]) {
    const wp = buildWriteTexturePayload({
      textureId: id,
      width: 16,
      height: 16,
      bytesPerRow: 64,
      rowsPerImage: 4,
      bytes: bcBytes,
    });
    tp.handlePacket(13, wp, 0, wp.byteLength);
  }
  assert.equal(tp.getCacheStats().pendingStagedTextures, 3);

  // Destroying texture 10 immediately removes it from tracked maps AND _pendingStagedTextures.
  tp.destroyResource(10);
  assert.equal(tp.trackedTextureCount, 3);
  assert.equal(tp.getCacheStats().pendingStagedTextures, 2);

  // Simulating encoder swap (previous encoder submitted): next staged upload resets the pending set cleanly.
  processor._pendingEncoder = null;
  processor._hasPendingUploadCommands = false;
  const wp7 = buildWriteTexturePayload({
    textureId: 7,
    width: 16,
    height: 16,
    bytesPerRow: 64,
    rowsPerImage: 4,
    bytes: bcBytes,
  });
  tp.handlePacket(13, wp7, 0, wp7.byteLength);
  assert.equal(tp.getCacheStats().pendingStagedTextures, 1);

  // Direct write to texture 7 flushes pending encoder and clears pending staged set.
  const alignedTex = buildCreateTexture2Payload({
    id: 7,
    width: 64,
    height: 4,
    usage: 0x06,
    format: 'rgba8unorm',
  });
  // First direct write on tex 7 (before overwrite) must flush!
  const directBytes = makeDeterministicBytes(256 * 4, 99);
  const directRes = tp.writeTexture(
    { texture: processor.textures.get(7), mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
    directBytes,
    { offset: 0, bytesPerRow: 256, rowsPerImage: 4 },
    { width: 16, height: 16, depthOrArrayLayers: 1 },
    7
  );
  assert.equal(directRes.uploaded, true);
  assert.equal(getFlushCount(), 1);
  assert.equal(tp.getCacheStats().pendingStagedTextures, 0);

  // onDeviceLost() clears metadata, pending staged textures, scratch buffer, and forwards to next.
  assert.ok(tp.getCacheStats().scratchBufferBytes > 0);
  const statsBeforeLost = tp.getStats();
  tp.onDeviceLost();
  assert.equal(nextDeviceLostCalls, 1);
  assert.equal(tp.deviceLostResets, 1);
  assert.equal(tp.trackedTextureCount, 0);
  assert.equal(tp.getCacheStats().trackedFormats, 0);
  assert.equal(tp.getCacheStats().pendingStagedTextures, 0);
  assert.equal(tp.getCacheStats().scratchBufferBytes, 0);
  assert.equal(tp._reusableCopyTexture.texture, null);
  // Telemetry preserved by default unless resetCounters: true.
  assert.equal(tp.getStats().uploadCount, statsBeforeLost.uploadCount);

  // Handler remains usable after onDeviceLost().
  tp.handlePacket(35, alignedTex, 0, alignedTex.byteLength);
  assert.equal(tp.trackedTextureCount, 1);

  tp.onDeviceLost({ resetCounters: true });
  assert.equal(tp.getStats().uploadCount, 0);
  assert.equal(tp.deviceLostResets, 2);

  tp.destroy();
});

test('GpuTextureDetiler: bounded scratch reuse, LRU bind-group eviction/pruning, zero-alloc out path, trimStaging & onDeviceLost', () => {
  const gpu1 = createMockComputeDevice();
  const detiler = new GpuTextureDetiler({
    device: gpu1.device,
    maxStagingBytes: 64 * 1024,
    maxBindGroupCacheEntries: 3,
  });

  const makeSrcBuf = (size) =>
    gpu1.device.createBuffer({
      size,
      usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST,
    });

  const dstTex = { kind: 'GPUTexture', id: 1 };
  const encoder = gpu1.device.createCommandEncoder();
  const outScratch = {};

  // 1) Reuse a single compiled pipeline, uniform buffer, and bounded staging buffer across BC7 mip levels + 6 cubemap faces.
  const srcA = makeSrcBuf(65536);
  const mipBlocks = [
    { bx: 8, by: 8, copyW: 32, copyH: 32, mip: 0 },
    { bx: 4, by: 4, copyW: 16, copyH: 16, mip: 1 },
    { bx: 2, by: 2, copyW: 8, copyH: 8, mip: 2 },
    { bx: 1, by: 1, copyW: 2, copyH: 2, mip: 3 }, // BC7 2x2 tail mip -> 4x4 copy extent
    { bx: 1, by: 1, copyW: 1, copyH: 1, mip: 4 }, // BC7 1x1 tail mip -> 4x4 copy extent
  ];
  for (let face = 0; face < 6; face += 1) {
    for (const m of mipBlocks) {
      const res = detiler.detileToTexture(
        encoder,
        {
          swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_D,
          blocksX: m.bx,
          blocksY: m.by,
          bytesPerBlock: 16,
          blockWidth: 4,
          blockHeight: 4,
          copyWidth: m.copyW,
          copyHeight: m.copyH,
          mipLevel: m.mip,
          arrayLayer: face,
          srcBuffer: srcA,
          dstTexture: dstTex,
        },
        outScratch
      );
      assert.equal(res, outScratch, 'detileToTexture must write directly into caller-provided out object');
      assert.equal(res.ok, true);
      assert.equal(res.bytesPerRow % 256, 0);
      assert.equal(res.copiedToTexture, true);
    }
  }
  assert.equal(gpu1.pipelines.length, 1, 'single lazily compiled pipeline reused across all 30 dispatches');
  assert.equal(gpu1.bindGroups.length, 1, 'same (srcA, staging) pair hits LRU bind-group cache 29 times');
  const stats1 = detiler.getStats();
  assert.equal(stats1.gpuDetileDispatches, 30);
  assert.equal(stats1.bindGroupCacheSize, 1);
  assert.equal(stats1.bindGroupCacheHits, 29);
  assert.equal(stats1.bindGroupCacheMisses, 1);
  assert.equal(stats1.bindGroupCacheEvictions, 0);
  // Check tail mip 1x1 copy extent was rounded to 4x4 on face 5.
  const lastCopy = gpu1.copies[gpu1.copies.length - 1];
  assert.equal(lastCopy.dst.mipLevel, 4);
  assert.equal(lastCopy.dst.origin.z, 5);
  assert.equal(lastCopy.extent.width, 4);
  assert.equal(lastCopy.extent.height, 4);
  assert.equal(lastCopy.src.bytesPerRow, 256);

  // 2) LRU bind-group cache stays strictly bounded to maxBindGroupCacheEntries=3.
  const srcB = makeSrcBuf(4096);
  const srcC = makeSrcBuf(4096);
  const srcD = makeSrcBuf(4096);
  for (const buf of [srcB, srcC, srcD]) {
    const r = detiler.detileToTexture(
      encoder,
      {
        swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
        blocksX: 4,
        blocksY: 4,
        bytesPerBlock: 4,
        srcBuffer: buf,
        dstTexture: dstTex,
      },
      outScratch
    );
    assert.equal(r.ok, true);
  }
  assert.equal(detiler.getStats().bindGroupCacheSize, 3);
  assert.equal(detiler.getStats().bindGroupCacheEvictions, 1);

  // 3) Opportunistic dead-buffer pruning when cached srcBuffers are destroyed externally:
  //    LRU order is srcD (head) -> srcC -> srcB (tail). Destroying srcD prunes it on hit of srcC;
  //    destroying srcB prunes it during a miss walk for srcA without evicting a live entry.
  srcD.destroy();
  const rAfterDestroyHead = detiler.detileToTexture(
    encoder,
    {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
      blocksX: 4,
      blocksY: 4,
      bytesPerBlock: 4,
      srcBuffer: srcC,
      dstTexture: dstTex,
    },
    outScratch
  );
  assert.equal(rAfterDestroyHead.ok, true);
  assert.equal(detiler.getStats().bindGroupCacheSize, 2, 'destroyed head srcD pruned on sight');

  srcB.destroy();
  const evictionsBeforeMiss = detiler.getStats().bindGroupCacheEvictions;
  const rAfterDestroyTail = detiler.detileToTexture(
    encoder,
    {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
      blocksX: 4,
      blocksY: 4,
      bytesPerBlock: 4,
      srcBuffer: srcA,
      dstTexture: dstTex,
    },
    outScratch
  );
  assert.equal(rAfterDestroyTail.ok, true);
  assert.equal(detiler.getStats().bindGroupCacheSize, 2, 'destroyed tail srcB pruned on miss walk');
  assert.equal(detiler.getStats().bindGroupCacheEvictions, evictionsBeforeMiss, 'pruned dead slot reused without live eviction');

  // 4) trimStaging() releases staging buffer + invalidates staging bind groups while keeping pipeline compiled.
  const reclaimed = detiler.trimStaging(0);
  assert.ok(reclaimed > 0);
  assert.equal(detiler.getStats().stagingBufferBytes, 0);
  assert.equal(detiler.getStats().bindGroupCacheSize, 0);
  assert.equal(detiler.pipelineCompiled, true);

  // 5) Oversized staging request (> maxStagingBytes) falls back gracefully without allocating.
  const oversizedRes = detiler.detileToTexture(
    encoder,
    {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_D,
      blocksX: 256,
      blocksY: 256,
      bytesPerBlock: 16,
      srcBuffer: srcA,
      dstTexture: dstTex,
    },
    outScratch
  );
  assert.equal(oversizedRes.ok, false);
  assert.equal(oversizedRes.fallback, true);
  assert.equal(detiler.getStats().stagingBufferBytes, 0);

  // 6) onDeviceLost() destroys GPU buffers, clears pipeline & bind-group cache, and blocks lost device until rebound.
  const reheat = detiler.detileToTexture(encoder, {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
    blocksX: 4,
    blocksY: 4,
    bytesPerBlock: 4,
    srcBuffer: srcC,
    dstTexture: dstTex,
  });
  assert.equal(reheat.ok, true);
  detiler.onDeviceLost();
  assert.equal(detiler.pipelineCompiled, false);
  assert.equal(detiler.getStats().stagingBufferBytes, 0);
  assert.equal(detiler.getStats().bindGroupCacheSize, 0);
  assert.equal(detiler.getStats().deviceLostResets, 1);
  assert.equal(detiler.canDetile({ swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S, blocksX: 4, blocksY: 4, bytesPerBlock: 4 }), false);

  // Rebind replacement device via onDeviceLost(gpu2.device) -> cleanly recompiles and dispatches.
  const gpu2 = createMockComputeDevice();
  detiler.onDeviceLost(gpu2.device);
  assert.equal(detiler.getStats().deviceLostResets, 2);
  const src2 = gpu2.device.createBuffer({
    size: 4096,
    usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST,
  });
  const enc2 = gpu2.device.createCommandEncoder();
  const recovered = detiler.detileToTexture(enc2, {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S_X,
    pipeBankXor: 0x3c,
    blocksX: 4,
    blocksY: 4,
    bytesPerBlock: 8,
    srcBuffer: src2,
    dstTexture: dstTex,
  });
  assert.equal(recovered.ok, true);
  assert.equal(gpu2.pipelines.length, 1);
  assert.equal(gpu2.uniformWrites[0].words.length, DETILE_UNIFORM_U32_COUNT);

  // 7) Graceful fallback when createBuffer or createBindGroup throws on a failing device.
  const failingBufGpu = createMockComputeDevice({ failCreateBuffer: true });
  const failDetiler1 = new GpuTextureDetiler(failingBufGpu.device);
  const f1 = failDetiler1.detileToTexture(failingBufGpu.device.createCommandEncoder(), {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
    blocksX: 4,
    blocksY: 4,
    bytesPerBlock: 4,
    srcBuffer: { size: 4096, usage: BUFFER_USAGE.STORAGE },
    dstTexture: dstTex,
  });
  assert.equal(f1.ok, false);
  assert.equal(f1.fallback, true);
  failDetiler1.destroy();

  const failingBgGpu = createMockComputeDevice({ failCreateBindGroup: true });
  const failDetiler2 = new GpuTextureDetiler(failingBgGpu.device);
  const f2 = failDetiler2.detileBufferToBuffer(failingBgGpu.device.createCommandEncoder(), {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
    blocksX: 4,
    blocksY: 4,
    bytesPerBlock: 4,
    srcBuffer: { size: 4096, usage: BUFFER_USAGE.STORAGE },
    dstBuffer: { size: 4096, usage: BUFFER_USAGE.STORAGE },
  });
  assert.equal(f2.ok, false);
  assert.equal(f2.fallback, true);
  failDetiler2.destroy();

  // 8) 6-face cubemap / 2D-array and 3D thick-S3 volume reference round-trip (reused sliceParams).
  const cubeLinear = makeDeterministicBytes(8 * 8 * 16 * 6, 303);
  const cubeTiled = tile3DReference(
    {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_D,
      blocksX: 8,
      blocksY: 8,
      depth: 6,
      bytesPerBlock: 16,
      isArray: true,
    },
    cubeLinear
  );
  assert.equal(cubeTiled.ok, true);
  const cubeDetiled = detile3DReference(
    {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_D,
      blocksX: 8,
      blocksY: 8,
      depth: 6,
      bytesPerBlock: 16,
      isArray: true,
      dstRowPitchBytes: alignBytesPerRow(8 * 16),
    },
    cubeTiled.tiledBytes
  );
  assert.equal(cubeDetiled.ok, true);
  assert.equal(cubeDetiled.rowPitchBytes, 256);
  for (let z = 0; z < 6; z += 1) {
    for (let y = 0; y < 8; y += 1) {
      const linOff = (z * 8 + y) * 128;
      const dstOff = (z * 8 + y) * 256;
      assert.deepEqual(cubeDetiled.dstBytes.subarray(dstOff, dstOff + 128), cubeLinear.subarray(linOff, linOff + 128));
    }
  }

  const volLinear = makeDeterministicBytes(8 * 8 * 8 * 4, 404);
  const volTiled = tile3DReference(
    {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
      blocksX: 8,
      blocksY: 8,
      depth: 8,
      bytesPerBlock: 4,
      isArray: false,
    },
    volLinear
  );
  assert.equal(volTiled.ok, true);
  const volDetiled = detile3DReference(
    {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
      blocksX: 8,
      blocksY: 8,
      depth: 8,
      bytesPerBlock: 4,
      isArray: false,
    },
    volTiled.tiledBytes
  );
  assert.equal(volDetiled.ok, true);
  assert.deepEqual(volDetiled.dstBytes, volLinear);

  // Confirm 2D tile/detile exactness with 256B row alignment for RGBA16F (8B).
  const hdrLin = makeDeterministicBytes(11 * 9 * 8, 505);
  const hdrTiled = tile2DReference(
    { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S_X, pipeBankXor: 0x17, blocksX: 11, blocksY: 9, bytesPerBlock: 8 },
    hdrLin
  );
  assert.equal(hdrTiled.ok, true);
  const hdrDetiled = detile2DReference(
    {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S_X,
      pipeBankXor: 0x17,
      blocksX: 11,
      blocksY: 9,
      bytesPerBlock: 8,
      dstRowPitchBytes: alignBytesPerRow(11 * 8),
    },
    hdrTiled.tiledBytes
  );
  assert.equal(hdrDetiled.ok, true);
  assert.equal(hdrDetiled.rowPitchBytes, 256);
  for (let y = 0; y < 9; y += 1) {
    assert.deepEqual(hdrDetiled.dstBytes.subarray(y * 256, y * 256 + 88), hdrLin.subarray(y * 88, (y + 1) * 88));
  }

  detiler.destroy();
  assert.equal(detiler.isDestroyed, true);
});

test('TextureClearTracker: BC tail-mip & NPOT clear elision, bounded eviction/pooling, destroy pruning & onDeviceLost cleanup', () => {
  const evictedPendingIds = [];
  const tracker = createTextureClearTracker({
    maxTrackedTextures: 5,
    maxPendingClears: 3,
    onEvictPendingClear(id, pending) {
      evictedPendingIds.push({ id, hadInfo: pending.info !== null });
    },
  });

  // 1) BC7 NPOT 50x50 full 6-level mip chain (logical dims 50, 25, 12, 6, 3, 1):
  //    logical dimensions from WriteTexture packets MUST elide every mip including 3x3 & 1x1 tail mips!
  const bc7Geom = {
    width: 50,
    height: 50,
    depthOrArrayLayers: 1,
    mipLevelCount: 6,
    dimension: '2d',
    blockW: 4,
    blockH: 4,
    blockBytes: 16,
    usage: 0x06,
    info: { texture: { id: 1 } },
  };
  tracker.registerTexture(1, { usage: 0x06 });
  tracker.markDirty(1, DIRTY_BY.CPU_WRITE);

  const schedOut = {};
  const sched = tracker.scheduleClear(1, bc7Geom, schedOut);
  assert.equal(sched, schedOut);
  assert.equal(sched.scheduled, true);
  assert.equal(tracker.pendingCount, 1);

  const logicalMips = [50, 25, 12, 6, 3, 1];
  for (let m = 0; m < logicalMips.length; m += 1) {
    const dim = logicalMips[m];
    const act = tracker.noteWriteArgs(1, m, 0, 0, 0, dim, dim, 1, true);
    if (m < logicalMips.length - 1) {
      assert.equal(act, WRITE_CLEAR_ACTION.ELIDED_PARTIAL, `BC7 mip ${m} (${dim}x${dim}) should elide partially`);
    } else {
      assert.equal(act, WRITE_CLEAR_ACTION.ELIDED_ALL, `BC7 final tail mip ${m} (${dim}x${dim}) should complete full elision`);
    }
  }
  assert.equal(tracker.pendingCount, 0);
  assert.equal(tracker.clearsElidedByWrite, 1);
  assert.equal(tracker.getStats().pendingPoolSize, 1, 'elided PendingTextureClear recycled into bounded pool');

  // 2) BC7 misaligned origin returns NEEDS_FLUSH; partial block-row coverage keeps planZeroCopies block-aligned.
  const pcBc = new PendingTextureClear({
    width: 16,
    height: 16,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    dimension: '2d',
    blockW: 4,
    blockH: 4,
    blockBytes: 16,
  });
  assert.equal(pcBc.noteWrite(0, 2, 0, 0, 16, 4, 1, false), false, 'misaligned BC originX must flush');
  assert.equal(pcBc.noteWrite(0, 0, 2, 0, 16, 4, 1, false), false, 'misaligned BC originY must flush');
  // Write 6 logical rows (rounds to 8 texels = 2 block rows): remaining zero copy must start at y=8 (never y=4!).
  assert.equal(pcBc.noteWrite(0, 0, 0, 0, 16, 6, 1, false), true);
  const remPlan = pcBc.planZeroCopies();
  assert.equal(remPlan.copies.length, 1);
  assert.equal(remPlan.copies[0].y, 8);
  assert.equal(remPlan.copies[0].height, 8);
  assert.equal(remPlan.copies[0].bytesPerRow, 256);

  // Covering remaining rows makes planZeroCopies return empty immediately in O(1).
  assert.equal(pcBc.noteWrite(0, 0, 8, 0, 16, 8, 1, false), true);
  assert.equal(pcBc.isPending(), false);
  assert.equal(pcBc.planZeroCopies().copies.length, 0);

  // 3) Bounded maxTrackedTextures=5 & maxPendingClears=3 eviction across streaming burst.
  for (let id = 10; id < 22; id += 1) {
    tracker.registerTexture(id, { usage: TEXTURE_USAGE_RENDER_ATTACHMENT | 0x06 });
    tracker.scheduleClear(id, {
      width: 8,
      height: 8,
      depthOrArrayLayers: 1,
      mipLevelCount: 1,
      dimension: '2d',
      blockW: 1,
      blockH: 1,
      blockBytes: 4,
      usage: TEXTURE_USAGE_RENDER_ATTACHMENT | 0x06,
      info: { texture: { id } },
    });
    assert.ok(tracker.trackedCount <= 5, 'trackedCount must never exceed maxTrackedTextures');
    assert.ok(tracker.pendingCount <= 3, 'pendingCount must never exceed maxPendingClears');
  }
  assert.ok(tracker.getStats().trackedEvictions > 0);
  assert.ok(tracker.getStats().pendingClearEvictions > 0);
  assert.ok(evictedPendingIds.length === tracker.getStats().pendingClearEvictions);
  assert.ok(evictedPendingIds.every((e) => e.hadInfo === true));

  // 4) destroyTexture immediately removes state & pending clear and clears pending.info.
  const liveIds = [19, 20, 21];
  const pending21 = tracker.getPendingClear(21);
  assert.ok(pending21 && pending21.info !== null);
  tracker.destroyTexture(21);
  assert.equal(tracker.hasPendingClear(21), false);
  assert.equal(pending21.info, null, 'destroyed texture pending.info strong reference must be cleared');

  // 5) onDeviceLost() clears all maps, pending clears, and recycle pools while staying usable.
  const pending20 = tracker.getPendingClear(liveIds[1]);
  assert.ok(pending20 && pending20.info !== null);
  tracker.onDeviceLost();
  assert.equal(pending20.info, null);
  assert.equal(tracker.trackedCount, 0);
  assert.equal(tracker.pendingCount, 0);
  assert.equal(tracker.getStats().statePoolSize, 0);
  assert.equal(tracker.getStats().pendingPoolSize, 0);
  assert.equal(tracker.getStats().deviceLostResets, 1);
  assert.equal(tracker.isDestroyed, false);

  // Tracker remains functional after device loss.
  tracker.registerTexture(99, { usage: TEXTURE_USAGE_STORAGE_BINDING });
  assert.equal(tracker.isClean(99), false);
  assert.equal(tracker.trackedCount, 1);

  // 6) Oversized PendingTextureClear (> 256 subresources) is NOT pinned into _pendingPool on delete.
  tracker.scheduleClear(99, {
    width: 16,
    height: 16,
    depthOrArrayLayers: 512,
    mipLevelCount: 1,
    dimension: '2d',
    blockW: 1,
    blockH: 1,
    blockBytes: 4,
    usage: TEXTURE_USAGE_STORAGE_BINDING,
  });
  tracker.deleteTexture(99);
  assert.equal(tracker.getStats().pendingPoolSize, 0, 'oversized _covered array must not be retained in recycle pool');

  // 7) destroy() clears everything and marks tracker permanently destroyed.
  tracker.destroy();
  assert.equal(tracker.isDestroyed, true);
  assert.equal(tracker.trackedCount, 0);
  assert.equal(tracker.pendingCount, 0);
  tracker.registerTexture(100, { usage: 0x06 });
  assert.equal(tracker.trackedCount, 0);
});

test('Dual classic Web Worker (importScripts + globalThis.PlayGta6*) and Node CommonJS exports across all 3 modules', () => {
  const modules = [
    {
      file: 'texture_packets.js',
      globalName: 'PlayGta6TexturePackets',
      cjs: texturePacketsMod,
      requiredKeys: [
        'TexturePackets',
        'TextureScratchPool',
        'installTexturePackets',
        'alignBytesPerRow256',
        'repackRowsTo256',
        'calcMipUploadLayout',
        'DEFAULT_MAX_TRACKED_TEXTURES',
      ],
    },
    {
      file: 'gpu_detiler.js',
      globalName: 'PlayGta6GpuDetiler',
      cjs: gpuDetilerMod,
      requiredKeys: [
        'GpuTextureDetiler',
        'GFX10_SWIZZLE_MODE',
        'alignBytesPerRow',
        'detile2DReference',
        'detile3DReference',
        'buildGfx10DetileWgsl',
      ],
    },
    {
      file: 'texture_clear_tracker.js',
      globalName: 'PlayGta6TextureClearTracker',
      cjs: clearTrackerMod,
      requiredKeys: [
        'TextureClearTracker',
        'PendingTextureClear',
        'createTextureClearTracker',
        'DIRTY_BY',
        'WRITE_CLEAR_ACTION',
      ],
    },
  ];

  // Classic Web Worker VM context (no module/exports/require, only self/globalThis).
  const vmCtx = vm.createContext({
    console,
    Uint8Array,
    Uint32Array,
    Int32Array,
    ArrayBuffer,
    DataView,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Math,
    Number,
    Object,
    Array,
    RangeError,
    TypeError,
    Error,
  });
  vmCtx.self = vmCtx;
  vmCtx.globalThis = vmCtx;

  for (const mod of modules) {
    const src = readFileSync(path.join(WORKERS_DIR, mod.file), 'utf8');
    // Load twice to simulate duplicate importScripts with zero lexical collisions.
    assert.doesNotThrow(() => {
      vm.runInContext(src, vmCtx, { filename: mod.file });
      vm.runInContext(src, vmCtx, { filename: mod.file });
    }, `${mod.file} must load twice cleanly in classic Web Worker scope`);

    const workerApi = vmCtx[mod.globalName];
    assert.ok(workerApi && typeof workerApi === 'object', `${mod.globalName} must attach to globalThis`);

    for (const key of mod.requiredKeys) {
      assert.ok(key in workerApi, `${mod.globalName}.${key} missing in classic worker`);
      assert.ok(key in mod.cjs, `${mod.file} CJS export missing ${key}`);
      assert.equal(typeof workerApi[key], typeof mod.cjs[key], `${mod.file}.${key} type mismatch`);
    }
  }
});
