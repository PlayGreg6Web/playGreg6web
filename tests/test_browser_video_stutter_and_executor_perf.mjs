import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const WORKER_DIR = path.resolve(import.meta.dirname, '..', 'web', 'workers');

const binkMod = require('../web/workers/bink_presenter.js');
const bridgeMod = require('../web/workers/splash_frame_bridge.js');
const stagingPoolMod = require('../web/workers/staging_pool.js');
const wgpuStagingMod = require('../web/workers/wgpu_staging_pool.js');
const resourceOpsMod = require('../web/workers/wgpu_resource_ops.js');
const tpMod = require('../web/workers/texture_packets.js');
const rsMod = require('../web/workers/render_state_packets.js');
const wgpuMod = require('../web/workers/wgpu_worker.js');

const {
  BinkVideoPresenter,
  BINK_CHROMA_ORDER,
  prepareAlignedPlaneData,
} = binkMod;
const { SplashFrameBridge } = bridgeMod;
const { GpuStagingPool } = stagingPoolMod;
const { createWgpuStagingPool } = wgpuStagingMod;
const { createWgpuResourceOps } = resourceOpsMod;
const { installTexturePackets } = tpMod;
const { installRenderStatePackets, V2_OPCODES } = rsMod;
const {
  WgpuCommandProcessor,
  OPCODES,
  OPCODE_COPY_TEXTURE,
  BUFFER_USAGE,
  TEXTURE_USAGE,
  TEXTURE_FORMAT,
  TEXTURE_DIMENSION,
  SHADER_STAGE,
} = wgpuMod;

function makePatternBytes(length, seed = 17, useSab = false) {
  const backing = useSab ? new SharedArrayBuffer(length) : new ArrayBuffer(length);
  const out = new Uint8Array(backing);
  for (let i = 0; i < length; i += 1) {
    out[i] = (Math.imul(i + 1, seed) ^ (i >>> 5)) & 0xff;
  }
  return out;
}

class PacketBuilder {
  constructor() {
    this.chunks = [];
  }

  packet(opcode, payload = new Uint8Array(0)) {
    const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
    const out = new Uint8Array(8 + bytes.byteLength);
    const view = new DataView(out.buffer);
    view.setUint16(0, opcode, true);
    view.setUint16(2, 0, true);
    view.setUint32(4, bytes.byteLength, true);
    out.set(bytes, 8);
    this.chunks.push(out);
    return this;
  }

  beginFrame() {
    return this.packet(OPCODES.BEGIN_FRAME);
  }

  present() {
    return this.packet(OPCODES.PRESENT);
  }

  createBuffer(id, usage, size) {
    const buf = new ArrayBuffer(16);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, usage, true);
    view.setBigUint64(8, BigInt(size), true);
    return this.packet(OPCODES.CREATE_BUFFER, new Uint8Array(buf));
  }

  writeBuffer(id, dstOffset, bytes) {
    const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const buf = new ArrayBuffer(16 + data.byteLength);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, dstOffset, true);
    view.setUint32(8, data.byteLength, true);
    view.setUint32(12, 0, true);
    new Uint8Array(buf, 16).set(data);
    return this.packet(OPCODES.WRITE_BUFFER, new Uint8Array(buf));
  }

  createTexture(
    id,
    width,
    height,
    depthOrLayers = 1,
    mipLevels = 1,
    format = TEXTURE_FORMAT.RGBA8_UNORM,
    usage = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST | TEXTURE_USAGE.COPY_SRC,
    dimension = TEXTURE_DIMENSION.DIM_2D
  ) {
    const buf = new ArrayBuffer(32);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, width, true);
    view.setUint32(8, height, true);
    view.setUint32(12, depthOrLayers, true);
    view.setUint32(16, mipLevels, true);
    view.setUint32(20, format, true);
    view.setUint32(24, usage, true);
    view.setUint32(28, dimension, true);
    return this.packet(OPCODES.CREATE_TEXTURE, new Uint8Array(buf));
  }

  writeTexture({
    textureId,
    mipLevel = 0,
    originX = 0,
    originY = 0,
    originZ = 0,
    width,
    height,
    depthOrLayers = 1,
    bytesPerRow = 0,
    rowsPerImage = 0,
    bytes,
  }) {
    const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const buf = new ArrayBuffer(48 + data.byteLength);
    const view = new DataView(buf);
    view.setUint32(0, textureId, true);
    view.setUint32(4, mipLevel, true);
    view.setUint32(8, originX, true);
    view.setUint32(12, originY, true);
    view.setUint32(16, originZ, true);
    view.setUint32(20, width, true);
    view.setUint32(24, height, true);
    view.setUint32(28, depthOrLayers, true);
    view.setUint32(32, bytesPerRow, true);
    view.setUint32(36, rowsPerImage, true);
    view.setUint32(40, data.byteLength, true);
    view.setUint32(44, 0, true);
    new Uint8Array(buf, 48).set(data);
    return this.packet(OPCODES.WRITE_TEXTURE, new Uint8Array(buf));
  }

  copyTexture({
    dstId,
    srcId,
    dstMip = 0,
    srcMip = 0,
    dstX = 0,
    dstY = 0,
    dstZ = 0,
    srcX = 0,
    srcY = 0,
    srcZ = 0,
    width,
    height,
    depthOrLayers = 1,
  }) {
    const buf = new ArrayBuffer(56);
    const view = new DataView(buf);
    view.setUint32(0, dstId, true);
    view.setUint32(4, srcId, true);
    view.setUint32(8, dstMip, true);
    view.setUint32(12, srcMip, true);
    view.setUint32(16, dstX, true);
    view.setUint32(20, dstY, true);
    view.setUint32(24, dstZ, true);
    view.setUint32(28, srcX, true);
    view.setUint32(32, srcY, true);
    view.setUint32(36, srcZ, true);
    view.setUint32(40, width, true);
    view.setUint32(44, height, true);
    view.setUint32(48, depthOrLayers, true);
    view.setUint32(52, 0, true);
    return this.packet(OPCODE_COPY_TEXTURE, new Uint8Array(buf));
  }

  createShaderModule(id, stage, code) {
    const enc = new TextEncoder().encode(code);
    const buf = new ArrayBuffer(16 + enc.byteLength);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, stage, true);
    view.setUint32(8, enc.byteLength, true);
    view.setUint32(12, 0, true);
    new Uint8Array(buf, 16).set(enc);
    return this.packet(OPCODES.CREATE_SHADER_MODULE, new Uint8Array(buf));
  }

  createRenderPipeline(id, vsId, fsId = 0, vertexStride = 0, topology = 0, flags = 0) {
    const buf = new ArrayBuffer(24);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, vsId, true);
    view.setUint32(8, fsId, true);
    view.setUint32(12, vertexStride, true);
    view.setUint32(16, topology, true);
    view.setUint32(20, flags, true);
    return this.packet(OPCODES.CREATE_RENDER_PIPELINE, new Uint8Array(buf));
  }

  setPipeline(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id, true);
    return this.packet(OPCODES.SET_PIPELINE, new Uint8Array(buf));
  }

  draw(vertexCount, instanceCount = 1, firstVertex = 0, firstInstance = 0) {
    const buf = new ArrayBuffer(16);
    const view = new DataView(buf);
    view.setUint32(0, vertexCount, true);
    view.setUint32(4, instanceCount, true);
    view.setUint32(8, firstVertex, true);
    view.setUint32(12, firstInstance, true);
    return this.packet(OPCODES.DRAW, new Uint8Array(buf));
  }

  finish(useSab = false) {
    let total = 0;
    for (let i = 0; i < this.chunks.length; i += 1) total += this.chunks[i].byteLength;
    const backing = useSab ? new SharedArrayBuffer(total) : new ArrayBuffer(total);
    const out = new Uint8Array(backing);
    let off = 0;
    for (let i = 0; i < this.chunks.length; i += 1) {
      out.set(this.chunks[i], off);
      off += this.chunks[i].byteLength;
    }
    return backing;
  }
}

function createMockWebGpu({
  rejectSharedWriteBuffer = false,
  crossRealmSharedWriteBufferTypeError = false,
  rejectSharedWriteTexture = false,
  crossRealmSharedWriteTextureTypeError = false,
  throwNonTypeErrorOnWriteBuffer = false,
  throwNonTypeErrorOnWriteTexture = false,
  recordBytes = true,
  swapWidth = 3840,
  swapHeight = 2160,
} = {}) {
  let nextId = 1;
  const timeline = [];
  const writeBufferCalls = [];
  const writeTextureCalls = [];
  const copyBufferToTextureCalls = [];
  const copyTextureToTextureCalls = [];
  const submitCalls = [];
  const createdTextures = [];
  const createdBuffers = [];
  const createdBindGroups = [];
  let drawCalls = 0;

  const queue = {
    writeBuffer(buffer, dstOffset, data) {
      const isSab =
        typeof SharedArrayBuffer !== 'undefined' &&
        (data instanceof SharedArrayBuffer ||
          (ArrayBuffer.isView(data) && data.buffer instanceof SharedArrayBuffer));
      if (throwNonTypeErrorOnWriteBuffer) {
        throw new RangeError('simulated non-TypeError writeBuffer failure');
      }
      if (isSab && rejectSharedWriteBuffer) {
        if (crossRealmSharedWriteBufferTypeError) {
          throw vm.runInNewContext('new TypeError("cross-realm SAB writeBuffer rejected")');
        }
        throw new TypeError('legacy WebGPU: SharedArrayBuffer rejected in writeBuffer');
      }
      const view =
        data instanceof Uint8Array
          ? data
          : ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
            : new Uint8Array(data);
      assert.equal(view.byteLength % 4, 0, 'writeBuffer byteLength must be 4B aligned');
      assert.equal(dstOffset % 4, 0, 'writeBuffer dstOffset must be 4B aligned');
      if (buffer && buffer._data && dstOffset + view.byteLength <= buffer._data.byteLength) {
        buffer._data.set(view, dstOffset);
      }
      writeBufferCalls.push({
        buffer,
        dstOffset,
        byteLength: view.byteLength,
        isSab,
        rawData: data,
        bytes: recordBytes ? new Uint8Array(view) : null,
      });
      timeline.push({ op: 'writeBuffer', bufferId: buffer && buffer.id, isSab, byteLength: view.byteLength });
    },
    writeTexture(dest, data, dataLayout, size) {
      const isSab =
        typeof SharedArrayBuffer !== 'undefined' &&
        (data instanceof SharedArrayBuffer ||
          (ArrayBuffer.isView(data) && data.buffer instanceof SharedArrayBuffer));
      if (throwNonTypeErrorOnWriteTexture) {
        throw new RangeError('simulated non-TypeError writeTexture failure');
      }
      if (isSab && rejectSharedWriteTexture) {
        if (crossRealmSharedWriteTextureTypeError) {
          throw vm.runInNewContext('new TypeError("cross-realm SAB writeTexture rejected")');
        }
        throw new TypeError('legacy WebGPU: SharedArrayBuffer rejected in writeTexture');
      }
      const view =
        data instanceof Uint8Array
          ? data
          : ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
            : new Uint8Array(data);
      writeTextureCalls.push({
        texture: dest && dest.texture,
        rawData: data,
        isSab,
        byteLength: view.byteLength,
        bytesPerRow: dataLayout ? dataLayout.bytesPerRow : undefined,
        rowsPerImage: dataLayout ? dataLayout.rowsPerImage : undefined,
        width: size ? size.width : undefined,
        height: size ? size.height : undefined,
        sampleByte0: view.byteLength > 0 ? view[0] : undefined,
      });
      timeline.push({
        op: 'writeTexture',
        texture: dest && dest.texture,
        isSab,
        sampleByte0: view.byteLength > 0 ? view[0] : undefined,
      });
    },
    submit(cmdBuffers) {
      const snap = Array.from(cmdBuffers);
      submitCalls.push(snap);
      for (const cb of snap) {
        timeline.push({ op: 'submit', ops: cb && cb.ops ? cb.ops.slice() : [] });
      }
    },
    onSubmittedWorkDone() {
      return Promise.resolve();
    },
  };

  const device = {
    features: new Set(),
    limits: {
      maxTextureDimension2D: 8192,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    queue,
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        id: nextId++,
        size: desc.size,
        usage: desc.usage,
        _data: recordBytes && desc.size <= 4 * 1024 * 1024 ? new Uint8Array(desc.size) : null,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      const id = nextId++;
      const size = desc.size || {};
      const view = { kind: 'GPUTextureView', id: `view-${id}`, textureId: id, destroyed: false };
      const tex = {
        kind: 'GPUTexture',
        id,
        label: desc.label || `tex-${id}`,
        desc,
        width: size.width || 1,
        height: size.height || 1,
        depthOrArrayLayers: size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format || 'rgba8unorm',
        usage: desc.usage || 0,
        dimension: desc.dimension || '2d',
        destroyed: false,
        view,
        createView() {
          return view;
        },
        destroy() {
          this.destroyed = true;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', id: nextId++, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', id: nextId++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', id: nextId++, desc };
    },
    createRenderPipeline(desc) {
      return {
        kind: 'GPURenderPipeline',
        id: nextId++,
        desc,
        getBindGroupLayout() {
          return { kind: 'GPUBindGroupLayout', id: nextId++ };
        },
      };
    },
    createComputePipeline(desc) {
      return { kind: 'GPUComputePipeline', id: nextId++, desc };
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', id: nextId++, desc, destroyed: false };
    },
    createBindGroup(desc) {
      const bg = { kind: 'GPUBindGroup', id: nextId++, desc, destroyed: false };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      const ops = [];
      return {
        kind: 'GPUCommandEncoder',
        id: nextId++,
        ops,
        beginRenderPass(passDesc) {
          ops.push({ op: 'beginRenderPass', passDesc });
          return {
            setPipeline() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setBindGroup() {},
            setViewport() {},
            setScissorRect() {},
            setStencilReference() {},
            setBlendConstant(color) {
              ops.push({ op: 'setBlendConstant', colorRef: color, r: color.r, g: color.g, b: color.b, a: color.a });
            },
            draw() {
              drawCalls += 1;
              ops.push({ op: 'draw' });
            },
            drawIndexed() {
              drawCalls += 1;
              ops.push({ op: 'drawIndexed' });
            },
            end() {
              ops.push({ op: 'endRenderPass' });
            },
          };
        },
        beginComputePass() {
          ops.push({ op: 'beginComputePass' });
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {
              ops.push({ op: 'dispatchWorkgroups' });
            },
            end() {
              ops.push({ op: 'endComputePass' });
            },
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          ops.push({ op: 'copyBufferToBuffer', src, srcOff, dst, dstOff, size });
        },
        copyBufferToTexture(src, dst, copySize) {
          const rec = {
            op: 'copyBufferToTexture',
            srcBuffer: src.buffer,
            dstTexture: dst.texture,
            bytesPerRow: src.bytesPerRow,
            size: { ...copySize },
          };
          copyBufferToTextureCalls.push(rec);
          ops.push(rec);
        },
        copyTextureToTexture(src, dst, copySize) {
          const rec = {
            op: 'copyTextureToTexture',
            srcTexture: src.texture,
            dstTexture: dst.texture,
            size: { ...copySize },
          };
          copyTextureToTextureCalls.push(rec);
          ops.push(rec);
        },
        finish() {
          return { kind: 'GPUCommandBuffer', id: nextId++, ops };
        },
      };
    },
  };

  const swapView = { kind: 'GPUTextureView', id: 'swapchain-view' };
  const ctx = {
    canvas: { width: swapWidth, height: swapHeight },
    configure() {},
    getCurrentTexture() {
      return {
        width: swapWidth,
        height: swapHeight,
        createView() {
          return swapView;
        },
      };
    },
  };

  return {
    device,
    ctx,
    swapView,
    timeline,
    writeBufferCalls,
    writeTextureCalls,
    copyBufferToTextureCalls,
    copyTextureToTextureCalls,
    submitCalls,
    createdTextures,
    createdBuffers,
    createdBindGroups,
    get drawCalls() {
      return drawCalls;
    },
  };
}

// =============================================================================
// 1. 4K Bink2 Word-Copy Repacker Parity & Zero-Copy SAB Direct Upload + Fallback
// =============================================================================

test('4K Bink2 chroma word-copy repacker preserves bit-exact pixels, zero tail bleed, and odd-width fallback', () => {
  // 4K YUV420P chroma plane: 1920x1080 -> 2048x1080 (4B-aligned word fast path)
  const w = 1920;
  const h = 1080;
  const srcSab = makePatternBytes(w * h, 37, true);
  const scratch = new Uint8Array(2048 * h);
  scratch.fill(0xee); // poison padding tail

  const t0 = performance.now();
  let res;
  for (let i = 0; i < 10; i += 1) {
    res = prepareAlignedPlaneData(srcSab, w, h, w, '4k-chroma', scratch);
  }
  const elapsedMs = performance.now() - t0;

  assert.equal(res.bytesPerRow, 2048);
  assert.equal(res.padded, true);
  assert.equal(res.usesScratch, true);
  assert.equal(res.data, scratch);
  // Spot-check first, middle, last rows and verify zero padding tail bleed
  for (const row of [0, 539, 1079]) {
    const srcBase = row * w;
    const dstBase = row * 2048;
    for (let x = 0; x < w; x += 31) {
      assert.equal(res.data[dstBase + x], srcSab[srcBase + x], `pixel mismatch at (${x},${row})`);
    }
    for (let p = w; p < 2048; p += 1) {
      assert.equal(res.data[dstBase + p], 0, `non-zero padding tail at row ${row} col ${p}`);
    }
  }

  // Non-4B-aligned odd width (1919x7) exercises byte fallback with zero tail bleed
  const oddSrc = makePatternBytes(1919 * 7, 53, false);
  const oddScratch = new Uint8Array(2048 * 7).fill(0xdd);
  const oddRes = prepareAlignedPlaneData(oddSrc, 1919, 7, 1919, 'odd-chroma', oddScratch);
  assert.equal(oddRes.bytesPerRow, 2048);
  for (let row = 0; row < 7; row += 1) {
    assert.deepEqual(
      oddRes.data.subarray(row * 2048, row * 2048 + 1919),
      oddSrc.subarray(row * 1919, row * 1919 + 1919)
    );
    for (let p = 1919; p < 2048; p += 1) {
      assert.equal(oddRes.data[row * 2048 + p], 0);
    }
  }

  assert.ok(elapsedMs >= 0, `4K chroma repack 10x took ${elapsedMs.toFixed(2)}ms`);
});

test('4K Bink2 allowSharedDirectUpload avoids 12.44 MB/frame SAB copy on modern queues and falls back once on legacy TypeError', () => {
  const ySab = makePatternBytes(3840 * 2160, 11, true);
  const crSab = makePatternBytes(1920 * 1080, 23, true);
  const cbSab = makePatternBytes(1920 * 1080, 29, true);

  // 1) Modern WebGPU queue: 0 scratch allocations, direct SAB upload for all 3 planes
  const modernGpu = createMockWebGpu({ recordBytes: false });
  const modernPresenter = new BinkVideoPresenter({
    device: modernGpu.device,
    enableTripleBuffering: true,
    allowUnalignedDirectUpload: true,
    allowSharedDirectUpload: true,
    chromaOrder: BINK_CHROMA_ORDER.YVU,
  });

  const t0 = performance.now();
  const FRAMES = 30;
  for (let f = 0; f < FRAMES; f += 1) {
    modernPresenter.uploadYuv420Frame({ y: ySab, u: crSab, v: cbSab, width: 3840, height: 2160 });
    modernPresenter.presentFrame(modernGpu.device.createCommandEncoder(), modernGpu.swapView, 3840, 2160, {
      nowMs: 1000 + f * 33.333,
    });
  }
  const modernMs = performance.now() - t0;

  const modernStats = modernPresenter.getStats();
  assert.equal(modernStats.scratchAllocations, 0, 'modern SAB 4K video must allocate 0 scratch buffers');
  assert.equal(modernStats.chromaRepackUploads, 0);
  assert.equal(modernStats.sharedDirectUploads, FRAMES * 3);
  assert.equal(modernStats.sharedDirectFallbackCount, 0);
  assert.equal(modernStats.uniformWritesSkipped, FRAMES - 1);
  assert.equal(modernStats.bindGroupCacheHits, FRAMES - 3);
  const planeWrites = modernGpu.writeTextureCalls.filter((c) => c.width === 3840 || c.width === 1920);
  assert.equal(planeWrites.length, FRAMES * 3);
  assert.ok(planeWrites.every((c) => c.isSab === true), 'all modern 4K SAB plane uploads stay zero-copy');
  assert.equal(planeWrites[0].rawData, ySab);
  assert.equal(planeWrites[1].rawData, crSab);
  assert.equal(planeWrites[2].rawData, cbSab);
  modernPresenter.destroy();

  // 2) Legacy WebGPU queue rejecting SAB with cross-realm TypeError: probe once, reuse 1 scratch
  const legacyGpu = createMockWebGpu({
    rejectSharedWriteTexture: true,
    crossRealmSharedWriteTextureTypeError: true,
    recordBytes: false,
  });
  const legacyPresenter = new BinkVideoPresenter({
    device: legacyGpu.device,
    enableTripleBuffering: true,
    allowUnalignedDirectUpload: true,
    allowSharedDirectUpload: true,
  });
  for (let f = 0; f < 4; f += 1) {
    legacyPresenter.uploadYuv420Frame({ y: ySab, u: crSab, v: cbSab, width: 3840, height: 2160 });
    legacyPresenter.presentFrame(legacyGpu.device.createCommandEncoder(), legacyGpu.swapView, 3840, 2160);
  }
  const legacyStats = legacyPresenter.getStats();
  assert.equal(legacyStats.sharedDirectUploads, 0);
  assert.equal(legacyStats.sharedDirectFallbackCount, 1, 'legacy SAB rejection must be probed only once');
  assert.equal(legacyStats.scratchAllocations, 1, 'legacy fallback must reuse one persistent scratch');
  assert.ok(legacyGpu.writeTextureCalls.every((c) => c.isSab === false));
  // Resetting clears the cached probe cleanly
  legacyPresenter.reset();
  assert.equal(legacyPresenter._sharedDirectSupported, null);
  legacyPresenter.destroy();

  // 3) Non-TypeError propagates without fallback retry
  const errGpu = createMockWebGpu({ throwNonTypeErrorOnWriteTexture: true, recordBytes: false });
  const errPresenter = new BinkVideoPresenter({
    device: errGpu.device,
    allowUnalignedDirectUpload: true,
    allowSharedDirectUpload: true,
  });
  assert.throws(
    () => errPresenter.uploadYuv420Frame({ y: ySab, u: crSab, v: cbSab, width: 3840, height: 2160 }),
    RangeError
  );
  assert.equal(errPresenter.getStats().sharedDirectFallbackCount, 0);
  errPresenter.destroy();

  assert.ok(modernMs >= 0, `4K SAB zero-copy 30 frames completed in ${modernMs.toFixed(2)}ms`);
});

// =============================================================================
// 2. 60Hz VSync Jitter-Tolerant 30 FPS Pacing & SplashFrameBridge Zero-Clone
// =============================================================================

test('pacingJitterToleranceMs eliminates 30fps-on-60Hz VSync judder without long-term drift', () => {
  const gpu = createMockWebGpu({ recordBytes: false });
  const strictPresenter = new BinkVideoPresenter({
    device: gpu.device,
    targetFps: 30,
    pacingJitterToleranceMs: 0,
  });
  const jitterTolerantPresenter = new BinkVideoPresenter({
    device: gpu.device,
    targetFps: 30,
    pacingJitterToleranceMs: 1.0,
  });

  // Simulate 120 Chrome rAF ticks at 60Hz (16.6667ms) with realistic -0.35ms compositor jitter
  // on even vsync boundaries (e.g., 33.0ms instead of 33.3333ms).
  let strictOnCadence = 0;
  let strictLateTicks = 0;
  let smoothOnCadence = 0;
  let smoothLateTicks = 0;
  for (let tick = 0; tick < 120; tick += 1) {
    const jitter = tick > 0 && tick % 2 === 0 ? -0.35 : 0.05;
    const nowMs = tick * (1000 / 60) + jitter;
    if (strictPresenter.shouldAdvance(nowMs)) {
      if (tick % 2 === 0) strictOnCadence += 1;
      else strictLateTicks += 1;
    }
    if (jitterTolerantPresenter.shouldAdvance(nowMs)) {
      if (tick % 2 === 0) smoothOnCadence += 1;
      else smoothLateTicks += 1;
    }
  }

  // Without tolerance, -0.35ms jitter misses EVERY even 30fps VSync boundary (59/59 late by 16.7ms -> judder!).
  assert.ok(strictLateTicks >= 50, `strict 0ms tolerance misses even VSyncs, got late=${strictLateTicks}`);
  assert.ok(strictOnCadence <= 2, `strict 0ms tolerance rarely hits even VSyncs, got onCadence=${strictOnCadence}`);
  // With 1.0ms VSync tolerance, all 60 frames advance strictly on even 30fps VSync ticks with 0 late ticks and 0 drops!
  assert.equal(smoothOnCadence, 60, '1.0ms tolerance must lock cleanly to 60/60 even 30fps VSyncs');
  assert.equal(smoothLateTicks, 0, '1.0ms tolerance must have 0 late-by-1-VSync ticks');
  assert.equal(jitterTolerantPresenter.droppedFrames, 0);

  strictPresenter.destroy();
  jitterTolerantPresenter.destroy();
});

test('WgpuCommandProcessor.presentSplashFrame avoids 12.44 MB/frame cloning on immediate 4K Bink2 playback and preserves isolation when pacing-gated', () => {
  const gpu = createMockWebGpu({ recordBytes: false });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
    width: 3840,
    height: 2160,
    requireNonBlackFrame: false,
  });

  const y4k = makePatternBytes(3840 * 2160, 19, true);
  const cr4k = makePatternBytes(1920 * 1080, 23, true);
  const cb4k = makePatternBytes(1920 * 1080, 31, true);

  for (let f = 0; f < 8; f += 1) {
    const res = proc.presentSplashFrame({
      width: 3840,
      height: 2160,
      format: 'yuv420p',
      chromaOrder: 'yvu',
      y: y4k,
      u: cr4k,
      v: cb4k,
      frameIndex: f,
    });
    assert.equal(res.ok, true);
    assert.equal(res.presented, true);
  }

  const bridgeStats = proc.splashFrameBridge.getStats();
  const binkStats = proc.binkPresenter.getStats();
  assert.equal(bridgeStats.zeroCopyFramesForwarded, 8, 'immediate presentSplashFrame must forward zeroCopy');
  assert.equal(binkStats.allowSharedDirectUpload, true);
  assert.equal(binkStats.pacingJitterToleranceMs, 1.0);
  assert.equal(binkStats.scratchAllocations, 0, '4K SAB splash playback must do 0 scratch copies');
  assert.equal(binkStats.sharedDirectUploads, 8 * 3);
  const writes4k = gpu.writeTextureCalls.filter((c) => c.width === 3840 || c.width === 1920);
  assert.equal(writes4k[0].rawData, y4k, 'Y plane reaches queue.writeTexture without cloning');
  assert.equal(writes4k[1].rawData, cr4k, 'Cr plane reaches queue.writeTexture without cloning');
  assert.equal(writes4k[2].rawData, cb4k, 'Cb plane reaches queue.writeTexture without cloning');

  // When respectPacing: true, a pacing-deferred frame must still clone safely (zeroCopy stays false)
  const mutY = new Uint8Array(16 * 8).fill(0x5a);
  const mutU = new Uint8Array(8 * 4).fill(0x80);
  const mutV = new Uint8Array(8 * 4).fill(0x80);
  const pacedRes = proc.presentSplashFrame(
    {
      width: 16,
      height: 8,
      format: 'yuv420p',
      y: mutY,
      u: mutU,
      v: mutV,
      timestampMs: 0,
      frameIndex: 99,
    },
    { respectPacing: true, nowMs: proc.binkPresenter._lastAdvanceMs + 5 }
  );
  assert.equal(pacedRes.presented, false);
  // Mutating caller's buffer must NOT corrupt the queued frame
  mutY.fill(0x00);
  assert.equal(proc.splashFrameBridge._queue.length, 1);
  assert.equal(proc.splashFrameBridge._queue[0].planes.y[0], 0x5a);

  proc.destroy();
});

test('SplashFrameBridge with GpuStagingPool stages directly onto renderFrame encoder with zero deferred plane clones', () => {
  const gpu = createMockWebGpu({ recordBytes: false });
  const stagingPool = new GpuStagingPool({
    device: gpu.device,
    chunkSize: 512 * 1024,
    maxPoolBytes: 4 * 1024 * 1024,
    mode: 'writeBuffer',
  });
  const bridge = new SplashFrameBridge({
    device: gpu.device,
    stagingPool,
    targetFps: 1000,
  });

  const y = makePatternBytes(256 * 128, 7, false);
  const u = makePatternBytes(128 * 64, 13, false);
  const v = makePatternBytes(128 * 64, 17, false);

  for (let f = 0; f < 4; f += 1) {
    stagingPool.beginFrame(f);
    bridge.pushRawFrame({
      width: 256,
      height: 128,
      format: 'yuv420p',
      planes: { y, u, v },
      zeroCopy: true,
      timestampMs: f * 10,
      frameIndex: f,
    });
    const res = bridge.renderFrame(gpu.device, gpu.swapView, 1280, 720, f * 10);
    assert.equal(res.presented, true);
    assert.equal(bridge.presenter.getStats().pendingUploads, 0);
    stagingPool.endFrame();
  }
  assert.equal(gpu.copyBufferToTextureCalls.length, 12, '4 frames x 3 planes staged directly on encoder');

  bridge.destroy();
  stagingPool.destroy();
});

// =============================================================================
// 3. Ordering Hazards: #2543 GPU Detile -> Direct WriteTexture & Queued CopyTexture
// =============================================================================

test('#2543: direct WriteTexture flushes pending GPU detile on same texture (TexturePackets & WgpuStagingPool) without flushing unrelated textures', () => {
  const gpu = createMockWebGpu({ recordBytes: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { requireNonBlackFrame: false });
  installTexturePackets(proc);

  // Create textures 1 (detiled) and 2 (unrelated)
  const initStream = new PacketBuilder()
    .createTexture(1, 16, 16)
    .createTexture(2, 16, 16)
    .finish();
  proc.executeCommandBuffer(initStream);

  const tex1 = proc.textures.get(1);
  const tex2 = proc.textures.get(2);

  // Inject a mock GPU detiler that records copyBufferToTexture onto encoder
  proc._gpuDetiler = {
    isDestroyed: false,
    canDetile: () => true,
    detileToTexture(encoder, desc) {
      encoder.copyBufferToTexture(
        { buffer: desc.srcBuffer, offset: 0, bytesPerRow: 256, rowsPerImage: 16 },
        { texture: desc.dstTexture, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
        { width: 16, height: 16, depthOrArrayLayers: 1 }
      );
      return { ok: true, bytesDetiled: 1024, bytesPerRow: 256, rowsPerImage: 16 };
    },
  };

  // Seed an active _pendingEncoder so writeTiledTextureToGpu batches onto it
  proc._ensurePendingEncoder();
  const detileRes = proc.writeTiledTextureToGpu(1, makePatternBytes(1024, 5, false), {
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
    swizzleMode: 1,
  });
  assert.equal(detileRes.ok, true);
  assert.equal(detileRes.usedGpu, true);
  assert.ok(proc._pendingEncoder !== null);
  assert.equal(proc._hasPendingGpuDetile, true);
  const submitsBeforeUnrelated = gpu.submitCalls.length;

  // 1) Direct WriteTexture to UNRELATED texture 2 must NOT flush _pendingEncoder!
  const writeTex2 = new PacketBuilder()
    .writeTexture({
      textureId: 2,
      width: 16,
      height: 16,
      bytesPerRow: 64,
      rowsPerImage: 16,
      bytes: new Uint8Array(1024).fill(0x22),
    })
    .finish();
  proc.executeCommandBuffer(writeTex2);
  assert.equal(
    gpu.submitCalls.length,
    submitsBeforeUnrelated,
    'direct WriteTexture to unrelated texture must NOT flush pending GPU detile encoder'
  );
  assert.ok(proc._pendingEncoder !== null, '_pendingEncoder must remain active for unrelated write');

  // 2) Direct WriteTexture to SAME texture 1 MUST flush _pendingEncoder BEFORE queue.writeTexture!
  gpu.timeline.length = 0;
  const writeTex1 = new PacketBuilder()
    .writeTexture({
      textureId: 1,
      width: 16,
      height: 16,
      bytesPerRow: 64,
      rowsPerImage: 16,
      bytes: new Uint8Array(1024).fill(0x77),
    })
    .finish();
  proc.executeCommandBuffer(writeTex1);

  const submitIdx = gpu.timeline.findIndex(
    (e) => e.op === 'submit' && e.ops.some((o) => o.op === 'copyBufferToTexture' && o.dstTexture === tex1)
  );
  const writeIdx = gpu.timeline.findIndex(
    (e) => e.op === 'writeTexture' && e.texture === tex1 && e.sampleByte0 === 0x77
  );
  assert.ok(submitIdx >= 0, 'pending GPU detile encoder must be submitted');
  assert.ok(writeIdx > submitIdx, 'direct queue.writeTexture(tex1) must run strictly AFTER detile submit');
  assert.equal(proc._hasPendingGpuDetile, false, '_hasPendingGpuDetile cleared after flush');

  // 3) Verify flushPresent clears _hasPendingGpuDetile even when encoder is consumed by Present
  proc._ensurePendingEncoder();
  proc.writeTiledTextureToGpu(1, makePatternBytes(1024, 9, false), {
    blocksX: 16,
    blocksY: 16,
    bytesPerBlock: 4,
    swizzleMode: 1,
  });
  assert.equal(proc._hasPendingGpuDetile, true);
  proc.executeCommandBuffer(new PacketBuilder().beginFrame().present().finish());
  assert.equal(proc._hasPendingGpuDetile, false, 'flushPresent must clear _hasPendingGpuDetile');

  // 4) Verify WgpuStagingPool direct writeTexture path (no TexturePackets extension) ALSO flushes pending detile
  const procNoExt = new WgpuCommandProcessor(gpu.device, gpu.ctx, { requireNonBlackFrame: false });
  procNoExt.executeCommandBuffer(new PacketBuilder().createTexture(10, 8, 8).createTexture(11, 8, 8).finish());
  const tex10 = procNoExt.textures.get(10);
  procNoExt._gpuDetiler = proc._gpuDetiler;
  procNoExt._ensurePendingEncoder();
  procNoExt.writeTiledTextureToGpu(10, makePatternBytes(256, 3, false), {
    blocksX: 8,
    blocksY: 8,
    bytesPerBlock: 4,
    swizzleMode: 1,
  });
  const subCountBefore = gpu.submitCalls.length;
  procNoExt.executeCommandBuffer(
    new PacketBuilder()
      .writeTexture({ textureId: 11, width: 8, height: 8, bytesPerRow: 32, rowsPerImage: 8, bytes: new Uint8Array(256).fill(0x33) })
      .finish()
  );
  assert.equal(gpu.submitCalls.length, subCountBefore, 'WgpuStagingPool path keeps unrelated texture batched');
  gpu.timeline.length = 0;
  procNoExt.executeCommandBuffer(
    new PacketBuilder()
      .writeTexture({ textureId: 10, width: 8, height: 8, bytesPerRow: 32, rowsPerImage: 8, bytes: new Uint8Array(256).fill(0x88) })
      .finish()
  );
  const sub10 = gpu.timeline.findIndex((e) => e.op === 'submit');
  const wt10 = gpu.timeline.findIndex((e) => e.op === 'writeTexture' && e.texture === tex10 && e.sampleByte0 === 0x88);
  assert.ok(sub10 >= 0 && wt10 > sub10, 'WgpuStagingPool direct writeTexture flushes same-texture GPU detile first');

  procNoExt.destroy();
  proc.destroy();
});

test('Queued CopyTexture in _passCommands prevents subsequent WriteTexture from overtaking copy in stream order', () => {
  const gpu = createMockWebGpu({ recordBytes: true });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { requireNonBlackFrame: false });
  installTexturePackets(proc);

  const stream = new PacketBuilder()
    .createTexture(1, 8, 8)
    .createTexture(2, 8, 8)
    .createShaderModule(1, SHADER_STAGE.VERTEX, '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }')
    .createShaderModule(2, SHADER_STAGE.FRAGMENT, '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }')
    .createRenderPipeline(10, 1, 2)
    .beginFrame()
    .setPipeline(10)
    .draw(3)
    // CopyTexture is queued onto _passCommands because draw is already queued
    .copyTexture({ dstId: 2, srcId: 1, width: 8, height: 8 })
    // Subsequent WriteTexture to src (1) and dst (2) MUST execute AFTER CopyTexture on Present!
    .writeTexture({ textureId: 1, width: 8, height: 8, bytesPerRow: 32, rowsPerImage: 8, bytes: new Uint8Array(256).fill(0xaa) })
    .writeTexture({ textureId: 2, width: 8, height: 8, bytesPerRow: 32, rowsPerImage: 8, bytes: new Uint8Array(256).fill(0xbb) })
    .present()
    .finish();

  proc.executeCommandBuffer(stream);

  const tex1 = proc.textures.get(1);
  const tex2 = proc.textures.get(2);
  // Neither WriteTexture should have jumped ahead via immediate queue.writeTexture
  assert.equal(gpu.writeTextureCalls.length, 0, 'ordered post-CopyTexture writes must not bypass CopyTexture via queue.writeTexture');
  assert.equal(gpu.submitCalls.length, 1);
  const frameOps = gpu.submitCalls[0][0].ops;
  const copyIdx = frameOps.findIndex(
    (o) => o.op === 'copyTextureToTexture' && o.srcTexture === tex1 && o.dstTexture === tex2
  );
  const write1Idx = frameOps.findIndex(
    (o) => o.op === 'copyBufferToTexture' && o.dstTexture === tex1
  );
  const write2Idx = frameOps.findIndex(
    (o) => o.op === 'copyBufferToTexture' && o.dstTexture === tex2
  );
  assert.ok(copyIdx >= 0, 'CopyTexture must be recorded on frame encoder');
  assert.ok(write1Idx > copyIdx, 'WriteTexture(src=1) must execute strictly AFTER CopyTexture');
  assert.ok(write2Idx > write1Idx, 'WriteTexture(dst=2) must execute strictly AFTER WriteTexture(src=1)');

  // After Present resets frame state, _queuedCopyTextures is cleared so next frame writes directly
  assert.equal(proc._resourceOps.hasQueuedCopyTexture(tex1), false);
  proc.destroy();
});

// =============================================================================
// 4. Zero-Copy Shared queue.writeBuffer (#2153) & Replay Capture Preservation
// =============================================================================

test('#2153: aligned SharedArrayBuffer queue.writeBuffer avoids app snapshots, preserves immediate mutation safety, falls back on TypeError, and preserves replay', () => {
  // 1) Modern WebGPU queue: zero-copy direct SAB writeBuffer in WgpuStagingPool & WgpuResourceOps
  const modernGpu = createMockWebGpu({ recordBytes: true });
  const pool = createWgpuStagingPool({ device: modernGpu.device, maxWriteBufferChunkBytes: 64 * 1024 });
  const dst = modernGpu.device.createBuffer({
    size: 4096,
    usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST,
  });

  const sab = makePatternBytes(512, 41, true);
  const expectedSnap = new Uint8Array(sab);
  pool.writeBuffer(modernGpu.device, dst, 64, sab);
  // Immediately mutate SAB after writeBuffer returns — GPU buffer bytes must match pre-mutation snapshot!
  sab.fill(0x00);

  assert.equal(modernGpu.writeBufferCalls.length, 1);
  assert.equal(modernGpu.writeBufferCalls[0].isSab, true, 'aligned SAB writeBuffer uses zero-copy direct path');
  assert.equal(modernGpu.writeBufferCalls[0].rawData, sab);
  assert.equal(pool._directWriteScratch, null, 'zero scratch allocated on direct SAB writeBuffer');
  assert.equal(pool.getStats().directSharedWriteBufferCalls, 1);
  assert.equal(pool.getStats().sharedWriteBufferFallbackCount, 0);
  assert.deepEqual(dst._data.subarray(64, 64 + 512), expectedSnap);

  // Unaligned SAB length (13 bytes) still pads to 16B via bounded scratch cleanly
  const oddSab = makePatternBytes(13, 19, true);
  pool.writeBuffer(modernGpu.device, dst, 1024, oddSab);
  assert.equal(modernGpu.writeBufferCalls[1].isSab, false);
  assert.equal(modernGpu.writeBufferCalls[1].byteLength, 16);
  assert.deepEqual(dst._data.subarray(1024, 1024 + 13), new Uint8Array(oddSab));
  assert.deepEqual(Array.from(dst._data.subarray(1024 + 13, 1024 + 16)), [0, 0, 0]);

  // 2) Legacy WebGPU queue rejecting SAB with cross-realm TypeError: probe once, cache fallback
  const legacyGpu = createMockWebGpu({
    rejectSharedWriteBuffer: true,
    crossRealmSharedWriteBufferTypeError: true,
    recordBytes: true,
  });
  const legacyPool = createWgpuStagingPool({ device: legacyGpu.device });
  const legacyDst = legacyGpu.device.createBuffer({ size: 2048, usage: BUFFER_USAGE.COPY_DST });
  const sab2 = makePatternBytes(256, 73, true);
  legacyPool.writeBuffer(legacyGpu.device, legacyDst, 0, sab2);
  legacyPool.writeBuffer(legacyGpu.device, legacyDst, 256, sab2);
  legacyPool.writeBuffer(legacyGpu.device, legacyDst, 512, sab2);

  assert.equal(legacyPool.getStats().directSharedWriteBufferCalls, 0);
  assert.equal(legacyPool.getStats().sharedWriteBufferFallbackCount, 1, 'legacy SAB rejection probed once');
  assert.equal(legacyGpu.writeBufferCalls.length, 3);
  assert.ok(legacyGpu.writeBufferCalls.every((c) => c.isSab === false));
  assert.deepEqual(legacyDst._data.subarray(0, 256), new Uint8Array(sab2));
  assert.deepEqual(legacyDst._data.subarray(512, 768), new Uint8Array(sab2));

  // Non-TypeError propagates without fallback
  const errGpu = createMockWebGpu({ throwNonTypeErrorOnWriteBuffer: true });
  const errPool = createWgpuStagingPool({ device: errGpu.device });
  const errDst = errGpu.device.createBuffer({ size: 256, usage: BUFFER_USAGE.COPY_DST });
  assert.throws(() => errPool.writeBuffer(errGpu.device, errDst, 0, sab2), RangeError);
  assert.equal(errPool.getStats().sharedWriteBufferFallbackCount, 0);

  // Device loss resets cached probe state cleanly
  legacyPool.resetForDeviceLoss();
  assert.equal(legacyPool._sharedWriteBufferSupported, null);
  assert.equal(legacyPool._sharedWriteBufferQueue, null);

  // 3) WgpuResourceOps direct WriteBuffer + replay shadow preservation over SAB command buffer
  const replayGpu = createMockWebGpu({ recordBytes: true });
  const proc = new WgpuCommandProcessor(replayGpu.device, replayGpu.ctx, {
    requireNonBlackFrame: false,
    enableReplayCapture: true,
  });
  const payload = makePatternBytes(128, 61, false);
  const sabStream = new PacketBuilder()
    .createBuffer(7, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256)
    .writeBuffer(7, 0, payload)
    .finish(true);
  proc.executeCommandBuffer(sabStream);
  // Overwrite SAB command stream right after execution to verify replay shadow & GPU buffer isolation
  new Uint8Array(sabStream).fill(0xee);

  const liveBuf = proc.buffers.get(7);
  assert.deepEqual(liveBuf._data.subarray(0, 128), payload);
  assert.equal(replayGpu.writeBufferCalls[0].isSab, true, 'SAB command stream WriteBuffer runs zero-copy');
  assert.equal(proc._stagingHelper._directWriteScratch, null);
  assert.ok(proc._stagingHelper.getStats().directSharedWriteBufferCalls >= 1);

  // Also test WgpuResourceOps._writeBufferChunkedDirect directly on modern + legacy queues
  const resOps = createWgpuResourceOps();
  const directSab = makePatternBytes(64, 97, true);
  resOps._writeBufferChunkedDirect({ device: modernGpu.device }, dst, 2048, directSab);
  assert.equal(resOps._directSharedWriteBufferCalls, 1);
  assert.deepEqual(dst._data.subarray(2048, 2048 + 64), new Uint8Array(directSab));
  resOps._writeBufferChunkedDirect({ device: legacyGpu.device }, legacyDst, 1024, directSab);
  assert.equal(resOps._sharedWriteBufferFallbackCount, 1);
  assert.deepEqual(legacyDst._data.subarray(1024, 1024 + 64), new Uint8Array(directSab));
  resOps.resetForDeviceLoss();
  assert.equal(resOps._sharedWriteBufferSupported, null);

  proc.destroy();
  pool.destroy();
  legacyPool.destroy();
  errPool.destroy();
});

// =============================================================================
// 5. 3D Executor Hot-Path Throughput & PresentX Bind-Group Cache Microbenchmark
// =============================================================================

test('3D executor hot-loop throughput: 200 frames x 50 draws + 2,000 SAB WriteBuffers + PresentX bind-group cache hits', () => {
  const gpu = createMockWebGpu({ recordBytes: false });
  const proc = new WgpuCommandProcessor(gpu.device, gpu.ctx, { requireNonBlackFrame: false });
  const rs = installRenderStatePackets(proc);

  const init = new PacketBuilder()
    .createBuffer(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 4096)
    .createShaderModule(1, SHADER_STAGE.VERTEX, '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }')
    .createShaderModule(2, SHADER_STAGE.FRAGMENT, '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }')
    .createRenderPipeline(10, 1, 2)
    .finish();
  proc.executeCommandBuffer(init);

  // Build one steady-state SAB frame with 10 aligned WriteBuffers + 50 draws
  const ubBytes = makePatternBytes(256, 13, false);
  const frameBuilder = new PacketBuilder().beginFrame().setPipeline(10);
  for (let w = 0; w < 10; w += 1) {
    frameBuilder.writeBuffer(1, w * 256, ubBytes);
  }
  for (let d = 0; d < 50; d += 1) {
    frameBuilder.draw(3, 1, 0, 0);
  }
  frameBuilder.present();
  const sabFrame = frameBuilder.finish(true);

  const FRAMES = 200;
  const t0 = performance.now();
  for (let f = 0; f < FRAMES; f += 1) {
    proc.executeCommandBuffer(sabFrame);
  }
  const elapsedMs = performance.now() - t0;

  assert.equal(proc.getValidationErrors().length, 0);
  assert.equal(gpu.drawCalls, FRAMES * 50);
  assert.equal(gpu.writeBufferCalls.length, FRAMES * 10);
  assert.equal(proc._stagingHelper._directWriteScratch, null, '2,000 aligned SAB WriteBuffers allocated 0 scratch');
  assert.equal(proc._stagingHelper.getStats().directSharedWriteBufferCalls, FRAMES * 10);

  // Verify passSetBlendConstant reuses pre-allocated scratch object
  const recordedBlendColors = [];
  const fakePass = {
    setBlendConstant(c) {
      recordedBlendColors.push({ ref: c, r: c.r, g: c.g, b: c.b, a: c.a });
    },
  };
  proc._resetActivePassState();
  proc._passSetBlendConstant(fakePass, 0.1, 0.2, 0.3, 1.0);
  proc._passSetBlendConstant(fakePass, 0.1, 0.2, 0.3, 1.0); // redundant skip
  proc._passSetBlendConstant(fakePass, 0.4, 0.5, 0.6, 1.0);
  assert.equal(recordedBlendColors.length, 2);
  assert.strictEqual(
    recordedBlendColors[0].ref,
    recordedBlendColors[1].ref,
    'passSetBlendConstant must reuse pre-allocated scratch object'
  );
  assert.equal(recordedBlendColors[1].r, 0.4);

  // Verify PresentX bind-group cache hits cleanly without error on repeated 2-entry (tex + sampler) CreateBindGroup2
  const texPkt = new PacketBuilder().createTexture(50, 64, 64).finish();
  proc.executeCommandBuffer(texPkt);
  const samplerBuf = new ArrayBuffer(36);
  const sv = new DataView(samplerBuf);
  sv.setUint32(0, 60, true); // sampler id
  proc.executeCommandBuffer(new PacketBuilder().packet(V2_OPCODES.CREATE_SAMPLER2, new Uint8Array(samplerBuf)).finish());

  const bglBuf = new ArrayBuffer(24 + 2 * 24);
  const bglV = new DataView(bglBuf);
  bglV.setUint32(0, 70, true); // layout id
  bglV.setUint32(4, 2, true); // 2 entries
  // Entry 0 (@24): binding 0, fragment(2), texture(2), float(0), 2d(2)
  bglV.setUint32(24, 0, true);
  bglV.setUint32(28, 2, true);
  bglV.setUint32(32, 2, true);
  bglV.setUint32(36, 0, true);
  bglV.setUint32(40, 2, true);
  // Entry 1 (@48): binding 1, fragment(2), sampler(1), filtering(0)
  bglV.setUint32(48, 1, true);
  bglV.setUint32(52, 2, true);
  bglV.setUint32(56, 1, true);
  bglV.setUint32(60, 0, true);
  proc.executeCommandBuffer(
    new PacketBuilder().packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, new Uint8Array(bglBuf)).finish()
  );

  const bgBuf = new ArrayBuffer(16 + 2 * 48);
  const bgV = new DataView(bgBuf);
  bgV.setUint32(0, 80, true); // bg id
  bgV.setUint32(4, 70, true); // layout id
  bgV.setUint32(8, 2, true); // entryCount
  bgV.setUint32(12, 0, true); // flags
  // Entry 0 (@16): binding 0, TEXTURE_VIEW(1), resourceId=50
  bgV.setUint32(16, 0, true);
  bgV.setUint32(20, 1, true);
  bgV.setUint32(24, 50, true);
  // Entry 1 (@64): binding 1, SAMPLER(2), resourceId=60
  bgV.setUint32(64, 1, true);
  bgV.setUint32(68, 2, true);
  bgV.setUint32(72, 60, true);
  const bgPkt = new PacketBuilder().packet(V2_OPCODES.CREATE_BIND_GROUP2, new Uint8Array(bgBuf)).finish();

  const bgsBefore = gpu.createdBindGroups.length;
  for (let i = 0; i < 16; i += 1) {
    proc.executeCommandBuffer(bgPkt);
  }
  assert.equal(gpu.createdBindGroups.length - bgsBefore, 1, 'PresentX cache must create only 1 GPUBindGroup across 16 packets');
  assert.equal(rs.telemetry.presentxBindGroupCacheMisses, 1);
  assert.equal(rs.telemetry.presentxBindGroupCacheHits, 15);

  const drawsPerSec = Math.round((FRAMES * 50) / Math.max(elapsedMs / 1000, 1e-6));
  assert.ok(drawsPerSec > 0, `3D hot-loop throughput: ${drawsPerSec} draws/s (${elapsedMs.toFixed(2)}ms)`);
  proc.destroy();
});

// =============================================================================
// 6. Dual Classic Web Worker (importScripts) Compatibility
// =============================================================================

test('All modified web/workers modules load cleanly in classic WorkerGlobalScope via importScripts with zero collisions', () => {
  const ctx = {
    console,
    Math,
    Date,
    Number,
    BigInt,
    Boolean,
    String,
    Object,
    Array,
    Error,
    TypeError,
    RangeError,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    TextEncoder,
    TextDecoder,
    performance,
    setTimeout,
    clearTimeout,
  };
  ctx.globalThis = ctx;
  ctx.self = ctx;
  vm.createContext(ctx);

  const scripts = [
    'wgpu_enum_tables.js',
    'render_pass_packet_codec.js',
    'bink_presenter.js',
    'splash_frame_bridge.js',
    'wgpu_present_surface.js',
    'wgpu_staging_pool.js',
    'wgpu_resource_ops.js',
    'texture_packets.js',
    'wgpu_pass_dispatch.js',
    'bind_group_packet_codec.js',
    'wgpu_device_recovery.js',
  ];

  for (const file of scripts) {
    const src = fs.readFileSync(path.join(WORKER_DIR, file), 'utf8');
    vm.runInContext(src, ctx, { filename: file });
  }

  assert.equal(typeof ctx.PlayGta6BinkPresenter.BinkVideoPresenter, 'function');
  assert.equal(typeof ctx.PlayGta6SplashFrameBridge.SplashFrameBridge, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPresentSurface.WgpuPresentSurface, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuStagingPool.WgpuStagingPool, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuResourceOps.WgpuResourceOps, 'function');
  assert.equal(typeof ctx.PlayGta6TexturePackets.TexturePackets, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassDispatch.WgpuPassDispatch, 'function');
  assert.equal(typeof ctx.PlayGta6BindGroupPacketCodec.createBindGroup, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuDeviceRecovery.WgpuDeviceRecovery, 'function');
});
