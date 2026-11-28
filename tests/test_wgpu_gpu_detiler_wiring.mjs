import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const wgpuMod = require('../web/workers/wgpu_worker.js');
const detilerMod = require('../web/workers/gpu_detiler.js');

const {
  WgpuCommandProcessor,
  createWgpuWorkerHandler,
  buildGpuTelemetrySnapshot,
  resolveGpuDetilerApi,
  OPCODES,
  TEXTURE_USAGE,
  TEXTURE_FORMAT,
  TEXTURE_DIMENSION,
} = wgpuMod;

const {
  GFX10_SWIZZLE_MODE,
  BUFFER_USAGE,
  DETILE_WORKGROUP_SIZE_X,
  DETILE_WORKGROUP_SIZE_Y,
  alignBytesPerRow,
  detile2DReference,
  tile2DReference,
  GpuTextureDetiler,
} = detilerMod;

function makeSyntheticLinear(size, seed) {
  const data = new Uint8Array(size);
  let x = (seed ^ 0x9e3779b9) >>> 0;
  for (let i = 0; i < size; i += 1) {
    x = (x ^ ((x << 13) >>> 0)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ ((x << 5) >>> 0)) >>> 0;
    data[i] = (x ^ Math.imul(i, 131)) & 0xff;
  }
  return data;
}

/**
 * Software interpreter of the exact WGSL detile compute shader so integration tests verify
 * 100% bit-exact GPU-compute detiling output through WgpuCommandProcessor -> GpuTextureDetiler.
 */
function executeWgslDetileKernel(uniformU32, srcU32, dstU32, workgroupsX, workgroupsY) {
  const blocksX = uniformU32[0] >>> 0;
  const blocksY = uniformU32[1] >>> 0;
  const bytesPerBlock = uniformU32[2] >>> 0;
  const pitchInBlocks = uniformU32[3] >>> 0;
  const swizzleMode = uniformU32[4] >>> 0;
  const pipeBankXor = uniformU32[5] >>> 0;
  const srcByteOffset = uniformU32[6] >>> 0;
  const dstByteOffset = uniformU32[7] >>> 0;
  const dstRowPitchBytes = uniformU32[8] >>> 0;
  const srcByteLimit = uniformU32[9] >>> 0;
  const paramTilesPerRow = uniformU32[10] >>> 0;

  function readSrcByte(absOff) {
    if (absOff >= srcByteLimit) return 0;
    const wordIdx = absOff >>> 2;
    if (wordIdx >= srcU32.length) return 0;
    return (srcU32[wordIdx] >>> ((absOff & 3) * 8)) & 0xff;
  }

  function readSrcU16(absOff) {
    if (srcByteLimit < 2 || absOff > srcByteLimit - 2) return 0;
    const byteRem = absOff & 3;
    const wordIdx = absOff >>> 2;
    if (byteRem <= 2) {
      if (wordIdx >= srcU32.length) return 0;
      return (srcU32[wordIdx] >>> (byteRem * 8)) & 0xffff;
    }
    if (wordIdx + 1 >= srcU32.length) return 0;
    const lo = (srcU32[wordIdx] >>> 24) & 0xff;
    const hi = srcU32[wordIdx + 1] & 0xff;
    return (lo | (hi << 8)) >>> 0;
  }

  function readSrcU32(absOff) {
    if (srcByteLimit < 4 || absOff > srcByteLimit - 4) return 0;
    const wordIdx = absOff >>> 2;
    const byteRem = absOff & 3;
    if (byteRem === 0) {
      if (wordIdx >= srcU32.length) return 0;
      return srcU32[wordIdx] >>> 0;
    }
    if (wordIdx + 1 >= srcU32.length) return 0;
    const lo = srcU32[wordIdx] >>> 0;
    const hi = srcU32[wordIdx + 1] >>> 0;
    const shift = byteRem * 8;
    return ((lo >>> shift) | ((hi << (32 - shift)) >>> 0)) >>> 0;
  }

  function computeIntra256(isDisplay, bpb, lx, ly) {
    if (bpb === 1) {
      if (!isDisplay) return ((lx & 0xf) | ((ly & 0xf) << 4)) >>> 0;
      return (
        (lx & 7) |
        (((ly >>> 1) & 1) << 3) |
        ((ly & 1) << 4) |
        (((ly >>> 2) & 1) << 5) |
        (((lx >>> 3) & 1) << 6) |
        (((ly >>> 3) & 1) << 7)
      ) >>> 0;
    }
    if (bpb === 2) {
      return (((lx & 7) << 1) | ((ly & 7) << 4) | (((lx >>> 3) & 1) << 7)) >>> 0;
    }
    if (bpb === 4) {
      if (!isDisplay) return (((lx & 3) << 2) | ((ly & 7) << 4) | (((lx >>> 2) & 1) << 7)) >>> 0;
      return (
        ((lx & 3) << 2) |
        ((ly & 3) << 4) |
        (((lx >>> 2) & 1) << 6) |
        (((ly >>> 2) & 1) << 7)
      ) >>> 0;
    }
    if (bpb === 8) {
      if (!isDisplay) return (((lx & 1) << 3) | ((ly & 3) << 4) | (((lx >>> 1) & 3) << 6)) >>> 0;
      return (
        ((lx & 1) << 3) |
        ((ly & 1) << 4) |
        (((lx >>> 1) & 3) << 5) |
        (((ly >>> 1) & 1) << 7)
      ) >>> 0;
    }
    if (!isDisplay) return (((ly & 3) << 4) | ((lx & 3) << 6)) >>> 0;
    return (
      ((lx & 1) << 4) |
      ((ly & 1) << 5) |
      (((lx >>> 1) & 1) << 6) |
      (((ly >>> 1) & 1) << 7)
    ) >>> 0;
  }

  function computeTiledOffset(bx, by) {
    if (swizzleMode === 0) return ((by * pitchInBlocks + bx) * bytesPerBlock) >>> 0;
    const isDisplay =
      swizzleMode === 2 ||
      swizzleMode === 6 ||
      swizzleMode === 10 ||
      swizzleMode === 14 ||
      swizzleMode === 26 ||
      swizzleMode === 30;
    const isXor =
      swizzleMode === 25 || swizzleMode === 26 || swizzleMode === 29 || swizzleMode === 30;
    let blkSizeLog2 = 16;
    if (swizzleMode === 1 || swizzleMode === 2) blkSizeLog2 = 8;
    else if (swizzleMode === 5 || swizzleMode === 6) blkSizeLog2 = 12;

    let w256 = 2;
    let h256 = 2;
    if (bytesPerBlock === 1) {
      w256 = 4;
      h256 = 4;
    } else if (bytesPerBlock === 2) {
      w256 = 4;
      h256 = 3;
    } else if (bytesPerBlock === 4) {
      w256 = 3;
      h256 = 3;
    } else if (bytesPerBlock === 8) {
      w256 = 3;
      h256 = 2;
    }

    const extraLog2 = (blkSizeLog2 - 8) >>> 1;
    const wLog2 = w256 + extraLog2;
    const hLog2 = h256 + extraLog2;
    const tileX = bx >>> wLog2;
    const tileY = by >>> hLog2;
    const lx = bx & ((1 << wLog2) - 1);
    const ly = by & ((1 << hLog2) - 1);

    let intra = computeIntra256(isDisplay, bytesPerBlock, lx, ly);
    if (blkSizeLog2 >= 12) {
      const hx = lx >>> w256;
      const hy = ly >>> h256;
      intra =
        (intra |
          ((hy & 1) << 8) |
          ((hx & 1) << 9) |
          (((hy >>> 1) & 1) << 10) |
          (((hx >>> 1) & 1) << 11)) >>>
        0;
      if (blkSizeLog2 === 16) {
        intra =
          (intra |
            (((hy >>> 2) & 1) << 12) |
            (((hx >>> 2) & 1) << 13) |
            (((hy >>> 3) & 1) << 14) |
            (((hx >>> 3) & 1) << 15)) >>>
          0;
      }
    }
    if (isXor) {
      const hi = (intra >>> 12) & 0xf;
      const rev = ((hi & 1) << 3) | ((hi & 2) << 1) | ((hi & 4) >>> 1) | ((hi & 8) >>> 3);
      intra = (intra ^ (rev << 8) ^ ((pipeBankXor & 0xff) << 8)) >>> 0;
    }
    let tilesPerRow = paramTilesPerRow;
    if (tilesPerRow === 0) {
      const tileW = 1 << wLog2;
      const effPitch = pitchInBlocks > 0 ? pitchInBlocks : tileW;
      tilesPerRow = (effPitch + tileW - 1) >>> wLog2;
    }
    return ((((tileY * tilesPerRow + tileX) << blkSizeLog2) >>> 0) + intra) >>> 0;
  }

  const totalX = workgroupsX * DETILE_WORKGROUP_SIZE_X;
  const totalY = workgroupsY * DETILE_WORKGROUP_SIZE_Y;
  for (let gidY = 0; gidY < totalY; gidY += 1) {
    for (let gidX = 0; gidX < totalX; gidX += 1) {
      const by = gidY;
      let bx = gidX;
      if (bytesPerBlock === 1) bx = gidX * 4;
      else if (bytesPerBlock === 2) bx = gidX * 2;
      if (bx >= blocksX || by >= blocksY) continue;

      const dstRowWordBase = (dstByteOffset >>> 2) + by * (dstRowPitchBytes >>> 2);
      if (bytesPerBlock === 1) {
        let packed = 0;
        for (let i = 0; i < 4; i += 1) {
          const cx = bx + i;
          if (cx < blocksX) {
            packed = (packed | ((readSrcByte(srcByteOffset + computeTiledOffset(cx, by)) << (i * 8)) >>> 0)) >>> 0;
          }
        }
        dstU32[dstRowWordBase + gidX] = packed >>> 0;
      } else if (bytesPerBlock === 2) {
        let packed = 0;
        for (let i = 0; i < 2; i += 1) {
          const cx = bx + i;
          if (cx < blocksX) {
            packed = (packed | ((readSrcU16(srcByteOffset + computeTiledOffset(cx, by)) << (i * 16)) >>> 0)) >>> 0;
          }
        }
        dstU32[dstRowWordBase + gidX] = packed >>> 0;
      } else if (bytesPerBlock === 4) {
        dstU32[dstRowWordBase + bx] = readSrcU32(srcByteOffset + computeTiledOffset(bx, by)) >>> 0;
      } else if (bytesPerBlock === 8) {
        const srcBase = srcByteOffset + computeTiledOffset(bx, by);
        const dstWord = dstRowWordBase + bx * 2;
        dstU32[dstWord] = readSrcU32(srcBase) >>> 0;
        dstU32[dstWord + 1] = readSrcU32(srcBase + 4) >>> 0;
      } else {
        const srcBase = srcByteOffset + computeTiledOffset(bx, by);
        const dstWord = dstRowWordBase + bx * 4;
        dstU32[dstWord] = readSrcU32(srcBase) >>> 0;
        dstU32[dstWord + 1] = readSrcU32(srcBase + 4) >>> 0;
        dstU32[dstWord + 2] = readSrcU32(srcBase + 8) >>> 0;
        dstU32[dstWord + 3] = readSrcU32(srcBase + 12) >>> 0;
      }
    }
  }
}

function createComputeCapableMockDevice({ executeKernel = true, label = 'dev1' } = {}) {
  const buffers = [];
  const textures = [];
  const dispatches = [];
  const copyBufferToTextureCalls = [];
  const writeBufferCalls = [];
  const writeTextureCalls = [];
  const submittedCommandBuffers = [];
  let nextId = 1;

  const device = {
    label,
    features: new Set(),
    limits: {
      maxTextureDimension2D: 8192,
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
    },
    queue: {
      writeBuffer(buffer, bufferOffset, data) {
        const srcBytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        const dstBytes = new Uint8Array(buffer._storage, bufferOffset, srcBytes.byteLength);
        dstBytes.set(srcBytes);
        writeBufferCalls.push({
          buffer,
          bufferOffset,
          byteLength: srcBytes.byteLength,
        });
      },
      writeTexture(dst, data, dataLayout, size) {
        const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
        writeTextureCalls.push({
          dst: {
            texture: dst.texture,
            mipLevel: dst.mipLevel,
            origin: dst.origin ? { ...dst.origin } : undefined,
            aspect: dst.aspect,
          },
          bytes,
          dataLayout: { ...dataLayout },
          size: { ...size },
        });
      },
      submit(cmdBuffers) {
        for (const cb of cmdBuffers) {
          submittedCommandBuffers.push(cb);
          if (cb && Array.isArray(cb._ops)) {
            for (const op of cb._ops) {
              op();
            }
          }
        }
      },
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', id: nextId++, label: desc.label, code: desc.code };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', id: nextId++, label: desc.label, entries: desc.entries.slice() };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', id: nextId++, label: desc.label, bindGroupLayouts: desc.bindGroupLayouts.slice() };
    },
    createComputePipeline(desc) {
      return { kind: 'GPUComputePipeline', id: nextId++, label: desc.label, layout: desc.layout, compute: { ...desc.compute } };
    },
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        id: nextId++,
        label: desc.label || '',
        size: desc.size,
        usage: desc.usage,
        _storage: new ArrayBuffer(desc.size),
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
    createTexture(desc) {
      const sz = Array.isArray(desc.size)
        ? { width: desc.size[0], height: desc.size[1] || 1, depthOrArrayLayers: desc.size[2] || 1 }
        : desc.size;
      const tex = {
        kind: 'GPUTexture',
        id: nextId++,
        width: sz.width,
        height: sz.height || 1,
        depthOrArrayLayers: sz.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        format: desc.format,
        dimension: desc.dimension || '2d',
        usage: desc.usage,
        destroyed: false,
        createView(viewDesc) {
          return { kind: 'GPUTextureView', texture: tex, desc: viewDesc || {} };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      textures.push(tex);
      return tex;
    },
    createBindGroup(desc) {
      return {
        kind: 'GPUBindGroup',
        id: nextId++,
        label: desc.label,
        layout: desc.layout,
        entries: desc.entries.map((e) => ({ binding: e.binding, resource: { buffer: e.resource.buffer } })),
      };
    },
    createCommandEncoder() {
      const ops = [];
      return {
        beginComputePass(desc = {}) {
          let boundPipeline = null;
          let boundGroup = null;
          return {
            setPipeline(p) {
              boundPipeline = p;
            },
            setBindGroup(_idx, bg) {
              boundGroup = bg;
            },
            dispatchWorkgroups(x, y = 1, z = 1) {
              const pipe = boundPipeline;
              const bg = boundGroup;
              const entry = { label: desc.label || '', pipeline: pipe, bindGroup: bg, x, y, z };
              ops.push(() => {
                dispatches.push(entry);
                if (executeKernel && bg) {
                  const uBuf = bg.entries.find((e) => e.binding === 0).resource.buffer;
                  const sBuf = bg.entries.find((e) => e.binding === 1).resource.buffer;
                  const dBuf = bg.entries.find((e) => e.binding === 2).resource.buffer;
                  executeWgslDetileKernel(
                    new Uint32Array(uBuf._storage),
                    new Uint32Array(sBuf._storage),
                    new Uint32Array(dBuf._storage),
                    x,
                    y
                  );
                }
              });
            },
            end() {},
          };
        },
        copyBufferToTexture(src, dst, extent) {
          const srcSnap = {
            buffer: src.buffer,
            offset: src.offset,
            bytesPerRow: src.bytesPerRow,
            rowsPerImage: src.rowsPerImage,
          };
          const dstSnap = {
            texture: dst.texture,
            mipLevel: dst.mipLevel,
            origin: dst.origin ? { ...dst.origin } : { x: 0, y: 0, z: 0 },
            aspect: dst.aspect,
          };
          const extSnap = { ...extent };
          ops.push(() => {
            const totalCopyBytes = srcSnap.bytesPerRow * srcSnap.rowsPerImage;
            const copiedBytes = new Uint8Array(
              srcSnap.buffer._storage,
              srcSnap.offset,
              Math.min(totalCopyBytes, srcSnap.buffer.size - srcSnap.offset)
            ).slice();
            copyBufferToTextureCalls.push({
              src: srcSnap,
              dst: dstSnap,
              extent: extSnap,
              copiedBytes,
            });
          });
        },
        finish() {
          return { kind: 'GPUCommandBuffer', _ops: ops };
        },
      };
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture() {
      return device.createTexture({
        size: { width: 1280, height: 720, depthOrArrayLayers: 1 },
        format: 'bgra8unorm',
        usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.COPY_SRC,
      });
    },
  };

  return {
    device,
    ctx,
    buffers,
    textures,
    dispatches,
    copyBufferToTextureCalls,
    writeBufferCalls,
    writeTextureCalls,
    submittedCommandBuffers,
  };
}

function buildPacket(opcode, payload) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const out = new Uint8Array(8 + bytes.byteLength);
  const view = new DataView(out.buffer);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, bytes.byteLength, true);
  out.set(bytes, 8);
  return out;
}

function buildCreateTexturePacket(
  id,
  width,
  height,
  format = TEXTURE_FORMAT.RGBA8_UNORM,
  dimension = TEXTURE_DIMENSION.DIM_2D,
  depth = 1
) {
  const buf = new ArrayBuffer(32);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, width, true);
  view.setUint32(8, height, true);
  view.setUint32(12, depth, true);
  view.setUint32(16, 1, true);
  view.setUint32(20, format, true);
  view.setUint32(24, TEXTURE_USAGE.COPY_DST | TEXTURE_USAGE.TEXTURE_BINDING, true);
  view.setUint32(28, dimension, true);
  return buildPacket(OPCODES.CREATE_TEXTURE, new Uint8Array(buf));
}

function buildWriteTexturePacket(id, width, height, bytesPerRow, pixelBytes) {
  const buf = new ArrayBuffer(48 + pixelBytes.byteLength);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, 0, true);
  view.setUint32(8, 0, true);
  view.setUint32(12, 0, true);
  view.setUint32(16, 0, true);
  view.setUint32(20, width, true);
  view.setUint32(24, height, true);
  view.setUint32(28, 1, true);
  view.setUint32(32, bytesPerRow, true);
  view.setUint32(36, height, true);
  view.setUint32(40, pixelBytes.byteLength, true);
  view.setUint32(44, 0, true);
  new Uint8Array(buf, 48).set(pixelBytes);
  return buildPacket(OPCODES.WRITE_TEXTURE, new Uint8Array(buf));
}

function extractTightRows(paddedBytes, rowPitchBytes, tightRowBytes, rows) {
  const out = new Uint8Array(tightRowBytes * rows);
  for (let y = 0; y < rows; y += 1) {
    out.set(
      paddedBytes.subarray(y * rowPitchBytes, y * rowPitchBytes + tightRowBytes),
      y * tightRowBytes
    );
  }
  return out;
}

test('resolveGpuDetilerApi resolves gpu_detiler.js exports cleanly in Node', () => {
  const api = resolveGpuDetilerApi();
  assert.ok(api && typeof api === 'object');
  assert.equal(api.GpuTextureDetiler, GpuTextureDetiler);
  assert.equal(typeof api.detile2DReference, 'function');
  assert.equal(api.GFX10_SWIZZLE_MODE.SW_64KB_S, GFX10_SWIZZLE_MODE.SW_64KB_S);
});

test('lazy GpuTextureDetiler creation, rebindDevice(), and destroy() lifecycle', () => {
  const gpu1 = createComputeCapableMockDevice({ label: 'dev1' });
  const processor = new WgpuCommandProcessor(gpu1.device, gpu1.ctx, { format: 'bgra8unorm' });

  // Lazily created: must be null before first tiled upload, while reporting available=true.
  assert.equal(processor.gpuDetiler, null);
  assert.equal(processor._gpuDetileSrcBuffer, null);
  assert.equal(gpu1.buffers.length, 0);
  const initialStats = processor.getStats();
  assert.equal(initialStats.gpuDetilerAvailable, true);
  assert.equal(initialStats.gpuDetileDispatches, 0);
  assert.equal(initialStats.gpuDetileBytes, 0);
  assert.equal(initialStats.gpuDetileFallbackCount, 0);

  // Create texture 1 (32x32 RGBA8) and run first tiled upload.
  processor.executeCommandBuffer(buildCreateTexturePacket(1, 32, 32, TEXTURE_FORMAT.RGBA8_UNORM));
  const linear1 = makeSyntheticLinear(32 * 32 * 4, 0x101);
  const tiled1 = tile2DReference(
    { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 32, blocksY: 32, bytesPerBlock: 4 },
    linear1
  );
  assert.equal(tiled1.ok, true);

  const res1 = processor.writeTiledTextureToGpu(1, tiled1.tiledBytes, {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
  });
  assert.equal(res1.ok, true);
  assert.equal(res1.usedGpu, true);
  assert.equal(res1.fallback, false);

  const detiler1 = processor.gpuDetiler;
  const srcBuf1 = processor._gpuDetileSrcBuffer;
  assert.ok(detiler1 instanceof GpuTextureDetiler);
  assert.ok(srcBuf1);
  assert.equal(srcBuf1.usage, BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST);
  assert.equal(detiler1.isDestroyed, false);
  assert.equal(srcBuf1.destroyed, false);

  // rebindDevice() must destroy old detiler & reusable tiled src buffer and reset to lazy null.
  const gpu2 = createComputeCapableMockDevice({ label: 'dev2' });
  processor.rebindDevice(gpu2.device, gpu2.ctx);
  assert.equal(detiler1.isDestroyed, true);
  assert.equal(srcBuf1.destroyed, true);
  assert.equal(processor.gpuDetiler, null);
  assert.equal(processor._gpuDetileSrcBuffer, null);
  assert.equal(processor.getStats().gpuDetileDispatches, 1);
  assert.equal(processor.getStats().gpuDetileBytes, 32 * 32 * 4);
  assert.equal(processor.getStats().gpuDetilerAvailable, true);

  // Recreate texture on dev2 and upload again -> lazily creates fresh detiler bound to dev2.
  processor.executeCommandBuffer(buildCreateTexturePacket(2, 16, 16, TEXTURE_FORMAT.RGBA8_UNORM));
  const linear2 = makeSyntheticLinear(16 * 16 * 4, 0x202);
  const tiled2 = tile2DReference(
    { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 16, blocksY: 16, bytesPerBlock: 4 },
    linear2
  );
  const res2 = processor.writeTiledTextureToGpu(2, tiled2.tiledBytes, {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
  });
  assert.equal(res2.ok, true);
  assert.equal(res2.usedGpu, true);
  assert.equal(gpu2.dispatches.length, 1);
  assert.equal(gpu2.copyBufferToTextureCalls.length, 1);

  const detiler2 = processor.gpuDetiler;
  const srcBuf2 = processor._gpuDetileSrcBuffer;
  assert.ok(detiler2 && detiler2 !== detiler1);
  assert.ok(srcBuf2 && srcBuf2 !== srcBuf1);

  // destroy() must destroy both detiler2 and srcBuf2 cleanly and be idempotent.
  processor.destroy();
  assert.equal(detiler2.isDestroyed, true);
  assert.equal(srcBuf2.destroyed, true);
  assert.equal(srcBuf2.destroyCalls, 1);
  assert.equal(processor.gpuDetiler, null);
  assert.equal(processor._gpuDetileSrcBuffer, null);
  assert.equal(processor.getStats().gpuDetilerAvailable, false);

  processor.destroy();
  assert.equal(srcBuf2.destroyCalls, 1);
});

test('writeTiledTextureToGpu SW_64KB_S RGBA8 & BC7 bit-exact compute detile and staging buffer reuse', () => {
  const gpu = createComputeCapableMockDevice();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });

  // 1) Non-256B-aligned RGBA8 texture (37x29 -> tight row 148B -> 256B aligned bytesPerRow).
  processor.executeCommandBuffer(buildCreateTexturePacket(10, 37, 29, TEXTURE_FORMAT.RGBA8_UNORM));
  const rgbaLinear = makeSyntheticLinear(37 * 29 * 4, 0x303);
  const rgbaTiled = tile2DReference(
    { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 37, blocksY: 29, bytesPerBlock: 4 },
    rgbaLinear
  );
  assert.equal(rgbaTiled.ok, true);

  const rgbaRes = processor.writeTiledTextureToGpu(10, rgbaTiled.tiledBytes, {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
  });
  assert.equal(rgbaRes.ok, true);
  assert.equal(rgbaRes.usedGpu, true);
  assert.equal(rgbaRes.fallback, false);
  assert.equal(rgbaRes.bytesPerRow, alignBytesPerRow(37 * 4));
  assert.equal(rgbaRes.bytesPerRow, 256);
  assert.equal(rgbaRes.rowsPerImage, 29);
  assert.equal(rgbaRes.bytesDetiled, 37 * 29 * 4);
  assert.equal(gpu.dispatches.length, 1);
  assert.equal(gpu.copyBufferToTextureCalls.length, 1);

  const rgbaCopy = gpu.copyBufferToTextureCalls[0];
  assert.equal(rgbaCopy.src.bytesPerRow, 256);
  assert.equal(rgbaCopy.src.rowsPerImage, 29);
  assert.equal(rgbaCopy.extent.width, 37);
  assert.equal(rgbaCopy.extent.height, 29);
  assert.equal(rgbaCopy.extent.depthOrArrayLayers, 1);
  assert.deepEqual(
    extractTightRows(rgbaCopy.copiedBytes, 256, 37 * 4, 29),
    rgbaLinear
  );

  const firstSrcBuf = processor._gpuDetileSrcBuffer;
  assert.ok(firstSrcBuf);
  const firstSrcBufSize = firstSrcBuf.size;

  // 2) Second upload (BC7 36x28 -> 9x7 blocks x 16B = 144B -> 256B aligned) via d3d12Layout 0x109.
  // Footprint is 64 KiB (same as firstSrcBufSize), so the tiled src buffer MUST be reused!
  processor.executeCommandBuffer(buildCreateTexturePacket(11, 36, 28, TEXTURE_FORMAT.BC7_RGBA_UNORM));
  const bc7Linear = makeSyntheticLinear(9 * 7 * 16, 0x404);
  const bc7Tiled = tile2DReference(
    { d3d12Layout: 0x109, blocksX: 9, blocksY: 7, bytesPerBlock: 16 },
    bc7Linear
  );
  assert.equal(bc7Tiled.ok, true);

  const bc7Res = processor.detileTiledTextureUpload({
    textureId: 11,
    tiledBytes: bc7Tiled.tiledBytes,
    d3d12Layout: 0x109,
  });
  assert.equal(bc7Res.ok, true);
  assert.equal(bc7Res.usedGpu, true);
  assert.equal(bc7Res.fallback, false);
  assert.equal(bc7Res.bytesPerRow, 256);
  assert.equal(bc7Res.rowsPerImage, 7);
  assert.equal(bc7Res.bytesDetiled, 9 * 7 * 16);
  assert.equal(processor._gpuDetileSrcBuffer, firstSrcBuf, 'reusable tiled src buffer should be reused');
  assert.equal(processor._gpuDetileSrcBuffer.size, firstSrcBufSize);
  assert.equal(gpu.dispatches.length, 2);
  assert.equal(gpu.copyBufferToTextureCalls.length, 2);

  const bc7Copy = gpu.copyBufferToTextureCalls[1];
  assert.equal(bc7Copy.src.bytesPerRow, 256);
  assert.equal(bc7Copy.src.rowsPerImage, 7);
  assert.equal(bc7Copy.extent.width, 36);
  assert.equal(bc7Copy.extent.height, 28);
  assert.deepEqual(
    extractTightRows(bc7Copy.copiedBytes, 256, 9 * 16, 7),
    bc7Linear
  );

  // 3) Third upload larger than 64 KiB (256x128 RGBA8 -> 128 KiB tiled) grows the src buffer cleanly.
  processor.executeCommandBuffer(buildCreateTexturePacket(12, 256, 128, TEXTURE_FORMAT.RGBA8_UNORM));
  const bigLinear = makeSyntheticLinear(256 * 128 * 4, 0x505);
  const bigTiled = tile2DReference(
    { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 256, blocksY: 128, bytesPerBlock: 4 },
    bigLinear
  );
  assert.equal(bigTiled.ok, true);
  assert.ok(bigTiled.footprintBytes > firstSrcBufSize);

  const bigRes = processor.writeTiledTextureToGpu(12, bigTiled.tiledBytes, {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
  });
  assert.equal(bigRes.ok, true);
  assert.equal(bigRes.usedGpu, true);
  assert.notEqual(processor._gpuDetileSrcBuffer, firstSrcBuf);
  assert.equal(firstSrcBuf.destroyed, true);
  assert.ok(processor._gpuDetileSrcBuffer.size >= bigTiled.footprintBytes);

  const bigCopy = gpu.copyBufferToTextureCalls[2];
  assert.equal(bigCopy.src.bytesPerRow, 1024);
  assert.equal(bigCopy.src.rowsPerImage, 128);
  assert.deepEqual(bigCopy.copiedBytes, bigLinear);

  const stats = processor.getStats();
  assert.equal(stats.gpuDetilerAvailable, true);
  assert.equal(stats.gpuDetileDispatches, 3);
  assert.equal(stats.gpuDetileBytes, 37 * 29 * 4 + 9 * 7 * 16 + 256 * 128 * 4);
  assert.equal(stats.gpuDetileFallbackCount, 0);

  processor.destroy();
});

test('graceful CPU fallback on disabled detiler, thrown compute error, 3D texture, and unsupported swizzle', () => {
  // Case A: Disabled GPU detiler -> bit-exact CPU detile2DReference + queue.writeTexture.
  {
    const gpu = createComputeCapableMockDevice();
    const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      enableGpuDetiler: false,
    });
    assert.equal(processor.getStats().gpuDetilerAvailable, false);
    processor.executeCommandBuffer(buildCreateTexturePacket(1, 24, 18, TEXTURE_FORMAT.RGBA8_UNORM));

    const linear = makeSyntheticLinear(24 * 18 * 4, 0x601);
    const tiled = tile2DReference(
      { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 24, blocksY: 18, bytesPerBlock: 4 },
      linear
    );
    const expectedRef = detile2DReference(
      { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 24, blocksY: 18, bytesPerBlock: 4 },
      tiled.tiledBytes
    );
    assert.equal(expectedRef.ok, true);

    const res = processor.writeTiledTextureToGpu(1, tiled.tiledBytes, {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
    });
    assert.equal(res.ok, true);
    assert.equal(res.usedGpu, false);
    assert.equal(res.fallback, true);
    assert.equal(processor.gpuDetiler, null);
    assert.equal(gpu.dispatches.length, 0);
    assert.equal(gpu.writeTextureCalls.length, 1);
    assert.deepEqual(gpu.writeTextureCalls[0].bytes, expectedRef.dstBytes);
    assert.deepEqual(gpu.writeTextureCalls[0].bytes, linear);
    assert.equal(processor.getStats().gpuDetileFallbackCount, 1);
    assert.equal(processor.getStats().gpuDetileDispatches, 0);
    processor.destroy();
  }

  // Case B: Thrown compute error -> never throws, bit-exact CPU fallback via queue.writeTexture.
  {
    const gpu = createComputeCapableMockDevice();
    let destroyedCustom = false;
    const throwingDetiler = {
      isDestroyed: false,
      canDetile() {
        return true;
      },
      detileToTexture() {
        throw new Error('simulated WebGPU compute dispatch error');
      },
      destroy() {
        this.isDestroyed = true;
        destroyedCustom = true;
      },
    };
    const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, {
      format: 'bgra8unorm',
      gpuDetiler: throwingDetiler,
    });
    processor.executeCommandBuffer(buildCreateTexturePacket(2, 20, 12, TEXTURE_FORMAT.BC7_RGBA_UNORM));

    const linear = makeSyntheticLinear(5 * 3 * 16, 0x602);
    const tiled = tile2DReference(
      { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 5, blocksY: 3, bytesPerBlock: 16 },
      linear
    );
    const expectedRef = detile2DReference(
      { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 5, blocksY: 3, bytesPerBlock: 16 },
      tiled.tiledBytes
    );

    const res = processor.writeTiledTextureToGpu(2, tiled.tiledBytes, {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
    });
    assert.equal(res.ok, true);
    assert.equal(res.usedGpu, false);
    assert.equal(res.fallback, true);
    assert.equal(gpu.writeTextureCalls.length, 1);
    assert.deepEqual(gpu.writeTextureCalls[0].bytes, expectedRef.dstBytes);
    assert.deepEqual(gpu.writeTextureCalls[0].bytes, linear);
    assert.equal(processor.getStats().gpuDetileFallbackCount, 1);
    assert.equal(processor.getStats().gpuDetileDispatches, 0);
    processor.destroy();
    assert.equal(destroyedCustom, true);
  }

  // Case C: 3D texture -> canDetile() returns false -> CPU fallback per-slice + writeTexture.
  {
    const gpu = createComputeCapableMockDevice();
    const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
    processor.executeCommandBuffer(
      buildCreateTexturePacket(3, 16, 16, TEXTURE_FORMAT.RGBA8_UNORM, TEXTURE_DIMENSION.DIM_3D, 2)
    );
    const slice0Lin = makeSyntheticLinear(16 * 16 * 4, 0x701);
    const slice1Lin = makeSyntheticLinear(16 * 16 * 4, 0x702);
    const slice0Tiled = tile2DReference(
      { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 16, blocksY: 16, bytesPerBlock: 4 },
      slice0Lin
    );
    const slice1Tiled = tile2DReference(
      { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 16, blocksY: 16, bytesPerBlock: 4 },
      slice1Lin
    );
    const combinedTiled = new Uint8Array(slice0Tiled.footprintBytes + slice1Tiled.footprintBytes);
    combinedTiled.set(slice0Tiled.tiledBytes, 0);
    combinedTiled.set(slice1Tiled.tiledBytes, slice0Tiled.footprintBytes);

    const res = processor.writeTiledTextureToGpu(3, combinedTiled, {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
    });
    assert.equal(res.ok, true);
    assert.equal(res.usedGpu, false);
    assert.equal(res.fallback, true);
    assert.equal(gpu.dispatches.length, 0);
    assert.equal(gpu.writeTextureCalls.length, 1);
    assert.equal(gpu.writeTextureCalls[0].size.depthOrArrayLayers, 2);

    const expected3d = new Uint8Array(slice0Lin.byteLength + slice1Lin.byteLength);
    expected3d.set(slice0Lin, 0);
    expected3d.set(slice1Lin, slice0Lin.byteLength);
    assert.deepEqual(gpu.writeTextureCalls[0].bytes, expected3d);
    assert.equal(processor.getStats().gpuDetileFallbackCount, 1);
    processor.destroy();
  }

  // Case D: Unsupported swizzle mode -> never throws, increments gpuDetileFallbackCount cleanly.
  {
    const gpu = createComputeCapableMockDevice();
    const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
    processor.executeCommandBuffer(buildCreateTexturePacket(4, 16, 16, TEXTURE_FORMAT.RGBA8_UNORM));
    const dummy = makeSyntheticLinear(1024, 0x808);

    const res = processor.writeTiledTextureToGpu(4, dummy, {
      swizzleMode: GFX10_SWIZZLE_MODE.UNSUPPORTED,
    });
    assert.equal(res.ok, false);
    assert.equal(res.usedGpu, false);
    assert.equal(res.fallback, true);
    assert.equal(gpu.dispatches.length, 0);
    assert.equal(gpu.writeTextureCalls.length, 0);
    assert.equal(processor.getStats().gpuDetileFallbackCount, 1);

    // Invalid texture id / empty bytes return cleanly without throwing or bumping fallback.
    const missingRes = processor.writeTiledTextureToGpu(999, dummy, {
      swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
    });
    assert.equal(missingRes.ok, false);
    assert.equal(processor.getStats().gpuDetileFallbackCount, 1);
    processor.destroy();
  }
});

test('active _pendingEncoder reuse flushes before clobbering shared tiled staging buffer', () => {
  const gpu = createComputeCapableMockDevice();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });

  processor.executeCommandBuffer(buildCreateTexturePacket(30, 16, 16, TEXTURE_FORMAT.RGBA8_UNORM));
  processor.executeCommandBuffer(buildCreateTexturePacket(31, 16, 16, TEXTURE_FORMAT.RGBA8_UNORM));

  const linA = makeSyntheticLinear(16 * 16 * 4, 0xa01);
  const linB = makeSyntheticLinear(16 * 16 * 4, 0xa02);
  const tiledA = tile2DReference(
    { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 16, blocksY: 16, bytesPerBlock: 4 },
    linA
  );
  const tiledB = tile2DReference(
    { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 16, blocksY: 16, bytesPerBlock: 4 },
    linB
  );

  // Open an active pending upload encoder before uploading two tiled textures back-to-back.
  const activeEnc = processor._ensurePendingEncoder();
  assert.ok(activeEnc);

  const resA = processor.writeTiledTextureToGpu(30, tiledA.tiledBytes, {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
  });
  assert.equal(resA.ok, true);
  assert.equal(resA.usedGpu, true);
  assert.equal(gpu.submittedCommandBuffers.length, 0, 'first upload uses active pending encoder');

  // Second upload must flush the first pending GPU detile before overwriting shared src/uniform buffers.
  const resB = processor.writeTiledTextureToGpu(31, tiledB.tiledBytes, {
    swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
  });
  assert.equal(resB.ok, true);
  assert.equal(resB.usedGpu, true);
  assert.equal(gpu.submittedCommandBuffers.length, 1, 'second upload flushes first pending GPU detile');

  processor._flushPendingUploads(false);
  assert.equal(gpu.submittedCommandBuffers.length, 2);
  assert.equal(gpu.copyBufferToTextureCalls.length, 2);

  assert.deepEqual(
    extractTightRows(gpu.copyBufferToTextureCalls[0].copiedBytes, 256, 16 * 4, 16),
    linA
  );
  assert.deepEqual(
    extractTightRows(gpu.copyBufferToTextureCalls[1].copiedBytes, 256, 16 * 4, 16),
    linB
  );

  processor.destroy();
});

test('buildGpuTelemetrySnapshot() and worker handler surface sanitized detiler telemetry + preserve linear WriteTexture', async () => {
  const gpu = createComputeCapableMockDevice();
  const messages = [];
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { format: 'bgra8unorm' });
  const handler = createWgpuWorkerHandler({
    postMessage: (msg) => messages.push(msg),
    processor,
  });

  assert.equal(handler.processor, processor);

  // Linear binary WriteTexture packet path must remain 100% intact.
  const linearPixels = makeSyntheticLinear(8 * 8 * 4, 0x901);
  processor.executeCommandBuffer(buildCreateTexturePacket(20, 8, 8, TEXTURE_FORMAT.RGBA8_UNORM));
  processor.executeCommandBuffer(buildWriteTexturePacket(20, 8, 8, 8 * 4, linearPixels));
  assert.equal(gpu.writeTextureCalls.length, 1);
  assert.deepEqual(gpu.writeTextureCalls[0].bytes, linearPixels);

  // Worker message path for tiled texture upload (GPU compute).
  processor.executeCommandBuffer(buildCreateTexturePacket(21, 32, 32, TEXTURE_FORMAT.RGBA8_UNORM));
  const tiledSrc = tile2DReference(
    { swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S, blocksX: 32, blocksY: 32, bytesPerBlock: 4 },
    makeSyntheticLinear(32 * 32 * 4, 0x902)
  );
  await handler.handleMessage({
    id: 2,
    type: 'write-tiled-texture',
    textureId: 21,
    tiledBytes: tiledSrc.tiledBytes,
    swizzleMode: GFX10_SWIZZLE_MODE.SW_64KB_S,
  });

  const tiledReply = messages.find((m) => m.type === 'tiled-texture-written' && m.id === 2);
  assert.ok(tiledReply);
  assert.equal(tiledReply.ok, true);
  assert.equal(tiledReply.usedGpu, true);
  assert.equal(tiledReply.fallback, false);
  assert.equal(tiledReply.bytesDetiled, 32 * 32 * 4);

  // Trigger one fallback via unsupported swizzle mode.
  await handler.handleMessage({
    id: 3,
    type: 'write-tiled-texture',
    textureId: 21,
    tiledBytes: tiledSrc.tiledBytes,
    swizzleMode: GFX10_SWIZZLE_MODE.UNSUPPORTED,
  });

  // Verify buildGpuTelemetrySnapshot() sanitized fields.
  const snap = buildGpuTelemetrySnapshot(processor, { timestamp: 123456 });
  assert.equal(snap.gpuDetilerAvailable, true);
  assert.equal(snap.gpuDetileDispatches, 1);
  assert.equal(snap.gpuDetileBytes, 32 * 32 * 4);
  assert.equal(snap.gpuDetileFallbackCount, 1);

  // Verify worker gpu-stats reply also exposes sanitized fields.
  await handler.handleMessage({ id: 4, type: 'gpu-stats' });
  const statsReply = messages.find((m) => m.type === 'gpu-stats' && m.id === 4);
  assert.ok(statsReply);
  assert.equal(statsReply.gpuDetilerAvailable, true);
  assert.equal(statsReply.gpuDetileDispatches, 1);
  assert.equal(statsReply.gpuDetileBytes, 32 * 32 * 4);
  assert.equal(statsReply.gpuDetileFallbackCount, 1);

  await handler.handleMessage({ id: 5, destroy: true });
  const snapAfterDestroy = buildGpuTelemetrySnapshot(processor, { timestamp: 123457 });
  assert.equal(snapAfterDestroy.gpuDetilerAvailable, false);
});
