import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const detilerMod = require('../web/workers/gpu_detiler.js');
const repackerMod = require('../web/workers/gpu_row_repacker.js');
const texturePacketsMod = require('../web/workers/texture_packets.js');
const textureFormatsMod = require('../web/workers/texture_formats.js');

const {
  GFX10_SWIZZLE_MODE,
  BUFFER_USAGE,
  DETILE_UNIFORM_U32_COUNT,
  DETILE_UNIFORM_BYTE_SIZE,
  DETILE_UNIFORM_RING_STRIDE,
  DETILE_UNIFORM_RING_SLOTS,
  DETILE_UNIFORM_RING_BYTES,
  DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES,
  alignBytesPerRow,
  computeGfx10TiledByteOffset2D,
  computeGfx10TiledFootprint2D,
  detile2DReference,
  tile2DReference,
  buildGfx10DetileWgsl,
  GpuTextureDetiler,
} = detilerMod;

const {
  REPACK_WORKGROUP_SIZE_X,
  REPACK_WORKGROUP_SIZE_Y,
  REPACK_UNIFORM_U32_COUNT,
  REPACK_UNIFORM_BYTE_SIZE,
  DEFAULT_UNIFORM_RING_STRIDE,
  DEFAULT_UNIFORM_RING_SLOTS,
  computeRowRepackDispatchGrid,
  buildRowRepackWgsl,
  GpuRowRepacker,
} = repackerMod;

const { TexturePackets } = texturePacketsMod;
const {
  TextureScratchPool,
  classifyTextureFormatSupport,
  describeTextureFormatCapabilities,
  padTextureRowsForWriteTexture,
  expandA8ToRgba8,
  expandA8ToRgba8Layout,
} = textureFormatsMod;

function makeBytes(len, seed = 1) {
  const out = new Uint8Array(len);
  let x = (seed ^ 0x9e3779b9) >>> 0;
  for (let i = 0; i < len; i += 1) {
    x = (x ^ ((x << 13) >>> 0)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ ((x << 5) >>> 0)) >>> 0;
    out[i] = (x ^ Math.imul(i, 97)) & 0xff;
  }
  return out;
}

// Faithful software interpreter of gpu_row_repacker.js WGSL kernel (verifies zero write races).
function executeRowRepackKernel(uniformU32, srcU32, dstU32, wgX, wgY) {
  const srcByteOffset = uniformU32[0] >>> 0;
  const dstByteOffset = uniformU32[1] >>> 0;
  const srcRowPitch = uniformU32[2] >>> 0;
  const dstRowPitch = uniformU32[3] >>> 0;
  const copyRowBytes = uniformU32[4] >>> 0;
  const totalRows = uniformU32[5] >>> 0;
  const srcByteLimit = uniformU32[6] >>> 0;
  const flags = uniformU32[7] >>> 0;
  const dstRowWords = dstRowPitch >>> 2;
  const written = new Set();
  let duplicateWrites = 0;

  function readSrcByte(absOff) {
    if (absOff >= srcByteLimit) return 0;
    const wi = absOff >>> 2;
    if (wi >= srcU32.length) return 0;
    return (srcU32[wi] >>> ((absOff & 3) * 8)) & 0xff;
  }

  for (let gy = 0; gy < wgY * REPACK_WORKGROUP_SIZE_Y; gy += 1) {
    for (let gx = 0; gx < wgX * REPACK_WORKGROUP_SIZE_X; gx += 1) {
      if (gy >= totalRows || gx >= dstRowWords) continue;
      const dstWordIdx = (dstByteOffset >>> 2) + gy * dstRowWords + gx;
      if (dstWordIdx >= dstU32.length) continue;
      if (written.has(dstWordIdx)) duplicateWrites += 1;
      written.add(dstWordIdx);

      const byteInRow = gx << 2;
      if (byteInRow >= copyRowBytes) {
        dstU32[dstWordIdx] = 0;
        continue;
      }
      const absSrcByte = srcByteOffset + gy * srcRowPitch + byteInRow;
      if ((flags & 1) !== 0 && byteInRow + 4 <= copyRowBytes && srcByteLimit >= 4 && absSrcByte <= srcByteLimit - 4) {
        const wi = absSrcByte >>> 2;
        dstU32[dstWordIdx] = wi < srcU32.length ? srcU32[wi] >>> 0 : 0;
        continue;
      }
      let packed = 0;
      const rem = Math.min(4, copyRowBytes - byteInRow);
      for (let b = 0; b < rem; b += 1) {
        packed = (packed | ((readSrcByte(absSrcByte + b) << (b * 8)) >>> 0)) >>> 0;
      }
      dstU32[dstWordIdx] = packed >>> 0;
    }
  }
  return { writtenWords: written.size, duplicateWrites };
}

// Software interpreter for gpu_detiler.js WGSL kernel reading uniforms at dynamicOffset!
function executeDetileKernelAtOffset(uniformU32, srcU32, dstU32, wgX, wgY) {
  const blocksX = uniformU32[0] >>> 0;
  const blocksY = uniformU32[1] >>> 0;
  const bpb = uniformU32[2] >>> 0;
  const pitchInBlocks = uniformU32[3] >>> 0;
  const swizzleMode = uniformU32[4] >>> 0;
  const modeInfo = uniformU32[5] >>> 0;
  const pipeBankXor = modeInfo & 0xff;
  const srcByteOffset = uniformU32[6] >>> 0;
  const dstByteOffset = uniformU32[7] >>> 0;
  const dstRowPitchBytes = uniformU32[8] >>> 0;
  const srcByteLimit = uniformU32[9] >>> 0;
  const tailX = uniformU32[11] & 0xffff;
  const tailY = (uniformU32[11] >>> 16) & 0xffff;

  // Validate packed modeInfo bit 31 is set for all tiled modes.
  if (swizzleMode !== 0) {
    assert.notEqual(modeInfo & 0x80000000, 0, 'tiled detile uniform u[5] must pack modeInfo bit 31');
  }

  const srcBytes = new Uint8Array(srcU32.buffer, srcU32.byteOffset, srcU32.byteLength);
  const dstBytes = new Uint8Array(dstU32.buffer, dstU32.byteOffset, dstU32.byteLength);
  const res = detile2DReference(
    {
      swizzleMode, blocksX, blocksY, bytesPerBlock: bpb, pitchInBlocks, pipeBankXor,
      srcByteOffset, dstByteOffset, dstRowPitchBytes, srcByteLimit, tailX, tailY,
    },
    srcBytes,
    dstBytes
  );
  assert.equal(res.ok, true);
  assert.ok(wgX >= 1 && wgY >= 1);
  return { modeInfo };
}

/**
 * Deferred-execution WebGPU mock device supporting `minUniformBufferOffsetAlignment: 256`
 * and `setBindGroup(0, bg, dynamicOffsets)`. Commands execute ONLY on `queue.submit()`,
 * proving zero uniform overwrite hazards across multiple dispatches in the same encoder!
 */
function createDeferredDynamicMockDevice({
  kernelMode = 'detile',
  failComputePipeline = false,
  withCompute = true,
  minUniformBufferOffsetAlignment = 256,
} = {}) {
  let nextId = 1;
  const buffers = [];
  const bindGroupLayouts = [];
  const bindGroups = [];
  const pipelines = [];
  const writeBufferCalls = [];
  const dispatches = [];
  const copyBufferToBufferCalls = [];
  const copyBufferToTextureCalls = [];
  let computePassCount = 0;

  const device = {
    limits: {
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      minUniformBufferOffsetAlignment,
    },
    queue: {
      writeBuffer(buffer, bufferOffset, data, dataOffset, size) {
        let srcBytes;
        if (dataOffset !== undefined && size !== undefined) {
          srcBytes = new Uint8Array(data.buffer, data.byteOffset + dataOffset, size);
        } else {
          srcBytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        }
        new Uint8Array(buffer._storage, bufferOffset, srcBytes.byteLength).set(srcBytes);
        writeBufferCalls.push({
          buffer, bufferOffset, byteLength: srcBytes.byteLength,
          argCount: arguments.length,
        });
      },
      submit(cmdBuffers) {
        for (const cb of cmdBuffers) {
          if (cb && Array.isArray(cb._ops)) {
            for (const op of cb._ops) op();
          }
        }
      },
    },
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer', id: nextId++, label: desc.label || '',
        size: desc.size, usage: desc.usage, _storage: new ArrayBuffer(desc.size),
        destroyed: false, destroyCalls: 0,
        destroy() { this.destroyed = true; this.destroyCalls += 1; },
      };
      buffers.push(buf);
      return buf;
    },
    createCommandEncoder() {
      const ops = [];
      return {
        beginComputePass(desc = {}) {
          computePassCount += 1;
          let boundPipe = null;
          let boundBg = null;
          let boundDynOffsets = null;
          return {
            setPipeline(p) { boundPipe = p; },
            setBindGroup(idx, bg, dynOffsets) {
              assert.equal(idx, 0);
              boundBg = bg;
              boundDynOffsets = dynOffsets ? Array.from(dynOffsets) : null;
            },
            dispatchWorkgroups(wx, wy, wz = 1) {
              const pipe = boundPipe;
              const bg = boundBg;
              const dyn = boundDynOffsets ? boundDynOffsets.slice() : [0];
              ops.push(() => {
                const uEntry = bg.entries[0].resource;
                const uBuf = uEntry.buffer;
                const sBuf = bg.entries[1].resource.buffer;
                const dBuf = bg.entries[2].resource.buffer;
                const dynOff = dyn[0] || 0;
                assert.equal(dynOff % minUniformBufferOffsetAlignment, 0, 'dynamicOffset must be aligned');
                const wordCount = kernelMode === 'repack' ? REPACK_UNIFORM_U32_COUNT : DETILE_UNIFORM_U32_COUNT;
                const uSlice = new Uint32Array(uBuf._storage, dynOff, wordCount);
                const kernelRes =
                  kernelMode === 'repack'
                    ? executeRowRepackKernel(uSlice, new Uint32Array(sBuf._storage), new Uint32Array(dBuf._storage), wx, wy)
                    : executeDetileKernelAtOffset(uSlice, new Uint32Array(sBuf._storage), new Uint32Array(dBuf._storage), wx, wy);
                dispatches.push({ label: desc.label, pipe, bg, dynamicOffset: dynOff, wx, wy, wz, kernelRes });
              });
            },
            end() {},
          };
        },
        copyBufferToBuffer(srcBuf, srcOff, dstBuf, dstOff, size) {
          ops.push(() => {
            const bytes = new Uint8Array(srcBuf._storage, srcOff, size);
            new Uint8Array(dstBuf._storage, dstOff, size).set(bytes);
            copyBufferToBufferCalls.push({ srcBuf, srcOff, dstBuf, dstOff, size });
          });
        },
        copyBufferToTexture(src, dst, extent) {
          const s = { buffer: src.buffer, offset: src.offset, bytesPerRow: src.bytesPerRow, rowsPerImage: src.rowsPerImage };
          const d = { texture: dst.texture, mipLevel: dst.mipLevel, origin: { ...dst.origin }, aspect: dst.aspect };
          const e = { ...extent };
          ops.push(() => {
            const len = Math.min(s.bytesPerRow * s.rowsPerImage, s.buffer.size - s.offset);
            const bytes = new Uint8Array(s.buffer._storage, s.offset, len).slice();
            copyBufferToTextureCalls.push({ src: s, dst: d, extent: e, bytes });
          });
        },
        finish() { return { _ops: ops }; },
      };
    },
  };

  if (withCompute) {
    device.createShaderModule = (desc) => ({ id: nextId++, label: desc.label, code: desc.code });
    device.createBindGroupLayout = (desc) => {
      const bgl = { id: nextId++, label: desc.label, entries: desc.entries.slice() };
      bindGroupLayouts.push(bgl);
      return bgl;
    };
    device.createPipelineLayout = (desc) => ({ id: nextId++, label: desc.label, bindGroupLayouts: desc.bindGroupLayouts.slice() });
    device.createComputePipeline = (desc) => {
      if (failComputePipeline) throw new Error('simulated compute pipeline failure');
      const p = { id: nextId++, label: desc.label, layout: desc.layout };
      pipelines.push(p);
      return p;
    };
    device.createBindGroup = (desc) => {
      const bg = {
        id: nextId++, label: desc.label, layout: desc.layout,
        entries: desc.entries.map((e) => ({ binding: e.binding, resource: { ...e.resource } })),
      };
      bindGroups.push(bg);
      return bg;
    };
  }

  return {
    device, buffers, bindGroupLayouts, bindGroups, pipelines,
    writeBufferCalls, dispatches, copyBufferToBufferCalls, copyBufferToTextureCalls,
    getComputePassCount: () => computePassCount,
  };
}

test('GpuTextureDetiler dynamic-offset 32 KiB uniform ring prevents multi-dispatch overwrite hazards before submit()', () => {
  const env = createDeferredDynamicMockDevice({ kernelMode: 'detile' });
  const detiler = new GpuTextureDetiler(env.device);

  assert.equal(DETILE_UNIFORM_RING_STRIDE, 256);
  assert.equal(DETILE_UNIFORM_RING_SLOTS, 128);
  assert.equal(DETILE_UNIFORM_RING_BYTES, 32768);
  assert.equal(DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES, 64);

  // Encode 4 DIFFERENT detiles into ONE command encoder BEFORE calling queue.submit()!
  const encoder = env.device.createCommandEncoder();
  const cases = [
    { mode: GFX10_SWIZZLE_MODE.SW_256B_S, bx: 16, by: 16, bpb: 4, pbx: 0, seed: 101 },
    { mode: GFX10_SWIZZLE_MODE.SW_4KB_D, bx: 24, by: 18, bpb: 4, pbx: 0, seed: 202 },
    { mode: GFX10_SWIZZLE_MODE.SW_64KB_S_X, bx: 13, by: 9, bpb: 8, pbx: 0x3a, seed: 303 },
    { mode: GFX10_SWIZZLE_MODE.SW_64KB_D_X, bx: 7, by: 5, bpb: 16, pbx: 0xc5, seed: 404 },
  ];
  const outputs = [];
  for (let i = 0; i < cases.length; i += 1) {
    const c = cases[i];
    const tightRow = c.bx * c.bpb;
    const dstPitch = alignBytesPerRow(tightRow);
    const linear = makeBytes(tightRow * c.by, c.seed);
    const foot = computeGfx10TiledFootprint2D(c.mode, c.bx, c.by, c.bpb);
    const srcBuf = env.device.createBuffer({ size: foot, usage: BUFFER_USAGE.STORAGE });
    const dstBuf = env.device.createBuffer({ size: dstPitch * c.by, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC });
    tile2DReference({ swizzleMode: c.mode, blocksX: c.bx, blocksY: c.by, bytesPerBlock: c.bpb, pipeBankXor: c.pbx }, linear, new Uint8Array(srcBuf._storage));

    const res = detiler.detileBufferToBuffer(encoder, {
      srcBuffer: srcBuf, dstBuffer: dstBuf, swizzleMode: c.mode,
      blocksX: c.bx, blocksY: c.by, bytesPerBlock: c.bpb, pipeBankXor: c.pbx,
      dstRowPitchBytes: dstPitch,
    });
    assert.equal(res.ok, true);
    assert.equal(res.dynamicOffset, i * 256, `dispatch ${i} must use distinct 256B slot offset`);
    outputs.push({ linear, dstBuf, tightRow, dstPitch, by: c.by });
  }

  // Verify 32 KiB uniform ring buffer and hasDynamicOffset BGL!
  const bgl0 = env.bindGroupLayouts[0].entries[0];
  assert.equal(bgl0.buffer.hasDynamicOffset, true);
  assert.equal(bgl0.buffer.minBindingSize, DETILE_UNIFORM_BYTE_SIZE);
  const ringBuf = env.buffers.find((b) => b.label.includes('uniform-ring'));
  assert.ok(ringBuf);
  assert.equal(ringBuf.size, 32768);
  assert.deepEqual(env.writeBufferCalls.map((c) => c.bufferOffset), [0, 256, 512, 768]);

  // Execute all 4 deferred dispatches on submit(): every single output must match bit-for-bit!
  env.device.queue.submit([encoder.finish()]);
  assert.equal(env.dispatches.length, 4);
  assert.deepEqual(env.dispatches.map((d) => d.dynamicOffset), [0, 256, 512, 768]);
  for (let i = 0; i < outputs.length; i += 1) {
    const o = outputs[i];
    const actual = new Uint8Array(o.dstBuf._storage);
    for (let y = 0; y < o.by; y += 1) {
      assert.deepEqual(
        actual.subarray(y * o.dstPitch, y * o.dstPitch + o.tightRow),
        o.linear.subarray(y * o.tightRow, (y + 1) * o.tightRow),
        `deferred dispatch ${i} row ${y} must not be overwritten`
      );
    }
  }

  // Test ring overflow past uniformRingSlots + clean flushUniformRing() + destroy()!
  const smallRingDetiler = new GpuTextureDetiler({ device: env.device, uniformRingSlots: 3 });
  const sBuf = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE });
  const dBuf = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE });
  const encOverflow = env.device.createCommandEncoder();
  const offs = [];
  for (let i = 0; i < 5; i += 1) {
    const r = smallRingDetiler.detileBufferToBuffer(encOverflow, {
      srcBuffer: sBuf, dstBuffer: dBuf, swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
      blocksX: 8, blocksY: 8, bytesPerBlock: 4, dstRowPitchBytes: 32,
    });
    assert.equal(r.ok, true);
    offs.push(r.dynamicOffset);
  }
  assert.deepEqual(offs, [0, 256, 512, 0, 256]);
  assert.equal(smallRingDetiler.getStats().uniformRingOverflows, 1);
  smallRingDetiler.flushUniformRing();
  assert.equal(smallRingDetiler.getStats().uniformRingSlot, 0);
  smallRingDetiler.destroy();
  detiler.destroy();
});

test('GpuTextureDetiler detileBatchToTexture encodes multi-mip/multi-slice batch in ONE compute pass', () => {
  const env = createDeferredDynamicMockDevice({ kernelMode: 'detile' });
  const detiler = new GpuTextureDetiler(env.device);
  const dstTex = { kind: 'GPUTexture', id: 77 };

  const mips = [
    { mip: 0, layer: 0, bx: 16, by: 16, bpb: 16, seed: 11 },
    { mip: 1, layer: 0, bx: 8, by: 8, bpb: 16, seed: 22 },
    { mip: 2, layer: 0, bx: 4, by: 4, bpb: 16, seed: 33 },
    { mip: 0, layer: 1, bx: 16, by: 16, bpb: 16, seed: 44 },
  ];
  const expected = [];
  const items = mips.map((m) => {
    const tightRow = m.bx * m.bpb;
    const linear = makeBytes(tightRow * m.by, m.seed);
    const foot = computeGfx10TiledFootprint2D(GFX10_SWIZZLE_MODE.SW_4KB_S, m.bx, m.by, m.bpb);
    const srcBuf = env.device.createBuffer({ size: foot, usage: BUFFER_USAGE.STORAGE });
    tile2DReference({ swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S, blocksX: m.bx, blocksY: m.by, bytesPerBlock: m.bpb }, linear, new Uint8Array(srcBuf._storage));
    expected.push({ linear, tightRow, by: m.by, pitch: alignBytesPerRow(tightRow) });
    return {
      srcBuffer: srcBuf, dstTexture: dstTex, swizzleMode: GFX10_SWIZZLE_MODE.SW_4KB_S,
      blocksX: m.bx, blocksY: m.by, bytesPerBlock: m.bpb, blockWidth: 4, blockHeight: 4,
      mipLevel: m.mip, arrayLayer: m.layer,
    };
  });

  const enc = env.device.createCommandEncoder();
  const batchRes = detiler.detileBatchToTexture(enc, items);
  assert.equal(batchRes.ok, true);
  assert.equal(batchRes.dispatches, 4);
  assert.equal(batchRes.computePasses, 1);
  assert.equal(env.getComputePassCount(), 1, 'entire batch must use a single compute pass');

  env.device.queue.submit([enc.finish()]);
  assert.equal(env.copyBufferToTextureCalls.length, 4);
  for (let i = 0; i < expected.length; i += 1) {
    const copy = env.copyBufferToTextureCalls[i];
    const exp = expected[i];
    assert.equal(copy.dst.mipLevel, mips[i].mip);
    assert.equal(copy.dst.origin.z, mips[i].layer);
    for (let y = 0; y < exp.by; y += 1) {
      assert.deepEqual(
        copy.bytes.subarray(y * exp.pitch, y * exp.pitch + exp.tightRow),
        exp.linear.subarray(y * exp.tightRow, (y + 1) * exp.tightRow),
        `batch item ${i} row ${y} mismatch`
      );
    }
  }
  detiler.destroy();
});

test('GpuTextureDetiler 64-entry bind-group LRU cache evicts on 65th pair, respects size changes, and invalidates on destroy/deviceLost', () => {
  const env = createDeferredDynamicMockDevice({ kernelMode: 'detile' });
  const detiler = new GpuTextureDetiler(env.device);
  assert.equal(detiler.getStats().maxBindGroupCacheEntries, 64);

  const dstBuf = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE });
  const srcs = [];
  const enc = env.device.createCommandEncoder();
  for (let i = 0; i < 65; i += 1) {
    const s = env.device.createBuffer({ size: 256, usage: BUFFER_USAGE.STORAGE });
    srcs.push(s);
    const r = detiler.detileBufferToBuffer(enc, {
      srcBuffer: s, dstBuffer: dstBuf, swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
      blocksX: 8, blocksY: 8, bytesPerBlock: 4, dstRowPitchBytes: 32,
    });
    assert.equal(r.ok, true);
  }
  assert.equal(detiler.getStats().bindGroupCacheSize, 64);
  assert.equal(detiler.getStats().bindGroupCacheEvictions, 1);

  // Hitting srcs[64] reuses cached BG; changing srcs[64].size forces a cache miss.
  const hitsBefore = detiler.getStats().bindGroupCacheHits;
  detiler.detileBufferToBuffer(enc, {
    srcBuffer: srcs[64], dstBuffer: dstBuf, swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
    blocksX: 8, blocksY: 8, bytesPerBlock: 4, dstRowPitchBytes: 32,
  });
  assert.equal(detiler.getStats().bindGroupCacheHits, hitsBefore + 1);

  const missesBefore = detiler.getStats().bindGroupCacheMisses;
  srcs[64].size = 512;
  detiler.detileBufferToBuffer(enc, {
    srcBuffer: srcs[64], dstBuffer: dstBuf, swizzleMode: GFX10_SWIZZLE_MODE.SW_256B_S,
    blocksX: 8, blocksY: 8, bytesPerBlock: 4, dstRowPitchBytes: 32,
  });
  assert.equal(detiler.getStats().bindGroupCacheMisses, missesBefore + 1);

  // onDeviceLost clears cache cleanly.
  detiler.onDeviceLost(env.device);
  assert.equal(detiler.getStats().bindGroupCacheSize, 0);
  detiler.destroy();
  assert.equal(detiler.isDestroyed, true);
});

test('detile2DReference 1D LUT + Uint32Array word-copy CPU fallback matches computeGfx10TiledByteOffset2D bit-for-bit', () => {
  const cases = [
    { mode: GFX10_SWIZZLE_MODE.LINEAR, bx: 17, by: 9, bpb: 4, pbx: 0, off: 0 },
    { mode: GFX10_SWIZZLE_MODE.SW_256B_S, bx: 19, by: 13, bpb: 1, pbx: 0, off: 3 },
    { mode: GFX10_SWIZZLE_MODE.SW_256B_D, bx: 11, by: 7, bpb: 2, pbx: 0, off: 2 },
    { mode: GFX10_SWIZZLE_MODE.SW_4KB_S, bx: 37, by: 23, bpb: 4, pbx: 0, off: 16 },
    { mode: GFX10_SWIZZLE_MODE.SW_64KB_D, bx: 25, by: 19, bpb: 8, pbx: 0, off: 32 },
    { mode: GFX10_SWIZZLE_MODE.SW_64KB_S_X, bx: 15, by: 11, bpb: 16, pbx: 0x5d, off: 64 },
    { mode: GFX10_SWIZZLE_MODE.SW_64KB_D_X, bx: 13, by: 11, bpb: 16, pbx: 0xa3, off: 5 }, // unaligned byte offset
  ];
  for (const c of cases) {
    const tightRow = c.bx * c.bpb;
    const dstPitch = alignBytesPerRow(tightRow);
    const linear = makeBytes(tightRow * c.by, 700 + c.mode + c.bpb);
    const foot = computeGfx10TiledFootprint2D(c.mode, c.bx, c.by, c.bpb);
    const tiled = new Uint8Array(c.off + foot + 12);
    tile2DReference({ swizzleMode: c.mode, blocksX: c.bx, blocksY: c.by, bytesPerBlock: c.bpb, pipeBankXor: c.pbx, tiledByteOffset: c.off }, linear, tiled);

    // Cross-check every block against computeGfx10TiledByteOffset2D directly.
    const res = detile2DReference(
      { swizzleMode: c.mode, blocksX: c.bx, blocksY: c.by, bytesPerBlock: c.bpb, pipeBankXor: c.pbx, srcByteOffset: c.off, dstRowPitchBytes: dstPitch },
      tiled
    );
    assert.equal(res.ok, true);
    for (let y = 0; y < c.by; y += 1) {
      for (let x = 0; x < c.bx; x += 1) {
        const tiledOff = c.off + computeGfx10TiledByteOffset2D(c.mode, x, y, c.bpb, c.bx, c.pbx);
        const dstOff = y * dstPitch + x * c.bpb;
        assert.deepEqual(res.dstBytes.subarray(dstOff, dstOff + c.bpb), tiled.subarray(tiledOff, tiledOff + c.bpb));
      }
      assert.deepEqual(res.dstBytes.subarray(y * dstPitch, y * dstPitch + tightRow), linear.subarray(y * tightRow, (y + 1) * tightRow));
    }
  }
});

test('GpuRowRepacker WGSL validity, single-dispatch repacking (4B-aligned & byte-level pitches), dynamic ring, and fallback', () => {
  const wgsl = buildRowRepackWgsl();
  assert.equal(/^\s*enable\s+/m.test(wgsl), false, 'WGSL must not use vendor extensions');
  assert.equal(/\batomic\w*\b/.test(wgsl), false, 'WGSL must be race-free without atomics');
  assert.ok(wgsl.includes('@compute @workgroup_size(16, 4, 1)'));
  assert.ok(wgsl.includes('var<uniform> params: RowRepackParams;'));
  assert.ok(wgsl.includes('var<storage, read> srcWords: array<u32>;'));
  assert.ok(wgsl.includes('var<storage, read_write> dstWords: array<u32>;'));
  let depth = 0;
  for (const ch of wgsl) {
    if (ch === '{') depth += 1;
    else if (ch === '}') depth -= 1;
    assert.ok(depth >= 0);
  }
  assert.equal(depth, 0);

  const grid = computeRowRepackDispatchGrid(2048, 1080);
  assert.deepEqual(grid, { dstRowWords: 512, workgroupsX: 32, workgroupsY: 270 });

  // 1) Multi-dispatch in 1 encoder: BOTH 4B-aligned (1920 -> 2048, 32 rows) AND byte-level unaligned (13 -> 256, 17 rows)!
  const env = createDeferredDynamicMockDevice({ kernelMode: 'repack' });
  const repacker = new GpuRowRepacker(env.device);
  assert.equal(repacker.uniformRingStride, DEFAULT_UNIFORM_RING_STRIDE);
  assert.equal(repacker.uniformRingSlots, DEFAULT_UNIFORM_RING_SLOTS);
  assert.equal(repacker.uniformRingBytes, 32768);

  const enc = env.device.createCommandEncoder();
  const srcA = env.device.createBuffer({ size: 1920 * 32, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC });
  const dstA = env.device.createBuffer({ size: 2048 * 32, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC });
  const dataA = makeBytes(1920 * 32, 801);
  new Uint8Array(srcA._storage).set(dataA);
  new Uint8Array(dstA._storage).fill(0xee); // dirty padding must be zeroed!

  const srcB = env.device.createBuffer({ size: 4 + 13 * 17 + 7, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC });
  const dstB = env.device.createBuffer({ size: 256 + 256 * 17, usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC });
  const dataB = makeBytes(13 * 17, 802);
  new Uint8Array(srcB._storage, 5, dataB.byteLength).set(dataB); // non-4B-aligned srcOffset=5, srcRowPitch=13!
  new Uint8Array(dstB._storage).fill(0xdd);

  const resA = repacker.repackBufferRows(enc, {
    srcBuffer: srcA, srcOffset: 0, dstBuffer: dstA, dstOffset: 0,
    srcRowPitch: 1920, dstRowPitch: 2048, totalRows: 32,
  });
  const resB = repacker.repackBufferRows(enc, {
    srcBuffer: srcB, srcOffset: 5, dstBuffer: dstB, dstOffset: 256,
    srcRowPitch: 13, dstRowPitch: 256, totalRows: 17,
  });
  assert.equal(resA.ok, true); assert.equal(resA.usedCompute, true); assert.equal(resA.dynamicOffset, 0);
  assert.equal(resB.ok, true); assert.equal(resB.usedCompute, true); assert.equal(resB.dynamicOffset, 256);

  env.device.queue.submit([enc.finish()]);
  assert.equal(env.dispatches.length, 2);
  assert.equal(env.copyBufferToBufferCalls.length, 0);
  assert.equal(env.dispatches[0].kernelRes.duplicateWrites, 0);
  assert.equal(env.dispatches[1].kernelRes.duplicateWrites, 0);

  const outA = new Uint8Array(dstA._storage);
  for (let r = 0; r < 32; r += 1) {
    assert.deepEqual(outA.subarray(r * 2048, r * 2048 + 1920), dataA.subarray(r * 1920, (r + 1) * 1920));
    for (let p = 1920; p < 2048; p += 1) assert.equal(outA[r * 2048 + p], 0);
  }
  const outB = new Uint8Array(dstB._storage);
  for (let r = 0; r < 17; r += 1) {
    const base = 256 + r * 256;
    assert.deepEqual(outB.subarray(base, base + 13), dataB.subarray(r * 13, (r + 1) * 13));
    for (let p = 13; p < 256; p += 1) assert.equal(outB[base + p], 0);
  }

  repacker.onDeviceLost(env.device);
  assert.equal(repacker.getStats().bindGroupCacheSize, 0);
  assert.equal(repacker.getStats().deviceLostResets, 1);
  repacker.destroy();
  assert.equal(repacker.isDestroyed, true);

  // 2) Fallback to copyBufferToBuffer when compute pipeline fails OR device lacks compute!
  for (const cfg of [{ failComputePipeline: true, withCompute: true }, { withCompute: false }]) {
    const fbEnv = createDeferredDynamicMockDevice({ kernelMode: 'repack', ...cfg });
    const fbRepacker = new GpuRowRepacker(fbEnv.device);
    const fbSrc = fbEnv.device.createBuffer({ size: 128 * 10, usage: BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.STORAGE });
    const fbDst = fbEnv.device.createBuffer({ size: 256 * 10, usage: BUFFER_USAGE.COPY_DST | BUFFER_USAGE.STORAGE });
    const fbData = makeBytes(128 * 10, 901);
    new Uint8Array(fbSrc._storage).set(fbData);
    const fbEnc = fbEnv.device.createCommandEncoder();
    const fbRes = fbRepacker.repackBufferRows(fbEnc, {
      srcBuffer: fbSrc, srcOffset: 0, dstBuffer: fbDst, dstOffset: 0,
      srcRowPitch: 128, dstRowPitch: 256, totalRows: 10,
    });
    assert.equal(fbRes.ok, true);
    assert.equal(fbRes.usedCompute, false);
    assert.equal(fbRes.fallback, true);
    assert.equal(fbRes.rowCopies, 10);
    fbEnv.device.queue.submit([fbEnc.finish()]);
    assert.equal(fbEnv.copyBufferToBufferCalls.length, 10);
    const fbOut = new Uint8Array(fbDst._storage);
    for (let r = 0; r < 10; r += 1) {
      assert.deepEqual(fbOut.subarray(r * 256, r * 256 + 128), fbData.subarray(r * 128, (r + 1) * 128));
    }
    fbRepacker.destroy();
  }
});

test('GpuRowRepacker dual classic Web Worker (importScripts + globalThis.PlayGta6GpuRowRepacker) compatibility', () => {
  const vmCtx = vm.createContext({
    Uint8Array, Uint32Array, Int32Array, Float64Array, ArrayBuffer, Math, Number, Object, Array, Error,
  });
  vmCtx.self = vmCtx;
  vmCtx.globalThis = vmCtx;
  const src = readFileSync(path.join(WORKERS_DIR, 'gpu_row_repacker.js'), 'utf8');
  assert.doesNotThrow(() => {
    vm.runInContext(src, vmCtx, { filename: 'gpu_row_repacker.js' });
    vm.runInContext(src, vmCtx, { filename: 'gpu_row_repacker.js' });
  });
  assert.ok(vmCtx.PlayGta6GpuRowRepacker);
  assert.equal(typeof vmCtx.PlayGta6GpuRowRepacker.GpuRowRepacker, 'function');
  assert.equal(typeof vmCtx.PlayGta6GpuRowRepacker.buildRowRepackWgsl, 'function');
});

test('TexturePackets wires GpuRowRepacker for multi-row unaligned GPU copies & falls back cleanly for tiny rows', () => {
  const env = createDeferredDynamicMockDevice({ kernelMode: 'repack' });
  const processor = { device: env.device, textures: new Map(), textureViews: new Map() };
  const tp = new TexturePackets(processor, null);
  const tex = { kind: 'GPUTexture', width: 48, height: 16, depthOrArrayLayers: 1, mipLevelCount: 1, format: 'rgba8unorm' };

  // 16 rows (>= 8 threshold), unaligned 192B pitch -> 256B aligned via ONE compute dispatch (0 copyBufferToBuffer calls!).
  const srcBuf = env.device.createBuffer({ size: 192 * 16, usage: BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.STORAGE });
  const pixels = makeBytes(192 * 16, 1234);
  new Uint8Array(srcBuf._storage).set(pixels);

  const enc1 = env.device.createCommandEncoder();
  const r1 = tp.copyBufferToTexture(
    enc1,
    { buffer: srcBuf, offset: 0, bytesPerRow: 192, rowsPerImage: 16 },
    { texture: tex, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
    { width: 48, height: 16, depthOrArrayLayers: 1 }
  );
  assert.equal(r1.repacked, true);
  assert.equal(r1.usedComputeRepack, true);
  assert.equal(r1.bytesPerRow, 256);
  assert.equal(tp.gpuRowRepackDispatches, 1);

  env.device.queue.submit([enc1.finish()]);
  assert.equal(env.dispatches.length, 1);
  assert.equal(env.copyBufferToBufferCalls.length, 0);
  assert.equal(env.copyBufferToTextureCalls.length, 1);
  const uploaded = env.copyBufferToTextureCalls[0].bytes;
  for (let r = 0; r < 16; r += 1) {
    assert.deepEqual(uploaded.subarray(r * 256, r * 256 + 192), pixels.subarray(r * 192, (r + 1) * 192));
  }

  // Tiny 4-row copy (< 8 threshold) -> exact copyBufferToBuffer fallback (4 row copies, 0 new compute dispatches).
  const enc2 = env.device.createCommandEncoder();
  const r2 = tp.copyBufferToTexture(
    enc2,
    { buffer: srcBuf, offset: 0, bytesPerRow: 192, rowsPerImage: 4 },
    { texture: tex, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
    { width: 48, height: 4, depthOrArrayLayers: 1 }
  );
  assert.equal(r2.repacked, true);
  assert.equal(r2.usedComputeRepack, false);
  env.device.queue.submit([enc2.finish()]);
  assert.equal(env.dispatches.length, 1);
  assert.equal(env.copyBufferToBufferCalls.length, 4);

  tp.destroy();
});

test('TexturePackets SAB oversized src.byteLength range-copy fix copies ONLY needed span + 5-arg _writeBufferChunked', () => {
  // 1) Huge 16 MiB SharedArrayBuffer with a 4 KiB texture at offset 1 MiB (legacy TypeError SAB rejection).
  const hugeSab = new SharedArrayBuffer(16 * 1024 * 1024);
  const hugeView = new Uint8Array(hugeSab);
  const offset = 1024 * 1024;
  const texBytes = makeBytes(256 * 16, 4444); // 4 KiB
  hugeView.set(texBytes, offset);

  const writeTexCalls = [];
  const legacyDevice = {
    queue: {
      writeTexture(dst, data, layout, size) {
        if (data.buffer instanceof SharedArrayBuffer) {
          throw new TypeError('legacy WebGPU rejects SAB');
        }
        writeTexCalls.push({
          byteLength: data.byteLength,
          offset: layout.offset,
          bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice(),
          size: { ...size },
        });
      },
      writeBuffer() {},
    },
  };
  const tp = new TexturePackets({ device: legacyDevice, textures: new Map(), textureViews: new Map() }, null, {
    maxScratchBytes: 64 * 1024, // 64 KiB cap (would overflow if full 16 MiB SAB were copied!)
  });
  const tex = { kind: 'GPUTexture', width: 64, height: 16, depthOrArrayLayers: 1, mipLevelCount: 1, format: 'rgba8unorm' };
  const res = tp.writeTexture(
    { texture: tex, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
    hugeView,
    { offset, bytesPerRow: 256, rowsPerImage: 16 },
    { width: 64, height: 16, depthOrArrayLayers: 1 }
  );
  assert.equal(res.uploaded, true);
  assert.equal(res.copiedFromSab, true);
  assert.equal(writeTexCalls.length, 1);
  assert.equal(writeTexCalls[0].byteLength, 4096, 'must copy ONLY needed 4 KiB range, NEVER full 16 MiB SAB!');
  assert.equal(writeTexCalls[0].offset, 0, 'fallback SAB slice starts at layout.offset = 0');
  assert.deepEqual(writeTexCalls[0].bytes, texBytes);
  assert.equal(tp.getStats().scratchBufferAllocations, 1, '4 KiB fits in 64 KiB scratch pool');
  assert.equal(tp.getStats().uploadBytes, 4096);

  // 2) 5-arg queue.writeBuffer in _writeBufferChunked (zero subarray churn) + 3-arg mock fallback.
  const calls5 = [];
  const dev5 = {
    queue: {
      writeBuffer(buffer, bufferOffset, data, dataOffset, size) {
        calls5.push({ buffer, bufferOffset, dataRef: data, dataOffset, size, argCount: arguments.length });
      },
    },
  };
  const tpChunk = new TexturePackets({ device: dev5, textures: new Map(), textureViews: new Map() }, null, {
    maxWriteChunkBytes: 512,
  });
  const payload = makeBytes(1200, 5555);
  const mockBuf = { id: 1 };
  tpChunk._writeBufferChunked(dev5, mockBuf, 64, payload);
  assert.equal(calls5.length, 3);
  assert.equal(calls5[0].argCount, 5);
  assert.equal(calls5[0].dataRef, payload, '5-arg writeBuffer passes original buffer directly with zero subarray allocation');
  assert.deepEqual(
    calls5.map((c) => [c.bufferOffset, c.dataOffset, c.size]),
    [[64, 0, 512], [576, 512, 512], [1088, 1024, 176]]
  );

  // 3-arg mock fallback receives exact chunk subarrays.
  const calls3 = [];
  const dev3 = {
    queue: {
      writeBuffer(buffer, bufferOffset, data) {
        calls3.push({ bufferOffset, bytes: data.slice() });
      },
    },
  };
  tpChunk._writeBufferChunked(dev3, mockBuf, 0, payload);
  assert.equal(calls3.length, 3);
  assert.deepEqual(calls3[0].bytes, payload.subarray(0, 512));
  assert.deepEqual(calls3[1].bytes, payload.subarray(512, 1024));
  assert.deepEqual(calls3[2].bytes, payload.subarray(1024, 1200));

  tp.destroy();
  tpChunk.destroy();
});

test('texture_formats.js cached feature bitmask, shared EMPTY_UINT8, zero-subarray row padding, and 32-bit A8->RGBA8 bit-exactness', () => {
  // 1) Shared EMPTY_UINT8 on zero-byte scratch acquisition.
  const pool = new TextureScratchPool({ maxBytes: 4096 });
  const z1 = pool.acquire(0);
  const z2 = pool.acquire(0);
  assert.equal(z1.view.byteLength, 0);
  assert.equal(z1.view, z2.view, 'zero-byte acquire must return shared EMPTY_UINT8 singleton');

  // 2) Cached device feature bitmask avoids repeated .has() calls on same Set, refreshes if size changes.
  let hasCalls = 0;
  const baseSet = new Set(['texture-compression-bc', 'float32-filterable']);
  const instrumentedFeatures = {
    get size() { return baseSet.size; },
    has(k) { hasCalls += 1; return baseSet.has(k); },
  };
  const cap1 = describeTextureFormatCapabilities('r32float', { deviceFeatures: instrumentedFeatures });
  assert.equal(cap1.filterable, true);
  const callsAfterFirst = hasCalls;
  assert.ok(callsAfterFirst > 0);
  for (let i = 0; i < 20; i += 1) {
    assert.equal(classifyTextureFormatSupport('bc7-rgba-unorm', { deviceFeatures: instrumentedFeatures }).supported, true);
    assert.equal(describeTextureFormatCapabilities('bc7-rgba-unorm', { deviceFeatures: instrumentedFeatures }).supported, true);
  }
  assert.equal(hasCalls, callsAfterFirst, 'cached feature bitmask must eliminate repeated device.features.has() calls');

  baseSet.add('texture-compression-bc-sliced-3d');
  assert.equal(classifyTextureFormatSupport('bc7-rgba-unorm', { dimension: '3d', deviceFeatures: instrumentedFeatures }).supported, true);
  assert.ok(hasCalls > callsAfterFirst, 'cache refreshes automatically when feature set size changes');

  // 3) Zero-subarray row padding (4B-aligned multi-row, unaligned byte multi-row, and dirty scratch zeroing).
  const scratch = new Uint8Array(256 * 12).fill(0xaa);
  const srcAligned = makeBytes(64 * 10, 7771);
  const padAligned = padTextureRowsForWriteTexture(srcAligned, 64, 256, 10, scratch);
  for (let r = 0; r < 10; r += 1) {
    assert.deepEqual(padAligned.subarray(r * 256, r * 256 + 64), srcAligned.subarray(r * 64, (r + 1) * 64));
    for (let p = 64; p < 256; p += 1) assert.equal(padAligned[r * 256 + p], 0);
  }
  scratch.fill(0xbb);
  const srcOdd = makeBytes(19 * 7, 7772);
  const padOdd = padTextureRowsForWriteTexture(srcOdd, 19, 256, 7, scratch);
  for (let r = 0; r < 7; r += 1) {
    assert.deepEqual(padOdd.subarray(r * 256, r * 256 + 19), srcOdd.subarray(r * 19, (r + 1) * 19));
    for (let p = 19; p < 256; p += 1) assert.equal(padOdd[r * 256 + p], 0);
  }

  // 4) 32-bit Uint32Array A8 -> RGBA8 expansion: 100% bit-exact across odd/even widths, multi-layer, dirty scratch!
  const dirtyScratch = new Uint8Array(1024 * 32).fill(0xff);
  for (const [w, h, d] of [[1, 1, 1], [3, 5, 1], [17, 9, 2], [65, 7, 1], [137, 4, 3]]) {
    const a8 = makeBytes(w * h * d, 8800 + w * 13 + h);
    dirtyScratch.fill(0xfe);
    const lay = expandA8ToRgba8Layout(a8, w, h, { depthOrLayers: d, alignBytesPerRow: 256, scratchBuffer: dirtyScratch });
    assert.equal(lay.bytesPerRow, Math.ceil((w * 4) / 256) * 256);
    for (let z = 0; z < d; z += 1) {
      for (let y = 0; y < h; y += 1) {
        const dstRow = (z * h + y) * lay.bytesPerRow;
        const srcRow = (z * h + y) * w;
        for (let x = 0; x < w; x += 1) {
          assert.equal(lay.data[dstRow + x * 4], 0);
          assert.equal(lay.data[dstRow + x * 4 + 1], 0);
          assert.equal(lay.data[dstRow + x * 4 + 2], 0);
          assert.equal(lay.data[dstRow + x * 4 + 3], a8[srcRow + x]);
        }
        for (let p = w * 4; p < lay.bytesPerRow; p += 1) {
          assert.equal(lay.data[dstRow + p], 0, 'A8 trailing row padding must be zeroed');
        }
      }
    }
    const tight = expandA8ToRgba8(a8, w, h, { depthOrLayers: d });
    assert.equal(tight.byteLength, w * h * d * 4);
    for (let i = 0; i < a8.byteLength; i += 1) {
      assert.equal(tight[i * 4], 0);
      assert.equal(tight[i * 4 + 1], 0);
      assert.equal(tight[i * 4 + 2], 0);
      assert.equal(tight[i * 4 + 3], a8[i]);
    }
  }
  pool.destroy();
});
