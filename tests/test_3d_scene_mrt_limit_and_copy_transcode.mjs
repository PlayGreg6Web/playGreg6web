import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const wgpuMod = require('../web/workers/wgpu_worker.js');
const recoveryMod = require('../web/workers/wgpu_device_recovery.js');
const resourceOpsMod = require('../web/workers/wgpu_resource_ops.js');
const transcodeMod = require('../web/workers/texture_copy_transcode.js');
const rsMod = require('../web/workers/render_state_packets.js');
const tpMod = require('../web/workers/texture_packets.js');

const {
  WgpuCommandProcessor,
  OPCODES,
  OPCODE_COPY_TEXTURE,
  COPY_TEXTURE_FLAG_TRANSCODE,
  TEXTURE_USAGE,
  TEXTURE_DIMENSION,
  SHADER_STAGE,
  OPTIONAL_ADAPTER_LIMIT_SPECS,
  selectSupportedAdapterLimits,
  requestNegotiatedDevice,
} = wgpuMod;

const {
  COPY_TEXTURE_FLAG_TRANSCODE: TC_FLAG,
  TRANSCODE_BYTES_PER_ROW_ALIGNMENT,
  TRANSCODE_BUFFER_USAGE,
  isCopyTextureTranscode,
  getTextureCopyFormatMetrics,
  planTextureCopyTranscode,
  TextureCopyTranscodeScratchPool,
  encodeTextureCopyTranscodeOnEncoder,
} = transcodeMod;

const { installRenderStatePackets, TEXTURE_FORMAT_NAMES: V2_TEXTURE_FORMAT_NAMES } = rsMod;
const { installTexturePackets } = tpMod;

function v2FormatCode(name) {
  const idx = V2_TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `unknown v2 format ${name}`);
  return idx;
}

class StreamBuilder {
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

  createTexture2({
    id,
    width,
    height,
    depthOrLayers = 1,
    mipLevels = 1,
    sampleCount = 1,
    usage = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST | TEXTURE_USAGE.COPY_SRC,
    dimension = TEXTURE_DIMENSION.DIM_2D,
    format = 'rgba8unorm',
  }) {
    const buf = new ArrayBuffer(40);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, width, true);
    view.setUint32(8, height, true);
    view.setUint32(12, depthOrLayers, true);
    view.setUint32(16, mipLevels, true);
    view.setUint32(20, sampleCount, true);
    view.setUint32(24, usage, true);
    view.setUint8(28, dimension);
    view.setUint8(29, typeof format === 'number' ? format : v2FormatCode(format));
    view.setUint8(30, 0);
    view.setUint8(31, 0);
    return this.packet(OPCODES.CREATE_TEXTURE2, new Uint8Array(buf));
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
    reserved = 0,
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
    view.setUint32(52, reserved, true);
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

  createComputePipeline(id, csId) {
    const buf = new ArrayBuffer(16);
    const view = new DataView(buf);
    view.setUint32(0, id, true);
    view.setUint32(4, csId, true);
    return this.packet(OPCODES.CREATE_COMPUTE_PIPELINE, new Uint8Array(buf));
  }

  setComputePipeline(id) {
    const buf = new ArrayBuffer(4);
    new DataView(buf).setUint32(0, id, true);
    return this.packet(OPCODES.SET_COMPUTE_PIPELINE, new Uint8Array(buf));
  }

  dispatchCompute(x, y = 1, z = 1) {
    const buf = new ArrayBuffer(12);
    const view = new DataView(buf);
    view.setUint32(0, x, true);
    view.setUint32(4, y, true);
    view.setUint32(8, z, true);
    return this.packet(OPCODES.DISPATCH_COMPUTE, new Uint8Array(buf));
  }

  finish() {
    const total = this.chunks.reduce((sum, c) => sum + c.byteLength, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of this.chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out.buffer;
  }
}

/**
 * Simulates a WebGPU device with byte-exact backing memory for buffers and 2D/array textures
 * and strict validation that no destroyed buffer is ever used in a submitted command buffer.
 */
function createByteExactMockWebGpu({ features = ['texture-compression-bc'], limits = {} } = {}) {
  let nextHandle = 1;
  const createdBuffers = [];
  const createdTextures = [];
  const events = [];
  const submits = [];
  const workDoneResolvers = [];

  function allocTextureBacking(desc) {
    const metric = getTextureCopyFormatMetrics(desc.format);
    const bpb = metric ? metric.bytesPerBlock : 4;
    const bw = metric && metric.compressed ? metric.blockWidth : 1;
    const bh = metric && metric.compressed ? metric.blockHeight : 1;
    const mips = desc.mipLevelCount || 1;
    const layers = (desc.size && desc.size.depthOrArrayLayers) || 1;
    const baseW = (desc.size && desc.size.width) || 1;
    const baseH = (desc.size && desc.size.height) || 1;
    const mipPlanes = [];
    for (let m = 0; m < mips; m += 1) {
      const mw = Math.max(1, baseW >>> m);
      const mh = Math.max(1, baseH >>> m);
      const cols = Math.ceil(mw / bw);
      const rows = Math.ceil(mh / bh);
      mipPlanes.push({
        cols,
        rows,
        bw,
        bh,
        bpb,
        layers,
        bytes: new Uint8Array(cols * rows * bpb * layers),
      });
    }
    return mipPlanes;
  }

  const swapchainView = { kind: 'GPUTextureView', id: 'swapchain-view' };
  const ctx = {
    getCurrentTexture() {
      return {
        createView() {
          return swapchainView;
        },
      };
    },
  };

  const device = {
    features: new Set(features),
    limits: { maxBufferSize: 256 * 1024 * 1024, ...limits },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
    },
    createComputePipeline(desc) {
      return { kind: 'GPUComputePipeline', handle: nextHandle++, desc };
    },
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        bytes: new Uint8Array(desc.size),
        destroyed: false,
        destroy() {
          buf.destroyed = true;
          events.push({ op: 'destroyBuffer', handle: buf.handle, size: buf.size });
        },
      };
      createdBuffers.push(buf);
      events.push({ op: 'createBuffer', handle: buf.handle, size: buf.size, usage: buf.usage });
      return buf;
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        mipPlanes: allocTextureBacking(desc),
        destroyed: false,
        createView(viewDesc) {
          return { kind: 'GPUTextureView', textureHandle: tex.handle, viewDesc };
        },
        destroy() {
          tex.destroyed = true;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createCommandEncoder() {
      const encOps = [];
      const referencedBuffers = [];
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            draw() {},
            end() {},
          };
        },
        copyTextureToBuffer(src, dst, copySize) {
          assert.equal(dst.bytesPerRow % 256, 0, 'bytesPerRow must be 256-byte aligned');
          assert.ok(dst.buffer && !dst.buffer.destroyed, 'scratch buffer must be live at encode time');
          referencedBuffers.push(dst.buffer);
          encOps.push({ op: 'copyTextureToBuffer', src, dst, copySize });
        },
        copyBufferToTexture(src, dst, copySize) {
          assert.equal(src.bytesPerRow % 256, 0, 'bytesPerRow must be 256-byte aligned');
          assert.ok(src.buffer && !src.buffer.destroyed, 'scratch buffer must be live at encode time');
          referencedBuffers.push(src.buffer);
          encOps.push({ op: 'copyBufferToTexture', src, dst, copySize });
        },
        copyTextureToTexture(src, dst, copySize) {
          encOps.push({ op: 'copyTextureToTexture', src, dst, copySize });
        },
        finish() {
          return { kind: 'GPUCommandBuffer', encOps, referencedBuffers };
        },
      };
    },
    queue: {
      writeTexture() {},
      writeBuffer() {},
      submit(cbs) {
        for (const cb of cbs) {
          for (const buf of cb.referencedBuffers) {
            assert.equal(
              buf.destroyed,
              false,
              `WebGPU validation error: destroyed buffer #${buf.handle} used in queue.submit()`
            );
          }
          for (const rec of cb.encOps) {
            events.push(rec);
            if (rec.op === 'copyTextureToBuffer') {
              const plane = rec.src.texture.mipPlanes[rec.src.mipLevel];
              const ox = rec.src.origin.x / plane.bw;
              const oy = rec.src.origin.y / plane.bh;
              const oz = rec.src.origin.z;
              const cols = rec.copySize.width / plane.bw;
              const rows = rec.copySize.height / plane.bh;
              const layers = rec.copySize.depthOrArrayLayers;
              const rowBytes = cols * plane.bpb;
              const bpr = rec.dst.bytesPerRow;
              const rpi = rec.dst.rowsPerImage || rows;
              for (let z = 0; z < layers; z += 1) {
                for (let r = 0; r < rows; r += 1) {
                  const srcOff = ((oz + z) * plane.rows + (oy + r)) * plane.cols * plane.bpb + ox * plane.bpb;
                  const dstOff = (rec.dst.offset || 0) + (z * rpi + r) * bpr;
                  rec.dst.buffer.bytes.set(plane.bytes.subarray(srcOff, srcOff + rowBytes), dstOff);
                }
              }
            } else if (rec.op === 'copyBufferToTexture') {
              const plane = rec.dst.texture.mipPlanes[rec.dst.mipLevel];
              const ox = rec.dst.origin.x / plane.bw;
              const oy = rec.dst.origin.y / plane.bh;
              const oz = rec.dst.origin.z;
              const cols = rec.copySize.width / plane.bw;
              const rows = rec.copySize.height / plane.bh;
              const layers = rec.copySize.depthOrArrayLayers;
              const rowBytes = cols * plane.bpb;
              const bpr = rec.src.bytesPerRow;
              const rpi = rec.src.rowsPerImage || rows;
              for (let z = 0; z < layers; z += 1) {
                for (let r = 0; r < rows; r += 1) {
                  const srcOff = (rec.src.offset || 0) + (z * rpi + r) * bpr;
                  const dstOff = ((oz + z) * plane.rows + (oy + r)) * plane.cols * plane.bpb + ox * plane.bpb;
                  plane.bytes.set(rec.src.buffer.bytes.subarray(srcOff, srcOff + rowBytes), dstOff);
                }
              }
            }
          }
        }
        submits.push(cbs);
      },
      onSubmittedWorkDone() {
        return new Promise((resolve) => {
          workDoneResolvers.push(resolve);
        });
      },
    },
  };

  function flushWorkDone() {
    while (workDoneResolvers.length > 0) {
      workDoneResolvers.shift()();
    }
  }

  return { device, ctx, createdBuffers, createdTextures, events, submits, flushWorkDone };
}

// =============================================================================
// 1. WebGPU Device Limit Parity (maxColorAttachmentBytesPerSample & Native-parity limits)
// =============================================================================

test('selectSupportedAdapterLimits negotiates maxColorAttachmentBytesPerSample and all Native-parity limits cleanly', () => {
  assert.strictEqual(recoveryMod.OPTIONAL_ADAPTER_LIMIT_SPECS, OPTIONAL_ADAPTER_LIMIT_SPECS);
  const byName = new Map(OPTIONAL_ADAPTER_LIMIT_SPECS.map((s) => [s.name, s]));

  // Verify maxColorAttachmentBytesPerSample spec: defaultMin=32, cap=128
  assert.deepEqual(byName.get('maxColorAttachmentBytesPerSample'), {
    name: 'maxColorAttachmentBytesPerSample',
    defaultMin: 32,
    cap: 128,
  });

  // Verify all key 3D-scene & per-pass/compute/texture limits matching Native Dawn m2_model.h.
  for (const [name, defaultMin, cap] of [
    ['maxTextureDimension1D', 8192, 16384],
    ['maxTextureDimension2D', 8192, 16384],
    ['maxTextureDimension3D', 2048, 16384],
    ['maxTextureArrayLayers', 256, 2048],
    ['maxColorAttachments', 8, 16],
    ['maxColorAttachmentBytesPerSample', 32, 128],
    ['maxBindGroups', 4, 8],
    ['maxInterStageShaderVariables', 16, 32],
    ['maxVertexBuffers', 8, 16],
    ['maxVertexAttributes', 16, 32],
    ['maxDynamicUniformBuffersPerPipelineLayout', 8, 16],
    ['maxComputeInvocationsPerWorkgroup', 256, 1024],
    ['maxComputeWorkgroupSizeX', 256, 1024],
    ['maxComputeWorkgroupSizeY', 256, 1024],
  ]) {
    assert.deepEqual(byName.get(name), { name, defaultMin, cap }, `limit spec mismatch for ${name}`);
  }

  // Adapter at core WebGPU default (32 bytes/sample) -> omitted so device creation never fails.
  assert.deepEqual(
    selectSupportedAdapterLimits({
      limits: {
        maxColorAttachmentBytesPerSample: 32,
        maxColorAttachments: 8,
        maxBindGroups: 4,
        maxComputeInvocationsPerWorkgroup: 256,
      },
    }),
    {}
  );

  // Typical D3D12/Chrome desktop adapter (64 B/sample -> fits 5-MRT >= 40 B/sample G-buffer passes).
  assert.deepEqual(
    selectSupportedAdapterLimits({
      limits: {
        maxColorAttachmentBytesPerSample: 64,
        maxColorAttachments: 8,
        maxBindGroups: 4,
        maxInterStageShaderVariables: 28,
        maxComputeInvocationsPerWorkgroup: 1024,
        maxComputeWorkgroupSizeX: 1024,
        maxComputeWorkgroupSizeY: 1024,
        maxTextureDimension2D: 16384,
        maxTextureArrayLayers: 2048,
      },
    }),
    {
      maxColorAttachmentBytesPerSample: 64,
      maxInterStageShaderVariables: 28,
      maxComputeInvocationsPerWorkgroup: 1024,
      maxComputeWorkgroupSizeX: 1024,
      maxComputeWorkgroupSizeY: 1024,
      maxTextureDimension2D: 16384,
      maxTextureArrayLayers: 2048,
    }
  );

  // Adapter reporting > 128 B/sample -> clamped to 128.
  assert.deepEqual(
    selectSupportedAdapterLimits({
      limits: {
        maxColorAttachmentBytesPerSample: 256,
        maxColorAttachments: 32,
        maxBindGroups: 16,
      },
    }),
    {
      maxColorAttachmentBytesPerSample: 128,
      maxColorAttachments: 16,
      maxBindGroups: 8,
    }
  );
});

test('requestNegotiatedDevice forwards maxColorAttachmentBytesPerSample in requiredLimits and falls back cleanly', async () => {
  const calls = [];
  const adapter = {
    features: new Set(['texture-compression-bc']),
    limits: {
      maxColorAttachmentBytesPerSample: 64,
      maxSampledTexturesPerShaderStage: 64,
      maxComputeInvocationsPerWorkgroup: 1024,
    },
    async requestDevice(desc) {
      calls.push(desc || null);
      return {
        features: new Set(['texture-compression-bc']),
        limits: {
          maxColorAttachmentBytesPerSample: 64,
          maxSampledTexturesPerShaderStage: 64,
          maxComputeInvocationsPerWorkgroup: 1024,
        },
      };
    },
  };

  const result = await requestNegotiatedDevice(adapter);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].requiredLimits.maxColorAttachmentBytesPerSample, 64);
  assert.equal(calls[0].requiredLimits.maxSampledTexturesPerShaderStage, 64);
  assert.equal(calls[0].requiredLimits.maxComputeInvocationsPerWorkgroup, 1024);
  assert.equal(result.device.limits.maxColorAttachmentBytesPerSample, 64);

  // If a constrained/buggy driver rejects requiredLimits, requestNegotiatedDevice still acquires a device.
  const fallbackCalls = [];
  const flakyAdapter = {
    features: new Set(['texture-compression-bc']),
    limits: { maxColorAttachmentBytesPerSample: 64 },
    async requestDevice(desc) {
      fallbackCalls.push(desc || null);
      if (desc && desc.requiredLimits) {
        throw new Error('driver rejected requiredLimits');
      }
      return { features: new Set(['texture-compression-bc']), limits: { maxColorAttachmentBytesPerSample: 32 } };
    },
  };
  const fallbackRes = await requestNegotiatedDevice(flakyAdapter);
  assert.equal(fallbackCalls.length, 2);
  assert.equal(fallbackCalls[0].requiredLimits.maxColorAttachmentBytesPerSample, 64);
  assert.equal(fallbackCalls[1].requiredLimits, undefined);
  assert.ok(fallbackRes.device);
});

// =============================================================================
// 2. Pure Transcode Layout Planner & Validation (texture_copy_transcode.js)
// =============================================================================

test('planTextureCopyTranscode validates BCn <-> uncompressed pairs, block math, small mips, and error cases', () => {
  assert.equal(COPY_TEXTURE_FLAG_TRANSCODE, 1);
  assert.equal(TC_FLAG, 1);
  assert.equal(isCopyTextureTranscode(0), false);
  assert.equal(isCopyTextureTranscode(1), true);
  assert.equal(isCopyTextureTranscode(3), true);

  // rgba32uint (16B, 1x1) -> bc3-rgba-unorm (16B, 4x4), non-256-aligned row (3 blocks = 48 B -> 256 B/row)
  const srcU16 = {
    dimension: '2d',
    format: 'rgba32uint',
    sampleCount: 1,
    usage: TEXTURE_USAGE.COPY_SRC,
    mipLevelCount: 2,
    width: 16,
    height: 8,
    depthOrArrayLayers: 2,
  };
  const dstBc3 = {
    dimension: '2d',
    format: 'bc3-rgba-unorm',
    sampleCount: 1,
    usage: TEXTURE_USAGE.COPY_DST,
    mipLevelCount: 2,
    width: 64,
    height: 32,
    depthOrArrayLayers: 2,
  };
  const planned1 = planTextureCopyTranscode(dstBc3, srcU16, {
    dstId: 2,
    srcId: 1,
    dstMip: 0,
    srcMip: 0,
    dstX: 4,
    dstY: 8,
    dstZ: 0,
    srcX: 1,
    srcY: 2,
    srcZ: 0,
    width: 3,
    height: 4,
    depthOrArrayLayers: 2,
    reserved: 1,
  });
  assert.equal(planned1.status, 'valid');
  assert.deepEqual(planned1.plan, {
    cols: 3,
    rows: 4,
    srcWidth: 3,
    srcHeight: 4,
    dstWidth: 12,
    dstHeight: 16,
    depthOrArrayLayers: 2,
    bytesPerBlock: 16,
    rowBytes: 48,
    bytesPerRow: 256,
    rowsPerImage: 4,
    requiredBytes: 256 * 4 * 2,
  });

  // Reverse direction: bc1-rgba-unorm (8B, 4x4) mip 1 (logical 2x2 -> physical 4x4) -> rg32uint (8B, 1x1) 1x1
  const srcBc1 = {
    dimension: '2d',
    format: 'bc1-rgba-unorm',
    sampleCount: 1,
    usage: TEXTURE_USAGE.COPY_SRC,
    mipLevelCount: 2,
    width: 4,
    height: 4,
    depthOrArrayLayers: 1,
  };
  const dstRg32 = {
    dimension: '2d',
    format: 'rg32uint',
    sampleCount: 1,
    usage: TEXTURE_USAGE.COPY_DST,
    mipLevelCount: 2,
    width: 2,
    height: 2,
    depthOrArrayLayers: 1,
  };
  const plannedSmallMip = planTextureCopyTranscode(dstRg32, srcBc1, {
    dstId: 4,
    srcId: 3,
    dstMip: 1,
    srcMip: 1,
    dstX: 0,
    dstY: 0,
    dstZ: 0,
    srcX: 0,
    srcY: 0,
    srcZ: 0,
    width: 4,
    height: 4,
    depthOrArrayLayers: 1,
    reserved: 1,
  });
  assert.equal(plannedSmallMip.status, 'valid');
  assert.equal(plannedSmallMip.plan.dstWidth, 1);
  assert.equal(plannedSmallMip.plan.dstHeight, 1);
  assert.equal(plannedSmallMip.plan.bytesPerRow, 256);
  assert.equal(plannedSmallMip.plan.requiredBytes, 256);

  // Error cases
  // 1) Mismatched bytesPerBlock (rg32uint 8B -> bc3 16B)
  assert.equal(
    planTextureCopyTranscode(dstBc3, dstRg32, {
      dstId: 2,
      srcId: 4,
      dstMip: 0,
      srcMip: 0,
      dstX: 0,
      dstY: 0,
      dstZ: 0,
      srcX: 0,
      srcY: 0,
      srcZ: 0,
      width: 2,
      height: 2,
      depthOrArrayLayers: 1,
      reserved: 1,
    }).status,
    'invalid'
  );
  // 2) Both compressed (bc3 -> bc7)
  assert.equal(
    planTextureCopyTranscode(
      { ...dstBc3, format: 'bc7-rgba-unorm' },
      { ...dstBc3, usage: TEXTURE_USAGE.COPY_SRC },
      {
        dstId: 2,
        srcId: 1,
        dstMip: 0,
        srcMip: 0,
        dstX: 0,
        dstY: 0,
        dstZ: 0,
        srcX: 0,
        srcY: 0,
        srcZ: 0,
        width: 4,
        height: 4,
        depthOrArrayLayers: 1,
        reserved: 1,
      }
    ).status,
    'invalid'
  );
  // 3) Unaligned destination origin on compressed target (dstX = 2 not multiple of 4)
  assert.equal(
    planTextureCopyTranscode(dstBc3, srcU16, {
      dstId: 2,
      srcId: 1,
      dstMip: 0,
      srcMip: 0,
      dstX: 2,
      dstY: 0,
      dstZ: 0,
      srcX: 0,
      srcY: 0,
      srcZ: 0,
      width: 1,
      height: 1,
      depthOrArrayLayers: 1,
      reserved: 1,
    }).status,
    'invalid'
  );
  // 4) 3D texture rejected
  assert.equal(
    planTextureCopyTranscode({ ...dstBc3, dimension: '3d' }, { ...srcU16, dimension: '3d' }, {
      dstId: 2,
      srcId: 1,
      dstMip: 0,
      srcMip: 0,
      dstX: 0,
      dstY: 0,
      dstZ: 0,
      srcX: 0,
      srcY: 0,
      srcZ: 0,
      width: 1,
      height: 1,
      depthOrArrayLayers: 1,
      reserved: 1,
    }).status,
    'invalid'
  );
  // 5) Depth/stencil rejected
  assert.equal(
    planTextureCopyTranscode({ ...dstBc3, format: 'depth32float' }, srcU16, {
      dstId: 2,
      srcId: 1,
      dstMip: 0,
      srcMip: 0,
      dstX: 0,
      dstY: 0,
      dstZ: 0,
      srcX: 0,
      srcY: 0,
      srcZ: 0,
      width: 1,
      height: 1,
      depthOrArrayLayers: 1,
      reserved: 1,
    }).status,
    'invalid'
  );
  // 6) Exceeds device maxBufferSize
  assert.equal(
    planTextureCopyTranscode(
      dstBc3,
      srcU16,
      {
        dstId: 2,
        srcId: 1,
        dstMip: 0,
        srcMip: 0,
        dstX: 0,
        dstY: 0,
        dstZ: 0,
        srcX: 0,
        srcY: 0,
        srcZ: 0,
        width: 16,
        height: 8,
        depthOrArrayLayers: 2,
        reserved: 1,
      },
      { maxBufferSize: 1024 }
    ).status,
    'invalid'
  );
  // 7) Empty noop
  assert.equal(
    planTextureCopyTranscode(dstBc3, srcU16, {
      dstId: 2,
      srcId: 1,
      dstMip: 0,
      srcMip: 0,
      dstX: 0,
      dstY: 0,
      dstZ: 0,
      srcX: 0,
      srcY: 0,
      srcZ: 0,
      width: 0,
      height: 4,
      depthOrArrayLayers: 1,
      reserved: 1,
    }).status,
    'noop'
  );
});

// =============================================================================
// 3. Bounded Scratch Buffer Pool (LRU, zero-alloc reuse, ephemeral, device reset)
// =============================================================================

test('TextureCopyTranscodeScratchPool reuses buffers, enforces LRU byte/entry caps, and resets on device change', () => {
  const evicted = [];
  const createDevice = (tag) => {
    let nextId = 1;
    const buffers = [];
    return {
      tag,
      buffers,
      createBuffer(desc) {
        const b = {
          tag,
          id: nextId++,
          size: desc.size,
          usage: desc.usage,
          destroyed: false,
          destroy() {
            b.destroyed = true;
          },
        };
        buffers.push(b);
        return b;
      },
    };
  };

  const devA = createDevice('A');
  const pool = new TextureCopyTranscodeScratchPool({
    maxEntries: 2,
    maxTotalBytes: 16384,
    minBufferBytes: 4096,
    onEvict: (buf, size) => evicted.push({ buf, size }),
  });

  // First acquire: miss -> allocates 4096 B
  const r1 = pool.acquire(devA, 512);
  assert.equal(r1.pooled, true);
  assert.equal(r1.size, 4096);
  assert.equal(r1.buffer.usage, TRANSCODE_BUFFER_USAGE);
  const buf4k = r1.buffer;

  // Second acquire (smaller/equal): hit -> zero new createBuffer calls!
  const r2 = pool.acquire(devA, 2048);
  assert.strictEqual(r2.buffer, buf4k);
  assert.equal(devA.buffers.length, 1);
  assert.equal(pool.getStats().hits, 1);

  // Larger acquire (8192 B): miss -> allocates 8192 B (total 12288 <= 16384)
  const r3 = pool.acquire(devA, 6000);
  assert.equal(r3.pooled, true);
  assert.equal(r3.size, 8192);
  const buf8k = r3.buffer;
  assert.equal(pool.getStats().entries, 2);
  assert.equal(pool.getStats().totalBytes, 12288);

  // Larger acquire (16384 B): evicts both LRU buffers via onEvict without synchronous destroy!
  const r4 = pool.acquire(devA, 12000);
  assert.equal(r4.pooled, true);
  assert.equal(r4.size, 16384);
  assert.equal(evicted.length, 2);
  assert.strictEqual(evicted[0].buf, buf4k);
  assert.strictEqual(evicted[1].buf, buf8k);
  assert.equal(buf4k.destroyed, false, 'onEvict defers destruction until caller retires after submit');
  assert.equal(pool.getStats().entries, 1);
  assert.equal(pool.getStats().totalBytes, 16384);

  // Oversized single copy (> maxTotalBytes = 16384) -> ephemeral (not pooled, leaves pool intact)
  const r5 = pool.acquire(devA, 32768);
  assert.equal(r5.pooled, false);
  assert.equal(r5.size, 32768);
  assert.equal(pool.getStats().ephemeralAllocations, 1);
  assert.equal(pool.getStats().entries, 1);

  // Device swap automatically destroys and resets old device's pooled buffers
  const devB = createDevice('B');
  const r6 = pool.acquire(devB, 1024);
  assert.equal(r6.buffer.tag, 'B');
  assert.equal(devA.buffers[2].destroyed, true, 'old device pooled buffer destroyed on device swap');
  assert.equal(pool.getStats().resets, 1);

  pool.destroy();
  assert.equal(devB.buffers[0].destroyed, true);
  assert.equal(pool.getStats().entries, 0);
  assert.equal(pool.getStats().totalBytes, 0);
});

// =============================================================================
// 4. End-to-End WgpuCommandProcessor Byte-Exact Transcode & Lifecycle Verification
// =============================================================================

test('WgpuCommandProcessor executes kCopyTextureTranscode (rgba32uint -> bc3-rgba-unorm and rg32uint -> bc1-rgba-unorm) byte-for-byte with pooled scratch reuse', () => {
  const mock = createByteExactMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, { enableShaderFallback: false });
  installRenderStatePackets(proc);
  installTexturePackets(proc);

  // Create textures via ABI v2 CreateTexture2:
  // 10: rgba32uint 8x4 (8x4 texels of 16B = 32x16 BC3 blocks)
  // 11: bc3-rgba-unorm 32x16
  // 20: rg32uint 3x2 (non-256-aligned row = 24B -> padded to 256B/row, 2 layers!)
  // 21: bc1-rgba-unorm 12x8 (2 layers)
  const setupStream = new StreamBuilder()
    .createTexture2({ id: 10, width: 8, height: 4, format: 'rgba32uint' })
    .createTexture2({ id: 11, width: 32, height: 16, format: 'bc3-rgba-unorm' })
    .createTexture2({ id: 20, width: 3, height: 2, depthOrLayers: 2, format: 'rg32uint' })
    .createTexture2({ id: 21, width: 12, height: 8, depthOrLayers: 2, format: 'bc1-rgba-unorm' })
    .finish();
  proc.executeCommandBuffer(setupStream);
  assert.equal(proc.getValidationErrors().length, 0);

  // Fill source textures with deterministic non-zero byte patterns.
  const tex10 = proc.textures.get(10);
  const tex11 = proc.textures.get(11);
  for (let i = 0; i < tex10.mipPlanes[0].bytes.length; i += 1) {
    tex10.mipPlanes[0].bytes[i] = (i * 37 + 13) & 0xff;
  }
  const tex20 = proc.textures.get(20);
  const tex21 = proc.textures.get(21);
  for (let i = 0; i < tex20.mipPlanes[0].bytes.length; i += 1) {
    tex20.mipPlanes[0].bytes[i] = (i * 53 + 7) & 0xff;
  }

  // Execute immediate CopyTexture transcodes (no prior pass commands).
  const copyStream = new StreamBuilder()
    .copyTexture({ dstId: 11, srcId: 10, width: 8, height: 4, depthOrLayers: 1, reserved: 1 })
    .copyTexture({ dstId: 21, srcId: 20, width: 3, height: 2, depthOrLayers: 2, reserved: 1 })
    .finish();
  proc.executeCommandBuffer(copyStream);

  assert.equal(proc.getValidationErrors().length, 0);
  assert.deepEqual(tex11.mipPlanes[0].bytes, tex10.mipPlanes[0].bytes, 'rgba32uint -> bc3 must be 100% byte-for-byte identical');
  assert.deepEqual(tex21.mipPlanes[0].bytes, tex20.mipPlanes[0].bytes, 'rg32uint -> bc1 (2 layers, padded row) must be 100% byte-for-byte identical');

  // Both copies fit in the single 4 KiB pooled scratch buffer (zero extra allocations on 2nd copy!).
  assert.equal(mock.createdBuffers.length, 1, 'second transcode copy must reuse pooled scratch buffer');
  const stats = proc.getStats().copyTextureStats;
  assert.equal(stats.copied, 2);
  assert.equal(stats.transcoded, 2);
  assert.equal(stats.invalid, 0);

  // Device-loss reset cleanly destroys and invalidates the transcode scratch pool.
  const pooledBuf = mock.createdBuffers[0];
  assert.equal(pooledBuf.destroyed, false);
  proc._resetDeviceResources();
  assert.equal(pooledBuf.destroyed, true, 'device-loss reset must destroy pooled transcode scratch buffers');
  assert.equal(proc._transcodeScratchPool.getStats().entries, 0);

  proc.destroy();
});

test('WgpuCommandProcessor queues kCopyTextureTranscode after compute pass, survives coalesced Present, and defers ephemeral buffer destroy until after queue.submit', async () => {
  const mock = createByteExactMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, { enableShaderFallback: false });
  installRenderStatePackets(proc);
  installTexturePackets(proc);

  // Inject a tiny 2 KiB pool cap so a 4 KiB transcode copy allocates an ephemeral buffer!
  proc._transcodeScratchPool = new TextureCopyTranscodeScratchPool({
    maxEntries: 1,
    maxTotalBytes: 2048,
    minBufferBytes: 256,
  });

  // 30: bc3-rgba-unorm 16x64 (4 cols x 16 rows -> bytesPerRow = 256, total = 4096 B > 2048 B -> ephemeral!)
  // 31: rgba32uint 4x16
  const initStream = new StreamBuilder()
    .createTexture2({ id: 30, width: 16, height: 64, format: 'bc3-rgba-unorm' })
    .createTexture2({ id: 31, width: 4, height: 16, format: 'rgba32uint' })
    .createShaderModule(50, SHADER_STAGE.COMPUTE, '@compute @workgroup_size(1) fn cs_main() {}')
    .createComputePipeline(51, 50)
    .finish();
  proc.executeCommandBuffer(initStream);

  const tex30 = proc.textures.get(30);
  const tex31 = proc.textures.get(31);
  for (let i = 0; i < tex30.mipPlanes[0].bytes.length; i += 1) {
    tex30.mipPlanes[0].bytes[i] = (i * 19 + 5) & 0xff;
  }

  // Frame 1 (coalesced) has compute pass -> CopyTexture transcode -> Present; Frame 2 has Present.
  const frameStream = new StreamBuilder()
    .beginFrame()
    .setComputePipeline(51)
    .dispatchCompute(1, 1, 1)
    .copyTexture({ dstId: 31, srcId: 30, width: 16, height: 64, depthOrLayers: 1, reserved: 1 })
    .present()
    .beginFrame()
    .present()
    .finish();
  proc.executeCommandBuffer(frameStream);

  assert.equal(proc.getValidationErrors().length, 0);
  assert.deepEqual(tex31.mipPlanes[0].bytes, tex30.mipPlanes[0].bytes, 'bc3 -> rgba32uint reverse transcode must be byte-exact');
  assert.equal(mock.createdBuffers.length, 1);

  const ephemeralBuf = mock.createdBuffers[0];
  // Not destroyed before onSubmittedWorkDone completes!
  assert.equal(ephemeralBuf.destroyed, false, 'ephemeral scratch buffer must stay alive until GPU work completes');
  mock.flushWorkDone();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(ephemeralBuf.destroyed, true, 'ephemeral scratch buffer must be destroyed after onSubmittedWorkDone');

  proc.destroy();
});

// =============================================================================
// 5. Classic Web Worker VM (importScripts) Dual Compatibility & Idempotency
// =============================================================================

test('texture_copy_transcode.js loads via classic Web Worker importScripts with zero lexical leaks and wires into wgpu_worker.js', () => {
  const src = readFileSync(path.join(WORKERS_DIR, 'texture_copy_transcode.js'), 'utf8');
  assert.ok(!/^\s*import\s+/m.test(src), 'must not use ES module import syntax');
  assert.ok(!/^\s*export\s+/m.test(src), 'must not use ES module export syntax');

  const imported = [];
  const makeSandbox = () => ({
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
    BigUint64Array,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    TextEncoder,
    TextDecoder,
    URL,
    performance,
    setTimeout,
    clearTimeout,
  });
  const ctx = vm.createContext(makeSandbox());
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };

  // Double importScripts of texture_copy_transcode.js must be idempotent without SyntaxError.
  ctx.importScripts('./texture_copy_transcode.js');
  ctx.importScripts('./texture_copy_transcode.js');
  assert.equal(typeof ctx.PlayGta6TextureCopyTranscode?.planTextureCopyTranscode, 'function');
  assert.equal(typeof ctx.PlayGta6TextureCopyTranscode?.TextureCopyTranscodeScratchPool, 'function');
  assert.equal(ctx.PlayGta6TextureCopyTranscode.COPY_TEXTURE_FLAG_TRANSCODE, 1);

  // Zero top-level lexical declarations leaked into WorkerGlobalScope.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const COPY_TEXTURE_FLAG_TRANSCODE = 99;
      const TEXTURE_COPY_FORMAT_METRICS = {};
      class TextureCopyTranscodeScratchPool {}
      `,
      ctx
    );
  });

  // Load wgpu_worker.js in a fresh classic-Worker VM (no require/module) and confirm sibling importScripts wiring.
  const imported2 = [];
  const ctx2 = vm.createContext(makeSandbox());
  ctx2.self = ctx2;
  ctx2.globalThis = ctx2;
  ctx2.importScripts = (...urls) => {
    for (const rel of urls) {
      imported2.push(rel);
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(readFileSync(fullPath, 'utf8'), ctx2, { filename: fullPath });
    }
  };
  ctx2.importScripts('./wgpu_worker.js');
  assert.ok(
    imported2.includes('./texture_copy_transcode.js'),
    `wgpu_worker.js must import ./texture_copy_transcode.js; imported: ${JSON.stringify(imported2)}`
  );
  assert.strictEqual(
    ctx2.PlayGta6Wgpu.TextureCopyTranscodeScratchPool,
    ctx2.PlayGta6TextureCopyTranscode.TextureCopyTranscodeScratchPool
  );
  assert.strictEqual(
    ctx2.PlayGta6Wgpu.planTextureCopyTranscode,
    ctx2.PlayGta6TextureCopyTranscode.planTextureCopyTranscode
  );
});
