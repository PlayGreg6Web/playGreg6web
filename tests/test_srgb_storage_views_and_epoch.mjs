// Dedicated unit & integration tests for:
//   1. Wave 3 / R5 Bug 2: Preserving *-srgb viewFormats & creating sRGB RTV/SRV views
//      with `usage = texUsage & ~STORAGE_BINDING` on STORAGE_BINDING textures, while
//      keeping UAV storage views linear and falling back cleanly on rejecting devices.
//   2. #3161 O(1) resource mutation epoch activation (`_resourceMutationEpochTracked`)
//      across every buffer, texture, sampler, overwrite, and destroy path in
//      wgpu_resource_ops.js & wgpu_resource_texture_ops.js.
//   3. Dual classic Web Worker VM (importScripts) + Node CommonJS compatibility.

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

const policyMod = require('../web/workers/srgb_storage_view_policy.js');
const resourceOpsMod = require('../web/workers/wgpu_resource_ops.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const rsMod = require('../web/workers/render_state_packets.js');

const { V2_OPCODES, TEXTURE_FORMAT_NAMES } = rsMod;

const USAGE_COPY_SRC = 0x0001;
const USAGE_COPY_DST = 0x0002;
const USAGE_TEXTURE_BINDING = 0x0004;
const USAGE_STORAGE_BINDING = 0x0008;
const USAGE_RENDER_ATTACHMENT = 0x0010;
const USAGE_ALL =
  USAGE_COPY_SRC |
  USAGE_COPY_DST |
  USAGE_TEXTURE_BINDING |
  USAGE_STORAGE_BINDING |
  USAGE_RENDER_ATTACHMENT;

function formatCodeOf(name) {
  const idx = TEXTURE_FORMAT_NAMES.indexOf(name);
  assert.ok(idx > 0, `unknown format ${name}`);
  return idx;
}

function packet(opcode, payloadBytes) {
  const payload =
    payloadBytes instanceof Uint8Array
      ? payloadBytes
      : new Uint8Array(payloadBytes.buffer, payloadBytes.byteOffset, payloadBytes.byteLength);
  const out = new Uint8Array(8 + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, opcode, true);
  dv.setUint16(2, 0, true);
  dv.setUint32(4, payload.byteLength, true);
  out.set(payload, 8);
  return out;
}

function concat(...chunks) {
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

function u32Packet(opcode, values) {
  const buf = new Uint8Array(values.length * 4);
  const dv = new DataView(buf.buffer);
  values.forEach((v, i) => dv.setUint32(i * 4, v >>> 0, true));
  return packet(opcode, buf);
}

function createBufferPacket(id, usage, size) {
  const buf = new Uint8Array(16);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, usage, true);
  dv.setBigUint64(8, BigInt(size), true);
  return packet(OPCODES.CREATE_BUFFER, buf);
}

function createTexture1Packet({
  id,
  width = 64,
  height = 64,
  depth = 1,
  mips = 1,
  format = 0,
  usage = USAGE_COPY_DST | USAGE_TEXTURE_BINDING,
  dimension = 1,
}) {
  const buf = new Uint8Array(32);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, width, true);
  dv.setUint32(8, height, true);
  dv.setUint32(12, depth, true);
  dv.setUint32(16, mips, true);
  dv.setUint32(20, format, true);
  dv.setUint32(24, usage, true);
  dv.setUint32(28, dimension, true);
  return packet(OPCODES.CREATE_TEXTURE, buf);
}

function createTexture2Packet({
  id,
  width = 256,
  height = 256,
  layers = 1,
  mips = 1,
  samples = 1,
  usage = USAGE_ALL,
  dim = 1,
  format = formatCodeOf('rgba8unorm'),
  viewFormats = [],
}) {
  const buf = new Uint8Array(40);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, width, true);
  dv.setUint32(8, height, true);
  dv.setUint32(12, layers, true);
  dv.setUint32(16, mips, true);
  dv.setUint32(20, samples, true);
  dv.setUint32(24, usage, true);
  dv.setUint8(28, dim);
  dv.setUint8(29, format);
  dv.setUint8(30, viewFormats.length);
  for (let i = 0; i < viewFormats.length; i += 1) {
    dv.setUint8(32 + i, viewFormats[i]);
  }
  return packet(V2_OPCODES.CREATE_TEXTURE2, buf);
}

function createSampler1Packet(id) {
  const buf = new Uint8Array(32);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, 0, true);
  dv.setUint32(8, 0, true);
  dv.setUint32(12, 0, true);
  dv.setUint32(16, 1, true);
  dv.setUint32(20, 1, true);
  dv.setUint32(24, 1, true);
  dv.setUint32(28, 1, true);
  return packet(OPCODES.CREATE_SAMPLER, buf);
}

function createSampler2Packet(id) {
  const buf = new Uint8Array(24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint8(7, 1);
  dv.setUint8(8, 1);
  dv.setUint8(9, 1);
  dv.setUint16(12, 1, true);
  dv.setFloat32(20, 32, true);
  return packet(V2_OPCODES.CREATE_SAMPLER2, buf);
}

function bindGroupLayoutPacket(id, entries) {
  const buf = new Uint8Array(24 + entries.length * 24);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, entries.length, true);
  dv.setUint32(8, 0, true);
  dv.setBigUint64(16, 0n, true);
  entries.forEach((e, i) => {
    const o = 24 + i * 24;
    dv.setUint32(o, e.binding, true);
    dv.setUint32(o + 4, e.visibility ?? 0x7, true);
    dv.setUint8(o + 8, e.type);
    dv.setUint8(o + 9, e.subtype || 0);
    dv.setUint8(o + 10, e.dimension || 0);
    dv.setUint8(o + 11, e.flags || 0);
    dv.setUint8(o + 12, e.storageFormat || 0);
    dv.setUint16(o + 14, e.bindingArraySize || 0, true);
    dv.setBigUint64(o + 16, BigInt(e.minBindingSize || 0), true);
  });
  return packet(V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, buf);
}

function bindGroup2Packet(id, layoutId, entries) {
  const buf = new Uint8Array(16 + entries.length * 48);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, id, true);
  dv.setUint32(4, layoutId, true);
  dv.setUint32(8, entries.length, true);
  dv.setUint32(12, 0, true);
  entries.forEach((e, i) => {
    const o = 16 + i * 48;
    dv.setUint32(o, e.binding, true);
    dv.setUint32(o + 4, e.type, true);
    dv.setUint32(o + 8, e.id || 0, true);
    dv.setBigUint64(o + 16, BigInt(e.offset || 0), true);
    dv.setBigUint64(o + 24, BigInt(e.size || 0), true);
  });
  return packet(V2_OPCODES.CREATE_BIND_GROUP2, buf);
}

function setBindGroup2Packet(index, id) {
  const buf = new Uint8Array(16);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, index, true);
  dv.setUint32(4, id, true);
  dv.setUint32(8, 0, true);
  return packet(V2_OPCODES.SET_BIND_GROUP2, buf);
}

/**
 * Standard WebGPU spec mock device supporting GPUTextureViewDescriptor.usage:
 * - Allows `*-srgb` in `viewFormats` on linear `STORAGE_BINDING` textures.
 * - Rejects `createView` with `*-srgb` format if the effective view usage
 *   (`viewDesc.usage || texDesc.usage`) includes `STORAGE_BINDING`.
 * - Rejects `createView` if `viewDesc.format !== texDesc.format` and is not in `texDesc.viewFormats`.
 * - Optionally simulates older/rejecting devices via `rejectSrgbStorageCreateTexture`,
 *   `rejectSrgbStorageCreateView`, or `asyncValidationError`.
 */
function createSpecWebGpuMock({
  rejectSrgbStorageCreateTexture = false,
  rejectSrgbStorageCreateView = false,
  asyncValidationError = false,
} = {}) {
  let nextHandle = 1;
  const createdTextures = [];
  const createdViews = [];
  const createdBindGroups = [];
  const validationErrors = [];
  const errorScopeStack = [];

  const device = {
    features: new Set(['bgra8unorm-storage']),
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
    },
    pushErrorScope(filter) {
      errorScopeStack.push({ filter, error: null });
    },
    popErrorScope() {
      const top = errorScopeStack.pop();
      return Promise.resolve(top ? top.error : null);
    },
    createBuffer(desc) {
      const b = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          b.destroyed = true;
        },
      };
      return b;
    },
    createTexture(desc) {
      const hasStorage = (desc.usage & USAGE_STORAGE_BINDING) !== 0;
      if (hasStorage && typeof desc.format === 'string' && desc.format.endsWith('-srgb')) {
        const msg = `createTexture: STORAGE_BINDING invalid on sRGB base format ${desc.format}`;
        validationErrors.push(msg);
        throw new Error(msg);
      }
      if (
        hasStorage &&
        Array.isArray(desc.viewFormats) &&
        desc.viewFormats.some((vf) => typeof vf === 'string' && vf.endsWith('-srgb'))
      ) {
        if (rejectSrgbStorageCreateTexture) {
          const msg = 'createTexture: mock rejects STORAGE_BINDING + *-srgb viewFormats';
          validationErrors.push(msg);
          throw new Error(msg);
        }
        if (asyncValidationError && errorScopeStack.length > 0) {
          errorScopeStack[errorScopeStack.length - 1].error = {
            message: 'async GPUValidationError: STORAGE_BINDING + *-srgb viewFormats unsupported',
          };
        }
      }
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc: {
          ...desc,
          size: desc.size ? { ...desc.size } : undefined,
          viewFormats: Array.isArray(desc.viewFormats) ? desc.viewFormats.slice() : undefined,
        },
        width: desc.size?.width ?? 1,
        height: desc.size?.height ?? 1,
        depthOrArrayLayers: desc.size?.depthOrArrayLayers ?? 1,
        mipLevelCount: desc.mipLevelCount ?? 1,
        sampleCount: desc.sampleCount ?? 1,
        dimension: desc.dimension ?? '2d',
        format: desc.format,
        usage: desc.usage,
        viewFormats: Array.isArray(desc.viewFormats) ? desc.viewFormats.slice() : undefined,
        destroyed: false,
        destroy() {
          tex.destroyed = true;
        },
        createView(viewDesc) {
          const reqFmt = viewDesc && viewDesc.format ? viewDesc.format : desc.format;
          const reqUsage =
            viewDesc && typeof viewDesc.usage === 'number' && viewDesc.usage !== 0
              ? viewDesc.usage >>> 0
              : desc.usage >>> 0;
          if (reqFmt !== desc.format) {
            const allowed = Array.isArray(desc.viewFormats) ? desc.viewFormats : [];
            if (!allowed.includes(reqFmt)) {
              const msg = `createView: format ${reqFmt} not listed in viewFormats`;
              validationErrors.push(msg);
              throw new Error(msg);
            }
          }
          if (typeof reqFmt === 'string' && reqFmt.endsWith('-srgb')) {
            if (rejectSrgbStorageCreateView && hasStorage) {
              const msg = `createView: mock rejects *-srgb view on STORAGE_BINDING texture`;
              validationErrors.push(msg);
              throw new Error(msg);
            }
            if ((reqUsage & USAGE_STORAGE_BINDING) !== 0) {
              const msg = `createView: effective usage 0x${reqUsage.toString(16)} includes STORAGE_BINDING for ${reqFmt}`;
              validationErrors.push(msg);
              throw new Error(msg);
            }
          }
          if ((reqUsage & ~desc.usage) !== 0) {
            const msg = `createView: view usage 0x${reqUsage.toString(16)} is not a subset of texture usage 0x${desc.usage.toString(16)}`;
            validationErrors.push(msg);
            throw new Error(msg);
          }
          const v = {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            texture: tex,
            format: reqFmt,
            usage: reqUsage,
            rawDescRef: viewDesc ?? null,
            desc: viewDesc ? { ...viewDesc } : null,
            destroyed: false,
          };
          createdViews.push(v);
          return v;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc, destroyed: false };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc, destroyed: false };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc, destroyed: false };
    },
    createBindGroup(desc) {
      const bg = {
        kind: 'GPUBindGroup',
        handle: nextHandle++,
        layout: desc.layout,
        entries: desc.entries.slice(),
        destroyed: false,
      };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
        },
        beginComputePass() {
          return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };

  const ctx = {
    canvas: { width: 1280, height: 720 },
    getCurrentTexture() {
      return {
        kind: 'swapchainTexture',
        width: 1280,
        height: 720,
        format: 'rgba8unorm',
        createView: () => ({ kind: 'swapchainView', handle: nextHandle++ }),
      };
    },
  };

  return { device, ctx, createdTextures, createdViews, createdBindGroups, validationErrors };
}

// =============================================================================
// 1. Wave 3 / R5 Bug 2 — Preserve *-srgb viewFormats & sRGB RTV/SRV views on STORAGE_BINDING textures
// =============================================================================

test('R5 Bug 2: rgba8unorm & bgra8unorm STORAGE_BINDING textures keep *-srgb viewFormats, create sRGB RTV/SRV views without STORAGE_BINDING, and keep UAV views linear', () => {
  const gpu = createSpecWebGpuMock();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { enableResourceReplay: false });

  // 1) Normalize preserves viewFormats on standard WebGPU device with zero-alloc fast path when COPY_SRC is set.
  const cleanStorageDesc = {
    size: { width: 1024, height: 1024, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'rgba8unorm',
    usage: USAGE_ALL,
    viewFormats: ['rgba8unorm-srgb'],
  };
  const norm = processor._normalizeTextureDescriptor(cleanStorageDesc);
  assert.strictEqual(norm, cleanStorageDesc, 'clean STORAGE_BINDING + *-srgb descriptor must return original object with zero allocation');
  assert.deepEqual(norm.viewFormats, ['rgba8unorm-srgb']);
  assert.equal(policyMod.getCachedDeviceSrgbStorageViewSupport(gpu.device), true);

  // 2) CreateTexture2 (direct wgpu_resource_texture_ops path) preserves viewFormats for both rgba8unorm and bgra8unorm.
  processor.executeCommandBuffer(
    concat(
      createTexture2Packet({
        id: 100,
        width: 1920,
        height: 1080,
        usage: USAGE_ALL,
        format: formatCodeOf('rgba8unorm'),
        viewFormats: [formatCodeOf('rgba8unorm-srgb')],
      }),
      createTexture2Packet({
        id: 101,
        width: 1280,
        height: 720,
        usage: USAGE_TEXTURE_BINDING | USAGE_STORAGE_BINDING | USAGE_RENDER_ATTACHMENT,
        format: formatCodeOf('bgra8unorm'),
        viewFormats: [formatCodeOf('bgra8unorm-srgb')],
      })
    )
  );

  assert.deepEqual(gpu.validationErrors, []);

  const texRgba = processor.textures.get(100);
  assert.equal(texRgba.format, 'rgba8unorm');
  assert.equal(texRgba.usage, USAGE_ALL);
  assert.deepEqual(texRgba.viewFormats, ['rgba8unorm-srgb']);
  assert.deepEqual(processor._textureMeta.get(100).viewFormats, ['rgba8unorm-srgb']);

  const texBgra = processor.textures.get(101);
  assert.equal(texBgra.format, 'bgra8unorm');
  assert.equal(
    texBgra.usage,
    USAGE_COPY_SRC | USAGE_TEXTURE_BINDING | USAGE_STORAGE_BINDING | USAGE_RENDER_ATTACHMENT
  );
  assert.deepEqual(texBgra.viewFormats, ['bgra8unorm-srgb']);

  // 3) sRGB RTV/SRV view (usage omitted) -> keeps rgba8unorm-srgb AND passes usage = texUsage & ~STORAGE_BINDING!
  const srgbRtvView = processor._createSafeTextureView(
    texRgba,
    { format: 'rgba8unorm-srgb', dimension: '2d' },
    100
  );
  assert.equal(srgbRtvView.format, 'rgba8unorm-srgb');
  assert.equal(srgbRtvView.usage, USAGE_ALL & ~USAGE_STORAGE_BINDING);
  assert.equal(srgbRtvView.usage & USAGE_STORAGE_BINDING, 0);

  // 4) sRGB SRV view with explicit non-storage usage -> preserves exact descriptor zero-alloc!
  const explicitSrvDesc = {
    format: 'rgba8unorm-srgb',
    dimension: '2d',
    usage: USAGE_TEXTURE_BINDING,
  };
  const srgbSrvView = processor._createSafeTextureView(texRgba, explicitSrvDesc, 100);
  assert.equal(srgbSrvView.format, 'rgba8unorm-srgb');
  assert.equal(srgbSrvView.usage, USAGE_TEXTURE_BINDING);
  assert.strictEqual(srgbSrvView.rawDescRef, explicitSrvDesc);

  // 5) bgra8unorm-srgb view on bgra8unorm STORAGE_BINDING texture -> keeps bgra8unorm-srgb with non-storage usage!
  const bgraSrgbView = processor._createSafeTextureView(
    texBgra,
    { format: 'bgra8unorm-srgb', dimension: '2d' },
    101
  );
  assert.equal(bgraSrgbView.format, 'bgra8unorm-srgb');
  assert.equal(bgraSrgbView.usage, texBgra.usage & ~USAGE_STORAGE_BINDING);
  assert.equal(bgraSrgbView.usage & USAGE_STORAGE_BINDING, 0);

  // 6) UAV storage view on the SAME rgba8unorm texture keeps linear format + STORAGE_BINDING intact!
  const uavView = processor._createSafeTextureView(
    texRgba,
    {
      format: 'rgba8unorm',
      dimension: '2d',
      baseMipLevel: 0,
      mipLevelCount: 1,
      usage: USAGE_STORAGE_BINDING,
    },
    100
  );
  assert.equal(uavView.format, 'rgba8unorm');
  assert.equal(uavView.usage, USAGE_STORAGE_BINDING);

  // 7) UAV view mistakenly asking for rgba8unorm-srgb + STORAGE_BINDING -> linearizes format while keeping STORAGE_BINDING!
  const coercedUavView = processor._createSafeTextureView(
    texRgba,
    {
      format: 'rgba8unorm-srgb',
      dimension: '2d',
      baseMipLevel: 0,
      mipLevelCount: 1,
      usage: USAGE_STORAGE_BINDING,
    },
    100
  );
  assert.equal(coercedUavView.format, 'rgba8unorm');
  assert.equal(coercedUavView.usage, USAGE_STORAGE_BINDING);

  // 8) Cache isolation: sRGB view and linear UAV view are distinct and both hit cache on repeat calls!
  assert.notStrictEqual(srgbRtvView, uavView);
  const hitsBefore = processor._textureViewCacheHits;
  assert.strictEqual(
    processor._createSafeTextureView(texRgba, { format: 'rgba8unorm-srgb', dimension: '2d' }, 100),
    srgbRtvView
  );
  assert.strictEqual(
    processor._createSafeTextureView(
      texRgba,
      { format: 'rgba8unorm', dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, usage: USAGE_STORAGE_BINDING },
      100
    ),
    uavView
  );
  assert.equal(processor._textureViewCacheHits, hitsBefore + 2);
  assert.deepEqual(gpu.validationErrors, []);
});

test('R5 Bug 2 fallbacks: rejecting createTexture, rejecting createView, missing viewFormats, storage-only texture, and async validation error scope', async () => {
  // A) Device that rejects STORAGE_BINDING + *-srgb viewFormats in createTexture -> falls back cleanly!
  const legacyCreateGpu = createSpecWebGpuMock({ rejectSrgbStorageCreateTexture: true });
  const legacyProc = new WgpuCommandProcessor(legacyCreateGpu.device, legacyCreateGpu.ctx, {
    enableResourceReplay: false,
  });
  legacyProc.executeCommandBuffer(
    createTexture2Packet({
      id: 200,
      width: 64,
      height: 64,
      usage: USAGE_ALL,
      format: formatCodeOf('rgba8unorm'),
      viewFormats: [formatCodeOf('rgba8unorm-srgb')],
    })
  );
  const tex200 = legacyProc.textures.get(200);
  assert.equal(tex200.viewFormats, undefined, 'rejecting device must strip *-srgb viewFormats');
  assert.equal(policyMod.getCachedDeviceSrgbStorageViewSupport(legacyCreateGpu.device), false);
  const fbView200 = legacyProc._createSafeTextureView(
    tex200,
    { format: 'rgba8unorm-srgb', dimension: '2d' },
    200
  );
  assert.equal(fbView200.format, 'rgba8unorm', 'fallback view must linearize cleanly');

  // B) Device that accepts createTexture with viewFormats (forced via override) but throws on sRGB createView!
  const rejectViewGpu = createSpecWebGpuMock({ rejectSrgbStorageCreateView: true });
  rejectViewGpu.device._supportsSrgbStorageViewUsage = true;
  const rejectViewProc = new WgpuCommandProcessor(rejectViewGpu.device, rejectViewGpu.ctx, {
    enableResourceReplay: false,
  });
  rejectViewProc.executeCommandBuffer(
    createTexture2Packet({
      id: 201,
      width: 64,
      height: 64,
      usage: USAGE_ALL,
      format: formatCodeOf('rgba8unorm'),
      viewFormats: [formatCodeOf('rgba8unorm-srgb')],
    })
  );
  const tex201 = rejectViewProc.textures.get(201);
  assert.deepEqual(tex201.viewFormats, ['rgba8unorm-srgb']);
  const fbView201 = rejectViewProc._createSafeTextureView(
    tex201,
    { format: 'rgba8unorm-srgb', dimension: '2d' },
    201
  );
  assert.equal(fbView201.format, 'rgba8unorm', 'runtime createView throw must retry linear');
  assert.equal(
    policyMod.getCachedDeviceSrgbStorageViewSupport(rejectViewGpu.device),
    false,
    'runtime createView rejection must latch device unsupported'
  );
  // Subsequent call hits cached fallback view without throwing again!
  const errorsAfterFirst = rejectViewGpu.validationErrors.length;
  const fbView201Repeat = rejectViewProc._createSafeTextureView(
    tex201,
    { format: 'rgba8unorm-srgb', dimension: '2d' },
    201
  );
  assert.strictEqual(fbView201Repeat, fbView201);
  assert.equal(rejectViewGpu.validationErrors.length, errorsAfterFirst);

  // C) Texture with ONLY STORAGE_BINDING (no other usage bit) cannot create non-zero non-storage usage -> linear!
  const specGpu = createSpecWebGpuMock();
  const specProc = new WgpuCommandProcessor(specGpu.device, specGpu.ctx, { enableResourceReplay: false });
  const storageOnlyTex = specGpu.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: USAGE_STORAGE_BINDING,
    viewFormats: ['rgba8unorm-srgb'],
  });
  const storageOnlyView = specProc._createSafeTextureView(storageOnlyTex, {
    format: 'rgba8unorm-srgb',
    dimension: '2d',
  });
  assert.equal(storageOnlyView.format, 'rgba8unorm');

  // D) Linear STORAGE_BINDING texture WITHOUT rgba8unorm-srgb in viewFormats -> rewrites to linear!
  const noVfTex = specGpu.device.createTexture({
    size: { width: 16, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: USAGE_ALL,
  });
  const noVfView = specProc._createSafeTextureView(noVfTex, {
    format: 'rgba8unorm-srgb',
    dimension: '2d',
  });
  assert.equal(noVfView.format, 'rgba8unorm');
  assert.deepEqual(specGpu.validationErrors, []);

  // E) Async GPUValidationError via pushErrorScope/popErrorScope flips cached support to false!
  const asyncErrGpu = createSpecWebGpuMock({ asyncValidationError: true });
  assert.equal(policyMod.probeDeviceSrgbStorageViewSupport(asyncErrGpu.device), true);
  await Promise.resolve();
  assert.equal(
    policyMod.getCachedDeviceSrgbStorageViewSupport(asyncErrGpu.device),
    false,
    'async GPUValidationError in probe error scope must flip support to false'
  );

  // F) Base *-srgb format with STORAGE_BINDING still strips STORAGE_BINDING!
  const baseSrgbNorm = resourceOpsMod.normalizeTextureDescriptorStandalone({
    size: { width: 32, height: 32, depthOrArrayLayers: 1 },
    format: 'rgba8unorm-srgb',
    usage: USAGE_STORAGE_BINDING | USAGE_TEXTURE_BINDING,
    dimension: '2d',
  });
  assert.equal(baseSrgbNorm.descriptor.usage & USAGE_STORAGE_BINDING, 0);
});

// =============================================================================
// 2. #3161 O(1) Resource Mutation Epoch Activation Across All Resource Ops
// =============================================================================

test('#3161 epoch activation: buffer/texture/sampler create, overwrite, and destroy automatically enable tracking & bump epoch for O(1) SetBindGroup2', () => {
  const gpu = createSpecWebGpuMock();
  const processor = new WgpuCommandProcessor(gpu.device, gpu.ctx, { enableResourceReplay: false });
  const handler = rsMod.installRenderStatePackets(processor);

  // Do NOT manually set processor._resourceMutationEpochTracked! Resource ops must activate it automatically.
  assert.equal(processor._resourceMutationEpochTracked, undefined);

  // 1) CreateBuffer activates tracking and bumps epoch.
  processor.executeCommandBuffer(createBufferPacket(10, 0x0040 | 0x0008, 256));
  assert.equal(processor._resourceMutationEpochTracked, true);
  const eAfterBuf = processor._resourceMutationEpoch;
  assert.ok(eAfterBuf >= 1);

  // 2) Overwriting CreateBuffer bumps epoch again.
  processor.executeCommandBuffer(createBufferPacket(10, 0x0040 | 0x0008, 512));
  assert.ok(processor._resourceMutationEpoch > eAfterBuf, 'buffer overwrite must bump epoch');
  const eAfterBufOverwrite = processor._resourceMutationEpoch;

  // 3) CreateTexture (v1) bumps epoch.
  processor.executeCommandBuffer(createTexture1Packet({ id: 19, width: 16, height: 16 }));
  assert.ok(processor._resourceMutationEpoch > eAfterBufOverwrite, 'v1 CreateTexture must bump epoch');
  const eAfterTex1 = processor._resourceMutationEpoch;

  // 4) CreateTexture2 (v2 via RenderStatePackets + reconcileTrackedTextureAfterExternalCreate) bumps epoch.
  processor.executeCommandBuffer(
    createTexture2Packet({
      id: 20,
      width: 32,
      height: 32,
      usage: USAGE_TEXTURE_BINDING,
      format: formatCodeOf('rgba8unorm'),
    })
  );
  assert.ok(processor._resourceMutationEpoch > eAfterTex1, 'v2 CreateTexture2 must bump epoch');
  const eAfterTex2 = processor._resourceMutationEpoch;

  // 5) CreateSampler (v1 wrapped in wgpu_resource_ops) bumps epoch.
  processor.executeCommandBuffer(createSampler1Packet(30));
  assert.ok(processor._resourceMutationEpoch > eAfterTex2, 'v1 CreateSampler must bump epoch');
  const eAfterSmp1 = processor._resourceMutationEpoch;

  // 6) Overwriting CreateSampler (v1) bumps epoch.
  processor.executeCommandBuffer(createSampler1Packet(30));
  assert.ok(processor._resourceMutationEpoch > eAfterSmp1, 'v1 CreateSampler overwrite must bump epoch');
  const eAfterSmp1Overwrite = processor._resourceMutationEpoch;

  // 7) CreateSampler2 + BGL + BindGroup2 -> steady-state SetBindGroup2 is automatically O(1)!
  processor.executeCommandBuffer(
    concat(
      createSampler2Packet(31),
      bindGroupLayoutPacket(40, [
        { binding: 0, type: 0, subtype: 0, minBindingSize: 64 },
        { binding: 1, type: 2, subtype: 0, dimension: 2 },
        { binding: 2, type: 1, subtype: 0 },
      ]),
      bindGroup2Packet(50, 40, [
        { binding: 0, type: 0, id: 10, offset: 0, size: 256 },
        { binding: 1, type: 1, id: 20 },
        { binding: 2, type: 2, id: 30 },
      ])
    )
  );
  assert.equal(handler.stats.errors, 0, handler.lastError || '');
  assert.ok(processor._resourceMutationEpoch > eAfterSmp1Overwrite);

  let texGets = 0;
  let bufGets = 0;
  let smpGets = 0;
  const origTexGet = processor.textures.get.bind(processor.textures);
  const origBufGet = processor.buffers.get.bind(processor.buffers);
  const origSmpGet = processor.samplers.get.bind(processor.samplers);
  processor.textures.get = (k) => {
    texGets += 1;
    return origTexGet(k);
  };
  processor.buffers.get = (k) => {
    bufGets += 1;
    return origBufGet(k);
  };
  processor.samplers.get = (k) => {
    smpGets += 1;
    return origSmpGet(k);
  };

  for (let i = 0; i < 50; i += 1) {
    processor.executeCommandBuffer(setBindGroup2Packet(0, 50));
  }
  assert.equal(texGets, 0, 'O(1) epoch fast path must be active automatically without manual opt-in');
  assert.equal(bufGets, 0);
  assert.equal(smpGets, 0);

  // 8) Overwriting buffer 10 or sampler 30 via packet bumps epoch -> next SetBindGroup2 rebuilds stale BG!
  const bgCountBeforeBufReplace = gpu.createdBindGroups.length;
  processor.executeCommandBuffer(createBufferPacket(10, 0x0040 | 0x0008, 1024));
  processor.executeCommandBuffer(setBindGroup2Packet(0, 50));
  assert.ok(
    gpu.createdBindGroups.length > bgCountBeforeBufReplace,
    'overwriting buffer 10 must trigger stale bind-group rebuild'
  );

  const bgCountBeforeSmpReplace = gpu.createdBindGroups.length;
  processor.executeCommandBuffer(createSampler1Packet(30));
  processor.executeCommandBuffer(setBindGroup2Packet(0, 50));
  assert.ok(
    gpu.createdBindGroups.length > bgCountBeforeSmpReplace,
    'overwriting sampler 30 via v1 CreateSampler must trigger stale bind-group rebuild'
  );

  // 9) DestroyResource (buffer, texture, sampler, unknown) always bumps epoch!
  const eBeforeDestroy = processor._resourceMutationEpoch;
  processor.executeCommandBuffer(u32Packet(OPCODES.DESTROY_RESOURCE, [19]));
  assert.ok(processor._resourceMutationEpoch > eBeforeDestroy, 'DestroyResource(tex) must bump epoch');
  const eBeforeDestroyUnknown = processor._resourceMutationEpoch;
  processor.executeCommandBuffer(u32Packet(OPCODES.DESTROY_RESOURCE, [99999]));
  assert.ok(processor._resourceMutationEpoch > eBeforeDestroyUnknown, 'DestroyResource(other) must bump epoch');

  // 10) resetForDeviceLoss bumps epoch when tracked.
  const eBeforeLoss = processor._resourceMutationEpoch;
  processor._resourceOps.resetForDeviceLoss(processor);
  assert.ok(processor._resourceMutationEpoch > eBeforeLoss, 'resetForDeviceLoss must bump epoch');
});

test('#3161 WgpuResourceOps constructor with processor activates epoch tracking and respects explicit false opt-out', () => {
  const mockProc = {};
  resourceOpsMod.createWgpuResourceOps({ processor: mockProc });
  assert.equal(mockProc._resourceMutationEpochTracked, true);
  assert.equal(mockProc._resourceMutationEpoch, 1);

  const optedOutProc = { _resourceMutationEpochTracked: false };
  policyMod.bumpResourceMutationEpochTracked(optedOutProc);
  assert.equal(optedOutProc._resourceMutationEpochTracked, false);
});

// =============================================================================
// 3. Dual Classic Web Worker VM (importScripts) + Node CommonJS Compatibility & Line Budgets
// =============================================================================

test('srgb_storage_view_policy.js & wgpu_resource_texture_ops.js stay <= 1,500 lines and load twice cleanly in classic Web Worker VM', () => {
  const policyPath = path.join(WORKERS_DIR, 'srgb_storage_view_policy.js');
  const texOpsPath = path.join(WORKERS_DIR, 'wgpu_resource_texture_ops.js');
  const policySrc = readFileSync(policyPath, 'utf8');
  const texOpsSrc = readFileSync(texOpsPath, 'utf8');

  const policyLines = policySrc.split(/\r?\n/).length;
  const texOpsLines = texOpsSrc.split(/\r?\n/).length;
  assert.ok(policyLines <= 1500, `srgb_storage_view_policy.js must be <= 1,500 lines, got ${policyLines}`);
  assert.ok(texOpsLines <= 1500, `wgpu_resource_texture_ops.js must be <= 1,500 lines, got ${texOpsLines}`);

  const esSyntaxRe = /^\s*(import\s+[\s{*]|export\s+(default|const|let|var|function|class|\{))/m;
  assert.equal(esSyntaxRe.test(policySrc), false, 'must contain zero ES module syntax');

  const sandbox = {
    console,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Error,
    Object,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);
  const keysBefore = new Set(Object.keys(ctx));

  assert.doesNotThrow(() => {
    vm.runInContext(policySrc, ctx, { filename: 'srgb_storage_view_policy.js' });
    vm.runInContext(policySrc, ctx, { filename: 'srgb_storage_view_policy.js' });
  }, 'srgb_storage_view_policy.js must load twice cleanly in classic WorkerGlobalScope');

  const addedKeys = Object.keys(ctx).filter((k) => !keysBefore.has(k));
  assert.deepEqual(addedKeys, ['PlayGta6SrgbStorageViewPolicy']);
  assert.deepEqual(
    Object.keys(ctx.PlayGta6SrgbStorageViewPolicy).sort(),
    Object.keys(policyMod).sort(),
    'classic Worker global and Node CommonJS exports must match identically'
  );

  // Zero leaked top-level lexical bindings.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const probeDeviceSrgbStorageViewSupport = 1;
      const normalizeTextureDescriptorWithSrgbPolicy = 2;
      const resolveSrgbStorageViewPolicy = 3;
      const bumpResourceMutationEpochTracked = 4;
      `,
      ctx
    );
  });
});
