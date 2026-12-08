import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const resourceOpsMod = require('../web/workers/wgpu_resource_ops.js');
const passDispatchMod = require('../web/workers/wgpu_pass_dispatch.js');
const wgpuWorkerMod = require('../web/workers/wgpu_worker.js');

const {
  WgpuResourceOps,
  createWgpuResourceOps,
  SHADER_STAGE,
  PRIMITIVE_TOPOLOGY,
  TOPOLOGY_NAMES,
  BUFFER_USAGE,
  TEXTURE_USAGE,
  TEXTURE_FORMAT,
  TEXTURE_FORMAT_NAMES,
  TEXTURE_FORMAT_NAMES_V2,
  TEXTURE_DIMENSION,
  TEXTURE_DIMENSION_NAMES,
  ADDRESS_MODE,
  ADDRESS_MODE_NAMES,
  FILTER_MODE,
  FILTER_MODE_NAMES,
  BIND_RESOURCE_TYPE,
  TEXTURE_SRGB_TO_LINEAR,
  MAX_CACHED_VIEWS_PER_TEXTURE,
  MAX_CACHED_BIND_GROUPS,
  DEFAULT_MAX_WGSL_COMPILE_BYTES,
  DEFAULT_MAX_CONCURRENT_SHADER_COMPILES,
  DEFAULT_SHADER_COMPILE_SLICE_BUDGET_MS,
  DEFAULT_MAX_PENDING_RANGED_PIPELINES,
  deviceSupportsComputeDetile,
  toUint8ArrayView,
  decodeCreateBufferPayload,
  decodeCreateTexturePayload,
  decodeCreateTexture2Payload,
  decodeCreateSamplerPayload,
  decodeCopyTexturePayload,
  buildTextureViewCacheKey,
  normalizeTextureDescriptorStandalone,
  validateCopyTextureRegion,
} = resourceOpsMod;

const {
  WgpuPassDispatch,
  createWgpuPassDispatch,
  INDEX_FORMAT,
  INDEX_FORMAT_NAMES,
  DEFAULT_CLEAR_COLOR,
  MAX_PASS_COMMAND_POOL_SIZE,
  MAX_ZERO_ALLOC_RING_DRAIN_BATCHES,
  DEFAULT_GPU_STALL_WARN_MS,
  OPCODE_NAMES,
  opcodeLabel,
  readUint64AsNumber,
  createPassCommandSlot,
  createInitialActivePassState,
  createInitialRedundantStateBreakdown,
  createInitialPresentState,
  scanCommandViewPresents,
  resolveCommandInputSlice,
} = passDispatchMod;

const {
  WgpuCommandProcessor,
  OPCODES,
  OPCODE_COPY_TEXTURE,
  COPY_TEXTURE_PAYLOAD_BYTES,
  OPCODE_CLEAR_TEXTURE,
  CLEAR_TEXTURE_PAYLOAD_BYTES,
} = wgpuWorkerMod;

function readWorkerSource(filename) {
  return readFileSync(path.join(WORKERS_DIR, filename), 'utf8');
}

function createWorkerVm({ withImportScripts = true, extraGlobals = {} } = {}) {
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
    ...extraGlobals,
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

function encodePacket(opcode, payloadBytes, writePayload) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (writePayload) {
    writePayload(view, 8);
  }
  return new Uint8Array(buf);
}

function concatPackets(...chunks) {
  const total = chunks.reduce((sum, c) => sum + c.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

function createMockDeviceAndCtx() {
  let nextHandle = 1;
  const calls = {
    createBuffer: [],
    createTexture: [],
    createSampler: [],
    createBindGroup: [],
    createShaderModule: [],
    createRenderPipeline: [],
    createComputePipeline: [],
    copyTextureToTexture: [],
    writeBuffer: [],
    writeTexture: [],
    passOps: [],
    submits: 0,
  };

  const makePass = (kind) => ({
    kind,
    setPipeline(p) {
      calls.passOps.push({ op: 'setPipeline', kind, p });
    },
    setBindGroup(slot, bg, dyn) {
      calls.passOps.push({ op: 'setBindGroup', kind, slot, bg, dyn: dyn ? Array.from(dyn) : undefined });
    },
    setVertexBuffer(slot, buf, off, size) {
      calls.passOps.push({ op: 'setVertexBuffer', kind, slot, buf, off, size });
    },
    setIndexBuffer(buf, fmt, off, size) {
      calls.passOps.push({ op: 'setIndexBuffer', kind, buf, fmt, off, size });
    },
    setViewport(x, y, w, h, minD, maxD) {
      calls.passOps.push({ op: 'setViewport', kind, x, y, w, h, minD, maxD });
    },
    setScissorRect(x, y, w, h) {
      calls.passOps.push({ op: 'setScissorRect', kind, x, y, w, h });
    },
    setStencilReference(ref) {
      calls.passOps.push({ op: 'setStencilReference', kind, ref });
    },
    setBlendConstant(c) {
      calls.passOps.push({ op: 'setBlendConstant', kind, c });
    },
    draw(vc, ic, fv, fi) {
      calls.passOps.push({ op: 'draw', kind, vc, ic, fv, fi });
    },
    drawIndexed(ic, inst, fi, bv, finst) {
      calls.passOps.push({ op: 'drawIndexed', kind, ic, inst, fi, bv, finst });
    },
    drawIndirect(buf, off) {
      calls.passOps.push({ op: 'drawIndirect', kind, buf, off });
    },
    drawIndexedIndirect(buf, off) {
      calls.passOps.push({ op: 'drawIndexedIndirect', kind, buf, off });
    },
    dispatchWorkgroups(x, y, z) {
      calls.passOps.push({ op: 'dispatchWorkgroups', kind, x, y, z });
    },
    dispatchWorkgroupsIndirect(buf, off) {
      calls.passOps.push({ op: 'dispatchWorkgroupsIndirect', kind, buf, off });
    },
    end() {
      calls.passOps.push({ op: 'end', kind });
    },
  });

  const device = {
    features: new Set(),
    createBuffer(desc) {
      const buf = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          buf.destroyed = true;
        },
      };
      calls.createBuffer.push(buf);
      return buf;
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        desc,
        width: desc.size?.width || 1,
        height: desc.size?.height || 1,
        depthOrArrayLayers: desc.size?.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format || 'rgba8unorm',
        dimension: desc.dimension || '2d',
        usage: desc.usage || 0,
        viewFormats: desc.viewFormats,
        destroyed: false,
        viewCount: 0,
        createView(viewDesc) {
          tex.viewCount += 1;
          return { kind: 'GPUTextureView', handle: nextHandle++, textureHandle: tex.handle, viewDesc };
        },
        destroy() {
          tex.destroyed = true;
        },
      };
      calls.createTexture.push(tex);
      return tex;
    },
    createSampler(desc) {
      const s = { kind: 'GPUSampler', handle: nextHandle++, desc };
      calls.createSampler.push(s);
      return s;
    },
    createShaderModule(desc) {
      const m = { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
      calls.createShaderModule.push(m);
      return m;
    },
    createRenderPipeline(desc) {
      const bgl = { kind: 'GPUBindGroupLayout', handle: nextHandle++ };
      const rp = {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: () => bgl,
      };
      calls.createRenderPipeline.push(rp);
      return rp;
    },
    createComputePipeline(desc) {
      const bgl = { kind: 'GPUBindGroupLayout', handle: nextHandle++ };
      const cp = {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: () => bgl,
      };
      calls.createComputePipeline.push(cp);
      return cp;
    },
    createBindGroup(desc) {
      const bg = { kind: 'GPUBindGroup', handle: nextHandle++, desc };
      calls.createBindGroup.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return {
        beginRenderPass: () => makePass('render'),
        beginComputePass: () => makePass('compute'),
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToTexture(src, dst, size) {
          calls.copyTextureToTexture.push({ src, dst, size });
        },
        finish: () => ({ kind: 'GPUCommandBuffer', handle: nextHandle++ }),
      };
    },
    queue: {
      writeBuffer(buf, off, data) {
        calls.writeBuffer.push({ buf, off, byteLength: data.byteLength });
      },
      writeTexture(dst, data, layout, size) {
        calls.writeTexture.push({ dst, byteLength: data.byteLength, layout, size });
      },
      submit(cbs) {
        calls.submits += cbs.length;
      },
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };

  const swapTex = {
    width: 1280,
    height: 720,
    format: 'bgra8unorm',
    createView: () => ({ kind: 'SwapchainView' }),
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => swapTex,
  };

  return { device, ctx, calls };
}

// =============================================================================
// 1. UMD Dual Export, Classic-Worker VM Compatibility & Exact === Identity
// =============================================================================

test('#2336 wgpu_resource_ops.js & wgpu_pass_dispatch.js: UMD dual export, zero ES syntax, double importScripts, zero lexical leaks', () => {
  const resSrc = readWorkerSource('wgpu_resource_ops.js');
  const passSrc = readWorkerSource('wgpu_pass_dispatch.js');

  for (const [name, src] of [
    ['wgpu_resource_ops.js', resSrc],
    ['wgpu_pass_dispatch.js', passSrc],
  ]) {
    assert.ok(!/^\s*import\s+/m.test(src), `${name} must not contain ES module import syntax`);
    assert.ok(!/^\s*export\s+/m.test(src), `${name} must not contain ES module export syntax`);
  }

  const { ctx } = createWorkerVm();
  const keysBefore = new Set(Object.keys(ctx));

  // Double importScripts must be idempotent without SyntaxError or lexical re-declaration.
  ctx.importScripts('./wgpu_resource_ops.js');
  ctx.importScripts('./wgpu_resource_ops.js');
  ctx.importScripts('./wgpu_pass_dispatch.js');
  ctx.importScripts('./wgpu_pass_dispatch.js');

  assert.equal(typeof ctx.PlayGta6WgpuResourceOps?.WgpuResourceOps, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuResourceOps?.createWgpuResourceOps, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassDispatch?.WgpuPassDispatch, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassDispatch?.createWgpuPassDispatch, 'function');

  const addedKeys = Object.keys(ctx).filter((k) => !keysBefore.has(k)).sort();
  // wgpu_resource_ops.js and wgpu_pass_dispatch.js load their cohesive sibling modules
  // (plus wgpu_submit_lifetime.js) at load time with zero leaked globals.
  assert.deepEqual(addedKeys, [
    'PlayGta6SrgbStorageViewPolicy',
    'PlayGta6WgpuAuxPoolTrimmer',
    'PlayGta6WgpuLazyRenderPass',
    'PlayGta6WgpuPassAliasHelpers',
    'PlayGta6WgpuPassAliasReopenOps',
    'PlayGta6WgpuPassBindGroupCompatOps',
    'PlayGta6WgpuPassBufferCopyOps',
    'PlayGta6WgpuPassCoalesceOps',
    'PlayGta6WgpuPassCopyHoist',
    'PlayGta6WgpuPassDispatch',
    'PlayGta6WgpuPassDrawOps',
    'PlayGta6WgpuPassLifecycleOps',
    'PlayGta6WgpuPassPerfHelpers',
    'PlayGta6WgpuPassPipelineCompatOps',
    'PlayGta6WgpuPassPresentFlushOps',
    'PlayGta6WgpuPassStateOps',
    'PlayGta6WgpuPassStreamOps',
    'PlayGta6WgpuResourceDetileCopyOps',
    'PlayGta6WgpuResourceMemoryOps',
    'PlayGta6WgpuResourceOps',
    'PlayGta6WgpuResourcePipelineBindGroupOps',
    'PlayGta6WgpuResourceShaderCompileOps',
    'PlayGta6WgpuResourceShaderQueueOps',
    'PlayGta6WgpuResourceTextureOps',
    'PlayGta6WgpuSubmitLifetime',
  ]);

  // Verify standalone instantiation works inside isolated classic-Worker VM.
  const resInstance = ctx.PlayGta6WgpuResourceOps.createWgpuResourceOps();
  const passInstance = ctx.PlayGta6WgpuPassDispatch.createWgpuPassDispatch();
  assert.ok(resInstance instanceof ctx.PlayGta6WgpuResourceOps.WgpuResourceOps);
  assert.ok(passInstance instanceof ctx.PlayGta6WgpuPassDispatch.WgpuPassDispatch);
});

test('#2336 wgpu_worker.js preserves exact === export identity with wgpu_resource_ops.js and wgpu_pass_dispatch.js', () => {
  const resourceKeys = [
    'WgpuResourceOps',
    'SHADER_STAGE',
    'PRIMITIVE_TOPOLOGY',
    'BUFFER_USAGE',
    'TEXTURE_USAGE',
    'TEXTURE_FORMAT',
    'TEXTURE_DIMENSION',
    'ADDRESS_MODE',
    'FILTER_MODE',
    'BIND_RESOURCE_TYPE',
    'MAX_CACHED_VIEWS_PER_TEXTURE',
    'MAX_CACHED_BIND_GROUPS',
    'DEFAULT_MAX_WGSL_COMPILE_BYTES',
    'DEFAULT_MAX_CONCURRENT_SHADER_COMPILES',
    'DEFAULT_SHADER_COMPILE_SLICE_BUDGET_MS',
    'DEFAULT_MAX_PENDING_RANGED_PIPELINES',
  ];

  for (const key of resourceKeys) {
    assert.notEqual(resourceOpsMod[key], undefined, `wgpu_resource_ops.js must export ${key}`);
    assert.strictEqual(
      wgpuWorkerMod[key],
      resourceOpsMod[key],
      `wgpu_worker.js export ${key} must be === wgpu_resource_ops.js.${key}`
    );
  }

  const passKeys = [
    'WgpuPassDispatch',
    'INDEX_FORMAT',
    'DEFAULT_GPU_STALL_WARN_MS',
  ];

  for (const key of passKeys) {
    assert.notEqual(passDispatchMod[key], undefined, `wgpu_pass_dispatch.js must export ${key}`);
    assert.strictEqual(
      wgpuWorkerMod[key],
      passDispatchMod[key],
      `wgpu_worker.js export ${key} must be === wgpu_pass_dispatch.js.${key}`
    );
  }

  assert.strictEqual(wgpuWorkerMod.resolveWgpuResourceOpsApi(), resourceOpsMod);
  assert.strictEqual(wgpuWorkerMod.resolveWgpuPassDispatchApi(), passDispatchMod);
  assert.equal(typeof createWgpuResourceOps, 'function');
  assert.equal(typeof createWgpuPassDispatch, 'function');
});

test('#2336 classic Web Worker VM loads wgpu_worker.js with sibling importScripts and executes packets end-to-end', () => {
  const { ctx, imported } = createWorkerVm();
  ctx.importScripts('./wgpu_worker.js');

  assert.ok(imported.includes('./wgpu_resource_ops.js'), 'wgpu_worker.js must import ./wgpu_resource_ops.js');
  assert.ok(imported.includes('./wgpu_pass_dispatch.js'), 'wgpu_worker.js must import ./wgpu_pass_dispatch.js');
  assert.strictEqual(
    ctx.PlayGta6Wgpu.WgpuResourceOps,
    ctx.PlayGta6WgpuResourceOps.WgpuResourceOps
  );
  assert.strictEqual(
    ctx.PlayGta6Wgpu.WgpuPassDispatch,
    ctx.PlayGta6WgpuPassDispatch.WgpuPassDispatch
  );

  const { device, ctx: gpuCtx, calls } = createMockDeviceAndCtx();
  const proc = new ctx.PlayGta6Wgpu.WgpuCommandProcessor(device, gpuCtx, {
    enableShaderFallback: false,
  });

  const stream = concatPackets(
    encodePacket(OPCODES.CREATE_BUFFER, 16, (v, o) => {
      v.setUint32(o, 1, true);
      v.setUint32(o + 4, BUFFER_USAGE.VERTEX | BUFFER_USAGE.COPY_DST, true);
      v.setBigUint64(o + 8, 256n, true);
    }),
    encodePacket(OPCODES.CREATE_TEXTURE, 32, (v, o) => {
      v.setUint32(o, 2, true);
      v.setUint32(o + 4, 16, true);
      v.setUint32(o + 8, 16, true);
      v.setUint32(o + 12, 1, true);
      v.setUint32(o + 16, 1, true);
      v.setUint32(o + 20, TEXTURE_FORMAT.RGBA8_UNORM, true);
      v.setUint32(o + 24, TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST, true);
      v.setUint32(o + 28, TEXTURE_DIMENSION.DIM_2D, true);
    }),
    encodePacket(OPCODES.PRESENT, 0)
  );

  const res = proc.executeCommandBuffer(stream);
  assert.equal(res.presents, 1);
  assert.equal(res.frameCount, 1);
  assert.equal(calls.createBuffer.length, 1);
  assert.equal(calls.createTexture.length, 1);
  proc.destroy();
});

// =============================================================================
// 2. wgpu_resource_ops.js Standalone & Integrated Tests
// =============================================================================

test('#2336 wgpu_resource_ops.js: packet payload decoders, descriptor normalization, view cache keys & CopyTexture validation', () => {
  // Buffer decoder
  const bufPkt = new ArrayBuffer(16);
  const bufView = new DataView(bufPkt);
  bufView.setUint32(0, 42, true);
  bufView.setUint32(4, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, true);
  bufView.setBigUint64(8, 1024n, true);
  assert.deepEqual(decodeCreateBufferPayload(bufView, 0), {
    id: 42,
    usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST,
    byteSize: 1024,
    safeBytes: 1024,
  });

  // Texture v1 decoder
  const texPkt = new ArrayBuffer(32);
  const texView = new DataView(texPkt);
  texView.setUint32(0, 7, true);
  texView.setUint32(4, 64, true);
  texView.setUint32(8, 32, true);
  texView.setUint32(12, 1, true);
  texView.setUint32(16, 3, true);
  texView.setUint32(20, TEXTURE_FORMAT.RGBA16_FLOAT, true);
  texView.setUint32(24, TEXTURE_USAGE.TEXTURE_BINDING, true);
  texView.setUint32(28, TEXTURE_DIMENSION.DIM_1D, true);
  const decodedTex = decodeCreateTexturePayload(texView, 0);
  assert.equal(decodedTex.id, 7);
  assert.equal(decodedTex.was1D, true);
  assert.equal(decodedTex.descriptor.format, 'rgba16float');
  assert.equal(decodedTex.descriptor.dimension, '1d');

  // Texture v2 decoder with viewFormats
  const tex2Pkt = new ArrayBuffer(40);
  const tex2View = new DataView(tex2Pkt);
  tex2View.setUint32(0, 9, true);
  tex2View.setUint32(4, 128, true);
  tex2View.setUint32(8, 128, true);
  tex2View.setUint32(12, 1, true);
  tex2View.setUint32(16, 1, true);
  tex2View.setUint32(20, 1, true);
  tex2View.setUint32(24, TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST, true);
  tex2View.setUint8(28, TEXTURE_DIMENSION.DIM_2D);
  tex2View.setUint8(29, 22); // rgba8unorm
  tex2View.setUint8(30, 1);
  tex2View.setUint8(32, 23); // rgba8unorm-srgb
  const decodedTex2 = decodeCreateTexture2Payload(tex2View, 0);
  assert.equal(decodedTex2.descriptor.format, 'rgba8unorm');
  assert.deepEqual(decodedTex2.descriptor.viewFormats, ['rgba8unorm-srgb']);

  // Sampler decoder
  const smpPkt = new ArrayBuffer(32);
  const smpView = new DataView(smpPkt);
  smpView.setUint32(0, 11, true);
  smpView.setUint32(4, ADDRESS_MODE.REPEAT, true);
  smpView.setUint32(8, ADDRESS_MODE.MIRROR_REPEAT, true);
  smpView.setUint32(12, ADDRESS_MODE.CLAMP_TO_EDGE, true);
  smpView.setUint32(16, FILTER_MODE.LINEAR, true);
  smpView.setUint32(20, FILTER_MODE.LINEAR, true);
  smpView.setUint32(24, FILTER_MODE.NEAREST, true);
  smpView.setUint32(28, 8, true);
  const decodedSmp = decodeCreateSamplerPayload(smpView, 0);
  assert.equal(decodedSmp.id, 11);
  assert.equal(decodedSmp.descriptor.addressModeU, 'repeat');
  assert.equal(decodedSmp.descriptor.addressModeV, 'mirror-repeat');
  assert.equal(decodedSmp.descriptor.maxAnisotropy, 8);

  // normalizeTextureDescriptorStandalone: 1D->2D promotion + COPY_SRC + sRGB STORAGE_BINDING strip
  const norm1D = normalizeTextureDescriptorStandalone({
    dimension: '1d',
    size: { width: 256 },
    format: 'rgba8unorm-srgb',
    usage: TEXTURE_USAGE.STORAGE_BINDING,
    mipLevelCount: 4,
  });
  assert.equal(norm1D.promoted1DTo2D, true);
  assert.equal(norm1D.descriptor.dimension, '2d');
  assert.deepEqual(norm1D.descriptor.size, { width: 256, height: 1, depthOrArrayLayers: 1 });
  assert.equal(norm1D.descriptor.mipLevelCount, 1);
  assert.equal((norm1D.descriptor.usage & TEXTURE_USAGE.STORAGE_BINDING) === 0, true);
  assert.equal((norm1D.descriptor.usage & TEXTURE_USAGE.COPY_SRC) !== 0, true);

  // buildTextureViewCacheKey
  assert.equal(buildTextureViewCacheKey(null), '__default__');
  assert.equal(
    buildTextureViewCacheKey({ format: 'rgba8unorm', dimension: '2d', baseMipLevel: 1, mipLevelCount: 2 }),
    'rgba8unorm|2d||1|2|||'
  );
  assert.equal(
    buildTextureViewCacheKey({ format: 'rgba8unorm', dimension: '2d', swizzle: '111r' }),
    'rgba8unorm|2d|||||||111r'
  );

  // CopyTexture decoder + validator
  const copyPkt = new ArrayBuffer(COPY_TEXTURE_PAYLOAD_BYTES);
  const copyView = new DataView(copyPkt);
  copyView.setUint32(0, 20, true); // dstId
  copyView.setUint32(4, 10, true); // srcId
  copyView.setUint32(40, 8, true); // width
  copyView.setUint32(44, 8, true); // height
  copyView.setUint32(48, 1, true); // depth
  const copyParams = decodeCopyTexturePayload(copyView, 0);
  assert.equal(copyParams.dstId, 20);
  assert.equal(copyParams.srcId, 10);

  const srcInfo = {
    dimension: '2d',
    format: 'rgba8unorm',
    sampleCount: 1,
    usage: TEXTURE_USAGE.COPY_SRC,
    mipLevelCount: 1,
    width: 16,
    height: 16,
    depthOrArrayLayers: 1,
  };
  const dstInfo = {
    ...srcInfo,
    format: 'rgba8unorm-srgb',
    usage: TEXTURE_USAGE.COPY_DST,
  };
  assert.deepEqual(validateCopyTextureRegion(dstInfo, srcInfo, copyParams), { status: 'valid' });
  assert.equal(
    validateCopyTextureRegion(dstInfo, srcInfo, { ...copyParams, width: 0 }).status,
    'noop'
  );
  assert.equal(
    validateCopyTextureRegion(dstInfo, srcInfo, { ...copyParams, srcX: 12 }).status,
    'invalid'
  );
  assert.equal(
    validateCopyTextureRegion(
      { ...dstInfo, format: 'bc7-rgba-unorm' },
      { ...srcInfo, format: 'bc7-rgba-unorm' },
      { ...copyParams, srcX: 2, width: 4, height: 4 }
    ).status,
    'invalid'
  );
  assert.equal(
    validateCopyTextureRegion(
      { ...dstInfo, format: 'depth32float' },
      { ...srcInfo, format: 'depth32float' },
      copyParams
    ).status,
    'invalid'
  );

  // deviceSupportsComputeDetile & toUint8ArrayView
  assert.equal(deviceSupportsComputeDetile(null), false);
  const { device } = createMockDeviceAndCtx();
  device.createBindGroupLayout = () => ({});
  device.createPipelineLayout = () => ({});
  assert.equal(deviceSupportsComputeDetile(device), true);
  assert.equal(toUint8ArrayView(new Uint16Array(4)).byteLength, 8);
  assert.equal(toUint8ArrayView(new ArrayBuffer(12)).byteLength, 12);
  assert.equal(toUint8ArrayView(null), null);

  // Sanity-check tables exported for reuse
  assert.equal(TOPOLOGY_NAMES[PRIMITIVE_TOPOLOGY.TRIANGLE_LIST], 'triangle-list');
  assert.equal(TEXTURE_FORMAT_NAMES[TEXTURE_FORMAT.BGRA8_UNORM], 'bgra8unorm');
  assert.equal(TEXTURE_FORMAT_NAMES_V2[22], 'rgba8unorm');
  assert.equal(TEXTURE_SRGB_TO_LINEAR['rgba8unorm-srgb'], 'rgba8unorm');
});

test('#2336 wgpu_resource_ops.js: bind-group reuse cache, texture-view caching, CopyTexture, ClearTexture, deferred destroy & memory stats', () => {
  const { device, ctx, calls } = createMockDeviceAndCtx();
  const proc = new WgpuCommandProcessor(device, ctx, {
    enableShaderFallback: false,
  });

  const vsWgsl = '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }';
  const fsWgsl = '@group(0) @binding(0) var<uniform> u: vec4<f32>; @fragment fn fs_main() -> @location(0) vec4<f32> { return u; }';
  const vsBytes = new TextEncoder().encode(vsWgsl);
  const fsBytes = new TextEncoder().encode(fsWgsl);

  const setupStream = concatPackets(
    encodePacket(OPCODES.CREATE_BUFFER, 16, (v, o) => {
      v.setUint32(o, 100, true);
      v.setUint32(o + 4, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, true);
      v.setBigUint64(o + 8, 64n, true);
    }),
    encodePacket(OPCODES.CREATE_SHADER_MODULE, 16 + vsBytes.byteLength, (v, o) => {
      v.setUint32(o, 1, true);
      v.setUint32(o + 4, SHADER_STAGE.VERTEX, true);
      v.setUint32(o + 8, vsBytes.byteLength, true);
      new Uint8Array(v.buffer, o + 16, vsBytes.byteLength).set(vsBytes);
    }),
    encodePacket(OPCODES.CREATE_SHADER_MODULE, 16 + fsBytes.byteLength, (v, o) => {
      v.setUint32(o, 2, true);
      v.setUint32(o + 4, SHADER_STAGE.FRAGMENT, true);
      v.setUint32(o + 8, fsBytes.byteLength, true);
      new Uint8Array(v.buffer, o + 16, fsBytes.byteLength).set(fsBytes);
    }),
    encodePacket(OPCODES.CREATE_RENDER_PIPELINE, 24, (v, o) => {
      v.setUint32(o, 10, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 2, true);
      v.setUint32(o + 12, 0, true);
      v.setUint32(o + 16, PRIMITIVE_TOPOLOGY.TRIANGLE_LIST, true);
    }),
    // Create two identical bind groups -> second must hit bind-group reuse cache!
    encodePacket(OPCODES.CREATE_BIND_GROUP, 16 + 32, (v, o) => {
      v.setUint32(o, 50, true);
      v.setUint32(o + 4, 10, true);
      v.setUint32(o + 8, 0, true);
      v.setUint32(o + 12, 1, true);
      v.setUint32(o + 16, 0, true);
      v.setUint32(o + 20, BIND_RESOURCE_TYPE.BUFFER, true);
      v.setUint32(o + 24, 100, true);
      v.setBigUint64(o + 32, 0n, true);
      v.setBigUint64(o + 40, 64n, true);
    }),
    encodePacket(OPCODES.CREATE_BIND_GROUP, 16 + 32, (v, o) => {
      v.setUint32(o, 51, true);
      v.setUint32(o + 4, 10, true);
      v.setUint32(o + 8, 0, true);
      v.setUint32(o + 12, 1, true);
      v.setUint32(o + 16, 0, true);
      v.setUint32(o + 20, BIND_RESOURCE_TYPE.BUFFER, true);
      v.setUint32(o + 24, 100, true);
      v.setBigUint64(o + 32, 0n, true);
      v.setBigUint64(o + 40, 64n, true);
    }),
    // Create two 16x16 textures and CopyTexture + ClearTexture
    encodePacket(OPCODES.CREATE_TEXTURE, 32, (v, o) => {
      v.setUint32(o, 200, true);
      v.setUint32(o + 4, 16, true);
      v.setUint32(o + 8, 16, true);
      v.setUint32(o + 12, 1, true);
      v.setUint32(o + 16, 1, true);
      v.setUint32(o + 20, TEXTURE_FORMAT.RGBA8_UNORM, true);
      v.setUint32(o + 24, TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST, true);
      v.setUint32(o + 28, TEXTURE_DIMENSION.DIM_2D, true);
    }),
    encodePacket(OPCODES.CREATE_TEXTURE, 32, (v, o) => {
      v.setUint32(o, 201, true);
      v.setUint32(o + 4, 16, true);
      v.setUint32(o + 8, 16, true);
      v.setUint32(o + 12, 1, true);
      v.setUint32(o + 16, 1, true);
      v.setUint32(o + 20, TEXTURE_FORMAT.RGBA8_UNORM, true);
      v.setUint32(o + 24, TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST, true);
      v.setUint32(o + 28, TEXTURE_DIMENSION.DIM_2D, true);
    }),
    encodePacket(OPCODE_COPY_TEXTURE, COPY_TEXTURE_PAYLOAD_BYTES, (v, o) => {
      v.setUint32(o, 201, true);
      v.setUint32(o + 4, 200, true);
      v.setUint32(o + 40, 16, true);
      v.setUint32(o + 44, 16, true);
      v.setUint32(o + 48, 1, true);
    }),
    encodePacket(OPCODE_CLEAR_TEXTURE, CLEAR_TEXTURE_PAYLOAD_BYTES, (v, o) => {
      v.setUint32(o, 200, true);
    })
  );

  proc.executeCommandBuffer(setupStream);
  assert.equal(calls.createBindGroup.length, 1, 'identical bind group must reuse cached GPUBindGroup');
  assert.strictEqual(proc.bindGroups.get(50), proc.bindGroups.get(51));
  assert.equal(proc._bindGroupReuseHits, 1);
  assert.equal(calls.copyTextureToTexture.length, 1);

  const mem = proc.getGpuMemoryStats();
  assert.equal(mem.liveBufferBytes, 64);
  assert.equal(mem.liveTextureBytes, 16 * 16 * 4 * 2);

  // Texture-view cache hit on repeated view request
  const tex200 = proc.textures.get(200);
  const v1 = proc._createSafeTextureView(tex200, { baseMipLevel: 0, mipLevelCount: 1 }, 200);
  const v2 = proc._createSafeTextureView(tex200, { baseMipLevel: 0, mipLevelCount: 1 }, 200);
  assert.strictEqual(v1, v2);
  assert.ok(proc._textureViewCacheHits >= 1);

  // Destroying buffer 100 invalidates cached bind group entries & updates live bytes
  proc._handleDestroyResource(100);
  assert.equal(proc._bindGroupReuseCache.size, 0);
  assert.equal(proc.getGpuMemoryStats().liveBufferBytes, 0);

  proc.destroy();
});

// =============================================================================
// 3. wgpu_pass_dispatch.js Standalone & Integrated Tests
// =============================================================================

test('#2336 wgpu_pass_dispatch.js: standalone pure helpers (opcodeLabel, readUint64AsNumber, scanCommandViewPresents, resolveCommandInputSlice, state initializers)', () => {
  assert.equal(opcodeLabel(OPCODES.PRESENT), 'Present');
  assert.equal(opcodeLabel(OPCODE_COPY_TEXTURE), 'CopyTexture');
  assert.equal(opcodeLabel(OPCODE_CLEAR_TEXTURE), 'ClearTexture');
  assert.equal(opcodeLabel(999), 'Opcode(999)');
  assert.equal(OPCODE_NAMES[OPCODES.DRAW_INDIRECT], 'DrawIndirect');
  assert.equal(INDEX_FORMAT_NAMES[INDEX_FORMAT.UINT32], 'uint32');
  assert.equal(DEFAULT_CLEAR_COLOR.a, 1.0);
  assert.equal(MAX_PASS_COMMAND_POOL_SIZE, 16384);
  assert.equal(MAX_ZERO_ALLOC_RING_DRAIN_BATCHES, 256);

  // readUint64AsNumber (> 2^32)
  const u64Buf = new ArrayBuffer(8);
  const u64View = new DataView(u64Buf);
  u64View.setUint32(0, 0x00000010, true);
  u64View.setUint32(4, 0x00000002, true);
  assert.equal(readUint64AsNumber(u64View, 0), 2 * 4294967296 + 16);

  // Initializers
  const slot = createPassCommandSlot();
  assert.equal(slot.type, '');
  assert.equal(slot.maxDepth, 1);

  const activeState = createInitialActivePassState();
  assert.equal(activeState.bindGroups.length, 4);
  assert.equal(activeState.vertexBuffers.length, 8);
  assert.equal(activeState.viewport.valid, false);

  const breakdown = createInitialRedundantStateBreakdown();
  assert.equal(breakdown.pipeline, 0);
  assert.equal(breakdown.blendConstant, 0);

  const presentState = createInitialPresentState();
  assert.equal(presentState.activePass, null);
  assert.equal(presentState.renderPassOpened, false);

  // scanCommandViewPresents with scratch reuse
  const multi = concatPackets(
    encodePacket(OPCODES.NOP, 0),
    encodePacket(OPCODES.PRESENT, 0),
    encodePacket(OPCODES.NOP, 0),
    encodePacket(OPCODES.PRESENT, 0)
  );
  const scratch = { count: 99, lastOffset: 99 };
  const dv = new DataView(multi.buffer, multi.byteOffset, multi.byteLength);
  const scan = scanCommandViewPresents(dv, 0, dv.byteLength, scratch);
  assert.strictEqual(scan, scratch);
  assert.equal(scan.count, 2);
  assert.equal(scan.lastOffset, 24);

  // resolveCommandInputSlice
  const ab = new ArrayBuffer(64);
  assert.deepEqual(
    (() => {
      const s = resolveCommandInputSlice(ab, 32);
      return { start: s.startOffset, end: s.endOffset };
    })(),
    { start: 0, end: 32 }
  );
  const sub = new Uint8Array(ab, 16, 20);
  const subSlice = resolveCommandInputSlice(sub, -1);
  assert.equal(subSlice.startOffset, 16);
  assert.equal(subSlice.endOffset, 36);
  assert.equal(resolveCommandInputSlice(null, -1), null);
});

test('#2336 wgpu_pass_dispatch.js: zero-alloc pass state-diff deduplication, indirect draw/dispatch & intermediate Present coalescing', () => {
  const { device, ctx, calls } = createMockDeviceAndCtx();
  const proc = new WgpuCommandProcessor(device, ctx, {
    enableShaderFallback: false,
  });

  // 1. Direct state-diff verification across every state setter
  const fakePass = {
    setPipeline: () => {},
    setBindGroup: () => {},
    setVertexBuffer: () => {},
    setIndexBuffer: () => {},
    setViewport: () => {},
    setScissorRect: () => {},
    setStencilReference: () => {},
    setBlendConstant: () => {},
  };
  const pipeA = { id: 'pipeA' };
  const bg0 = { id: 'bg0' };
  const vb0 = { id: 'vb0' };
  const ib0 = { id: 'ib0' };

  assert.equal(proc._passSetPipeline(fakePass, pipeA), true);
  assert.equal(proc._passSetPipeline(fakePass, pipeA), false);
  assert.equal(proc._passSetBindGroup(fakePass, 0, bg0, [64]), true);
  assert.equal(proc._passSetBindGroup(fakePass, 0, bg0, [64]), false);
  assert.equal(proc._passSetBindGroup(fakePass, 0, bg0, [128]), true);
  assert.equal(proc._passSetBindGroup(fakePass, 5, bg0, [0]), true);
  assert.equal(proc._passSetBindGroup(fakePass, 5, bg0, [0]), false);
  proc._invalidateActivePassBindGroup(0);
  assert.equal(proc._passSetBindGroup(fakePass, 0, bg0, [128]), true);
  assert.equal(proc._passSetVertexBuffer(fakePass, 0, vb0, 0, 64), true);
  assert.equal(proc._passSetVertexBuffer(fakePass, 0, vb0, 0, 64), false);
  assert.equal(proc._passSetVertexBuffer(fakePass, 9, vb0, 0, undefined), true);
  assert.equal(proc._passSetVertexBuffer(fakePass, 9, vb0, 0, undefined), false);
  assert.equal(proc._passSetIndexBuffer(fakePass, ib0, 'uint16', 0, undefined), true);
  assert.equal(proc._passSetIndexBuffer(fakePass, ib0, 'uint16', 0, undefined), false);
  assert.equal(proc._passSetViewport(fakePass, 0, 0, 640, 360, 0, 1), true);
  assert.equal(proc._passSetViewport(fakePass, 0, 0, 640, 360, 0, 1), false);
  assert.equal(proc._passSetScissorRect(fakePass, 0, 0, 640, 360), true);
  assert.equal(proc._passSetScissorRect(fakePass, 0, 0, 640, 360), false);
  assert.equal(proc._passSetStencilReference(fakePass, 7), true);
  assert.equal(proc._passSetStencilReference(fakePass, 7), false);
  assert.equal(proc._passSetBlendConstant(fakePass, 1, 0.5, 0.25, 1), true);
  assert.equal(proc._passSetBlendConstant(fakePass, 1, 0.5, 0.25, 1), false);

  assert.equal(proc._redundantStateCallsSkipped, 10);
  assert.equal(proc._redundantStateSkippedBreakdown.pipeline, 1);
  assert.equal(proc._redundantStateSkippedBreakdown.bindGroup, 2);
  assert.equal(proc._redundantStateSkippedBreakdown.vertexBuffer, 2);
  assert.equal(proc._redundantStateSkippedBreakdown.indexBuffer, 1);
  assert.equal(proc._redundantStateSkippedBreakdown.viewport, 1);
  assert.equal(proc._redundantStateSkippedBreakdown.scissor, 1);
  assert.equal(proc._redundantStateSkippedBreakdown.stencilRef, 1);
  assert.equal(proc._redundantStateSkippedBreakdown.blendConstant, 1);

  proc._resetActivePassState();
  assert.equal(proc._passSetPipeline(fakePass, pipeA), true);

  // 2. Indirect draw & compute dispatch + intermediate-present coalescing
  const vsBytes = new TextEncoder().encode(
    '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }'
  );
  const csBytes = new TextEncoder().encode('@compute @workgroup_size(1) fn cs_main() {}');

  const indirectStream = concatPackets(
    encodePacket(OPCODES.CREATE_BUFFER, 16, (v, o) => {
      v.setUint32(o, 1, true);
      v.setUint32(o + 4, BUFFER_USAGE.INDIRECT | BUFFER_USAGE.COPY_DST, true);
      v.setBigUint64(o + 8, 64n, true);
    }),
    encodePacket(OPCODES.CREATE_SHADER_MODULE, 16 + vsBytes.byteLength, (v, o) => {
      v.setUint32(o, 1, true);
      v.setUint32(o + 4, SHADER_STAGE.VERTEX, true);
      v.setUint32(o + 8, vsBytes.byteLength, true);
      new Uint8Array(v.buffer, o + 16, vsBytes.byteLength).set(vsBytes);
    }),
    encodePacket(OPCODES.CREATE_SHADER_MODULE, 16 + csBytes.byteLength, (v, o) => {
      v.setUint32(o, 2, true);
      v.setUint32(o + 4, SHADER_STAGE.COMPUTE, true);
      v.setUint32(o + 8, csBytes.byteLength, true);
      new Uint8Array(v.buffer, o + 16, csBytes.byteLength).set(csBytes);
    }),
    encodePacket(OPCODES.CREATE_RENDER_PIPELINE, 24, (v, o) => {
      v.setUint32(o, 10, true);
      v.setUint32(o + 4, 1, true);
      v.setUint32(o + 8, 0, true);
      v.setUint32(o + 12, 0, true);
      v.setUint32(o + 16, PRIMITIVE_TOPOLOGY.TRIANGLE_LIST, true);
    }),
    encodePacket(OPCODES.CREATE_COMPUTE_PIPELINE, 16, (v, o) => {
      v.setUint32(o, 20, true);
      v.setUint32(o + 4, 2, true);
    }),
    // Frame 1 (coalesced): compute indirect dispatch must STILL execute!
    encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 20, true)),
    encodePacket(OPCODES.DISPATCH_INDIRECT, 16, (v, o) => {
      v.setUint32(o, 1, true);
      v.setBigUint64(o + 8, 16n, true);
    }),
    encodePacket(OPCODES.PRESENT, 0),
    // Frame 2 (presented): drawIndirect + drawIndexedIndirect
    encodePacket(OPCODES.SET_PIPELINE, 4, (v, o) => v.setUint32(o, 10, true)),
    encodePacket(OPCODES.DRAW_INDIRECT, 16, (v, o) => {
      v.setUint32(o, 1, true);
      v.setBigUint64(o + 8, 0n, true);
    }),
    encodePacket(OPCODES.DRAW_INDEXED_INDIRECT, 16, (v, o) => {
      v.setUint32(o, 1, true);
      v.setBigUint64(o + 8, 32n, true);
    }),
    encodePacket(OPCODES.PRESENT, 0)
  );

  const res = proc.executeCommandBuffer(indirectStream, { coalescePresents: true });
  assert.equal(res.presents, 1);
  assert.equal(proc._coalescedPresents, 1);
  assert.equal(calls.passOps.filter((x) => x.op === 'dispatchWorkgroupsIndirect').length, 1);
  assert.equal(calls.passOps.filter((x) => x.op === 'drawIndirect').length, 1);
  assert.equal(calls.passOps.filter((x) => x.op === 'drawIndexedIndirect').length, 1);

  proc.destroy();
});

// =============================================================================
// 4. Genuine Modularization Line-Count Verification
// =============================================================================

test('#2336 wgpu_worker.js shrinks well below 10,000 lines with cohesive extracted ops modules', () => {
  const workerLines = readWorkerSource('wgpu_worker.js').split('\n').length;
  const resourceOpsLines = readWorkerSource('wgpu_resource_ops.js').split('\n').length;
  const passDispatchLines = readWorkerSource('wgpu_pass_dispatch.js').split('\n').length;

  const resourceSiblings = [
    'wgpu_resource_memory_ops.js',
    'wgpu_resource_shader_queue_ops.js',
    'wgpu_resource_shader_compile_ops.js',
    'wgpu_resource_pipeline_bindgroup_ops.js',
    'wgpu_resource_texture_ops.js',
    'wgpu_resource_detile_copy_ops.js',
  ];
  const passSiblings = [
    'wgpu_pass_alias_helpers.js',
    'wgpu_pass_lifecycle_ops.js',
    'wgpu_pass_state_ops.js',
    'wgpu_pass_pipeline_compat_ops.js',
    'wgpu_pass_bindgroup_compat_ops.js',
    'wgpu_pass_alias_reopen_ops.js',
    'wgpu_pass_draw_ops.js',
    'wgpu_pass_present_flush_ops.js',
    'wgpu_pass_coalesce_ops.js',
    'wgpu_pass_stream_ops.js',
  ];

  assert.ok(
    workerLines < 10000,
    `expected wgpu_worker.js to shrink below 10,000 lines, got ${workerLines} lines`
  );
  assert.ok(
    resourceOpsLines >= 800 && resourceOpsLines < 3000,
    `expected slim cohesive wgpu_resource_ops.js (< 3,000 lines), got ${resourceOpsLines} lines`
  );
  assert.ok(
    passDispatchLines >= 800 && passDispatchLines < 3000,
    `expected slim cohesive wgpu_pass_dispatch.js (< 3,000 lines), got ${passDispatchLines} lines`
  );

  let totalResourceLines = resourceOpsLines;
  for (const file of resourceSiblings) {
    const n = readWorkerSource(file).split('\n').length;
    assert.ok(n <= 1500, `expected ${file} <= 1,500 lines, got ${n}`);
    totalResourceLines += n;
  }
  assert.ok(
    totalResourceLines > 2000,
    `expected cohesive wgpu_resource_ops module family, got ${totalResourceLines} total lines`
  );

  let totalPassLines = passDispatchLines;
  for (const file of passSiblings) {
    const n = readWorkerSource(file).split('\n').length;
    assert.ok(n <= 1500, `expected ${file} <= 1,500 lines, got ${n}`);
    totalPassLines += n;
  }
  assert.ok(
    totalPassLines > 2000,
    `expected cohesive wgpu_pass_dispatch module family, got ${totalPassLines} total lines`
  );
});
