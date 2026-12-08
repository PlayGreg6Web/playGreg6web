import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const swapchainMod = require('../web/workers/wgpu_swapchain.js');
const presentSurfaceMod = require('../web/workers/wgpu_present_surface.js');
const resourceOpsMod = require('../web/workers/wgpu_resource_ops.js');
const transcodeMod = require('../web/workers/texture_copy_transcode.js');

const { WgpuSwapchain, MAX_BLIT_BIND_GROUP_CACHE } = swapchainMod;
const {
  WgpuPresentSurface,
  MAX_PENDING_READBACKS,
  resolveSwapchainCopySrcUsage,
  resolveSwapchainTelemetry,
} = presentSurfaceMod;
const {
  WgpuResourceOps,
  BUFFER_USAGE,
  TEXTURE_USAGE,
  BIND_RESOURCE_TYPE,
  MAX_CACHED_VIEWS_PER_TEXTURE,
  MAX_CACHED_BIND_GROUPS,
  MAX_CACHED_BUILTIN_SHADER_MODULES,
} = resourceOpsMod;

function createMockDevice(tag = 'dev-0', { throwOnDestroy = false } = {}) {
  let nextId = 1;
  let lostResolve = null;
  const lost = new Promise((resolve) => {
    lostResolve = resolve;
  });
  const createdTextures = [];
  const createdBuffers = [];
  const createdSamplers = [];
  const createdPipelines = [];
  const createdBindGroups = [];
  const writeBufferCalls = [];
  const submitCalls = [];
  const listeners = new Map();

  const device = {
    tag,
    lost,
    features: new Set(['rg11b10ufloat-renderable', 'float32-filterable']),
    limits: { maxTextureDimension2D: 8192 },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      const set = listeners.get(type);
      if (set) set.delete(fn);
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', deviceTag: tag, id: nextId++, desc };
    },
    createSampler(desc) {
      const s = { kind: 'GPUSampler', deviceTag: tag, id: nextId++, desc };
      createdSamplers.push(s);
      return s;
    },
    createBuffer(desc) {
      const b = {
        kind: 'GPUBuffer',
        deviceTag: tag,
        id: nextId++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        mapAsync: () => Promise.resolve(),
        getMappedRange: () => new ArrayBuffer(Math.max(4, desc.size || 4)),
        unmap() {},
        destroy() {
          this.destroyed = true;
          if (throwOnDestroy) {
            throw new Error('simulated lost buffer destroy error');
          }
        },
      };
      createdBuffers.push(b);
      return b;
    },
    createTexture(desc) {
      const size = desc.size || { width: 1, height: 1, depthOrArrayLayers: 1 };
      const viewDescs = [];
      const tex = {
        kind: 'GPUTexture',
        deviceTag: tag,
        id: nextId++,
        width: size.width,
        height: size.height,
        depthOrArrayLayers: size.depthOrArrayLayers || 1,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1,
        format: desc.format || 'rgba8unorm',
        dimension: desc.dimension || '2d',
        usage: desc.usage || 0,
        viewFormats: desc.viewFormats,
        desc,
        viewDescs,
        destroyed: false,
        createView(viewDesc) {
          viewDescs.push(viewDesc);
          return {
            kind: 'GPUTextureView',
            deviceTag: tag,
            id: nextId++,
            texture: tex,
            viewDesc: viewDesc || null,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
          if (throwOnDestroy) {
            throw new Error('simulated lost texture destroy error');
          }
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createRenderPipeline(desc) {
      const bgl = { kind: 'GPUBindGroupLayout', deviceTag: tag, id: nextId++ };
      const p = {
        kind: 'GPURenderPipeline',
        deviceTag: tag,
        id: nextId++,
        desc,
        getBindGroupLayout: () => bgl,
      };
      createdPipelines.push(p);
      return p;
    },
    createBindGroup(desc) {
      const bg = { kind: 'GPUBindGroup', deviceTag: tag, id: nextId++, desc };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return createMockEncoder();
    },
    queue: {
      writeBuffer(buf, offset, data) {
        writeBufferCalls.push({ buf, offset, byteLength: data ? data.byteLength : 0 });
      },
      submit(cmds) {
        submitCalls.push(cmds);
      },
    },
    triggerLost(info = { reason: 'unknown', message: 'simulated device lost' }) {
      if (lostResolve) lostResolve(info);
    },
  };

  return {
    device,
    createdTextures,
    createdBuffers,
    createdSamplers,
    createdPipelines,
    createdBindGroups,
    writeBufferCalls,
    submitCalls,
  };
}

function createMockCanvasAndContext(
  width = 1920,
  height = 1080,
  { failNextConfigure = false, throwOnUnconfigure = false } = {}
) {
  const canvas = { width, height };
  const configureCalls = [];
  let shouldFailConfigure = failNextConfigure;
  let currentTexture = null;
  let texSeq = 1;

  const makeCanvasTex = () => {
    const tex = {
      kind: 'GPUTexture',
      id: texSeq++,
      width: canvas.width,
      height: canvas.height,
      format: 'bgra8unorm',
      usage: 0x11,
      destroyed: false,
      createView(desc) {
        return {
          kind: 'GPUTextureView',
          id: texSeq++,
          texture: tex,
          desc: desc || null,
          destroyed: false,
        };
      },
      destroy() {
        this.destroyed = true;
      },
    };
    return tex;
  };

  const context = {
    canvas,
    configureCalls,
    setFailNextConfigure(val) {
      shouldFailConfigure = Boolean(val);
    },
    configure(cfg) {
      if (shouldFailConfigure) {
        throw new Error('simulated canvas configure failure');
      }
      configureCalls.push({ ...cfg });
      currentTexture = makeCanvasTex();
    },
    unconfigure() {
      currentTexture = null;
      if (throwOnUnconfigure) {
        throw new Error('simulated unconfigure error on detached canvas');
      }
    },
    getCurrentTexture() {
      if (!currentTexture) currentTexture = makeCanvasTex();
      return currentTexture;
    },
    advanceFrameTexture() {
      currentTexture = makeCanvasTex();
      return currentTexture;
    },
  };
  canvas.getContext = () => context;
  return { canvas, context, configureCalls, makeCanvasTex };
}

function createMockEncoder() {
  const passes = [];
  const copies = [];
  return {
    passes,
    copies,
    beginRenderPass(desc) {
      const p = { desc, pipeline: null, bindGroups: [], draws: 0, ended: false };
      passes.push(p);
      return {
        setPipeline(pipe) {
          p.pipeline = pipe;
        },
        setBindGroup(slot, bg) {
          p.bindGroups.push({ slot, bg });
        },
        draw(count) {
          p.draws += count;
        },
        end() {
          p.ended = true;
        },
      };
    },
    copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
      copies.push({ op: 'copyBufferToBuffer', src, srcOff, dst, dstOff, size });
    },
    copyTextureToBuffer(src, dst, size) {
      copies.push({ op: 'copyTextureToBuffer', src, dst, size });
    },
    copyTextureToTexture(src, dst, size) {
      copies.push({ op: 'copyTextureToTexture', src, dst, size });
    },
    finish() {
      return { kind: 'GPUCommandBuffer', passes, copies };
    },
  };
}

function createMiniProcessor(device, ops) {
  const validationErrors = [];
  let buildSigCalls = 0;

  const proc = {
    device,
    _destroyed: false,
    _deviceLost: false,
    _deviceRecovering: false,
    _deviceGeneration: 1,
    frameCount: 0,
    _decoder: new TextDecoder(),
    buffers: new Map(),
    _bufferMeta: new Map(),
    textures: new Map(),
    textureViews: new Map(),
    _textureMeta: new Map(),
    _textureObjMeta: new WeakMap(),
    _textureViewCache: new WeakMap(),
    _textureViewCacheHits: 0,
    _textureViewCacheMisses: 0,
    samplers: new Map(),
    bindGroups: new Map(),
    _bindGroupKinds: new Map(),
    _bindGroupMeta: new Map(),
    _bindGroupReuseCache: new Map(),
    _bindGroupDeps: new Map(),
    _bindGroupReuseHits: 0,
    _gpuObjectIds: new WeakMap(),
    _nextGpuObjectId: 1,
    _v2BindGroupLayouts: new Map(),
    _v2PipelineLayouts: new Map(),
    shaderModules: new Map(),
    _shaderModuleGenerations: new Map(),
    _nextShaderModuleGen: 0,
    _shaderModuleLru: new Map(),
    _inFlightRangedShaders: new Map(),
    _pendingRangedPipelines: new Map(),
    _rangedShaderCompileQueue: [],
    _rangedShaderCompileQueueGen: 0,
    _rangedShaderCompilePumpTimer: null,
    _rangedShaderCompileActiveTimers: new Set(),
    _rangedShaderCompileMicrotaskPending: false,
    _rangedShaderWaitingForPipelineIdle: false,
    _rangedShaderPipelineYieldStartMs: 0,
    _activeRangedShaderCompiles: 0,
    _cachedBuiltinShaderModules: new Map(),
    _oversizedShaderHashes: new Set(),
    _oversizedWgslFallbacks: 0,
    _materializedShaderCount: 0,
    _deferredShaderCount: 0,
    _liveDeferredRangedShaderCount: 0,
    _maxWgslCompileBytes: 4 * 1024 * 1024,
    _maxGraphicsWgslCompileBytes: 4 * 1024 * 1024,
    _gpuStallWarnMs: 0,
    _captureValidationErrors: true,
    _validationErrorCallbacks: new Set(),
    shaderFallbackRouter: null,
    wgslPackCache: null,
    pipelines: new Map(),
    computePipelines: new Map(),
    _pipelineMeta: new Map(),
    _computePipelineMeta: new Map(),
    _pipelineBindGroupLayouts: new Map(),
    _computePipelineBindGroupLayouts: new Map(),
    _pipelineReflectionGroups: new Map(),
    _computePipelineReflectionGroups: new Map(),
    _shaderReflectionKeys: new Map(),
    _liveBufferBytes: 0,
    _peakBufferBytes: 0,
    _liveTextureBytes: 0,
    _peakTextureBytes: 0,
    _deferredGpuDestroys: [],
    _deferredGpuDestroysSet: new Set(),
    _inFlightDeferredDestroys: new Set(),
    _deferredResourceBytes: new WeakMap(),
    _pendingDeferredDestroyBytes: 0,
    _deferredDestroyCount: 0,
    _deferredHighWaterFlushes: 0,
    _maxDeferredGpuDestroys: 2048,
    _maxDeferredGpuDestroyBytes: 256 * 1024 * 1024,
    _pendingEncoder: null,
    _passCommands: [],
    _frameBegunForIndex: -1,
    _hasPendingUploadCommands: false,
    _promote1DTo2D: true,
    _promoted1DTo2DCount: 0,
    _copyTextureStats: { copied: 0, missing: 0, invalid: 0, noop: 0, batched: 0, transcoded: 0 },
    validationErrors,
    getBuildSigCalls: () => buildSigCalls,
    _recordOpValidationError(op, err) {
      validationErrors.push({ op, err: String(err && err.message ? err.message : err) });
    },
    _isFrameOrBatchActive() {
      return ops.isFrameOrBatchActive(proc);
    },
    _retireOrDestroyGpuResource(res, bytes) {
      return ops.retireOrDestroyGpuResource(proc, res, bytes);
    },
    _decrementDeferredDestroyBytes(res) {
      return ops.decrementDeferredDestroyBytes(proc, res);
    },
    _drainDeferredGpuDestroys(fence, opts) {
      return ops.drainDeferredGpuDestroys(proc, fence, opts);
    },
    _flushAllDeferredGpuDestroysImmediate(seen) {
      return ops.flushAllDeferredGpuDestroysImmediate(proc, seen);
    },
    _getWorkDoneFence() {
      return null;
    },
    _getGpuObjectId(obj) {
      return ops.getGpuObjectId(proc, obj);
    },
    _evictBindGroupReuseKey(k) {
      return ops.evictBindGroupReuseKey(proc, k);
    },
    _invalidateBindGroupReuseFor(depKey, obj) {
      return ops.invalidateBindGroupReuseFor(proc, depKey, obj);
    },
    _buildBindGroupReuseSignature(layout, entries) {
      buildSigCalls += 1;
      return ops.buildBindGroupReuseSignature(proc, layout, entries);
    },
    _isBindGroupCacheEntryLive(cached, layout, entries) {
      return ops.isBindGroupCacheEntryLive(proc, cached, layout, entries);
    },
    _storeBindGroupReuseEntry(sigKey, bg, layout, snap, depKeys) {
      return ops.storeBindGroupReuseEntry(proc, sigKey, bg, layout, snap, depKeys);
    },
    _destroyBufferIfPresent(id) {
      return ops.destroyBufferIfPresent(proc, id);
    },
    _destroyTextureIfPresent(id) {
      return ops.destroyTextureIfPresent(proc, id);
    },
    _normalizeTextureDescriptor(desc) {
      return ops.normalizeTextureDescriptor(proc, desc);
    },
    _createSafeTextureView(tex, viewDesc, texId) {
      return ops.createSafeTextureView(proc, tex, viewDesc, texId);
    },
    _createTrackedTexture(id, desc, was1D) {
      return ops.createTrackedTexture(proc, id, desc, was1D);
    },
    _recordTextureByteAccounting(id, tex, meta) {
      return ops.recordTextureByteAccounting(proc, id, tex, meta);
    },
    _getRenderStateExtension() {
      return proc._renderStateExt || null;
    },
    _pendingAsyncPipelineBindGroupLayout() {
      return null;
    },
    getBindGroupLayout(pipeId, groupIdx) {
      return ops.getBindGroupLayout(proc, pipeId, groupIdx);
    },
    _getBindGroupLayoutEntriesForSynthesis(pipeId, groupIdx) {
      const groups = proc._pipelineReflectionGroups.get(pipeId);
      return groups ? groups[groupIdx] || null : null;
    },
    synthesizeFallbackSamplerEntries() {
      return null;
    },
    _invalidateSpecializedBindGroupsFor() {},
    _invalidateSpecializedPipelinesFor() {},
    _resolveShaderPayload(id, stage, rawCode, trimmed, hashOnlyHex) {
      return ops.resolveShaderPayload(proc, id, stage, rawCode, trimmed, hashOnlyHex);
    },
    _compileShaderModuleEntry(id, entry, allowDirect) {
      return ops.compileShaderModuleEntry(proc, id, entry, allowDirect);
    },
    _registerShaderModuleWithPipelineCache() {},
    _recordOversizedShaderHash(h) {
      return ops.recordOversizedShaderHash(proc, h);
    },
    _onRangedShaderSettled(id, ok) {
      return ops.onRangedShaderSettled(proc, id, ok);
    },
  };
  return proc;
}

function makeCreateBufferPacket(id, usage, byteSize) {
  const buf = new ArrayBuffer(16);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, usage, true);
  view.setBigUint64(8, BigInt(byteSize), true);
  return view;
}

function makeWriteBufferPacket(id, dstOffset, bytes) {
  const buf = new ArrayBuffer(16 + bytes.byteLength);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, dstOffset, true);
  view.setUint32(8, bytes.byteLength, true);
  new Uint8Array(buf, 16).set(bytes);
  return view;
}

function makeCreateTexture2Packet(id, width, height, depthOrLayers, mips, usage, dimCode, fmtCode) {
  const buf = new ArrayBuffer(40);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, width, true);
  view.setUint32(8, height, true);
  view.setUint32(12, depthOrLayers, true);
  view.setUint32(16, mips, true);
  view.setUint32(20, 1, true);
  view.setUint32(24, usage, true);
  view.setUint8(28, dimCode);
  view.setUint8(29, fmtCode);
  view.setUint8(30, 0);
  return view;
}

function makeCreateSamplerPacket(id, magFilter = 1, minFilter = 1) {
  const buf = new ArrayBuffer(32);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, 0, true);
  view.setUint32(8, 0, true);
  view.setUint32(12, 0, true);
  view.setUint32(16, magFilter, true);
  view.setUint32(20, minFilter, true);
  view.setUint32(24, 0, true);
  view.setUint32(28, 1, true);
  return view;
}

function makeCreateBindGroupPacket(id, pipelineId, groupIndex, entries) {
  const buf = new ArrayBuffer(16 + entries.length * 32);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, pipelineId, true);
  view.setUint32(8, groupIndex, true);
  view.setUint32(12, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const off = 16 + i * 32;
    const e = entries[i];
    view.setUint32(off, e.binding, true);
    view.setUint32(off + 4, e.type, true);
    view.setUint32(off + 8, e.resourceId, true);
    view.setBigUint64(off + 16, BigInt(e.offset || 0), true);
    view.setBigUint64(off + 24, BigInt(e.size || 0), true);
  }
  return view;
}

function makeCreateShaderPacket(id, stage, wgsl) {
  const encoded = new TextEncoder().encode(wgsl);
  const buf = new ArrayBuffer(16 + encoded.byteLength);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, stage, true);
  view.setUint32(8, encoded.byteLength, true);
  new Uint8Array(buf, 16).set(encoded);
  return view;
}

// =============================================================================
// 1. Sustained 60 FPS present cadence & zero-alloc hot paths
// =============================================================================

test('3D sustained 60 FPS present cadence: zero-alloc descriptors, telemetry, HDR tonemap blit, and empty readback fast path', () => {
  let clockMs = 1000;
  const mock = createMockDevice('dev-60fps');
  const env = createMockCanvasAndContext(1920, 1080);

  const swapchain = new WgpuSwapchain({
    canvas: env.canvas,
    device: mock.device,
    context: env.context,
    format: 'bgra8unorm',
    streamFormat: 'rgba16float',
    toneMapMode: 'aces',
    exposure: 1.0,
    applySrgbEncode: true,
    frameIntervalUs: 16667,
    nowFn: () => clockMs,
  });
  swapchain.configure({ width: 1920, height: 1080 });

  const surface = new WgpuPresentSurface({
    device: mock.device,
    ctx: env.context,
    canvas: env.canvas,
    swapchain,
    format: 'bgra8unorm',
    width: 1920,
    height: 1080,
  });

  const targetOut = {};
  const telOut = {};
  const statsOut = { viewFormats: [] };
  const initialViewFormatsRef = statsOut.viewFormats;
  const initialReadbacksArr = surface._recordedReadbacks;

  let firstRpDesc = null;
  let firstBlitPassDesc = null;

  const FRAMES = 2000;
  for (let i = 0; i < FRAMES; i += 1) {
    clockMs += 16.6666667;
    env.context.advanceFrameTexture();

    const acquired = surface.acquirePresentTarget(null, null, targetOut);
    assert.strictEqual(acquired, targetOut);
    assert.equal(acquired.useSwapchainBlitFallback, true);
    assert.strictEqual(acquired.swapchainTexture, swapchain.intermediateTexture);

    const rpDesc = swapchain.acquireRenderPassDescriptor({
      loadOp: 'clear',
      depthLoadOp: 'clear',
    });
    if (i === 0) {
      firstRpDesc = rpDesc;
    } else {
      assert.strictEqual(rpDesc, firstRpDesc, 'render pass descriptor shell must be reused');
    }

    const enc = createMockEncoder();
    const blitted = surface.encodeBlitIfNeeded(enc, acquired.canvasView, swapchain);
    assert.equal(blitted, true);
    if (i === 0) {
      firstBlitPassDesc = enc.passes[0].desc;
    } else {
      assert.strictEqual(enc.passes[0].desc, firstBlitPassDesc, 'blit pass descriptor shell reused');
    }

    swapchain.recordFramePresented({ timestampMs: clockMs, hasVisibleContent: true });

    // Empty readback flush must NOT allocate a new [] array each frame
    surface.startRecordedReadbacks(surface, true);
    assert.strictEqual(surface._recordedReadbacks, initialReadbacksArr);

    // Zero-alloc 60 Hz telemetry reads
    const tel = resolveSwapchainTelemetry(surface, null, telOut);
    assert.strictEqual(tel, telOut);
    assert.equal(tel.blitCount, i + 1);
    assert.equal(tel.usesBlitFallback, true);

    const st = swapchain.getStats(statsOut);
    assert.strictEqual(st, statsOut);
    assert.strictEqual(st.viewFormats, initialViewFormatsRef);
  }

  // Exact steady-state metrics across 2,000 frames: 1 uniform upload, 1 blit pipeline, 1 bind group
  assert.equal(swapchain.presentCount, FRAMES);
  assert.equal(swapchain.blitCount, FRAMES);
  assert.equal(swapchain.toneMapBlitCount, FRAMES);
  assert.equal(swapchain.toneMapUniformUploads, 1, 'uniform buffer written once when params unchanged');
  assert.equal(swapchain.droppedFrameCount, 0);
  assert.equal(swapchain.fps30ComplianceRate, 1);
  assert.ok(Math.abs(swapchain.getStats().fps - 60) < 0.5);
  assert.equal(mock.createdPipelines.length, 1);
  assert.equal(mock.createdBindGroups.length, 1);
  assert.equal(surface.getStats().blitCount, FRAMES);

  // encodeBlitIfNeeded must NOT increment blitCount when blitToCanvasIfNeeded returns false
  const badEnc = createMockEncoder();
  assert.equal(surface.encodeBlitIfNeeded(badEnc, { destroyed: true }, swapchain), false);
  assert.equal(surface.getStats().blitCount, FRAMES);

  // resolveSwapchainCopySrcUsage returns frozen cached object when GPUTextureUsage is present
  const prevGtu = globalThis.GPUTextureUsage;
  try {
    globalThis.GPUTextureUsage = { COPY_SRC: 0x01, RENDER_ATTACHMENT: 0x10 };
    const u1 = resolveSwapchainCopySrcUsage();
    const u2 = resolveSwapchainCopySrcUsage();
    assert.strictEqual(u1, u2);
    assert.ok(Object.isFrozen(u1));
  } finally {
    if (prevGtu === undefined) delete globalThis.GPUTextureUsage;
    else globalThis.GPUTextureUsage = prevGtu;
  }

  surface.destroy();
  swapchain.destroy();
});

// =============================================================================
// 2. Safe resize, rollback, drift detection, lossless color/alpha, & bounded LRU blit cache
// =============================================================================

test('WgpuSwapchain & WgpuPresentSurface: safe resize rollback, external canvas drift, alphaMode forwarding, and bounded LRU blit cache', () => {
  const mock = createMockDevice('dev-resize');
  const env = createMockCanvasAndContext(1280, 720);

  const swapchain = new WgpuSwapchain({
    canvas: env.canvas,
    device: mock.device,
    context: env.context,
    format: 'bgra8unorm',
    alphaMode: 'opaque',
  });
  swapchain.configure({ width: 1280, height: 720 });
  assert.equal(env.canvas.width, 1280);
  assert.equal(env.canvas.height, 720);

  // 1. Failed configure() must roll back BOTH internal state AND canvas.width/canvas.height
  env.context.setFailNextConfigure(true);
  try {
    assert.throws(
      () =>
        swapchain.configure({
          width: 3840,
          height: 2160,
          alphaMode: 'premultiplied',
          depthFormat: 'depth32float',
        }),
      /simulated canvas configure failure/
    );
  } finally {
    env.context.setFailNextConfigure(false);
  }
  assert.equal(swapchain.width, 1280);
  assert.equal(swapchain.height, 720);
  assert.equal(swapchain.alphaMode, 'opaque');
  assert.equal(swapchain.depthFormat, 'depth24plus');
  assert.equal(env.canvas.width, 1280, 'canvas.width rolled back on failed configure');
  assert.equal(env.canvas.height, 720, 'canvas.height rolled back on failed configure');

  // 2. External canvas dimension drift must trigger reconfigure on resize() instead of skipping
  const reconfigBeforeDrift = swapchain.reconfigureCount;
  env.canvas.width = 640;
  env.canvas.height = 360;
  assert.equal(swapchain.resize(1280, 720), true);
  assert.equal(swapchain.reconfigureCount, reconfigBeforeDrift + 1);
  assert.equal(env.canvas.width, 1280);
  assert.equal(env.canvas.height, 720);

  // 3. WgpuPresentSurface.configure forwards alphaMode='premultiplied' & lossless 4K resize
  let rtInvalidations = 0;
  const fakeRtPool = {
    isDestroyed: false,
    invalidateAll() {
      rtInvalidations += 1;
      return 3;
    },
  };
  const surface = new WgpuPresentSurface({
    device: mock.device,
    ctx: env.context,
    canvas: env.canvas,
    swapchain,
    format: 'bgra8unorm',
    alphaMode: 'premultiplied',
    width: 1920,
    height: 1080,
  });
  const cfgRes = surface.configure({
    width: 3840,
    height: 2160,
    alphaMode: 'premultiplied',
  });
  assert.equal(cfgRes.configured, true);
  assert.equal(swapchain.alphaMode, 'premultiplied', 'exact alpha composition preserved');
  assert.equal(swapchain.width, 3840, 'lossless 4K width preserved without downscaling');
  assert.equal(swapchain.height, 2160, 'lossless 4K height preserved without downscaling');

  // Invalid / zero / NaN resize on WgpuPresentSurface safely no-ops without invalidating rtPool
  const resCountBefore = surface.getStats().resizeCount;
  const noopRes = surface.resize(0, -10, { rtPool: fakeRtPool });
  assert.equal(noopRes.resizedCanvas, false);
  assert.equal(noopRes.invalidatedRenderTargets, 0);
  assert.equal(rtInvalidations, 0);
  assert.equal(surface.getStats().resizeCount, resCountBefore);

  // 4. Bounded true-LRU blit bind-group cache & O(1) invalidateBlitSourceView()
  swapchain.configureForStreamFormat('rgb10a2unorm');
  swapchain.setToneMapOptions({ mode: 'none', exposure: 1.0, applySrgbEncode: false });
  const views = [];
  for (let i = 0; i < MAX_BLIT_BIND_GROUP_CACHE + 4; i += 1) {
    views.push({ kind: 'GPUTextureView', id: `ext-view-${i}`, destroyed: false });
  }
  const enc = createMockEncoder();
  // Insert views 0..7 (fills cache to capacity = 8)
  for (let i = 0; i < MAX_BLIT_BIND_GROUP_CACHE; i += 1) {
    assert.equal(swapchain.blitToCanvas(enc, views[i]), true);
  }
  assert.equal(swapchain._blitBindGroupCacheCount, MAX_BLIT_BIND_GROUP_CACHE);

  // Touch view[0] so it becomes most-recently-used before inserting view[8]
  const bgCountBeforeTouch = mock.createdBindGroups.length;
  assert.equal(swapchain.blitToCanvas(enc, views[0]), true);
  assert.equal(mock.createdBindGroups.length, bgCountBeforeTouch, 'views[0] hit cache');

  // Insert views[8]: should evict views[1] (oldest LRU), keeping views[0] resident!
  assert.equal(swapchain.blitToCanvas(enc, views[8]), true);
  assert.equal(swapchain._blitBindGroupCacheCount, MAX_BLIT_BIND_GROUP_CACHE);
  assert.equal(swapchain._blitBindGroupCache.has(views[0]), true, 'hot LRU views[0] retained');
  assert.equal(swapchain._blitBindGroupCache.has(views[1]), false, 'coldest views[1] evicted');

  // Explicit O(1) invalidation when external views are destroyed
  assert.equal(swapchain.invalidateBlitSourceView(views[0]), true);
  assert.equal(swapchain._blitBindGroupCache.has(views[0]), false);
  assert.equal(swapchain._blitBindGroupCacheCount, MAX_BLIT_BIND_GROUP_CACHE - 1);
  assert.strictEqual(swapchain._blitBindGroupEntry0.resource, views[8]);
  assert.equal(swapchain.invalidateBlitSourceView(views[8]), true);
  assert.equal(swapchain._blitBindGroupCache.has(views[8]), false);
  assert.equal(swapchain._blitBindGroupEntry0.resource, null);

  // Destroyed view returns false cleanly without recording a pass
  views[2].destroyed = true;
  const passesBeforeDestroyed = enc.passes.length;
  assert.equal(swapchain.blitToCanvas(enc, views[2]), false);
  assert.equal(enc.passes.length, passesBeforeDestroyed);

  surface.destroy();
  swapchain.destroy();
});

// =============================================================================
// 3. WgpuResourceOps: 3D resource churn, zero-alloc bind-group hits, & complete teardown
// =============================================================================

test('WgpuResourceOps: zero-alloc bind-group cache hits, true LRU, frozen view descs, and immediate DESTROY_RESOURCE cleanup', () => {
  const mock = createMockDevice('dev-resops');
  const ops = new WgpuResourceOps();
  const proc = createMiniProcessor(mock.device, ops);

  // Register a mock pipeline with a depth-only texture binding + buffer + sampler
  const layout = { kind: 'GPUBindGroupLayout', id: 1 };
  proc.pipelines.set(100, {
    kind: 'GPURenderPipeline',
    getBindGroupLayout: () => layout,
  });
  proc._pipelineReflectionGroups.set(100, [
    {
      entries: [
        { binding: 0, buffer: { type: 'uniform' } },
        { binding: 1, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 2, sampler: { type: 'filtering' } },
      ],
    },
  ]);

  // Create buffer (1), combined depth24plus-stencil8 texture (2, fmtCode=47), sampler (3)
  ops.handleCreateBuffer(proc, makeCreateBufferPacket(1, BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST, 256), 0);
  ops.handleCreateTexture2(
    proc,
    makeCreateTexture2Packet(2, 512, 512, 1, 1, TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.RENDER_ATTACHMENT, 1, 47),
    0
  );
  ops.handleCreateSampler(proc, makeCreateSamplerPacket(3, 1, 1), 0);

  const buf1 = proc.buffers.get(1);
  const tex2 = proc.textures.get(2);
  const smp3 = proc.samplers.get(3);

  // WriteBuffer skips zero-length writes and destroyed buffers safely
  const writesBefore = mock.writeBufferCalls.length;
  ops.handleWriteBuffer(proc, makeWriteBufferPacket(1, 0, new Uint8Array(0)), 0, 16);
  assert.equal(mock.writeBufferCalls.length, writesBefore);
  ops.handleWriteBuffer(proc, makeWriteBufferPacket(1, 0, new Uint8Array(16)), 0, 32);
  assert.equal(mock.writeBufferCalls.length, writesBefore + 1);

  // First CreateBindGroup: cache miss -> calls _buildBindGroupReuseSignature once and creates 1 GPUBindGroup
  const bgPacket10 = makeCreateBindGroupPacket(10, 100, 0, [
    { binding: 0, type: BIND_RESOURCE_TYPE.BUFFER, resourceId: 1, offset: 0, size: 256 },
    { binding: 1, type: BIND_RESOURCE_TYPE.TEXTURE_VIEW, resourceId: 2 },
    { binding: 2, type: BIND_RESOURCE_TYPE.SAMPLER, resourceId: 3 },
  ]);
  ops.handleCreateBindGroup(proc, bgPacket10, 0, bgPacket10.byteLength);
  assert.equal(mock.createdBindGroups.length, 1);
  assert.equal(proc.getBuildSigCalls(), 1);
  assert.equal(proc._bindGroupReuseCache.size, 1);

  // 200 repeated identical CreateBindGroup calls hit cache with ZERO _buildBindGroupReuseSignature allocations
  for (let i = 0; i < 200; i += 1) {
    const pkt = makeCreateBindGroupPacket(11 + (i % 4), 100, 0, [
      { binding: 0, type: BIND_RESOURCE_TYPE.BUFFER, resourceId: 1, offset: 0, size: 256 },
      { binding: 1, type: BIND_RESOURCE_TYPE.TEXTURE_VIEW, resourceId: 2 },
      { binding: 2, type: BIND_RESOURCE_TYPE.SAMPLER, resourceId: 3 },
    ]);
    ops.handleCreateBindGroup(proc, pkt, 0, pkt.byteLength);
  }
  assert.equal(mock.createdBindGroups.length, 1, 'all 200 identical bind groups reused');
  assert.equal(proc.getBuildSigCalls(), 1, 'zero snapshot signature builds on cache hits');
  assert.equal(proc._bindGroupReuseHits, 200);

  // Destroy sampler (3): must prune sampler reference from _bindGroupMeta and invalidate _bindGroupReuseCache
  ops.handleDestroyResource(proc, 3);
  assert.equal(proc.samplers.has(3), false);
  assert.equal(proc._bindGroupReuseCache.size, 0);
  const bg10MetaAfterSmp = proc._bindGroupMeta.get(10);
  assert.ok(bg10MetaAfterSmp);
  assert.equal(
    bg10MetaAfterSmp.entries.some((e) => e.resource === smp3),
    false,
    'destroyed sampler must be pruned from _bindGroupMeta'
  );

  // Destroy buffer (1) and texture (2): all strong references immediately pruned
  ops.handleDestroyResource(proc, 1);
  ops.handleDestroyResource(proc, 2);
  assert.equal(buf1.destroyed, true);
  assert.equal(tex2.destroyed, true);
  assert.equal(proc._textureViewCache.has(tex2), false);
  assert.equal(
    bg10MetaAfterSmp.entries.some((e) => e.resource && (e.resource === buf1 || e.resource.buffer === buf1)),
    false,
    'destroyed buffer pruned from _bindGroupMeta'
  );
  assert.equal(
    bg10MetaAfterSmp.entries.some((e) => e.resource && (e.resource === tex2 || e.resource.texture === tex2)),
    false,
    'destroyed texture & views pruned from _bindGroupMeta'
  );

  // WriteBuffer to a destroyed buffer is silently ignored (no WebGPU validation error)
  proc.buffers.set(999, buf1);
  const writesBeforeDestroyed = mock.writeBufferCalls.length;
  ops.handleWriteBuffer(proc, makeWriteBufferPacket(999, 0, new Uint8Array(16)), 0, 32);
  assert.equal(mock.writeBufferCalls.length, writesBeforeDestroyed);
  proc.buffers.delete(999);

  // Verify _textureViewCache LRU recency & dead-view purging before eviction
  const texLru = mock.device.createTexture({
    size: { width: 64, height: 64, depthOrArrayLayers: 64 },
    format: 'rgba8unorm',
    usage: TEXTURE_USAGE.TEXTURE_BINDING,
    dimension: '2d',
  });
  const firstView = ops.createSafeTextureView(proc, texLru, { baseArrayLayer: 0, arrayLayerCount: 1 }, 50);
  for (let l = 1; l < MAX_CACHED_VIEWS_PER_TEXTURE; l += 1) {
    ops.createSafeTextureView(proc, texLru, { baseArrayLayer: l, arrayLayerCount: 1 }, 50);
  }
  // Touch layer 0 so it becomes MRU, then insert layer 32 -> layer 1 evicted, layer 0 kept!
  assert.strictEqual(
    ops.createSafeTextureView(proc, texLru, { baseArrayLayer: 0, arrayLayerCount: 1 }, 50),
    firstView
  );
  ops.createSafeTextureView(proc, texLru, { baseArrayLayer: MAX_CACHED_VIEWS_PER_TEXTURE, arrayLayerCount: 1 }, 50);
  assert.equal(proc._textureViewCache.get(texLru).size, MAX_CACHED_VIEWS_PER_TEXTURE);
  assert.strictEqual(
    ops.createSafeTextureView(proc, texLru, { baseArrayLayer: 0, arrayLayerCount: 1 }, 50),
    firstView,
    'hot LRU texture view preserved'
  );

  // Overwriting a large fragment shader releases its previous _interstageCodeLru entry cleanly
  const bigFs = `@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n${'// padding\n'.repeat(300)}`;
  const pktFs = makeCreateShaderPacket(500, 1, bigFs);
  ops.handleCreateShaderModule(proc, pktFs, 0, pktFs.byteLength);
  assert.ok(proc._interstageCodeLru && proc._interstageCodeLru.has(500));
  assert.ok(proc._interstageCodeBytes > 0);
  const pktCs = makeCreateShaderPacket(500, 2, '@compute @workgroup_size(1) fn cs_main() {}');
  ops.handleCreateShaderModule(proc, pktCs, 0, pktCs.byteLength);
  assert.equal(proc._interstageCodeLru.has(500), false, 'overwritten shader evicted from _interstageCodeLru');
  assert.equal(proc._interstageCodeBytes, 0);

  // _cachedBuiltinShaderModules stays bounded at MAX_CACHED_BUILTIN_SHADER_MODULES
  for (let i = 0; i < MAX_CACHED_BUILTIN_SHADER_MODULES + 10; i += 1) {
    ops.compileShaderModuleEntry(
      proc,
      1000 + i,
      {
        module: null,
        stage: 0,
        code: `@vertex fn vs_${i}() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }`,
        codeLen: 64,
        source: 'builtin',
      },
      false
    );
  }
  assert.equal(proc._cachedBuiltinShaderModules.size, MAX_CACHED_BUILTIN_SHADER_MODULES);

  // Transcode scratch pool reclaimed cleanly on trimTransientMemory and onMemoryPressure('critical')
  proc._transcodeScratchPool = transcodeMod.createTextureCopyTranscodeScratchPool();
  const scratchBuf1 = proc._transcodeScratchPool.acquire(mock.device, 8192).buffer;
  assert.ok(scratchBuf1);
  assert.equal(proc._transcodeScratchPool.getStats().entries, 1);
  ops.trimTransientMemory(proc);
  assert.equal(proc._transcodeScratchPool.getStats().entries, 0);
  assert.equal(scratchBuf1.destroyed, true);

  const scratchBuf2 = proc._transcodeScratchPool.acquire(mock.device, 16384).buffer;
  const mpRes = ops.onMemoryPressure(proc, 'critical');
  assert.ok(mpRes.bytesReclaimed >= 16384);
  assert.equal(proc._transcodeScratchPool.getStats().entries, 0);
  assert.equal(scratchBuf2.destroyed, true);

  // _bindGroupReuseCache stays strictly bounded at MAX_CACHED_BIND_GROUPS under heavy 3D churn
  const churnBufs = [];
  for (let i = 0; i < MAX_CACHED_BIND_GROUPS + 20; i += 1) {
    const bufId = 5000 + i;
    ops.handleCreateBuffer(proc, makeCreateBufferPacket(bufId, BUFFER_USAGE.UNIFORM, 64), 0);
    churnBufs.push(bufId);
    const pkt = makeCreateBindGroupPacket(6000 + i, 100, 0, [
      { binding: 0, type: BIND_RESOURCE_TYPE.BUFFER, resourceId: bufId, offset: 0, size: 64 },
    ]);
    ops.handleCreateBindGroup(proc, pkt, 0, pkt.byteLength);
  }
  assert.equal(proc._bindGroupReuseCache.size, MAX_CACHED_BIND_GROUPS);
});

// =============================================================================
// 4. Synchronous onDeviceLost(), reset(), recovery, & throwing teardown across all 3 modules
// =============================================================================

test('onDeviceLost(), reset(), recover(), and throwing destroy() release all GPU references cleanly across all 3 modules', async () => {
  // --- A. WgpuSwapchain ---
  const d0 = createMockDevice('lost-dev-0', { throwOnDestroy: true });
  const d1 = createMockDevice('rec-dev-1');
  const env = createMockCanvasAndContext(1920, 1080, { throwOnUnconfigure: true });

  const swapchain = new WgpuSwapchain({
    canvas: env.canvas,
    device: d0.device,
    context: env.context,
    format: 'bgra8unorm',
    streamFormat: 'rgba16float',
    toneMapMode: 'aces',
    applySrgbEncode: true,
  });
  swapchain.configure({ width: 1920, height: 1080 });
  const enc0 = createMockEncoder();
  assert.equal(swapchain.present(enc0, undefined, { hasVisibleContent: true }), true);
  assert.ok(swapchain.depthTexture);
  assert.ok(swapchain.intermediateTexture);
  assert.ok(swapchain._toneMapUniformBuffer);

  // reset() clears transient view & blit bind-group references while keeping configured device
  swapchain.reset();
  assert.equal(swapchain._cachedCurrentTexture, null);
  assert.equal(swapchain._cachedCurrentTextureView, null);
  assert.equal(swapchain._blitColorAttachment.view, null);
  assert.equal(swapchain._toneMapBindGroup, null);
  assert.equal(swapchain._toneMapBindGroupCache.size, 0);
  assert.equal(swapchain.isConfigured, true);

  // Present once more then trigger synchronous onDeviceLost()
  assert.equal(swapchain.present(createMockEncoder(), undefined, { hasVisibleContent: true }), true);
  let lostCallbacksFired = 0;
  swapchain.attachDeviceLostHandler(() => {
    throw new Error('user callback failure must be isolated');
  });
  swapchain.attachDeviceLostHandler(() => {
    lostCallbacksFired += 1;
  });

  const depthBeforeLost = swapchain.depthTexture;
  const interBeforeLost = swapchain.intermediateTexture;
  const uboBeforeLost = swapchain._toneMapUniformBuffer;

  assert.equal(swapchain.onDeviceLost({ reason: 'unknown', message: 'sync lost' }), true);
  assert.equal(swapchain.onDeviceLost({ reason: 'unknown', message: 'duplicate lost' }), false);
  assert.equal(swapchain.isDeviceLost, true);
  assert.equal(lostCallbacksFired, 1);
  assert.equal(depthBeforeLost.destroyed, true);
  assert.equal(interBeforeLost.destroyed, true);
  assert.equal(uboBeforeLost.destroyed, true);
  assert.equal(swapchain.depthTexture, null);
  assert.equal(swapchain.intermediateTexture, null);
  assert.equal(swapchain._toneMapUniformBuffer, null);
  assert.equal(swapchain._appliedConfig.device, null);

  // Later device.lost promise resolution for the same device must NOT double-fire callbacks
  d0.device.triggerLost({ reason: 'destroyed', message: 'async lost' });
  await Promise.resolve();
  assert.equal(lostCallbacksFired, 1);

  // Recover with d1 and verify fresh presentation succeeds
  const recInfo = swapchain.recover(d1.device);
  assert.equal(recInfo.isDeviceLost, false);
  assert.equal(swapchain.present(createMockEncoder(), undefined, { hasVisibleContent: true }), true);
  assert.equal(swapchain.depthTexture.deviceTag, 'rec-dev-1');
  assert.equal(swapchain.intermediateTexture.deviceTag, 'rec-dev-1');

  // destroy() must tolerate throwing unconfigure() and STILL null every GPU ref
  assert.doesNotThrow(() => swapchain.destroy());
  assert.equal(swapchain.isDestroyed, true);
  assert.equal(swapchain.device, null);
  assert.equal(swapchain.context, null);
  assert.equal(swapchain.canvas, null);

  // --- B. WgpuPresentSurface ---
  const d2 = createMockDevice('surf-dev');
  const env2 = createMockCanvasAndContext(1280, 720);
  const ownedSwap = new WgpuSwapchain({
    canvas: env2.canvas,
    device: d2.device,
    context: env2.context,
    format: 'bgra8unorm',
  });
  ownedSwap.configure({ width: 1280, height: 720 });

  const surface = new WgpuPresentSurface({
    device: d2.device,
    ctx: env2.context,
    canvas: env2.canvas,
    swapchain: ownedSwap,
    ownsSwapchain: true,
    format: 'bgra8unorm',
  });

  // Bound pending readbacks to MAX_PENDING_READBACKS and skip destroyed source buffers
  const fakeHost = {
    device: d2.device,
    buffers: new Map([[1, d2.device.createBuffer({ size: 64, usage: BUFFER_USAGE.COPY_SRC })]]),
    textures: new Map(),
    _recordedReadbacks: [],
    readbackStats: { requested: 0, delivered: 0, failed: 0, bytes: 0 },
    _guestMemory: new ArrayBuffer(64),
  };
  const pc = { encoder: createMockEncoder(), endPass() {} };
  for (let i = 0; i < MAX_PENDING_READBACKS + 5; i += 1) {
    surface.recordReadbackCopy(fakeHost, pc, {
      kind: 'buffer',
      seq: i,
      bufferId: 1,
      srcOffset: 0,
      size: 16,
      dstAddr: 0,
      doneAddr: 0,
    });
  }
  assert.equal(fakeHost._recordedReadbacks.length, MAX_PENDING_READBACKS);
  // #2419: an evicted read-back still advances its completion counter (as a failed one).
  assert.equal(new Uint32Array(fakeHost._guestMemory, 0, 1)[0], 5);
  assert.equal(fakeHost.readbackStats.failed, 5);
  assert.equal(fakeHost.readbackStats.evicted, 5);

  // Populate probe buffer + scratch refs and call onDeviceLost()
  const probeBuf = surface.ensureSwapchainProbeBuffer(surface);
  assert.ok(probeBuf);
  surface._probeCopySrcScratch.texture = env2.context.getCurrentTexture();
  surface._probeCopyDstScratch.buffer = probeBuf;

  surface.onDeviceLost();
  assert.equal(probeBuf.destroyed, true);
  assert.equal(surface._swapchainProbeBuffer, null);
  assert.equal(surface._probeCopySrcScratch.texture, null);
  assert.equal(surface._probeCopyDstScratch.buffer, null);
  assert.equal(ownedSwap.isDeviceLost, true, 'owned swapchain notified on surface.onDeviceLost()');

  // Worker-hosted delegation mode: onDeviceLost(fakeHost) also clears surface's own scratch refs
  surface._probeCopySrcScratch.texture = env2.context.getCurrentTexture();
  surface.onDeviceLost(fakeHost);
  assert.equal(fakeHost._recordedReadbacks.length, 0);
  assert.equal(surface._probeCopySrcScratch.texture, null);

  surface.destroy();
  assert.equal(surface.isDestroyed, true);
  assert.equal(ownedSwap.isDestroyed, true);
  const afterDestroyTarget = surface.acquirePresentTarget(env2.context, surface, {});
  assert.equal(afterDestroyTarget.canvasView, null);
  assert.equal(afterDestroyTarget.swapchainView, null);

  // --- C. WgpuResourceOps ---
  const d3 = createMockDevice('ops-dev');
  const ops = new WgpuResourceOps();
  const proc = createMiniProcessor(d3.device, ops);
  ops.handleCreateBuffer(proc, makeCreateBufferPacket(1, BUFFER_USAGE.UNIFORM, 64), 0);
  ops.handleCreateTexture2(
    proc,
    makeCreateTexture2Packet(2, 64, 64, 1, 1, TEXTURE_USAGE.TEXTURE_BINDING, 1, 22),
    0
  );
  proc._transcodeScratchPool = transcodeMod.createTextureCopyTranscodeScratchPool();
  const tBuf = proc._transcodeScratchPool.acquire(d3.device, 4096).buffer;
  ops.recordQueuedCopyTexture(proc.textures.get(2));
  ops._fallbackWriteScratch = new Uint8Array(1024);

  ops.onDeviceLost(proc);
  assert.equal(ops._fallbackWriteScratch, null);
  assert.equal(ops._queuedCopyTextures.size, 0);
  assert.equal(proc._bindGroupReuseCache.size, 0);
  assert.equal(proc._transcodeScratchPool.getStats().entries, 0);
  assert.equal(tBuf.destroyed, true);

  ops.reset(proc);
  assert.equal(ops.isDestroyed, false);
  ops.destroy(proc);
  assert.equal(ops.isDestroyed, true);
  assert.doesNotThrow(() => ops.destroy(proc));
});

// =============================================================================
// 5. Dual classic Web Worker (importScripts + globalThis.PlayGta6*) & Node CJS parity
// =============================================================================

test('Classic Web Worker VM importScripts loads all 3 modules twice with zero lexical leaks and exact Node CJS export parity', () => {
  const files = [
    { name: 'wgpu_swapchain.js', globalName: 'PlayGta6WgpuSwapchain', cjs: swapchainMod },
    { name: 'wgpu_present_surface.js', globalName: 'PlayGta6WgpuPresentSurface', cjs: presentSurfaceMod },
    { name: 'wgpu_resource_ops.js', globalName: 'PlayGta6WgpuResourceOps', cjs: resourceOpsMod },
  ];

  const sandbox = {
    console,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Array,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Uint8ClampedArray,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigInt,
    Math,
    Number,
    Object,
    String,
    Boolean,
    Promise,
    Date,
    Error,
    TypeError,
    RangeError,
    TextDecoder,
    TextEncoder,
    performance: { now: () => 42 },
    setTimeout,
    clearTimeout,
    GPUTextureUsage: { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 },
    GPUBufferUsage: { MAP_READ: 0x01, COPY_SRC: 0x04, COPY_DST: 0x08, UNIFORM: 0x40, STORAGE: 0x80 },
    GPUMapMode: { READ: 0x01 },
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.importScripts = (...paths) => {
    for (const rel of paths) {
      const fullPath = path.join(WORKERS_DIR, rel.replace(/^\.\//, ''));
      const src = readFileSync(fullPath, 'utf8');
      vm.runInContext(src, ctx, { filename: fullPath });
    }
  };
  const ctx = vm.createContext(sandbox);

  const initialKeys = new Set(Object.keys(sandbox));

  // Load each module twice via importScripts to guarantee zero top-level const/let/class leaks
  for (const pass of [1, 2]) {
    for (const f of files) {
      sandbox.importScripts(`./${f.name}`);
      assert.ok(
        sandbox[f.globalName] && typeof sandbox[f.globalName] === 'object',
        `pass ${pass}: globalThis.${f.globalName} must be defined`
      );
    }
  }

  const expectedGlobals = new Set([
    ...files.map((f) => f.globalName),
    'PlayGta6SrgbStorageViewPolicy',
    'PlayGta6WgpuAuxPoolTrimmer',
    'PlayGta6WgpuResourceMemoryOps',
    'PlayGta6WgpuResourceShaderQueueOps',
    'PlayGta6WgpuResourceShaderCompileOps',
    'PlayGta6WgpuResourcePipelineBindGroupOps',
    'PlayGta6WgpuResourceTextureOps',
    'PlayGta6WgpuResourceDetileCopyOps',
  ]);
  for (const key of Object.keys(sandbox)) {
    if (!initialKeys.has(key)) {
      assert.ok(expectedGlobals.has(key), `unexpected leaked global in classic worker VM: ${key}`);
    }
  }

  // Exact export key parity between classic Web Worker globalThis.PlayGta6* and Node CommonJS module.exports
  for (const f of files) {
    const workerKeys = Object.keys(sandbox[f.globalName]).sort();
    const cjsKeys = Object.keys(f.cjs).sort();
    assert.deepEqual(workerKeys, cjsKeys, `export key mismatch for ${f.name}`);
  }

  // Exercise Worker-VM constructors end-to-end
  const mock = createMockDevice('vm-dev');
  const env = createMockCanvasAndContext(1280, 720);
  const vmSwap = new sandbox.PlayGta6WgpuSwapchain.WgpuSwapchain({
    canvas: env.canvas,
    device: mock.device,
    context: env.context,
    format: 'bgra8unorm',
  });
  vmSwap.configure({ width: 1280, height: 720 });
  const vmSurf = new sandbox.PlayGta6WgpuPresentSurface.WgpuPresentSurface({
    device: mock.device,
    ctx: env.context,
    canvas: env.canvas,
    swapchain: vmSwap,
    ownsSwapchain: true,
    format: 'bgra8unorm',
  });
  const vmOps = new sandbox.PlayGta6WgpuResourceOps.WgpuResourceOps();

  const out = {};
  vmSurf.acquirePresentTarget(null, null, out);
  assert.ok(out.swapchainView);
  vmSurf.onDeviceLost();
  assert.equal(vmSwap.isDeviceLost, true);
  vmOps.onDeviceLost();
  vmOps.destroy();
  vmSurf.destroy();
  assert.equal(vmOps.isDestroyed, true);
  assert.equal(vmSurf.isDestroyed, true);
  assert.equal(vmSwap.isDestroyed, true);
});
