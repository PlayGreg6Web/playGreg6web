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

const { WgpuSwapchain } = swapchainMod;
const { WgpuPresentSurface, SWAPCHAIN_VIEW_FORMAT_DESCS } = presentSurfaceMod;

function createMockDevice(tag = 'dev-0') {
  let nextId = 1;
  let lostResolve = null;
  const lost = new Promise((resolve) => {
    lostResolve = resolve;
  });
  const createdTextures = [];
  const createdSamplers = [];
  const createdPipelines = [];
  const createdBindGroups = [];
  const createdBuffers = [];

  const device = {
    tag,
    lost,
    features: new Set(['rg11b10ufloat-renderable', 'float32-filterable']),
    limits: { maxTextureDimension2D: 8192 },
    addEventListener() {},
    removeEventListener() {},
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
        destroy() {
          this.destroyed = true;
        },
      };
      createdBuffers.push(b);
      return b;
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture',
        deviceTag: tag,
        id: nextId++,
        width: desc.size.width,
        height: desc.size.height,
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        createView(viewDesc) {
          return {
            kind: 'GPUTextureView',
            deviceTag: tag,
            id: nextId++,
            texture: tex,
            viewDesc,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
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
    queue: {
      writeBuffer() {},
      submit() {},
    },
    triggerLost(info = { reason: 'unknown', message: 'simulated device lost' }) {
      if (lostResolve) lostResolve(info);
    },
  };

  return {
    device,
    createdTextures,
    createdSamplers,
    createdPipelines,
    createdBindGroups,
    createdBuffers,
  };
}

function createMockCanvasAndContext(width = 1280, height = 720, { failSrgbView = false } = {}) {
  const canvas = { width, height };
  const configureCalls = [];
  let currentTexture = null;
  let texSeq = 1;

  const makeCanvasTex = () => {
    const tex = {
      kind: 'GPUTexture',
      id: texSeq++,
      width: canvas.width,
      height: canvas.height,
      format: 'bgra8unorm',
      destroyed: false,
      createView(desc) {
        if (failSrgbView && desc && typeof desc.format === 'string' && desc.format.endsWith('-srgb')) {
          throw new Error('viewFormat not enabled on canvas context');
        }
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
    configure(cfg) {
      configureCalls.push({ ...cfg });
      currentTexture = makeCanvasTex();
    },
    unconfigure() {
      currentTexture = null;
    },
    getCurrentTexture() {
      if (!currentTexture) currentTexture = makeCanvasTex();
      return currentTexture;
    },
    setCurrentTexture(tex) {
      currentTexture = tex;
    },
  };
  canvas.getContext = () => context;
  return { canvas, context, configureCalls, makeCanvasTex };
}

function createMockEncoder() {
  const passes = [];
  return {
    passes,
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
  };
}

// =============================================================================
// 1. WgpuSwapchain.acquireRenderPassDescriptor read-only & depthClearValue clamping
// =============================================================================

test('WgpuSwapchain.acquireRenderPassDescriptor supports depthReadOnly/stencilReadOnly, clamps depthClearValue, reuses zero-alloc shells, and clears refs on destroy', () => {
  // Depth-only (depth32float)
  {
    const { device } = createMockDevice('d32');
    const { canvas, context } = createMockCanvasAndContext();
    const sc = new WgpuSwapchain({ canvas, device, context, format: 'bgra8unorm', depthFormat: 'depth32float' });
    sc.configure({ width: 1280, height: 720 });

    const roDesc1 = sc.acquireRenderPassDescriptor({
      loadOp: 'load',
      depthReadOnly: true,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
      stencilReadOnly: true,
    });
    const roDesc2 = sc.acquireRenderPassDescriptor({ loadOp: 'load', depthReadOnly: true });
    assert.strictEqual(roDesc1, roDesc2, 'monomorphic zero-alloc descriptor shell reused');
    assert.deepEqual(roDesc1.depthStencilAttachment, {
      view: sc.depthTextureView,
      depthReadOnly: true,
    });

    // depthClearValue clamping: NaN -> 1.0, 2.5 -> 1.0, -0.25 -> 0
    const clampNan = sc.acquireRenderPassDescriptor({ depthLoadOp: 'clear', depthClearValue: Number.NaN });
    assert.equal(clampNan.depthStencilAttachment.depthClearValue, 1.0);
    const clampHigh = sc.acquireRenderPassDescriptor({ depthLoadOp: 'clear', depthClearValue: 2.5 });
    assert.equal(clampHigh.depthStencilAttachment.depthClearValue, 1.0);
    const clampLow = sc.acquireRenderPassDescriptor({ depthLoadOp: 'clear', depthClearValue: -0.25 });
    assert.equal(clampLow.depthStencilAttachment.depthClearValue, 0);

    sc.destroy();
    assert.equal(sc._rpDepthReadOnly.view, null, 'read-only depth shell cleared on destroy');
  }

  // Combined depth24plus-stencil8: all read-only / writable combinations
  {
    const { device } = createMockDevice('d24s8');
    const { canvas, context } = createMockCanvasAndContext();
    const sc = new WgpuSwapchain({
      canvas,
      device,
      context,
      format: 'bgra8unorm',
      depthFormat: 'depth24plus-stencil8',
    });
    sc.configure({ width: 1280, height: 720 });

    const roRo = sc.acquireRenderPassDescriptor({ depthReadOnly: true, stencilReadOnly: true });
    assert.deepEqual(roRo.depthStencilAttachment, {
      view: sc.depthTextureView,
      depthReadOnly: true,
      stencilReadOnly: true,
    });

    const roClear = sc.acquireRenderPassDescriptor({
      depthReadOnly: true,
      stencilLoadOp: 'clear',
      stencilStoreOp: 'store',
      stencilClearValue: 5,
    });
    assert.deepEqual(roClear.depthStencilAttachment, {
      view: sc.depthTextureView,
      depthReadOnly: true,
      stencilLoadOp: 'clear',
      stencilStoreOp: 'store',
      stencilClearValue: 5,
    });

    const clearRo = sc.acquireRenderPassDescriptor({
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
      depthClearValue: 0.5,
      stencilReadOnly: true,
    });
    assert.deepEqual(clearRo.depthStencilAttachment, {
      view: sc.depthTextureView,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
      depthClearValue: 0.5,
      stencilReadOnly: true,
    });

    sc.destroy();
    assert.equal(sc._rpDepthStencilRoRo.view, null);
    assert.equal(sc._rpDepthStencilRoClear.view, null);
    assert.equal(sc._rpDepthStencilClearRo.view, null);
  }
});

// =============================================================================
// 2. WgpuSwapchain stale blit sampler & destroyed view/texture guards
// =============================================================================

test('WgpuSwapchain recreates blit sampler on device switch and skips destroyed views/textures cleanly', () => {
  const d0 = createMockDevice('dev-0');
  const d1 = createMockDevice('dev-1');
  const { canvas, context } = createMockCanvasAndContext();
  const sc = new WgpuSwapchain({
    canvas,
    device: d0.device,
    context,
    format: 'bgra8unorm',
    streamFormat: 'rgb10a2unorm',
  });
  sc.configure({ width: 1280, height: 720 });

  const enc0 = createMockEncoder();
  assert.equal(sc.blitToCanvasIfNeeded(enc0), true);
  assert.equal(d0.createdSamplers.length, 1);
  assert.equal(sc._blitSampler.deviceTag, 'dev-0');

  // Switch to d1 via setDevice (also ensure _ensureBlitSampler never returns dev-0 sampler)
  sc.setDevice(d1.device);
  const enc1 = createMockEncoder();
  assert.equal(sc.blitToCanvasIfNeeded(enc1), true);
  assert.equal(d1.createdSamplers.length, 1);
  assert.equal(sc._blitSampler.deviceTag, 'dev-1');

  // Destroyed intermediate texture is transparently recreated on next getRenderTargetView()
  const oldInter = sc.intermediateTexture;
  oldInter.destroy();
  const refreshedView = sc.getRenderTargetView();
  assert.ok(refreshedView);
  assert.notStrictEqual(sc.intermediateTexture, oldInter);
  assert.equal(sc.intermediateTexture.destroyed, false);

  // Destroyed sourceView or destroyed canvasTexture returns false cleanly without throwing
  const encBad = createMockEncoder();
  assert.equal(sc.blitToCanvas(encBad, { destroyed: true }), false);
  assert.equal(encBad.passes.length, 0);

  context.getCurrentTexture().destroy();
  assert.equal(sc.blitToCanvasIfNeeded(encBad), false);
  assert.equal(encBad.passes.length, 0);

  sc.destroy();
});

// =============================================================================
// 3. WgpuPresentSurface HDR -> sRGB transition (no double-gamma) & resilient acquirePresentTarget
// =============================================================================

test('WgpuPresentSurface restores SDR canvas format on HDR rgba16float -> sRGB transition and gracefully falls back when sRGB canvas view throws', () => {
  const { device } = createMockDevice('dev-hdr');
  const { canvas, context } = createMockCanvasAndContext();
  const swapchain = new WgpuSwapchain({
    canvas,
    device,
    context,
    format: 'bgra8unorm',
  });
  swapchain.configure({ width: 1280, height: 720 });

  const surface = new WgpuPresentSurface({
    device,
    ctx: context,
    canvas,
    swapchain,
    format: 'bgra8unorm',
    hdrMode: 'extended',
  });

  // 1. Switch to direct HDR rgba16float canvas
  assert.equal(surface.setSwapchainFormat(surface, 'rgba16float'), true);
  assert.equal(swapchain.format, 'rgba16float');
  assert.equal(swapchain.usesBlitFallback, false);

  // 2. Transition back to sRGB backbuffer (bgra8unorm-srgb):
  // MUST restore SDR base canvas format ('bgra8unorm') before enabling linear->sRGB blit encode
  // so it never encodes sRGB onto a linear rgba16float canvas!
  assert.equal(surface.setSwapchainFormat(surface, 'bgra8unorm-srgb'), true);
  assert.equal(swapchain.format, 'bgra8unorm', 'must restore SDR base canvas format');
  assert.equal(swapchain.streamFormat, 'bgra8unorm-srgb');
  assert.equal(swapchain.usesBlitFallback, true);
  assert.equal(swapchain.applySrgbEncode, true);

  // 3. Direct HDR -> rgb10a2unorm with linear transfer also restores SDR canvas before tonemapping
  assert.equal(surface.setSwapchainFormat(surface, 'rgba16float'), true);
  assert.equal(swapchain.format, 'rgba16float');
  surface._swapchainRgb10a2Transfer = 'linear';
  assert.equal(surface.setSwapchainFormat(surface, 'rgb10a2unorm'), true);
  assert.equal(swapchain.format, 'bgra8unorm');
  assert.equal(swapchain.toneMapActive, true);

  // 4. Raw ctx mode: configure() preserves compatible _swapchainViewFormat, and acquirePresentTarget
  // falls back cleanly without throwing if createView({ format: '*-srgb' }) fails.
  const rawEnv = createMockCanvasAndContext(1920, 1080, { failSrgbView: true });
  const rawSurface = new WgpuPresentSurface({
    device,
    ctx: rawEnv.context,
    canvas: rawEnv.canvas,
    format: 'bgra8unorm',
    width: 1920,
    height: 1080,
  });
  rawSurface._swapchainViewFormat = 'bgra8unorm-srgb';
  const cfgRes = rawSurface.configure({ width: 1920, height: 1080 });
  assert.equal(cfgRes.configured, true);
  assert.deepEqual(rawEnv.configureCalls[0].viewFormats, ['bgra8unorm-srgb']);

  // acquirePresentTarget catches sRGB createView failure and falls back to default view cleanly
  const out = {};
  const acquired = rawSurface.acquirePresentTarget(rawEnv.context, rawSurface, out);
  assert.strictEqual(acquired, out);
  assert.ok(acquired.canvasView, 'fallback default canvasView returned');
  assert.equal(acquired.canvasView.desc, null);
  assert.equal(rawSurface._swapchainViewFormat, null, 'failed viewFormat cleared for subsequent frames');

  // Destroyed canvas texture yields null view cleanly (no crash)
  rawEnv.context.getCurrentTexture().destroy();
  const acquiredDestroyed = rawSurface.acquirePresentTarget(rawEnv.context, rawSurface, out);
  assert.equal(acquiredDestroyed.canvasView, null);
  assert.equal(acquiredDestroyed.swapchainView, null);

  assert.ok(Object.isFrozen(SWAPCHAIN_VIEW_FORMAT_DESCS['bgra8unorm-srgb']));
  rawSurface.destroy();
  surface.destroy();
  swapchain.destroy();
});

// =============================================================================
// 4. Classic Web Worker VM dual compatibility
// =============================================================================

test('wgpu_swapchain.js and wgpu_present_surface.js load cleanly in classic Web Worker VM with zero leaked lexical bindings', () => {
  const sandbox = {
    console,
    Map,
    Set,
    Array,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    Math,
    Number,
    Object,
    Date,
    Error,
    TypeError,
    RangeError,
    Promise,
    setTimeout,
    clearTimeout,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;

  vm.runInContext(readFileSync(path.join(WORKERS_DIR, 'wgpu_swapchain.js'), 'utf8'), ctx, {
    filename: 'wgpu_swapchain.js',
  });
  vm.runInContext(readFileSync(path.join(WORKERS_DIR, 'wgpu_present_surface.js'), 'utf8'), ctx, {
    filename: 'wgpu_present_surface.js',
  });

  assert.equal(typeof ctx.PlayGta6WgpuSwapchain.WgpuSwapchain, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPresentSurface.WgpuPresentSurface, 'function');

  assert.doesNotThrow(() => {
    vm.runInContext('const WgpuSwapchain = 1; const WgpuPresentSurface = 2;', ctx);
  });
});
