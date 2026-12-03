'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKERS_DIR = path.resolve(__dirname, '..', 'web', 'workers');
const require = createRequire(import.meta.url);

const loaderMod = require('../web/loader.js');
const wgpuWorkerMod = require('../web/workers/wgpu_worker.js');
const { createWgpuWorkerHandler, OPCODES } = wgpuWorkerMod;

function createPacketBuilder() {
  const chunks = [];
  let totalBytes = 0;
  return {
    push(opcode, payloadSize, fillFn) {
      const aligned = (payloadSize + 3) & ~3;
      const buf = new ArrayBuffer(8 + aligned);
      const dv = new DataView(buf);
      dv.setUint32(0, opcode >>> 0, true);
      dv.setUint32(4, payloadSize >>> 0, true);
      if (fillFn) fillFn(dv, 8);
      chunks.push(new Uint8Array(buf));
      totalBytes += buf.byteLength;
    },
    finish() {
      const out = new Uint8Array(totalBytes);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return out.buffer;
    },
  };
}

function createMockWebGpuHarness({ width = 16, height = 16 } = {}) {
  const copyCalls = [];
  const createdStagingBuffers = [];
  const payloadByTex = new Map();
  let submitCount = 0;

  const swapchainBytes = new Uint8Array(height * 256);
  // Set pixel (0,0) in bgra8unorm to R=255, G=128, B=64, A=255
  swapchainBytes.set([64, 128, 255, 255], 0);
  const swapchainTexture = {
    label: 'mock_swapchain',
    format: 'bgra8unorm',
    width,
    height,
    dimension: '2d',
    usage: 0x10 | 0x01, // RENDER_ATTACHMENT | COPY_SRC
    sampleCount: 1,
    destroyed: false,
    createView() {
      return { texture: swapchainTexture, label: 'swapchain_view' };
    },
  };
  payloadByTex.set(swapchainTexture, swapchainBytes);

  const device = {
    features: new Set(),
    limits: { maxBindGroups: 4, maxStorageBufferBindingSize: 128 * 1024 * 1024 },
    lost: new Promise(() => {}),
    pushErrorScope() {},
    popErrorScope() {
      return Promise.resolve(null);
    },
    addEventListener() {},
    removeEventListener() {},
    createBuffer(desc) {
      const buf = {
        desc,
        size: desc.size,
        usage: desc.usage,
        mapped: false,
        unmapped: false,
        destroyed: false,
        sourceTex: null,
        mapAsync() {
          this.mapped = true;
          return Promise.resolve();
        },
        getMappedRange(offset = 0, size = desc.size) {
          const src = payloadByTex.get(this.sourceTex) || new Uint8Array(desc.size);
          return src.buffer.slice(src.byteOffset + offset, src.byteOffset + offset + size);
        },
        unmap() {
          this.unmapped = true;
        },
        destroy() {
          this.destroyed = true;
        },
      };
      if ((desc.usage & 0x0001) !== 0) {
        createdStagingBuffers.push(buf);
      }
      return buf;
    },
    createTexture(desc) {
      const w = desc.size && typeof desc.size === 'object' ? desc.size.width || 1 : 1;
      const h = desc.size && typeof desc.size === 'object' ? desc.size.height || 1 : 1;
      const tex = {
        label: desc.label || '',
        format: desc.format || 'rgba8unorm',
        width: w,
        height: h,
        dimension: desc.dimension || '2d',
        usage: desc.usage || 0,
        sampleCount: desc.sampleCount || 1,
        destroyed: false,
        createView() {
          return { texture: tex };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createShaderModule(desc) {
      return { label: desc && desc.label };
    },
    createRenderPipeline(desc) {
      return { desc, destroyed: false };
    },
    createComputePipeline(desc) {
      return { desc, destroyed: false };
    },
    createBindGroupLayout() {
      return {};
    },
    createPipelineLayout() {
      return {};
    },
    createBindGroup() {
      return {};
    },
    createSampler() {
      return {};
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setBlendConstant() {},
            setStencilReference() {},
            draw() {},
            drawIndexed() {},
            drawIndirect() {},
            drawIndexedIndirect() {},
            end() {},
          };
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            dispatchWorkgroupsIndirect() {},
            end() {},
          };
        },
        copyTextureToBuffer(src, dst, size) {
          if (dst && dst.buffer) dst.buffer.sourceTex = src.texture;
          copyCalls.push({ src, dst, size });
        },
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToTexture() {},
        finish() {
          return { cmdBuf: true };
        },
      };
    },
    queue: {
      submit(list) {
        submitCount += Array.isArray(list) ? list.length : 1;
      },
      writeBuffer() {},
      writeTexture() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
  };

  const ctx = {
    configured: null,
    configure(cfg) {
      this.configured = cfg;
    },
    getCurrentTexture() {
      return swapchainTexture;
    },
  };

  const offscreenCanvas = {
    width,
    height,
    getContext(kind) {
      return kind === 'webgpu' ? ctx : null;
    },
  };

  const adapter = {
    features: new Set(),
    limits: device.limits,
    info: { vendor: 'mock', architecture: 'test', description: 'Mock GPU' },
    async requestDevice() {
      return device;
    },
  };

  const mockGpu = {
    async requestAdapter() {
      return adapter;
    },
    getPreferredCanvasFormat() {
      return 'bgra8unorm';
    },
  };

  return {
    device,
    ctx,
    offscreenCanvas,
    swapchainTexture,
    mockGpu,
    payloadByTex,
    copyCalls,
    createdStagingBuffers,
    getSubmitCount: () => submitCount,
  };
}

async function withMockNavigatorGpu(mockGpu, fn) {
  const prevDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    writable: true,
    value: { gpu: mockGpu },
  });
  try {
    return await fn();
  } finally {
    if (prevDesc) {
      Object.defineProperty(globalThis, 'navigator', prevDesc);
    } else {
      delete globalThis.navigator;
    }
  }
}

function attachSceneTextures(processor, payloadByTex) {
  const registerTex = (id, format, width, height, label, fillFn) => {
    const tex = {
      label,
      format,
      width,
      height,
      dimension: '2d',
      usage: 0x10 | 0x04 | 0x01, // RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC
      sampleCount: 1,
      destroyed: false,
      createView() {
        return { texture: tex, textureId: id };
      },
    };
    const bytes = new Uint8Array(height * 256);
    if (fillFn) fillFn(new DataView(bytes.buffer), bytes);
    payloadByTex.set(tex, bytes);
    processor.textures.set(id, tex);
    processor._textureMeta.set(id, { id, format, width, height, dimension: '2d', usage: tex.usage, sampleCount: 1, label });
    return tex;
  };

  const hdr298 = registerTex(298, 'rgba16float', 16, 16, 'hdr_298', (dv) => {
    dv.setUint16(0, 0x3c00, true); // 1.0 R
    dv.setUint16(2, 0x3800, true); // 0.5 G
    dv.setUint16(4, 0x3400, true); // 0.25 B
    dv.setUint16(6, 0x3c00, true); // 1.0 A
  });
  const exp7313 = registerTex(7313, 'r32float', 1, 1, 'auto_exposure_7313', (dv) => {
    dv.setFloat32(0, 0.42, true);
  });
  const depth305 = registerTex(305, 'depth32float', 16, 16, 'depth_305', (dv) => {
    dv.setFloat32(0, 0.75, true);
  });
  const visBuf = registerTex(401, 'r32uint', 16, 16, 'visbuffer', (dv) => {
    dv.setUint32(0, 0x1234, true);
  });
  const gBuf = registerTex(402, 'rgb10a2unorm', 16, 16, 'gbuffer_albedo', (dv) => {
    dv.setUint32(0, (511) | (255 << 10) | (127 << 20) | (3 << 30), true);
  });
  return { hdr298, exp7313, depth305, visBuf, gBuf };
}

test('loader.js parses ?visualProbe=1 and leaves gpuInit untouched when unset', () => {
  assert.equal(typeof loaderMod.parseVisualProbeQueryOption, 'function');
  assert.equal(loaderMod.parseVisualProbeQueryOption(''), null);
  assert.equal(loaderMod.parseVisualProbeQueryOption('?safeSkips=1'), null);
  assert.equal(loaderMod.parseVisualProbeQueryOption('?visualProbe=1'), true);
  assert.equal(loaderMod.parseVisualProbeQueryOption('http://127.0.0.1:8141/?foo=bar&visualProbe=true'), true);
  assert.equal(loaderMod.parseVisualProbeQueryOption('?visual_probe=1'), true);
  assert.equal(loaderMod.parseVisualProbeQueryOption('?visualProbe=0'), false);

  const defaultGpuInit = { init: true, width: 1280, height: 720 };
  loaderMod.applySkipShadersToGpuInit(defaultGpuInit, { locationSearch: '' });
  assert.equal('visualProbe' in defaultGpuInit, false);
  assert.equal('visualProbeOptions' in defaultGpuInit, false);

  const disabledGpuInit = { init: true };
  loaderMod.applySkipShadersToGpuInit(disabledGpuInit, { locationSearch: '?visualProbe=0' });
  assert.equal('visualProbe' in disabledGpuInit, false);

  const enabledGpuInit = { init: true };
  loaderMod.applySkipShadersToGpuInit(enabledGpuInit, {
    locationSearch: '?visualProbe=1',
    visualProbeOptions: { heavyFrames: [1, 5] },
  });
  assert.equal(enabledGpuInit.visualProbe, true);
  assert.deepEqual(enabledGpuInit.visualProbeOptions, { heavyFrames: [1, 5] });
});

test('default (disabled) worker init has visualProbe.enabled === false and incurs zero readback / zero copyTextureToBuffer calls', async () => {
  const harness = createMockWebGpuHarness();
  const logs = [];
  const messages = [];

  await withMockNavigatorGpu(harness.mockGpu, async () => {
    const handler = createWgpuWorkerHandler({
      postMessage: (m) => messages.push(m),
      enableSwapchain: false,
      enablePrewarmBridge: false,
      requireNonBlackFrame: false,
      logger: {
        log: (line) => logs.push(line),
        info() {},
        warn() {},
        error() {},
      },
    });
    await handler.handleMessage({
      init: true,
      canvas: harness.offscreenCanvas,
      width: 16,
      height: 16,
      requireNonBlackFrame: false,
    });

    const proc = handler.processor;
    assert.ok(proc, 'processor should be initialized');
    assert.ok(proc.visualProbe && proc._visualProbe, 'disabled visualProbe handle should exist');
    assert.equal(proc.visualProbe.enabled, false);
    assert.equal(proc._visualProbe.enabled, false);
    assert.equal(proc._passDispatch._visualProbe.enabled, false);

    attachSceneTextures(proc, harness.payloadByTex);
    proc.pipelines.set(1, { destroyed: false });
    proc._pipelineMeta.set(1, {
      id: 1,
      topology: 'triangle-list',
      cullMode: 'back',
      depthCompare: 'greater-equal',
      depthWriteEnabled: true,
      isV2: true,
      expectsGroup0: false,
    });

    const b = createPacketBuilder();
    b.push(OPCODES.BEGIN_FRAME, 0);
    b.push(OPCODES.SET_PIPELINE, 4, (dv, o) => dv.setUint32(o, 1, true));
    for (let i = 0; i < 25; i += 1) {
      b.push(OPCODES.DRAW, 16, (dv, o) => {
        dv.setUint32(o, 3, true);
        dv.setUint32(o + 4, 1, true);
        dv.setUint32(o + 8, 0, true);
        dv.setUint32(o + 12, 0, true);
      });
    }
    b.push(OPCODES.PRESENT, 0);
    proc.executeCommandBuffer(b.finish());

    assert.equal(proc.frameCount, 1);
    assert.equal(harness.copyCalls.length, 0, 'disabled visualProbe must incur zero copyTextureToBuffer calls');
    assert.equal(harness.createdStagingBuffers.length, 0, 'disabled visualProbe must allocate zero readback staging buffers');
    assert.equal(logs.some((l) => String(l).includes('[visual_probe_')), false);
    assert.equal(proc._lastVisualProbeCapturePromise, undefined);
  });
});

test('enabled (visualProbe: true) worker init records concrete pass metadata and triggers captureFrameTextures on heavy present frame', async () => {
  const harness = createMockWebGpuHarness();
  const logs = [];

  await withMockNavigatorGpu(harness.mockGpu, async () => {
    const handler = createWgpuWorkerHandler({
      postMessage() {},
      enableSwapchain: false,
      enablePrewarmBridge: false,
      requireNonBlackFrame: false,
      logger: {
        log: (line) => logs.push(line),
        info() {},
        warn() {},
        error() {},
      },
    });
    await handler.handleMessage({
      init: true,
      canvas: harness.offscreenCanvas,
      width: 16,
      height: 16,
      requireNonBlackFrame: false,
      visualProbe: true,
      visualProbeOptions: {
        heavyFrames: [1],
        minDrawsForHeavy: 3,
        maxTexturesPerCapture: 16,
        maxReadbackBytes: 1024 * 1024,
        logFn: (line) => logs.push(line),
      },
    });

    const proc = handler.processor;
    assert.ok(proc && proc._visualProbe && proc._visualProbe.enabled === true);
    assert.equal(proc.visualProbe, proc._visualProbe);
    assert.equal(proc._passDispatch._visualProbe, proc._visualProbe);
    assert.ok(globalThis.PlayGta6FrameVisualProbe, 'PlayGta6FrameVisualProbe should be loaded');

    const { hdr298, depth305 } = attachSceneTextures(proc, harness.payloadByTex);

    // Register shader modules + pipeline metadata with concrete primitive & depthStencil template.
    proc.shaderModules.set(10, { resolvedHash: '0x000000001111aaaa' });
    proc.shaderModules.set(11, { resolvedHash: '0x000000002222bbbb' });
    proc.pipelines.set(7, { destroyed: false });
    const pipeMeta7 = {
      id: 7,
      vsShaderId: 10,
      fsShaderId: 11,
      topology: 'triangle-list',
      isV2: true,
      expectsGroup0: false,
    };
    Object.defineProperties(pipeMeta7, {
      colorFormats: { value: ['rgba16float'], enumerable: false },
      depthFormat: { value: 'depth32float', enumerable: false },
      depthWriteEnabled: { value: false, enumerable: false },
      descriptorTemplate: {
        value: {
          primitive: { topology: 'triangle-list', cullMode: 'back' },
          depthStencil: { format: 'depth32float', depthCompare: 'greater-equal', depthWriteEnabled: false },
        },
        enumerable: false,
      },
    });
    proc._pipelineMeta.set(7, pipeMeta7);

    // Frame 1: below minDrawsForHeavy (only 1 draw) -> must NOT trigger capture or logs.
    const light = createPacketBuilder();
    light.push(OPCODES.BEGIN_FRAME, 0);
    light.push(OPCODES.SET_PIPELINE, 4, (dv, o) => dv.setUint32(o, 7, true));
    light.push(OPCODES.DRAW, 16, (dv, o) => {
      dv.setUint32(o, 3, true);
      dv.setUint32(o + 4, 1, true);
    });
    light.push(OPCODES.PRESENT, 0);
    proc.executeCommandBuffer(light.finish());

    assert.equal(proc.frameCount, 1);
    assert.equal(harness.copyCalls.length, 0, 'light frame must not trigger texture readback');
    assert.equal(logs.length, 0, 'light frame must not emit visual probe logs');

    // Frame 2: heavy frame (offscreen HDR+depth pass with explicit viewport + 3 draws + 1 skipped draw).
    // Queue an offscreen render pass command via _passCommands so beginExtensionRenderPass runs cleanly.
    const offscreenDesc = {
      colorAttachments: [
        { view: hdr298.createView(), textureId: 298, loadOp: 'clear', storeOp: 'store' },
      ],
      depthStencilAttachment: {
        view: depth305.createView(),
        textureId: 305,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    };
    const heavy = createPacketBuilder();
    heavy.push(OPCODES.BEGIN_FRAME, 0);
    proc.executeCommandBuffer(heavy.finish());
    proc._passCommands.push({
      type: 'renderState',
      run(ctl) {
        ctl.beginRenderPass(offscreenDesc);
      },
    });
    const heavyDraws = createPacketBuilder();
    heavyDraws.push(OPCODES.SET_PIPELINE, 4, (dv, o) => dv.setUint32(o, 7, true));
    heavyDraws.push(OPCODES.SET_VIEWPORT, 24, (dv, o) => {
      dv.setFloat32(o, 1, true);
      dv.setFloat32(o + 4, 2, true);
      dv.setFloat32(o + 8, 12, true);
      dv.setFloat32(o + 12, 10, true);
      dv.setFloat32(o + 16, 0, true);
      dv.setFloat32(o + 20, 1, true);
    });
    for (let i = 0; i < 3; i += 1) {
      heavyDraws.push(OPCODES.DRAW, 16, (dv, o) => {
        dv.setUint32(o, 3, true);
        dv.setUint32(o + 4, 1, true);
      });
    }
    // Trigger 1 skipped draw by switching to a missing pipeline id.
    heavyDraws.push(OPCODES.SET_PIPELINE, 4, (dv, o) => dv.setUint32(o, 999, true));
    heavyDraws.push(OPCODES.DRAW, 16, (dv, o) => {
      dv.setUint32(o, 3, true);
      dv.setUint32(o + 4, 1, true);
    });
    heavyDraws.push(OPCODES.PRESENT, 0);
    proc.executeCommandBuffer(heavyDraws.finish());

    assert.equal(proc.frameCount, 2);
    assert.ok(proc._lastVisualProbeCapturePromise, 'heavy frame should schedule async texture capture');
    await proc._lastVisualProbeCapturePromise;

    const drawsLog = logs.find((l) => typeof l === 'string' && l.startsWith('[visual_probe_draws] '));
    assert.ok(drawsLog, 'heavy frame must emit [visual_probe_draws] log');
    const drawsJson = JSON.parse(drawsLog.slice('[visual_probe_draws] '.length));
    assert.equal(drawsJson.frameIndex, 2);
    assert.equal(drawsJson.passCount, 1);
    assert.equal(drawsJson.totalDraws, 4);
    assert.equal(drawsJson.totalDrawn, 3);
    assert.equal(drawsJson.totalSkipped, 1);

    const p0 = drawsJson.passes[0];
    assert.equal(p0.passIdx, 0);
    assert.equal(p0.colorTargets[0].id, 298);
    assert.equal(p0.colorTargets[0].format, 'rgba16float');
    assert.equal(p0.depthTarget.id, 305);
    assert.equal(p0.depthTarget.format, 'depth32float');
    assert.deepEqual(p0.viewport, { x: 1, y: 2, width: 12, height: 10, minDepth: 0, maxDepth: 1 });
    assert.equal(p0.depthCompare, 'greater-equal');
    assert.equal(p0.depthWriteEnabled, false);
    assert.equal(p0.cullMode, 'back');
    assert.equal(p0.topology, 'triangle-list');
    assert.equal(p0.vertexShaderHash, '0x000000001111aaaa');
    assert.equal(p0.fragmentShaderHash, '0x000000002222bbbb');

    const texLog = logs.find((l) => typeof l === 'string' && l.startsWith('[visual_probe_textures] '));
    assert.ok(texLog, 'heavy frame must emit [visual_probe_textures] log');
    const texJson = JSON.parse(texLog.slice('[visual_probe_textures] '.length));
    assert.equal(texJson.frameIndex, 2);
    const capturedIds = texJson.textures.map((t) => t.id);
    assert.ok(capturedIds.includes('swapchain'), 'swapchain should be captured');
    assert.ok(capturedIds.includes(7313), 'auto-exposure 7313 should be captured');
    assert.ok(capturedIds.includes(298), 'HDR 298 should be captured');
    assert.ok(capturedIds.includes(305), 'depth 305 should be captured');
    assert.ok(capturedIds.includes(401), 'visbuffer 401 should be captured');
    assert.ok(capturedIds.includes(402), 'gbuffer 402 should be captured');

    const depthCopy = harness.copyCalls.find((c) => c.src.texture === depth305);
    assert.ok(depthCopy, 'depth 305 must be copied via copyTextureToBuffer');
    assert.equal(depthCopy.src.aspect, 'depth-only');
    for (const buf of harness.createdStagingBuffers) {
      assert.equal(buf.destroyed, true, 'every visual probe staging buffer must be destroyed');
    }
  });
});

test('classic Web Worker importScripts loads frame_visual_probe.js via wgpu_worker_init when visualProbe: true', async () => {
  const imported = [];
  const harness = createMockWebGpuHarness();
  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    performance,
    Promise,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    BigInt,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Error,
    TypeError,
    RangeError,
    TextEncoder,
    TextDecoder,
    navigator: { gpu: harness.mockGpu },
    postMessage() {},
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  const ctx = vm.createContext(sandbox);
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const base = path.basename(String(rel));
      imported.push(base);
      const src = readFileSync(path.join(WORKERS_DIR, base), 'utf8');
      vm.runInContext(src, ctx, { filename: base });
    }
  };

  sandbox.importScripts('./wgpu_worker.js');
  assert.equal(imported.includes('frame_visual_probe.js'), false, 'disabled load must not eagerly import frame_visual_probe.js');

  const handler = ctx.PlayGta6Wgpu.createWgpuWorkerHandler({
    postMessage() {},
    enableSwapchain: false,
    enablePrewarmBridge: false,
    requireNonBlackFrame: false,
  });
  await handler.handleMessage({
    init: true,
    canvas: harness.offscreenCanvas,
    width: 16,
    height: 16,
    requireNonBlackFrame: false,
    visualProbe: true,
  });

  assert.ok(imported.includes('frame_visual_probe.js'), 'visualProbe: true init must load frame_visual_probe.js via importScripts');
  assert.ok(ctx.PlayGta6FrameVisualProbe, 'globalThis.PlayGta6FrameVisualProbe must be registered');
  assert.equal(handler.processor._visualProbe.enabled, true);
});
