'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { bootstrapPlayGta6App } from '../web/app_bootstrap.js';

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
        minPassesForHeavy: 1,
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
    assert.equal(capturedIds.includes(305), false, 'raw depth32float 305 without float twin must be skipped cleanly');
    assert.ok(capturedIds.includes(401), 'visbuffer 401 should be captured');
    assert.ok(capturedIds.includes(402), 'gbuffer 402 should be captured');

    const rawDepthCopy = harness.copyCalls.find((c) => c.src.texture === depth305);
    assert.equal(rawDepthCopy, undefined, 'raw depth32float 305 must NEVER be passed to copyTextureToBuffer');
    for (const buf of harness.createdStagingBuffers) {
      assert.equal(buf.destroyed, true, 'every visual probe staging buffer must be destroyed');
    }

    // Now attach an active r32float depth twin for depth 305 via processor._textureTwins and verify
    // _emitVisualProbeFrame forwards floatTwinTexture so depth 305 is captured cleanly via its r32float twin.
    const twinBytes = new Uint8Array(16 * 256);
    new DataView(twinBytes.buffer).setFloat32(0, 0.75, true);
    const depth305TwinTex = {
      label: 'depth_305_r32f_twin',
      format: 'r32float',
      width: 16,
      height: 16,
      dimension: '2d',
      usage: 0x10 | 0x04 | 0x01,
      sampleCount: 1,
      destroyed: false,
    };
    harness.payloadByTex.set(depth305TwinTex, twinBytes);
    proc._textureTwins = {
      _depthTwinSources: new Map([
        [
          305,
          {
            kind: 'depth',
            texId: 305,
            sourceTexture: depth305,
            sourceFormat: 'depth32float',
            twinTexture: depth305TwinTex,
            twinFormat: 'r32float',
            destroyed: false,
          },
        ],
      ]),
    };
    proc._visualProbe.reset();
    logs.length = 0;
    harness.copyCalls.length = 0;
    proc.executeCommandBuffer(heavyDraws.finish());
    assert.ok(proc._lastVisualProbeCapturePromise);
    await proc._lastVisualProbeCapturePromise;

    const twinTexLog = logs.find((l) => typeof l === 'string' && l.startsWith('[visual_probe_textures] '));
    assert.ok(twinTexLog, 'second heavy frame must emit [visual_probe_textures] log');
    const twinTexJson = JSON.parse(twinTexLog.slice('[visual_probe_textures] '.length));
    const depthEntry = twinTexJson.textures.find((t) => t.id === 305);
    assert.ok(depthEntry, 'depth 305 with r32float twin should be captured');
    assert.equal(depthEntry.sourceFormat, 'depth32float');
    assert.equal(depthEntry.readVia, 'r32float-twin');
    assert.ok(depthEntry.stats && depthEntry.stats.maxVal === 0.75);
    assert.equal(
      harness.copyCalls.some((c) => c.src.texture === depth305TwinTex && c.src.aspect === 'all'),
      true,
      'depth 305 must be copied from its r32float twin with aspect all'
    );
    assert.equal(
      harness.copyCalls.some((c) => c.src.texture === depth305),
      false,
      'raw depth32float 305 must still never be copied directly'
    );
  });
});

test('app_bootstrap.js forwards ?visualProbe=1 and ?visual_probe=1 into loader worker init and loader.js forwards into gpuInit', async () => {
  const createEventTarget = (extra = {}) => {
    const map = new Map();
    return {
      ...extra,
      addEventListener(type, fn) {
        if (!map.has(type)) map.set(type, new Set());
        map.get(type).add(fn);
      },
      removeEventListener(type, fn) {
        if (map.has(type)) map.get(type).delete(fn);
      },
    };
  };

  const runBootstrapWithSearch = async (search) => {
    const posted = [];
    const mockWorker = createEventTarget({
      postMessage(msg) {
        posted.push(msg);
      },
      terminate() {},
    });
    const canvas = createEventTarget({
      width: 1280,
      height: 720,
      style: {},
      clientWidth: 1280,
      clientHeight: 720,
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
      transferControlToOffscreen: () => ({ width: 1280, height: 720 }),
      getContext: () => null,
    });
    const windowObj = createEventTarget({
      crossOriginIsolated: true,
      innerWidth: 1280,
      innerHeight: 720,
      devicePixelRatio: 1,
      location: { origin: 'https://playgta6.local', search, href: `https://playgta6.local/${search}` },
      SharedArrayBuffer,
      WebAssembly,
    });
    const documentObj = createEventTarget({
      visibilityState: 'visible',
      hidden: false,
      pointerLockElement: null,
      getElementById: () => null,
      querySelector: () => null,
      createElement: () => canvas,
    });
    const navigatorObj = {
      hardwareConcurrency: 8,
      deviceMemory: 16,
      userAgent: 'TestChrome/130',
      gpu: {
        async requestAdapter() {
          return {
            features: new Set(),
            limits: {},
            info: { vendor: 'mock', architecture: 'test', description: 'Mock GPU' },
          };
        },
        getPreferredCanvasFormat: () => 'bgra8unorm',
      },
    };
    const fetchImpl = async (url) => {
      const s = String(url);
      if (s.includes('/api/status')) {
        return {
          ok: true,
          status: 200,
          headers: { get: () => 'application/json' },
          json: async () => ({
            ok: true,
            coopCoep: true,
            hasWasmBinary: true,
            runtimeWasm: '/dist/runtime.wasm',
            gameDirConfigured: true,
          }),
        };
      }
      return { ok: false, status: 404, headers: { get: () => null }, json: async () => ({}) };
    };
    const hud = {
      setStatus() {},
      setPhase() {},
      setProgress() {},
      setDiagnostics() {},
      setCapabilities() {},
      appendLog() {},
      showError() {},
      hideError() {},
      update() {},
      destroy() {},
    };
    const app = bootstrapPlayGta6App({
      windowObj,
      documentObj,
      navigatorObj,
      fetchImpl,
      canvas,
      hud,
      now: () => 1000,
      raf: () => 1,
      cancelRaf() {},
      setInterval: () => 1,
      clearInterval() {},
      enableBootOrchestrator: false,
      createWasmWorker: () => mockWorker,
    });
    try {
      const started = await app.start();
      assert.equal(started.ok, true);
      return posted[0];
    } finally {
      await app.destroy();
    }
  };

  const defaultInit = await runBootstrapWithSearch('');
  assert.equal('visualProbe' in defaultInit, false);
  assert.equal('visualProbe' in loaderMod.applySkipShadersToGpuInit({}, defaultInit), false);

  const disabledInit = await runBootstrapWithSearch('?visualProbe=0');
  assert.equal('visualProbe' in disabledInit, false);
  assert.equal('visualProbe' in loaderMod.applySkipShadersToGpuInit({}, disabledInit), false);

  const camelInit = await runBootstrapWithSearch('?visualProbe=1');
  assert.equal(camelInit.visualProbe, true);
  assert.equal(loaderMod.applySkipShadersToGpuInit({}, camelInit).visualProbe, true);

  const snakeInit = await runBootstrapWithSearch('?visual_probe=1');
  assert.equal(snakeInit.visualProbe, true);
  assert.equal(loaderMod.applySkipShadersToGpuInit({}, snakeInit).visualProbe, true);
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

test('default visualProbe thresholds skip 2D menu frames (23 draws, 3 passes) and capture 3D world frame (120 draws, 12 passes) as heavy=#1', async () => {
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
        logFn: (line) => logs.push(line),
      },
    });

    const proc = handler.processor;
    assert.equal(proc._visualProbe.config.minDrawsForHeavy, 100);
    assert.equal(proc._visualProbe.config.minPassesForHeavy, 10);

    const { hdr298 } = attachSceneTextures(proc, harness.payloadByTex);
    proc.pipelines.set(7, { destroyed: false });
    proc._pipelineMeta.set(7, {
      id: 7,
      topology: 'triangle-list',
      cullMode: 'back',
      depthCompare: 'greater-equal',
      depthWriteEnabled: true,
      isV2: true,
      expectsGroup0: false,
    });

    const submitMultiPassFrame = (drawsPerPassList) => {
      const begin = createPacketBuilder();
      begin.push(OPCODES.BEGIN_FRAME, 0);
      proc.executeCommandBuffer(begin.finish());
      for (let p = 0; p < drawsPerPassList.length; p += 1) {
        const desc = {
          colorAttachments: [
            { view: hdr298.createView(), textureId: 298, loadOp: 'clear', storeOp: 'store' },
          ],
        };
        proc._passCommands.push({
          type: 'renderState',
          run(ctl) {
            ctl.beginRenderPass(desc);
          },
        });
        const draws = createPacketBuilder();
        draws.push(OPCODES.SET_PIPELINE, 4, (dv, o) => dv.setUint32(o, 7, true));
        for (let d = 0; d < drawsPerPassList[p]; d += 1) {
          draws.push(OPCODES.DRAW, 16, (dv, o) => {
            dv.setUint32(o, 3, true);
            dv.setUint32(o + 4, 1, true);
          });
        }
        proc.executeCommandBuffer(draws.finish());
      }
      const present = createPacketBuilder();
      present.push(OPCODES.PRESENT, 0);
      proc.executeCommandBuffer(present.finish());
    };

    // 5 consecutive 2D menu/UI frames (23 draws, 3 passes) must NOT burn heavy capture slots.
    for (let f = 0; f < 5; f += 1) {
      submitMultiPassFrame([8, 8, 7]);
    }
    // Also a high-draw 2D UI frame (120 draws, 3 passes) must NOT burn a slot due to minPassesForHeavy=10.
    submitMultiPassFrame([40, 40, 40]);

    assert.equal(proc.frameCount, 6);
    assert.equal(logs.length, 0, '2D menu/UI frames must not emit visual probe logs under default thresholds');
    assert.equal(harness.copyCalls.length, 0, '2D menu/UI frames must not trigger texture readback');
    assert.equal(proc._lastVisualProbeCapturePromise, undefined);

    // 3D world frame (120 draws across 12 passes) MUST capture as heavy=#1.
    submitMultiPassFrame(new Array(12).fill(10));
    assert.equal(proc.frameCount, 7);
    assert.ok(proc._lastVisualProbeCapturePromise, '3D world frame should schedule async texture capture');
    await proc._lastVisualProbeCapturePromise;

    const drawsLog = logs.find((l) => typeof l === 'string' && l.startsWith('[visual_probe_draws] '));
    assert.ok(drawsLog, '3D world frame must emit [visual_probe_draws]');
    const drawsJson = JSON.parse(drawsLog.slice('[visual_probe_draws] '.length));
    assert.equal(drawsJson.frameIndex, 7);
    assert.equal(drawsJson.heavyFrame, 1);
    assert.equal(drawsJson.passCount, 12);
    assert.equal(drawsJson.totalDraws, 120);

    const texLog = logs.find((l) => typeof l === 'string' && l.startsWith('[visual_probe_textures] '));
    assert.ok(texLog, '3D world frame must emit [visual_probe_textures]');
    const texJson = JSON.parse(texLog.slice('[visual_probe_textures] '.length));
    assert.equal(texJson.frameIndex, 7);
    assert.ok(texJson.textures.length > 0);
    for (const tex of texJson.textures) {
      assert.equal(typeof tex.stats.minVal, 'number');
      assert.equal(typeof tex.stats.maxVal, 'number');
      assert.equal(typeof tex.stats.meanVal, 'number');
      assert.equal(typeof tex.stats.nonZeroPct, 'number');
      assert.equal(typeof tex.stats.nanCount, 'number');
    }
  });
});

test('early pendingAsyncPipelineSkips in wgpu_pass_present_flush_ops.js and render_state_packets.js increment _visualProbePass.drawCount and skippedCount with pending shader hashes', async () => {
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
        minDrawsForHeavy: 2,
        minPassesForHeavy: 1,
        maxTexturesPerCapture: 4,
        maxReadbackBytes: 1024 * 1024,
        logFn: (line) => logs.push(line),
      },
    });

    const proc = handler.processor;
    const { hdr298 } = attachSceneTextures(proc, harness.payloadByTex);
    const rsExt = proc._getRenderStateExtension();

    // Register shader modules for pending HDR/Bloom/Tonemap pipelines (no live pipeline or _pipelineMeta yet).
    proc.shaderModules.set(701, { resolvedHash: '0x00000000aaaa0701' });
    proc.shaderModules.set(702, { resolvedHash: '0x00000000bbbb0702' });
    proc.shaderModules.set(703, { resolvedHash: '0x00000000cccc0703' });

    // Case 1: Pending async render pipeline filtered early in render_state_packets._preparePassCommandsForFlush()
    // before flushPresent() runs executePresentRenderDraw.
    const PENDING_RENDER_PIPE_ID = 501;
    assert.ok(rsExt && rsExt.pendingAsyncRenderPipelines instanceof Map);
    rsExt.pendingAsyncRenderPipelines.set(PENDING_RENDER_PIPE_ID, {
      shaderIdA: 701,
      shaderIdB: 702,
      _rawShaderIdA: 701,
      _rawShaderIdB: 702,
      _pinned: false,
    });

    // Case 2: Pending async compute pipeline hitting early pendingAsyncPipelineSkips++ in wgpu_pass_present_flush_ops.js
    // (lines 428-433 / 521-526) while a _visualProbePass is active.
    const PENDING_COMPUTE_PIPE_ID = 602;
    proc._pendingRangedPipelines.set(PENDING_COMPUTE_PIPE_ID, {
      id: PENDING_COMPUTE_PIPE_ID,
      kind: 'compute2',
      opcode: 0,
      shaderIds: [703],
    });

    const begin = createPacketBuilder();
    begin.push(OPCODES.BEGIN_FRAME, 0);
    proc.executeCommandBuffer(begin.finish());

    // Pass 0: HDR 298 pass with 2 draws against pending async render pipeline 501.
    const hdrDesc = {
      colorAttachments: [
        { view: hdr298.createView(), textureId: 298, loadOp: 'clear', storeOp: 'store' },
      ],
    };
    proc._passCommands.push({
      type: 'renderState',
      run(ctl) {
        ctl.beginRenderPass(hdrDesc);
      },
    });
    const hdrDraws = createPacketBuilder();
    hdrDraws.push(OPCODES.SET_PIPELINE, 4, (dv, o) => dv.setUint32(o, PENDING_RENDER_PIPE_ID, true));
    hdrDraws.push(OPCODES.DRAW, 16, (dv, o) => {
      dv.setUint32(o, 3, true);
      dv.setUint32(o + 4, 1, true);
    });
    hdrDraws.push(OPCODES.DRAW, 16, (dv, o) => {
      dv.setUint32(o, 3, true);
      dv.setUint32(o + 4, 1, true);
    });
    proc.executeCommandBuffer(hdrDraws.finish());

    // Pass 1: Direct early pendingAsyncPipelineSkips in wgpu_pass_present_flush_ops.js (dispatchCompute with pending pipeline).
    proc._passCommands.push({
      type: 'renderState',
      run(ctl) {
        ctl.beginRenderPass(hdrDesc);
      },
    });
    proc._passCommands.push({
      type: 'renderState',
      run() {
        proc._presentState.activeComputePipelineId = PENDING_COMPUTE_PIPE_ID;
      },
    });
    proc._passCommands.push({
      type: 'dispatchCompute',
      workgroupX: 1,
      workgroupY: 1,
      workgroupZ: 1,
    });

    const present = createPacketBuilder();
    present.push(OPCODES.PRESENT, 0);
    proc.executeCommandBuffer(present.finish());

    assert.ok(proc._lastVisualProbeCapturePromise, 'heavy skipped frame should still capture via visualProbe');
    await proc._lastVisualProbeCapturePromise;

    const drawsLog = logs.find((l) => typeof l === 'string' && l.startsWith('[visual_probe_draws] '));
    assert.ok(drawsLog, 'must emit [visual_probe_draws] log for skipped passes');
    const drawsJson = JSON.parse(drawsLog.slice('[visual_probe_draws] '.length));
    assert.equal(drawsJson.passCount, 2);
    assert.equal(drawsJson.totalDraws, 3);
    assert.equal(drawsJson.totalDrawn, 0);
    assert.equal(drawsJson.totalSkipped, 3);

    const p0 = drawsJson.passes[0];
    assert.equal(p0.drawCount, 2);
    assert.equal(p0.drawnCount, 0);
    assert.equal(p0.skippedCount, 2);
    assert.equal(p0.vertexShaderHash, '0x00000000aaaa0701');
    assert.equal(p0.fragmentShaderHash, '0x00000000bbbb0702');

    const p1 = drawsJson.passes[1];
    assert.equal(p1.drawCount, 1);
    assert.equal(p1.drawnCount, 0);
    assert.equal(p1.skippedCount, 1);
    assert.equal(p1.vertexShaderHash, '0x00000000cccc0703');
  });
});

test('mid-frame non-Present flushes preserve accumulated _visualProbeFramePasses until true Present commits and resets them', async () => {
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
        heavyFrames: [1, 2],
        minDrawsForHeavy: 4,
        minPassesForHeavy: 3,
        maxTexturesPerCapture: 8,
        maxReadbackBytes: 1024 * 1024,
        logFn: (line) => logs.push(line),
      },
    });

    const proc = handler.processor;
    const { hdr298, depth305, gBuf } = attachSceneTextures(proc, harness.payloadByTex);
    const registerPassPipeline = (id, colorFormats, depthFormat) => {
      proc.pipelines.set(id, { destroyed: false });
      const meta = {
        id,
        topology: 'triangle-list',
        cullMode: 'back',
        depthCompare: 'greater-equal',
        depthWriteEnabled: true,
        isV2: true,
        expectsGroup0: false,
      };
      Object.defineProperties(meta, {
        colorFormats: { value: colorFormats, enumerable: false },
        depthFormat: { value: depthFormat, enumerable: false },
      });
      proc._pipelineMeta.set(id, meta);
    };
    registerPassPipeline(7, [], 'depth32float');
    registerPassPipeline(8, ['rgb10a2unorm'], 'depth32float');
    registerPassPipeline(9, ['rgba16float'], null);
    registerPassPipeline(10, ['bgra8unorm'], null);

    const enqueueOffscreenPass = (desc, pipelineId, drawCount) => {
      const decodedColors = (desc.colorAttachments || []).map((c) => ({
        textureId: c.textureId,
        format: c.view && c.view.texture ? c.view.texture.format : undefined,
      }));
      const decodedDepth = desc.depthStencilAttachment
        ? {
            textureId: desc.depthStencilAttachment.textureId,
            format:
              desc.depthStencilAttachment.view && desc.depthStencilAttachment.view.texture
                ? desc.depthStencilAttachment.view.texture.format
                : undefined,
          }
        : null;
      proc._passCommands.push({
        type: 'renderState',
        _wgpuMeta: { kind: 'beginRenderPass' },
        _targetIsSwapchain: false,
        _decoded: { colors: decodedColors, depthStencil: decodedDepth },
        run(ctl) {
          ctl.beginRenderPass(desc);
        },
      });
      const draws = createPacketBuilder();
      draws.push(OPCODES.SET_PIPELINE, 4, (dv, o) => dv.setUint32(o, pipelineId, true));
      for (let d = 0; d < drawCount; d += 1) {
        draws.push(OPCODES.DRAW, 16, (dv, o) => {
          dv.setUint32(o, 3, true);
          dv.setUint32(o + 4, 1, true);
        });
      }
      proc.executeCommandBuffer(draws.finish());
    };

    // Frame 1: 3 submit chunks (2 mid-frame offscreen readbackOnly/submitSplit flushes + final Present).
    const begin = createPacketBuilder();
    begin.push(OPCODES.BEGIN_FRAME, 0);
    proc.executeCommandBuffer(begin.finish());

    // Chunk 1: offscreen Depth + G-buffer passes (does NOT touch swapchain -> _earlyFlushedThisFrame stays false).
    enqueueOffscreenPass(
      {
        colorAttachments: [],
        depthStencilAttachment: {
          view: depth305.createView(),
          textureId: 305,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      },
      7,
      2
    );
    enqueueOffscreenPass(
      {
        colorAttachments: [{ view: gBuf.createView(), textureId: 402, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: {
          view: depth305.createView(),
          textureId: 305,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
      },
      8,
      3
    );
    proc._passDispatch.submitSplit(proc);
    assert.equal(proc._earlyFlushedThisFrame, false, 'offscreen submitSplit must not require swapchain target');
    assert.equal(proc._passDispatch._visualProbePass, null);
    assert.equal(
      Array.isArray(proc._passDispatch._visualProbeFramePasses) && proc._passDispatch._visualProbeFramePasses.length,
      2,
      'Chunk 1 offscreen passes must be preserved after submitSplit'
    );
    assert.equal(logs.length, 0, 'mid-frame submitSplit must not emit [visual_probe_draws]');

    // Chunk 2: offscreen HDR pass flushed via readbackOnly flushPresent.
    enqueueOffscreenPass(
      {
        colorAttachments: [{ view: hdr298.createView(), textureId: 298, loadOp: 'clear', storeOp: 'store' }],
      },
      9,
      4
    );
    proc._flushPresent({ readbackOnly: true });
    proc._clearPassCommands();
    assert.equal(proc._earlyFlushedThisFrame, false);
    assert.equal(
      proc._passDispatch._visualProbeFramePasses.length,
      3,
      'Chunk 2 offscreen pass must append onto Chunk 1 passes'
    );
    assert.equal(logs.length, 0, 'readbackOnly flush must not emit [visual_probe_draws]');

    // Chunk 3: final UI/post swapchain pass + true Present.
    const finalChunk = createPacketBuilder();
    finalChunk.push(OPCODES.SET_PIPELINE, 4, (dv, o) => dv.setUint32(o, 10, true));
    finalChunk.push(OPCODES.DRAW, 16, (dv, o) => {
      dv.setUint32(o, 3, true);
      dv.setUint32(o + 4, 1, true);
    });
    finalChunk.push(OPCODES.PRESENT, 0);
    proc.executeCommandBuffer(finalChunk.finish());

    assert.equal(proc.frameCount, 1);
    assert.equal(proc._passDispatch._visualProbePass, null, 'Present must reset active _visualProbePass');
    assert.equal(
      proc._passDispatch._visualProbeFramePasses,
      null,
      'Present must reset accumulated _visualProbeFramePasses'
    );
    assert.ok(proc._lastVisualProbeCapturePromise);
    await proc._lastVisualProbeCapturePromise;

    const drawsLog = logs.find((l) => typeof l === 'string' && l.startsWith('[visual_probe_draws] '));
    assert.ok(drawsLog, 'true Present must emit [visual_probe_draws]');
    const drawsJson = JSON.parse(drawsLog.slice('[visual_probe_draws] '.length));
    assert.equal(drawsJson.frameIndex, 1);
    assert.equal(drawsJson.passCount, 4, 'all 4 passes across all 3 chunks must be emitted');
    assert.equal(drawsJson.totalDraws, 10);
    assert.equal(drawsJson.totalDrawn, 10);
    assert.deepEqual(
      drawsJson.passes.map((p) => p.passIdx),
      [0, 1, 2, 3],
      'passIdx must remain strictly monotonic across mid-frame submit chunks'
    );
    assert.equal(drawsJson.passes[0].depthTarget.id, 305);
    assert.equal(drawsJson.passes[0].drawCount, 2);
    assert.equal(drawsJson.passes[1].colorTargets[0].id, 402);
    assert.equal(drawsJson.passes[1].drawCount, 3);
    assert.equal(drawsJson.passes[2].colorTargets[0].id, 298);
    assert.equal(drawsJson.passes[2].drawCount, 4);
    assert.equal(drawsJson.passes[3].colorTargets[0].id, 'swapchain');
    assert.equal(drawsJson.passes[3].drawCount, 1);

    // Verify next frame starts clean with zero leakage from Frame 1, and MAX_RECORDED_PASSES = 2048 cap holds.
    logs.length = 0;
    proc._passDispatch._visualProbeFramePasses = new Array(2048).fill(null).map((_, idx) => ({
      passIdx: idx,
      colorTargets: [],
      depthTarget: null,
      drawCount: 1,
      drawnCount: 1,
      skippedCount: 0,
    }));
    proc._passDispatch._beginVisualProbeRenderPass(proc, true, null, 'bgra8unorm', 'load');
    assert.equal(proc._passDispatch._visualProbePass, null, 'passes past MAX_RECORDED_PASSES=2048 must not be recorded');
    proc._passDispatch._visualProbePass = { passIdx: 2048, drawCount: 1 };
    proc._passDispatch._flushVisualProbeActivePass();
    assert.equal(
      proc._passDispatch._visualProbeFramePasses.length,
      2048,
      '_visualProbeFramePasses must remain strictly bounded at MAX_RECORDED_PASSES=2048'
    );
    // BEGIN_FRAME resets frame state cleanly.
    const nextBegin = createPacketBuilder();
    nextBegin.push(OPCODES.BEGIN_FRAME, 0);
    proc.executeCommandBuffer(nextBegin.finish());
    assert.equal(proc._passDispatch._visualProbeFramePasses, null);
  });
});
