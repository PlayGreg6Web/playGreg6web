import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const binkMod = require('../web/workers/bink_presenter.js');
const bridgeMod = require('../web/workers/splash_frame_bridge.js');
const swapchainMod = require('../web/workers/wgpu_swapchain.js');

const {
  BinkVideoPresenter,
  BINK_PIXEL_FORMAT,
  BINK_CHROMA_ORDER,
  BINK_LOAD_OP,
} = binkMod;

const {
  SplashFrameBridge,
  PIXEL_FORMAT,
  CHROMA_ORDER,
  LOAD_OP,
} = bridgeMod;

const { WgpuSwapchain } = swapchainMod;

function createInstrumentedWebGpuDevice(label = 'dev-0') {
  let resolveLost;
  const lost = new Promise((resolve) => {
    resolveLost = resolve;
  });

  let nextTextureId = 1;
  let nextBufferId = 1;
  let nextBindGroupId = 1;
  let nextPipelineId = 1;
  let nextShaderId = 1;
  let nextSamplerId = 1;
  let nextEncoderId = 1;

  const counts = {
    createTexture: 0,
    createView: 0,
    createBuffer: 0,
    createBindGroup: 0,
    createRenderPipeline: 0,
    createShaderModule: 0,
    createSampler: 0,
    writeTexture: 0,
    writeBuffer: 0,
    copyExternalImageToTexture: 0,
    submit: 0,
  };

  const createdTextures = [];
  const encoderDescriptors = [];
  const renderPassDescriptors = [];
  const writeTextureRefs = [];
  const writeTextureSnapshots = [];
  const copyExtRefs = [];
  const submitBatchRefs = [];

  const queue = {
    writeTexture(dest, data, dataLayout, size) {
      counts.writeTexture += 1;
      writeTextureRefs.push({ dest, origin: dest.origin, dataLayout, size, data });
      const bytes =
        data instanceof Uint8Array
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset || 0, data.byteLength);
      writeTextureSnapshots.push({
        label: dest.texture && dest.texture.label,
        bytesPerRow: dataLayout.bytesPerRow,
        width: size.width,
        height: size.height,
        data: bytes,
      });
    },
    writeBuffer(buffer, offset, data) {
      counts.writeBuffer += 1;
      if (buffer && buffer._backing) {
        const bytes =
          data instanceof Uint8Array
            ? data
            : ArrayBuffer.isView(data)
              ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
              : new Uint8Array(data);
        buffer._backing.set(bytes, offset);
      }
    },
    copyExternalImageToTexture(source, dest, copySize) {
      counts.copyExternalImageToTexture += 1;
      copyExtRefs.push({ source, dest, copySize, image: source.source, texture: dest.texture });
    },
    submit(commandBuffers) {
      counts.submit += 1;
      submitBatchRefs.push(commandBuffers);
    },
  };

  const device = {
    label,
    lost,
    queue,
    counts,
    createdTextures,
    encoderDescriptors,
    renderPassDescriptors,
    writeTextureRefs,
    writeTextureSnapshots,
    copyExtRefs,
    submitBatchRefs,

    triggerLost(info = { reason: 'unknown', message: 'simulated device lost' }) {
      resolveLost(info);
    },

    createTexture(desc) {
      counts.createTexture += 1;
      const id = nextTextureId++;
      const texture = {
        kind: 'GPUTexture',
        id,
        label: desc.label,
        desc: { ...desc, size: { ...desc.size } },
        usage: desc.usage || 0,
        destroyed: false,
        destroyCalls: 0,
        viewCalls: 0,
        createView(viewDesc) {
          counts.createView += 1;
          this.viewCalls += 1;
          return {
            kind: 'GPUTextureView',
            id: `tex-${id}-view-${this.viewCalls}`,
            textureId: id,
            format: viewDesc ? viewDesc.format : desc.format,
          };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCalls += 1;
        },
      };
      createdTextures.push(texture);
      return texture;
    },

    createBuffer(desc) {
      counts.createBuffer += 1;
      const id = nextBufferId++;
      return {
        kind: 'GPUBuffer',
        id,
        size: desc.size,
        _backing: new Uint8Array(desc.size),
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },

    createShaderModule(desc) {
      counts.createShaderModule += 1;
      return { kind: 'GPUShaderModule', id: nextShaderId++, desc };
    },

    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', desc };
    },

    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', desc };
    },

    createRenderPipeline(desc) {
      counts.createRenderPipeline += 1;
      const id = nextPipelineId++;
      return {
        kind: 'GPURenderPipeline',
        id,
        desc,
        getBindGroupLayout(index) {
          return { kind: 'GPUBindGroupLayout', pipelineId: id, index };
        },
      };
    },

    createSampler(desc) {
      counts.createSampler += 1;
      return { kind: 'GPUSampler', id: nextSamplerId++, desc };
    },

    createBindGroup(desc) {
      counts.createBindGroup += 1;
      return {
        kind: 'GPUBindGroup',
        id: nextBindGroupId++,
        label: desc.label,
        entries: desc.entries.map((e) => ({ binding: e.binding, resource: e.resource })),
      };
    },

    createCommandEncoder(desc) {
      encoderDescriptors.push(desc);
      const id = nextEncoderId++;
      return {
        id,
        beginRenderPass(passDesc) {
          renderPassDescriptors.push(passDesc);
          return {
            setPipeline() {},
            setViewport() {},
            setScissorRect() {},
            setBindGroup() {},
            draw() {},
            end() {},
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer', id };
        },
      };
    },
  };

  return device;
}

test('BinkVideoPresenter keeps allowUnalignedDirectUpload=false default and reuses descriptors, views, bind groups, and scratch views in steady state', () => {
  const device = createInstrumentedWebGpuDevice('bink-steady');
  const presenter = new BinkVideoPresenter({ device, targetFps: 60 });
  assert.equal(presenter.allowUnalignedDirectUpload, false);

  const width = 640;
  const height = 360;
  const uvW = width / 2;
  const uvH = height / 2;
  const yPlane = new Uint8Array(width * height);
  const uPlane = new Uint8Array(uvW * uvH);
  const vPlane = new Uint8Array(uvW * uvH);
  const targetView = { kind: 'GPUTextureView', id: 'swap-target' };

  // Warm both double-buffer slots (frames 0 and 1).
  for (let i = 0; i < 2; i += 1) {
    yPlane.fill(20 + i);
    uPlane.fill(100 + i);
    vPlane.fill(140 + i);
    presenter.uploadYuv420Frame({ y: yPlane, u: uPlane, v: vPlane, width, height });
    const enc = device.createCommandEncoder({ label: 'warm' });
    presenter.presentFrame(enc, targetView, 1280, 720, { nowMs: i * 16.667 });
  }

  const warmSnapshot = { ...device.counts };
  const refStart = device.writeTextureRefs.length;
  const rpStart = device.renderPassDescriptors.length;

  // Present 20 steady-state frames: zero createTexture, createView, createBindGroup, writeBuffer.
  for (let i = 2; i < 22; i += 1) {
    yPlane.fill(20 + (i & 0x3f));
    uPlane.fill(100 + (i & 0x1f));
    vPlane.fill(140 + (i & 0x1f));
    presenter.uploadYuv420Frame({ y: yPlane, u: uPlane, v: vPlane, width, height });
    const enc = device.createCommandEncoder({ label: 'steady' });
    presenter.presentFrame(enc, targetView, 1280, 720, { nowMs: i * 16.667 });
  }

  assert.equal(device.counts.createTexture, warmSnapshot.createTexture);
  assert.equal(device.counts.createView, warmSnapshot.createView);
  assert.equal(device.counts.createBindGroup, warmSnapshot.createBindGroup);
  assert.equal(device.counts.createRenderPipeline, warmSnapshot.createRenderPipeline);
  assert.equal(device.counts.writeBuffer, warmSnapshot.writeBuffer);
  assert.equal(presenter.getStats().scratchAllocations, 1);

  // Verify writeTexture descriptors, scratch subarray views, and render-pass descriptors are reused by reference identity.
  const firstSteadyWrite = device.writeTextureRefs[refStart];
  const firstSteadyUData = device.writeTextureRefs[refStart + 1].data;
  const firstSteadyVData = device.writeTextureRefs[refStart + 2].data;
  for (let i = refStart; i < device.writeTextureRefs.length; i += 1) {
    const rec = device.writeTextureRefs[i];
    assert.equal(rec.dest, firstSteadyWrite.dest);
    assert.equal(rec.origin, firstSteadyWrite.origin);
    assert.equal(rec.dataLayout, firstSteadyWrite.dataLayout);
    assert.equal(rec.size, firstSteadyWrite.size);
  }
  // U and V planes (both 512*180 aligned scratch) reuse the exact same cached subarray view!
  assert.equal(firstSteadyUData, firstSteadyVData);
  assert.equal(device.writeTextureRefs[refStart + 4].data, firstSteadyUData);

  const firstSteadyRp = device.renderPassDescriptors[rpStart];
  for (let i = rpStart + 1; i < device.renderPassDescriptors.length; i += 1) {
    assert.equal(device.renderPassDescriptors[i], firstSteadyRp);
  }

  // Zero-alloc getStats(out) & getPacingStats(out) parity.
  const statsOut = {};
  const statsFresh = presenter.getStats();
  assert.equal(presenter.getStats(statsOut), statsOut);
  assert.deepEqual(statsOut, statsFresh);

  const pacingOut = {};
  const pacingFresh = presenter.getPacingStats();
  assert.equal(presenter.getPacingStats(pacingOut), pacingOut);
  assert.deepEqual(pacingOut, pacingFresh);

  // Exact pixel parity on last frame (i = 21: y = 41, u = 121, v = 161).
  const lastThree = device.writeTextureSnapshots.slice(-3);
  assert.equal(lastThree[0].data[0], 41);
  assert.equal(lastThree[0].data[width - 1], 41);
  assert.equal(lastThree[1].data[0], 121);
  assert.equal(lastThree[1].data[uvW - 1], 121);
  assert.equal(lastThree[1].data[uvW], 0); // padding tail strictly zeroed
  assert.equal(lastThree[2].data[0], 161);
  assert.equal(lastThree[2].data[uvW - 1], 161);

  presenter.destroy();
});

test('BinkVideoPresenter zero-alloc BGRA8, uploadExternalImage, bindExternalTexture reuse, and device.lost / resize / destroy invalidation', async () => {
  const device1 = createInstrumentedWebGpuDevice('bink-ext-1');
  const presenter = new BinkVideoPresenter({ device: device1, doubleBuffer: true, targetFps: 60 });
  const targetView = { kind: 'GPUTextureView', id: 'swap-0' };

  // 1) BGRA8 steady-state reuse & exact pixel parity.
  const bgra = new Uint8Array(64 * 8 * 4);
  for (let p = 0; p < 64 * 8; p += 1) {
    bgra[p * 4] = 0x12; // B
    bgra[p * 4 + 1] = 0x34; // G
    bgra[p * 4 + 2] = 0x56; // R
    bgra[p * 4 + 3] = 0xff; // A
  }
  presenter.uploadBgraFrame(bgra, 64, 8, { strideBytes: 256 });
  presenter.presentFrame(device1.createCommandEncoder({}), targetView, 640, 360, { nowMs: 0 });
  presenter.uploadBgraFrame(bgra, 64, 8, { strideBytes: 256 });
  presenter.presentFrame(device1.createCommandEncoder({}), targetView, 640, 360, { nowMs: 16 });
  const afterBgraWarm = { ...device1.counts };

  for (let i = 0; i < 6; i += 1) {
    presenter.uploadBgraFrame(bgra, 64, 8, { strideBytes: 256 });
    presenter.presentFrame(device1.createCommandEncoder({}), targetView, 640, 360, {
      nowMs: 32 + i * 16,
    });
  }
  assert.equal(device1.counts.createTexture, afterBgraWarm.createTexture);
  assert.equal(device1.counts.createView, afterBgraWarm.createView);
  assert.equal(device1.counts.createBindGroup, afterBgraWarm.createBindGroup);
  const lastBgra = device1.writeTextureSnapshots[device1.writeTextureSnapshots.length - 1];
  assert.equal(lastBgra.data[0], 0x12);
  assert.equal(lastBgra.data[1], 0x34);
  assert.equal(lastBgra.data[2], 0x56);
  assert.equal(lastBgra.data[3], 0xff);

  // 2) uploadExternalImage reuses copyExternalImageToTexture descriptors without retaining source/texture.
  const extImg1 = { kind: 'ImageBitmap', id: 'bmp-1' };
  const extImg2 = { kind: 'ImageBitmap', id: 'bmp-2' };
  presenter.uploadExternalImage(extImg1, 64, 8);
  presenter.presentFrame(device1.createCommandEncoder({}), targetView, 640, 360, { nowMs: 200 });
  presenter.uploadExternalImage(extImg2, 64, 8);
  presenter.presentFrame(device1.createCommandEncoder({}), targetView, 640, 360, { nowMs: 216 });
  assert.equal(device1.copyExtRefs.length, 2);
  assert.equal(device1.copyExtRefs[0].source, device1.copyExtRefs[1].source);
  assert.equal(device1.copyExtRefs[0].dest, device1.copyExtRefs[1].dest);
  assert.equal(device1.copyExtRefs[0].copySize, device1.copyExtRefs[1].copySize);
  assert.equal(device1.copyExtRefs[1].source.source, null);
  assert.equal(device1.copyExtRefs[1].dest.texture, null);

  // 3) bindExternalTexture reuses cached GPUTextureView and GPUBindGroup across frames for the same external texture.
  const singlePresenter = new BinkVideoPresenter({ device: device1, doubleBuffer: false, targetFps: 60 });
  const extTex = device1.createTexture({
    label: 'caller-ext',
    size: { width: 32, height: 16, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: 0x16,
  });
  singlePresenter.bindExternalTexture(extTex, 32, 16);
  singlePresenter.presentFrame(device1.createCommandEncoder({}), targetView, 320, 180, { nowMs: 0 });
  const extViewsAfterFirst = extTex.viewCalls;
  const bgAfterFirst = device1.counts.createBindGroup;
  assert.equal(extViewsAfterFirst, 1);

  for (let i = 1; i <= 8; i += 1) {
    singlePresenter.bindExternalTexture(extTex, 32, 16);
    singlePresenter.presentFrame(device1.createCommandEncoder({}), targetView, 320, 180, {
      nowMs: i * 16,
    });
  }
  assert.equal(extTex.viewCalls, 1, 'steady-state bindExternalTexture must not re-call createView');
  assert.equal(
    device1.counts.createBindGroup,
    bgAfterFirst,
    'steady-state bindExternalTexture must not re-call createBindGroup'
  );

  // Resize invalidates bind-group cache cleanly.
  singlePresenter.resize(640, 360);
  assert.equal(singlePresenter.bindGroupCacheSize, 0);
  singlePresenter.presentFrame(device1.createCommandEncoder({}), targetView, 640, 360, { nowMs: 200 });
  assert.equal(device1.counts.createBindGroup, bgAfterFirst + 1);

  // 4) device.lost automatically invalidates slots, pipeline, and bind-group cache, and recovers cleanly via setDevice().
  const texturesBeforeLoss = device1.createdTextures.filter((t) => t !== extTex);
  device1.triggerLost({ reason: 'unknown', message: 'GPU reset' });
  await device1.lost;
  await Promise.resolve();

  assert.equal(presenter.bindGroupCacheSize, 0);
  assert.equal(presenter.getStats().hasFrame, false);
  assert.equal(presenter.getStats().pipelineReady, false);
  for (const tex of texturesBeforeLoss) {
    assert.equal(tex.destroyed, true, `expected texture ${tex.label} destroyed on device.lost`);
  }
  // External texture is caller-owned and must NOT be destroyed by presenter.
  assert.equal(extTex.destroyed, false);

  const device2 = createInstrumentedWebGpuDevice('bink-ext-2');
  presenter.setDevice(device2);
  presenter.uploadBgraFrame(bgra, 64, 8, { strideBytes: 256 });
  const recoveredRes = presenter.presentFrame(device2.createCommandEncoder({}), targetView, 640, 360, {
    nowMs: 300,
  });
  assert.equal(recoveredRes.presented, true);
  assert.ok(device2.counts.createTexture >= 2);
  assert.equal(device2.counts.createBindGroup, 1);

  presenter.destroy();
  singlePresenter.destroy();
  assert.equal(presenter.bindGroupCacheSize, 0);
  assert.equal(singlePresenter.bindGroupCacheSize, 0);
});

test('SplashFrameBridge steady-state YUV420P/YVU, NV12, and external ImageBitmap reuse scratch descriptors, pools, and external scratch textures', () => {
  const device = createInstrumentedWebGpuDevice('bridge-steady');
  const uploadPayloads = [];
  const presentOptsSeen = [];

  // 1) Spy presenter verifies descriptor reuse across YUV420P and NV12 (zero clone in pushNv12Frame).
  const spyPresenter = {
    uploadFrame(desc) {
      return desc.format === PIXEL_FORMAT.NV12
        ? this.uploadNv12Frame(desc)
        : this.uploadYuv420Frame(desc);
    },
    uploadYuv420Frame(desc) {
      uploadPayloads.push({ kind: 'yuv', ref: desc, y0: desc.y[0], u0: desc.u[0], v0: desc.v[0] });
      return { format: desc.format, chromaOrder: desc.chromaOrder };
    },
    uploadNv12Frame(desc) {
      uploadPayloads.push({ kind: 'nv12', ref: desc, y0: desc.y[0], uv0: desc.uv[0] });
      return { format: desc.format, chromaOrder: desc.chromaOrder };
    },
    presentFrame(_enc, _view, _w, _h, opts) {
      presentOptsSeen.push(opts);
      return { presented: true, viewport: { x: 0, y: 0, width: 1280, height: 720 }, loadOp: opts.loadOp };
    },
    shouldAdvance() {
      return true;
    },
  };

  const bridge = new SplashFrameBridge({
    presenter: spyPresenter,
    zeroCopy: true,
    maxQueueDepth: 3,
    chromaOrder: CHROMA_ORDER.YVU,
    loadOp: LOAD_OP.LOAD,
  });

  const y = new Uint8Array(64 * 32);
  const cr = new Uint8Array(32 * 16);
  const cb = new Uint8Array(32 * 16);
  const uv = new Uint8Array(32 * 16 * 2);
  const targetView = { kind: 'GPUTextureView', id: 'swap-bridge' };
  const resultOut = {};

  for (let i = 0; i < 12; i += 1) {
    y.fill(30 + i);
    cr.fill(80 + i);
    cb.fill(160 + i);
    bridge.pushRawFrame({
      width: 64,
      height: 32,
      format: PIXEL_FORMAT.YUV420P,
      planes: { y, cr, cb },
      timestampMs: i * 16,
    });
    const r = bridge.renderFrame(device, targetView, 1280, 720, i * 16, { out: resultOut });
    assert.equal(r, resultOut);
    assert.equal(r.presented, true);
    assert.equal(r.frameIndex, i);
    assert.equal(r.chromaOrder, CHROMA_ORDER.YVU);
    assert.equal(r.loadOp, LOAD_OP.LOAD);
  }

  // Exact descriptor object identity reused across all 12 YUV frames!
  assert.equal(uploadPayloads.length, 12);
  const yuvRef = uploadPayloads[0].ref;
  for (let i = 0; i < 12; i += 1) {
    assert.equal(uploadPayloads[i].ref, yuvRef);
    assert.equal(uploadPayloads[i].y0, 30 + i);
    assert.equal(uploadPayloads[i].u0, 80 + i);
    assert.equal(uploadPayloads[i].v0, 160 + i);
  }

  // Frozen encoder descriptor, frozen present options, and submit batch array all reused by identity.
  for (let i = 1; i < device.encoderDescriptors.length; i += 1) {
    assert.equal(device.encoderDescriptors[i], device.encoderDescriptors[0]);
    assert.equal(presentOptsSeen[i], presentOptsSeen[0]);
    assert.equal(device.submitBatchRefs[i], device.submitBatchRefs[0]);
  }
  assert.equal(device.submitBatchRefs[0][0], null, 'submit scratch must not retain GPUCommandBuffer');

  // Entry and planes pools stay bounded.
  assert.ok(bridge._entryPool.length >= 1 && bridge._entryPool.length <= bridge._poolCapacity);
  assert.ok(bridge._planesPool.length >= 1 && bridge._planesPool.length <= bridge._poolCapacity);

  // NV12 via pushNv12Frame reuses NV12 scratch descriptor across frames without cloning input frame.
  const nv12Start = uploadPayloads.length;
  for (let i = 0; i < 6; i += 1) {
    y.fill(50 + i);
    uv.fill(110 + i);
    bridge.pushNv12Frame({
      width: 64,
      height: 32,
      yPlane: y,
      uvPlane: uv,
      timestampMs: 500 + i * 16,
    });
    const r = bridge.renderFrame(device, targetView, 1280, 720, 500 + i * 16, { out: resultOut });
    assert.equal(r.presented, true);
    assert.equal(r.format, 'nv12');
  }
  const nv12Ref = uploadPayloads[nv12Start].ref;
  for (let i = nv12Start; i < uploadPayloads.length; i += 1) {
    assert.equal(uploadPayloads[i].ref, nv12Ref);
    assert.equal(uploadPayloads[i].y0, 50 + (i - nv12Start));
    assert.equal(uploadPayloads[i].uv0, 110 + (i - nv12Start));
  }

  // releaseSplashResources clears pools and upload scratch plane references.
  bridge.releaseSplashResources();
  assert.equal(bridge._entryPool.length, 0);
  assert.equal(bridge._planesPool.length, 0);
  assert.equal(bridge._uploadYuvDescScratch.y, null);
  assert.equal(bridge._uploadNv12DescScratch.y, null);
  bridge.destroy();

  // 2) Real BinkVideoPresenter + SplashFrameBridge external ImageBitmap scratch texture reuse & resize invalidation.
  const extDevice = createInstrumentedWebGpuDevice('bridge-ext');
  const extBridge = new SplashFrameBridge({ device: extDevice, targetFps: 1000 });
  for (let i = 0; i < 6; i += 1) {
    const bmp = { width: 32, height: 16, closeCalls: 0, close() { this.closeCalls += 1; } };
    extBridge.pushExternalImage(bmp, { timestampMs: i * 10 });
    const res = extBridge.renderFrame(extDevice, targetView, 320, 180, i * 10);
    assert.equal(res.presented, true);
    assert.equal(bmp.closeCalls, 1);
  }
  const extScratchTextures = extDevice.createdTextures.filter(
    (t) => t.label && t.label.startsWith('playgta6-splash-external-')
  );
  assert.equal(extScratchTextures.length, 1, 'same-size external frames must reuse 1 scratch GPUTexture');
  assert.equal(extScratchTextures[0].destroyed, false);

  // Resize external frame destroys old scratch texture and creates 1 replacement.
  const resizedBmp = { width: 64, height: 32, closeCalls: 0, close() { this.closeCalls += 1; } };
  extBridge.pushExternalImage(resizedBmp, { timestampMs: 100 });
  extBridge.renderFrame(extDevice, targetView, 320, 180, 100);
  const extScratchAfterResize = extDevice.createdTextures.filter(
    (t) => t.label && t.label.startsWith('playgta6-splash-external-')
  );
  assert.equal(extScratchAfterResize.length, 2);
  assert.equal(extScratchAfterResize[0].destroyed, true);
  assert.equal(extScratchAfterResize[1].destroyed, false);

  extBridge.destroy();
  assert.equal(extScratchAfterResize[1].destroyed, true);
});

test('WgpuSwapchain reuses cached canvas GPUTextureView, monomorphic render-pass descriptors, and zero-alloc getStats(out) with clean invalidation', async () => {
  const device1 = createInstrumentedWebGpuDevice('swap-1');

  let currentTexId = 1;
  let activeTexture = null;
  function makeSwapTexture() {
    const id = currentTexId++;
    return {
      kind: 'GPUTexture',
      id,
      viewCalls: 0,
      createView(desc) {
        this.viewCalls += 1;
        return {
          kind: 'GPUTextureView',
          id: `canvas-${id}-v${this.viewCalls}`,
          format: desc ? desc.format : 'bgra8unorm',
        };
      },
    };
  }
  activeTexture = makeSwapTexture();

  const context = {
    configureCalls: 0,
    unconfigureCalls: 0,
    configure() {
      this.configureCalls += 1;
    },
    unconfigure() {
      this.unconfigureCalls += 1;
    },
    getCurrentTexture() {
      return activeTexture;
    },
  };
  const canvas = {
    width: 0,
    height: 0,
    getContext(kind) {
      return kind === 'webgpu' ? context : null;
    },
  };

  let clockMs = 1000;
  const swapchain = new WgpuSwapchain({
    canvas,
    device: device1,
    context,
    format: 'bgra8unorm',
    depthFormat: 'depth24plus-stencil8',
    enableDepth: true,
    now: () => clockMs,
  });
  swapchain.configure({ width: 1280, height: 720 });

  // 1) Same currentTexture caches default view AND simple { format } view without re-calling createView().
  const v1 = swapchain.getRenderTargetView();
  const v2 = swapchain.getRenderTargetView();
  assert.equal(v1, v2);
  assert.equal(activeTexture.viewCalls, 1);

  const sv1 = swapchain.getRenderTargetView({ format: 'bgra8unorm-srgb' });
  const sv2 = swapchain.getRenderTargetView({ format: 'bgra8unorm-srgb' });
  assert.equal(sv1, sv2);
  assert.equal(sv1.format, 'bgra8unorm-srgb');
  assert.equal(activeTexture.viewCalls, 2);

  // New frame returns a new GPUTexture -> cache misses cleanly and creates a new view.
  const nextTex = makeSwapTexture();
  activeTexture = nextTex;
  const v3 = swapchain.getRenderTargetView();
  assert.notEqual(v3, v1);
  assert.equal(nextTex.viewCalls, 1);
  assert.equal(swapchain.getRenderTargetView(), v3);
  assert.equal(nextTex.viewCalls, 1);

  // 2) acquireRenderPassDescriptor reuses monomorphic scratch shells across frames while preserving exact keys.
  const rpClear1 = swapchain.acquireRenderPassDescriptor({
    clearColor: { r: 0.1, g: 0.2, b: 0.3, a: 1.0 },
    loadOp: 'clear',
    depthLoadOp: 'clear',
    stencilLoadOp: 'clear',
    stencilClearValue: 5,
  });
  const rpClear2 = swapchain.acquireRenderPassDescriptor({
    clearColor: [0.4, 0.5, 0.6, 1.0],
    loadOp: 'clear',
    depthLoadOp: 'clear',
    stencilLoadOp: 'clear',
    stencilClearValue: 9,
  });
  assert.equal(rpClear1, rpClear2);
  assert.equal(rpClear1.colorAttachments, rpClear2.colorAttachments);
  assert.equal(rpClear1.colorAttachments[0], rpClear2.colorAttachments[0]);
  assert.equal(rpClear1.colorAttachments[0].clearValue, rpClear2.colorAttachments[0].clearValue);
  assert.deepEqual(rpClear2.colorAttachments[0].clearValue, { r: 0.4, g: 0.5, b: 0.6, a: 1.0 });
  assert.equal(rpClear2.depthStencilAttachment.stencilClearValue, 9);
  assert.equal('label' in rpClear2, false);

  const rpLoad = swapchain.acquireRenderPassDescriptor({
    loadOp: 'load',
    depthLoadOp: 'load',
    stencilLoadOp: 'load',
    label: 'ui-pass',
  });
  assert.equal('clearValue' in rpLoad.colorAttachments[0], false);
  assert.equal('depthClearValue' in rpLoad.depthStencilAttachment, false);
  assert.equal('stencilClearValue' in rpLoad.depthStencilAttachment, false);
  assert.equal(rpLoad.label, 'ui-pass');
  assert.equal(
    swapchain.acquireRenderPassDescriptor({
      loadOp: 'load',
      depthLoadOp: 'load',
      stencilLoadOp: 'load',
      label: 'ui-pass-2',
    }),
    rpLoad
  );
  assert.equal(rpLoad.label, 'ui-pass-2');

  // 3) Blit fallback steady-state: 0 createTexture, 0 createView, 0 createBindGroup across 15 blits.
  swapchain.setToneMapOptions({ mode: 'aces', exposure: 1.25 });
  swapchain.configureForStreamFormat('rgba16float');
  const warmEnc = device1.createCommandEncoder({ label: 'blit-warm' });
  assert.equal(swapchain.present(warmEnc), true);
  const blitWarmCounts = { ...device1.counts };

  for (let i = 0; i < 15; i += 1) {
    clockMs += 16.667;
    activeTexture = makeSwapTexture();
    const enc = device1.createCommandEncoder({ label: 'blit-steady' });
    assert.equal(swapchain.present(enc), true);
    assert.equal(activeTexture.viewCalls, 1);
  }
  assert.equal(device1.counts.createTexture, blitWarmCounts.createTexture);
  assert.equal(device1.counts.createView, blitWarmCounts.createView);
  assert.equal(device1.counts.createBindGroup, blitWarmCounts.createBindGroup);
  assert.equal(device1.counts.createRenderPipeline, blitWarmCounts.createRenderPipeline);
  assert.equal(device1.counts.writeBuffer, blitWarmCounts.writeBuffer);

  // 4) Zero-alloc getStats(out) reuses viewFormats array and matches fresh getStats() identically.
  const statsOut = {};
  const statsFresh = swapchain.getStats();
  assert.equal(swapchain.getStats(statsOut), statsOut);
  assert.deepEqual(statsOut, statsFresh);
  const viewFormatsRef = statsOut.viewFormats;
  clockMs += 16.667;
  swapchain.recordFramePresented();
  swapchain.getStats(statsOut);
  assert.equal(statsOut.viewFormats, viewFormatsRef);
  assert.deepEqual(statsOut, swapchain.getStats());

  // 5) Resize invalidates cached canvas texture view, depth texture, intermediate texture, and bind group cleanly.
  const preResizeTex = activeTexture;
  assert.equal(swapchain.resize(1920, 1080, 1), true);
  assert.equal(swapchain._cachedCurrentTexture, null);
  assert.equal(swapchain._cachedCurrentTextureView, null);
  // No-op resize returns false without reconfiguring.
  const configCountAfterResize = context.configureCalls;
  assert.equal(swapchain.resize(1920, 1080, 1), false);
  assert.equal(context.configureCalls, configCountAfterResize);

  // Re-acquiring view on the same preResizeTex after resize creates a fresh view (cache was invalidated).
  swapchain.configureForStreamFormat('bgra8unorm');
  const prevViewCalls = preResizeTex.viewCalls;
  swapchain.getRenderTargetView();
  assert.equal(preResizeTex.viewCalls, prevViewCalls + 1);

  // 6) device.lost and destroy() clear cached views & scratch attachment refs cleanly.
  device1.triggerLost({ reason: 'unknown', message: 'lost' });
  await device1.lost;
  await Promise.resolve();
  assert.equal(swapchain._cachedCurrentTexture, null);
  assert.equal(swapchain._cachedCurrentTextureView, null);
  assert.equal(swapchain._rpColorAttachmentClear.view, null);
  assert.equal(swapchain._rpDepthStencilCC.view, null);

  const device2 = createInstrumentedWebGpuDevice('swap-2');
  swapchain.recover(device2);
  const recDesc = swapchain.acquireRenderPassDescriptor();
  assert.ok(recDesc.colorAttachments[0].view);
  assert.ok(recDesc.depthStencilAttachment.view);

  swapchain.destroy();
  assert.equal(swapchain._cachedCurrentTexture, null);
  assert.equal(swapchain._cachedCurrentTextureView, null);
  assert.equal(swapchain._rpColorAttachmentClear.view, null);
  assert.equal(swapchain._rpColorAttachmentLoad.view, null);
  assert.equal(swapchain._rpDepthClear.view, null);
  assert.equal(swapchain._rpDepthStencilCC.view, null);
});
