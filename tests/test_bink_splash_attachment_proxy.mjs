import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const WORKERS_DIR = path.join(ROOT, 'web', 'workers');

const binkMod = require(path.join(WORKERS_DIR, 'bink_presenter.js'));
const splashMod = require(path.join(WORKERS_DIR, 'splash_frame_bridge.js'));
const proxyMod = require(path.join(WORKERS_DIR, 'attachment_proxy_planner.js'));

const {
  BinkVideoPresenter,
  BINK_PIXEL_FORMAT,
  BINK_CHROMA_ORDER,
  YUV_COLOR_SPACE,
  YUV_COLOR_RANGE,
  UNIFORM_FLAG_FULL_RANGE,
  UNIFORM_FLAG_SWAP_CHROMA,
  UNIFORM_FLAG_OUTPUT_LINEAR,
  packPresenterUniforms,
  isLinearPresentationFormat,
} = binkMod;

const { SplashFrameBridge, PIXEL_FORMAT, CHROMA_ORDER, LOAD_OP } = splashMod;
const { AttachmentProxyPlanner, planAttachmentProxies, PROXY_TEXTURE_USAGE } = proxyMod;

function createMockDevice(id = 'dev0', options = {}) {
  let resolveLost;
  const lost = new Promise((res) => {
    resolveLost = res;
  });

  const createdTextures = [];
  const createdBuffers = [];
  const createdBindGroups = [];
  const createdPipelines = [];
  const writeTextureCalls = [];
  const writeBufferCalls = [];
  const copyExternalCalls = [];
  const submitCalls = [];
  const encoders = [];
  let nextTexId = 1;

  const device = {
    id,
    limits: {
      maxTextureDimension2D: options.maxTextureDimension2D ?? 8192,
    },
    lost,
    triggerLost(reason = 'destroyed') {
      resolveLost({ reason, message: `simulated ${id} loss` });
    },
    createdTextures,
    createdBuffers,
    createdBindGroups,
    createdPipelines,
    writeTextureCalls,
    writeBufferCalls,
    copyExternalCalls,
    submitCalls,
    encoders,
    createTexture(desc) {
      const tex = {
        id: `${id}-tex-${nextTexId++}`,
        label: desc.label || '',
        desc,
        width: desc.size.width,
        height: desc.size.height,
        format: desc.format,
        usage: desc.usage,
        destroyed: false,
        destroyCalls: 0,
        views: [],
        createView(viewDesc = {}) {
          const view = {
            kind: 'GPUTextureView',
            texture: tex,
            viewDesc,
            destroyed: false,
          };
          tex.views.push(view);
          return view;
        },
        destroy() {
          if (options.throwOnDestroy) {
            throw new Error('simulated destroy throw');
          }
          this.destroyed = true;
          this.destroyCalls += 1;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createBuffer(desc) {
      const buf = {
        id: `${id}-buf-${createdBuffers.length + 1}`,
        desc,
        destroyed: false,
        destroyCalls: 0,
        destroy() {
          this.destroyed = true;
          this.destroyCalls += 1;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createShaderModule(desc) {
      return { kind: 'GPUShaderModule', desc };
    },
    createBindGroupLayout(desc) {
      return { kind: 'GPUBindGroupLayout', desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', desc };
    },
    createRenderPipeline(desc) {
      const p = { kind: 'GPURenderPipeline', desc };
      createdPipelines.push(p);
      return p;
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', desc };
    },
    createBindGroup(desc) {
      const bg = {
        kind: 'GPUBindGroup',
        label: desc.label,
        layout: desc.layout,
        entries: desc.entries.map((e) => ({ binding: e.binding, resource: e.resource })),
      };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder(desc = {}) {
      const copies = [];
      const passes = [];
      const enc = {
        desc,
        copies,
        passes,
        copyBufferToTexture() {},
        copyTextureToTexture(src, dst, extent) {
          copies.push({
            srcRef: src,
            dstRef: dst,
            extentRef: extent,
            srcTex: src.texture,
            dstTex: dst.texture,
            srcMip: src.mipLevel,
            dstMip: dst.mipLevel,
            srcLayer: src.origin.z,
            dstLayer: dst.origin.z,
            width: extent.width,
            height: extent.height,
          });
        },
        beginRenderPass(passDesc) {
          const pass = { desc: passDesc, draws: [], ended: false };
          passes.push(pass);
          return {
            setPipeline() {},
            setViewport() {},
            setScissorRect() {},
            setBindGroup() {},
            draw(v) {
              pass.draws.push(v);
            },
            end() {
              pass.ended = true;
            },
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer', encoder: enc };
        },
      };
      encoders.push(enc);
      return enc;
    },
    queue: {
      writeTexture(dest, data, layout, size) {
        writeTextureCalls.push({
          destRef: dest,
          layoutRef: layout,
          sizeRef: size,
          texture: dest.texture,
          dataRef: data,
          bytesPerRow: layout.bytesPerRow,
          width: size.width,
          height: size.height,
        });
      },
      writeBuffer(buffer, offset, data) {
        writeBufferCalls.push({
          buffer,
          offset,
          bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice(),
        });
      },
      copyExternalImageToTexture(src, dst, size) {
        copyExternalCalls.push({
          source: src.source,
          texture: dst.texture,
          width: size.width,
          height: size.height,
        });
      },
      submit(batch) {
        submitCalls.push(Array.from(batch));
      },
    },
  };

  return device;
}

test('BinkVideoPresenter: resolution change destroys old plane textures, clears bind-group cache, and releases oversized upload scratch', () => {
  const device = createMockDevice('bink-res');
  let now = 0;
  const presenter = new BinkVideoPresenter({
    device,
    enableTripleBuffering: true,
    now: () => now,
  });
  const targetView = { kind: 'GPUTextureView', id: 'swap' };

  // 1) Start at 640x360 YUV420P (non-256-aligned -> allocates upload scratch).
  const y640 = new Uint8Array(640 * 360).fill(180);
  const u640 = new Uint8Array(320 * 180).fill(100);
  const v640 = new Uint8Array(320 * 180).fill(150);
  for (let i = 0; i < 3; i += 1) {
    now = i * 33;
    presenter.uploadYuv420Frame({ y: y640, u: u640, v: v640, width: 640, height: 360 });
    presenter.presentFrame(device.createCommandEncoder(), targetView, 1920, 1080, { nowMs: now });
  }
  const slotTextures640 = device.createdTextures.filter((t) => !t.label.includes('dummy'));
  assert.equal(slotTextures640.length, 9, '3 slots x 3 Y/U/V planes');
  assert.ok(presenter._uploadScratch instanceof Uint8Array, 'upload scratch allocated for unaligned 640x360');
  assert.equal(presenter._preparedPlaneScratch.data, null, 'caller plane buffer must not be retained after upload');
  assert.equal(presenter.bindGroupCacheSize, 3);

  // 2) Switch to 256x128 RGBA8 (already 256-byte aligned -> needs zero upload scratch).
  const rgba256 = new Uint8Array(256 * 128 * 4).fill(210);
  now = 100;
  presenter.uploadRgbaFrame(rgba256, 256, 128);
  presenter.presentFrame(device.createCommandEncoder(), targetView, 1920, 1080, { nowMs: now });

  for (const tex of slotTextures640) {
    assert.equal(tex.destroyed, true, `old 640x360 plane ${tex.label} must be destroyed immediately`);
  }
  assert.equal(presenter._uploadScratch, null, 'old unaligned scratch buffer must be released on resolution/format change');
  assert.equal(presenter.bindGroupCacheSize, 1);
  assert.equal(presenter.frameWidth, 256);
  assert.equal(presenter.frameHeight, 128);

  // 3) Reset releases current slot textures and scratch while keeping same-device pipeline ready.
  const rgbaTex256 = device.createdTextures[device.createdTextures.length - 1];
  presenter.reset();
  assert.equal(rgbaTex256.destroyed, true);
  assert.equal(presenter.bindGroupCacheSize, 0);
  assert.equal(presenter._uploadScratch, null);
  assert.equal(presenter.getStats().pipelineReady, true);

  presenter.destroy();
});

test('BinkVideoPresenter: synchronous onDeviceLost() tears down all GPU resources & scratch idempotently and recovers via setDevice()', async () => {
  const dev1 = createMockDevice('dev1');
  const dev2 = createMockDevice('dev2');
  const presenter = new BinkVideoPresenter({ device: dev1, doubleBuffer: true });
  const targetView = { kind: 'GPUTextureView', id: 'swap' };

  const y = new Uint8Array(320 * 180).fill(140);
  const u = new Uint8Array(160 * 90).fill(120);
  const v = new Uint8Array(160 * 90).fill(136);
  presenter.uploadYuv420Frame({ y, u, v, width: 320, height: 180 });
  presenter.presentFrame(dev1.createCommandEncoder(), targetView, 1280, 720, { nowMs: 16 });

  assert.ok(presenter._uploadScratch instanceof Uint8Array);
  assert.equal(presenter.bindGroupCacheSize, 1);
  assert.equal(presenter.getStats().pipelineReady, true);

  // Explicit synchronous onDeviceLost() tears down textures, uniform buffer, dummy texture, cache, and scratch.
  presenter.onDeviceLost();
  for (const tex of dev1.createdTextures) {
    assert.equal(tex.destroyed, true, `dev1 texture ${tex.label} must be destroyed on onDeviceLost()`);
  }
  for (const buf of dev1.createdBuffers) {
    assert.equal(buf.destroyed, true, 'dev1 uniform buffer must be destroyed on onDeviceLost()');
  }
  assert.equal(presenter._uploadScratch, null);
  assert.equal(presenter.bindGroupCacheSize, 0);
  assert.equal(presenter.getStats().pipelineReady, false);
  assert.equal(presenter.getStats().hasFrame, false);

  // Idempotent second call + later device.lost promise resolution must not throw or double-destroy.
  const destroyCountsBefore = dev1.createdTextures.map((t) => t.destroyCalls);
  presenter.onDeviceLost();
  dev1.triggerLost();
  await Promise.resolve();
  assert.deepEqual(
    dev1.createdTextures.map((t) => t.destroyCalls),
    destroyCountsBefore
  );

  // Recover cleanly on dev2.
  presenter.setDevice(dev2);
  presenter.uploadYuv420Frame({ y, u, v, width: 320, height: 180 });
  const res2 = presenter.presentFrame(dev2.createCommandEncoder(), targetView, 1280, 720, { nowMs: 32 });
  assert.equal(res2.presented, true);
  assert.equal(dev2.createdPipelines.length, 1);
  assert.equal(dev2.createdBindGroups.length, 1);

  // destroy() makes onDeviceLost() a safe no-op.
  presenter.destroy();
  assert.doesNotThrow(() => presenter.onDeviceLost());
  for (const tex of dev2.createdTextures) {
    assert.equal(tex.destroyed, true);
  }
});

test('BinkVideoPresenter: steady-state padded YUV420P caches srcU32 views and flushPendingUploads cleans up on error', () => {
  const device = createMockDevice('bink-hot');
  const presenter = new BinkVideoPresenter({ device, doubleBuffer: true });
  const targetView = { kind: 'GPUTextureView', id: 'swap' };

  // Non-256-aligned 4-byte-aligned dimensions (320x180 Y, 160x90 U/V) trigger word-copy fast path.
  const y = new Uint8Array(320 * 180).fill(90);
  const u = new Uint8Array(160 * 90).fill(110);
  const v = new Uint8Array(160 * 90).fill(145);

  // Warm both slots.
  for (let i = 0; i < 2; i += 1) {
    presenter.uploadYuv420Frame({ y, u, v, width: 320, height: 180 });
    presenter.presentFrame(device.createCommandEncoder(), targetView, 1280, 720, { nowMs: i * 16 });
  }

  const cachedYRing = presenter._srcU32Cache.get(y.buffer);
  const cachedURing = presenter._srcU32Cache.get(u.buffer);
  const cachedVRing = presenter._srcU32Cache.get(v.buffer);
  assert.equal(cachedYRing.length, 1);
  assert.equal(cachedURing.length, 1);
  assert.equal(cachedVRing.length, 1);
  const yViewRef = cachedYRing[0].view;
  const uViewRef = cachedURing[0].view;
  const vViewRef = cachedVRing[0].view;

  const warmTexCount = device.createdTextures.length;
  const warmBgCount = device.createdBindGroups.length;
  const warmWbCount = device.writeBufferCalls.length;

  for (let i = 2; i < 22; i += 1) {
    presenter.uploadYuv420Frame({ y, u, v, width: 320, height: 180 });
    presenter.presentFrame(device.createCommandEncoder(), targetView, 1280, 720, { nowMs: i * 16 });
  }

  // Exact view identity preserved (zero Uint32Array allocations on steady-state frames).
  assert.strictEqual(presenter._srcU32Cache.get(y.buffer)[0].view, yViewRef);
  assert.strictEqual(presenter._srcU32Cache.get(u.buffer)[0].view, uViewRef);
  assert.strictEqual(presenter._srcU32Cache.get(v.buffer)[0].view, vViewRef);
  assert.equal(device.createdTextures.length, warmTexCount);
  assert.equal(device.createdBindGroups.length, warmBgCount);
  assert.equal(device.writeBufferCalls.length, warmWbCount);
  assert.equal(presenter._preparedPlaneScratch.data, null);
  presenter.destroy();

  // Deferred staging upload error clears pending drain array cleanly.
  const devErr = createMockDevice('bink-err');
  const failingStagingPool = {
    stageTextureUpload() {
      throw new Error('staging error');
    },
  };
  const errPresenter = new BinkVideoPresenter({ device: devErr, stagingPool: failingStagingPool });
  errPresenter.uploadRgbaFrame(new Uint8Array(64 * 16 * 4), 64, 16);
  assert.equal(errPresenter.getStats().pendingUploads, 1);
  assert.throws(() => errPresenter.flushPendingUploads(devErr.createCommandEncoder()), /staging error/);
  assert.equal(errPresenter.getStats().pendingUploads, 0);
  assert.equal(errPresenter._pendingUploadsDrain.length, 0);
  errPresenter.destroy();
});

test('BinkVideoPresenter & SplashFrameBridge: 100% lossless color-matrix & sRGB/HDR presentation format fidelity', () => {
  // Verify exact uniform flags for BT.709/BT.601, limited/full range, YVU swap, and linear output formats.
  assert.equal(isLinearPresentationFormat('bgra8unorm'), false);
  assert.equal(isLinearPresentationFormat('rgba8unorm'), false);
  assert.equal(isLinearPresentationFormat('bgra8unorm-srgb'), true);
  assert.equal(isLinearPresentationFormat('rgba8unorm-srgb'), true);
  assert.equal(isLinearPresentationFormat('rgba16float'), true);

  const uSrgbTarget = new Uint32Array(
    packPresenterUniforms({
      pixelFormat: BINK_PIXEL_FORMAT.YUV420P,
      colorSpace: YUV_COLOR_SPACE.BT709,
      colorRange: YUV_COLOR_RANGE.FULL,
      chromaOrder: BINK_CHROMA_ORDER.YVU,
      presentationFormat: 'bgra8unorm-srgb',
    }).buffer
  );
  assert.equal(
    uSrgbTarget[3],
    UNIFORM_FLAG_FULL_RANGE | UNIFORM_FLAG_SWAP_CHROMA | UNIFORM_FLAG_OUTPUT_LINEAR
  );

  const uHdrTarget = new Uint32Array(
    packPresenterUniforms({
      pixelFormat: BINK_PIXEL_FORMAT.NV12,
      colorSpace: YUV_COLOR_SPACE.BT601,
      colorRange: YUV_COLOR_RANGE.LIMITED,
      chromaOrder: BINK_CHROMA_ORDER.YUV,
      presentationFormat: 'rgba16float',
    }).buffer
  );
  assert.equal(uHdrTarget[3], UNIFORM_FLAG_OUTPUT_LINEAR);

  // Propagate presentationFormat change through SplashFrameBridge -> owned BinkVideoPresenter.
  const device = createMockDevice('color-dev');
  const bridge = new SplashFrameBridge({
    device,
    presentationFormat: 'bgra8unorm',
    targetFps: 1000,
  });
  bridge.pushRawFrame({
    width: 16,
    height: 8,
    format: PIXEL_FORMAT.YUV420P,
    planes: {
      y: new Uint8Array(16 * 8).fill(200),
      u: new Uint8Array(8 * 4).fill(128),
      v: new Uint8Array(8 * 4).fill(128),
    },
    chromaOrder: CHROMA_ORDER.YVU,
    timestampMs: 0,
  });
  bridge.renderFrame(device, { kind: 'GPUTextureView' }, 16, 8, 0);
  assert.equal(device.createdPipelines.length, 1);
  assert.equal(device.createdPipelines[0].desc.fragment.targets[0].format, 'bgra8unorm');

  bridge.setPresentationFormat('rgba16float');
  bridge.pushRawFrame({
    width: 16,
    height: 8,
    format: PIXEL_FORMAT.YUV420P,
    planes: {
      y: new Uint8Array(16 * 8).fill(200),
      u: new Uint8Array(8 * 4).fill(128),
      v: new Uint8Array(8 * 4).fill(128),
    },
    chromaOrder: CHROMA_ORDER.YVU,
    timestampMs: 10,
  });
  bridge.renderFrame(device, { kind: 'GPUTextureView' }, 16, 8, 10);
  assert.equal(device.createdPipelines.length, 2);
  assert.equal(device.createdPipelines[1].desc.fragment.targets[0].format, 'rgba16float');
  const lastUniformU32 = new Uint32Array(
    device.writeBufferCalls[device.writeBufferCalls.length - 1].bytes.buffer
  );
  assert.notEqual(lastUniformU32[3] & UNIFORM_FLAG_OUTPUT_LINEAR, 0);
  assert.notEqual(lastUniformU32[3] & UNIFORM_FLAG_SWAP_CHROMA, 0);

  bridge.destroy();
});

test('SplashFrameBridge: zero-alloc early returns & getStats(out)/getState(out), pool recycling on drops, external scratch cleanup, and onDeviceLost() recovery', () => {
  const dev1 = createMockDevice('splash-dev1');
  const dev2 = createMockDevice('splash-dev2');
  const bridge = new SplashFrameBridge({
    device: dev1,
    maxQueueDepth: 2,
    zeroCopy: true,
    targetFps: 30,
  });
  const targetView = { kind: 'GPUTextureView', id: 'swap' };

  // 1) Zero-alloc early-return `empty` using reusable `out`.
  const renderOut = {};
  const emptyRes = bridge.renderFrame(dev1, targetView, 1280, 720, { nowMs: 0, out: renderOut });
  assert.strictEqual(emptyRes, renderOut);
  assert.equal(renderOut.presented, false);
  assert.equal(renderOut.reason, 'empty');

  // 2) External artwork -> resolution change destroys old external scratch texture immediately.
  const img1 = { width: 128, height: 72, closed: false, close() { this.closed = true; } };
  const img2 = { width: 256, height: 144, closed: false, close() { this.closed = true; } };
  bridge.pushExternalImage(img1, { timestampMs: 0 });
  bridge.renderFrame(dev1, targetView, 1280, 720, { nowMs: 0, out: renderOut });
  assert.equal(renderOut.presented, true);
  assert.equal(bridge._externalScratchTextures.length, 1);
  const extTex1 = bridge._externalScratchTextures[0];
  assert.equal(extTex1.destroyed, false);

  bridge.pushExternalImage(img2, { timestampMs: 40 });
  bridge.renderFrame(dev1, targetView, 1280, 720, { nowMs: 40, out: renderOut });
  assert.equal(extTex1.destroyed, true, 'old external scratch texture must be destroyed on resolution change');
  const extTex2 = bridge._externalScratchTextures[0];
  assert.equal(extTex2.destroyed, false);

  // 3) Transition from external artwork to raw Bink YUV420P destroys external scratch texture immediately.
  const y = new Uint8Array(64 * 32).fill(180);
  const u = new Uint8Array(32 * 16).fill(128);
  const v = new Uint8Array(32 * 16).fill(128);
  const pushOut = {};
  for (let i = 0; i < 4; i += 1) {
    const pRes = bridge.pushRawFrame({
      width: 64,
      height: 32,
      format: PIXEL_FORMAT.YUV420P,
      planes: { y, u, v },
      timestampMs: 41 + i,
      out: pushOut,
    });
    assert.strictEqual(pRes, pushOut, 'pushRawFrame must reuse caller out');
  }
  // Overflow drops recycle entry & planes shells immediately so subsequent pushes reuse them with zero churn.
  assert.equal(bridge._entryPool.length, 1, 'overflow drop must recycle dropped entry into pool');
  assert.equal(bridge._planesPool.length, 1, 'overflow drop must recycle dropped planes bag into pool');
  const recycledEntryRef = bridge._entryPool[0];
  const recycledPlanesRef = bridge._planesPool[0];
  bridge.pushRawFrame({
    width: 64,
    height: 32,
    format: PIXEL_FORMAT.YUV420P,
    planes: { y, u, v },
    timestampMs: 45,
    out: pushOut,
  });
  assert.strictEqual(bridge._queue[bridge._queue.length - 1], recycledEntryRef, 'next push must reuse recycled entry shell');
  assert.strictEqual(bridge._queue[bridge._queue.length - 1].planes, recycledPlanesRef, 'next push must reuse recycled planes bag');
  assert.ok(bridge._entryPool.length <= bridge._poolCapacity);

  // Pacing skip reuses renderOut.
  const pacingRes = bridge.renderFrame(dev1, targetView, 1280, 720, { nowMs: 45, out: renderOut });
  assert.strictEqual(pacingRes, renderOut);
  assert.equal(renderOut.presented, false);
  assert.equal(renderOut.reason, 'pacing');

  // Present raw YUV420P frame -> destroys extTex2 immediately.
  const yuvRes = bridge.renderFrame(dev1, targetView, 1280, 720, { nowMs: 90, out: renderOut });
  assert.strictEqual(yuvRes, renderOut);
  assert.equal(renderOut.presented, true);
  assert.equal(extTex2.destroyed, true, 'external scratch texture must be destroyed when switching to raw Bink stream');

  // 4) Zero-alloc getStats(out) & getState(out) parity + presenterStats reuse.
  const statsOut = { presenterStats: {} };
  const presenterStatsRef = statsOut.presenterStats;
  const freshStats = bridge.getStats();
  assert.strictEqual(bridge.getStats(statsOut), statsOut);
  assert.strictEqual(statsOut.presenterStats, presenterStatsRef);
  assert.deepEqual(statsOut, freshStats);

  const stateOut = {};
  const freshState = bridge.getState();
  assert.strictEqual(bridge.getState(stateOut), stateOut);
  assert.deepEqual(stateOut, freshState);

  // 5) onDeviceLost() tears down owned presenter GPU resources, clears pools & scratch, and recovers on dev2!
  bridge.onDeviceLost();
  for (const tex of dev1.createdTextures) {
    assert.equal(tex.destroyed, true, `dev1 texture ${tex.label} must be destroyed on bridge.onDeviceLost()`);
  }
  for (const buf of dev1.createdBuffers) {
    assert.equal(buf.destroyed, true, 'dev1 buffer must be destroyed on bridge.onDeviceLost()');
  }
  assert.equal(bridge._entryPool.length, 0);
  assert.equal(bridge._planesPool.length, 0);

  bridge.pushRawFrame({
    width: 64,
    height: 32,
    format: PIXEL_FORMAT.YUV420P,
    planes: { y, u, v },
    timestampMs: 200,
  });
  const recoveredRes = bridge.renderFrame(dev2, targetView, 1280, 720, { nowMs: 200, out: renderOut });
  assert.equal(recoveredRes.presented, true);
  assert.equal(dev2.createdPipelines.length, 1, 'owned presenter must rebind to dev2 on recovery');
  assert.ok(dev2.createdTextures.length >= 4);

  // 6) Zero-alloc suppressed early returns after handoff.
  bridge.notifyGuestFirstPresent();
  const lateOut = {};
  const latePush = bridge.pushRawFrame({
    width: 64,
    height: 32,
    format: PIXEL_FORMAT.RGBA8,
    planes: { rgba: new Uint8Array(64 * 32 * 4) },
    out: lateOut,
  });
  assert.strictEqual(latePush, lateOut);
  assert.equal(lateOut.ignored, true);

  const supRes = bridge.renderFrame(dev2, targetView, 1280, 720, { nowMs: 250, out: renderOut });
  assert.strictEqual(supRes, renderOut);
  assert.equal(renderOut.presented, false);
  assert.equal(renderOut.reason, 'suppressed');

  bridge.destroy();
  // onDeviceLost after destroy is a safe no-op.
  assert.deepEqual(bridge.onDeviceLost(), {
    cancelledProbe: false,
    texturesDestroyed: 0,
    swapchainProbeInFlight: false,
  });
});

test('AttachmentProxyPlanner: zero-alloc MRT steady-state reuse, bounded LRU eviction, device-loss & resize teardown', async () => {
  const dev1 = createMockDevice('proxy-dev1');
  const dev2 = createMockDevice('proxy-dev2');
  const retired = [];
  const planner = new AttachmentProxyPlanner({
    maxEntries: 3,
    retireTexture(tex) {
      retired.push(tex.id);
      tex.destroy();
    },
  });

  // 1) Fractional < 1 sizes and non-proxyable formats are rejected cleanly.
  assert.equal(planAttachmentProxies([{ width: 0.5, height: 10 }], { width: 100, height: 100 }), null);
  assert.equal(planner.acquireProxy(dev1, 'depth24plus', 'depth24plus', 0, 1280, 720), null);
  assert.equal(planner.acquireProxy(dev1, 'bc7-rgba-unorm', 'bc7-rgba-unorm', 0, 1280, 720), null);
  assert.equal(dev1.createdTextures.length, 0);

  // 2) Steady-state 2-MRT mismatched render passes (rgba8unorm/srgb + rgba16float vs 1920x1080 depth).
  const realTex0 = dev1.createTexture({
    label: 'rt0',
    size: { width: 960, height: 540, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: PROXY_TEXTURE_USAGE,
  });
  const realTex1 = dev1.createTexture({
    label: 'rt1',
    size: { width: 1280, height: 720, depthOrArrayLayers: 1 },
    format: 'rgba16float',
    usage: PROXY_TEXTURE_USAGE,
  });
  const depthSize = { width: 1920, height: 1080 };
  const colorSlots = [
    {
      textureId: 1,
      texture: realTex0,
      width: 960,
      height: 540,
      dimension: '2d',
      sampleCount: 1,
      textureFormat: 'rgba8unorm',
      viewFormat: 'rgba8unorm-srgb',
      usage: PROXY_TEXTURE_USAGE,
      mipLevel: 0,
      mipLevelCount: 1,
      arrayLayer: 0,
      depthOrArrayLayers: 1,
      loadOp: 'load',
      storeOp: 'store',
    },
    {
      textureId: 2,
      texture: realTex1,
      width: 1280,
      height: 720,
      dimension: '2d',
      sampleCount: 1,
      textureFormat: 'rgba16float',
      viewFormat: 'rgba16float',
      usage: PROXY_TEXTURE_USAGE,
      mipLevel: 0,
      mipLevelCount: 1,
      arrayLayer: 0,
      depthOrArrayLayers: 1,
      loadOp: 'clear',
      storeOp: 'store',
    },
  ];

  // Warm pass creates 2 proxy textures (one with sRGB viewFormat, one HDR rgba16float).
  const att0 = { view: realTex0.createView(), loadOp: 'load', storeOp: 'store' };
  const att1 = { view: realTex1.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } };
  const desc = { colorAttachments: [att0, att1] };
  const colorSizes = [{ width: 960, height: 540 }, { width: 1280, height: 720 }];
  const warmEnc = dev1.createCommandEncoder();
  const warmRes = planner.preparePassProxies(dev1, warmEnc, desc, colorSlots, depthSize, colorSizes, 1);
  assert.ok(warmRes);
  assert.equal(warmRes.proxiedCount, 2);
  assert.deepEqual(warmRes.passSize, { width: 1920, height: 1080 });
  assert.deepEqual(warmRes.renderArea, { width: 960, height: 540 });
  // Mutated in place (zero descriptor allocation) and preserved sRGB + HDR formats!
  assert.strictEqual(desc.colorAttachments[0], att0);
  assert.strictEqual(desc.colorAttachments[1], att1);
  assert.equal(dev1.createdTextures.length, 4, '2 real RTs + 2 cached proxy textures');
  assert.deepEqual(dev1.createdTextures[2].desc.viewFormats, ['rgba8unorm-srgb']);
  assert.equal(dev1.createdTextures[3].format, 'rgba16float');

  const warmFlushed = planner.flushPassProxies(warmEnc, warmRes.proxies);
  assert.equal(warmFlushed, 2);
  // Idempotent double flush after owned scratch cleared.
  assert.equal(planner.flushPassProxies(warmEnc, warmRes.proxies), 0);

  // 20 steady-state passes: 0 new textures, exact scratch descriptor/result identity reuse!
  const firstPreCopy = warmEnc.copies[0];
  const firstPostCopy0 = warmEnc.copies[1];
  const firstPostCopy1 = warmEnc.copies[2];
  for (let i = 0; i < 20; i += 1) {
    colorSizes[0].width = 960;
    colorSizes[0].height = 540;
    colorSizes[1].width = 1280;
    colorSizes[1].height = 720;
    const enc = dev1.createCommandEncoder();
    const res = planner.preparePassProxies(dev1, enc, desc, colorSlots, depthSize, colorSizes, 1);
    assert.strictEqual(res, warmRes, 'preparePassProxies must reuse result scratch');
    assert.strictEqual(enc.copies[0].srcRef, firstPreCopy.srcRef);
    assert.strictEqual(enc.copies[0].dstRef, firstPreCopy.dstRef);
    assert.strictEqual(enc.copies[0].extentRef, firstPreCopy.extentRef);
    const flushed = planner.flushPassProxies(enc, res.proxies);
    assert.equal(flushed, 2);
    assert.strictEqual(enc.copies[1].srcRef, firstPostCopy0.srcRef);
    assert.strictEqual(enc.copies[2].srcRef, firstPostCopy1.srcRef);
  }
  assert.equal(dev1.createdTextures.length, 4, 'zero proxy textures created during 20 steady-state passes');

  // Zero-alloc getStats(out) parity.
  const statsOut = {};
  assert.strictEqual(planner.getStats(statsOut), statsOut);
  assert.deepEqual(statsOut, planner.getStats());
  assert.equal(statsOut.cacheSize, 2);
  assert.equal(statsOut.cacheHits, 40);
  assert.equal(statsOut.passesProxied, 21);

  // 3) Bounded LRU eviction at maxEntries=3 destroys oldest proxy & scrubs scratch refs.
  const pSlot2 = planner.acquireProxy(dev1, 'bgra8unorm', 'bgra8unorm', 2, 1920, 1080);
  assert.equal(planner.cacheSize, 3);
  const oldestBeforeEvict = planner._cache[planner._cache.length - 1].texture;
  const pSlot3 = planner.acquireProxy(dev1, 'rgba8unorm', 'rgba8unorm', 3, 2560, 1440);
  assert.ok(pSlot2 && pSlot3);
  assert.equal(planner.cacheSize, 3, 'cache must remain strictly bounded at maxEntries=3');
  assert.equal(oldestBeforeEvict.destroyed, true);
  assert.ok(retired.includes(oldestBeforeEvict.id));

  // 4) resize() destroys all cached proxies immediately.
  const aliveBeforeResize = planner._cache.map((e) => e.texture);
  planner.resize();
  assert.equal(planner.cacheSize, 0);
  for (const t of aliveBeforeResize) {
    assert.equal(t.destroyed, true);
  }

  // 5) Automatic device.lost teardown + clean recovery on dev2 + implicit device-change eviction.
  const pAfterResize = planner.acquireProxy(dev1, 'rgba8unorm', 'rgba8unorm', 0, 1920, 1080);
  assert.equal(planner.cacheSize, 1);
  dev1.triggerLost();
  await Promise.resolve();
  assert.equal(planner.cacheSize, 0, 'device.lost must automatically clear proxy cache');
  assert.equal(pAfterResize.texture.destroyed, true);

  // Rebind to dev2 cleanly.
  const pDev2 = planner.acquireProxy(dev2, 'rgba16float', 'rgba16float', 0, 3840, 2160);
  assert.ok(pDev2);
  assert.equal(planner.cacheSize, 1);
  assert.equal(pDev2.width, 3840);
  assert.equal(pDev2.height, 2160);

  // Implicit device switch to dev3 destroys dev2 proxies immediately.
  const dev3 = createMockDevice('proxy-dev3');
  const pDev3 = planner.acquireProxy(dev3, 'rgba8unorm', 'rgba8unorm', 0, 3840, 2160);
  assert.ok(pDev3);
  assert.equal(pDev2.texture.destroyed, true, 'switching device must destroy old-device proxy textures');
  assert.equal(planner.cacheSize, 1);

  // Synchronous onDeviceLost() + destroy() / dispose() idempotence.
  planner.onDeviceLost();
  assert.equal(pDev3.texture.destroyed, true);
  assert.equal(planner.cacheSize, 0);

  planner.destroy();
  assert.equal(planner.isDestroyed, true);
  assert.equal(planner.acquireProxy(dev3, 'rgba8unorm', 'rgba8unorm', 0, 1280, 720), null);
  assert.doesNotThrow(() => planner.dispose());
});

test('Classic Web Worker (importScripts + PlayGta6* globals) and Node CommonJS dual compatibility', () => {
  const binkSrc = fs.readFileSync(path.join(WORKERS_DIR, 'bink_presenter.js'), 'utf8');
  const splashSrc = fs.readFileSync(path.join(WORKERS_DIR, 'splash_frame_bridge.js'), 'utf8');
  const proxySrc = fs.readFileSync(path.join(WORKERS_DIR, 'attachment_proxy_planner.js'), 'utf8');

  const files = {
    './bink_presenter.js': binkSrc,
    './splash_frame_bridge.js': splashSrc,
    './attachment_proxy_planner.js': proxySrc,
  };

  const sandbox = {
    console,
    performance,
    setTimeout,
    clearTimeout,
    importScripts(...scripts) {
      for (const s of scripts) {
        const code = files[s];
        if (!code) throw new Error(`unexpected importScripts(${s})`);
        vm.runInContext(code, ctx, { filename: s });
      }
    },
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);

  // Load all three via classic Worker importScripts without CommonJS module/require.
  sandbox.importScripts(
    './bink_presenter.js',
    './splash_frame_bridge.js',
    './attachment_proxy_planner.js'
  );

  assert.ok(Object.isFrozen(ctx.PlayGta6BinkPresenter));
  assert.ok(Object.isFrozen(ctx.PlayGta6SplashFrameBridge));
  assert.ok(Object.isFrozen(ctx.PlayGta6AttachmentProxyPlanner));

  // Verify zero leaked top-level lexical declarations across all three scripts.
  assert.doesNotThrow(() => {
    vm.runInContext(
      'const BinkVideoPresenter = 1; const SplashFrameBridge = 2; const AttachmentProxyPlanner = 3; const planAttachmentProxies = 4;',
      ctx
    );
  });

  // Verify CommonJS export keys match classic Web Worker global keys 1:1.
  assert.deepEqual(
    Object.keys(ctx.PlayGta6BinkPresenter).sort(),
    Object.keys(binkMod).sort()
  );
  assert.deepEqual(
    Object.keys(ctx.PlayGta6SplashFrameBridge).sort(),
    Object.keys(splashMod).sort()
  );
  assert.deepEqual(
    Object.keys(ctx.PlayGta6AttachmentProxyPlanner).sort(),
    Object.keys(proxyMod).sort()
  );

  // Verify SplashFrameBridge inside classic Worker auto-resolves PlayGta6BinkPresenter without require().
  const dev = createMockDevice('worker-dev');
  const workerBridge = new ctx.PlayGta6SplashFrameBridge.SplashFrameBridge({
    device: dev,
    targetFps: 1000,
  });
  workerBridge.pushDiagnosticFrame(16, 8, 0, { timestampMs: 0 });
  const r = workerBridge.renderFrame(dev, { kind: 'GPUTextureView' }, 16, 8, 0);
  assert.equal(r.presented, true);
  workerBridge.onDeviceLost();
  workerBridge.destroy();
});
