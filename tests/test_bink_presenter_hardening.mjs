import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const binkMod = require('../web/workers/bink_presenter.js');
const stagingMod = require('../web/workers/staging_pool.js');

const {
  WEBGPU_BYTES_PER_ROW_ALIGNMENT,
  UNIFORM_FLAG_OUTPUT_LINEAR,
  BINK_PIXEL_FORMAT,
  BINK_CHROMA_ORDER,
  YUV_COLOR_SPACE,
  YUV_COLOR_RANGE,
  BinkVideoPresenter,
} = binkMod;

const { GpuStagingPool } = stagingMod;

function createHardeningMockDevice(label = 'hardening-dev', hooks = {}) {
  let resolveLost;
  const lost = new Promise((resolve) => {
    resolveLost = resolve;
  });

  let nextId = 1;
  const createdTextures = [];
  const createdPipelines = [];
  const createdShaderModules = [];
  const createdBuffers = [];
  const writeTextureCalls = [];
  const writeBufferCalls = [];
  const scissorCalls = [];
  const drawCalls = [];

  const queue = {
    writeTexture(dest, data, layout, size) {
      if (typeof hooks.onWriteTexture === 'function') {
        hooks.onWriteTexture(dest, data, layout, size);
      }
      const copy = new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
      writeTextureCalls.push({
        texture: dest.texture,
        data: copy,
        rawData: data,
        layout: { ...layout },
        size: { ...size },
      });
    },
    writeBuffer(buffer, offset, data) {
      const copy = new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
      writeBufferCalls.push({ buffer, offset, data: copy });
    },
    onSubmittedWorkDone() {
      return Promise.resolve();
    },
  };

  const device = {
    label,
    lost,
    queue,
    createdTextures,
    createdPipelines,
    createdShaderModules,
    createdBuffers,
    writeTextureCalls,
    writeBufferCalls,
    scissorCalls,
    drawCalls,
    triggerLost(info = { reason: 'unknown', message: 'simulated device lost' }) {
      resolveLost(info);
    },
    createTexture(desc) {
      if (typeof hooks.onCreateTexture === 'function') {
        hooks.onCreateTexture(desc, createdTextures.length);
      }
      const id = nextId++;
      const tex = {
        id,
        label: desc.label,
        format: desc.format,
        usage: desc.usage,
        size: { ...desc.size },
        destroyed: false,
        destroyCalls: 0,
        createView() {
          return { kind: 'GPUTextureView', id: `view-${id}`, textureId: id, format: desc.format };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCalls += 1;
          if (hooks.throwOnDestroy) {
            throw new Error(`simulated destroy failure on ${desc.label}`);
          }
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createShaderModule(desc) {
      const mod = { id: nextId++, ...desc };
      createdShaderModules.push(mod);
      return mod;
    },
    createBindGroupLayout(desc) {
      return { id: nextId++, ...desc };
    },
    createPipelineLayout(desc) {
      return { id: nextId++, ...desc };
    },
    createRenderPipeline(desc) {
      const pipe = {
        id: nextId++,
        targetFormat: desc.fragment.targets[0].format,
        desc,
      };
      createdPipelines.push(pipe);
      return pipe;
    },
    createSampler(desc) {
      return { id: nextId++, ...desc };
    },
    createBuffer(desc) {
      const backing = new Uint8Array(desc.size);
      let mapped = Boolean(desc.mappedAtCreation);
      const buf = {
        id: nextId++,
        label: desc.label,
        size: desc.size,
        destroyed: false,
        destroyCalls: 0,
        getMappedRange() {
          if (!mapped) throw new Error('buffer not mapped');
          return backing.buffer;
        },
        unmap() {
          mapped = false;
        },
        mapAsync() {
          mapped = true;
          return Promise.resolve();
        },
        destroy() {
          this.destroyed = true;
          this.destroyCalls += 1;
          if (hooks.throwOnDestroy) {
            throw new Error(`simulated buffer destroy failure on ${desc.label}`);
          }
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createBindGroup(desc) {
      return {
        id: nextId++,
        label: desc.label,
        entries: desc.entries.map((e) => ({ binding: e.binding, resource: e.resource })),
      };
    },
    createCommandEncoder() {
      return {
        copyBufferToTexture() {},
        beginRenderPass(desc) {
          return {
            desc,
            setPipeline() {},
            setViewport() {},
            setScissorRect(x, y, w, h) {
              scissorCalls.push({ x, y, w, h });
            },
            setBindGroup() {},
            draw(vertexCount, instanceCount, firstVertex, firstInstance) {
              drawCalls.push({ vertexCount, instanceCount, firstVertex, firstInstance });
            },
            end() {},
          };
        },
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
  };

  return device;
}

test('uploadFrame auto-detects BGRA8 from frame.bgra / bgra8unorm without R/B swap and clears commandEncoder scratch', () => {
  const device = createHardeningMockDevice('bgra-autodetect');
  const presenter = new BinkVideoPresenter({ device, presentationFormat: ' bgra8unorm ' });
  assert.equal(presenter.presentationFormat, 'bgra8unorm');

  // Whitespace-only presentationFormat is rejected cleanly in constructor.
  assert.throws(
    () => new BinkVideoPresenter({ device, presentationFormat: '   ' }),
    TypeError
  );

  const width = 8;
  const height = 4;
  const bgra = new Uint8Array(width * height * 4);
  for (let i = 0; i < bgra.length; i += 4) {
    bgra[i] = 0x11;     // B
    bgra[i + 1] = 0x22; // G
    bgra[i + 2] = 0xee; // R
    bgra[i + 3] = 0xff; // A
  }

  const fakeEncoder = device.createCommandEncoder();
  const up = presenter.uploadFrame({ bgra, width, height, commandEncoder: fakeEncoder });
  assert.equal(up.format, BINK_PIXEL_FORMAT.BGRA8);
  assert.equal(presenter.pixelFormat, BINK_PIXEL_FORMAT.BGRA8);
  assert.equal(device.createdTextures[0].format, 'bgra8unorm');
  assert.equal(
    presenter._rgbaUploadOptionsScratch.commandEncoder,
    null,
    'uploadFrame must clear commandEncoder scratch ref after return'
  );

  // Explicit format: 'bgra8unorm' also resolves to BGRA8.
  const up2 = presenter.uploadFrame({ format: 'bgra8unorm', data: bgra, width, height });
  assert.equal(up2.format, BINK_PIXEL_FORMAT.BGRA8);

  // Even if uploadFrame throws on invalid dimensions, commandEncoder scratch must not leak.
  assert.throws(
    () => presenter.uploadFrame({ bgra, width: 0, height: 4, commandEncoder: fakeEncoder }),
    RangeError
  );
  assert.equal(presenter._rgbaUploadOptionsScratch.commandEncoder, null);

  presenter.destroy();
});

test('bindExternalTexture honors bgra8unorm format metadata and invalidates on device change', () => {
  const device1 = createHardeningMockDevice('ext-1');
  const presenter = new BinkVideoPresenter({ device: device1, doubleBuffer: false });

  const extBgraTex = device1.createTexture({
    label: 'ext-bgra',
    size: { width: 16, height: 8, depthOrArrayLayers: 1 },
    format: 'bgra8unorm',
    usage: 0x16,
  });

  // Format omitted -> inferred from texture.format === 'bgra8unorm'.
  const res1 = presenter.bindExternalTexture(extBgraTex, 16, 8);
  assert.equal(res1.format, BINK_PIXEL_FORMAT.BGRA8);
  assert.equal(presenter.pixelFormat, BINK_PIXEL_FORMAT.BGRA8);

  // Explicit 'bgra8unorm' WebGPU format token also accepted.
  const res2 = presenter.bindExternalTexture(extBgraTex, 16, 8, 'bgra8unorm');
  assert.equal(res2.format, BINK_PIXEL_FORMAT.BGRA8);

  const enc = device1.createCommandEncoder();
  const presented = presenter.presentFrame(enc, { kind: 'GPUTextureView' }, 320, 180);
  assert.equal(presented.presented, true);
  assert.equal(device1.drawCalls.length, 1);

  presenter.destroy();
  assert.equal(extBgraTex.destroyed, false, 'external texture must remain caller-owned');
});

test('swapchain format compatibility switches cleanly between bgra8unorm, rgba8unorm, bgra8unorm-srgb, and rgba16float', () => {
  const device = createHardeningMockDevice('swapchain-formats');
  const presenter = new BinkVideoPresenter({
    device,
    presentationFormat: 'bgra8unorm',
    colorSpace: YUV_COLOR_SPACE.BT709,
    colorRange: YUV_COLOR_RANGE.LIMITED,
    chromaOrder: BINK_CHROMA_ORDER.YVU,
  });

  const w = 16;
  const h = 8;
  const y = new Uint8Array(w * h).fill(180);
  const cr = new Uint8Array((w / 2) * (h / 2)).fill(200);
  const cb = new Uint8Array((w / 2) * (h / 2)).fill(90);
  presenter.uploadYuv420Frame({ y, u: cr, v: cb, width: w, height: h });

  const targetView = { kind: 'GPUTextureView' };
  const formats = [
    { format: 'bgra8unorm', expectLinear: false },
    { format: 'rgba8unorm', expectLinear: false },
    { format: 'bgra8unorm-srgb', expectLinear: true },
    { format: 'rgba8unorm-srgb', expectLinear: true },
    { format: 'rgba16float', expectLinear: true },
  ];

  for (let i = 0; i < formats.length; i += 1) {
    const { format, expectLinear } = formats[i];
    presenter.setPresentationFormat(format);
    const res = presenter.presentFrame(device.createCommandEncoder(), targetView, 320, 180, {
      nowMs: i * 33,
    });
    assert.equal(res.presented, true);
    assert.equal(device.createdPipelines[i].targetFormat, format);
    const flags = new Uint32Array(device.writeBufferCalls.at(-1).data.buffer)[3];
    assert.equal(
      (flags & UNIFORM_FLAG_OUTPUT_LINEAR) !== 0,
      expectLinear,
      `format ${format} outputLinear flag mismatch`
    );
  }

  // Shader module and uniform buffer were created once and reused across all 5 swapchain formats.
  assert.equal(device.createdShaderModules.length, 1);
  assert.equal(device.createdBuffers.length, 1);
  presenter.destroy();
});

test('256-byte bytesPerRow alignment holds for height=1, odd NV12/YUV420P/BGRA8, and SharedArrayBuffer fallback', () => {
  const device = createHardeningMockDevice('alignment-edge');
  const presenter = new BinkVideoPresenter({ device, doubleBuffer: true });

  // 1) height = 1 BGRA8 with tight buffer (width=7 -> 28B tight -> 256B aligned).
  const bgra1 = new Uint8Array(7 * 4);
  for (let i = 0; i < bgra1.length; i += 1) bgra1[i] = (i + 7) & 0xff;
  const r1 = presenter.uploadBgraFrame(bgra1, 7, 1);
  assert.equal(r1.bytesPerRow, WEBGPU_BYTES_PER_ROW_ALIGNMENT);
  assert.equal(device.writeTextureCalls.at(-1).layout.bytesPerRow, 256);
  assert.equal(device.writeTextureCalls.at(-1).data[28], 0, 'padding tail must be zeroed');

  // 2) Odd NV12 (13x5 -> Y 13x5 padded to 256, UV 7x3 tight=14B padded to 256).
  const yOdd = new Uint8Array(13 * 5).fill(0xaa);
  const uvOdd = new Uint8Array(7 * 3 * 2).fill(0x55);
  const r2 = presenter.uploadNv12Frame({ y: yOdd, uv: uvOdd, width: 13, height: 5 });
  assert.equal(r2.yBytesPerRow, 256);
  assert.equal(r2.uvBytesPerRow, 256);
  const uvCall = device.writeTextureCalls.at(-1);
  assert.deepEqual(uvCall.size, { width: 7, height: 3, depthOrArrayLayers: 1 });
  assert.equal(uvCall.data[13], 0x55);
  assert.equal(uvCall.data[14], 0x00, 'NV12 UV row tail must be zeroed');

  // 3) SharedArrayBuffer upload with allowSharedDirectUpload=true falls back cleanly on TypeError.
  if (typeof SharedArrayBuffer === 'function') {
    let sabRejected = false;
    const sabDevice = createHardeningMockDevice('sab-fallback', {
      onWriteTexture(_dest, data) {
        if (data.buffer instanceof SharedArrayBuffer) {
          sabRejected = true;
          throw new TypeError('SharedArrayBuffer not accepted by queue.writeTexture');
        }
      },
    });
    const sabPresenter = new BinkVideoPresenter({
      device: sabDevice,
      allowSharedDirectUpload: true,
      allowUnalignedDirectUpload: true,
    });
    const sab = new SharedArrayBuffer(256 * 2);
    const sabView = new Uint8Array(sab);
    sabView.fill(0x77);
    sabPresenter.uploadRgbaFrame(sabView, 64, 2, { strideBytes: 256 });
    assert.equal(sabRejected, true);
    assert.equal(sabPresenter.getStats().sharedDirectFallbackCount, 1);
    assert.equal(sabDevice.writeTextureCalls.at(-1).data[0], 0x77);

    // Next upload uses cached scratch copy directly without throwing again.
    sabRejected = false;
    sabPresenter.uploadRgbaFrame(sabView, 64, 2, { strideBytes: 256 });
    assert.equal(sabRejected, false);
    sabPresenter.destroy();
  }

  presenter.destroy();
});

test('destroyed plane texture recovery, mid-allocation error safety, and pending upload rollback prevent WebGPU crashes', () => {
  // 1) Externally destroyed slot texture is skipped safely on presentFrame and reallocated on next upload.
  const device = createHardeningMockDevice('destroyed-tex');
  const presenter = new BinkVideoPresenter({ device, doubleBuffer: false });
  const rgba = new Uint8Array(8 * 4 * 4).fill(200);
  presenter.uploadRgbaFrame(rgba, 8, 4);

  const firstTex = device.createdTextures[0];
  firstTex.destroy(); // Simulate externally destroyed texture before presentFrame!

  const skippedRes = presenter.presentFrame(
    device.createCommandEncoder(),
    { kind: 'GPUTextureView' },
    64,
    32
  );
  assert.equal(skippedRes.presented, false, 'presentFrame must not draw with a destroyed plane texture');
  assert.equal(device.drawCalls.length, 0);

  // Next upload detects destroyed texture and allocates a fresh live replacement.
  presenter.uploadRgbaFrame(rgba, 8, 4);
  const replacementTex = device.createdTextures.at(-1);
  assert.notEqual(replacementTex, firstTex);
  assert.equal(replacementTex.destroyed, false);
  const okRes = presenter.presentFrame(
    device.createCommandEncoder(),
    { kind: 'GPUTextureView' },
    64,
    32
  );
  assert.equal(okRes.presented, true);
  assert.equal(device.drawCalls.length, 1);
  presenter.destroy();

  // 2) Mid-allocation createTexture failure during resize cleans up partial planes and leaves _hasFrame=false.
  let failOnUPlane = false;
  const failDevice = createHardeningMockDevice('partial-alloc', {
    onCreateTexture(desc) {
      if (failOnUPlane && desc.label.includes('-u-')) {
        throw new Error('simulated OOM creating U plane');
      }
    },
  });
  const failPresenter = new BinkVideoPresenter({ device: failDevice, doubleBuffer: false });
  const y1 = new Uint8Array(16 * 8).fill(100);
  const uv1 = new Uint8Array(8 * 4).fill(128);
  failPresenter.uploadYuv420Frame({ y: y1, u: uv1, v: uv1, width: 16, height: 8 });
  assert.equal(failPresenter.getStats().hasFrame, true);

  // Trigger resolution change where Y succeeds and U throws.
  failOnUPlane = true;
  const y2 = new Uint8Array(32 * 16).fill(120);
  const uv2 = new Uint8Array(16 * 8).fill(128);
  assert.throws(
    () => failPresenter.uploadYuv420Frame({ y: y2, u: uv2, v: uv2, width: 32, height: 16 }),
    /simulated OOM/
  );
  // Newly created Y plane must have been destroyed (no GPU leak) and presentFrame must not crash!
  for (const tex of failDevice.createdTextures) {
    assert.equal(tex.destroyed, true, `texture ${tex.label} must not leak after partial allocation failure`);
  }
  assert.equal(failPresenter.getStats().hasFrame, false);
  const safePresent = failPresenter.presentFrame(
    failDevice.createCommandEncoder(),
    { kind: 'GPUTextureView' },
    320,
    180
  );
  assert.equal(safePresent.presented, false);
  assert.equal(failDevice.drawCalls.length, 0);
  failPresenter.destroy();

  // 3) Mid-frame stagingPool error rolls back partial pending uploads for the slot.
  const stDevice = createHardeningMockDevice('staging-rollback');
  const pool = new GpuStagingPool({ device: stDevice, capacityBytes: 65536 });
  const stPresenter = new BinkVideoPresenter({ device: stDevice, stagingPool: pool, doubleBuffer: false });
  let uploadCalls = 0;
  const origUpload = stPresenter._uploadPlane.bind(stPresenter);
  stPresenter._uploadPlane = (...args) => {
    uploadCalls += 1;
    if (uploadCalls === 2) {
      throw new Error('simulated U upload failure');
    }
    return origUpload(...args);
  };
  assert.throws(
    () => stPresenter.uploadYuv420Frame({ y: y1, u: uv1, v: uv1, width: 16, height: 8 }),
    /simulated U upload failure/
  );
  assert.equal(
    stPresenter.getStats().pendingUploads,
    0,
    'partial Y pending upload must be rolled back when U plane fails'
  );
  stPresenter.destroy();
  pool.destroy();
});

test('device.lost, setDevice, and destroy complete full cleanup even when GPU destroy() throws', async () => {
  let now = 1000;
  const device1 = createHardeningMockDevice('throw-destroy-1', { throwOnDestroy: true });
  const presenter = new BinkVideoPresenter({
    device: device1,
    doubleBuffer: true,
    now: () => now,
  });

  const rgba = new Uint8Array(16 * 8 * 4).fill(180);
  presenter.uploadRgbaFrame(rgba, 16, 8);
  presenter.presentFrame(device1.createCommandEncoder(), { kind: 'GPUTextureView' }, 160, 80, {
    nowMs: 1000,
  });
  now = 1030;
  presenter.uploadRgbaFrame(rgba, 16, 8);
  presenter.presentFrame(device1.createCommandEncoder(), { kind: 'GPUTextureView' }, 160, 80, {
    nowMs: 1030,
  });

  // Trigger device.lost on a device whose texture/buffer destroy() throws.
  device1.triggerLost({ reason: 'unknown', message: 'driver reset' });
  await device1.lost;
  await Promise.resolve();

  assert.equal(presenter.getStats().hasFrame, false);
  assert.equal(presenter.getStats().pipelineReady, false);
  assert.equal(presenter.bindGroupCacheSize, 0);
  assert.equal(presenter._lastPresentMs, null, 'device.lost must reset pacing anchor');
  assert.equal(presenter._lastAdvanceMs, null, 'device.lost must reset advance anchor');

  // Switch to device2: setDevice must clear stale _sharedDirectQueue reference.
  const device2 = createHardeningMockDevice('recovered-2');
  presenter.setDevice(device2);
  assert.equal(presenter._sharedDirectQueue, null);
  assert.equal(presenter._sharedDirectSupported, null);

  // Presenting 10 seconds later on device2 must NOT record a bogus 10s frame spike.
  presenter.uploadRgbaFrame(rgba, 16, 8);
  const rec = presenter.presentFrame(device2.createCommandEncoder(), { kind: 'GPUTextureView' }, 160, 80, {
    nowMs: 11030,
  });
  assert.equal(rec.presented, true);
  assert.equal(presenter.framesOver30FpsBudget, 0);

  // destroy() with throwing textures/buffers must still finish cleanly and mark destroyed.
  const device3 = createHardeningMockDevice('throw-destroy-3', { throwOnDestroy: true });
  presenter.setDevice(device3);
  presenter.uploadRgbaFrame(rgba, 16, 8);
  presenter.presentFrame(device3.createCommandEncoder(), { kind: 'GPUTextureView' }, 160, 80);
  assert.doesNotThrow(() => presenter.destroy());
  assert.equal(presenter.isDestroyed, true);
  assert.equal(presenter.bindGroupCacheSize, 0);
});

test('presentFrame scissor rect stays strictly in-bounds across fractional, sub-pixel, and extreme aspect targets', () => {
  const device = createHardeningMockDevice('scissor-bounds');
  const presenter = new BinkVideoPresenter({ device, doubleBuffer: false });

  // Extreme tall frame (1x100) into 100x100 target.
  presenter.uploadRgbaFrame(new Uint8Array(1 * 100 * 4).fill(255), 1, 100);
  presenter.presentFrame(device.createCommandEncoder(), { kind: 'GPUTextureView' }, 100, 100);
  let sc = device.scissorCalls.at(-1);
  assert.ok(sc.x >= 0 && sc.w >= 1 && sc.x + sc.w <= 100);
  assert.ok(sc.y >= 0 && sc.h >= 1 && sc.y + sc.h <= 100);

  // Fractional DPR-scaled target (127.4 x 71.6).
  presenter.presentFrame(device.createCommandEncoder(), { kind: 'GPUTextureView' }, 127.4, 71.6);
  sc = device.scissorCalls.at(-1);
  assert.ok(sc.x >= 0 && sc.w >= 1 && sc.x + sc.w <= 127);
  assert.ok(sc.y >= 0 && sc.h >= 1 && sc.y + sc.h <= 71);

  // Sub-pixel target (< 1 px) skips setScissorRect instead of emitting out-of-bounds width=1.
  const countBefore = device.scissorCalls.length;
  presenter.presentFrame(device.createCommandEncoder(), { kind: 'GPUTextureView' }, 0.5, 0.5);
  assert.equal(device.scissorCalls.length, countBefore);

  presenter.destroy();
});

test('bink_presenter.js works cleanly in classic Web Worker global scope without CommonJS', () => {
  const src = fs.readFileSync(path.resolve('web/workers/bink_presenter.js'), 'utf8');
  const sandbox = {
    console,
    Math,
    Number,
    Object,
    Array,
    ArrayBuffer,
    SharedArrayBuffer,
    Uint8Array,
    Uint32Array,
    Float32Array,
    WeakMap,
    TypeError,
    RangeError,
    Error,
    Boolean,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.runInNewContext(src, sandbox, { filename: 'bink_presenter.js' });
  assert.ok(sandbox.PlayGta6BinkPresenter);
  assert.equal(typeof sandbox.PlayGta6BinkPresenter.BinkVideoPresenter, 'function');
  assert.equal(sandbox.PlayGta6BinkPresenter.WEBGPU_BYTES_PER_ROW_ALIGNMENT, 256);
});
