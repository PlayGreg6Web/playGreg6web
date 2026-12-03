'use strict';

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const MODULE_PATH = path.resolve(__dirname, '../web/workers/frame_visual_probe.js');
const require = createRequire(import.meta.url);
const probeMod = require(MODULE_PATH);

test('UMD module works in Node CommonJS and classic Web Worker importScripts with idempotent double-load', () => {
  assert.equal(Object.isFrozen(probeMod), true);
  assert.equal(typeof probeMod.createFrameVisualProbe, 'function');
  assert.equal(typeof probeMod.selectProbeTextures, 'function');
  assert.equal(typeof probeMod.summarizeTextureBytes, 'function');
  assert.equal(typeof probeMod.captureFrameTextures, 'function');

  const source = fs.readFileSync(MODULE_PATH, 'utf8');
  assert.equal(/\bexport\s+(default|const|let|var|function|class|\{)/.test(source), false);
  assert.equal(/\bimport\s+/.test(source), false);

  const workerGlobal = { console };
  workerGlobal.self = workerGlobal;
  workerGlobal.globalThis = workerGlobal;
  const ctx = vm.createContext(workerGlobal);
  const beforeKeys = new Set(Object.keys(workerGlobal));

  vm.runInContext(source, ctx, { filename: 'frame_visual_probe.js' });
  const firstApi = workerGlobal.PlayGta6FrameVisualProbe;
  assert.ok(firstApi && typeof firstApi === 'object');
  assert.equal(Object.isFrozen(firstApi), true);

  // Double-load must not throw and must preserve identical frozen reference.
  vm.runInContext(source, ctx, { filename: 'frame_visual_probe.js' });
  assert.equal(workerGlobal.PlayGta6FrameVisualProbe, firstApi);

  // Zero stray top-level globals leaked.
  const addedKeys = Object.keys(workerGlobal).filter((k) => !beforeKeys.has(k));
  assert.deepEqual(addedKeys, ['PlayGta6FrameVisualProbe']);
});

test('disabled probe has zero overhead and never touches GPU device', async () => {
  const pDefault = probeMod.createFrameVisualProbe();
  const pExplicit = probeMod.createFrameVisualProbe({ enabled: false });
  assert.equal(pDefault, pExplicit);
  assert.equal(pDefault.enabled, false);
  assert.equal(pDefault.isEnabled(), false);
  assert.equal(pDefault.shouldCaptureFrame(1, 999), false);
  assert.equal(pDefault.beginFrame(1, 999), false);
  assert.equal(pDefault.recordPassSummary({ passIdx: 0, drawCount: 10 }), false);
  assert.equal(pDefault.formatPassReport(), '');
  assert.equal(pDefault.getPassSummaries().length, 0);
  assert.equal(Object.isFrozen(pDefault.getPassSummaries()), true);

  let deviceTouched = false;
  const mockDevice = {
    createCommandEncoder() { deviceTouched = true; throw new Error('should not be called'); },
    createBuffer() { deviceTouched = true; throw new Error('should not be called'); },
    queue: { submit() { deviceTouched = true; } },
  };
  const captured = await pDefault.captureFrameTextures(mockDevice, [
    { id: 1, format: 'rgba8unorm', width: 4, height: 4, texture: {} },
  ]);
  assert.deepEqual(captured, []);
  assert.equal(deviceTouched, false);
});

test('configuration defaults and heavy-frame gating trigger on configured frames', () => {
  assert.deepEqual(probeMod.DEFAULT_CONFIG.heavyFrames, [1, 10, 30, 55, 80]);
  assert.equal(probeMod.DEFAULT_CONFIG.minDrawsForHeavy, 100);
  assert.equal(probeMod.DEFAULT_CONFIG.minPassesForHeavy, 10);
  assert.equal(probeMod.DEFAULT_CONFIG.maxTexturesPerCapture, 64);
  assert.equal(probeMod.DEFAULT_MAX_READBACK_BYTES, 200 * 1024 * 1024);
  assert.equal(probeMod.DEFAULT_CONFIG.maxReadbackBytes, 200 * 1024 * 1024);
  assert.ok(probeMod.MAX_RECORDED_PASSES >= 2048);

  const probe = probeMod.createFrameVisualProbe({
    enabled: true,
    heavyFrames: [1, 3],
    minDrawsForHeavy: 10,
    minPassesForHeavy: 0,
  });
  assert.equal(probe.isEnabled(), true);
  assert.equal(probe.config.minDrawsForHeavy, 10);
  assert.equal(probe.config.minPassesForHeavy, 0);
  assert.equal(probe.shouldCaptureFrame(1, 5, 0), false);
  assert.equal(probe.shouldCaptureFrame(1, 10, 0), true);
  assert.equal(probe.shouldCaptureFrame(2, 50, 0), false);

  // Non-heavy frames do not increment heavyFrameCount.
  assert.equal(probe.beginFrame(100, 4, 0), false);
  assert.equal(probe.beginFrame(101, 9, 0), false);
  // Heavy #1 -> capture
  assert.equal(probe.beginFrame(102, 10, 0), true);
  // Heavy #2 -> skip
  assert.equal(probe.beginFrame(103, 25, 0), false);
  // Heavy #3 -> capture
  assert.equal(probe.beginFrame(104, 30, 0), true);

  probe.reset();
  assert.equal(probe.beginFrame(200, 12, 0), true);
});

test('default 3D thresholds skip 2D menu/UI frames (23 draws, 3 passes) and capture 3D world frames (120 draws, 12 passes) as heavy=#1', () => {
  const probe = probeMod.createFrameVisualProbe({ enabled: true });
  assert.equal(probe.config.minDrawsForHeavy, 100);
  assert.equal(probe.config.minPassesForHeavy, 10);

  // 2D menu/UI frames (23 draws, 3 passes) must NEVER count as heavy or burn capture slots.
  assert.equal(probe.shouldCaptureFrame(1, 23, 3), false);
  for (let f = 58; f <= 65; f++) {
    assert.equal(probe.beginFrame(f, 23, 3), false);
  }
  // High-draw 2D UI frame with only 3 passes must also be rejected by minPassesForHeavy.
  assert.equal(probe.shouldCaptureFrame(1, 150, 3), false);
  assert.equal(probe.beginFrame(66, 150, 3), false);
  // Low-draw multi-pass frame must also be rejected by minDrawsForHeavy.
  assert.equal(probe.shouldCaptureFrame(1, 50, 15), false);
  assert.equal(probe.beginFrame(67, 50, 15), false);

  // shouldCaptureFrame also checks pass count tracked via recordPassSummary when passCount is omitted.
  for (let p = 0; p < 3; p++) probe.recordPassSummary({ passIdx: p, drawCount: 40 });
  assert.equal(probe.shouldCaptureFrame(1, 120), false);
  for (let p = 3; p < 12; p++) probe.recordPassSummary({ passIdx: p, drawCount: 10 });
  assert.equal(probe.shouldCaptureFrame(1, 120), true);

  // First true 3D world frame (120 draws, 12 passes) MUST capture as heavy=#1.
  assert.equal(probe.shouldCaptureFrame(1, 120, 12), true);
  assert.equal(probe.beginFrame(90, 120, 12), true);
  for (let p = 0; p < 12; p++) probe.recordPassSummary({ passIdx: p, drawCount: 10, drawnCount: 10 });
  const parsed = JSON.parse(probe.formatPassReport().slice('[visual_probe_passes] '.length));
  assert.equal(parsed.frameIndex, 90);
  assert.equal(parsed.heavyFrame, 1);
  assert.equal(parsed.passCount, 12);
  assert.equal(parsed.totalDraws, 120);

  // Explicit test overrides { minDrawsForHeavy: 1, minPassesForHeavy: 0 } and { minDrawsForHeavy: 20, minPassesForHeavy: 1 } work cleanly.
  const zeroPassProbe = probeMod.createFrameVisualProbe({
    enabled: true,
    heavyFrames: [1],
    minDrawsForHeavy: 1,
    minPassesForHeavy: 0,
  });
  assert.equal(zeroPassProbe.shouldCaptureFrame(1, 1, 0), true);
  assert.equal(zeroPassProbe.beginFrame(1, 1, 0), true);

  const singlePassProbe = probeMod.createFrameVisualProbe({
    enabled: true,
    heavyFrames: [1],
    minDrawsForHeavy: 20,
    minPassesForHeavy: 1,
  });
  assert.equal(singlePassProbe.shouldCaptureFrame(1, 20, 0), false);
  assert.equal(singlePassProbe.beginFrame(1, 20, 0), false);
  assert.equal(singlePassProbe.shouldCaptureFrame(1, 20, 1), true);
  assert.equal(singlePassProbe.beginFrame(2, 20, 1), true);
});

test('selectProbeTextures ranks Tier 0..3 targets ahead of generic and compressed textures under tight cap', () => {
  const candidates = [];
  // Add 40 large compressed world textures + 20 small generic textures first to try to crowd out critical targets.
  for (let i = 0; i < 40; i++) {
    candidates.push({ id: 1000 + i, format: 'bc7-rgba-unorm', width: 2048, height: 2048 });
  }
  for (let i = 0; i < 20; i++) {
    candidates.push({ id: 2000 + i, format: 'rgba8unorm', width: 128, height: 128 });
  }
  candidates.push(
    { id: 'gbuf_small', format: 'rgb10a2unorm', width: 640, height: 360 },
    { id: 'gbuf_large', format: 'rgba8unorm-srgb', width: 1280, height: 720 },
    { id: 'vis_r32u', format: 'r32uint', width: 1280, height: 720 },
    { id: 'depth_d24', format: 'depth24plus-stencil8', width: 1920, height: 1080 },
    { id: 'depth_d32', format: 'depth32float', width: 1920, height: 1080 },
    { id: 'hdr_bloom', format: 'rg11b10ufloat', width: 640, height: 360 },
    { id: 'hdr_main', format: 'rgba16float', width: 1920, height: 1080 },
    { id: 'present_like', format: 'rgba8unorm', width: 1920, height: 1080 },
    { id: 'exposure_1x1', format: 'rgba32float', width: 1, height: 1 },
    { id: 'exposure_2x2', format: 'r32float', width: 2, height: 2 },
    { id: 'swapchain', format: 'bgra8unorm', width: 1280, height: 720, isSwapchain: true },
    { id: 'ignored_3d', format: 'rgba16float', width: 64, height: 64, dimension: '3d' },
    { id: 'ignored_zero', format: 'rgba8unorm', width: 0, height: 10 }
  );

  const selected = probeMod.selectProbeTextures(candidates, 11);
  assert.equal(selected.length, 11);
  const ids = selected.map((t) => t.id);
  const tiers = selected.map((t) => t.tier);

  assert.deepEqual(ids, [
    'swapchain',     // Tier 0 (isSwapchain)
    'exposure_2x2',  // Tier 0 (auto-exposure 4 px)
    'exposure_1x1',  // Tier 0 (auto-exposure 1 px)
    'hdr_main',      // Tier 1 (1920x1080 rgba16float)
    'gbuf_small',    // Tier 1 (640x360 rgb10a2unorm, id 'gbuf_small' < 'hdr_bloom')
    'hdr_bloom',     // Tier 1 (640x360 rg11b10ufloat)
    'depth_d24',     // Tier 2 (1920x1080, id 'depth_d24' < 'depth_d32')
    'depth_d32',     // Tier 2 (1920x1080)
    'vis_r32u',      // Tier 2 (1280x720)
    'present_like',  // Tier 3 (1920x1080 rgba8unorm non-swapchain)
    'gbuf_large',    // Tier 3 (1280x720 rgba8unorm-srgb)
  ]);
  assert.deepEqual(tiers, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3]);

  // Also accepts Map iterables directly without mutating originals.
  const texMap = new Map([
    [5, { format: 'rg16float', width: 640, height: 360 }],
    [2, { format: 'rg32float', width: 4, height: 4 }],
  ]);
  const fromMap = probeMod.selectProbeTextures(texMap, 2);
  assert.deepEqual(fromMap.map((t) => t.id), [2, 5]);
  assert.equal(texMap.get(2).tier, undefined);
});

test('4K/2K rgba8unorm atlases are Tier 4 and ranked strictly after swapchain, exposure, HDR, depth twin, visbuffer, and G-buffer', async () => {
  const texTwin305 = { label: 'depth_305_r32f_twin', format: 'r32float', usage: 0x15 };
  const candidates = [
    // Giant UI/atlas textures that previously starved Tier 1..3 under a 128 MiB budget:
    { id: 'atlas_4k', format: 'rgba8unorm', width: 4096, height: 4096, usage: 0x05, texture: { label: 'atlas_4k' } },
    { id: 'ui_4k', format: 'rgba8unorm', width: 3840, height: 2160, usage: 0x05, texture: { label: 'ui_4k' } },
    { id: 'atlas_2k', format: 'rgba8unorm', width: 2048, height: 2048, usage: 0x05, texture: { label: 'atlas_2k' } },
    { id: 'atlas_tall', format: 'rgba8unorm', width: 1280, height: 2560, usage: 0x05, texture: { label: 'atlas_tall' } },
    // Key 3D frame targets:
    { id: 'gbuf_1280', format: 'rgba8unorm', width: 1280, height: 720, usage: 0x05, texture: { label: 'gbuf_1280' } },
    { id: 'vis_1280', format: 'r32uint', width: 1280, height: 720, usage: 0x05, texture: { label: 'vis_1280' } },
    {
      id: 'depth_305',
      format: 'depth32float',
      width: 1280,
      height: 720,
      usage: 0x15,
      texture: { label: 'depth_305' },
      floatTwinTexture: texTwin305,
    },
    { id: 'hdr_298', format: 'rgba16float', width: 1280, height: 720, usage: 0x05, texture: { label: 'hdr_298' } },
    { id: 'exposure_1x1', format: 'r32float', width: 1, height: 1, usage: 0x05, texture: { label: 'exposure_1x1' } },
    { id: 'swapchain', format: 'bgra8unorm', width: 1280, height: 720, isSwapchain: true, usage: 0x11, texture: { label: 'swapchain' } },
  ];

  const selected = probeMod.selectProbeTextures(candidates, 20);
  const byId = new Map(selected.map((t, idx) => [t.id, { idx, tier: t.tier }]));

  assert.equal(byId.get('swapchain').tier, 0);
  assert.equal(byId.get('exposure_1x1').tier, 0);
  assert.equal(byId.get('hdr_298').tier, 1);
  assert.equal(byId.get('depth_305').tier, 2);
  assert.equal(byId.get('vis_1280').tier, 2);
  assert.equal(byId.get('gbuf_1280').tier, 3);

  for (const giantId of ['atlas_4k', 'ui_4k', 'atlas_2k', 'atlas_tall']) {
    assert.equal(byId.get(giantId).tier, 4, `${giantId} must be Tier 4`);
    for (const keyId of ['swapchain', 'exposure_1x1', 'hdr_298', 'depth_305', 'vis_1280', 'gbuf_1280']) {
      assert.ok(
        byId.get(keyId).idx < byId.get(giantId).idx,
        `${keyId} (idx ${byId.get(keyId).idx}) must rank strictly before ${giantId} (idx ${byId.get(giantId).idx})`
      );
    }
  }

  // Verify under a 24 MiB budget, all 6 key 3D targets (swapchain + exposure + HDR + depth twin + visbuffer + G-buffer)
  // are captured while the 4K/2K atlases are excluded cleanly instead of starving Tier 1..3.
  const copiedIds = [];
  const mockDevice = {
    pushErrorScope() {},
    popErrorScope() { return Promise.resolve(null); },
    createBuffer(desc) {
      return {
        desc,
        mapAsync() { return Promise.resolve(); },
        getMappedRange(_off, size) { return new ArrayBuffer(size || desc.size); },
        unmap() {},
        destroy() {},
      };
    },
    createCommandEncoder(desc) {
      return {
        copyTextureToBuffer() { copiedIds.push(desc && desc.label); },
        finish() { return {}; },
      };
    },
    queue: { submit() {} },
  };
  const results = await probeMod.captureFrameTextures(mockDevice, candidates, {
    maxReadbackBytes: 24 * 1024 * 1024,
    logFn() {},
  });
  const capturedIds = results.map((r) => r.id);
  for (const keyId of ['swapchain', 'exposure_1x1', 'hdr_298', 'depth_305', 'vis_1280', 'gbuf_1280']) {
    assert.ok(capturedIds.includes(keyId), `${keyId} must be captured and never starved by giant atlases`);
  }
  assert.equal(capturedIds.includes('atlas_4k'), false);
  assert.equal(capturedIds.includes('ui_4k'), false);
});

test('MAX_RECORDED_PASSES >= 2048 retains passes past index 512', () => {
  assert.ok(probeMod.MAX_RECORDED_PASSES >= 2048);
  const probe = probeMod.createFrameVisualProbe({
    enabled: true,
    heavyFrames: [1],
    minDrawsForHeavy: 1,
    minPassesForHeavy: 1,
  });
  assert.equal(probe.beginFrame(9808, 1200, 700), true);

  const totalToRecord = 700;
  for (let i = 0; i < totalToRecord; i++) {
    assert.equal(
      probe.recordPassSummary({ passIdx: i, drawCount: 1, drawnCount: 1, skippedCount: 0 }),
      true,
      `pass ${i} must be recorded`
    );
  }
  const summaries = probe.getPassSummaries();
  assert.equal(summaries.length, totalToRecord);
  assert.equal(summaries[511].passIdx, 511);
  assert.equal(summaries[512].passIdx, 512);
  assert.equal(summaries[699].passIdx, 699);

  // Fill all the way to MAX_RECORDED_PASSES and verify hard cap holds cleanly.
  for (let i = totalToRecord; i < probeMod.MAX_RECORDED_PASSES; i++) {
    assert.equal(probe.recordPassSummary({ passIdx: i, drawCount: 1, drawnCount: 1 }), true);
  }
  assert.equal(probe.getPassSummaries().length, probeMod.MAX_RECORDED_PASSES);
  assert.equal(probe.recordPassSummary({ passIdx: probeMod.MAX_RECORDED_PASSES, drawCount: 1 }), false);
});

test('alignBytesPerRow and bytesPerPixelForFormat handle valid and unsupported formats cleanly', () => {
  assert.equal(probeMod.alignBytesPerRow(0), 0);
  assert.equal(probeMod.alignBytesPerRow(-8), 0);
  assert.equal(probeMod.alignBytesPerRow(1), 256);
  assert.equal(probeMod.alignBytesPerRow(256), 256);
  assert.equal(probeMod.alignBytesPerRow(257), 512);
  assert.equal(probeMod.alignBytesPerRow(1920 * 4), 7680);

  assert.equal(probeMod.bytesPerPixelForFormat('rgba8unorm'), 4);
  assert.equal(probeMod.bytesPerPixelForFormat('bgra8unorm-srgb'), 4);
  assert.equal(probeMod.bytesPerPixelForFormat('rgba16float'), 8);
  assert.equal(probeMod.bytesPerPixelForFormat('rg11b10ufloat'), 4);
  assert.equal(probeMod.bytesPerPixelForFormat('rgb10a2unorm'), 4);
  assert.equal(probeMod.bytesPerPixelForFormat('rgba32float'), 16);
  assert.equal(probeMod.bytesPerPixelForFormat('rg32float'), 8);
  assert.equal(probeMod.bytesPerPixelForFormat('r16float'), 2);
  assert.equal(probeMod.bytesPerPixelForFormat('r32float'), 4);
  assert.equal(probeMod.bytesPerPixelForFormat('depth32float'), 4);
  assert.equal(probeMod.bytesPerPixelForFormat('r32uint'), 4);
  assert.equal(probeMod.bytesPerPixelForFormat('rg32uint'), 8);
  assert.equal(probeMod.isUncopyableDepthFormat('depth32float'), true);
  assert.equal(probeMod.isUncopyableDepthFormat('depth24plus'), true);
  assert.equal(probeMod.isUncopyableDepthFormat('depth24plus-stencil8'), true);
  assert.equal(probeMod.isUncopyableDepthFormat('depth32float-stencil8'), true);
  assert.equal(probeMod.isUncopyableDepthFormat('r32float'), false);
  assert.equal(probeMod.isUncopyableDepthFormat('rgba16float'), false);

  // Unsupported / compressed / non-copyable formats return 0.
  assert.equal(probeMod.bytesPerPixelForFormat('bc1-rgba-unorm'), 0);
  assert.equal(probeMod.bytesPerPixelForFormat('bc7-rgba-unorm'), 0);
  assert.equal(probeMod.bytesPerPixelForFormat('depth24plus'), 0);
  assert.equal(probeMod.bytesPerPixelForFormat('depth24plus-stencil8'), 0);
  assert.equal(probeMod.bytesPerPixelForFormat('astc-4x4-unorm'), 0);
  assert.equal(probeMod.bytesPerPixelForFormat(''), 0);
  assert.equal(probeMod.bytesPerPixelForFormat(null), 0);
});

test('summarizeTextureBytes accurately decodes RGBA8/BGRA8, RGBA16F (NaN/Inf/subnormals), RG11B10UF, RGB10A2, F32, and UINT formats', () => {
  // 1. bgra8unorm (2x2 with 256B row stride and non-zero garbage in padding + subarray byteOffset)
  const backing = new Uint8Array(64 + 2 * 256);
  backing.fill(0xee); // poison padding bytes
  const bgra = backing.subarray(64);
  // Row 0: px0=(B=0,G=0,R=255,A=255) -> R=1,G=0,B=0,A=1; px1=(0,0,0,0)
  bgra.set([0, 0, 255, 255, 0, 0, 0, 0], 0);
  // Row 1: px0=(255,0,0,255) -> R=0,G=0,B=1,A=1; px1=(0,0,0,0)
  bgra.set([255, 0, 0, 255, 0, 0, 0, 0], 256);
  const sBgra = probeMod.summarizeTextureBytes(bgra, 'bgra8unorm', 2, 2, 256);
  assert.equal(sBgra.pixelCount, 4);
  assert.equal(sBgra.nonZeroCount, 2);
  assert.equal(sBgra.nonZeroPct, 50);
  assert.equal(sBgra.nanCount, 0);
  assert.equal(sBgra.infCount, 0);
  assert.deepEqual(sBgra.channelMeans, [0.25, 0, 0.25, 0.5]);

  // 2. rgba16float: normal (1.0, -0.5), subnormal (0x0001 = 2^-24), -0 (0x8000), +Inf (0x7c00), -Inf (0xfc00), NaN (0x7e00), 0
  const f16 = new Uint8Array(2 * 8);
  const dv16 = new DataView(f16.buffer);
  dv16.setUint16(0, 0x3c00, true);  // +1.0
  dv16.setUint16(2, 0xb800, true);  // -0.5
  dv16.setUint16(4, 0x0001, true);  // subnormal 2^-24
  dv16.setUint16(6, 0x8000, true);  // -0.0
  dv16.setUint16(8, 0x7c00, true);  // +Inf
  dv16.setUint16(10, 0xfc00, true); // -Inf
  dv16.setUint16(12, 0x7e00, true); // NaN
  dv16.setUint16(14, 0x0000, true); // +0.0
  assert.ok(Object.is(probeMod.decodeHalfFloat(0x8000), -0));
  assert.equal(probeMod.decodeHalfFloat(0x0001), Math.pow(2, -24));
  const sF16 = probeMod.summarizeTextureBytes(f16, 'rgba16float', 2, 1, 16);
  assert.equal(sF16.pixelCount, 2);
  assert.equal(sF16.nonZeroCount, 2);
  assert.equal(sF16.nanCount, 1);
  assert.equal(sF16.infCount, 2);
  assert.equal(sF16.minVal, -0.5);
  assert.equal(sF16.maxVal, 1.0);
  assert.equal(sF16.channelMeans[0], 1.0);
  assert.equal(sF16.channelMeans[1], -0.5);
  assert.equal(sF16.channelMeans[2], Math.pow(2, -24));
  assert.equal(sF16.channelMeans[3], 0);

  // 3. rg11b10ufloat: R=1.0 (0x3c0), G=subnormal (0x001 = 2^-20), B=+Inf (0x1f << 5 = 0x3e0)
  const f11 = new Uint8Array(4);
  const packed11 = (0x3c0) | (0x001 << 11) | (0x3e0 << 22);
  new DataView(f11.buffer).setUint32(0, packed11 >>> 0, true);
  const sF11 = probeMod.summarizeTextureBytes(f11, 'rg11b10ufloat', 1, 1, 4);
  assert.equal(sF11.infCount, 1);
  assert.equal(sF11.nanCount, 0);
  assert.equal(sF11.channelMeans[0], 1.0);
  assert.equal(sF11.channelMeans[1], Math.pow(2, -14) / 64);
  assert.equal(sF11.channelMeans[2], null);

  // 4. rgb10a2unorm: R=1023 (1.0), G=0, B=511 (~0.4995), A=3 (1.0)
  const rgb10 = new Uint8Array(4);
  const packed10 = (1023) | (0 << 10) | (511 << 20) | (3 << 30);
  new DataView(rgb10.buffer).setUint32(0, packed10 >>> 0, true);
  const s10 = probeMod.summarizeTextureBytes(rgb10, 'rgb10a2unorm', 1, 1, 4);
  assert.equal(s10.channelMeans[0], 1);
  assert.equal(s10.channelMeans[1], 0);
  assert.ok(Math.abs(s10.channelMeans[2] - 511 / 1023) < 1e-12);
  assert.equal(s10.channelMeans[3], 1);

  // 5. depth32float & rgba32float
  const d32 = new Float32Array([0.0, 0.5, 1.0, NaN]);
  const sD32 = probeMod.summarizeTextureBytes(d32, 'depth32float', 2, 2, 8);
  assert.equal(sD32.nonZeroCount, 2);
  assert.equal(sD32.nonZeroPct, 50);
  assert.equal(sD32.nanCount, 1);
  assert.equal(sD32.minVal, 0);
  assert.equal(sD32.maxVal, 1);
  assert.equal(sD32.meanVal, 0.5);

  const f32rgba = new Float32Array([2.5, -1.5, 0.0, 4.0]);
  const sF32 = probeMod.summarizeTextureBytes(f32rgba, 'rgba32float', 1, 1, 16);
  assert.equal(sF32.minVal, -1.5);
  assert.equal(sF32.maxVal, 4.0);
  assert.equal(sF32.meanVal, 1.25);

  // 6. r32uint & rg32uint with uniqueSampleCount cap (> 256 distinct values)
  const u32 = new Uint32Array(300);
  for (let i = 0; i < 300; i++) u32[i] = i;
  const sU32 = probeMod.summarizeTextureBytes(u32, 'r32uint', 300, 1, 1200);
  assert.equal(sU32.minUint, 0);
  assert.equal(sU32.maxUint, 299);
  assert.equal(sU32.nonZeroCount, 299);
  assert.equal(sU32.uniqueSampleCount, 256);

  const rg32u = new Uint32Array([0, 0, 7, 42]);
  const sRgU = probeMod.summarizeTextureBytes(rg32u, 'rg32uint', 2, 1, 16);
  assert.equal(sRgU.nonZeroPct, 50);
  assert.equal(sRgU.minUint, 0);
  assert.equal(sRgU.maxUint, 42);
  assert.equal(sRgU.uniqueSampleCount, 2);
});

test('recordPassSummary and formatPassReport preserve concrete pipeline state including falsy values', () => {
  const probe = probeMod.createFrameVisualProbe({ enabled: true, heavyFrames: [1], minDrawsForHeavy: 1 });
  assert.equal(probe.beginFrame(77, 15), true);

  probe.recordPassSummary({
    passIdx: 0,
    colorTargets: [{ id: 10, format: 'rgba16float', width: 1280, height: 720, loadOp: 'clear' }],
    depthTarget: { id: 11, format: 'depth32float', width: 1280, height: 720, depthLoadOp: 'clear' },
    drawCount: 12,
    drawnCount: 10,
    skippedCount: 2,
    viewport: { x: 0, y: 0, width: 1280, height: 720, minDepth: 0, maxDepth: 1 },
    depthCompare: 'greater-equal',
    depthWriteEnabled: false,
    cullMode: 'none',
    topology: 'triangle-list',
    vertexShaderHash: '0xdeadbeef',
    fragmentShaderHash: '0xcafebabe',
  });
  probe.recordPassSummary({
    passIdx: 1,
    colorTargets: [{ id: 12, format: 'bgra8unorm', width: 1280, height: 720 }],
    depthTarget: null,
    drawCount: 3,
    drawnCount: 3,
    skippedCount: 0,
    viewport: [0, 0, 1280, 720, 0, 1],
    depthCompare: 'always',
    depthWriteEnabled: true,
    cullMode: 'back',
    topology: 'triangle-strip',
    vertexShaderHash: '0x1111',
    fragmentShaderHash: '0x2222',
  });

  const report = probe.formatPassReport();
  assert.ok(report.startsWith('[visual_probe_passes] '));
  const parsed = JSON.parse(report.slice('[visual_probe_passes] '.length));
  assert.equal(parsed.frameIndex, 77);
  assert.equal(parsed.passCount, 2);
  assert.equal(parsed.totalDraws, 15);
  assert.equal(parsed.totalDrawn, 13);
  assert.equal(parsed.totalSkipped, 2);

  const p0 = parsed.passes[0];
  assert.deepEqual(p0.viewport, { x: 0, y: 0, width: 1280, height: 720, minDepth: 0, maxDepth: 1 });
  assert.equal(p0.depthCompare, 'greater-equal');
  assert.equal(p0.depthWriteEnabled, false);
  assert.equal(p0.cullMode, 'none');
  assert.equal(p0.topology, 'triangle-list');
  assert.equal(p0.vertexShaderHash, '0xdeadbeef');
  assert.equal(p0.fragmentShaderHash, '0xcafebabe');

  const p1 = parsed.passes[1];
  assert.deepEqual(p1.viewport, { x: 0, y: 0, width: 1280, height: 720, minDepth: 0, maxDepth: 1 });
  assert.equal(p1.depthWriteEnabled, true);
  assert.equal(p1.cullMode, 'back');
  assert.equal(p1.topology, 'triangle-strip');
});

test('captureFrameTextures bounds readback bytes, skips raw uncopyable depth & unsupported textures, reads depth float twin, isolates encoders, and cleans up staging buffers', async () => {
  const logs = [];
  const createdBuffers = [];
  const copyCalls = [];
  let encoderCount = 0;
  let submitCount = 0;
  let scopePushCount = 0;
  let scopePopCount = 0;

  // Prepare deterministic pixel payloads per mock texture
  const exposureBytes = new Uint8Array(256);
  new DataView(exposureBytes.buffer).setFloat32(0, 0.75, true);
  const depthTwinBytes = new Uint8Array(2 * 256);
  new DataView(depthTwinBytes.buffer).setFloat32(0, 0.25, true);
  new DataView(depthTwinBytes.buffer).setFloat32(256, 0.5, true);

  const payloadByTex = new Map();
  const texExposure = { label: 'auto_exposure' };
  const texRawDepth = { label: 'raw_depth32float_no_twin' };
  const texDepthWithTwin = { label: 'main_depth_src' };
  const texDepthTwinR32F = { label: 'main_depth_r32f_twin', format: 'r32float', usage: 0x15 };
  const texFailMap = { label: 'failing_map' };
  const texTooBig = { label: 'oversized_hdr' };
  const texBc7 = { label: 'world_bc7' };
  const texMsaa = { label: 'msaa_rt' };
  const texNoCopySrc = { label: 'no_copy_src' };

  payloadByTex.set(texExposure, exposureBytes);
  payloadByTex.set(texDepthTwinR32F, depthTwinBytes);

  const mockDevice = {
    pushErrorScope() { scopePushCount++; },
    popErrorScope() { scopePopCount++; return Promise.resolve(null); },
    createBuffer(desc) {
      const buf = {
        desc,
        mapped: false,
        unmapped: false,
        destroyed: false,
        sourceTex: null,
        mapAsync() {
          if (this.sourceTex === texFailMap) return Promise.reject(new Error('device lost during map'));
          this.mapped = true;
          return Promise.resolve();
        },
        getMappedRange(offset, size) {
          const src = payloadByTex.get(this.sourceTex) || new Uint8Array(desc.size);
          return src.buffer.slice(src.byteOffset + (offset || 0), src.byteOffset + (offset || 0) + (size || desc.size));
        },
        unmap() { this.unmapped = true; },
        destroy() { this.destroyed = true; },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createCommandEncoder() {
      encoderCount++;
      return {
        copyTextureToBuffer(src, dst, size) {
          dst.buffer.sourceTex = src.texture;
          copyCalls.push({ src, dst, size });
        },
        finish() { return { cmdBuf: true }; },
      };
    },
    queue: {
      submit(list) { submitCount += list.length; },
    },
  };

  const textures = [
    { id: 'bc7', format: 'bc7-rgba-unorm', width: 1024, height: 1024, usage: 0x05, texture: texBc7 },
    { id: 'msaa', format: 'rgba8unorm', width: 4, height: 4, sampleCount: 4, usage: 0x05, texture: texMsaa },
    { id: 'no_copy', format: 'rgba8unorm', width: 4, height: 4, usage: 0x10, texture: texNoCopySrc },
    { id: 'oversized', format: 'rgba16float', width: 1920, height: 1080, usage: 0x05, texture: texTooBig },
    { id: 'exposure', format: 'r32float', width: 1, height: 1, usage: 0x05, texture: texExposure },
    { id: 'raw_depth', format: 'depth32float', width: 2, height: 2, usage: 0x15, texture: texRawDepth },
    { id: 'depth_d24', format: 'depth24plus', width: 2, height: 2, usage: 0x15, texture: { label: 'd24' } },
    { id: 'depth_d32s8', format: 'depth32float-stencil8', width: 2, height: 2, usage: 0x15, texture: { label: 'd32s8' } },
    {
      id: 'depth_twinned',
      format: 'depth32float',
      width: 2,
      height: 2,
      usage: 0x15,
      texture: texDepthWithTwin,
      floatTwinTexture: texDepthTwinR32F,
    },
    { id: 'fail_map', format: 'rgba8unorm', width: 2, height: 2, usage: 0x05, texture: texFailMap },
  ];

  // Budget of 2048 bytes excludes 1920x1080 rgba16float (~16MB) but allows exposure (256B), depth_twinned (512B), fail_map (512B).
  const probe = probeMod.createFrameVisualProbe({
    enabled: true,
    maxTexturesPerCapture: 10,
    maxReadbackBytes: 2048,
    logFn: (line) => logs.push(line),
  });
  probe.beginFrame(42, 30);

  const results = await probe.captureFrameTextures(mockDevice, textures);
  // Per-texture isolated encoder, submit, and validation error scope (3 copied textures).
  assert.equal(encoderCount, 3);
  assert.equal(submitCount, 3);
  assert.equal(scopePushCount, 3);
  assert.equal(scopePopCount, 3);
  assert.equal(copyCalls.length, 3);
  assert.equal(copyCalls.some((c) => c.src.texture === texRawDepth), false, 'raw depth32float must never be copied');
  assert.equal(copyCalls.some((c) => c.src.texture === texDepthWithTwin), false, 'depth32float source must not be copied directly');
  assert.equal(copyCalls[0].src.texture, texExposure);
  assert.equal(copyCalls[0].src.mipLevel, 0);
  assert.equal(copyCalls[0].src.origin.z, 0);
  assert.equal(copyCalls[0].src.aspect, 'all');
  const depthTwinCopy = copyCalls.find((c) => c.src.texture === texDepthTwinR32F);
  assert.ok(depthTwinCopy, 'depth32float with r32float twin must copy from the r32float twin');
  assert.equal(depthTwinCopy.src.aspect, 'all');
  assert.equal(depthTwinCopy.dst.bytesPerRow, 256);

  // Every staging buffer created MUST be destroyed (and mapped ones unmapped), including the failing one.
  assert.equal(createdBuffers.length, 3);
  for (const buf of createdBuffers) {
    assert.equal(buf.destroyed, true);
    if (buf.mapped) assert.equal(buf.unmapped, true);
  }

  // Only the 2 succeeded readbacks appear in results and sanitized log.
  assert.equal(results.length, 2);
  assert.equal(results[0].id, 'exposure');
  assert.equal(results[0].stats.meanVal, 0.75);
  assert.equal(results[1].id, 'depth_twinned');
  assert.equal(results[1].sourceFormat, 'depth32float');
  assert.equal(results[1].readVia, 'r32float-twin');
  assert.equal(results[1].stats.nonZeroPct, 50);

  assert.equal(logs.length, 1);
  assert.ok(logs[0].startsWith('[visual_probe_textures] '));
  const logged = JSON.parse(logs[0].slice('[visual_probe_textures] '.length));
  assert.equal(logged.frameIndex, 42);
  assert.equal(logged.textureCount, 2);
  assert.equal(logged.totalReadbackBytes, 256 + 512);
  for (const tex of logged.textures) {
    assert.equal(typeof tex.stats.minVal, 'number');
    assert.equal(typeof tex.stats.maxVal, 'number');
    assert.equal(typeof tex.stats.meanVal, 'number');
    assert.equal(typeof tex.stats.nonZeroPct, 'number');
    assert.equal(typeof tex.stats.nanCount, 'number');
  }
  assert.equal(logged.textures[1].sourceFormat, 'depth32float');
  assert.equal(logged.textures[1].readVia, 'r32float-twin');
});

test('captureFrameTextures isolates per-texture encoder errors and validation error scopes without dropping sibling textures', async () => {
  const goodBytes = new Uint8Array(256);
  new DataView(goodBytes.buffer).setFloat32(0, 1.25, true);
  const r16fTwinBytes = new Uint8Array(256);
  new DataView(r16fTwinBytes.buffer).setUint16(0, 0x3c00, true); // 1.0 half-float

  const texThrowCopy = { label: 'throws_in_copy' };
  const texValidationErr = { label: 'dawn_validation_error' };
  const texGood = { label: 'good_hdr_target' };
  const texDepthR16Src = { label: 'depth_r16_src' };
  const texDepthR16Twin = { label: 'depth_r16_twin', format: 'r16float', usage: 0x15 };
  const texTwinNoCopySrc = { label: 'depth_twin_no_copy', format: 'r32float', usage: 0x14 };

  const payloadByTex = new Map([
    [texGood, goodBytes],
    [texDepthR16Twin, r16fTwinBytes],
  ]);

  const createdBuffers = [];
  const scopeResults = [];
  let scopePushes = 0;
  let scopePops = 0;
  let lastCopiedTex = null;

  const mockDevice = {
    pushErrorScope(filter) {
      assert.equal(filter, 'validation');
      scopePushes++;
      lastCopiedTex = null;
    },
    popErrorScope() {
      scopePops++;
      const err = lastCopiedTex === texValidationErr ? { message: 'mock GPUValidationError' } : null;
      scopeResults.push(err);
      return Promise.resolve(err);
    },
    createBuffer(desc) {
      const buf = {
        desc,
        mapped: false,
        unmapped: false,
        destroyed: false,
        sourceTex: null,
        mapAsync() {
          if (this.sourceTex === texValidationErr) {
            throw new Error('mapAsync must not be called when validation error scope failed');
          }
          this.mapped = true;
          return Promise.resolve();
        },
        getMappedRange(offset, size) {
          const src = payloadByTex.get(this.sourceTex) || new Uint8Array(desc.size);
          return src.buffer.slice(src.byteOffset + (offset || 0), src.byteOffset + (offset || 0) + (size || desc.size));
        },
        unmap() { this.unmapped = true; },
        destroy() { this.destroyed = true; },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createCommandEncoder() {
      return {
        copyTextureToBuffer(src, dst) {
          lastCopiedTex = src.texture;
          dst.buffer.sourceTex = src.texture;
          if (src.texture === texThrowCopy) {
            throw new Error('synchronous copyTextureToBuffer failure');
          }
        },
        finish() { return { cmdBuf: true }; },
      };
    },
    queue: { submit() {} },
  };

  const results = await probeMod.captureFrameTextures(mockDevice, [
    { id: 'a_throw', format: 'r32float', width: 1, height: 1, usage: 0x05, texture: texThrowCopy },
    { id: 'b_valerr', format: 'r32float', width: 1, height: 1, usage: 0x05, texture: texValidationErr },
    { id: 'c_good', format: 'r32float', width: 1, height: 1, usage: 0x05, texture: texGood },
    {
      id: 'd_r16_twin',
      format: 'depth24plus-stencil8',
      width: 1,
      height: 1,
      usage: 0x15,
      texture: texDepthR16Src,
      twinTexture: texDepthR16Twin,
    },
    {
      id: 'e_twin_no_copy_src',
      format: 'depth32float',
      width: 1,
      height: 1,
      usage: 0x15,
      texture: { label: 'depth_no_copy_twin_src' },
      floatTwinTexture: texTwinNoCopySrc,
    },
  ], { logFn() {} });

  assert.equal(scopePushes, 4);
  assert.equal(scopePops, 4, 'pushErrorScope and popErrorScope must remain balanced even when copyTextureToBuffer throws');
  assert.equal(results.length, 2);
  assert.equal(results[0].id, 'c_good');
  assert.equal(results[0].stats.meanVal, 1.25);
  assert.equal(results[1].id, 'd_r16_twin');
  assert.equal(results[1].sourceFormat, 'depth24plus-stencil8');
  assert.equal(results[1].readVia, 'r16float-twin');
  assert.equal(results[1].stats.meanVal, 1);

  for (const buf of createdBuffers) {
    assert.equal(buf.destroyed, true, 'every staging buffer must be destroyed');
  }

  // Also works when mock device omits pushErrorScope / popErrorScope entirely.
  const noScopeDevice = {
    createBuffer: mockDevice.createBuffer.bind(mockDevice),
    createCommandEncoder: mockDevice.createCommandEncoder.bind(mockDevice),
    queue: { submit() {} },
  };
  const noScopeRes = await probeMod.captureFrameTextures(noScopeDevice, [
    { id: 'throw_no_scope', format: 'r32float', width: 1, height: 1, usage: 0x05, texture: texThrowCopy },
    { id: 'good_no_scope', format: 'r32float', width: 1, height: 1, usage: 0x05, texture: texGood },
  ], { logFn() {} });
  assert.equal(noScopeRes.length, 1);
  assert.equal(noScopeRes[0].id, 'good_no_scope');
});

test('default maxTexturesPerCapture=64 and 200 MiB budget capture Tier 0+1+2+3 when Tier 0+1 fills 32 slots', async () => {
  const candidates = [];
  // Tier 0: 1 swapchain + 9 auto-exposure textures = 10 textures
  candidates.push({
    id: 'swapchain',
    format: 'bgra8unorm',
    width: 1280,
    height: 720,
    isSwapchain: true,
    usage: 0x11,
    texture: { label: 'swapchain' },
  });
  for (let i = 0; i < 9; i++) {
    candidates.push({
      id: 100 + i,
      format: 'r32float',
      width: 1,
      height: 1,
      usage: 0x05,
      texture: { label: `exposure_${i}` },
    });
  }
  // Tier 1: 22 HDR/TAA/bloom textures (bringing Tier 0 + Tier 1 to 32 textures total)
  for (let i = 0; i < 22; i++) {
    candidates.push({
      id: 200 + i,
      format: i % 2 === 0 ? 'rgba16float' : 'rg11b10ufloat',
      width: 640,
      height: 360,
      usage: 0x15,
      texture: { label: `hdr_${i}` },
    });
  }
  // Tier 2: depth 305 float twin + 2 r32uint visbuffers (previously cut off at slot 32)
  const depthTwinTex = { label: 'depth_305_r32f_twin', format: 'r32float', usage: 0x15 };
  candidates.push(
    {
      id: 305,
      format: 'depth32float',
      width: 1280,
      height: 720,
      usage: 0x15,
      texture: { label: 'depth_305' },
      floatTwinTexture: depthTwinTex,
    },
    { id: 15268, format: 'r32uint', width: 1280, height: 720, usage: 0x15, texture: { label: 'vis_15268' } },
    { id: 15452, format: 'r32uint', width: 1280, height: 720, usage: 0x15, texture: { label: 'vis_15452' } }
  );
  // Tier 3: 7 G-buffer 1280x720 textures (previously cut off at slot 32)
  for (let i = 0; i < 7; i++) {
    candidates.push({
      id: 15280 + i,
      format: 'rgba8unorm',
      width: 1280,
      height: 720,
      usage: 0x15,
      texture: { label: `gbuf_${15280 + i}` },
    });
  }
  // Extra Tier 4 textures so total candidates > 64 (verifies default cap of 64 still bounds selection)
  for (let i = 0; i < 30; i++) {
    candidates.push({
      id: 9000 + i,
      format: 'rgba8unorm',
      width: 64,
      height: 64,
      usage: 0x05,
      texture: { label: `misc_${i}` },
    });
  }

  // Omitting maxCount defaults to DEFAULT_CONFIG.maxTexturesPerCapture (64).
  const selected = probeMod.selectProbeTextures(candidates);
  assert.equal(selected.length, 64);
  const selectedIds = new Set(selected.map((t) => t.id));
  assert.equal(selectedIds.has('swapchain'), true);
  assert.equal(selectedIds.has(305), true, 'Tier 2 depth 305 must be selected');
  assert.equal(selectedIds.has(15268), true, 'Tier 2 visbuffer 15268 must be selected');
  assert.equal(selectedIds.has(15452), true, 'Tier 2 visbuffer 15452 must be selected');
  for (let i = 0; i < 7; i++) {
    assert.equal(selectedIds.has(15280 + i), true, `Tier 3 G-buffer ${15280 + i} must be selected`);
  }

  // Verify captureFrameTextures with default config captures Tier 0 + Tier 1 + Tier 2 + Tier 3 together.
  const mockDevice = {
    pushErrorScope() {},
    popErrorScope() { return Promise.resolve(null); },
    createBuffer(desc) {
      return {
        desc,
        mapAsync() { return Promise.resolve(); },
        getMappedRange(_off, size) { return new ArrayBuffer(size || desc.size); },
        unmap() {},
        destroy() {},
      };
    },
    createCommandEncoder() {
      return {
        copyTextureToBuffer() {},
        finish() { return {}; },
      };
    },
    queue: { submit() {} },
  };
  const probe = probeMod.createFrameVisualProbe({ enabled: true, logFn() {} });
  assert.equal(probe.config.maxTexturesPerCapture, 64);
  assert.equal(probe.config.maxReadbackBytes, 200 * 1024 * 1024);

  const results = await probe.captureFrameTextures(mockDevice, candidates);
  assert.equal(results.length, 64);
  const capturedById = new Map(results.map((r) => [r.id, r]));
  assert.equal(capturedById.get('swapchain').tier, 0);
  assert.equal(capturedById.get(200).tier, 1);
  assert.equal(capturedById.get(305).tier, 2);
  assert.equal(capturedById.get(305).readVia, 'r32float-twin');
  assert.equal(capturedById.get(15268).tier, 2);
  assert.equal(capturedById.get(15452).tier, 2);
  for (let i = 0; i < 7; i++) {
    assert.equal(capturedById.get(15280 + i).tier, 3, `Tier 3 G-buffer ${15280 + i} must be captured`);
  }
});

test('per-tier quotas prevent Tier 0 + Tier 1 saturation (Iter 61: 10 T0 + 54 T1 + 8 T2 + 8 T3) from starving Tier 2 depth/visbuffer and Tier 3 G-buffer', async () => {
  const candidates = [];
  // Tier 0: 1 swapchain + 9 auto-exposure (1x1..4x4) = 10 textures
  candidates.push({
    id: 'swapchain',
    format: 'bgra8unorm',
    width: 1280,
    height: 720,
    isSwapchain: true,
    usage: 0x11,
    texture: { label: 'swapchain' },
  });
  for (let i = 0; i < 9; i++) {
    candidates.push({
      id: 7300 + i,
      format: i % 2 === 0 ? 'r32float' : 'rgba16float',
      width: (i % 4) + 1,
      height: (i % 4) + 1,
      usage: 0x05,
      texture: { label: `exposure_${i}` },
    });
  }

  // Tier 1: 54 HDR/LUT/bloom textures — mix of 256x256, 512x512, 1024x1024 aux textures PLUS full-res 1280x720 (298, 15723, 15729) & 1920x1080
  // Push smaller/aux textures first to prove sorting still ranks 1920x1080 and 1280x720 ahead of 1024x1024/512x512/256x256.
  for (let i = 0; i < 20; i++) {
    candidates.push({
      id: 4000 + i,
      format: 'rgba16float',
      width: 256,
      height: 256,
      usage: 0x15,
      texture: { label: `lut_256_${i}` },
    });
  }
  for (let i = 0; i < 20; i++) {
    candidates.push({
      id: 4100 + i,
      format: 'rg11b10ufloat',
      width: 512,
      height: 512,
      usage: 0x15,
      texture: { label: `bloom_512_${i}` },
    });
  }
  for (let i = 0; i < 10; i++) {
    candidates.push({
      id: 4200 + i,
      format: 'rgba16float',
      width: 1024,
      height: 1024,
      usage: 0x15,
      texture: { label: `env_1024_${i}` },
    });
  }
  candidates.push(
    { id: 298, format: 'rgba16float', width: 1280, height: 720, usage: 0x15, texture: { label: 'hdr_298' } },
    { id: 15723, format: 'rg11b10ufloat', width: 1280, height: 720, usage: 0x15, texture: { label: 'hdr_15723' } },
    { id: 15729, format: 'rgb10a2unorm', width: 1280, height: 720, usage: 0x15, texture: { label: 'taa_15729' } },
    { id: 15730, format: 'rgba16float', width: 1920, height: 1080, usage: 0x15, texture: { label: 'hdr_1080p' } }
  );

  // Tier 2: Depth 305 (with r32float twin) + 7 visbuffers (r32uint / rg32uint) = 8 textures
  const depthTwin305 = { label: 'depth_305_r32f_twin', format: 'r32float', usage: 0x15 };
  candidates.push({
    id: 305,
    format: 'depth32float',
    width: 1280,
    height: 720,
    usage: 0x15,
    texture: { label: 'depth_305' },
    floatTwinTexture: depthTwin305,
  });
  for (let i = 0; i < 7; i++) {
    candidates.push({
      id: 15268 + i,
      format: i % 2 === 0 ? 'r32uint' : 'rg32uint',
      width: 1280,
      height: 720,
      usage: 0x15,
      texture: { label: `vis_${15268 + i}` },
    });
  }

  // Tier 3: 8 full-res 1280x720 rgba8unorm G-buffer targets (15280..15287)
  for (let i = 0; i < 8; i++) {
    candidates.push({
      id: 15280 + i,
      format: 'rgba8unorm',
      width: 1280,
      height: 720,
      usage: 0x15,
      texture: { label: `gbuf_${15280 + i}` },
    });
  }

  // 1. selectProbeTextures with maxCount = 64
  const selected = probeMod.selectProbeTextures(candidates, 64);
  assert.equal(selected.length, 64);

  const countByTier = [0, 0, 0, 0, 0];
  for (const t of selected) countByTier[t.tier]++;
  assert.equal(countByTier[0], 10, 'all 10 Tier 0 textures must be included');
  assert.equal(countByTier[2], 8, 'all 8 Tier 2 depth/visbuffer textures must be included');
  assert.equal(countByTier[3], 8, 'all 8 Tier 3 G-buffer textures must be included');
  assert.equal(countByTier[1], 38, 'Tier 1 gets 24 guaranteed + 14 unused spillover slots');

  const selectedIds = new Set(selected.map((t) => t.id));
  assert.equal(selectedIds.has('swapchain'), true);
  assert.equal(selectedIds.has(298), true, '1280x720 HDR 298 must be included');
  assert.equal(selectedIds.has(15723), true, '1280x720 HDR 15723 must be included');
  assert.equal(selectedIds.has(15729), true, '1280x720 TAA 15729 must be included');
  assert.equal(selectedIds.has(15730), true, '1920x1080 HDR 15730 must be included');
  assert.equal(selectedIds.has(305), true, 'Tier 2 depth 305 twin must be included');
  for (let i = 0; i < 7; i++) {
    assert.equal(selectedIds.has(15268 + i), true, `Tier 2 visbuffer ${15268 + i} must be included`);
  }
  for (let i = 0; i < 8; i++) {
    assert.equal(selectedIds.has(15280 + i), true, `Tier 3 G-buffer ${15280 + i} must be included`);
  }

  // Within Tier 1, 1920x1080 and 1280x720 render targets MUST rank ahead of 1024x1024, 512x512, and 256x256 aux/LUTs.
  const tier1Selected = selected.filter((t) => t.tier === 1);
  assert.deepEqual(
    tier1Selected.slice(0, 4).map((t) => t.id),
    [15730, 298, 15723, 15729],
    'full-res 1920x1080 and 1280x720 HDR targets must be first within Tier 1'
  );

  // 2. captureFrameTextures with Iter 61 candidates PLUS 15 raw uncopyable depth32float textures (no twin)
  //    must STILL capture Tier 0, Tier 1 (298/15723/15729), Tier 2 (depth 305 twin + visbuffers), AND Tier 3 (G-buffers).
  const captureCandidates = candidates.slice();
  for (let i = 0; i < 15; i++) {
    captureCandidates.push({
      id: 6000 + i,
      format: 'depth32float',
      width: 1920,
      height: 1080,
      usage: 0x15,
      texture: { label: `raw_uncopyable_depth_${i}` },
    });
  }
  const mockDevice = {
    pushErrorScope() {},
    popErrorScope() { return Promise.resolve(null); },
    createBuffer(desc) {
      return {
        desc,
        mapAsync() { return Promise.resolve(); },
        getMappedRange(_off, size) { return new ArrayBuffer(size || desc.size); },
        unmap() {},
        destroy() {},
      };
    },
    createCommandEncoder() {
      return {
        copyTextureToBuffer() {},
        finish() { return {}; },
      };
    },
    queue: { submit() {} },
  };
  const captured = await probeMod.captureFrameTextures(mockDevice, captureCandidates, {
    maxTexturesPerCapture: 64,
    maxReadbackBytes: 200 * 1024 * 1024,
    logFn() {},
  });
  const capturedById = new Map(captured.map((r) => [r.id, r]));
  assert.equal(capturedById.get('swapchain').tier, 0);
  assert.equal(capturedById.get(298).tier, 1);
  assert.equal(capturedById.get(15723).tier, 1);
  assert.equal(capturedById.get(15729).tier, 1);
  assert.equal(capturedById.get(305).tier, 2);
  assert.equal(capturedById.get(305).readVia, 'r32float-twin');
  for (let i = 0; i < 7; i++) {
    assert.equal(capturedById.get(15268 + i).tier, 2, `Tier 2 visbuffer ${15268 + i} must be captured`);
  }
  for (let i = 0; i < 8; i++) {
    assert.equal(capturedById.get(15280 + i).tier, 3, `Tier 3 G-buffer ${15280 + i} must be captured`);
  }

  // 3. Full saturation across all tiers: exact guaranteed quotas [12, 24, 12, 16, 0] at cap=64,
  //    scaled quotas [3, 6, 3, 4, 0] at cap=16, and strict Tier 0->4 priority for cap < 16.
  const saturated = [];
  for (let i = 0; i < 20; i++) saturated.push({ id: 100 + i, format: 'r32float', width: 1, height: 1 });
  for (let i = 0; i < 40; i++) saturated.push({ id: 200 + i, format: 'rgba16float', width: 1280, height: 720 });
  for (let i = 0; i < 20; i++) saturated.push({ id: 300 + i, format: 'r32uint', width: 1280, height: 720 });
  for (let i = 0; i < 20; i++) saturated.push({ id: 400 + i, format: 'rgba8unorm', width: 1280, height: 720 });
  for (let i = 0; i < 20; i++) saturated.push({ id: 500 + i, format: 'rgba8unorm', width: 64, height: 64 });

  const sat64 = probeMod.selectProbeTextures(saturated, 64);
  const sat64Counts = [0, 0, 0, 0, 0];
  for (const t of sat64) sat64Counts[t.tier]++;
  assert.deepEqual(sat64Counts, [12, 24, 12, 16, 0]);

  const sat16 = probeMod.selectProbeTextures(saturated, 16);
  const sat16Counts = [0, 0, 0, 0, 0];
  for (const t of sat16) sat16Counts[t.tier]++;
  assert.deepEqual(sat16Counts, [3, 6, 3, 4, 0]);

  const sat15 = probeMod.selectProbeTextures(saturated, 15);
  assert.equal(sat15.length, 15);
  assert.equal(sat15.every((t) => t.tier === 0), true, 'maxCount < 16 must remain strictly priority-ordered Tier 0->4');
});
