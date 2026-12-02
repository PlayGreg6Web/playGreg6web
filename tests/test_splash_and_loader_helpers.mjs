import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const WORKERS_DIR = path.join(REPO_ROOT, 'web', 'workers');
const require = createRequire(import.meta.url);

const splashBridgeMod = require(path.join(WORKERS_DIR, 'splash_frame_bridge.js'));
const envHelpersMod = require(path.join(WORKERS_DIR, 'loader_env_helpers.js'));
const assetManifestMod = require(path.join(WORKERS_DIR, 'loader_asset_manifest.js'));
const wasmImportsMod = require(path.join(WORKERS_DIR, 'loader_wasm_imports.js'));

const {
  SplashFrameBridge,
  hasVisibleNonBlackPixels,
  PIXEL_FORMAT,
  DEFAULT_SWAPCHAIN_PROBE_TIMEOUT_MS,
} = splashBridgeMod;

function makeColorFrame(width, height, r, g, b, a = 255, bgra = false) {
  const buf = new Uint8Array(width * height * 4);
  const c0 = bgra ? b : r;
  const c2 = bgra ? r : b;
  for (let i = 0; i < buf.length; i += 4) {
    buf[i] = c0;
    buf[i + 1] = g;
    buf[i + 2] = c2;
    buf[i + 3] = a;
  }
  return buf;
}

function makeMockDevice() {
  const createdTextures = [];
  return {
    createdTextures,
    queue: {
      submit() {},
      writeTexture() {},
      writeBuffer() {},
      copyExternalImageToTexture() {},
    },
    createTexture(desc) {
      const tex = {
        label: desc && desc.label,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
        createView() {
          return { kind: 'GPUTextureView' };
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createCommandEncoder() {
      return {
        finish() {
          return { kind: 'GPUCommandBuffer' };
        },
      };
    },
  };
}

function makeMockPresenter() {
  return {
    uploadRgbaFrame() {
      return { format: 'rgba8' };
    },
    uploadBgraFrame() {
      return { format: 'bgra8' };
    },
    uploadNv12Frame() {
      return { format: 'nv12' };
    },
    uploadYuv420Frame() {
      return { format: 'yuv420p' };
    },
    presentFrame() {
      return {
        presented: true,
        viewport: { x: 0, y: 0, width: 1280, height: 720 },
      };
    },
  };
}

function makeMinimalWasmBytes(padBytes = 0) {
  const base = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
  if (padBytes <= 0) {
    return new Uint8Array(base);
  }
  // Valid custom section "p" + padBytes zeros.
  const name = [0x01, 0x70];
  const bodyLen = name.length + padBytes;
  const leb = [];
  let n = bodyLen;
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    leb.push(b);
  } while (n !== 0);
  const out = new Uint8Array(base.length + 1 + leb.length + bodyLen);
  out.set(base, 0);
  let off = base.length;
  out[off++] = 0x00;
  out.set(leb, off);
  off += leb.length;
  out.set(name, off);
  return out;
}

// ---------------------------------------------------------------------------
// 1. SplashFrameBridge: #252730 dark-gray reveal + holdUntilVisible + non-blocking reveal
// ---------------------------------------------------------------------------

test('SplashFrameBridge: holdUntilVisible reveals immediately on #252730 dark-gray loading screen (RGBA8 + BGRA8) and cancels in-flight swapchain probe', async () => {
  assert.equal(DEFAULT_SWAPCHAIN_PROBE_TIMEOUT_MS, 5000);
  const device = makeMockDevice();
  const visibleEvents = [];

  const bridge = new SplashFrameBridge({
    presenter: makeMockPresenter(),
    holdUntilVisible: true,
    swapchainProbeTimeoutMs: 0,
    onFirstVisibleFrame(info) {
      visibleEvents.push(info);
    },
  });

  assert.equal(bridge.holdUntilVisible, true);
  assert.equal(bridge.requireNonBlackPixels, true);
  assert.equal(bridge.swapchainProbeInFlight, false);

  // Start an async swapchain probe that stays pending (simulating a slow/stalled mapAsync).
  let resolveSlowMap;
  let slowUnmapCalls = 0;
  const stalledBuf = {
    destroyed: false,
    mapAsync() {
      return new Promise((resolve) => {
        resolveSlowMap = resolve;
      });
    },
    getMappedRange() {
      return makeColorFrame(16, 16, 0, 0, 0, 255).buffer;
    },
    unmap() {
      slowUnmapCalls += 1;
    },
  };
  const stalledProbePromise = bridge.probeSwapchainBuffer(stalledBuf, {
    width: 16,
    height: 16,
    format: 'bgra8unorm',
  });
  assert.equal(bridge.swapchainProbeInFlight, true);
  assert.equal(bridge.getStats().swapchainProbeInFlight, true);

  // While swapchainProbeInFlight === true, a dim dark-gray loading frame (#252730 + spinner) renders!
  const darkGrayBgra = makeColorFrame(64, 64, 0x25, 0x27, 0x30, 0xff, true);
  // Add a bright spinner pixel block in the bottom-right corner.
  for (let y = 52; y < 58; y += 1) {
    for (let x = 52; x < 58; x += 1) {
      const off = (y * 64 + x) * 4;
      darkGrayBgra[off] = 220;
      darkGrayBgra[off + 1] = 220;
      darkGrayBgra[off + 2] = 220;
      darkGrayBgra[off + 3] = 255;
    }
  }

  bridge.pushRawFrame({
    width: 64,
    height: 64,
    format: 'bgra8unorm',
    planes: { bgra: darkGrayBgra },
    timestampMs: 0,
  });
  const r0 = bridge.renderFrame(device, { kind: 'GPUTextureView' }, 1280, 720, 0);
  assert.equal(r0.presented, true);
  assert.equal(r0.firstVisibleFrame, true);
  assert.equal(r0.firstVisibleFrameEmitted, true);
  assert.equal(r0.swapchainProbeInFlight, false, 'visible frame must cancel stale in-flight probe immediately');
  assert.equal(bridge.swapchainProbeInFlight, false);
  assert.equal(visibleEvents.length, 1);
  assert.ok(r0.lastSampledMaxLuma >= 39, `expected #252730/spinner luma >= 39, got ${r0.lastSampledMaxLuma}`);

  // Late resolution of the cancelled probe must not crash, re-emit, or re-lock swapchainProbeInFlight.
  resolveSlowMap();
  const stalledRes = await stalledProbePromise;
  assert.equal(stalledRes.cancelled, true);
  assert.equal(bridge.swapchainProbeInFlight, false);
  assert.equal(visibleEvents.length, 1);
  assert.ok(slowUnmapCalls >= 1);

  // Also verify notifyGuestFirstPresent accepts BGRA8 #252730 frame descriptor + wgpu_present_surface probe shapes.
  bridge.reset();
  const pureDarkGrayBgra = makeColorFrame(32, 32, 0x25, 0x27, 0x30, 0xff, true);
  const handoff = bridge.notifyGuestFirstPresent({
    frame: {
      width: 32,
      height: 32,
      format: 'bgra8unorm',
      planes: { bgra: pureDarkGrayBgra },
    },
  });
  assert.equal(handoff.firstVisibleFrame, true);
  assert.equal(handoff.firstVisibleFrameEmitted, true);
  assert.equal(handoff.lastSampledMaxLuma, 39);
  assert.equal(handoff.swapchainProbeInFlight, false);
  assert.equal(visibleEvents.length, 2);

  // Also verify planes.yPlane + hasVisibleNonBlackPixels / maxLuma probe outputs.
  bridge.reset();
  const yPlaneVisible = new Uint8Array(16 * 16).fill(48);
  const yHandoff = bridge.notifyGuestFirstPresent({
    frame: {
      width: 16,
      height: 16,
      format: PIXEL_FORMAT.NV12,
      planes: { yPlane: yPlaneVisible },
      colorRange: 'limited',
    },
  });
  assert.equal(yHandoff.firstVisibleFrame, true);
  assert.ok(yHandoff.lastSampledMaxLuma >= 30);

  bridge.reset();
  const summaryHandoff = bridge.notifyGuestFirstPresent({
    pixelProbe: () => ({ hasVisibleNonBlackPixels: true, maxLuma: 39 }),
  });
  assert.equal(summaryHandoff.firstVisibleFrame, true);
  assert.equal(summaryHandoff.lastSampledMaxLuma, 39);

  bridge.destroy();
});

// ---------------------------------------------------------------------------
// 2. SplashFrameBridge: swapchainProbeInFlight recovery on rejection, throw, timeout, & device reset
// ---------------------------------------------------------------------------

test('SplashFrameBridge: swapchainProbeInFlight never deadlocks on mapAsync throw, rejection, getMappedRange error, timeout, or device reset', async () => {
  const visibleEvents = [];
  const timers = new Map();
  let nextTimerId = 1;
  const bridge = new SplashFrameBridge({
    presenter: makeMockPresenter(),
    holdUntilVisible: true,
    swapchainProbeTimeoutMs: 500,
    setTimeoutFn(fn) {
      const id = nextTimerId++;
      timers.set(id, fn);
      return id;
    },
    clearTimeoutFn(id) {
      timers.delete(id);
    },
    onFirstVisibleFrame(info) {
      visibleEvents.push(info);
    },
  });

  // 2a. Synchronous throw in mapAsync resets swapchainProbeInFlight cleanly.
  const syncThrowBuf = {
    destroyed: false,
    mapAsync() {
      throw new Error('GPUBuffer already mapped');
    },
    getMappedRange() {
      return new ArrayBuffer(64);
    },
    unmap() {},
  };
  const rThrow = await bridge.probeSwapchainBuffer(syncThrowBuf, { width: 4, height: 4 });
  assert.equal(rThrow.ok, false);
  assert.equal(rThrow.reason, 'map-async-throw');
  assert.equal(bridge.swapchainProbeInFlight, false);
  assert.equal(bridge.swapchainProbeErrorCount, 1);

  // 2b. Async rejection in mapAsync resets swapchainProbeInFlight cleanly.
  const rejectBuf = {
    destroyed: false,
    mapAsync() {
      return Promise.reject(new Error('Device lost during mapAsync'));
    },
    getMappedRange() {
      return new ArrayBuffer(64);
    },
    unmap() {},
  };
  const rRej = await bridge.probeSwapchainBuffer(rejectBuf, { width: 4, height: 4 });
  assert.equal(rRej.ok, false);
  assert.equal(rRej.reason, 'map-async-rejected');
  assert.equal(bridge.swapchainProbeInFlight, false);
  assert.equal(bridge.swapchainProbeErrorCount, 2);

  // 2c. getMappedRange throw unmaps buffer and resets swapchainProbeInFlight.
  let unmappedOnErr = 0;
  const rangeErrBuf = {
    destroyed: false,
    mapAsync() {
      return Promise.resolve();
    },
    getMappedRange() {
      throw new Error('Invalid mapped range');
    },
    unmap() {
      unmappedOnErr += 1;
    },
  };
  const rRangeErr = await bridge.probeSwapchainBuffer(rangeErrBuf, { width: 4, height: 4 });
  assert.equal(rRangeErr.ok, false);
  assert.equal(rRangeErr.reason, 'mapped-range-error');
  assert.equal(unmappedOnErr, 1);
  assert.equal(bridge.swapchainProbeInFlight, false);
  assert.equal(bridge.swapchainProbeErrorCount, 3);

  // 2d. Hanging mapAsync hits timeout watchdog, clears swapchainProbeInFlight, and ignores late resolve.
  let resolveHanging;
  let hangingUnmaps = 0;
  const hangingBuf = {
    destroyed: false,
    mapAsync() {
      return new Promise((resolve) => {
        resolveHanging = resolve;
      });
    },
    getMappedRange() {
      return makeColorFrame(4, 4, 200, 200, 200, 255).buffer;
    },
    unmap() {
      hangingUnmaps += 1;
    },
  };
  const pTimeout = bridge.probeSwapchainBuffer(hangingBuf, { width: 4, height: 4 });
  assert.equal(bridge.swapchainProbeInFlight, true);
  assert.equal(timers.size, 1);
  // Fire the watchdog timer deterministically.
  const [[timerId, timerFn]] = Array.from(timers.entries());
  timers.delete(timerId);
  timerFn();
  const rTimeout = await pTimeout;
  assert.equal(rTimeout.ok, false);
  assert.equal(rTimeout.timedOut, true);
  assert.equal(bridge.swapchainProbeInFlight, false);
  assert.equal(bridge.swapchainProbeTimeoutCount, 1);
  assert.equal(visibleEvents.length, 0);
  resolveHanging();
  await Promise.resolve();
  assert.ok(hangingUnmaps >= 1);
  assert.equal(visibleEvents.length, 0, 'late resolve after timeout must be ignored');

  // 2e. Device reset while probe is in-flight clears swapchainProbeInFlight and ignores late rejection.
  let rejectAfterReset;
  let resetUnmaps = 0;
  const resetBuf = {
    destroyed: false,
    mapAsync() {
      return new Promise((_, reject) => {
        rejectAfterReset = reject;
      });
    },
    getMappedRange() {
      return new ArrayBuffer(64);
    },
    unmap() {
      resetUnmaps += 1;
    },
  };
  const pReset = bridge.probeSwapchainBuffer(resetBuf, { width: 4, height: 4 });
  assert.equal(bridge.swapchainProbeInFlight, true);
  const resetInfo = bridge.notifyDeviceReset();
  assert.equal(resetInfo.cancelledProbe, true);
  assert.equal(resetInfo.swapchainProbeInFlight, false);
  assert.equal(bridge.swapchainProbeInFlight, false);
  assert.equal(timers.size, 0, 'device reset must clear pending watchdog timer');
  assert.equal(resetUnmaps, 1);
  rejectAfterReset(new Error('late device-lost rejection'));
  await pReset;
  assert.equal(bridge.swapchainProbeInFlight, false);

  // 2f. Recovery: next probe with dark-gray #252730 loading screen succeeds and emits first-visible-frame!
  const darkGrayBuf = {
    destroyed: false,
    unmapCalls: 0,
    mapAsync() {
      return Promise.resolve();
    },
    getMappedRange() {
      return makeColorFrame(16, 16, 0x25, 0x27, 0x30, 0xff, true).buffer;
    },
    unmap() {
      this.unmapCalls += 1;
    },
  };
  const rRecovered = await bridge.probeSwapchainBuffer(darkGrayBuf, {
    width: 16,
    height: 16,
    format: 'bgra8unorm',
    completeGuestHandoff: true,
  });
  assert.equal(rRecovered.ok, true);
  assert.equal(rRecovered.visible, true);
  assert.equal(rRecovered.maxLuma, 39);
  assert.equal(rRecovered.firstVisibleFrameEmitted, true);
  assert.equal(rRecovered.swapchainProbeInFlight, false);
  assert.equal(darkGrayBuf.unmapCalls, 1);
  assert.equal(bridge.guestFirstPresent, true);
  assert.equal(bridge.splashSuppressed, true);
  assert.equal(visibleEvents.length, 1);

  bridge.destroy();
});

test('SplashFrameBridge: async pixelProbe returning a rejected or resolved Promise handles errors safely without sticking swapchainProbeInFlight', async () => {
  const visibleEvents = [];
  const bridge = new SplashFrameBridge({
    presenter: makeMockPresenter(),
    holdUntilVisible: true,
    swapchainProbeTimeoutMs: 0,
    onFirstVisibleFrame(info) {
      visibleEvents.push(info);
    },
  });

  // Rejected async probe must not cause unhandledRejection or stick swapchainProbeInFlight.
  const r0 = bridge.notifyGuestFirstPresent({
    pixelProbe: () => Promise.reject(new Error('transient probe failure')),
    width: 8,
    height: 8,
  });
  assert.equal(r0.suppressedBlackFrame, true);
  assert.equal(bridge.swapchainProbeInFlight, true);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(bridge.swapchainProbeInFlight, false);
  assert.equal(bridge.swapchainProbeErrorCount, 1);
  assert.equal(visibleEvents.length, 0);

  // Subsequent resolved async probe with #252730 pixels reveals cleanly.
  const darkGray = makeColorFrame(8, 8, 0x25, 0x27, 0x30, 0xff);
  bridge.notifyGuestFirstPresent({
    pixelProbe: () => Promise.resolve({ data: darkGray, width: 8, height: 8 }),
    width: 8,
    height: 8,
  });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(bridge.swapchainProbeInFlight, false);
  assert.equal(bridge.firstVisibleFrameSent, true);
  assert.equal(bridge.guestFirstPresent, true);
  assert.equal(visibleEvents.length, 1);

  bridge.destroy();
});

// ---------------------------------------------------------------------------
// 3. loader_asset_manifest: cross-realm compileStreaming & sequential precompileSideModules
// ---------------------------------------------------------------------------

test('loader_asset_manifest: compileWasmModuleStreaming streams cross-realm Response without arrayBuffer() and precompileSideModules defaults to sequential (concurrency=1)', async () => {
  const partBytes = {
    'guest_part_0.wasm': makeMinimalWasmBytes(16),
    'guest_part_1.wasm': makeMinimalWasmBytes(8),
    'guest_part_2.wasm': makeMinimalWasmBytes(4),
  };

  let arrayBufferCalls = 0;
  let activeCompiles = 0;
  let peakActiveCompiles = 0;
  const compileOrder = [];

  const mockWasmApi = {
    Module: WebAssembly.Module,
    compile: WebAssembly.compile.bind(WebAssembly),
    async compileStreaming(respPromise) {
      activeCompiles += 1;
      if (activeCompiles > peakActiveCompiles) {
        peakActiveCompiles = activeCompiles;
      }
      try {
        const resp = await respPromise;
        const base = resp.url.split('/').pop();
        compileOrder.push(base);
        // Yield a macrotask so concurrent launches would overlap if not serialized.
        await new Promise((resolve) => setTimeout(resolve, 10));
        return await WebAssembly.compile(partBytes[base]);
      } finally {
        activeCompiles -= 1;
      }
    },
  };

  // Simulate a cross-realm Response where `resp instanceof Response === false`
  // but `Object.prototype.toString.call(resp) === '[object Response]'`.
  const makeCrossRealmResponse = (url) => ({
    [Symbol.toStringTag]: 'Response',
    ok: true,
    status: 200,
    url,
    bodyUsed: false,
    headers: {
      get(name) {
        const lower = String(name).toLowerCase();
        if (lower === 'content-type') return 'application/wasm; charset=utf-8';
        if (lower === 'content-length') return String(808 * 1024 * 1024);
        return null;
      },
    },
    async arrayBuffer() {
      arrayBufferCalls += 1;
      throw new Error('arrayBuffer() must NEVER be called for cross-realm streaming Response');
    },
  });

  const cache = assetManifestMod.createSharedWasmModuleCache({
    wasmApi: mockWasmApi,
    fetchFn: async (url) => makeCrossRealmResponse(url),
  });

  const compiled = await cache.precompileSideModules(
    ['guest_part_0.wasm', 'guest_part_1.wasm', 'guest_part_2.wasm'],
    { resolveUrl: (u) => `http://127.0.0.1:8080/dist/${u}` },
  );

  assert.equal(compiled.length, 3);
  assert.equal(arrayBufferCalls, 0);
  assert.equal(peakActiveCompiles, 1, 'default precompileSideModules must serialize 808 MiB compiles');
  assert.deepEqual(compileOrder, ['guest_part_0.wasm', 'guest_part_1.wasm', 'guest_part_2.wasm']);
  assert.deepEqual(cache.getSharedModuleNames(), [
    'guest_part_0.wasm',
    'guest_part_1.wasm',
    'guest_part_2.wasm',
  ]);
});

// ---------------------------------------------------------------------------
// 4. loader_wasm_imports: hot-path host imports, WeakMap Module.imports cache, stub Response WeakMap
// ---------------------------------------------------------------------------

test('loader_wasm_imports: createHostImports hot paths handle SAB UTF-8, Memory.grow, warm cmd pool without splice, and zero-DataView packet inspection', () => {
  const mem = new WebAssembly.Memory({ initial: 2, maximum: 8, shared: true });
  let u8 = new Uint8Array(mem.buffer);
  const encoder = new TextEncoder();

  const logs = [];
  const opens = [];
  const stats = [];
  const reads = [];
  const submits = [];
  const pool = wasmImportsMod.createWarmCmdBufferPool({
    minBytes: 64,
    maxBytes: 4096,
    maxBuffers: 2,
    maxSlackBytes: 128,
  });

  const host = wasmImportsMod.createHostImports({
    memory: mem,
    cmdBufferPool: pool,
    log: (msg) => logs.push(msg),
    wgpuSubmit: (view, meta) => {
      submits.push({
        byteLength: view.byteLength,
        firstByte: view[0],
        recycled: Boolean(meta && meta.recycleBuffer),
        bufRef: meta ? meta.cmdBuffer : view.buffer,
      });
    },
    httpfsClient: {
      open(relPath) {
        opens.push(relPath);
        return 7;
      },
      read(handle, offset, dstView, len) {
        reads.push({ handle, offset, byteOffset: dstView.byteOffset, len });
        dstView.fill(0x5a);
        return BigInt(len);
      },
      stat(relPath) {
        stats.push(relPath);
        return 123456n;
      },
      close() {},
    },
  });

  // Short ASCII log + multi-byte UTF-8 log + long >4 KiB UTF-8 log on SharedArrayBuffer.
  const writeStr = (offset, str) => {
    const encoded = encoder.encode(str);
    u8.set(encoded, offset);
    return encoded.byteLength;
  };
  const shortLen = writeStr(16, '[boot] TLS_INIT ok');
  host.env.host_log(16n, BigInt(shortLen));
  const utf8Str = 'caf\u00e9 \u2603 \u{1F697}';
  const utf8Len = writeStr(256, utf8Str);
  host.env.host_log(256n, BigInt(utf8Len));
  const longStr = 'A'.repeat(5000) + '\u00e9';
  const longLen = writeStr(1024, longStr);
  host.env.host_log(1024n, BigInt(longLen));

  assert.deepEqual(logs, ['[boot] TLS_INIT ok', utf8Str, longStr]);

  // HTTPFS open / stat / read on SAB.
  const pathLen = writeStr(8192, 'game/x64a.rpf');
  assert.equal(host.env.host_httpfs_open(8192n, BigInt(pathLen)), 7);
  assert.equal(host.env.host_httpfs_stat(8192n, BigInt(pathLen)), 123456n);
  assert.equal(host.env.host_httpfs_read(7, 4096n, 16384n, 128n), 128n);
  assert.equal(u8[16384], 0x5a);
  assert.equal(u8[16384 + 127], 0x5a);
  assert.deepEqual(opens, ['game/x64a.rpf']);
  assert.deepEqual(stats, ['game/x64a.rpf']);
  assert.equal(reads[0].byteOffset, 16384);

  // Grow shared memory and verify cached buffer/view auto-refreshes cleanly.
  mem.grow(2);
  u8 = new Uint8Array(mem.buffer);
  const grownOffset = 150000;
  const grownLen = writeStr(grownOffset, 'post-grow-log');
  host.env.host_log(BigInt(grownOffset), BigInt(grownLen));
  assert.equal(logs[3], 'post-grow-log');

  // Warm command buffer pool reuse + zero-DataView packet inspection with scratch `out`.
  const warmBuf = new ArrayBuffer(256);
  assert.equal(pool.recycle(warmBuf), true);
  const pkt = new Uint8Array(wasmImportsMod.encodeTestFramePacket(0.1, 0.2, 0.3, 1.0));
  const batch = new Uint8Array(128);
  batch.set(pkt, 0);
  // Pad remainder with a valid NOP packet (opcode 0, flags 0, payload 128 - 40 - 8 = 80).
  batch[40] = 0;
  batch[41] = 0;
  batch[44] = 80;
  u8.set(batch, 32768);

  host.env.host_wgpu_submit(32768n, 128n);
  assert.equal(submits.length, 1);
  assert.equal(submits[0].recycled, true);
  assert.equal(submits[0].bufRef, warmBuf, 'warm pool must return exact recycled buffer');
  assert.equal(pool.size, 0);

  const bpOut = { packetCount: 0, hasPresent: false, isPurePresent: false, truncated: false };
  const bpRes = wasmImportsMod.inspectGpuPacketBatchForBackpressure(batch, 128, bpOut);
  assert.equal(bpRes, bpOut, 'inspectGpuPacketBatchForBackpressure must reuse provided out scratch');
  assert.equal(bpOut.hasPresent, true);
  assert.equal(bpOut.isPurePresent, true);
  assert.equal(bpOut.packetCount, 4);
  assert.equal(bpOut.truncated, false);
});

test('loader_wasm_imports: inspectRequiredHostAbiImports caches WebAssembly.Module.imports per module and stub Response WeakMap intercepts URL-less compileStreaming', async () => {
  // 1. WeakMap cache on inspectRequiredHostAbiImports avoids scanning Module.imports on every pthread.
  let importsScanCalls = 0;
  class FakeWasmModule {}
  FakeWasmModule.imports = () => {
    importsScanCalls += 1;
    return [
      { module: 'env', name: 'host_log', kind: 'function' },
      { module: 'env', name: 'host_wgpu_submit', kind: 'function' },
      { module: 'env', name: 'unrelated_fn', kind: 'function' },
    ];
  };
  const fakeMod = new FakeWasmModule();
  for (let i = 0; i < 48; i += 1) {
    const needed = wasmImportsMod.inspectRequiredHostAbiImports(fakeMod, {
      Module: FakeWasmModule,
    });
    assert.equal(needed.size, 2);
    assert.equal(needed.has('host_log'), true);
    assert.equal(needed.has('host_wgpu_submit'), true);
  }
  assert.equal(importsScanCalls, 1, 'Module.imports must only be scanned ONCE across 48 pthreads');

  // 2. Stub Response WeakMap ensures compileStreaming & instantiateStreaming hit cache even if resp.url is empty!
  const compiledGuest0 = await WebAssembly.compile(makeMinimalWasmBytes(12));
  let originalCompileStreamingCalls = 0;
  let originalInstantiateStreamingCalls = 0;

  // Custom Response constructor that refuses to expose a writable/configurable `url` property.
  class StrictUrlResponse {
    constructor(body, init) {
      this._body = body;
      this.status = (init && init.status) || 200;
      this.ok = true;
      this.bodyUsed = false;
      Object.defineProperty(this, 'url', { value: '', configurable: false, writable: false });
    }
  }

  const mockScope = {
    Response: StrictUrlResponse,
    fetch: async () => {
      throw new Error('network fetch must not run for precompiled guest_part_0.wasm');
    },
    WebAssembly: {
      Module: WebAssembly.Module,
      Instance: WebAssembly.Instance,
      compile: WebAssembly.compile.bind(WebAssembly),
      instantiate: WebAssembly.instantiate.bind(WebAssembly),
      compileStreaming: async () => {
        originalCompileStreamingCalls += 1;
        throw new Error('OriginalCompileStreaming must not compile a stub Response');
      },
      instantiateStreaming: async () => {
        originalInstantiateStreamingCalls += 1;
        throw new Error('OriginalInstantiateStreaming must not instantiate a stub Response');
      },
    },
  };

  const restore = wasmImportsMod.installSharedWasmModuleShim(mockScope, {
    resolveSharedModule: (u) => (String(u).includes('guest_part_0.wasm') ? compiledGuest0 : null),
  });
  try {
    const stubResp1 = await mockScope.fetch('http://127.0.0.1:8080/dist/guest_part_0.wasm');
    assert.equal(stubResp1.url, '', 'StrictUrlResponse has empty non-configurable url');
    const modFromStream = await mockScope.WebAssembly.compileStreaming(Promise.resolve(stubResp1));
    assert.equal(modFromStream, compiledGuest0);
    assert.equal(originalCompileStreamingCalls, 0);

    const stubResp2 = await mockScope.fetch('http://127.0.0.1:8080/dist/guest_part_0.wasm');
    const instFromStream = await mockScope.WebAssembly.instantiateStreaming(
      Promise.resolve(stubResp2),
      {},
    );
    assert.equal(instFromStream.module, compiledGuest0);
    assert.ok(instFromStream.instance instanceof WebAssembly.Instance);
    assert.equal(originalInstantiateStreamingCalls, 0);
  } finally {
    restore();
  }
});

// ---------------------------------------------------------------------------
// 5. Classic Web Worker VM dual compatibility across all 4 modules
// ---------------------------------------------------------------------------

test('Classic Web Worker VM dual compatibility: all 4 worker modules load via importScripts without CommonJS and expose PlayGta6* globals', () => {
  const files = [
    'splash_frame_bridge.js',
    'loader_env_helpers.js',
    'loader_asset_manifest.js',
    'loader_wasm_imports.js',
  ];

  const sandbox = {
    console,
    TextDecoder,
    TextEncoder,
    URL,
    URLSearchParams,
    WebAssembly,
    SharedArrayBuffer,
    Atomics,
    ArrayBuffer,
    Uint8Array,
    Uint8ClampedArray,
    Int32Array,
    Uint32Array,
    Float32Array,
    DataView,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    Proxy,
    Reflect,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    performance,
    Response,
    location: { href: 'http://127.0.0.1:8080/web/loader.js', search: '' },
    importScripts(...scripts) {
      for (const rel of scripts) {
        const clean = path.basename(String(rel));
        const full = path.join(WORKERS_DIR, clean);
        if (fs.existsSync(full)) {
          vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: full });
        }
      }
    },
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);

  for (const file of files) {
    const full = path.join(WORKERS_DIR, file);
    vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: full });
  }

  assert.equal(typeof sandbox.PlayGta6SplashFrameBridge?.SplashFrameBridge, 'function');
  assert.equal(typeof sandbox.PlayGta6LoaderEnvHelpers?.ptrToNumber, 'function');
  assert.equal(typeof sandbox.PlayGta6LoaderAssetManifest?.compileWasmModuleStreaming, 'function');
  assert.equal(typeof sandbox.PlayGta6LoaderWasmImports?.createHostImports, 'function');

  // Verify fast-path helpers work inside the isolated Worker VM context.
  assert.equal(sandbox.PlayGta6LoaderEnvHelpers.ptrToNumber(4096n), 4096);
  assert.equal(
    sandbox.PlayGta6LoaderEnvHelpers.extractWasmBasename('http://127.0.0.1:8080/dist/guest_part_0.wasm?v=42#top'),
    'guest_part_0.wasm',
  );
  const vmBridge = new sandbox.PlayGta6SplashFrameBridge.SplashFrameBridge({
    presenter: makeMockPresenter(),
    holdUntilVisible: true,
  });
  assert.equal(vmBridge.holdUntilVisible, true);
  assert.equal(vmBridge.swapchainProbeInFlight, false);
  vmBridge.destroy();
});
