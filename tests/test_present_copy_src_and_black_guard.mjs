import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const PP = require('../web/workers/present_policy.js');
const PS = require('../web/workers/wgpu_present_surface.js');
const { WgpuSwapchain } = require('../web/workers/wgpu_swapchain.js');
const { RenderStatePackets } = require('../web/workers/render_state_packets.js');
const { WgpuCommandProcessor } = require('../web/workers/wgpu_worker.js');

const {
  PresentPolicy,
  activePassWritesSwapchain,
  ensureSwapchainCopySrc,
  installIfEnabled,
  ACTION_CAPTURE,
  ACTION_RESTORE,
  ACTION_PRESENT,
} = PP;

const {
  WgpuPresentSurface,
  configureCanvasContextWithCopySrc,
  configureSwapchainWithCopySrc,
} = PS;

const MOCK_USAGE = Object.freeze({
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
});

function withMockGpuTextureUsage(usageObj, fn) {
  const prevDesc = Object.getOwnPropertyDescriptor(globalThis, 'GPUTextureUsage');
  try {
    if (usageObj === undefined) {
      delete globalThis.GPUTextureUsage;
    } else {
      Object.defineProperty(globalThis, 'GPUTextureUsage', {
        configurable: true,
        writable: true,
        value: usageObj,
      });
    }
    return fn();
  } finally {
    if (prevDesc) {
      Object.defineProperty(globalThis, 'GPUTextureUsage', prevDesc);
    } else {
      delete globalThis.GPUTextureUsage;
    }
  }
}

function fakeCanvasTexture(overrides = {}) {
  return {
    width: 64,
    height: 32,
    format: 'bgra8unorm',
    usage: MOCK_USAGE.RENDER_ATTACHMENT | MOCK_USAGE.COPY_SRC,
    destroyed: false,
    createView: (d) => ({ kind: 'canvasView', d }),
    ...overrides,
  };
}

function fakeDevice() {
  const log = [];
  return {
    log,
    limits: { maxTextureDimension2D: 8192 },
    createTexture(desc) {
      const tex = {
        desc,
        destroyed: false,
        createView: () => ({ kind: 'lastGoodView' }),
        destroy() {
          this.destroyed = true;
        },
      };
      log.push(['createTexture', desc]);
      return tex;
    },
    createBindGroupLayout: (d) => (log.push(['createBindGroupLayout']), { d }),
    createPipelineLayout: (d) => ({ d }),
    createShaderModule: (d) => (log.push(['createShaderModule']), { d }),
    createRenderPipeline: (d) => (log.push(['createRenderPipeline', d.fragment.targets[0].format]), { d }),
    createBindGroup: (d) => (log.push(['createBindGroup']), { d }),
  };
}

function fakeEncoder() {
  const ops = [];
  return {
    ops,
    copyTextureToTexture: (src, dst, size) => ops.push(['copy', src, dst, size]),
    beginRenderPass(desc) {
      ops.push(['beginRenderPass', desc]);
      return {
        setPipeline: () => ops.push(['setPipeline']),
        setBindGroup: () => ops.push(['setBindGroup']),
        draw: (n) => ops.push(['draw', n]),
        end: () => ops.push(['end']),
      };
    },
  };
}

function createMockSwapchainEnv() {
  const events = [];
  let activeUsage = MOCK_USAGE.RENDER_ATTACHMENT;
  let texSeq = 0;
  let currentFrameTex = null;
  const canvas = { width: 1280, height: 720 };
  const context = {
    configurations: [],
    configure(cfg) {
      events.push(['configure', cfg.usage ?? null, cfg.format]);
      context.configurations.push({ ...cfg });
      activeUsage = cfg.usage !== undefined ? cfg.usage : MOCK_USAGE.RENDER_ATTACHMENT;
      currentFrameTex = null;
    },
    unconfigure() {
      events.push(['unconfigure']);
      currentFrameTex = null;
    },
    advanceFrame() {
      currentFrameTex = null;
    },
    getCurrentTexture() {
      if (!currentFrameTex) {
        texSeq += 1;
        const id = texSeq;
        currentFrameTex = {
          id,
          width: canvas.width,
          height: canvas.height,
          format: 'bgra8unorm',
          usage: activeUsage,
          destroyed: false,
          createView: (d) => ({ kind: 'view', texId: id, d }),
        };
      }
      events.push(['getCurrentTexture', currentFrameTex.id, currentFrameTex.usage]);
      return currentFrameTex;
    },
  };
  const device = fakeDevice();
  return { canvas, context, device, events };
}

test('configureCanvasContextWithCopySrc and configureSwapchainWithCopySrc preserve caller usage bits, OR COPY_SRC, fallback cleanly, and guard invalid targets', () => {
  assert.deepEqual(configureCanvasContextWithCopySrc(null, {}), { configured: false, copySrcEnabled: false });
  assert.deepEqual(configureCanvasContextWithCopySrc({}, {}), { configured: false, copySrcEnabled: false });
  assert.deepEqual(configureSwapchainWithCopySrc(null, {}), { copySrcEnabled: false });
  assert.deepEqual(configureSwapchainWithCopySrc({}, {}), { copySrcEnabled: false });

  withMockGpuTextureUsage(MOCK_USAGE, () => {
    const customUsage = MOCK_USAGE.RENDER_ATTACHMENT | MOCK_USAGE.COPY_DST | MOCK_USAGE.TEXTURE_BINDING;

    // 1) Context: ORs COPY_SRC into explicit numeric usage, preserving COPY_DST | TEXTURE_BINDING.
    const ctxCalls = [];
    const res1 = configureCanvasContextWithCopySrc(
      { configure: (c) => ctxCalls.push({ ...c }) },
      { device: { id: 1 }, format: 'bgra8unorm', usage: customUsage }
    );
    assert.deepEqual(res1, { configured: true, copySrcEnabled: true });
    assert.equal(ctxCalls.length, 1);
    assert.equal(ctxCalls[0].usage, customUsage | MOCK_USAGE.COPY_SRC);

    // 2) Context: throws on COPY_SRC -> falls back to exact caller usage preserving COPY_DST | TEXTURE_BINDING.
    const ctxFallbackCalls = [];
    const res2 = configureCanvasContextWithCopySrc(
      {
        configure(c) {
          ctxFallbackCalls.push({ ...c });
          if ((c.usage & MOCK_USAGE.COPY_SRC) !== 0) throw new Error('no COPY_SRC');
        },
      },
      { device: { id: 1 }, format: 'bgra8unorm', usage: customUsage }
    );
    assert.deepEqual(res2, { configured: true, copySrcEnabled: false });
    assert.equal(ctxFallbackCalls.length, 2);
    assert.equal(ctxFallbackCalls[0].usage, customUsage | MOCK_USAGE.COPY_SRC);
    assert.equal(ctxFallbackCalls[1].usage, customUsage);

    // 3) Context: caller already includes COPY_SRC -> single call with exact config.
    const ctxAlreadyCalls = [];
    const res3 = configureCanvasContextWithCopySrc(
      { configure: (c) => ctxAlreadyCalls.push({ ...c }) },
      { device: { id: 1 }, format: 'bgra8unorm', usage: customUsage | MOCK_USAGE.COPY_SRC }
    );
    assert.deepEqual(res3, { configured: true, copySrcEnabled: true });
    assert.equal(ctxAlreadyCalls.length, 1);
    assert.equal(ctxAlreadyCalls[0].usage, customUsage | MOCK_USAGE.COPY_SRC);

    // 4) Swapchain: ORs COPY_SRC and preserves caller bits; falls back on throw.
    const scCalls = [];
    const scRes1 = configureSwapchainWithCopySrc(
      { configure: (c) => scCalls.push({ ...c }) },
      { width: 640, height: 360, usage: customUsage }
    );
    assert.deepEqual(scRes1, { copySrcEnabled: true });
    assert.equal(scCalls.length, 1);
    assert.equal(scCalls[0].usage, customUsage | MOCK_USAGE.COPY_SRC);

    const scFallbackCalls = [];
    const scRes2 = configureSwapchainWithCopySrc(
      {
        configure(c) {
          scFallbackCalls.push({ ...c });
          if ((c.usage & MOCK_USAGE.COPY_SRC) !== 0) throw new Error('no COPY_SRC');
        },
      },
      { width: 640, height: 360, usage: customUsage }
    );
    assert.deepEqual(scRes2, { copySrcEnabled: false });
    assert.equal(scFallbackCalls.length, 2);
    assert.equal(scFallbackCalls[0].usage, customUsage | MOCK_USAGE.COPY_SRC);
    assert.equal(scFallbackCalls[1].usage, customUsage);
  });

  // 5) usageSpec === null (GPUTextureUsage undefined) keeps existing behavior.
  withMockGpuTextureUsage(undefined, () => {
    const calls = [];
    const resCtx = configureCanvasContextWithCopySrc(
      { configure: (c) => calls.push({ ...c }) },
      { device: { id: 1 }, format: 'bgra8unorm', usage: MOCK_USAGE.RENDER_ATTACHMENT }
    );
    assert.deepEqual(resCtx, { configured: true, copySrcEnabled: false });
    assert.equal(calls.length, 1);
    assert.equal(calls[0].usage, MOCK_USAGE.RENDER_ATTACHMENT);

    const scCalls = [];
    const resSc = configureSwapchainWithCopySrc(
      { configure: (c) => scCalls.push({ ...c }) },
      { width: 640, height: 360, usage: MOCK_USAGE.RENDER_ATTACHMENT }
    );
    assert.deepEqual(resSc, { copySrcEnabled: false });
    assert.equal(scCalls.length, 1);
    assert.equal(scCalls[0].usage, MOCK_USAGE.RENDER_ATTACHMENT);
  });
});

test('WgpuPresentSurface.configure guards canvas.width/height with !== so no-op reconfigures never clear backing store', () => {
  let widthSets = 0;
  let heightSets = 0;
  let _w = 1280;
  let _h = 720;
  const canvas = {
    get width() {
      return _w;
    },
    set width(v) {
      widthSets += 1;
      _w = v;
    },
    get height() {
      return _h;
    },
    set height(v) {
      heightSets += 1;
      _h = v;
    },
  };
  const ctx = { configure() {} };
  const surface = new WgpuPresentSurface({
    device: fakeDevice(),
    ctx,
    canvas,
    format: 'bgra8unorm',
    width: 1280,
    height: 720,
  });

  // Same dimensions: must NOT assign canvas.width / canvas.height.
  surface.configure({ width: 1280, height: 720 });
  surface.configure({ width: 1280, height: 720 });
  assert.equal(widthSets, 0);
  assert.equal(heightSets, 0);

  // Changed dimensions: assigns once each, then no-op on repeat.
  surface.configure({ width: 1920, height: 1080 });
  assert.equal(widthSets, 1);
  assert.equal(heightSets, 1);
  assert.equal(canvas.width, 1920);
  assert.equal(canvas.height, 1080);

  surface.configure({ width: 1920, height: 1080 });
  assert.equal(widthSets, 1);
  assert.equal(heightSets, 1);
});

test('PresentPolicy: noteSkippedDrawInPass, att.isSwapchain, _restore key-mismatch cleanup (no spurious holdTimeouts), and _dropResources reset', () => {
  // att.isSwapchain === true counts as swapchain-writing.
  assert.equal(
    activePassWritesSwapchain({
      activePassKind: 'render',
      activeRenderPassIsSwapchain: false,
      swapchainView: { kind: 'swap' },
      activeRenderPassDesc: { colorAttachments: [{ view: { kind: 'other' }, textureId: 9, isSwapchain: true }] },
    }),
    true
  );

  // noteSkippedDrawInPass behavior across modes.
  const alwaysPol = new PresentPolicy({ mode: 'always' });
  alwaysPol.noteSkippedDrawInPass(true);
  assert.equal(alwaysPol._tainted, false);
  assert.equal(alwaysPol.stats.taintedDraws, 0);

  const lastGoodPol = new PresentPolicy({ mode: 'lastGood' });
  lastGoodPol.noteSkippedDrawInPass(false);
  assert.equal(lastGoodPol._tainted, false);
  lastGoodPol.noteSkippedDrawInPass(true);
  assert.equal(lastGoodPol._tainted, true);
  assert.equal(lastGoodPol.stats.taintedDraws, 1);

  const anyPol = new PresentPolicy({ mode: 'lastGoodAny' });
  anyPol.noteSkippedDrawInPass(false);
  assert.equal(anyPol._tainted, true);
  assert.equal(anyPol.stats.taintedDraws, 1);

  // _restore key-mismatch destroys _lastGood and clears holdStartMs so no spurious holdTimeouts occur.
  let now = 0;
  const policy = new PresentPolicy({ mode: 'lastGood', maxHoldMs: 100, now: () => now });
  const d1 = fakeDevice();
  assert.equal(policy.finishFrame(d1, fakeEncoder(), fakeCanvasTexture({ width: 64, height: 32 })), ACTION_CAPTURE);
  const capturedTex = policy._lastGood;
  assert.ok(capturedTex);

  now = 10;
  policy.noteSkippedDrawInPass(true);
  assert.equal(policy.finishFrame(d1, fakeEncoder(), fakeCanvasTexture({ width: 64, height: 32 })), ACTION_RESTORE);
  assert.equal(policy._state.holdStartMs, 10);

  // Resize while tainted -> _restore key-mismatch must destroy old _lastGood and reset holdStartMs to -1.
  now = 20;
  policy.noteSkippedDrawInPass(true);
  assert.equal(policy.finishFrame(d1, fakeEncoder(), fakeCanvasTexture({ width: 128, height: 32 })), ACTION_PRESENT);
  assert.equal(capturedTex.destroyed, true);
  assert.equal(policy._lastGood, null);
  assert.equal(policy._state.hasLastGood, false);
  assert.equal(policy._state.holdStartMs, -1);

  // Much later tainted frame must NOT report a spurious holdTimeout.
  now = 5000;
  policy.noteSkippedDrawInPass(true);
  assert.equal(policy.finishFrame(d1, fakeEncoder(), fakeCanvasTexture({ width: 128, height: 32 })), ACTION_PRESENT);
  assert.equal(policy.stats.holdTimeouts, 0);

  // _dropResources clears _disabledReason and _copySrcMissKey cleanly across device recovery.
  const deferCalls = [];
  let ensureCalls = 0;
  const recPol = new PresentPolicy({
    mode: 'lastGood',
    now: () => 0,
    defer: (fn) => deferCalls.push(fn),
    ensureCopySrc: () => {
      ensureCalls += 1;
    },
  });
  const texNoCopy = fakeCanvasTexture({ usage: MOCK_USAGE.RENDER_ATTACHMENT });
  assert.equal(recPol.finishFrame(d1, fakeEncoder(), texNoCopy), ACTION_PRESENT);
  assert.equal(recPol.snapshot().active, false);
  assert.equal(deferCalls.length, 1);

  // Switch to device d2: _dropResources resets _disabledReason & _copySrcMissKey.
  const d2 = fakeDevice();
  assert.equal(recPol.finishFrame(d2, fakeEncoder(), texNoCopy), ACTION_PRESENT);
  assert.equal(deferCalls.length, 2, 'copySrcMissKey was cleared on device switch so COPY_SRC is re-requested');
  assert.equal(recPol.finishFrame(d2, fakeEncoder(), fakeCanvasTexture()), ACTION_CAPTURE);
  assert.equal(recPol.snapshot().active, true);
  assert.equal(ensureCalls, 0);
});

test('ensureSwapchainCopySrc bails on destroyed/deviceLost and falls back to raw processor.ctx via configureCanvasContextWithCopySrc', () => {
  assert.equal(ensureSwapchainCopySrc({ _destroyed: true, _swapchain: { configure() { throw new Error('must not call'); }, usage: 0x10 } }), false);
  assert.equal(ensureSwapchainCopySrc({ _deviceLost: true, _swapchain: { configure() { throw new Error('must not call'); }, usage: 0x10 } }), false);

  withMockGpuTextureUsage(MOCK_USAGE, () => {
    const rawCalls = [];
    const procOk = {
      _swapchain: null,
      device: { id: 'dev' },
      format: 'bgra8unorm',
      ctx: {
        configure(cfg) {
          rawCalls.push({ ...cfg });
        },
      },
    };
    assert.equal(ensureSwapchainCopySrc(procOk), true);
    assert.equal(rawCalls.length, 1);
    assert.equal(rawCalls[0].usage, MOCK_USAGE.RENDER_ATTACHMENT | MOCK_USAGE.COPY_SRC);

    const rawFallbackCalls = [];
    const procFail = {
      _swapchain: null,
      device: { id: 'dev' },
      format: 'bgra8unorm',
      ctx: {
        configure(cfg) {
          rawFallbackCalls.push({ ...cfg });
          if ((cfg.usage & MOCK_USAGE.COPY_SRC) !== 0) throw new Error('rejected');
        },
      },
    };
    assert.equal(ensureSwapchainCopySrc(procFail), false);
    assert.equal(rawFallbackCalls.length, 2);
    assert.equal(rawFallbackCalls[1].usage, MOCK_USAGE.RENDER_ATTACHMENT);
  });
});

test('WgpuSwapchain setRequireCopySrc keeps COPY_SRC across firstVisible/resize/setFormat and defers mid-frame ensureCopySrcUsage safely', () => {
  // 1) installIfEnabled wires setRequireCopySrc(true) so COPY_SRC survives confirmVisibleFrame + resize + setFormat.
  const env1 = createMockSwapchainEnv();
  const sc1 = new WgpuSwapchain({
    canvas: env1.canvas,
    device: env1.device,
    context: env1.context,
    format: 'bgra8unorm',
    enableDepth: false,
    preserveCopySrcUntilVisible: true,
  });
  sc1.configure({ width: 1280, height: 720 });
  const proc1 = { _swapchain: sc1, _logDiagnostic() {} };
  const policy = installIfEnabled(proc1, 'lastGood');
  assert.ok(policy);
  assert.equal(sc1.requireCopySrc, true);
  assert.equal(sc1.hasCopySrcUsage, true);

  sc1.confirmVisibleFrame({ timestampMs: 100, realPackDraws: 1 });
  sc1.resize(1920, 1080);
  assert.equal(sc1.hasCopySrcUsage, true, 'COPY_SRC must persist across resize after firstVisible when requireCopySrc=true');

  sc1.setFormat('rgba8unorm');
  assert.equal(sc1.hasCopySrcUsage, true, 'COPY_SRC must persist across setFormat after firstVisible when requireCopySrc=true');
  assert.equal(sc1.ensureCopySrcUsage(), true);
  sc1.destroy();

  // 2) Mid-frame ensureCopySrcUsage defers reconfigure to next frame BEFORE getCurrentTexture().
  const env2 = createMockSwapchainEnv();
  const sc2 = new WgpuSwapchain({
    canvas: env2.canvas,
    device: env2.device,
    context: env2.context,
    format: 'bgra8unorm',
    enableDepth: false,
    preserveCopySrcUntilVisible: false,
  });
  sc2.configure({ width: 1280, height: 720 });
  assert.equal(sc2.hasCopySrcUsage, false);

  // Start Frame 1: acquires canvasTexture -> _cachedCurrentTexture is non-null.
  const v1 = sc2.getRenderTargetView();
  assert.ok(v1);
  const configuresBeforeMidFrame = env2.context.configurations.length;

  // Mid-frame ensureCopySrcUsage MUST NOT reconfigure in-flight texture!
  assert.equal(sc2.ensureCopySrcUsage(), false);
  assert.equal(env2.context.configurations.length, configuresBeforeMidFrame);
  assert.equal(sc2._pendingCopySrcReconfigure, true);

  // Second pass in Frame 1 still must NOT reconfigure mid-frame.
  const v1b = sc2.getRenderTargetView();
  assert.equal(v1b, v1);
  assert.equal(env2.context.configurations.length, configuresBeforeMidFrame);

  // End Frame 1 -> clears cached current texture.
  sc2.recordFramePresented(16.6);
  env2.context.advanceFrame();
  assert.equal(sc2._cachedCurrentTexture, null);

  // Start Frame 2 -> flushes pending reconfigure BEFORE getCurrentTexture()!
  env2.events.length = 0;
  const v2 = sc2.getRenderTargetView();
  assert.ok(v2);
  assert.equal(sc2.hasCopySrcUsage, true);
  assert.equal(sc2._pendingCopySrcReconfigure, false);
  assert.equal(env2.events[0][0], 'configure', 'deferred COPY_SRC configure must execute BEFORE getCurrentTexture');
  assert.equal(env2.events[0][1], MOCK_USAGE.RENDER_ATTACHMENT | MOCK_USAGE.COPY_SRC);
  assert.equal(env2.events[1][0], 'getCurrentTexture');
  assert.equal(env2.events[1][2], MOCK_USAGE.RENDER_ATTACHMENT | MOCK_USAGE.COPY_SRC);
  sc2.destroy();
});

test('RenderStatePackets._preparePassCommandsForFlush taints PresentPolicy on skipped pending/unbound draws in swapchain passes', () => {
  function makeHandler(policyMode) {
    const policy = new PresentPolicy({ mode: policyMode, now: () => 0 });
    const processor = {
      device: fakeDevice(),
      pipelines: new Map(),
      _pipelineMeta: new Map(),
      buffers: new Map(),
      _bufferMeta: new Map(),
      _passCommands: [],
      _presentPolicy: policy,
    };
    const handler = new RenderStatePackets(processor, { device: processor.device });
    handler.isAsyncPipelinePending = (pid) => pid === 42;
    return { handler, processor, policy };
  }

  // 1) Pending pipeline in swapchain pass taints lastGood.
  {
    const { handler, processor, policy } = makeHandler('lastGood');
    processor._passCommands = [
      { _rsPassOp: 'beginRenderPass', _targetIsSwapchain: true },
      { type: 'setPipeline', pipelineId: 42 },
      { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
      { _rsPassOp: 'endRenderPass' },
    ];
    handler._preparePassCommandsForFlush();
    assert.equal(policy._tainted, true);
    assert.equal(policy.stats.taintedDraws, 1);
  }

  // 2) Pending pipeline in offscreen pass does NOT taint lastGood, DOES taint lastGoodAny.
  {
    const { handler, processor, policy } = makeHandler('lastGood');
    processor._passCommands = [
      { _rsPassOp: 'beginRenderPass', _targetIsSwapchain: false },
      { type: 'setPipeline', pipelineId: 42 },
      { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
      { _rsPassOp: 'endRenderPass' },
    ];
    handler._preparePassCommandsForFlush();
    assert.equal(policy._tainted, false);
    assert.equal(policy.stats.taintedDraws, 0);
  }
  {
    const { handler, processor, policy } = makeHandler('lastGoodAny');
    processor._passCommands = [
      { _rsPassOp: 'beginRenderPass', _targetIsSwapchain: false },
      { type: 'setPipeline', pipelineId: 42 },
      { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
      { _rsPassOp: 'endRenderPass' },
    ];
    handler._preparePassCommandsForFlush();
    assert.equal(policy._tainted, true);
    assert.equal(policy.stats.taintedDraws, 1);
  }

  // 3) After endRenderPass of offscreen pass, implicit swapchain draw with invalid bind group taints lastGood.
  {
    const { handler, processor, policy } = makeHandler('lastGood');
    processor._passCommands = [
      { _rsPassOp: 'beginRenderPass', _targetIsSwapchain: false },
      { _rsPassOp: 'endRenderPass' },
      { type: 'setPipeline', pipelineId: 7 },
      { _rsInvalidBindGroup: { groupIndex: 0 } },
      { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
    ];
    handler._preparePassCommandsForFlush();
    assert.equal(policy._tainted, true);
    assert.equal(policy.stats.taintedDraws, 1);
  }
});

test('destroyProcessorResources destroys and nulls proc._presentPolicy via WgpuCommandProcessor.destroy()', () => {
  const device = fakeDevice();
  device.queue = { submit() {}, writeBuffer() {}, writeTexture() {} };
  const ctx = { configure() {}, getCurrentTexture: () => fakeCanvasTexture() };
  const proc = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    width: 64,
    height: 32,
    enableResourceReplay: false,
    enableRtPool: false,
  });
  const policy = installIfEnabled(proc, 'lastGood');
  assert.ok(policy);
  assert.equal(proc._presentPolicy, policy);
  policy.finishFrame(device, fakeEncoder(), fakeCanvasTexture());
  const savedTex = policy._lastGood;
  assert.ok(savedTex);
  assert.equal(savedTex.destroyed, false);

  proc.destroy();
  assert.equal(savedTex.destroyed, true);
  assert.equal(proc._presentPolicy, null);
});
