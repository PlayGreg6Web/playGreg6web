'use strict';

// #2419 present policy for frames with skipped draws (`?presentPolicy=always|lastGood|lastGoodAny`).
//
// A draw is skipped while its pipeline is still compiling (or failed). When the skipped draw sat in a
// render pass that writes the swapchain, the presented frame is missing its composite/UI pass: it
// shows black or flickers from frame to frame. With `lastGood` such a frame is not shown: the last
// fully rendered canvas image is drawn over it instead (re-presenting the previous frame).
//
//   always      (default) present every frame as rendered (the behaviour before this module).
//   lastGood    hold a frame whose swapchain-writing render passes skipped a draw, or that dropped any
//               draw/dispatch while its pipeline compiled asynchronously (see below).
//   lastGoodAny hold a frame that skipped any draw (async pipeline drops included).
//
// Async pipeline drops (`pendingAsyncPipelineSkips`: the render-state packet filter and the pass ops
// drop a draw or compute dispatch whose pipeline is still compiling) taint the frame in BOTH modes,
// whatever pass they sat in: the scene/compute passes feed the final composite, so a frame missing them
// is black or partial even though its swapchain pass ran every draw (#2419: a black world frame had
// 207/524 render and 133/209 compute passes empty, all of them async drops). The caller passes the
// cumulative drop count to finishFrame; a frame whose count grew is held.
//
// Every good frame copies the canvas texture into a same-size texture (needs COPY_SRC on the canvas,
// which wgpu_present_surface.js requests, and which installIfEnabled pins on the swapchain so a later
// resize/format/recovery reconfigure keeps it). A canvas reconfigured without COPY_SRC pauses the
// capture: the policy asks for COPY_SRC again (after the frame) and re-arms on the next frame that
// has it, instead of switching itself off for the rest of the run. A held frame draws
// that copy back with a fullscreen textureLoad pass (no filtering, same format: bit-exact), so the
// canvas needs no COPY_DST. Never stalls forever: once frames have been held for `maxHoldMs`
// (`?presentHoldMs=N`, default 2000) AND for `maxHoldFrames` presented frames (`?presentHoldFrames=N`,
// default 120) the bad frames are presented until a good frame arrives. Both must pass: at world entry
// frames arrive seconds apart, and a hold measured in ms alone expired at the second held frame.
//
// Every `windowMs` (10 s) a frame logs `[present_policy] window ...`: frames, captured / held frames, and
// the frames presented as rendered with the reason (no good frame yet, hold expired, restore failed, no
// canvas), plus the skipped draws and async pipeline drops seen, so the boot tool's run data shows whether the policy acted. A black
// frame without skipped draws (tainted_draws=0) is rendered black: not a case for the policy.
//
// UMD: classic Web Workers (importScripts -> globalThis.PlayGta6PresentPolicy) and Node CommonJS.
(function initPlayGta6PresentPolicy(root) {
  if (root && typeof root === 'object' && root.PlayGta6PresentPolicy) {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PlayGta6PresentPolicy;
    return;
  }

  const MODE_ALWAYS = 'always';
  const MODE_LAST_GOOD = 'lastGood';
  const MODE_LAST_GOOD_ANY = 'lastGoodAny';
  const DEFAULT_MAX_HOLD_MS = 2000;
  const MAX_HOLD_MS_LIMIT = 60000;
  const DEFAULT_MAX_HOLD_FRAMES = 120;
  const MAX_HOLD_FRAMES_LIMIT = 100000;
  const DEFAULT_WINDOW_MS = 10000;
  const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
  const GPU_TEXTURE_USAGE_COPY_SRC = 0x01;
  const GPU_TEXTURE_USAGE_COPY_DST = 0x02;
  const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x04;
  const GPU_TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10;

  const ACTION_CAPTURE = 'capture';
  const ACTION_RESTORE = 'restore';
  const ACTION_PRESENT = 'present';

  const RESTORE_WGSL =
    '@group(0) @binding(0) var src: texture_2d<f32>;\n' +
    '@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n' +
    '  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));\n' +
    '  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);\n' +
    '}\n' +
    '@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {\n' +
    '  return textureLoad(src, vec2i(pos.xy), 0);\n' +
    '}\n';

  function defaultNowMs() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now();
  }

  /** Normalizes a `?presentPolicy=` value; unknown values fall back to `always`. */
  function normalizeMode(value) {
    if (typeof value !== 'string') return MODE_ALWAYS;
    const v = value.trim().toLowerCase().replace(/[-_]/g, '');
    if (v === 'lastgood' || v === 'lastgoodswapchain') return MODE_LAST_GOOD;
    if (v === 'lastgoodany') return MODE_LAST_GOOD_ANY;
    return MODE_ALWAYS;
  }

  function normalizeMaxHoldMs(value) {
    const n = Number(value);
    if (!Number.isFinite(n) || n <= 0) return DEFAULT_MAX_HOLD_MS;
    return Math.min(MAX_HOLD_MS_LIMIT, Math.floor(n));
  }

  function normalizeMaxHoldFrames(value) {
    const n = Number(value);
    if (!Number.isFinite(n) || n < 1) return DEFAULT_MAX_HOLD_FRAMES;
    return Math.min(MAX_HOLD_FRAMES_LIMIT, Math.floor(n));
  }

  /** True when the open render pass of present state `ps` writes the swapchain (canvas) texture. */
  function activePassWritesSwapchain(ps) {
    if (!ps || ps.activePassKind !== 'render') return false;
    if (ps.activeRenderPassIsSwapchain === true) return true;
    const desc = ps.activeRenderPassDesc;
    const colors = desc && desc.colorAttachments;
    if (!colors) return false;
    const swapView = ps.swapchainView || null;
    for (let i = 0; i < colors.length; i += 1) {
      const att = colors[i];
      if (!att) continue;
      if (att.isSwapchain === true || att.textureId === SWAPCHAIN_TEXTURE_ID) return true;
      if (swapView !== null && att.view === swapView) return true;
    }
    return false;
  }

  /**
   * Pure per-frame decision. `state` = { hasLastGood, holdStartMs, holdFrames } (holdStartMs -1 = not
   * holding; holdFrames = frames held so far). Returns ACTION_CAPTURE (good frame: keep a copy),
   * ACTION_RESTORE (draw the last good frame over this one) or ACTION_PRESENT (present as rendered: no
   * good frame yet, or the hold timed out: `maxHoldMs` and `maxHoldFrames` both reached).
   */
  function decideFrameAction(mode, tainted, state, nowMs, maxHoldMs, maxHoldFrames = 0) {
    if (mode === MODE_ALWAYS) return ACTION_PRESENT;
    if (!tainted) return ACTION_CAPTURE;
    if (!state.hasLastGood) return ACTION_PRESENT;
    if (state.holdStartMs >= 0 && nowMs - state.holdStartMs >= maxHoldMs && (state.holdFrames || 0) >= maxHoldFrames) {
      return ACTION_PRESENT;
    }
    return ACTION_RESTORE;
  }

  class PresentPolicy {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this.mode = normalizeMode(opts.mode);
      this.maxHoldMs = normalizeMaxHoldMs(opts.maxHoldMs);
      this.maxHoldFrames = normalizeMaxHoldFrames(opts.maxHoldFrames);
      this.windowMs = Number.isFinite(opts.windowMs) && opts.windowMs > 0 ? opts.windowMs : DEFAULT_WINDOW_MS;
      this._now = typeof opts.now === 'function' ? opts.now : defaultNowMs;
      this._log = typeof opts.log === 'function' ? opts.log : null;
      this._tainted = false;
      this._asyncSkipsSeen = 0; // cumulative pendingAsyncPipelineSkips at the previous finishFrame
      this._state = { hasLastGood: false, holdStartMs: -1, holdFrames: 0 };
      this._device = null;
      this._lastGood = null;
      this._lastGoodKey = '';
      this._bindGroup = null;
      this._pipelines = new Map(); // canvas format -> GPURenderPipeline
      this._bindGroupLayout = null;
      this._disabledReason = null;
      this._ensureCopySrc = typeof opts.ensureCopySrc === 'function' ? opts.ensureCopySrc : null;
      this._defer = typeof opts.defer === 'function' ? opts.defer : (fn) => setTimeout(fn, 0);
      this._copySrcMissKey = ''; // canvas key COPY_SRC was already re-requested for
      // presentedTainted = inactiveNoLastGood + inactiveHoldExpired + inactiveRestoreFailed (frames with
      // skipped draws shown as rendered); inactiveNoCanvas counts the frames finishFrame could not act on.
      this.stats = {
        frames: 0, captured: 0, restored: 0, presentedTainted: 0, holdTimeouts: 0, taintedDraws: 0, errors: 0,
        asyncSkips: 0, asyncTaintedFrames: 0,
        copySrcMisses: 0, rearms: 0, inactiveNoLastGood: 0, inactiveHoldExpired: 0, inactiveRestoreFailed: 0,
        inactiveNoCanvas: 0,
      };
      this._windowStartMs = -1;
      this._windowPrev = { ...this.stats };
    }

    get enabled() {
      return this.mode !== MODE_ALWAYS;
    }

    /** Called after a draw that the present path skipped; `ps` is the processor's present state. */
    noteSkippedDraw(ps) {
      if (this.mode === MODE_ALWAYS) return;
      if (this.mode === MODE_LAST_GOOD_ANY || activePassWritesSwapchain(ps)) {
        this._tainted = true;
        this.stats.taintedDraws += 1;
      }
    }

    /** Zero-alloc variant for flush-time pass filtering when `writesSwapchain` is already known. */
    noteSkippedDrawInPass(writesSwapchain) {
      if (this.mode === MODE_ALWAYS) return;
      if (this.mode === MODE_LAST_GOOD_ANY || (this.mode === MODE_LAST_GOOD && Boolean(writesSwapchain))) {
        this._tainted = true;
        this.stats.taintedDraws += 1;
      }
    }

    /** Folds the cumulative async pipeline drop count into this frame; true when it grew since the last call. */
    _noteAsyncSkips(asyncSkipsTotal) {
      const total = Number(asyncSkipsTotal);
      if (!Number.isFinite(total)) return false;
      const delta = total - this._asyncSkipsSeen;
      this._asyncSkipsSeen = total;
      if (delta <= 0) return false; // unchanged, or the counter was reset (device recovery): rebase
      this.stats.asyncSkips += delta;
      this.stats.asyncTaintedFrames += 1;
      return true;
    }

    /**
     * Runs once per presented frame, after all of its passes (and the swapchain blit) were encoded
     * and before `encoder.finish()`. `asyncSkipsTotal` is the cumulative pendingAsyncPipelineSkips count
     * (render-state filter + pass ops); a frame that raised it is incomplete. Returns the action taken.
     */
    finishFrame(device, encoder, canvasTexture, asyncSkipsTotal) {
      let tainted = this._tainted;
      this._tainted = false;
      if (!this.enabled) return ACTION_PRESENT;
      const nowMs = this._now();
      this.stats.frames += 1;
      if (this._noteAsyncSkips(asyncSkipsTotal)) tainted = true;
      try {
        return this._finishFrame(device, encoder, canvasTexture, tainted, nowMs);
      } finally {
        this._maybeLogWindow(nowMs);
      }
    }

    _finishFrame(device, encoder, canvasTexture, tainted, nowMs) {
      if (!device || !encoder || !canvasTexture || canvasTexture.destroyed === true) {
        this.stats.inactiveNoCanvas += 1;
        return ACTION_PRESENT;
      }
      if (this._device !== device) this._dropResources(device);
      const action = decideFrameAction(this.mode, tainted, this._state, nowMs, this.maxHoldMs, this.maxHoldFrames);
      try {
        if (action === ACTION_CAPTURE) {
          if (!this._capture(device, encoder, canvasTexture)) return ACTION_PRESENT;
          this._state.hasLastGood = true;
          this._state.holdStartMs = -1;
          this._state.holdFrames = 0;
          this.stats.captured += 1;
        } else if (action === ACTION_RESTORE) {
          if (!this._restore(device, encoder, canvasTexture)) {
            this.stats.presentedTainted += 1;
            this.stats.inactiveRestoreFailed += 1;
            return ACTION_PRESENT;
          }
          if (this._state.holdStartMs < 0) this._state.holdStartMs = nowMs;
          this._state.holdFrames += 1;
          this.stats.restored += 1;
        } else if (tainted) {
          this.stats.presentedTainted += 1;
          if (this._state.holdStartMs >= 0) {
            // Hold timed out: present the bad frames until a good one arrives, then hold again.
            this.stats.holdTimeouts += 1;
            this.stats.inactiveHoldExpired += 1;
            this._state.holdStartMs = -1;
            this._state.holdFrames = 0;
            this._state.hasLastGood = false;
            if (this._log) this._log('warn', `[present_policy] no fully rendered frame for ${this.maxHoldMs} ms and ${this.maxHoldFrames} frames; presenting frames with skipped draws`);
          } else {
            this.stats.inactiveNoLastGood += 1;
          }
        }
      } catch (err) {
        this.stats.errors += 1;
        this._dropResources(device);
        if (this._log) this._log('warn', `[present_policy] ${action} failed (${err && err.name ? err.name : 'Error'}); state reset`);
        return ACTION_PRESENT;
      }
      return action;
    }

    /** Logs a `[present_policy] window` line once `windowMs` passed since the previous one. */
    _maybeLogWindow(nowMs) {
      if (this._windowStartMs < 0) {
        this._windowStartMs = nowMs;
        return;
      }
      if (nowMs - this._windowStartMs < this.windowMs) return;
      const line = this.windowLine(nowMs);
      if (this._log) this._log('info', line);
    }

    /** The counts since the previous window line; starts the next window. */
    windowLine(nowMs) {
      const d = {};
      for (const k of Object.keys(this.stats)) d[k] = this.stats[k] - (this._windowPrev[k] || 0);
      const ms = this._windowStartMs >= 0 ? Math.round(nowMs - this._windowStartMs) : 0;
      this._windowPrev = { ...this.stats };
      this._windowStartMs = nowMs;
      return `[present_policy] window ms=${ms} mode=${this.mode} active=${this._disabledReason === null ? 1 : 0} ` +
        `frames=${d.frames} captured=${d.captured} held=${d.restored} tainted_draws=${d.taintedDraws} ` +
        `async_skips=${d.asyncSkips} async_frames=${d.asyncTaintedFrames} ` +
        `presented_tainted=${d.presentedTainted} inactive_no_last_good=${d.inactiveNoLastGood} ` +
        `inactive_hold_expired=${d.inactiveHoldExpired} inactive_restore_failed=${d.inactiveRestoreFailed} ` +
        `inactive_no_canvas=${d.inactiveNoCanvas} copy_src_misses=${d.copySrcMisses} errors=${d.errors} ` +
        `holding_frames=${this._state.holdFrames}`;
    }

    _capture(device, encoder, canvasTexture) {
      const width = canvasTexture.width;
      const height = canvasTexture.height;
      const format = canvasTexture.format;
      if (!(width > 0) || !(height > 0) || typeof format !== 'string') return false;
      const key = `${format}:${width}x${height}`;
      if (typeof canvasTexture.usage === 'number' && (canvasTexture.usage & GPU_TEXTURE_USAGE_COPY_SRC) === 0) {
        this._pauseWithoutCopySrc(key);
        return false;
      }
      if (this._disabledReason !== null) {
        this._disabledReason = null;
        this._copySrcMissKey = '';
        this.stats.rearms += 1;
        if (this._log) this._log('info', `[present_policy] ${this.mode} re-armed: canvas ${key} has COPY_SRC again`);
      }
      if (this._lastGood === null || this._lastGoodKey !== key) {
        this._destroyLastGood();
        this._state.hasLastGood = false;
        this._lastGood = device.createTexture({
          size: { width, height, depthOrArrayLayers: 1 },
          format,
          usage: GPU_TEXTURE_USAGE_COPY_DST | GPU_TEXTURE_USAGE_TEXTURE_BINDING,
        });
        this._lastGoodKey = key;
      }
      encoder.copyTextureToTexture({ texture: canvasTexture }, { texture: this._lastGood }, { width, height, depthOrArrayLayers: 1 });
      return true;
    }

    _restore(device, encoder, canvasTexture) {
      const key = `${canvasTexture.format}:${canvasTexture.width}x${canvasTexture.height}`;
      if (this._lastGood === null || this._lastGoodKey !== key) {
        this._destroyLastGood();
        this._state.hasLastGood = false; // resized or reformatted: the copy no longer fits
        this._state.holdStartMs = -1;
        this._state.holdFrames = 0;
        return false;
      }
      const pipeline = this._ensurePipeline(device, canvasTexture.format);
      if (this._bindGroup === null) {
        this._bindGroup = device.createBindGroup({
          layout: this._bindGroupLayout,
          entries: [{ binding: 0, resource: this._lastGood.createView() }],
        });
      }
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: canvasTexture.createView({ format: canvasTexture.format }),
          loadOp: 'clear',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this._bindGroup);
      pass.draw(3, 1, 0, 0);
      pass.end();
      return true;
    }

    _ensurePipeline(device, format) {
      let pipeline = this._pipelines.get(format);
      if (pipeline) return pipeline;
      if (this._bindGroupLayout === null) {
        this._bindGroupLayout = device.createBindGroupLayout({
          entries: [{ binding: 0, visibility: 0x2 /* FRAGMENT */, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } }],
        });
      }
      const module = device.createShaderModule({ code: RESTORE_WGSL });
      pipeline = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._bindGroupLayout] }),
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      });
      this._pipelines.set(format, pipeline);
      return pipeline;
    }

    /**
     * The canvas was (re)configured without COPY_SRC (resize, format change, device recovery): no
     * capture until a frame has it again. Once per canvas size/format, ask for COPY_SRC back; the
     * reconfigure is deferred past this frame, whose encoder still references the current texture.
     */
    _pauseWithoutCopySrc(key) {
      this.stats.copySrcMisses += 1;
      this._disabledReason = 'canvas texture has no COPY_SRC usage';
      if (this._copySrcMissKey === key) return;
      this._copySrcMissKey = key;
      if (this._log) this._log('warn', `[present_policy] ${this.mode} paused: canvas ${key} has no COPY_SRC; re-requesting it`);
      const ensure = this._ensureCopySrc;
      if (ensure) this._defer(() => { try { ensure(); } catch (_) { /* stays paused until a reconfigure adds it */ } });
    }

    _destroyLastGood() {
      if (this._lastGood && typeof this._lastGood.destroy === 'function') {
        try { this._lastGood.destroy(); } catch (_) { /* already gone */ }
      }
      this._lastGood = null;
      this._lastGoodKey = '';
      this._bindGroup = null;
    }

    _dropResources(device) {
      this._destroyLastGood();
      this._pipelines.clear();
      this._bindGroupLayout = null;
      this._device = device || null;
      this._state.hasLastGood = false;
      this._state.holdStartMs = -1;
      this._state.holdFrames = 0;
      this._disabledReason = null;
      this._copySrcMissKey = '';
    }

    snapshot() {
      return { mode: this.mode, maxHoldMs: this.maxHoldMs, maxHoldFrames: this.maxHoldFrames, active: this.enabled && this._disabledReason === null, disabledReason: this._disabledReason, ...this.stats };
    }

    destroy() {
      this._dropResources(null);
    }
  }

  let _cachedPresentSurfaceConfigureCtx = null;

  function resolveConfigureCanvasContextWithCopySrc() {
    if (
      root &&
      typeof root === 'object' &&
      root.PlayGta6WgpuPresentSurface &&
      typeof root.PlayGta6WgpuPresentSurface.configureCanvasContextWithCopySrc === 'function'
    ) {
      return root.PlayGta6WgpuPresentSurface.configureCanvasContextWithCopySrc;
    }
    if (_cachedPresentSurfaceConfigureCtx !== null) {
      return _cachedPresentSurfaceConfigureCtx || null;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./wgpu_present_surface.js');
        if (mod && typeof mod.configureCanvasContextWithCopySrc === 'function') {
          _cachedPresentSurfaceConfigureCtx = mod.configureCanvasContextWithCopySrc;
          return _cachedPresentSurfaceConfigureCtx;
        }
      } catch (_) {
        // Standalone load without wgpu_present_surface.js.
      }
    }
    _cachedPresentSurfaceConfigureCtx = false;
    return null;
  }

  /**
   * Makes COPY_SRC part of the processor's swapchain usage (or raw GPUCanvasContext when no
   * WgpuSwapchain is attached). Arms `setRequireCopySrc(true)` when supported so resize/format/
   * recovery reconfigures keep COPY_SRC permanently. Returns true when COPY_SRC is active.
   */
  function ensureSwapchainCopySrc(processor) {
    if (!processor || processor._destroyed || processor._deviceLost) return false;
    const sc = processor._swapchain;
    if (sc) {
      if (sc.isDestroyed || sc.isDeviceLost) return false;
      if (typeof sc.setRequireCopySrc === 'function') {
        sc.setRequireCopySrc(true);
      }
      if (typeof sc.ensureCopySrcUsage === 'function') {
        return Boolean(sc.ensureCopySrcUsage());
      }
      if (typeof sc.configure !== 'function' || typeof sc.usage !== 'number') return false;
      if ((sc.usage & GPU_TEXTURE_USAGE_COPY_SRC) !== 0 && sc._explicitUsage != null && (sc._explicitUsage & GPU_TEXTURE_USAGE_COPY_SRC) !== 0) return true;
      sc.configure({ usage: sc.usage | GPU_TEXTURE_USAGE_COPY_SRC });
      return (sc.usage & GPU_TEXTURE_USAGE_COPY_SRC) !== 0;
    }
    const ctx = processor.ctx;
    if (!ctx || typeof ctx.configure !== 'function' || !processor.device) return false;
    const format =
      typeof processor.format === 'string' && processor.format.length > 0
        ? processor.format
        : processor._presentSurface && typeof processor._presentSurface.format === 'string' && processor._presentSurface.format.length > 0
          ? processor._presentSurface.format
          : 'bgra8unorm';
    const alphaMode =
      typeof processor._alphaMode === 'string' && processor._alphaMode.length > 0
        ? processor._alphaMode
        : processor._presentSurface && typeof processor._presentSurface._alphaMode === 'string' && processor._presentSurface._alphaMode.length > 0
          ? processor._presentSurface._alphaMode
          : 'opaque';
    const cfg = { device: processor.device, format, alphaMode };
    const configureCtx = resolveConfigureCanvasContextWithCopySrc();
    if (configureCtx && typeof GPUTextureUsage !== 'undefined') {
      const res = configureCtx(ctx, cfg);
      return Boolean(res && res.copySrcEnabled);
    }
    try {
      ctx.configure({ ...cfg, usage: GPU_TEXTURE_USAGE_RENDER_ATTACHMENT | GPU_TEXTURE_USAGE_COPY_SRC });
      return true;
    } catch (_) {
      ctx.configure({ ...cfg, usage: GPU_TEXTURE_USAGE_RENDER_ATTACHMENT });
      return false;
    }
  }

  /**
   * Installs a PresentPolicy as `processor._presentPolicy` when `config` names a non-`always` mode.
   * `config` is a mode string or `{ mode, maxHoldMs, maxHoldFrames }`.
   */
  function installIfEnabled(processor, config) {
    if (!processor || config === undefined || config === null) return null;
    const cfg = typeof config === 'string' ? { mode: config } : config;
    if (typeof cfg !== 'object' || normalizeMode(cfg.mode) === MODE_ALWAYS) return null;
    const log = typeof processor._logDiagnostic === 'function' ? (level, line) => processor._logDiagnostic(level, line) : null;
    const ensureCopySrc = () => ensureSwapchainCopySrc(processor);
    const policy = new PresentPolicy({ mode: cfg.mode, maxHoldMs: cfg.maxHoldMs, maxHoldFrames: cfg.maxHoldFrames, log, ensureCopySrc });
    processor._presentPolicy = policy;
    if (!processor._destroyed && processor._swapchain && typeof processor._swapchain.setRequireCopySrc === 'function') {
      processor._swapchain.setRequireCopySrc(true);
    }
    try { ensureCopySrc(); } catch (_) { /* raw-context canvases already request COPY_SRC on configure */ }
    if (log) log('info', `[present_policy] mode=${policy.mode} maxHoldMs=${policy.maxHoldMs} maxHoldFrames=${policy.maxHoldFrames}`);
    return policy;
  }

  const api = Object.freeze({
    MODE_ALWAYS,
    MODE_LAST_GOOD,
    MODE_LAST_GOOD_ANY,
    DEFAULT_MAX_HOLD_MS,
    DEFAULT_MAX_HOLD_FRAMES,
    DEFAULT_WINDOW_MS,
    ACTION_CAPTURE,
    ACTION_RESTORE,
    ACTION_PRESENT,
    normalizeMode,
    normalizeMaxHoldMs,
    normalizeMaxHoldFrames,
    activePassWritesSwapchain,
    decideFrameAction,
    ensureSwapchainCopySrc,
    PresentPolicy,
    installIfEnabled,
  });

  if (root && typeof root === 'object') root.PlayGta6PresentPolicy = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
