'use strict';

// Swapchain / OffscreenCanvas configuration, lossless full-resolution resize, present/blit
// pipeline, throttled async swapchain luminance probe, splash/Bink2 frame presentation, and
// GPU->CPU readback helpers extracted from web/workers/wgpu_worker.js (Wave-11 Track 4 / #2309).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPresentSurface) and Node.js CommonJS (module.exports).
// Strictly lossless: never downscales resolution, never caps texture mips, and preserves exact
// sRGB / linear HDR / tonemap / readback fidelity across all WebGPU / Dawn implementations.

(function (root) {
  const OPCODE_READBACK_BUFFER = 39;
  const OPCODE_READBACK_TEXTURE = 40;
  const READBACK_BUFFER_BYTES = 40;
  const READBACK_TEXTURE_BYTES = 72;
  const MAX_PENDING_READBACKS = 256;

  const BUFFER_USAGE_FALLBACK = Object.freeze({
    MAP_READ: 0x0001,
    COPY_DST: 0x0008,
  });

  function resolveOptionalReadbackSibling(globalName, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalName]) return globalThis[globalName];
    try {
      if (typeof importScripts === 'function') {
        importScripts(relPath);
        return (typeof globalThis !== 'undefined' && globalThis[globalName]) || null;
      }
      if (typeof require === 'function') return require(relPath);
    } catch (_) {}
    return null;
  }

  function resolveReadbackStagingPoolModule() {
    return resolveOptionalReadbackSibling('PlayGta6ReadbackStagingPool', './readback_staging_pool.js');
  }

  function resolveReadbackSlabBatcherModule() {
    return resolveOptionalReadbackSibling('PlayGta6ReadbackSlabBatcher', './readback_slab_batcher.js');
  }

  const TEXTURE_USAGE_FALLBACK = Object.freeze({
    COPY_SRC: 0x0001,
    RENDER_ATTACHMENT: 0x0010,
  });

  // W338 / W350: Throttled non-black swapchain luminance probe constants.
  // Samples an 8-strip horizontal grid (<= 64 px wide, bytesPerRow = 256 -> 2048 bytes total,
  // < 0.02 ms) across y = [15%, 35%, 50%, 65%, 80%, 89%, 92%, 95%] spanning center, left,
  // right, and bottom-right bands.
  const SWAPCHAIN_PROBE_DEFAULT_INTERVAL_MS = 250;
  const SWAPCHAIN_PROBE_DEFAULT_TIMEOUT_MS = 5000;
  const SWAPCHAIN_PROBE_STRIP_MAX_WIDTH = 64;
  const SWAPCHAIN_PROBE_BYTES_PER_ROW = 256;
  const SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD = 8;
  const SWAPCHAIN_PROBE_MAX_CONSECUTIVE_ERRORS = 3;
  const SWAPCHAIN_PROBE_STRIPS = Object.freeze([
    Object.freeze({ yFraction: 0.15, xFraction: 0.5 }),
    Object.freeze({ yFraction: 0.35, xFraction: 0.25 }),
    Object.freeze({ yFraction: 0.5, xFraction: 0.5 }),
    Object.freeze({ yFraction: 0.65, xFraction: 0.75 }),
    Object.freeze({ yFraction: 0.8, xFraction: 0.5 }),
    Object.freeze({ yFraction: 0.89, xFraction: 0.9 }),
    Object.freeze({ yFraction: 0.92, xFraction: 0.9 }),
    Object.freeze({ yFraction: 0.95, xFraction: 0.9 }),
  ]);
  const SWAPCHAIN_PROBE_BUFFER_SIZE =
    SWAPCHAIN_PROBE_STRIPS.length * SWAPCHAIN_PROBE_BYTES_PER_ROW;

  const SWAPCHAIN_SRGB_TO_BASE = Object.freeze({
    'bgra8unorm-srgb': 'bgra8unorm',
    'rgba8unorm-srgb': 'rgba8unorm',
  });

  const SWAPCHAIN_BASE_TO_SRGB = Object.freeze({
    bgra8unorm: 'bgra8unorm-srgb',
    rgba8unorm: 'rgba8unorm-srgb',
  });

  const SWAPCHAIN_LINEAR_HDR_FORMATS = new Set(['rgba16float', 'rg11b10ufloat', 'rgba32float']);
  const SWAPCHAIN_SDR_BASE_FORMATS = new Set(['bgra8unorm', 'rgba8unorm']);
  const KNOWN_SWAPCHAIN_FORMAT_TOKENS = Object.freeze(
    new Set([
      'bgra8unorm',
      'rgba8unorm',
      'bgra8unorm-srgb',
      'rgba8unorm-srgb',
      'rgba16float',
      'rg11b10ufloat',
      'rgba32float',
      'rgb10a2unorm',
      'rgba16unorm',
    ])
  );
  const SWAPCHAIN_VIEW_FORMAT_DESCS = Object.freeze({
    'bgra8unorm-srgb': Object.freeze({ format: 'bgra8unorm-srgb' }),
    'rgba8unorm-srgb': Object.freeze({ format: 'rgba8unorm-srgb' }),
  });
  const SWAPCHAIN_VIEW_FORMAT_ARRAYS = Object.freeze({
    'bgra8unorm-srgb': Object.freeze(['bgra8unorm-srgb']),
    'rgba8unorm-srgb': Object.freeze(['rgba8unorm-srgb']),
  });
  const EMPTY_OBJ = Object.freeze({});

  const ERR_WS_RE = /[\r\n\t]+/g;
  const ERR_CTRL_RE = /[\x00-\x1F\x7F]+/g;
  const ERR_FILE_URL_RE = /\bfile:\/\/[^\s"'`<>)\]]+/gi;
  const ERR_UNC_PATH_RE = /\\\\[^\s\\"'`<>)\]]+\\[^\s"'`<>)\]]+/g;
  const ERR_QUOTED_WIN_PATH_RE = /(["'`])[A-Za-z]:[\\\/][^"'`\r\n]+\1/g;
  const ERR_WIN_PATH_RE = /\b[A-Za-z]:[\\\/][^\s"'`<>)\],;]+/g;
  const ERR_QUOTED_UNIX_PATH_RE =
    /(["'`])\/(?:Users|home|var|tmp|private|etc|opt|usr|Volumes|mnt|root|Library|Applications|System)\/[^"'`\r\n]+\1/gi;
  const ERR_UNIX_PATH_RE = /(^|[\s"'`(\[=,:])\/(?:[A-Za-z0-9._-]+\/)+[A-Za-z0-9._~+-]+/g;
  const ERR_MULTI_WS_RE = /\s{2,}/g;
  const BLOCK_COMPRESSED_FORMAT_RE = /^(?:bc|etc2|eac|astc)/;

  const BINK_ENCODER_DESC = Object.freeze({
    label: 'playgta6-wgpu-worker-bink-encoder',
  });

  let _cachedSplashPixelFn = null;
  let _splashPixelFnLookupAttempted = false;

  function toNonNegativeInt(value, fallback = 0) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      return fallback;
    }
    return Math.floor(value);
  }

  function defaultNowMs() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  function defaultSafeDestroy(resource) {
    if (resource && typeof resource.destroy === 'function') {
      try {
        resource.destroy();
      } catch (_) {
        // Ignore teardown errors on already-destroyed or lost GPU resources.
      }
    }
  }

  function sanitizeSimpleErrorDetail(err) {
    if (err === null || err === undefined) {
      return '';
    }
    const raw =
      typeof err === 'string'
        ? err
        : err && typeof err.message === 'string'
          ? err.message
          : String(err);
    let msg = raw.replace(ERR_WS_RE, ' ').replace(ERR_CTRL_RE, '');
    msg = msg.replace(ERR_FILE_URL_RE, '<path>');
    msg = msg.replace(ERR_UNC_PATH_RE, '<path>');
    msg = msg.replace(ERR_QUOTED_WIN_PATH_RE, '$1<path>$1');
    msg = msg.replace(ERR_WIN_PATH_RE, '<path>');
    msg = msg.replace(ERR_QUOTED_UNIX_PATH_RE, '$1<path>$1');
    msg = msg.replace(ERR_UNIX_PATH_RE, '$1<path>');
    msg = msg.replace(ERR_MULTI_WS_RE, ' ').trim();
    if (msg.length > 512) {
      msg = `${msg.slice(0, 509)}...`;
    }
    return msg;
  }

  let _cachedCopySrcUsageWith = -1;
  let _cachedCopySrcUsageRender = -1;
  let _cachedCopySrcUsageObj = null;

  function resolveSwapchainCopySrcUsage() {
    if (
      typeof GPUTextureUsage !== 'undefined' &&
      typeof GPUTextureUsage.RENDER_ATTACHMENT === 'number' &&
      typeof GPUTextureUsage.COPY_SRC === 'number'
    ) {
      const renderOnly = GPUTextureUsage.RENDER_ATTACHMENT;
      const withCopySrc = renderOnly | GPUTextureUsage.COPY_SRC;
      if (
        _cachedCopySrcUsageObj === null ||
        _cachedCopySrcUsageWith !== withCopySrc ||
        _cachedCopySrcUsageRender !== renderOnly
      ) {
        _cachedCopySrcUsageWith = withCopySrc;
        _cachedCopySrcUsageRender = renderOnly;
        _cachedCopySrcUsageObj = Object.freeze({ withCopySrc, renderOnly });
      }
      return _cachedCopySrcUsageObj;
    }
    return null;
  }

  function normalizeSwapchainAlphaMode(alphaMode) {
    if (typeof alphaMode === 'string') {
      const lower = alphaMode.trim().toLowerCase();
      if (lower === 'premultiplied' || lower === 'opaque') {
        return lower;
      }
    }
    return 'opaque';
  }

  function normalizeSwapchainToneMapMode(mode) {
    if (mode === undefined || mode === null || mode === '' || mode === 'auto') {
      return null;
    }
    if (typeof mode === 'string') {
      const lower = mode.trim().toLowerCase();
      if (lower === 'none' || lower === 'passthrough') {
        return 'none';
      }
      if (lower === 'reinhard' || lower === 'aces') {
        return lower;
      }
    }
    return null;
  }

  function normalizeSwapchainHdrMode(mode, defaultMode = 'auto') {
    if (typeof mode === 'string') {
      const lower = mode.trim().toLowerCase();
      if (lower === 'extended' || lower === 'sdr-tonemap' || lower === 'auto') {
        return lower;
      }
    }
    return defaultMode;
  }

  function normalizeSwapchainExposure(value, fallback = 1.0) {
    return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : fallback;
  }

  const SWAPCHAIN_FORMAT_TOKEN_RE = /^[a-z0-9][a-z0-9-]{0,31}$/;

  function sanitizeSwapchainFormatToken(raw) {
    if (typeof raw !== 'string') {
      return null;
    }
    if (KNOWN_SWAPCHAIN_FORMAT_TOKENS.has(raw)) {
      return raw;
    }
    const token = raw.trim().toLowerCase();
    if (token.length === 0 || !SWAPCHAIN_FORMAT_TOKEN_RE.test(token)) {
      return null;
    }
    return token;
  }

  function normalizeWgpuDisplayBounds(raw, fallbackDpr = 1) {
    if (raw === null || raw === undefined) {
      return null;
    }
    if (typeof raw !== 'object') {
      throw new TypeError('displayBounds must be an object or null');
    }
    const posNum = (v) => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : null);
    const rawDpr =
      posNum(raw.devicePixelRatio) ?? posNum(raw.dpr) ?? posNum(fallbackDpr) ?? 1;
    const maxDim =
      posNum(raw.maxTextureDimension2D) !== null && Math.floor(raw.maxTextureDimension2D) >= 1
        ? Math.floor(raw.maxTextureDimension2D)
        : null;

    let maxW = null;
    let maxH = null;
    let screenW = null;
    let screenH = null;

    const explicitMaxW = posNum(raw.maxDisplayWidth);
    const explicitMaxH = posNum(raw.maxDisplayHeight);
    const explicitScreenW = posNum(raw.screenWidth);
    const explicitScreenH = posNum(raw.screenHeight);
    const explicitW = posNum(raw.width);
    const explicitH = posNum(raw.height);

    if (explicitMaxW !== null && explicitMaxH !== null) {
      maxW = Math.max(1, Math.round(explicitMaxW));
      maxH = Math.max(1, Math.round(explicitMaxH));
      screenW = explicitScreenW !== null ? explicitScreenW : Math.max(1, Math.round(maxW / rawDpr));
      screenH = explicitScreenH !== null ? explicitScreenH : Math.max(1, Math.round(maxH / rawDpr));
    } else if (explicitScreenW !== null && explicitScreenH !== null) {
      screenW = explicitScreenW;
      screenH = explicitScreenH;
      maxW = Math.max(1, Math.round(screenW * rawDpr));
      maxH = Math.max(1, Math.round(screenH * rawDpr));
    } else if (explicitW !== null && explicitH !== null) {
      maxW = Math.max(1, Math.round(explicitW));
      maxH = Math.max(1, Math.round(explicitH));
      screenW = Math.max(1, Math.round(maxW / rawDpr));
      screenH = Math.max(1, Math.round(maxH / rawDpr));
    } else {
      throw new RangeError(
        'displayBounds must provide positive maxDisplayWidth/maxDisplayHeight, screenWidth/screenHeight, or width/height'
      );
    }

    let clampedToMaxTextureDimension = Boolean(raw.clampedToMaxTextureDimension);
    if (maxDim !== null) {
      if (maxW > maxDim) {
        maxW = maxDim;
        clampedToMaxTextureDimension = true;
      }
      if (maxH > maxDim) {
        maxH = maxDim;
        clampedToMaxTextureDimension = true;
      }
    }

    return Object.freeze({
      width: maxW,
      height: maxH,
      maxDisplayWidth: maxW,
      maxDisplayHeight: maxH,
      screenWidth: screenW,
      screenHeight: screenH,
      devicePixelRatio: rawDpr,
      maxTextureDimension2D: maxDim,
      clampedToMaxTextureDimension,
    });
  }

  function configureCanvasContextWithCopySrc(ctx, baseConfig) {
    if (!ctx || typeof ctx.configure !== 'function') {
      return { configured: false, copySrcEnabled: false };
    }
    const usageSpec = resolveSwapchainCopySrcUsage();
    if (!usageSpec) {
      ctx.configure(baseConfig);
      return { configured: true, copySrcEnabled: false };
    }
    const copySrcBit = usageSpec.withCopySrc ^ usageSpec.renderOnly;
    if (baseConfig && typeof baseConfig.usage === 'number') {
      const baseUsage = baseConfig.usage;
      if ((baseUsage & copySrcBit) !== 0) {
        ctx.configure(baseConfig);
        return { configured: true, copySrcEnabled: true };
      }
      try {
        ctx.configure({ ...baseConfig, usage: baseUsage | copySrcBit });
        return { configured: true, copySrcEnabled: true };
      } catch (_) {
        ctx.configure(baseConfig);
        return { configured: true, copySrcEnabled: false };
      }
    }
    if (baseConfig && baseConfig.usage !== undefined) {
      ctx.configure(baseConfig);
      return { configured: true, copySrcEnabled: false };
    }
    try {
      ctx.configure({ ...baseConfig, usage: usageSpec.withCopySrc });
      return { configured: true, copySrcEnabled: true };
    } catch (_) {
      ctx.configure({ ...baseConfig, usage: usageSpec.renderOnly });
      return { configured: true, copySrcEnabled: false };
    }
  }

  function configureCanvasContextWithViewFormats(ctx, baseConfig) {
    if (!ctx || typeof ctx.configure !== 'function') {
      return { configured: false, copySrcEnabled: false, viewFormatsApplied: false };
    }
    const cfg = baseConfig && typeof baseConfig === 'object' ? baseConfig : {};
    const explicitViews = Array.isArray(cfg.viewFormats) && cfg.viewFormats.length > 0;
    const srgbSibling =
      !explicitViews && typeof cfg.format === 'string' ? SWAPCHAIN_BASE_TO_SRGB[cfg.format] : null;
    if (explicitViews || srgbSibling) {
      const withViews = explicitViews
        ? cfg
        : { ...cfg, viewFormats: SWAPCHAIN_VIEW_FORMAT_ARRAYS[srgbSibling] || [srgbSibling] };
      try {
        const res = configureCanvasContextWithCopySrc(ctx, withViews);
        return { ...res, viewFormatsApplied: true };
      } catch (_) {
        const { viewFormats: _ignored, ...withoutViews } = cfg;
        const res = configureCanvasContextWithCopySrc(ctx, withoutViews);
        return { ...res, viewFormatsApplied: false };
      }
    }
    const res = configureCanvasContextWithCopySrc(ctx, cfg);
    return { ...res, viewFormatsApplied: false };
  }

  function configureSwapchainWithCopySrc(targetSwapchain, config) {
    if (!targetSwapchain || typeof targetSwapchain.configure !== 'function') {
      return { copySrcEnabled: false };
    }
    const usageSpec = resolveSwapchainCopySrcUsage();
    if (!usageSpec) {
      targetSwapchain.configure(config);
      return { copySrcEnabled: false };
    }
    const copySrcBit = usageSpec.withCopySrc ^ usageSpec.renderOnly;
    if (config && typeof config.usage === 'number') {
      const baseUsage = config.usage;
      if ((baseUsage & copySrcBit) !== 0) {
        targetSwapchain.configure(config);
        return { copySrcEnabled: true };
      }
      try {
        targetSwapchain.configure({ ...config, usage: baseUsage | copySrcBit });
        return { copySrcEnabled: true };
      } catch (_) {
        targetSwapchain.configure(config);
        return { copySrcEnabled: false };
      }
    }
    if (config && config.usage !== undefined) {
      targetSwapchain.configure(config);
      return { copySrcEnabled: false };
    }
    try {
      targetSwapchain.configure({ ...config, usage: usageSpec.withCopySrc });
      return { copySrcEnabled: true };
    } catch (_) {
      targetSwapchain.configure({ ...config, usage: usageSpec.renderOnly });
      return { copySrcEnabled: false };
    }
  }

  function normalizeSplashPixelFormat(format, payload) {
    if (typeof format === 'string' && format.trim().length > 0) {
      const key = format.trim().toLowerCase();
      if (key === 'rgba8' || key === 'rgba' || key === 'rgba8unorm') {
        return 'rgba8';
      }
      if (key === 'yuv420p' || key === 'yuv420') {
        return 'yuv420p';
      }
      if (key === 'yuva420p' || key === 'yuva420') {
        return 'yuva420p';
      }
      if (key === 'nv12') {
        return 'nv12';
      }
      return key;
    }
    const planes = payload && payload.planes && typeof payload.planes === 'object' ? payload.planes : null;
    const hasNv12 =
      (planes && planes.y !== undefined && planes.uv !== undefined && planes.u === undefined && planes.v === undefined) ||
      (payload && payload.y !== undefined && payload.uv !== undefined && payload.u === undefined && payload.v === undefined);
    if (hasNv12) {
      return 'nv12';
    }
    const hasYuv =
      (planes && (planes.y !== undefined || planes.u !== undefined || planes.v !== undefined)) ||
      (payload && (payload.y !== undefined || payload.u !== undefined || payload.v !== undefined));
    if (hasYuv) {
      const hasAlpha =
        (planes && planes.a !== undefined && planes.a !== null) ||
        (payload && payload.a !== undefined && payload.a !== null);
      return hasAlpha ? 'yuva420p' : 'yuv420p';
    }
    return 'rgba8';
  }

  function normalizeBinkChromaOrderInput(value) {
    if (typeof value !== 'string') {
      return null;
    }
    const trimmed = value.trim().toLowerCase();
    return trimmed.length > 0 ? trimmed : null;
  }

  function normalizeBinkLoadOpInput(value) {
    if (typeof value !== 'string') {
      return null;
    }
    const trimmed = value.trim().toLowerCase();
    return trimmed.length > 0 ? trimmed : null;
  }

  function pickPositiveIntDim(v) {
    if (typeof v === 'number' && Number.isFinite(v)) {
      const floored = Math.floor(v);
      if (floored >= 1) {
        return floored;
      }
    }
    return 0;
  }

  function buildMergedBinkPresenterOptions(baseOptions, extraOptions) {
    const merged = {};
    if (baseOptions && typeof baseOptions === 'object') {
      Object.assign(merged, baseOptions);
    }
    if (extraOptions && typeof extraOptions === 'object') {
      Object.assign(merged, extraOptions);
    }
    if (merged.enableTripleBuffering === undefined) {
      merged.enableTripleBuffering = true;
    }
    if (merged.allowUnalignedDirectUpload === undefined) {
      merged.allowUnalignedDirectUpload = true;
    }
    if (merged.chromaOrder !== undefined && merged.chromaOrder !== null) {
      const norm = normalizeBinkChromaOrderInput(merged.chromaOrder);
      if (norm === 'yuv' || norm === 'yvu') {
        merged.chromaOrder = norm;
      }
    }
    if (merged.loadOp !== undefined && merged.loadOp !== null) {
      const norm = normalizeBinkLoadOpInput(merged.loadOp);
      if (norm === 'clear' || norm === 'load') {
        merged.loadOp = norm;
      }
    }
    return merged;
  }

  function resolveHasVisibleNonBlackPixelsFn() {
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6SplashFrameBridge &&
      typeof globalThis.PlayGta6SplashFrameBridge.hasVisibleNonBlackPixels === 'function'
    ) {
      return globalThis.PlayGta6SplashFrameBridge.hasVisibleNonBlackPixels;
    }
    if (_splashPixelFnLookupAttempted) {
      return _cachedSplashPixelFn;
    }
    _splashPixelFnLookupAttempted = true;
    if (typeof require === 'function') {
      try {
        const mod = require('./splash_frame_bridge.js');
        if (mod && typeof mod.hasVisibleNonBlackPixels === 'function') {
          _cachedSplashPixelFn = mod.hasVisibleNonBlackPixels;
          return _cachedSplashPixelFn;
        }
      } catch (_) {
        // Optional helper unavailable.
      }
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./splash_frame_bridge.js');
      } catch (_) {
        // Optional helper unavailable in worker environment.
      }
      if (
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6SplashFrameBridge &&
        typeof globalThis.PlayGta6SplashFrameBridge.hasVisibleNonBlackPixels === 'function'
      ) {
        _cachedSplashPixelFn = globalThis.PlayGta6SplashFrameBridge.hasVisibleNonBlackPixels;
        return _cachedSplashPixelFn;
      }
    }
    return null;
  }

  function isExternalImageLike(obj) {
    if (!obj || typeof obj !== 'object') {
      return false;
    }
    if (typeof ImageBitmap !== 'undefined' && obj instanceof ImageBitmap) {
      return true;
    }
    if (
      typeof obj.close === 'function' &&
      typeof obj.width === 'number' &&
      typeof obj.height === 'number' &&
      obj.planes === undefined &&
      obj.rgba === undefined &&
      obj.y === undefined
    ) {
      return true;
    }
    return false;
  }

  function readU64AsNumber(view, offset) {
    return Number(view.getBigUint64(offset, true));
  }

  /** Decodes a read-back payload; null when it is truncated. */
  function decodeReadbackPayload(opcode, view, payloadOffset, payloadBytes) {
    if (opcode === OPCODE_READBACK_BUFFER) {
      if (payloadBytes < READBACK_BUFFER_BYTES) return null;
      return {
        kind: 'buffer',
        seq: view.getUint32(payloadOffset, true),
        bufferId: view.getUint32(payloadOffset + 4, true),
        srcOffset: readU64AsNumber(view, payloadOffset + 8),
        size: readU64AsNumber(view, payloadOffset + 16),
        dstAddr: readU64AsNumber(view, payloadOffset + 24),
        doneAddr: readU64AsNumber(view, payloadOffset + 32),
      };
    }
    if (opcode === OPCODE_READBACK_TEXTURE) {
      if (payloadBytes < READBACK_TEXTURE_BYTES) return null;
      const u32 = (i) => view.getUint32(payloadOffset + 4 * i, true);
      return {
        kind: 'texture',
        seq: u32(0),
        textureId: u32(1),
        mipLevel: u32(2),
        originX: u32(3),
        originY: u32(4),
        originZ: u32(5),
        width: u32(6),
        height: u32(7),
        depthOrLayers: u32(8),
        bytesPerRow: u32(9),
        rowsPerImage: u32(10),
        dstAddr: readU64AsNumber(view, payloadOffset + 48),
        doneAddr: readU64AsNumber(view, payloadOffset + 56),
        size: readU64AsNumber(view, payloadOffset + 64),
      };
    }
    return null;
  }

  /**
   * Staging layout of a read-back: the bytes the GPU copy writes, and for textures the rows
   * (WebGPU wants 256-byte aligned rows; the guest footprint has its own pitch).
   * `rowBytes` is the width of one row of texel blocks (the dst_size of the last row).
   */
  function readbackStagingLayout(req, blockHeight = 1) {
    if (req.kind === 'buffer') {
      const start = req.srcOffset - (req.srcOffset % 4);
      const end = req.srcOffset + req.size;
      const alignedEnd = end + ((4 - (end % 4)) % 4);
      return { copyOffset: start, skip: req.srcOffset - start, stagingSize: Math.max(4, alignedEnd - start) };
    }
    const bh = Math.max(1, blockHeight | 0);
    const rows = Math.max(1, Math.ceil(req.height / bh));
    const depth = Math.max(1, req.depthOrLayers);
    const pitch = req.bytesPerRow;
    const rowBytes = req.size - ((depth - 1) * req.rowsPerImage + (rows - 1)) * pitch;
    const stagingRow = Math.ceil(Math.max(1, rowBytes) / 256) * 256;
    return {
      rows,
      depth,
      rowBytes,
      stagingRow,
      stagingRowsPerImage: rows,
      stagingSize: stagingRow * rows * depth,
    };
  }

  /** Repacks mapped staging bytes into the guest layout: returns [{ offset, bytes }] pieces. */
  function readbackPieces(req, layout, mapped) {
    if (req.kind === 'buffer') {
      return [{ offset: 0, bytes: mapped.subarray(layout.skip, layout.skip + req.size) }];
    }
    const pieces = [];
    if (!(layout.rowBytes > 0) || layout.rowBytes > req.bytesPerRow) return pieces;
    for (let z = 0; z < layout.depth; z += 1) {
      for (let r = 0; r < layout.rows; r += 1) {
        const src = (z * layout.stagingRowsPerImage + r) * layout.stagingRow;
        const dst = (z * req.rowsPerImage + r) * req.bytesPerRow;
        if (dst + layout.rowBytes > req.size) return pieces;
        pieces.push({ offset: dst, bytes: mapped.subarray(src, src + layout.rowBytes) });
      }
    }
    return pieces;
  }

  // #2419: the runtime's ReadbackGate::DoneBlock at req.doneAddr: u32 count, magic, slot count,
  // reports-seq flag, then the per-seq slots. The gate matches completions by seq, not by count.
  const READBACK_DONE_SEQ_MAGIC = 0x51534252;

  /** Stores req.seq in its DoneBlock slot (before the count is bumped). No-op for a bare counter. */
  function reportReadbackSeq(memory, req, shared) {
    if (!(req.doneAddr + 16 <= memory.byteLength)) return;
    const head = new Uint32Array(memory, req.doneAddr, 4);
    const slots = head[2];
    if (head[1] !== READBACK_DONE_SEQ_MAGIC || !(slots > 0) || slots > 65536 || (slots & (slots - 1)) !== 0) return;
    const slotAddr = req.doneAddr + 16 + ((req.seq >>> 0) & (slots - 1)) * 4;
    if (slotAddr + 4 > memory.byteLength) return;
    const slot = new Uint32Array(memory, slotAddr, 1);
    if (shared) {
      Atomics.store(head, 3, 1);
      Atomics.store(slot, 0, req.seq >>> 0);
    } else {
      head[3] = 1;
      slot[0] = req.seq >>> 0;
    }
  }

  /**
   * Writes the pieces into `memory` (the runtime's SharedArrayBuffer / ArrayBuffer) at req.dstAddr,
   * then reports req.seq done and increments the u32 completion counter at req.doneAddr. `pieces`
   * may be null (failed copy: still reported done). Call once per request, only when nothing can
   * write req.dstAddr for it afterwards. Returns true when the bytes were written.
   */
  function deliverReadback(memory, req, pieces) {
    if (!memory || typeof memory.byteLength !== 'number') return false;
    let written = false;
    if (pieces && req.dstAddr + req.size <= memory.byteLength) {
      const dst = new Uint8Array(memory, req.dstAddr, req.size);
      for (const piece of pieces) {
        dst.set(piece.bytes, piece.offset);
      }
      written = true;
    }
    if (req.doneAddr % 4 === 0 && req.doneAddr + 4 <= memory.byteLength) {
      const counter = new Uint32Array(memory, req.doneAddr, 1);
      const shared = typeof SharedArrayBuffer !== 'undefined' && memory instanceof SharedArrayBuffer;
      reportReadbackSeq(memory, req, shared);
      if (shared) {
        Atomics.add(counter, 0, 1);
        Atomics.notify(new Int32Array(memory, req.doneAddr, 1), 0);
      } else {
        counter[0] += 1;
      }
    }
    return written;
  }

  function textureFormatBlockHeight(format) {
    return typeof format === 'string' && BLOCK_COMPRESSED_FORMAT_RE.test(format) ? 4 : 1;
  }

  const _swapchainTelemetryStatsScratch = {
    viewFormats: [],
    displayBounds: null,
  };

  /**
   * W121: sanitized swapchain format and W112 offscreen blit-fallback counters.
   * Pass an optional pre-allocated `out` object for zero-allocation 60 Hz telemetry ticks.
   *
   * @param {object | null | undefined} processor
   * @param {object | null | undefined} [stats]
   * @param {object | null} [out]
   * @returns {{ swapchainFormat: string | null, canvasFormat: string | null, usesBlitFallback: boolean, blitCount: number }}
   */
  function resolveSwapchainTelemetry(processor, stats, out = null) {
    let raw = null;
    let usedScratch = false;
    try {
      const swap =
        (processor && processor.swapchain) ||
        (processor && processor._swapchain) ||
        null;
      if (swap && typeof swap.getStats === 'function') {
        if (out && typeof out === 'object') {
          _swapchainTelemetryStatsScratch.swapchainFormat = undefined;
          _swapchainTelemetryStatsScratch.streamFormat = undefined;
          _swapchainTelemetryStatsScratch.canvasFormat = undefined;
          _swapchainTelemetryStatsScratch.format = undefined;
          _swapchainTelemetryStatsScratch.usesBlitFallback = undefined;
          _swapchainTelemetryStatsScratch.blitCount = undefined;
          raw = swap.getStats(_swapchainTelemetryStatsScratch);
          usedScratch = true;
        } else {
          raw = swap.getStats();
        }
      } else if (swap && typeof swap === 'object') {
        raw = swap;
      }
    } catch (_) {
      raw = null;
    }
    if (!raw || typeof raw !== 'object') {
      if (stats && stats.swapchainStats && typeof stats.swapchainStats === 'object') {
        raw = stats.swapchainStats;
      } else if (stats && stats.swapchain && typeof stats.swapchain === 'object') {
        raw = stats.swapchain;
      }
    }
    const src = raw && typeof raw === 'object' ? raw : EMPTY_OBJ;
    const swapchainFormat = sanitizeSwapchainFormatToken(
      (processor && processor._swapchainViewFormat && processor._streamSwapchainFormat) ||
        src.swapchainFormat ||
        src.streamFormat ||
        src.format ||
        (stats && stats.swapchainFormat) ||
        (processor && processor._streamSwapchainFormat) ||
        (processor && processor.format) ||
        null
    );
    const canvasFormat = sanitizeSwapchainFormatToken(
      src.canvasFormat ||
        src.format ||
        (processor && processor.format) ||
        swapchainFormat ||
        null
    );
    const usesBlitFallback = Boolean(
      src.usesBlitFallback === true ||
        (stats && stats.usesBlitFallback === true)
    );
    const blitCount = toNonNegativeInt(
      src.blitCount !== undefined
        ? src.blitCount
        : stats && stats.blitCount,
      0
    );
    if (usedScratch) {
      _swapchainTelemetryStatsScratch.viewFormats.length = 0;
      _swapchainTelemetryStatsScratch.displayBounds = null;
    }
    if (out && typeof out === 'object') {
      out.swapchainFormat = swapchainFormat;
      out.canvasFormat = canvasFormat;
      out.usesBlitFallback = usesBlitFallback;
      out.blitCount = blitCount;
      return out;
    }
    return {
      swapchainFormat,
      canvasFormat,
      usesBlitFallback,
      blitCount,
    };
  }

  /**
   * Cohesive swapchain / OffscreenCanvas present-surface controller extracted from
   * `web/workers/wgpu_worker.js`.
   *
   * Supports both:
   * 1. Standalone usage (`new WgpuPresentSurface({ device, ctx, canvas, swapchain, ... })`)
   *    with `configure()`, `resize()`, `acquirePresentTarget()`, `encodeBlitIfNeeded()`,
   *    `setSwapchainFormat()`, `setSwapchainToneMapOptions()`, `resetForDeviceLoss()`, and `destroy()`.
   * 2. Worker-hosted delegation (`WgpuCommandProcessor` passes itself as `host` so every
   *    existing processor property, telemetry field, and test invariant stays 100% exact).
   */
  class WgpuPresentSurface {
    constructor(options = {}) {
      if (options !== undefined && options !== null && typeof options !== 'object') {
        throw new TypeError('WgpuPresentSurface options must be an object');
      }
      const opts = options || {};
      this.device = opts.device || null;
      this.ctx = opts.ctx || opts.context || null;
      this.canvas = opts.canvas || (this.ctx && this.ctx.canvas) || null;
      this.format = opts.format || 'bgra8unorm';
      this._preferredSdrCanvasFormat = SWAPCHAIN_SDR_BASE_FORMATS.has(this.format)
        ? this.format
        : 'bgra8unorm';
      this._streamSwapchainFormat = null;
      this._swapchainViewFormat = null;
      this._alphaMode = normalizeSwapchainAlphaMode(opts.alphaMode);
      this._swapchainHdrMode = normalizeSwapchainHdrMode(opts.hdrMode, 'auto');
      this._directSrgbView = Boolean(opts.directSrgbView === true);
      this._swapchainToneMapMode = normalizeSwapchainToneMapMode(opts.toneMapMode);
      this._swapchainExposure = normalizeSwapchainExposure(opts.exposure, 1.0);
      this._swapchainApplySrgbEncode =
        typeof opts.applySrgbEncode === 'boolean' ? opts.applySrgbEncode : null;
      this._swapchainRgb10a2Transfer = opts.rgb10a2Transfer === 'linear' ? 'linear' : 'sdr';
      this._activeToneMapMode = 'none';
      this._activeApplySrgbEncode = false;
      this._swapchain = opts.swapchain || null;
      this._ownsSwapchain = Boolean(opts.ownsSwapchain === true);
      this._viewportWidth = pickPositiveIntDim(opts.width) || pickPositiveIntDim(this.canvas && this.canvas.width);
      this._viewportHeight = pickPositiveIntDim(opts.height) || pickPositiveIntDim(this.canvas && this.canvas.height);
      this._displayBounds = null;
      this._destroyed = false;
      this._configured = false;
      this._copySrcEnabled = false;
      this._resizeCount = 0;
      this._blitCount = 0;

      // Standalone-safe scratch state (used when WgpuPresentSurface runs without a processor host).
      this._lumaProbeScratch = {
        visible: false,
        maxLuma: 0,
        visiblePixels: 0,
        sampledPixels: 0,
      };
      this._probeCopyOriginScratch = { x: 0, y: 0, z: 0 };
      this._probeCopySrcScratch = {
        texture: null,
        mipLevel: 0,
        origin: this._probeCopyOriginScratch,
      };
      this._probeCopyDstScratch = {
        buffer: null,
        offset: 0,
        bytesPerRow: SWAPCHAIN_PROBE_BYTES_PER_ROW,
        rowsPerImage: 1,
      };
      this._probeCopySizeScratch = {
        width: 1,
        height: 1,
        depthOrArrayLayers: 1,
      };
      this._splashTargetSizeScratch = { width: 1280, height: 720 };
      this._binkDirectPresentOptsScratch = {
        loadOp: undefined,
        clearColor: undefined,
        opacity: undefined,
      };
      this._splashPlanesScratch = {
        rgba: undefined,
        y: undefined,
        u: undefined,
        v: undefined,
        cr: undefined,
        cb: undefined,
        a: undefined,
        uv: undefined,
      };
      this._splashRawFrameDescScratch = {
        width: 0,
        height: 0,
        format: 'rgba8',
        planes: this._splashPlanesScratch,
        timestampMs: undefined,
        colorSpace: undefined,
        colorRange: undefined,
        chromaOrder: undefined,
        loadOp: undefined,
        source: undefined,
        frameIndex: undefined,
        yStride: undefined,
        uvStride: undefined,
        uStride: undefined,
        vStride: undefined,
        aStride: undefined,
        strideBytes: undefined,
        zeroCopy: undefined,
        out: null,
      };
      this._splashPushOutScratch = {
        queueDepth: 0,
        droppedFrames: 0,
        droppedStaleFrames: 0,
        frameIndex: 0,
        chromaOrder: null,
        loadOp: null,
        zeroCopy: false,
      };
      this._splashExtOptsScratch = {
        width: undefined,
        height: undefined,
        timestampMs: undefined,
        frameIndex: undefined,
        loadOp: undefined,
      };
      this._splashDiagOptsScratch = {
        timestampMs: undefined,
        loadOp: undefined,
      };
      this._splashRenderOutScratch = {};
      this._splashRenderOptsScratch = {
        out: this._splashRenderOutScratch,
      };
      this._binkNv12UploadScratch = {
        y: null,
        uv: null,
        width: 0,
        height: 0,
        yStride: undefined,
        uvStride: undefined,
        colorSpace: undefined,
        colorRange: undefined,
        chromaOrder: undefined,
      };
      this._binkYuvUploadScratch = {
        y: null,
        u: null,
        v: null,
        a: undefined,
        width: 0,
        height: 0,
        yStride: undefined,
        uvStride: undefined,
        uStride: undefined,
        vStride: undefined,
        aStride: undefined,
        colorSpace: undefined,
        colorRange: undefined,
        chromaOrder: undefined,
      };
      this._viewFormatDescScratch = { format: '' };
      this._probeOptsScratch = {
        minVisibleLuma: SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD,
        minVisiblePixels: 4,
        earlyExit: false,
        out: this._lumaProbeScratch,
      };
      this._swapchainProbeBuffer = null;
      this._swapchainProbeBufferDevice = null;
      this._swapchainProbeSupported = null;
      this._swapchainProbeInFlight = false;
      this._swapchainProbeLastStartMs = -Infinity;
      this._swapchainProbeCount = 0;
      this._swapchainProbeErrorCount = 0;
      this._swapchainProbeConsecutiveErrors = 0;
      this._swapchainProbeFallbackWarned = false;
      this._swapchainProbeGeneration = 0;
      this._swapchainProbeTimeoutTimer = null;
      this._swapchainProbeTimeoutCount = 0;
      this._swapchainProbeTimeoutMs = SWAPCHAIN_PROBE_DEFAULT_TIMEOUT_MS;
      this._minVisibleLuma = SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD;
      this._minVisiblePixels = 4;
      this._recordedReadbacks = [];
      this.readbackStats = { requested: 0, delivered: 0, failed: 0, bytes: 0 };
    }

    get isDestroyed() {
      return this._destroyed;
    }

    get width() {
      return this._viewportWidth;
    }

    get height() {
      return this._viewportHeight;
    }

    get swapchain() {
      return this._swapchain;
    }

    /**
     * Configure the swapchain or OffscreenCanvas WebGPU context at lossless native resolution.
     *
     * @param {{
     *   device?: GPUDevice,
     *   ctx?: GPUCanvasContext,
     *   canvas?: HTMLCanvasElement | OffscreenCanvas,
     *   swapchain?: object,
     *   width?: number,
     *   height?: number,
     *   devicePixelRatio?: number,
     *   format?: string,
     *   alphaMode?: string,
     *   viewFormats?: string[],
     *   usage?: number,
     * }} [opts]
     */
    configure(opts = {}) {
      if (this._destroyed) {
        throw new Error('WgpuPresentSurface has been destroyed');
      }
      const o = opts && typeof opts === 'object' ? opts : {};
      if (o.device) this.device = o.device;
      if (o.ctx) this.ctx = o.ctx;
      if (o.canvas) this.canvas = o.canvas;
      if (o.swapchain) this._swapchain = o.swapchain;
      if (typeof o.format === 'string' && o.format.length > 0) {
        this.format = o.format;
        if (SWAPCHAIN_SDR_BASE_FORMATS.has(this.format)) {
          this._preferredSdrCanvasFormat = this.format;
        }
      }
      if (o.alphaMode !== undefined) {
        this._alphaMode = normalizeSwapchainAlphaMode(o.alphaMode);
      }

      const w = pickPositiveIntDim(o.width) || this._viewportWidth;
      const h = pickPositiveIntDim(o.height) || this._viewportHeight;
      if (w > 0) this._viewportWidth = w;
      if (h > 0) this._viewportHeight = h;

      // Lossless native resolution: set exact pixel dimensions on OffscreenCanvas without downscaling.
      if (this.canvas && typeof this.canvas === 'object') {
        if (this._viewportWidth > 0 && this.canvas.width !== this._viewportWidth) {
          this.canvas.width = this._viewportWidth;
        }
        if (this._viewportHeight > 0 && this.canvas.height !== this._viewportHeight) {
          this.canvas.height = this._viewportHeight;
        }
      }

      const activeSwapchain =
        this._swapchain && !this._swapchain.isDestroyed ? this._swapchain : null;
      if (activeSwapchain && typeof activeSwapchain.configure === 'function') {
        const swapCfg = {
          width: this._viewportWidth || 1280,
          height: this._viewportHeight || 720,
          devicePixelRatio: o.devicePixelRatio || 1,
          format: this.format,
        };
        if (o.alphaMode !== undefined) {
          swapCfg.alphaMode = this._alphaMode;
        }
        if (Array.isArray(o.viewFormats) && o.viewFormats.length > 0) {
          swapCfg.viewFormats = o.viewFormats;
        }
        if (o.usage !== undefined) {
          swapCfg.usage = o.usage;
        }
        const res = configureSwapchainWithCopySrc(activeSwapchain, swapCfg);
        this._configured = true;
        this._copySrcEnabled = Boolean(res.copySrcEnabled);
        return {
          configured: true,
          copySrcEnabled: this._copySrcEnabled,
          viewFormatsApplied: Boolean(
            swapCfg.viewFormats !== undefined ||
              (Array.isArray(activeSwapchain.viewFormats) && activeSwapchain.viewFormats.length > 0)
          ),
          width: this._viewportWidth,
          height: this._viewportHeight,
          format: this.format,
        };
      }

      if (this.ctx && typeof this.ctx.configure === 'function' && this.device) {
        const cfg = {
          device: this.device,
          format: this.format,
          alphaMode: this._alphaMode,
        };
        if (Array.isArray(o.viewFormats) && o.viewFormats.length > 0) {
          cfg.viewFormats = o.viewFormats;
        } else if (
          this._swapchainViewFormat &&
          SWAPCHAIN_BASE_TO_SRGB[this.format] === this._swapchainViewFormat
        ) {
          cfg.viewFormats =
            SWAPCHAIN_VIEW_FORMAT_ARRAYS[this._swapchainViewFormat] || [this._swapchainViewFormat];
        }
        if (o.usage !== undefined) {
          cfg.usage = o.usage;
        }
        const res =
          cfg.viewFormats !== undefined
            ? configureCanvasContextWithViewFormats(this.ctx, cfg)
            : configureCanvasContextWithCopySrc(this.ctx, cfg);
        this._configured = Boolean(res.configured);
        this._copySrcEnabled = Boolean(res.copySrcEnabled);
        return {
          configured: this._configured,
          copySrcEnabled: this._copySrcEnabled,
          viewFormatsApplied: Boolean(res.viewFormatsApplied),
          width: this._viewportWidth,
          height: this._viewportHeight,
          format: this.format,
        };
      }

      return {
        configured: false,
        copySrcEnabled: false,
        viewFormatsApplied: false,
        width: this._viewportWidth,
        height: this._viewportHeight,
        format: this.format,
      };
    }

    /**
     * Lossless full-resolution surface resize (never downscales or caps below requested native
     * dimensions). Updates viewport dimensions, OffscreenCanvas dimensions, attached swapchain,
     * and invalidates idle pooled render targets when `rtPool` is provided.
     *
     * @param {number} width
     * @param {number} height
     * @param {{ rtPool?: object, devicePixelRatio?: number, host?: object }} [opts]
     */
    resize(width, height, opts = null) {
      const o = opts && typeof opts === 'object' ? opts : null;
      const target = o && o.host ? o.host : this;
      const nextW = pickPositiveIntDim(width);
      const nextH = pickPositiveIntDim(height);
      if (nextW === 0 && nextH === 0) {
        return {
          width: target._viewportWidth,
          height: target._viewportHeight,
          resizedCanvas: false,
          invalidatedRenderTargets: 0,
        };
      }
      if (nextW > 0) {
        target._viewportWidth = nextW;
        if (target !== this) this._viewportWidth = nextW;
      }
      if (nextH > 0) {
        target._viewportHeight = nextH;
        if (target !== this) this._viewportHeight = nextH;
      }

      const canvas = (target.ctx && target.ctx.canvas) || this.canvas;
      let resizedCanvas = false;
      if (canvas && typeof canvas === 'object' && !target._destroyed && !(o && o.skipCanvasResize === true)) {
        if (nextW > 0 && canvas.width !== nextW) {
          canvas.width = nextW;
          resizedCanvas = true;
        }
        if (nextH > 0 && canvas.height !== nextH) {
          canvas.height = nextH;
          resizedCanvas = true;
        }
      }

      const activeSwapchain =
        target._swapchain && !target._swapchain.isDestroyed ? target._swapchain : null;
      if (
        !target._destroyed &&
        activeSwapchain &&
        typeof activeSwapchain.resize === 'function' &&
        nextW > 0 &&
        nextH > 0 &&
        !(o && o.skipSwapchainResize === true)
      ) {
        try {
          if (o && o.devicePixelRatio !== undefined) {
            activeSwapchain.resize(nextW, nextH, o.devicePixelRatio);
          } else {
            activeSwapchain.resize(nextW, nextH);
          }
        } catch (_) {
          // Non-fatal: tolerate custom swapchain mocks during resize.
        }
      }

      let invalidatedRenderTargets = 0;
      const rtPool = (o && o.rtPool) || target.rtPool || null;
      if (
        !target._destroyed &&
        rtPool &&
        !rtPool.isDestroyed &&
        typeof rtPool.invalidateAll === 'function'
      ) {
        invalidatedRenderTargets = rtPool.invalidateAll();
      }
      this._resizeCount += 1;
      return {
        width: target._viewportWidth,
        height: target._viewportHeight,
        resizedCanvas,
        invalidatedRenderTargets,
      };
    }

    /**
     * Acquire the current swapchain / canvas target texture & view, selecting the offscreen
     * intermediate render-target view automatically when blit fallback is active.
     * Pass an optional pre-allocated `out` object for zero-alloc per-frame presentation.
     *
     * @param {GPUCanvasContext | null} [ctxOverride]
     * @param {object | null} [hostOverride]
     * @param {object | null} [out]
     */
    acquirePresentTarget(ctxOverride = null, hostOverride = null, out = null) {
      const host = hostOverride || this;
      if (host._destroyed) {
        if (out && typeof out === 'object') {
          out.activeSwapchain = null;
          out.useSwapchainBlitFallback = false;
          out.canvasTexture = null;
          out.canvasView = null;
          out.swapchainTexture = null;
          out.swapchainView = null;
          return out;
        }
        return {
          activeSwapchain: null,
          useSwapchainBlitFallback: false,
          canvasTexture: null,
          canvasView: null,
          swapchainTexture: null,
          swapchainView: null,
        };
      }
      const ctx = ctxOverride || host.ctx;
      const activeSwapchain =
        host._swapchain && !host._swapchain.isDestroyed ? host._swapchain : null;
      const useSwapchainBlitFallback = Boolean(
        activeSwapchain &&
          activeSwapchain.usesBlitFallback === true &&
          activeSwapchain.isConfigured !== false &&
          activeSwapchain.isDeviceLost !== true &&
          typeof activeSwapchain.getRenderTargetView === 'function'
      );
      if (
        activeSwapchain &&
        activeSwapchain._pendingCopySrcReconfigure &&
        activeSwapchain._cachedCurrentTexture === null &&
        typeof activeSwapchain._flushPendingCopySrcReconfigure === 'function'
      ) {
        activeSwapchain._flushPendingCopySrcReconfigure();
      }
      let canvasTexture = null;
      if (ctx && typeof ctx.getCurrentTexture === 'function') {
        canvasTexture = ctx.getCurrentTexture();
        if (
          activeSwapchain &&
          canvasTexture &&
          typeof activeSwapchain._noteCurrentTextureAcquired === 'function'
        ) {
          activeSwapchain._noteCurrentTextureAcquired(canvasTexture);
        }
      }
      let canvasView;
      if (!canvasTexture || canvasTexture.destroyed === true) {
        canvasView = null;
      } else if (typeof canvasTexture.createView === 'function') {
        const viewFmt = host._swapchainViewFormat;
        if (viewFmt && !useSwapchainBlitFallback) {
          let viewDesc = SWAPCHAIN_VIEW_FORMAT_DESCS[viewFmt];
          if (viewDesc === undefined) {
            this._viewFormatDescScratch.format = viewFmt;
            viewDesc = this._viewFormatDescScratch;
          }
          try {
            canvasView = canvasTexture.createView(viewDesc);
          } catch (_) {
            host._swapchainViewFormat = null;
            canvasView = canvasTexture.createView();
          }
        } else {
          canvasView = canvasTexture.createView();
        }
      } else {
        canvasView = canvasTexture;
      }
      let swapchainTexture;
      let swapchainView;
      if (useSwapchainBlitFallback) {
        swapchainView = activeSwapchain.getRenderTargetView();
        swapchainTexture = activeSwapchain.intermediateTexture || canvasTexture;
      } else {
        swapchainTexture = canvasTexture;
        swapchainView = canvasView;
      }
      if (out && typeof out === 'object') {
        out.activeSwapchain = activeSwapchain;
        out.useSwapchainBlitFallback = useSwapchainBlitFallback;
        out.canvasTexture = canvasTexture;
        out.canvasView = canvasView;
        out.swapchainTexture = swapchainTexture;
        out.swapchainView = swapchainView;
        return out;
      }
      return {
        activeSwapchain,
        useSwapchainBlitFallback,
        canvasTexture,
        canvasView,
        swapchainTexture,
        swapchainView,
      };
    }

    /**
     * Encode offscreen intermediate -> canvas blit if blit fallback is active.
     */
    encodeBlitIfNeeded(encoder, canvasView, activeSwapchain = null, onError = null) {
      if (this._destroyed || !encoder) {
        return false;
      }
      const swap = activeSwapchain || (this._swapchain && !this._swapchain.isDestroyed ? this._swapchain : null);
      if (
        !swap ||
        swap.usesBlitFallback !== true ||
        swap.isConfigured === false ||
        swap.isDeviceLost === true ||
        typeof swap.blitToCanvasIfNeeded !== 'function'
      ) {
        return false;
      }
      try {
        const didBlit = swap.blitToCanvasIfNeeded(encoder, canvasView);
        if (didBlit === false) {
          return false;
        }
        this._blitCount += 1;
        return true;
      } catch (err) {
        if (typeof onError === 'function') {
          onError(err);
        }
        return false;
      }
    }

    /**
     * Update display-native physical pixel bounds and forward them to `swapchain.setDisplayBounds(...)`.
     */
    setDisplayBounds(host, boundsOrWidth, screenHeight, dpr = 1) {
      const target = host || this;
      let normalized = null;
      if (boundsOrWidth === null || boundsOrWidth === undefined) {
        normalized = null;
      } else if (typeof boundsOrWidth === 'object') {
        normalized = normalizeWgpuDisplayBounds(boundsOrWidth, dpr);
      } else {
        normalized = normalizeWgpuDisplayBounds(
          {
            screenWidth: boundsOrWidth,
            screenHeight,
            devicePixelRatio: dpr,
          },
          dpr
        );
      }

      target._displayBounds = normalized;
      let reconfigured = false;
      if (
        target._swapchain &&
        !target._swapchain.isDestroyed &&
        typeof target._swapchain.setDisplayBounds === 'function'
      ) {
        reconfigured = Boolean(target._swapchain.setDisplayBounds(normalized));
      }
      return {
        displayBounds: normalized ? { ...normalized } : null,
        reconfigured,
      };
    }

    /**
     * Configure swapchain/canvas format, sRGB viewFormats, and linear HDR tonemapping.
     */
    setSwapchainFormat(host, declaredFormat) {
      const target = host || this;
      if (typeof declaredFormat !== 'string' || declaredFormat.length === 0) {
        return false;
      }
      const normalizedFormat = declaredFormat.trim().toLowerCase();
      if (normalizedFormat.length === 0) {
        return false;
      }
      const swapchain =
        target._swapchain && !target._swapchain.isDestroyed ? target._swapchain : null;
      const srgbBaseFormat = SWAPCHAIN_SRGB_TO_BASE[normalizedFormat] || null;
      const isLinearHdr = SWAPCHAIN_LINEAR_HDR_FORMATS.has(normalizedFormat);

      if (SWAPCHAIN_SDR_BASE_FORMATS.has(target.format)) {
        target._preferredSdrCanvasFormat = target.format;
      }

      const logWarn = (msg) => {
        if (typeof target._logDiagnostic === 'function') {
          target._logDiagnostic('warn', msg);
        }
      };

      const applyToneMap = (mode, exposure, applySrgbEncode) => {
        target._activeToneMapMode = mode;
        target._activeApplySrgbEncode = Boolean(applySrgbEncode);
        if (swapchain && typeof swapchain.setToneMapOptions === 'function') {
          try {
            swapchain.setToneMapOptions({
              mode,
              exposure,
              applySrgbEncode,
            });
          } catch (_) {
            // Ignore custom swapchain mocks without full tonemap support.
          }
        }
      };

      const deviceHasFeature = (featureName) => {
        if (!target.device || !target.device.features || typeof target.device.features.has !== 'function') {
          return true;
        }
        return target.device.features.has(featureName);
      };

      const finishFormatUpdate = () => {
        if (typeof target._syncBinkPresentationFormat === 'function') {
          target._syncBinkPresentationFormat(target.format);
        }
        return true;
      };

      // Case 1: sRGB backbuffer (`bgra8unorm-srgb`, `rgba8unorm-srgb`)
      if (srgbBaseFormat) {
        if (target._directSrgbView && swapchain && typeof swapchain.setFormat === 'function') {
          try {
            applyToneMap('none', 1.0, null);
            swapchain.setFormat(srgbBaseFormat, [normalizedFormat]);
            const viewFormatsAccepted =
              swapchain.viewFormats === undefined ||
              (Array.isArray(swapchain.viewFormats) &&
                swapchain.viewFormats.includes(normalizedFormat));
            if (viewFormatsAccepted) {
              target.format =
                typeof swapchain.format === 'string' && swapchain.format.length > 0
                  ? swapchain.format
                  : srgbBaseFormat;
              target._swapchainViewFormat = normalizedFormat;
              target._streamSwapchainFormat = normalizedFormat;
              target._activeToneMapMode = 'none';
              target._activeApplySrgbEncode = false;
              return finishFormatUpdate();
            }
          } catch (err) {
            logWarn(
              `[wgpu_worker] direct sRGB swapchain view ${normalizedFormat} failed, falling back to sRGB-encoded blit: ${sanitizeSimpleErrorDetail(err)}`
            );
          }
        }
        if (swapchain && typeof swapchain.configureForStreamFormat === 'function') {
          try {
            if (
              !SWAPCHAIN_SDR_BASE_FORMATS.has(swapchain.format) &&
              typeof swapchain.setFormat === 'function'
            ) {
              const sdrBase = SWAPCHAIN_SDR_BASE_FORMATS.has(target._preferredSdrCanvasFormat)
                ? target._preferredSdrCanvasFormat
                : 'bgra8unorm';
              swapchain.setFormat(sdrBase);
            }
            applyToneMap('none', 1.0, true);
            swapchain.configureForStreamFormat(normalizedFormat, { forceBlit: true });
            target._streamSwapchainFormat = normalizedFormat;
            target._swapchainViewFormat = null;
            if (typeof swapchain.format === 'string' && swapchain.format.length > 0) {
              target.format = swapchain.format;
            }
            return finishFormatUpdate();
          } catch (err) {
            logWarn(
              `[wgpu_worker] failed to configure swapchain for stream format ${normalizedFormat}: ${sanitizeSimpleErrorDetail(err)}`
            );
            return false;
          }
        }
      }

      // Case 2: Linear HDR backbuffer (`rgba16float`, `rg11b10ufloat`, `rgba32float`)
      if (isLinearHdr && swapchain && typeof swapchain.configureForStreamFormat === 'function') {
        let effectiveFormat = normalizedFormat;
        if (effectiveFormat === 'rg11b10ufloat' && !deviceHasFeature('rg11b10ufloat-renderable')) {
          effectiveFormat = 'rgba16float';
        } else if (effectiveFormat === 'rgba32float' && !deviceHasFeature('float32-filterable')) {
          effectiveFormat = 'rgba16float';
        }
        const wantsSdrToneMapBlit =
          effectiveFormat !== 'rgba16float' ||
          target._swapchainHdrMode === 'sdr-tonemap' ||
          target._swapchainToneMapMode === 'aces' ||
          target._swapchainToneMapMode === 'reinhard' ||
          target._swapchainApplySrgbEncode === true;
        try {
          if (!wantsSdrToneMapBlit) {
            applyToneMap('none', target._swapchainExposure, false);
            swapchain.configureForStreamFormat(effectiveFormat);
          } else {
            if (
              !SWAPCHAIN_SDR_BASE_FORMATS.has(swapchain.format) &&
              typeof swapchain.setFormat === 'function'
            ) {
              const sdrBase = SWAPCHAIN_SDR_BASE_FORMATS.has(target._preferredSdrCanvasFormat)
                ? target._preferredSdrCanvasFormat
                : 'bgra8unorm';
              swapchain.setFormat(sdrBase);
            }
            const effectiveToneMap = target._swapchainToneMapMode || 'aces';
            const effectiveSrgbEncode =
              target._swapchainApplySrgbEncode !== null ? target._swapchainApplySrgbEncode : true;
            applyToneMap(effectiveToneMap, target._swapchainExposure, effectiveSrgbEncode);
            swapchain.configureForStreamFormat(effectiveFormat, { forceBlit: true });
          }
        } catch (err) {
          logWarn(
            `[wgpu_worker] failed to configure swapchain for HDR stream format ${normalizedFormat}: ${sanitizeSimpleErrorDetail(err)}`
          );
          return false;
        }
        target._streamSwapchainFormat = effectiveFormat;
        target._swapchainViewFormat = null;
        if (typeof swapchain.format === 'string' && swapchain.format.length > 0) {
          target.format = swapchain.format;
        }
        return finishFormatUpdate();
      }

      // Case 3: `rgb10a2unorm` (default 10-bit SDR passthrough unless linear HDR transfer requested)
      if (
        normalizedFormat === 'rgb10a2unorm' &&
        swapchain &&
        typeof swapchain.configureForStreamFormat === 'function'
      ) {
        const wantsLinearToneMap =
          target._swapchainRgb10a2Transfer === 'linear' ||
          target._swapchainToneMapMode === 'aces' ||
          target._swapchainToneMapMode === 'reinhard' ||
          target._swapchainApplySrgbEncode === true;
        try {
          if (wantsLinearToneMap) {
            if (
              !SWAPCHAIN_SDR_BASE_FORMATS.has(swapchain.format) &&
              typeof swapchain.setFormat === 'function'
            ) {
              const sdrBase = SWAPCHAIN_SDR_BASE_FORMATS.has(target._preferredSdrCanvasFormat)
                ? target._preferredSdrCanvasFormat
                : 'bgra8unorm';
              swapchain.setFormat(sdrBase);
            }
            const effectiveToneMap = target._swapchainToneMapMode || 'aces';
            const effectiveSrgbEncode =
              target._swapchainApplySrgbEncode !== null ? target._swapchainApplySrgbEncode : true;
            applyToneMap(effectiveToneMap, target._swapchainExposure, effectiveSrgbEncode);
          } else {
            applyToneMap('none', 1.0, false);
          }
          swapchain.configureForStreamFormat(normalizedFormat);
        } catch (err) {
          logWarn(
            `[wgpu_worker] failed to configure swapchain for stream format ${normalizedFormat}: ${sanitizeSimpleErrorDetail(err)}`
          );
          return false;
        }
        target._streamSwapchainFormat = normalizedFormat;
        target._swapchainViewFormat = null;
        if (typeof swapchain.format === 'string' && swapchain.format.length > 0) {
          target.format = swapchain.format;
        }
        return finishFormatUpdate();
      }

      // Case 4: Other swapchain-managed formats (`bgra8unorm`, `rgba8unorm`, `rgba16unorm`, etc.)
      if (swapchain && typeof swapchain.configureForStreamFormat === 'function') {
        try {
          applyToneMap('none', 1.0, null);
          swapchain.configureForStreamFormat(normalizedFormat);
        } catch (err) {
          logWarn(
            `[wgpu_worker] failed to configure swapchain for stream format ${normalizedFormat}: ${sanitizeSimpleErrorDetail(err)}`
          );
          return false;
        }
        target._streamSwapchainFormat = normalizedFormat;
        target._swapchainViewFormat = null;
        if (typeof swapchain.format === 'string' && swapchain.format.length > 0) {
          target.format = swapchain.format;
        }
        return finishFormatUpdate();
      }

      // Raw canvas context fallback (no WgpuSwapchain attached)
      const isSrgb = normalizedFormat.endsWith('-srgb');
      const baseFormat = isSrgb ? normalizedFormat.slice(0, -5) : normalizedFormat;
      if (
        baseFormat !== 'rgba8unorm' &&
        baseFormat !== 'bgra8unorm' &&
        baseFormat !== 'rgba16float'
      ) {
        return false;
      }
      const viewFormat = isSrgb ? normalizedFormat : null;
      target._streamSwapchainFormat = normalizedFormat;
      if (target.format === baseFormat && (target._swapchainViewFormat || null) === viewFormat) {
        return finishFormatUpdate();
      }
      target.format = baseFormat;
      target._swapchainViewFormat = viewFormat;
      const viewFormats = viewFormat ? [viewFormat] : null;
      if (swapchain && typeof swapchain.setFormat === 'function') {
        try {
          swapchain.setFormat(baseFormat, viewFormats);
        } catch (err) {
          logWarn(
            `[wgpu_worker] failed to reconfigure swapchain format to ${normalizedFormat}: ${sanitizeSimpleErrorDetail(err)}`
          );
          return false;
        }
        return finishFormatUpdate();
      }
      if (target.ctx && typeof target.ctx.configure === 'function' && target.device) {
        try {
          const cfg = {
            device: target.device,
            format: baseFormat,
            alphaMode: target._alphaMode || 'opaque',
          };
          if (viewFormats) {
            cfg.viewFormats = viewFormats;
          }
          configureCanvasContextWithViewFormats(target.ctx, cfg);
        } catch (err) {
          logWarn(
            `[wgpu_worker] failed to reconfigure canvas context format to ${normalizedFormat}: ${sanitizeSimpleErrorDetail(err)}`
          );
          return false;
        }
        return finishFormatUpdate();
      }
      return finishFormatUpdate();
    }

    /**
     * Configure swapchain HDR/SDR tonemapping and transfer options at runtime.
     */
    setSwapchainToneMapOptions(host, opts = {}) {
      const target = host || this;
      const o = opts && typeof opts === 'object' ? opts : {};
      if (o.mode !== undefined || o.toneMapMode !== undefined) {
        target._swapchainToneMapMode = normalizeSwapchainToneMapMode(
          o.mode !== undefined ? o.mode : o.toneMapMode
        );
      }
      if (o.exposure !== undefined) {
        target._swapchainExposure = normalizeSwapchainExposure(o.exposure, target._swapchainExposure);
      }
      if (o.applySrgbEncode !== undefined) {
        target._swapchainApplySrgbEncode =
          typeof o.applySrgbEncode === 'boolean' ? o.applySrgbEncode : null;
      }
      if (o.hdrMode !== undefined) {
        target._swapchainHdrMode = normalizeSwapchainHdrMode(o.hdrMode);
      }
      if (o.rgb10a2Transfer !== undefined) {
        target._swapchainRgb10a2Transfer = o.rgb10a2Transfer === 'linear' ? 'linear' : 'sdr';
      }
      if (target._streamSwapchainFormat) {
        this.setSwapchainFormat(target, target._streamSwapchainFormat);
      } else if (
        target._swapchain &&
        !target._swapchain.isDestroyed &&
        typeof target._swapchain.setToneMapOptions === 'function'
      ) {
        const mode = target._swapchainToneMapMode || 'none';
        target._activeToneMapMode = mode;
        target._activeApplySrgbEncode = Boolean(target._swapchainApplySrgbEncode);
        try {
          target._swapchain.setToneMapOptions({
            mode,
            exposure: target._swapchainExposure,
            applySrgbEncode: target._swapchainApplySrgbEncode,
          });
        } catch (_) {
          // Ignore mock swapchains without tonemap options.
        }
      }
      return {
        toneMapMode: target._activeToneMapMode,
        configuredToneMapMode: target._swapchainToneMapMode,
        exposure: target._swapchainExposure,
        applySrgbEncode: target._activeApplySrgbEncode,
        hdrMode: target._swapchainHdrMode,
        rgb10a2Transfer: target._swapchainRgb10a2Transfer,
        streamFormat: target._streamSwapchainFormat,
        canvasFormat: target.format,
        viewFormat: target._swapchainViewFormat,
        usesBlitFallback: Boolean(target._swapchain && target._swapchain.usesBlitFallback === true),
      };
    }

    // -------------------------------------------------------------------------
    // Splash / Bink2 video frame presentation helpers
    // -------------------------------------------------------------------------

    syncBinkPresentationFormat(host, targetFormat = host.format) {
      if (typeof targetFormat !== 'string' || targetFormat.length === 0) {
        return;
      }
      const bridge =
        host.splashFrameBridge && !host.splashFrameBridge.isDestroyed
          ? host.splashFrameBridge
          : null;
      if (!host.binkPresenter && bridge && bridge.presenter) {
        host.binkPresenter = bridge.presenter;
      }
      const presenter =
        host.binkPresenter && !host.binkPresenter.isDestroyed ? host.binkPresenter : null;

      if (bridge && typeof bridge.setPresentationFormat === 'function') {
        try {
          bridge.setPresentationFormat(targetFormat);
        } catch (_) {
          // Fall through to presenter sync / owned rebuild if bridge update fails.
        }
      }
      if (
        presenter &&
        typeof presenter.setPresentationFormat === 'function' &&
        presenter.presentationFormat !== targetFormat
      ) {
        try {
          presenter.setPresentationFormat(targetFormat);
        } catch (_) {
          // Fall through to owned rebuild if presenter update fails.
        }
      }

      if (
        host._ownsBinkPresenter &&
        host.binkPresenter &&
        typeof host.binkPresenter.presentationFormat === 'string' &&
        host.binkPresenter.presentationFormat !== targetFormat
      ) {
        if (host.splashFrameBridge && host._ownsSplashFrameBridge) {
          defaultSafeDestroy(host.splashFrameBridge);
          host.splashFrameBridge = null;
          host._ownsSplashFrameBridge = false;
        }
        defaultSafeDestroy(host.binkPresenter);
        host.binkPresenter = null;
        host._ownsBinkPresenter = false;
      }
    }

    ensureSplashBridge(host) {
      if (host._destroyed) {
        return null;
      }
      if (host.splashFrameBridge) {
        if (host.splashFrameBridge.isDestroyed) {
          return null;
        }
        if (!host.binkPresenter && host.splashFrameBridge.presenter) {
          host.binkPresenter = host.splashFrameBridge.presenter;
        }
        this.syncBinkPresentationFormat(host, host.format);
        if (host.splashFrameBridge && !host.splashFrameBridge.isDestroyed) {
          return host.splashFrameBridge;
        }
      }
      if (host._splashBridgeExplicitlyDisabled && !host.binkPresenter) {
        return null;
      }
      if (host.binkPresenter) {
        this.syncBinkPresentationFormat(host, host.format);
      }
      if (!host.binkPresenter) {
        if (!host.device || typeof host.device.createTexture !== 'function') {
          return null;
        }
        const BinkCtor = host._resolveBinkPresenterCtor();
        if (!BinkCtor) {
          return null;
        }
        host.binkPresenter = new BinkCtor({
          allowSharedDirectUpload: true,
          pacingJitterToleranceMs: 1.0,
          ...(host._binkPresenterOptions || {}),
          presentationFormat: host.format,
          device: host.device,
        });
        host._ownsBinkPresenter = true;
      }
      if (!host._splashBridgeExplicitlyDisabled) {
        const BridgeCtor = host._resolveSplashFrameBridgeCtor();
        if (BridgeCtor) {
          const bridgeOpts = {
            ...(host._splashBridgeOptions || {}),
            presentationFormat: host.format,
            device: host.device,
            presenter: host.binkPresenter,
          };
          if (host._binkPresenterOptions) {
            if (
              bridgeOpts.chromaOrder === undefined &&
              host._binkPresenterOptions.chromaOrder !== undefined
            ) {
              bridgeOpts.chromaOrder = host._binkPresenterOptions.chromaOrder;
            }
            if (
              bridgeOpts.loadOp === undefined &&
              host._binkPresenterOptions.loadOp !== undefined
            ) {
              bridgeOpts.loadOp = host._binkPresenterOptions.loadOp;
            }
          }
          const userOnFirstPresent =
            typeof bridgeOpts.onFirstPresent === 'function' ? bridgeOpts.onFirstPresent : null;
          bridgeOpts.onFirstPresent = (info) => {
            host._notifyFirstPresent({
              ...info,
              framesPresented: host.frameCount + 1,
            });
            if (userOnFirstPresent) {
              try {
                userOnFirstPresent(info);
              } catch (_) {
                // User callback failures must not break presentation.
              }
            }
          };
          if (host._requireNonBlackFrame) {
            if (bridgeOpts.requireNonBlackPixels === undefined) {
              bridgeOpts.requireNonBlackPixels = true;
            }
            if (bridgeOpts.minVisibleLuma === undefined) {
              bridgeOpts.minVisibleLuma = host._minVisibleLuma;
            }
            if (bridgeOpts.minVisiblePixels === undefined) {
              bridgeOpts.minVisiblePixels = host._minVisiblePixels;
            }
            const userOnFirstVisible =
              typeof bridgeOpts.onFirstVisibleFrame === 'function'
                ? bridgeOpts.onFirstVisibleFrame
                : null;
            bridgeOpts.onFirstVisibleFrame = (info) => {
              const visibleTs = host._getNowMs();
              const firstPresentMs = host._firstPresentMs !== null ? host._firstPresentMs : visibleTs;
              const blackLoadingMs = Math.max(0, visibleTs - firstPresentMs);
              const infoLuma =
                info && typeof info.maxLuma === 'number' && Number.isFinite(info.maxLuma)
                  ? info.maxLuma
                  : info &&
                      typeof info.lastSampledMaxLuma === 'number' &&
                      Number.isFinite(info.lastSampledMaxLuma)
                    ? info.lastSampledMaxLuma
                    : info &&
                        typeof info.sampledMaxLuma === 'number' &&
                        Number.isFinite(info.sampledMaxLuma)
                      ? info.sampledMaxLuma
                      : null;
              if (infoLuma !== null) {
                host._lastSampledMaxLuma = Math.max(0, Math.min(255, Math.floor(infoLuma)));
              }
              if (
                info &&
                typeof info.suppressedBlackFrames === 'number' &&
                Number.isFinite(info.suppressedBlackFrames)
              ) {
                host._suppressedBlackFrames = Math.max(
                  host._suppressedBlackFrames,
                  Math.floor(info.suppressedBlackFrames)
                );
              }
              if (!host._firstVisibleFrameNotified) {
                host._firstVisibleFrameMs = visibleTs;
                host._blackLoadingMs = blackLoadingMs;
                host._notifyFirstVisibleFrame({
                  type: 'first-visible-frame',
                  firstVisibleFrame: true,
                  firstVisibleFrameMs: visibleTs,
                  firstPresentMs,
                  blackLoadingMs,
                  presentCount: host._presentCount,
                  realPackDrawsThisFrame: 0,
                  fallbackDrawsThisFrame: 0,
                  drawsThisFrame: 0,
                  source: (info && info.source) || 'bink2',
                  maxLuma: host._lastSampledMaxLuma,
                  suppressedBlackFrames: host._suppressedBlackFrames,
                  gpuAdapter: host._gpuAdapter,
                });
              }
              if (userOnFirstVisible) {
                try {
                  userOnFirstVisible(info);
                } catch (_) {
                  // User callback failures must not break presentation.
                }
              }
            };
          }
          host.splashFrameBridge = new BridgeCtor(bridgeOpts);
          host._ownsSplashFrameBridge = true;
        }
      }
      return host.splashFrameBridge;
    }

    resolveSplashTargetSize(host, swapTexture, framePayload, extraOptions) {
      const target = host || this;
      const extImage =
        framePayload && (framePayload.image || framePayload.imageBitmap || framePayload.bitmap);
      const canvas = target.ctx && target.ctx.canvas;
      const width =
        pickPositiveIntDim(extraOptions && extraOptions.targetWidth) ||
        pickPositiveIntDim(framePayload && framePayload.targetWidth) ||
        pickPositiveIntDim(swapTexture && swapTexture.width) ||
        pickPositiveIntDim(target._viewportWidth) ||
        pickPositiveIntDim(canvas && canvas.width) ||
        pickPositiveIntDim(framePayload && framePayload.width) ||
        pickPositiveIntDim(extImage && extImage.width) ||
        1280;
      const height =
        pickPositiveIntDim(extraOptions && extraOptions.targetHeight) ||
        pickPositiveIntDim(framePayload && framePayload.targetHeight) ||
        pickPositiveIntDim(swapTexture && swapTexture.height) ||
        pickPositiveIntDim(target._viewportHeight) ||
        pickPositiveIntDim(canvas && canvas.height) ||
        pickPositiveIntDim(framePayload && framePayload.height) ||
        pickPositiveIntDim(extImage && extImage.height) ||
        720;
      const out = target._splashTargetSizeScratch || this._splashTargetSizeScratch;
      out.width = width;
      out.height = height;
      return out;
    }

    presentSplashFrame(host, framePayload, options = {}) {
      const requestedFrameIndex =
        framePayload && typeof framePayload === 'object' && Number.isInteger(framePayload.frameIndex)
          ? framePayload.frameIndex
          : null;

      if (host._destroyed) {
        return {
          ok: false,
          presented: false,
          reason: 'destroyed',
          error: 'WgpuCommandProcessor has been destroyed',
          frameIndex: requestedFrameIndex,
          framesPresented: host.frameCount,
          splashFramesPresented: host._splashFramesPresented,
          firstPresent: false,
        };
      }

      if (!host.device || !host.ctx || typeof host.ctx.getCurrentTexture !== 'function') {
        return {
          ok: false,
          presented: false,
          reason: 'not-ready',
          error: 'WebGPU device or swapchain context is not ready',
          frameIndex: requestedFrameIndex,
          framesPresented: host.frameCount,
          splashFramesPresented: host._splashFramesPresented,
          firstPresent: false,
        };
      }

      if (!framePayload || typeof framePayload !== 'object') {
        return {
          ok: false,
          presented: false,
          reason: 'invalid-frame',
          error: 'presentSplashFrame requires a frame payload object',
          frameIndex: null,
          framesPresented: host.frameCount,
          splashFramesPresented: host._splashFramesPresented,
          firstPresent: false,
        };
      }

      const opts = options && typeof options === 'object' ? options : {};

      try {
        const bridge = host._ensureSplashBridge();
        const presenter =
          host.binkPresenter || (bridge && bridge.presenter ? bridge.presenter : null);

        if (!bridge && !presenter) {
          return {
            ok: false,
            presented: false,
            reason: 'presenter-unavailable',
            error: 'BinkVideoPresenter / SplashFrameBridge unavailable',
            frameIndex: requestedFrameIndex,
            framesPresented: host.frameCount,
            splashFramesPresented: host._splashFramesPresented,
            firstPresent: false,
          };
        }

        if (
          bridge &&
          !presenter &&
          !bridge._BinkVideoPresenterCtor &&
          !host._resolveBinkPresenterCtor()
        ) {
          return {
            ok: false,
            presented: false,
            reason: 'presenter-unavailable',
            error: 'BinkVideoPresenter unavailable',
            frameIndex: requestedFrameIndex,
            framesPresented: host.frameCount,
            splashFramesPresented: host._splashFramesPresented,
            firstPresent: false,
          };
        }

        const swapTexture = host.ctx.getCurrentTexture();
        const targetView =
          swapTexture && typeof swapTexture.createView === 'function'
            ? swapTexture.createView()
            : swapTexture;
        if (!targetView || typeof targetView !== 'object') {
          return {
            ok: false,
            presented: false,
            reason: 'not-ready',
            error: 'Swapchain texture view unavailable',
            frameIndex: requestedFrameIndex,
            framesPresented: host.frameCount,
            splashFramesPresented: host._splashFramesPresented,
            firstPresent: false,
          };
        }

        const { width: targetWidth, height: targetHeight } = this.resolveSplashTargetSize(
          host,
          swapTexture,
          framePayload,
          opts
        );

        const externalImage =
          framePayload.image ||
          framePayload.imageBitmap ||
          framePayload.bitmap ||
          (isExternalImageLike(framePayload) ? framePayload : null);
        const isDiagnostic =
          framePayload.diagnostic === true ||
          (framePayload.source === 'diagnostic' &&
            !framePayload.planes &&
            !framePayload.rgba &&
            !framePayload.data &&
            !externalImage);

        const explicitNowMs =
          typeof opts.nowMs === 'number' && Number.isFinite(opts.nowMs)
            ? opts.nowMs
            : typeof framePayload.nowMs === 'number' && Number.isFinite(framePayload.nowMs)
              ? framePayload.nowMs
              : null;
        const respectPacing =
          explicitNowMs !== null ||
          opts.respectPacing === true ||
          framePayload.respectPacing === true;

        let renderNowMs = explicitNowMs;
        if (!respectPacing) {
          const targetFps =
            presenter && typeof presenter.targetFps === 'number' && presenter.targetFps > 0
              ? presenter.targetFps
              : 30;
          const minStepMs = 1000 / targetFps + 1;
          const baseNow =
            typeof framePayload.timestampMs === 'number' && Number.isFinite(framePayload.timestampMs)
              ? framePayload.timestampMs
              : typeof performance !== 'undefined' && typeof performance.now === 'function'
                ? performance.now()
                : Date.now();
          const lastAdv =
            presenter && typeof presenter._lastAdvanceMs === 'number'
              ? presenter._lastAdvanceMs
              : host._lastSplashPresentMs;
          renderNowMs =
            lastAdv !== null && Number.isFinite(lastAdv)
              ? Math.max(baseNow, lastAdv + minStepMs)
              : baseNow;
        }

        const requestedChromaOrder = normalizeBinkChromaOrderInput(
          opts.chromaOrder !== undefined ? opts.chromaOrder : framePayload.chromaOrder
        );
        const requestedLoadOp = normalizeBinkLoadOpInput(
          opts.loadOp !== undefined ? opts.loadOp : framePayload.loadOp
        );
        const requestedColorRange =
          opts.colorRange !== undefined ? opts.colorRange : framePayload.colorRange;

        if (bridge) {
          const activePresenter =
            presenter ||
            (typeof bridge._ensurePresenter === 'function' ? bridge._ensurePresenter(host.device) : null);
          if (requestedChromaOrder !== null) {
            if (typeof bridge.setChromaOrder === 'function') {
              bridge.setChromaOrder(requestedChromaOrder);
            }
            if (activePresenter && typeof activePresenter.setChromaOrder === 'function') {
              activePresenter.setChromaOrder(requestedChromaOrder);
            }
          }
          if (requestedLoadOp !== null) {
            if (typeof bridge.setLoadOp === 'function') {
              bridge.setLoadOp(requestedLoadOp);
            }
            if (activePresenter && typeof activePresenter.setLoadOp === 'function') {
              activePresenter.setLoadOp(requestedLoadOp);
            }
          }

          let pushed;
          if (externalImage) {
            const extOpts = this._splashExtOptsScratch;
            extOpts.width = framePayload.width;
            extOpts.height = framePayload.height;
            extOpts.timestampMs = framePayload.timestampMs;
            extOpts.frameIndex = framePayload.frameIndex;
            extOpts.loadOp = requestedLoadOp !== null ? requestedLoadOp : undefined;
            pushed = bridge.pushExternalImage(externalImage, extOpts);
          } else if (isDiagnostic) {
            const diagW =
              typeof framePayload.width === 'number' && framePayload.width > 0
                ? Math.floor(framePayload.width)
                : targetWidth;
            const diagH =
              typeof framePayload.height === 'number' && framePayload.height > 0
                ? Math.floor(framePayload.height)
                : targetHeight;
            const diagOpts = this._splashDiagOptsScratch;
            diagOpts.timestampMs = framePayload.timestampMs;
            diagOpts.loadOp = requestedLoadOp !== null ? requestedLoadOp : undefined;
            pushed = bridge.pushDiagnosticFrame(diagW, diagH, framePayload.frameIndex, diagOpts);
          } else {
            const format = normalizeSplashPixelFormat(framePayload.format, framePayload);
            const rawPlanes =
              framePayload.planes && typeof framePayload.planes === 'object'
                ? framePayload.planes
                : EMPTY_OBJ;
            const planes = this._splashPlanesScratch;
            planes.rgba = undefined;
            planes.y = undefined;
            planes.u = undefined;
            planes.v = undefined;
            planes.cr = undefined;
            planes.cb = undefined;
            planes.a = undefined;
            planes.uv = undefined;
            if (format === 'rgba8') {
              planes.rgba =
                rawPlanes.rgba !== undefined
                  ? rawPlanes.rgba
                  : rawPlanes.data !== undefined
                    ? rawPlanes.data
                    : framePayload.rgba !== undefined
                      ? framePayload.rgba
                      : framePayload.data;
            } else if (format === 'nv12') {
              planes.y =
                rawPlanes.y !== undefined
                  ? rawPlanes.y
                  : rawPlanes.yPlane !== undefined
                    ? rawPlanes.yPlane
                    : framePayload.y !== undefined
                      ? framePayload.y
                      : framePayload.yPlane;
              planes.uv =
                rawPlanes.uv !== undefined
                  ? rawPlanes.uv
                  : rawPlanes.uvPlane !== undefined
                    ? rawPlanes.uvPlane
                    : framePayload.uv !== undefined
                      ? framePayload.uv
                      : framePayload.uvPlane;
            } else {
              planes.y = rawPlanes.y !== undefined ? rawPlanes.y : framePayload.y;
              planes.u = rawPlanes.u !== undefined ? rawPlanes.u : framePayload.u;
              planes.v = rawPlanes.v !== undefined ? rawPlanes.v : framePayload.v;
              if (planes.u === undefined && (rawPlanes.cr !== undefined || framePayload.cr !== undefined)) {
                planes.cr = rawPlanes.cr !== undefined ? rawPlanes.cr : framePayload.cr;
              }
              if (planes.v === undefined && (rawPlanes.cb !== undefined || framePayload.cb !== undefined)) {
                planes.cb = rawPlanes.cb !== undefined ? rawPlanes.cb : framePayload.cb;
              }
              if (format === 'yuva420p') {
                planes.a = rawPlanes.a !== undefined ? rawPlanes.a : framePayload.a;
              }
            }
            const rawFrameDesc = this._splashRawFrameDescScratch;
            rawFrameDesc.width = framePayload.width;
            rawFrameDesc.height = framePayload.height;
            rawFrameDesc.format = format;
            rawFrameDesc.planes = planes;
            rawFrameDesc.timestampMs = framePayload.timestampMs;
            rawFrameDesc.colorSpace = framePayload.colorSpace;
            rawFrameDesc.colorRange = requestedColorRange;
            rawFrameDesc.chromaOrder = requestedChromaOrder !== null ? requestedChromaOrder : undefined;
            rawFrameDesc.loadOp = requestedLoadOp !== null ? requestedLoadOp : undefined;
            rawFrameDesc.source = framePayload.source;
            rawFrameDesc.frameIndex = framePayload.frameIndex;
            rawFrameDesc.yStride = framePayload.yStride;
            rawFrameDesc.uvStride = framePayload.uvStride;
            rawFrameDesc.uStride = framePayload.uStride;
            rawFrameDesc.vStride = framePayload.vStride;
            rawFrameDesc.aStride = framePayload.aStride;
            rawFrameDesc.strideBytes = framePayload.strideBytes;
            // When presentSplashFrame is about to synchronously dequeue and upload the
            // frame immediately (not pacing-gated and not paused/skipped), default to
            // zeroCopy so 4K Bink2 YUV420P avoids 12.44 MB/frame redundant CPU cloning.
            const canImmediateZeroCopy =
              !respectPacing &&
              !(activePresenter && (activePresenter.isPaused || activePresenter.isSkipped)) &&
              !(bridge && (bridge.paused || bridge.skipped));
            rawFrameDesc.zeroCopy =
              framePayload.zeroCopy !== undefined
                ? framePayload.zeroCopy
                : canImmediateZeroCopy
                  ? true
                  : undefined;
            rawFrameDesc.out = this._splashPushOutScratch;
            try {
              pushed = bridge.pushRawFrame(rawFrameDesc);
            } finally {
              planes.rgba = undefined;
              planes.y = undefined;
              planes.u = undefined;
              planes.v = undefined;
              planes.cr = undefined;
              planes.cb = undefined;
              planes.a = undefined;
              planes.uv = undefined;
              rawFrameDesc.out = null;
            }
          }

          const renderResult = bridge.renderFrame(
            host.device,
            targetView,
            targetWidth,
            targetHeight,
            renderNowMs !== null ? renderNowMs : undefined,
            this._splashRenderOptsScratch
          );

          if (!host.binkPresenter && bridge.presenter) {
            host.binkPresenter = bridge.presenter;
          }

          if (renderResult && renderResult.presented) {
            if (renderNowMs !== null) {
              host._lastSplashPresentMs = renderNowMs;
            }
            const splashSceneTransition =
              host._pendingSceneTransition ||
              (host._lastPresentSource !== null && host._lastPresentSource !== 'splash');
            const splashResChanged =
              host._lastPresentWidth > 0 &&
              targetWidth > 0 &&
              (targetWidth !== host._lastPresentWidth || targetHeight !== host._lastPresentHeight);
            host._pendingSceneTransition = false;
            host._lastPresentSource = 'splash';
            if (targetWidth > 0 && targetHeight > 0) {
              host._lastPresentWidth = targetWidth;
              host._lastPresentHeight = targetHeight;
            }
            if (splashSceneTransition || splashResChanged) {
              host.trimTransientMemory({ maxIdleFrames: host._oversizedRtReclaimIdleFrames });
            }
            const prevFrameCount = host.frameCount;
            host.frameCount += 1;
            host._splashFramesPresented += 1;
            const isFirstPresent = prevFrameCount === 0;
            if (isFirstPresent) {
              host._notifyFirstPresent({
                frameIndex: renderResult.frameIndex,
                framesPresented: host.frameCount,
                width: renderResult.width,
                height: renderResult.height,
                source: renderResult.source || 'splash',
                timestampMs: renderResult.timestampMs,
              });
            }
            const hasBinkYuvPlanes = Boolean(
              framePayload &&
                typeof framePayload === 'object' &&
                ((framePayload.planes &&
                  typeof framePayload.planes === 'object' &&
                  (framePayload.planes.y !== undefined ||
                    framePayload.planes.yPlane !== undefined)) ||
                  framePayload.y !== undefined ||
                  framePayload.yPlane !== undefined)
            );
            if (
              !host._firstVisibleFrameNotified &&
              (host._requireNonBlackFrame ||
                (host._requireNonBlackFrameExplicit !== false && hasBinkYuvPlanes))
            ) {
              if (
                typeof renderResult.lastSampledMaxLuma === 'number' &&
                Number.isFinite(renderResult.lastSampledMaxLuma)
              ) {
                host._lastSampledMaxLuma = Math.max(
                  0,
                  Math.min(255, Math.floor(renderResult.lastSampledMaxLuma))
                );
              }
              if (
                typeof renderResult.suppressedBlackFrames === 'number' &&
                Number.isFinite(renderResult.suppressedBlackFrames)
              ) {
                host._suppressedBlackFrames = Math.max(
                  host._suppressedBlackFrames,
                  Math.floor(renderResult.suppressedBlackFrames)
                );
              }
              if (renderResult.suppressedBlackFrame === true) {
                if (host._suppressedBlackFrames === 0) {
                  host._suppressedBlackFrames = 1;
                }
              } else {
                const bridgeAlreadyVerified = Boolean(
                  bridge &&
                    bridge.requireNonBlackPixels === true &&
                    (renderResult.firstVisibleFrameEmitted === true ||
                      renderResult.firstVisibleFrame === true)
                );
                const splashCheck = bridgeAlreadyVerified
                  ? { evaluated: true, visible: true, maxLuma: host._lastSampledMaxLuma }
                  : isDiagnostic && host._requireNonBlackFrame
                    ? { evaluated: true, visible: true, maxLuma: 235 }
                    : host._evaluateNonBlackLuminance(
                        framePayload,
                        renderResult.width || targetWidth,
                        renderResult.height || targetHeight
                      );
                if (splashCheck.evaluated) {
                  host._lastSampledMaxLuma = Math.max(
                    0,
                    Math.min(255, Math.floor(splashCheck.maxLuma || 0))
                  );
                }
                if (splashCheck.visible) {
                  const visibleTs = host._getNowMs();
                  const firstPresentMs =
                    host._firstPresentMs !== null ? host._firstPresentMs : visibleTs;
                  const blackLoadingMs = Math.max(0, visibleTs - firstPresentMs);
                  host._firstVisibleFrameMs = visibleTs;
                  host._blackLoadingMs = blackLoadingMs;
                  host._notifyFirstVisibleFrame({
                    type: 'first-visible-frame',
                    firstVisibleFrame: true,
                    firstVisibleFrameMs: visibleTs,
                    firstPresentMs,
                    blackLoadingMs,
                    presentCount: host._presentCount,
                    realPackDrawsThisFrame: 0,
                    fallbackDrawsThisFrame: 0,
                    drawsThisFrame: 0,
                    source: renderResult.source || 'bink2',
                    maxLuma: host._lastSampledMaxLuma,
                    suppressedBlackFrames: host._suppressedBlackFrames,
                    gpuAdapter: host._gpuAdapter,
                  });
                } else if (host._requireNonBlackFrame || splashCheck.evaluated) {
                  host._suppressedBlackFrames += 1;
                }
              }
            }
            const finalPresenter = host.binkPresenter || bridge.presenter || null;
            return {
              ok: true,
              presented: true,
              reason: 'ok',
              frameIndex: renderResult.frameIndex,
              framesPresented: host.frameCount,
              splashFramesPresented: host._splashFramesPresented,
              firstPresent: isFirstPresent,
              width: renderResult.width,
              height: renderResult.height,
              targetWidth,
              targetHeight,
              source: renderResult.source,
              viewport: renderResult.viewport || null,
              timestampMs: renderResult.timestampMs,
              chromaOrder:
                finalPresenter && typeof finalPresenter.chromaOrder === 'string'
                  ? finalPresenter.chromaOrder
                  : requestedChromaOrder,
              loadOp:
                finalPresenter && typeof finalPresenter.loadOp === 'string'
                  ? finalPresenter.loadOp
                  : requestedLoadOp,
            };
          }

          return {
            ok: false,
            presented: false,
            reason: (renderResult && renderResult.reason) || 'not-presented',
            frameIndex:
              pushed && pushed.frameIndex !== undefined ? pushed.frameIndex : requestedFrameIndex,
            framesPresented: host.frameCount,
            splashFramesPresented: host._splashFramesPresented,
            firstPresent: false,
            queueDepth: renderResult && renderResult.queueDepth !== undefined ? renderResult.queueDepth : 0,
          };
        }

        // Direct BinkVideoPresenter fallback when SplashFrameBridge is disabled/unavailable
        // but an explicit BinkVideoPresenter instance was injected.
        if (requestedLoadOp !== null && typeof presenter.setLoadOp === 'function') {
          presenter.setLoadOp(requestedLoadOp);
        }

        const format = normalizeSplashPixelFormat(framePayload.format, framePayload);
        const rawPlanes =
          framePayload.planes && typeof framePayload.planes === 'object' ? framePayload.planes : EMPTY_OBJ;
        const width =
          framePayload.width !== undefined
            ? framePayload.width
            : externalImage && externalImage.width;
        const height =
          framePayload.height !== undefined
            ? framePayload.height
            : externalImage && externalImage.height;

        if (format === 'rgba8') {
          if (requestedChromaOrder !== null && typeof presenter.setChromaOrder === 'function') {
            presenter.setChromaOrder(requestedChromaOrder);
          }
          const rgba =
            rawPlanes.rgba !== undefined
              ? rawPlanes.rgba
              : rawPlanes.data !== undefined
                ? rawPlanes.data
                : framePayload.rgba !== undefined
                  ? framePayload.rgba
                  : framePayload.data !== undefined
                    ? framePayload.data
                    : externalImage && externalImage.data;
          if (framePayload.strideBytes !== undefined) {
            presenter.uploadRgbaFrame(rgba, width, height, { strideBytes: framePayload.strideBytes });
          } else {
            presenter.uploadRgbaFrame(rgba, width, height);
          }
        } else if (format === 'nv12' && typeof presenter.uploadNv12Frame === 'function') {
          const nv12 = this._binkNv12UploadScratch;
          nv12.y =
            rawPlanes.y !== undefined
              ? rawPlanes.y
              : rawPlanes.yPlane !== undefined
                ? rawPlanes.yPlane
                : framePayload.y !== undefined
                  ? framePayload.y
                  : framePayload.yPlane;
          nv12.uv =
            rawPlanes.uv !== undefined
              ? rawPlanes.uv
              : rawPlanes.uvPlane !== undefined
                ? rawPlanes.uvPlane
                : framePayload.uv !== undefined
                  ? framePayload.uv
                  : framePayload.uvPlane;
          nv12.width = width;
          nv12.height = height;
          nv12.yStride = framePayload.yStride;
          nv12.uvStride = framePayload.uvStride;
          nv12.colorSpace = framePayload.colorSpace || undefined;
          nv12.colorRange = requestedColorRange;
          nv12.chromaOrder = requestedChromaOrder !== null ? requestedChromaOrder : undefined;
          try {
            presenter.uploadNv12Frame(nv12);
          } finally {
            nv12.y = null;
            nv12.uv = null;
          }
        } else {
          const yuv = this._binkYuvUploadScratch;
          yuv.y = rawPlanes.y !== undefined ? rawPlanes.y : framePayload.y;
          yuv.u = rawPlanes.u !== undefined ? rawPlanes.u : framePayload.u;
          yuv.v = rawPlanes.v !== undefined ? rawPlanes.v : framePayload.v;
          yuv.a =
            format === 'yuva420p'
              ? rawPlanes.a !== undefined
                ? rawPlanes.a
                : framePayload.a
              : undefined;
          yuv.width = width;
          yuv.height = height;
          yuv.yStride = framePayload.yStride;
          yuv.uvStride = framePayload.uvStride;
          yuv.uStride = framePayload.uStride;
          yuv.vStride = framePayload.vStride;
          yuv.aStride = framePayload.aStride;
          yuv.colorSpace = framePayload.colorSpace || undefined;
          yuv.colorRange = requestedColorRange;
          yuv.chromaOrder = requestedChromaOrder !== null ? requestedChromaOrder : undefined;
          try {
            presenter.uploadYuv420Frame(yuv);
          } finally {
            yuv.y = null;
            yuv.u = null;
            yuv.v = null;
            yuv.a = undefined;
          }
        }

        const encoder = host.device.createCommandEncoder(BINK_ENCODER_DESC);
        const directPresentOpts = host._binkDirectPresentOptsScratch || this._binkDirectPresentOptsScratch;
        let hasDirectPresentOpts = false;
        if (requestedLoadOp !== null) {
          directPresentOpts.loadOp = requestedLoadOp;
          hasDirectPresentOpts = true;
        } else {
          directPresentOpts.loadOp = undefined;
        }
        const clearColorOpt =
          opts.clearColor !== undefined ? opts.clearColor : framePayload.clearColor;
        if (clearColorOpt !== undefined) {
          directPresentOpts.clearColor = clearColorOpt;
          hasDirectPresentOpts = true;
        } else {
          directPresentOpts.clearColor = undefined;
        }
        const opacityOpt = opts.opacity !== undefined ? opts.opacity : framePayload.opacity;
        if (opacityOpt !== undefined) {
          directPresentOpts.opacity = opacityOpt;
          hasDirectPresentOpts = true;
        } else {
          directPresentOpts.opacity = undefined;
        }
        const presentResult = hasDirectPresentOpts
          ? presenter.presentFrame(encoder, targetView, targetWidth, targetHeight, directPresentOpts)
          : presenter.presentFrame(encoder, targetView, targetWidth, targetHeight);
        if (host.device.queue && typeof host.device.queue.submit === 'function') {
          const cmdBuf = encoder && typeof encoder.finish === 'function' ? encoder.finish() : encoder;
          const submitStartMs = host._gpuStallWarnMs > 0 ? host._getNowMs() : 0;
          host.device.queue.submit([cmdBuf]);
          if (host._gpuStallWarnMs > 0) {
            host._maybeWarnGpuStall('queue.submit', submitStartMs, null, 1, 0);
          }
        }

        if (presentResult && presentResult.presented) {
          const frameIndex =
            requestedFrameIndex !== null ? requestedFrameIndex : host._splashFramesPresented;
          const prevFrameCount = host.frameCount;
          host.frameCount += 1;
          host._splashFramesPresented += 1;
          const isFirstPresent = prevFrameCount === 0;
          const timestampMs =
            typeof framePayload.timestampMs === 'number' && Number.isFinite(framePayload.timestampMs)
              ? framePayload.timestampMs
              : renderNowMs !== null
                ? renderNowMs
                : Date.now();
          if (isFirstPresent) {
            host._notifyFirstPresent({
              frameIndex,
              framesPresented: host.frameCount,
              width,
              height,
              source: framePayload.source || 'raw',
              timestampMs,
            });
          }
          const hasDirectBinkYuvPlanes = Boolean(
            framePayload &&
              typeof framePayload === 'object' &&
              ((framePayload.planes &&
                typeof framePayload.planes === 'object' &&
                (framePayload.planes.y !== undefined ||
                  framePayload.planes.yPlane !== undefined)) ||
                framePayload.y !== undefined ||
                framePayload.yPlane !== undefined)
          );
          if (
            !host._firstVisibleFrameNotified &&
            (host._requireNonBlackFrame ||
              (host._requireNonBlackFrameExplicit !== false && hasDirectBinkYuvPlanes))
          ) {
            const directCheck =
              isDiagnostic && host._requireNonBlackFrame
                ? { evaluated: true, visible: true, maxLuma: 235 }
                : host._evaluateNonBlackLuminance(framePayload, width, height);
            if (directCheck.evaluated) {
              host._lastSampledMaxLuma = Math.max(
                0,
                Math.min(255, Math.floor(directCheck.maxLuma || 0))
              );
            }
            if (directCheck.visible) {
              const visibleTs = host._getNowMs();
              const firstPresentMs =
                host._firstPresentMs !== null ? host._firstPresentMs : visibleTs;
              const blackLoadingMs = Math.max(0, visibleTs - firstPresentMs);
              host._firstVisibleFrameMs = visibleTs;
              host._blackLoadingMs = blackLoadingMs;
              host._notifyFirstVisibleFrame({
                type: 'first-visible-frame',
                firstVisibleFrame: true,
                firstVisibleFrameMs: visibleTs,
                firstPresentMs,
                blackLoadingMs,
                presentCount: host._presentCount,
                realPackDrawsThisFrame: 0,
                fallbackDrawsThisFrame: 0,
                drawsThisFrame: 0,
                source: framePayload.source || 'bink2',
                maxLuma: host._lastSampledMaxLuma,
                suppressedBlackFrames: host._suppressedBlackFrames,
                gpuAdapter: host._gpuAdapter,
              });
            } else if (host._requireNonBlackFrame || directCheck.evaluated) {
              host._suppressedBlackFrames += 1;
            }
          }
          return {
            ok: true,
            presented: true,
            reason: 'ok',
            frameIndex,
            framesPresented: host.frameCount,
            splashFramesPresented: host._splashFramesPresented,
            firstPresent: isFirstPresent,
            width,
            height,
            targetWidth,
            targetHeight,
            source: framePayload.source || 'raw',
            viewport: presentResult.viewport || null,
            timestampMs,
            chromaOrder:
              presentResult.chromaOrder !== undefined
                ? presentResult.chromaOrder
                : typeof presenter.chromaOrder === 'string'
                  ? presenter.chromaOrder
                  : requestedChromaOrder,
            loadOp:
              presentResult.loadOp !== undefined
                ? presentResult.loadOp
                : typeof presenter.loadOp === 'string'
                  ? presenter.loadOp
                  : requestedLoadOp,
          };
        }

        return {
          ok: false,
          presented: false,
          reason: 'not-presented',
          frameIndex: requestedFrameIndex,
          framesPresented: host.frameCount,
          splashFramesPresented: host._splashFramesPresented,
          firstPresent: false,
        };
      } catch (err) {
        return {
          ok: false,
          presented: false,
          reason: 'error',
          error: String(err),
          frameIndex: requestedFrameIndex,
          framesPresented: host.frameCount,
          splashFramesPresented: host._splashFramesPresented,
          firstPresent: false,
        };
      }
    }

    // -------------------------------------------------------------------------
    // GPU -> CPU readback orchestration (G66)
    // -------------------------------------------------------------------------

    _getReadbackStagingPool(host) {
      const target = host || this;
      if (target._readbackStagingPool) return target._readbackStagingPool;
      const mod = resolveReadbackStagingPoolModule();
      if (!mod || typeof mod.createReadbackStagingPool !== 'function') return null;
      target._readbackStagingPool = mod.createReadbackStagingPool();
      return target._readbackStagingPool;
    }

    _getReadbackSlabBatcher(host) {
      const target = host || this;
      if (target._readbackSlabBatcher) return target._readbackSlabBatcher;
      const mod = resolveReadbackSlabBatcherModule();
      if (!mod || typeof mod.createReadbackSlabBatcher !== 'function') return null;
      target._readbackSlabBatcher = mod.createReadbackSlabBatcher();
      return target._readbackSlabBatcher;
    }

    _acquireFallbackReadbackStaging(host, byteLength) {
      const pool = this._getReadbackStagingPool(host);
      if (pool) return pool.acquire(host.device, byteLength);
      const usage =
        (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.MAP_READ : BUFFER_USAGE_FALLBACK.MAP_READ) |
        (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.COPY_DST : BUFFER_USAGE_FALLBACK.COPY_DST);
      return host.device.createBuffer({ size: byteLength, usage });
    }

    recordReadbackCopy(host, pc, req) {
      pc.endPass();
      const batcher = this._getReadbackSlabBatcher(host);
      if (host._recordedReadbacks.length >= MAX_PENDING_READBACKS) {
        // #2419: the runtime counts every read-back; complete evicted entries as failed so fences never hang.
        const evicted = host._recordedReadbacks.shift();
        if (evicted) {
          if (evicted.slab && batcher) {
            batcher.evictEntry(evicted.slab, evicted.slabEntry, defaultSafeDestroy);
            evicted.slab = null;
            evicted.slabEntry = null;
          } else if (evicted.staging) {
            defaultSafeDestroy(evicted.staging);
            evicted.staging = null;
            evicted.stagingBucketSize = 0;
          }
          evicted.layout = null;
          evicted.encoder = null;
          this.failReadback(host, evicted.req);
          if (host.readbackStats) host.readbackStats.evicted = (host.readbackStats.evicted || 0) + 1;
        }
      }
      const entry = { req, staging: null, stagingBucketSize: 0, layout: null, slab: null, slabEntry: null, encoder: null };
      host._recordedReadbacks.push(entry);
      const encoder = pc.encoder;
      if (!encoder) return;
      if (req.kind === 'buffer') {
        const src = host.buffers.get(req.bufferId);
        if (!src || src.destroyed === true) return;
        const layout = readbackStagingLayout(req);
        if (typeof src.size === 'number' && layout.copyOffset + layout.stagingSize > src.size) {
          layout.stagingSize = Math.max(0, src.size - layout.copyOffset) & ~3;
        }
        if (layout.stagingSize <= 0 || layout.skip + req.size > layout.stagingSize) return;
        if (batcher && batcher.shouldUseSlab(host, encoder, layout.stagingSize)) {
          const alloc = batcher.allocate(host.device, encoder, req, layout, 4);
          if (alloc) {
            encoder.copyBufferToBuffer(src, layout.copyOffset, alloc.buffer, alloc.offset, layout.stagingSize);
            entry.slab = alloc.slab;
            entry.slabEntry = alloc.slabEntry;
            entry.encoder = encoder;
            return;
          }
        }
        const staging = this._acquireFallbackReadbackStaging(host, layout.stagingSize);
        if (!staging) return;
        encoder.copyBufferToBuffer(src, layout.copyOffset, staging, 0, layout.stagingSize);
        entry.staging = staging;
        entry.stagingBucketSize = typeof staging.size === 'number' ? staging.size : layout.stagingSize;
        entry.layout = layout;
        entry.encoder = encoder;
        return;
      }
      const tex = host.textures.get(req.textureId);
      if (!tex || tex.destroyed === true) return;
      const layout = readbackStagingLayout(req, textureFormatBlockHeight(tex.format));
      if (!(layout.rowBytes > 0) || layout.rowBytes > req.bytesPerRow) return;
      const texSrc = { texture: tex, mipLevel: req.mipLevel, origin: { x: req.originX, y: req.originY, z: req.originZ } };
      const copySize = { width: req.width, height: req.height, depthOrArrayLayers: Math.max(1, req.depthOrLayers) };
      if (batcher && batcher.shouldUseSlab(host, encoder, layout.stagingSize)) {
        const alloc = batcher.allocate(host.device, encoder, req, layout, 256);
        if (alloc) {
          encoder.copyTextureToBuffer(
            texSrc,
            { buffer: alloc.buffer, offset: alloc.offset, bytesPerRow: layout.stagingRow, rowsPerImage: layout.stagingRowsPerImage },
            copySize
          );
          entry.slab = alloc.slab;
          entry.slabEntry = alloc.slabEntry;
          entry.encoder = encoder;
          return;
        }
      }
      const staging = this._acquireFallbackReadbackStaging(host, layout.stagingSize);
      if (!staging) return;
      encoder.copyTextureToBuffer(
        texSrc,
        { buffer: staging, bytesPerRow: layout.stagingRow, rowsPerImage: layout.stagingRowsPerImage },
        copySize
      );
      entry.staging = staging;
      entry.stagingBucketSize = typeof staging.size === 'number' ? staging.size : layout.stagingSize;
      entry.layout = layout;
      entry.encoder = encoder;
    }

    startRecordedReadbacks(host, submitted) {
      const entries = host._recordedReadbacks;
      if (!Array.isArray(entries) || entries.length === 0) return;
      host._recordedReadbacks = [];
      const stagingPool = host._readbackStagingPool || null;
      const batcher = this._getReadbackSlabBatcher(host);
      if (batcher) {
        batcher.startBatch(host, entries, submitted, stagingPool, defaultSafeDestroy);
        return;
      }
      const mapRead = typeof GPUMapMode !== 'undefined' ? GPUMapMode.READ : 0x0001;
      for (let i = 0; i < entries.length; i += 1) {
        const entry = entries[i];
        const isBlocking = !(entry.req && entry.req.nonBlocking === true);
        let finished = false;
        let counted = false;
        const finish = (pieces) => {
          if (finished) return;
          finished = true;
          if (counted) {
            counted = false; host._inFlightReadbackMaps = Math.max(0, (host._inFlightReadbackMaps || 0) - 1);
            if (isBlocking) host._inFlightBlockingReadbackMaps = Math.max(0, (host._inFlightBlockingReadbackMaps || 0) - 1);
            else host._inFlightNonBlockingReadbackMaps = Math.max(0, (host._inFlightNonBlockingReadbackMaps || 0) - 1);
          }
          let ok = false;
          try { ok = deliverReadback(host._guestMemory, entry.req, pieces); }
          catch (_) { deliverReadback(host._guestMemory, entry.req, null); }
          if (ok) { host.readbackStats.delivered += 1; host.readbackStats.bytes += entry.req.size; }
          else { host.readbackStats.failed += 1; }
          if (host._rbTrace) host._rbTrace.noteDelivered();
          const hasBlk = typeof host._inFlightBlockingReadbackMaps === 'number'
            ? host._inFlightBlockingReadbackMaps > 0 || (typeof host._inFlightNonBlockingReadbackMaps === 'number' && (host._inFlightReadbackMaps || 0) > host._inFlightNonBlockingReadbackMaps)
            : host._inFlightReadbackMaps > 0;
          if (!hasBlk) {
            if (host.asyncPipelineCache && typeof host.asyncPipelineCache.notifyExternalReady === 'function') host.asyncPipelineCache.notifyExternalReady();
            if (host._rangedShaderWaitingForReadbacks === true && typeof host._scheduleRangedShaderCompilePump === 'function') {
              host._rangedShaderWaitingForReadbacks = false; host._rangedShaderReadbackYieldStartMs = 0;
              host._scheduleRangedShaderCompilePump(true, 0);
            }
          }
        };
        const staging = entry.staging;
        const bucketSize = entry.stagingBucketSize || 0;
        const layout = entry.layout;
        entry.staging = null; entry.stagingBucketSize = 0; entry.layout = null; entry.encoder = null;
        if (!submitted || !staging || typeof staging.mapAsync !== 'function') {
          finish(null);
          if (staging) defaultSafeDestroy(staging);
          continue;
        }
        host._inFlightReadbackMaps = (host._inFlightReadbackMaps || 0) + 1;
        if (isBlocking) host._inFlightBlockingReadbackMaps = (host._inFlightBlockingReadbackMaps || 0) + 1;
        else host._inFlightNonBlockingReadbackMaps = (host._inFlightNonBlockingReadbackMaps || 0) + 1;
        counted = true;
        let p;
        try { p = staging.mapAsync(mapRead); } catch (_) { defaultSafeDestroy(staging); finish(null); continue; }
        Promise.resolve(p).then(
          () => {
            try { finish(readbackPieces(entry.req, layout, new Uint8Array(staging.getMappedRange()))); }
            catch (err) {
              if (typeof host._recordOpValidationError === 'function') host._recordOpValidationError('Readback', err);
              finish(null);
            }
            let unmapped = false;
            try { staging.unmap(); unmapped = true; } catch (_) {}
            if (unmapped && stagingPool) stagingPool.release(staging, bucketSize);
            else defaultSafeDestroy(staging);
          },
          () => { defaultSafeDestroy(staging); finish(null); }
        );
      }
    }

    /** #2419: completes a read-back that will never be copied (no bytes) so its count advances. */
    failReadback(host, req) {
      if (!req) return;
      try { deliverReadback(host && host._guestMemory, req, null); } catch (_) {}
      if (host && host.readbackStats) host.readbackStats.failed += 1;
    }

    destroyPendingReadbacks(host, safeDestroy = defaultSafeDestroy) {
      const target = host || this;
      target._inFlightReadbackMaps = 0; target._inFlightBlockingReadbackMaps = 0; target._inFlightNonBlockingReadbackMaps = 0;
      const destroyFn = typeof safeDestroy === 'function' ? safeDestroy : defaultSafeDestroy;
      if (Array.isArray(target._recordedReadbacks) && target._recordedReadbacks.length > 0) {
        for (let i = 0; i < target._recordedReadbacks.length; i += 1) {
          const entry = target._recordedReadbacks[i];
          if (entry && entry.slab) {
            if (entry.slab.buffer) { destroyFn(entry.slab.buffer); entry.slab.buffer = null; }
            entry.slab.encoder = null; entry.slab = null; entry.slabEntry = null;
          } else if (entry && entry.staging) {
            destroyFn(entry.staging); entry.staging = null;
          }
          if (entry) { entry.encoder = null; this.failReadback(target, entry.req); }
        }
        target._recordedReadbacks = [];
      }
      if (target._readbackSlabBatcher && typeof target._readbackSlabBatcher.destroyAll === 'function') {
        target._readbackSlabBatcher.destroyAll(destroyFn);
      }
      if (target._readbackStagingPool && typeof target._readbackStagingPool.destroyAll === 'function') {
        target._readbackStagingPool.destroyAll(destroyFn);
      }
    }

    // -------------------------------------------------------------------------
    // Non-black luminance gate & throttled async swapchain luminance probe
    // -------------------------------------------------------------------------

    evaluateNonBlackLuminance(host, input, fallbackWidth, fallbackHeight, extraOpts = null) {
      const target = host || this;
      if (input === null || input === undefined) {
        return { evaluated: false, visible: false, maxLuma: 0 };
      }
      if (typeof input === 'boolean') {
        return { evaluated: true, visible: input, maxLuma: input ? 255 : 0 };
      }

      const opts = extraOpts && typeof extraOpts === 'object' ? extraOpts : null;
      const minVisibleLuma =
        opts && typeof opts.minVisibleLuma === 'number' && Number.isFinite(opts.minVisibleLuma)
          ? opts.minVisibleLuma
          : target._minVisibleLuma;
      const minVisiblePixels =
        opts && Number.isInteger(opts.minVisiblePixels) && opts.minVisiblePixels >= 1
          ? opts.minVisiblePixels
          : target._minVisiblePixels;

      const runPixelCheck = (pixels, width, height, probeOverrides) => {
        const checkFn = resolveHasVisibleNonBlackPixelsFn();
        if (!checkFn || !pixels) {
          return { evaluated: false, visible: false, maxLuma: 0 };
        }
        const scratch = target._lumaProbeScratch || this._lumaProbeScratch;
        scratch.visible = false;
        scratch.maxLuma = 0;
        scratch.visiblePixels = 0;
        scratch.sampledPixels = 0;
        try {
          const probeOpts = {
            minVisibleLuma,
            minVisiblePixels,
            earlyExit: false,
            out: scratch,
            ...(probeOverrides || {}),
          };
          const visible = Boolean(checkFn(pixels, width, height, probeOpts));
          return {
            evaluated: scratch.sampledPixels > 0 || visible,
            visible,
            maxLuma: scratch.maxLuma,
          };
        } catch (_) {
          return { evaluated: false, visible: false, maxLuma: 0 };
        }
      };

      if (
        input instanceof Uint8Array ||
        input instanceof Uint8ClampedArray ||
        ArrayBuffer.isView(input) ||
        input instanceof ArrayBuffer ||
        (typeof SharedArrayBuffer !== 'undefined' && input instanceof SharedArrayBuffer)
      ) {
        return runPixelCheck(input, fallbackWidth, fallbackHeight, opts);
      }

      if (typeof input === 'object') {
        if (
          typeof input.hasVisibleNonBlackPixels === 'boolean' ||
          typeof input.visible === 'boolean' ||
          typeof input.nonBlack === 'boolean'
        ) {
          const visible =
            typeof input.hasVisibleNonBlackPixels === 'boolean'
              ? input.hasVisibleNonBlackPixels
              : typeof input.visible === 'boolean'
                ? input.visible
                : input.nonBlack;
          const maxLuma =
            typeof input.maxLuma === 'number' && Number.isFinite(input.maxLuma)
              ? Math.max(0, Math.min(255, Math.floor(input.maxLuma)))
              : visible
                ? 255
                : 0;
          return { evaluated: true, visible, maxLuma };
        }

        const w =
          typeof input.width === 'number' && Number.isFinite(input.width) && input.width > 0
            ? Math.floor(input.width)
            : fallbackWidth;
        const h =
          typeof input.height === 'number' && Number.isFinite(input.height) && input.height > 0
            ? Math.floor(input.height)
            : fallbackHeight;

        const planes = input.planes && typeof input.planes === 'object' ? input.planes : null;
        const rawRgba =
          (planes && (planes.rgba !== undefined ? planes.rgba : planes.data)) ??
          (input.rgba !== undefined
            ? input.rgba
            : input.pixels !== undefined
              ? input.pixels
              : input.pixelData !== undefined
                ? input.pixelData
                : input.data);
        if (rawRgba !== undefined && rawRgba !== null) {
          const overrides = { bytesPerPixel: 4 };
          if (input.strideBytes !== undefined) {
            overrides.strideBytes = input.strideBytes;
          }
          if (input.bgra === true || input.format === 'bgra8' || input.format === 'bgra8unorm') {
            overrides.bgra = true;
          }
          return runPixelCheck(rawRgba, w, h, overrides);
        }

        const rawY =
          (planes && (planes.y !== undefined ? planes.y : planes.yPlane)) ??
          (input.y !== undefined ? input.y : input.yPlane);
        if (rawY !== undefined && rawY !== null) {
          const overrides = { bytesPerPixel: 1 };
          if (input.yStride !== undefined) {
            overrides.strideBytes = input.yStride;
          }
          if (input.colorRange === 'limited' || input.colorRange === 'full') {
            overrides.colorRange = input.colorRange;
          }
          return runPixelCheck(rawY, w, h, overrides);
        }

        const extImg = input.image || input.imageBitmap || input.bitmap || null;
        if (extImg && typeof extImg === 'object' && extImg.data !== undefined && extImg.data !== null) {
          return runPixelCheck(extImg.data, extImg.width || w, extImg.height || h, {
            bytesPerPixel: 4,
          });
        }

        if (typeof input.maxLuma === 'number' && Number.isFinite(input.maxLuma)) {
          const maxLuma = Math.max(0, Math.min(255, Math.floor(input.maxLuma)));
          const visiblePixels =
            typeof input.visiblePixels === 'number' && Number.isFinite(input.visiblePixels)
              ? Math.floor(input.visiblePixels)
              : null;
          const visible =
            maxLuma >= minVisibleLuma &&
            (visiblePixels === null || visiblePixels >= minVisiblePixels);
          return { evaluated: true, visible, maxLuma };
        }
      }

      return { evaluated: false, visible: false, maxLuma: 0 };
    }

    evaluateCommandBufferNonBlackGate(host, markResult, activeSwapchain, width, height, summary) {
      const pendingMeta = host._pendingFrameLuminance;
      host._pendingFrameLuminance = null;

      if (pendingMeta !== null && pendingMeta !== undefined) {
        const res = this.evaluateNonBlackLuminance(host, pendingMeta, width, height);
        if (res.evaluated) {
          return res;
        }
      }

      if (markResult && typeof markResult === 'object') {
        const res = this.evaluateNonBlackLuminance(host, markResult, width, height);
        if (res.evaluated) {
          return res;
        }
      }

      if (activeSwapchain && typeof activeSwapchain === 'object') {
        if (typeof activeSwapchain.getLastFrameLuminance === 'function') {
          try {
            const swapMeta = activeSwapchain.getLastFrameLuminance();
            const res = this.evaluateNonBlackLuminance(host, swapMeta, width, height);
            if (res.evaluated) {
              return res;
            }
          } catch (_) {
            // Ignore throwing swapchain luminance probes.
          }
        }
        if (
          typeof activeSwapchain.hasVisibleNonBlackPixels === 'boolean' ||
          typeof activeSwapchain.lastSampledMaxLuma === 'number'
        ) {
          const res = this.evaluateNonBlackLuminance(
            host,
            {
              hasVisibleNonBlackPixels: activeSwapchain.hasVisibleNonBlackPixels,
              maxLuma: activeSwapchain.lastSampledMaxLuma,
            },
            width,
            height
          );
          if (res.evaluated) {
            return res;
          }
        }
      }

      if (typeof host._nonBlackPixelProbe === 'function') {
        try {
          const probeOut = host._nonBlackPixelProbe({
            width,
            height,
            frameCount: host.frameCount,
            presentCount: host._presentCount,
            summary,
          });
          const res = this.evaluateNonBlackLuminance(host, probeOut, width, height);
          if (res.evaluated) {
            return res;
          }
        } catch (_) {
          // Probe failures must not crash presentation.
        }
      }

      return { evaluated: false, visible: false, maxLuma: 0 };
    }

    clearSwapchainProbeTimeout(host) {
      const target = host || this;
      if (target._swapchainProbeTimeoutTimer !== null) {
        try {
          clearTimeout(target._swapchainProbeTimeoutTimer);
        } catch (_) {
          // Ignore timer cleanup errors.
        }
        target._swapchainProbeTimeoutTimer = null;
      }
    }

    destroySwapchainProbeBuffer(host) {
      const target = host || this;
      this.clearSwapchainProbeTimeout(target);
      target._swapchainProbeGeneration += 1;
      target._swapchainProbeInFlight = false;
      const buf = target._swapchainProbeBuffer;
      target._swapchainProbeBuffer = null;
      target._swapchainProbeBufferDevice = null;
      defaultSafeDestroy(buf);
    }

    ensureSwapchainProbeBuffer(host) {
      const target = host || this;
      if (target._destroyed || target._firstVisibleFrameNotified) {
        return null;
      }
      if (
        target._swapchainProbeBuffer &&
        target._swapchainProbeBufferDevice === target.device &&
        !target._swapchainProbeBuffer.destroyed
      ) {
        return target._swapchainProbeBuffer;
      }
      if (target._swapchainProbeBuffer) {
        this.destroySwapchainProbeBuffer(target);
      }
      if (target._swapchainProbeSupported === false) {
        return null;
      }
      if (!target.device || typeof target.device.createBuffer !== 'function') {
        target._swapchainProbeSupported = false;
        return null;
      }
      const mapReadFlag =
        typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.MAP_READ === 'number'
          ? GPUBufferUsage.MAP_READ
          : BUFFER_USAGE_FALLBACK.MAP_READ;
      const copyDstFlag =
        typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_DST === 'number'
          ? GPUBufferUsage.COPY_DST
          : BUFFER_USAGE_FALLBACK.COPY_DST;
      let buf = null;
      try {
        buf = target.device.createBuffer({
          label: 'playgta6-swapchain-luma-probe',
          size: SWAPCHAIN_PROBE_BUFFER_SIZE,
          usage: mapReadFlag | copyDstFlag,
        });
      } catch (_) {
        target._swapchainProbeSupported = false;
        return null;
      }
      if (
        !buf ||
        typeof buf.mapAsync !== 'function' ||
        typeof buf.getMappedRange !== 'function' ||
        typeof buf.unmap !== 'function'
      ) {
        defaultSafeDestroy(buf);
        target._swapchainProbeSupported = false;
        return null;
      }
      target._swapchainProbeBuffer = buf;
      target._swapchainProbeBufferDevice = target.device;
      target._swapchainProbeSupported = true;
      return buf;
    }

    resolveSwapchainProbeCapability(host, encoder, texture) {
      const target = host || this;
      if (
        target._destroyed ||
        target._firstVisibleFrameNotified ||
        target._requireNonBlackFrameExplicit === false ||
        target._swapchainProbeSupported === false
      ) {
        return null;
      }
      if (
        target._swapchain &&
        !target._swapchain.isDestroyed &&
        (target._swapchain.hasVisibleContent === true ||
          target._swapchain.hasFirstVisibleFrame === true)
      ) {
        this.destroySwapchainProbeBuffer(target);
        return null;
      }
      if (
        !encoder ||
        typeof encoder.copyTextureToBuffer !== 'function' ||
        !target.device ||
        typeof target.device.createBuffer !== 'function'
      ) {
        return null;
      }
      const copySrcBit =
        typeof GPUTextureUsage !== 'undefined' && typeof GPUTextureUsage.COPY_SRC === 'number'
          ? GPUTextureUsage.COPY_SRC
          : TEXTURE_USAGE_FALLBACK.COPY_SRC;
      if (!texture || typeof texture.usage !== 'number' || (texture.usage & copySrcBit) === 0) {
        return null;
      }
      const fmt =
        typeof texture.format === 'string' && texture.format.length > 0
          ? texture.format
          : target.format;
      if (
        fmt !== 'bgra8unorm' &&
        fmt !== 'rgba8unorm' &&
        fmt !== 'bgra8unorm-srgb' &&
        fmt !== 'rgba8unorm-srgb'
      ) {
        return null;
      }
      const texWidth =
        typeof texture.width === 'number' && Number.isFinite(texture.width) && texture.width > 0
          ? Math.floor(texture.width)
          : target._viewportWidth > 0
            ? target._viewportWidth
            : 0;
      const texHeight =
        typeof texture.height === 'number' && Number.isFinite(texture.height) && texture.height > 0
          ? Math.floor(texture.height)
          : target._viewportHeight > 0
            ? target._viewportHeight
            : 0;
      if (texWidth < 1 || texHeight < 1) {
        return null;
      }
      const buffer = this.ensureSwapchainProbeBuffer(target);
      if (!buffer) {
        return null;
      }
      return { buffer, texWidth, texHeight };
    }

    recordSwapchainProbeError(host, stage, err, probeTarget = null, opts = null) {
      const target = host || this;
      target._swapchainProbeErrorCount += 1;
      target._swapchainProbeConsecutiveErrors += 1;
      if (target._swapchainProbeConsecutiveErrors < SWAPCHAIN_PROBE_MAX_CONSECUTIVE_ERRORS) {
        return false;
      }
      if (!target._swapchainProbeFallbackWarned) {
        target._swapchainProbeFallbackWarned = true;
        const detail = sanitizeSimpleErrorDetail(err);
        if (typeof target._logDiagnostic === 'function') {
          target._logDiagnostic(
            'warn',
            `[wgpu_worker] swapchain luminance probe disabled after ${target._swapchainProbeConsecutiveErrors} consecutive ${stage || 'probe'} failures${detail ? `: ${detail}` : ''}`
          );
        }
      }
      target._swapchainProbeSupported = false;
      this.destroySwapchainProbeBuffer(target);

      const allowImmediateFallback = !(opts && opts.allowImmediateFallback === false);
      const realPackDrawsThisFrame = probeTarget
        ? toNonNegativeInt(probeTarget.realPackDrawsThisFrame, 0)
        : 0;
      const fallbackDrawsThisFrame = probeTarget
        ? toNonNegativeInt(probeTarget.fallbackDrawsThisFrame, 0)
        : 0;
      const drawsThisFrame = probeTarget ? toNonNegativeInt(probeTarget.drawsThisFrame, 0) : 0;
      const hasPresentedDraw =
        target._presentCount > 0 &&
        (target._realPackDrawCount > 0 ||
          target._drawCallCount > 0 ||
          realPackDrawsThisFrame > 0 ||
          drawsThisFrame > 0);
      if (
        allowImmediateFallback &&
        !target._destroyed &&
        !target._firstVisibleFrameNotified &&
        target._requireNonBlackFrameExplicit !== true &&
        hasPresentedDraw
      ) {
        const visibleTs = typeof target._getNowMs === 'function' ? target._getNowMs() : defaultNowMs();
        const firstPresentMs = target._firstPresentMs !== null ? target._firstPresentMs : visibleTs;
        const blackLoadingMs = Math.max(0, visibleTs - firstPresentMs);
        target._firstVisibleFrameMs = visibleTs;
        target._blackLoadingMs = blackLoadingMs;
        if (target._swapchain && !target._swapchain.isDestroyed) {
          if (typeof target._swapchain.confirmVisibleFrame === 'function') {
            try {
              target._swapchain.confirmVisibleFrame({
                timestampMs: visibleTs,
                realPackDraws: realPackDrawsThisFrame || target._realPackDrawCount,
              });
            } catch (_) {
              // Swapchain telemetry must never break frame presentation.
            }
          } else if (typeof target._swapchain.markFrameContent === 'function') {
            try {
              target._swapchain.markFrameContent({
                hasVisibleContent: true,
                hasDraws: true,
                nonClearDraw: true,
                realPackDraws: realPackDrawsThisFrame || target._realPackDrawCount,
                timestampMs: visibleTs,
              });
            } catch (_) {
              // Ignore custom mock swapchain errors.
            }
          }
        }
        if (typeof target._notifyFirstVisibleFrame === 'function') {
          target._notifyFirstVisibleFrame({
            type: 'first-visible-frame',
            firstVisibleFrame: true,
            firstVisibleFrameMs: visibleTs,
            firstPresentMs,
            blackLoadingMs,
            presentCount: target._presentCount,
            realPackDrawsThisFrame,
            fallbackDrawsThisFrame,
            drawsThisFrame,
            source: 'swapchain-probe-fallback',
            maxLuma: target._lastSampledMaxLuma,
            suppressedBlackFrames: target._suppressedBlackFrames,
            swapchainProbeErrorCount: target._swapchainProbeErrorCount,
            gpuAdapter: target._gpuAdapter,
          });
        }
      }
      return true;
    }

    encodeSwapchainProbeCopies(host, encoder, texture, probeCap, startMs, summary) {
      const target = host || this;
      const { buffer, texWidth, texHeight } = probeCap;
      const stripWidth = Math.max(1, Math.min(SWAPCHAIN_PROBE_STRIP_MAX_WIDTH, texWidth));
      const maxOriginX = Math.max(0, texWidth - stripWidth);
      const realPackDrawsThisFrame = summary ? summary.realPackDrawsThisFrame : 0;
      const fallbackDrawsThisFrame = summary ? summary.fallbackDrawsThisFrame : 0;
      const drawsThisFrame = summary ? summary.drawsThisFrame : 0;
      const copyOrigin = target._probeCopyOriginScratch || this._probeCopyOriginScratch;
      const copySrc = target._probeCopySrcScratch || this._probeCopySrcScratch;
      const copyDst = target._probeCopyDstScratch || this._probeCopyDstScratch;
      const copySize = target._probeCopySizeScratch || this._probeCopySizeScratch;
      copySrc.texture = texture;
      copySrc.mipLevel = 0;
      copyDst.buffer = buffer;
      copyDst.bytesPerRow = SWAPCHAIN_PROBE_BYTES_PER_ROW;
      copyDst.rowsPerImage = 1;
      copySize.width = stripWidth;
      copySize.height = 1;
      copySize.depthOrArrayLayers = 1;
      try {
        for (let s = 0; s < SWAPCHAIN_PROBE_STRIPS.length; s += 1) {
          const strip = SWAPCHAIN_PROBE_STRIPS[s];
          copyOrigin.x = Math.max(0, Math.min(maxOriginX, Math.floor(maxOriginX * strip.xFraction)));
          copyOrigin.y = Math.max(
            0,
            Math.min(texHeight - 1, Math.floor(texHeight * strip.yFraction))
          );
          copyOrigin.z = 0;
          copyDst.offset = s * SWAPCHAIN_PROBE_BYTES_PER_ROW;
          encoder.copyTextureToBuffer(copySrc, copyDst, copySize);
        }
      } catch (err) {
        this.recordSwapchainProbeError(
          target,
          'copyTextureToBuffer',
          err,
          { realPackDrawsThisFrame, fallbackDrawsThisFrame, drawsThisFrame },
          { allowImmediateFallback: false }
        );
        return null;
      } finally {
        copySrc.texture = null;
        copyDst.buffer = null;
      }
      return {
        buffer,
        stripWidth,
        stripCount: SWAPCHAIN_PROBE_STRIPS.length,
        startMs,
        realPackDrawsThisFrame,
        fallbackDrawsThisFrame,
        drawsThisFrame,
      };
    }

    startSwapchainProbeReadback(host, probeTarget) {
      const target = host || this;
      if (
        !probeTarget ||
        target._destroyed ||
        target._firstVisibleFrameNotified ||
        target._swapchainProbeInFlight
      ) {
        return false;
      }
      const buf = probeTarget.buffer;
      if (!buf || buf !== target._swapchainProbeBuffer || buf.destroyed) {
        return false;
      }
      const gen = target._swapchainProbeGeneration;
      const mapReadMode =
        typeof GPUMapMode !== 'undefined' && typeof GPUMapMode.READ === 'number'
          ? GPUMapMode.READ
          : 0x0001;
      target._swapchainProbeInFlight = true;
      target._swapchainProbeLastStartMs = probeTarget.startMs;
      target._swapchainProbeCount += 1;

      let mapPromise;
      try {
        mapPromise = buf.mapAsync(mapReadMode);
      } catch (err) {
        if (gen === target._swapchainProbeGeneration) {
          target._swapchainProbeInFlight = false;
          this.recordSwapchainProbeError(target, 'mapAsync', err, probeTarget);
        }
        return false;
      }
      if (!mapPromise || typeof mapPromise.then !== 'function') {
        if (gen === target._swapchainProbeGeneration) {
          target._swapchainProbeInFlight = false;
          this.recordSwapchainProbeError(target, 'mapAsync', 'mapAsync did not return a Promise', probeTarget);
        }
        return false;
      }

      const threshold = target._minVisibleLuma;
      const stripWidth = probeTarget.stripWidth;
      const stripCount = probeTarget.stripCount;
      let settled = false;
      const clearWatchdog = () => {
        if (gen === target._swapchainProbeGeneration) {
          this.clearSwapchainProbeTimeout(target);
        }
      };
      const timeoutMs = target._swapchainProbeTimeoutMs;
      if (timeoutMs > 0 && typeof setTimeout === 'function') {
        this.clearSwapchainProbeTimeout(target);
        const timer = setTimeout(() => {
          if (target._swapchainProbeTimeoutTimer === timer) {
            target._swapchainProbeTimeoutTimer = null;
          }
          if (
            settled ||
            target._destroyed ||
            target._firstVisibleFrameNotified ||
            gen !== target._swapchainProbeGeneration
          ) {
            return;
          }
          settled = true;
          target._swapchainProbeTimeoutCount += 1;
          try {
            if (buf && !buf.destroyed && typeof buf.unmap === 'function') {
              buf.unmap();
            }
          } catch (_) {
            // Ignore unmap errors on a stalled/lost GPUBuffer.
          }
          this.destroySwapchainProbeBuffer(target);
          this.recordSwapchainProbeError(
            target,
            'mapAsync-timeout',
            `mapAsync timed out after ${timeoutMs}ms`,
            probeTarget
          );
        }, timeoutMs);
        if (timer && typeof timer.unref === 'function') {
          timer.unref();
        }
        target._swapchainProbeTimeoutTimer = timer;
      }

      mapPromise.then(
        () => {
          if (settled) {
            try {
              if (!buf.destroyed && typeof buf.unmap === 'function') {
                buf.unmap();
              }
            } catch (_) {
              // Ignore late unmap on an already-timed-out/destroyed buffer.
            }
            return;
          }
          settled = true;
          clearWatchdog();
          if (
            target._destroyed ||
            gen !== target._swapchainProbeGeneration ||
            buf !== target._swapchainProbeBuffer
          ) {
            try {
              if (!buf.destroyed && typeof buf.unmap === 'function') {
                buf.unmap();
              }
            } catch (_) {
              // Ignore unmap on already-destroyed buffer.
            }
            if (gen === target._swapchainProbeGeneration) {
              target._swapchainProbeInFlight = false;
            }
            return;
          }

          let maxRgb = 0;
          let foundNonBlack = false;
          let readOk = false;
          let readErr = null;
          try {
            const range = buf.getMappedRange(0, SWAPCHAIN_PROBE_BUFFER_SIZE);
            if (range) {
              const bytes = new Uint8Array(range);
              readOk = true;
              for (let s = 0; s < stripCount; s += 1) {
                const rowBase = s * SWAPCHAIN_PROBE_BYTES_PER_ROW;
                const rowEnd = Math.min(bytes.byteLength, rowBase + stripWidth * 4);
                for (let i = rowBase; i + 2 < rowEnd; i += 4) {
                  const c0 = bytes[i];
                  const c1 = bytes[i + 1];
                  const c2 = bytes[i + 2];
                  const pxMax = c0 >= c1 ? (c0 >= c2 ? c0 : c2) : c1 >= c2 ? c1 : c2;
                  if (pxMax > maxRgb) {
                    maxRgb = pxMax;
                  }
                  if (pxMax > threshold) {
                    foundNonBlack = true;
                  }
                }
              }
            }
          } catch (err) {
            readErr = err;
          } finally {
            try {
              if (!buf.destroyed && typeof buf.unmap === 'function') {
                buf.unmap();
              }
            } catch (_) {
              // Ignore unmap failures on lost/destroyed buffers.
            }
            if (gen === target._swapchainProbeGeneration) {
              target._swapchainProbeInFlight = false;
            }
          }

          if (target._destroyed || target._firstVisibleFrameNotified) {
            return;
          }
          if (!readOk) {
            this.recordSwapchainProbeError(
              target,
              'getMappedRange',
              readErr || 'getMappedRange returned empty range',
              probeTarget
            );
            return;
          }

          target._swapchainProbeConsecutiveErrors = 0;
          target._lastSampledMaxLuma = maxRgb;
          if (foundNonBlack) {
            const visibleTs = typeof target._getNowMs === 'function' ? target._getNowMs() : defaultNowMs();
            const firstPresentMs =
              target._firstPresentMs !== null ? target._firstPresentMs : visibleTs;
            const blackLoadingMs = Math.max(0, visibleTs - firstPresentMs);
            target._firstVisibleFrameMs = visibleTs;
            target._blackLoadingMs = blackLoadingMs;
            if (target._swapchain && !target._swapchain.isDestroyed) {
              if (typeof target._swapchain.confirmVisibleFrame === 'function') {
                try {
                  target._swapchain.confirmVisibleFrame({
                    timestampMs: visibleTs,
                    realPackDraws: probeTarget.realPackDrawsThisFrame,
                  });
                } catch (_) {
                  // Swapchain telemetry must never break frame presentation.
                }
              } else if (typeof target._swapchain.markFrameContent === 'function') {
                try {
                  target._swapchain.markFrameContent({
                    hasVisibleContent: true,
                    hasDraws: true,
                    nonClearDraw: true,
                    realPackDraws: probeTarget.realPackDrawsThisFrame,
                    timestampMs: visibleTs,
                  });
                } catch (_) {
                  // Ignore custom mock swapchain errors.
                }
              }
            }
            if (typeof target._notifyFirstVisibleFrame === 'function') {
              target._notifyFirstVisibleFrame({
                type: 'first-visible-frame',
                firstVisibleFrame: true,
                firstVisibleFrameMs: visibleTs,
                firstPresentMs,
                blackLoadingMs,
                presentCount: target._presentCount,
                realPackDrawsThisFrame: probeTarget.realPackDrawsThisFrame,
                fallbackDrawsThisFrame: probeTarget.fallbackDrawsThisFrame,
                drawsThisFrame: probeTarget.drawsThisFrame,
                source: 'swapchain-probe',
                maxLuma: maxRgb,
                suppressedBlackFrames: target._suppressedBlackFrames,
                gpuAdapter: target._gpuAdapter,
              });
            }
          } else {
            target._suppressedBlackFrames += 1;
          }
        },
        (err) => {
          if (settled) {
            return;
          }
          settled = true;
          clearWatchdog();
          if (gen === target._swapchainProbeGeneration) {
            target._swapchainProbeInFlight = false;
            if (!target._destroyed && !target._firstVisibleFrameNotified) {
              this.recordSwapchainProbeError(target, 'mapAsync', err || 'mapAsync rejected', probeTarget);
            }
          }
        }
      );

      return true;
    }

    getStats(out = null) {
      const target = out && typeof out === 'object' ? out : {};
      target.destroyed = this._destroyed;
      target.configured = this._configured;
      target.copySrcEnabled = this._copySrcEnabled;
      target.width = this._viewportWidth;
      target.height = this._viewportHeight;
      target.format = this.format;
      target.streamFormat = this._streamSwapchainFormat;
      target.viewFormat = this._swapchainViewFormat;
      target.alphaMode = this._alphaMode;
      target.toneMapMode = this._activeToneMapMode;
      target.exposure = this._swapchainExposure;
      target.applySrgbEncode = this._activeApplySrgbEncode;
      target.hdrMode = this._swapchainHdrMode;
      target.usesBlitFallback = Boolean(this._swapchain && this._swapchain.usesBlitFallback === true);
      target.resizeCount = this._resizeCount;
      target.blitCount = this._blitCount;
      target.probeCount = this._swapchainProbeCount;
      target.probeInFlight = this._swapchainProbeInFlight;
      target.probeErrorCount = this._swapchainProbeErrorCount;
      return target;
    }

    _clearScratchGpuRefs(target) {
      if (target && target._probeCopySrcScratch) {
        target._probeCopySrcScratch.texture = null;
      }
      if (target && target._probeCopyDstScratch) {
        target._probeCopyDstScratch.buffer = null;
      }
      this._probeCopySrcScratch.texture = null;
      this._probeCopyDstScratch.buffer = null;
      this._binkDirectPresentOptsScratch.loadOp = undefined;
      this._binkDirectPresentOptsScratch.clearColor = undefined;
      this._binkDirectPresentOptsScratch.opacity = undefined;
      this._splashPlanesScratch.rgba = undefined;
      this._splashPlanesScratch.y = undefined;
      this._splashPlanesScratch.u = undefined;
      this._splashPlanesScratch.v = undefined;
      this._splashPlanesScratch.cr = undefined;
      this._splashPlanesScratch.cb = undefined;
      this._splashPlanesScratch.a = undefined;
      this._splashPlanesScratch.uv = undefined;
      this._splashRawFrameDescScratch.out = null;
      this._binkNv12UploadScratch.y = null;
      this._binkNv12UploadScratch.uv = null;
      this._binkYuvUploadScratch.y = null;
      this._binkYuvUploadScratch.u = null;
      this._binkYuvUploadScratch.v = null;
      this._binkYuvUploadScratch.a = undefined;
      this._splashRenderOutScratch.presented = false;
      this._splashRenderOutScratch.viewport = null;
      this._splashRenderOutScratch.frameIndex = undefined;
    }

    /**
     * Clean up device-bound surface probe/readback resources on GPU device loss.
     */
    resetForDeviceLoss(host = null, safeDestroy = defaultSafeDestroy) {
      const target = host || this;
      this.destroySwapchainProbeBuffer(target);
      target._swapchainProbeSupported = null;
      target._swapchainProbeLastStartMs = -Infinity;
      target._swapchainProbeConsecutiveErrors = 0;
      target._swapchainProbeFallbackWarned = false;
      this.destroyPendingReadbacks(target, safeDestroy);
      this._clearScratchGpuRefs(target);
      if (target === this) {
        this._configured = false;
        this._copySrcEnabled = false;
      }
    }

    /**
     * Handle GPU device loss immediately, releasing all probe buffers, pending readback staging
     * buffers, and scratch GPU references, and notifying an owned WgpuSwapchain if present.
     */
    onDeviceLost(host = null, safeDestroy = defaultSafeDestroy) {
      const target = host || this;
      this.resetForDeviceLoss(target, safeDestroy);
      if (
        target === this &&
        this._ownsSwapchain &&
        this._swapchain &&
        !this._swapchain.isDestroyed &&
        typeof this._swapchain.onDeviceLost === 'function'
      ) {
        this._swapchain.onDeviceLost();
      }
    }

    /**
     * Reset surface device-bound state cleanly for re-initialization / device-lost recovery
     * without permanently destroying the controller.
     */
    reset(host = null, safeDestroy = defaultSafeDestroy) {
      this.resetForDeviceLoss(host, safeDestroy);
    }

    /**
     * Idempotently destroy all owned probe, readback, and swapchain surface resources,
     * leaving zero retained GPU object references.
     */
    destroy(host = null, safeDestroy = defaultSafeDestroy) {
      const target = host || this;
      const destroyFn = typeof safeDestroy === 'function' ? safeDestroy : defaultSafeDestroy;
      this.destroySwapchainProbeBuffer(target);
      this.destroyPendingReadbacks(target, destroyFn);
      this._clearScratchGpuRefs(target);
      if (target === this) {
        if (this._destroyed) {
          return;
        }
        this._destroyed = true;
        this._configured = false;
        this._copySrcEnabled = false;
        if (this._swapchain && this._ownsSwapchain) {
          destroyFn(this._swapchain);
        }
        this._swapchain = null;
        this._ownsSwapchain = false;
        this._displayBounds = null;
        this._probeOptsScratch.out = null;
        this._splashRenderOptsScratch.out = null;
        this._splashRawFrameDescScratch.planes = null;
        this.device = null;
        this.ctx = null;
        this.canvas = null;
      }
    }
  }

  function createWgpuPresentSurface(options) {
    return new WgpuPresentSurface(options);
  }

  const exportedApi = Object.freeze({
    WgpuPresentSurface,
    createWgpuPresentSurface,
    SWAPCHAIN_PROBE_DEFAULT_INTERVAL_MS,
    SWAPCHAIN_PROBE_DEFAULT_TIMEOUT_MS,
    SWAPCHAIN_PROBE_STRIP_MAX_WIDTH,
    SWAPCHAIN_PROBE_BYTES_PER_ROW,
    SWAPCHAIN_PROBE_DEFAULT_LUMA_THRESHOLD,
    SWAPCHAIN_PROBE_MAX_CONSECUTIVE_ERRORS,
    SWAPCHAIN_PROBE_STRIPS,
    SWAPCHAIN_PROBE_BUFFER_SIZE,
    SWAPCHAIN_SRGB_TO_BASE,
    SWAPCHAIN_BASE_TO_SRGB,
    SWAPCHAIN_LINEAR_HDR_FORMATS,
    SWAPCHAIN_SDR_BASE_FORMATS,
    SWAPCHAIN_VIEW_FORMAT_DESCS,
    BINK_ENCODER_DESC,
    READBACK_BUFFER_BYTES,
    READBACK_TEXTURE_BYTES,
    MAX_PENDING_READBACKS,
    resolveSwapchainCopySrcUsage,
    normalizeSwapchainAlphaMode,
    normalizeSwapchainToneMapMode,
    normalizeSwapchainHdrMode,
    normalizeSwapchainExposure,
    sanitizeSwapchainFormatToken,
    normalizeWgpuDisplayBounds,
    configureCanvasContextWithCopySrc,
    configureCanvasContextWithViewFormats,
    configureSwapchainWithCopySrc,
    normalizeSplashPixelFormat,
    normalizeBinkChromaOrderInput,
    normalizeBinkLoadOpInput,
    pickPositiveIntDim,
    buildMergedBinkPresenterOptions,
    resolveHasVisibleNonBlackPixelsFn,
    isExternalImageLike,
    decodeReadbackPayload,
    readbackStagingLayout,
    readbackPieces,
    deliverReadback,
    textureFormatBlockHeight,
    resolveSwapchainTelemetry,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPresentSurface = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
