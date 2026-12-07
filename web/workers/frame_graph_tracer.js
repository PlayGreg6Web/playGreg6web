'use strict';

// Opt-in 1-Frame Backwards Swapchain Tracer ("RenderDoc-lite") for the browser WebGPU worker (#2419).
// Zero allocations / zero overhead when disabled (default).
// Triggered via `?frameGraphTrace=N` (1 = default: first present after 360 s or present #4000,
// auto-rearming once for the first heavy 3D frame if that capture has < 15 passes;
// `3d` = first heavy 3D frame with >= 20 passes or >= 50 draws+dispatches;
// N >= 2 = explicit present #N) or `--frame-graph-trace [N]` in `tools/run_browser_boot.py`.
// UMD dual-compatible: classic Web Workers (`importScripts` -> `globalThis.PlayGta6FrameGraphTracer`)
// and Node CommonJS (`module.exports`). Zero top-level lexical declarations (idempotent double-load).
(function initPlayGta6FrameGraphTracer(root) {
  if (root && typeof root === 'object' && root.PlayGta6FrameGraphTracer) {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PlayGta6FrameGraphTracer;
    return;
  }

  const DEFAULT_TRIGGER_PRESENT = 4000;
  const DEFAULT_TRIGGER_DELAY_MS = 360000;
  const LIGHT_FRAME_MAX_PASSES = 15;
  const HEAVY_3D_MIN_PASSES = 20;
  const HEAVY_3D_MIN_DRAWS_DISPATCHES = 50;
  const MAX_PASSES_PER_FRAME = 512;
  const MAX_READ_TEXTURES_PER_PASS = 16;
  const MAX_READ_BUFFERS_PER_PASS = 16;
  const MAX_WRITTEN_TEXTURES_PER_PASS = 16;
  const MAX_WRITTEN_BUFFERS_PER_PASS = 16;
  const MAX_PROBE_TARGETS = 24;
  const MAX_DAG_DEPTH = 12;
  const PROBE_BLOCK_SIZE = 8;
  const WEBGPU_BYTES_PER_ROW_ALIGN = 256;
  const BYTES_PER_BLOCK_SLICE = WEBGPU_BYTES_PER_ROW_ALIGN * PROBE_BLOCK_SIZE; // 2048B
  const MAX_BLOCKS_PER_TARGET = 5; // center + 4 quadrants
  const SWAPCHAIN_TEXTURE_ID = 0xffffffff;

  const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
  const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
  const GPU_TEXTURE_USAGE_COPY_SRC = 0x0001;
  const GPU_MAP_MODE_READ = 0x0001;

  const EMPTY_ARRAY = Object.freeze([]);
  const RESOLVED_NULL = Promise.resolve(null);
  const SAFE_FORMAT_RE = /^[a-z0-9-]{1,32}$/i;
  const SAFE_HASH_RE = /^(?:0x)?[0-9a-fA-F]{1,64}$/;
  const SAFE_OP_RE = /^[a-z-]{1,16}$/;

  // Copy-compatible uncompressed 2D color formats supported for CPU luma/NaN decoding.
  // Depth/stencil and block-compressed formats are excluded to avoid WebGPU validation errors.
  const COPY_COMPATIBLE_COLOR_BPP = Object.freeze({
    r8unorm: 1, rg8unorm: 2,
    rgba8unorm: 4, 'rgba8unorm-srgb': 4, bgra8unorm: 4, 'bgra8unorm-srgb': 4,
    rgb10a2unorm: 4, rg11b10ufloat: 4,
    r16float: 2, rg16float: 4, rgba16float: 8,
    r32float: 4, rg32float: 8, rgba32float: 16,
  });

  function defaultNowMs() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now();
  }
  function defaultLogFn(line) {
    if (typeof console !== 'undefined' && typeof console.log === 'function') console.log(line);
  }
  function round6(v) { return Math.round(v * 1e6) / 1e6; }
  function align256(n) {
    const v = Number(n);
    return Number.isFinite(v) && v > 0 ? Math.ceil(v / WEBGPU_BYTES_PER_ROW_ALIGN) * WEBGPU_BYTES_PER_ROW_ALIGN : 0;
  }
  function isCopyCompatibleColorFormat(format) {
    return typeof format === 'string' && format.length > 0 && Object.prototype.hasOwnProperty.call(COPY_COMPATIBLE_COLOR_BPP, format.toLowerCase());
  }
  function bytesPerPixelForColorFormat(format) {
    if (typeof format !== 'string' || !format) return 0;
    const key = format.toLowerCase();
    return Object.prototype.hasOwnProperty.call(COPY_COMPATIBLE_COLOR_BPP, key) ? COPY_COMPATIBLE_COLOR_BPP[key] : 0;
  }

  function clampedInt(val, fallback, maxVal) {
    return Number.isInteger(val) && val > 0 ? Math.min(val, maxVal) : fallback;
  }

  /**
   * Resolves `?frameGraphTrace=N|3d` or worker option into a normalized config or `null` when off.
   * `1`/`true` = default (first present after 360 s or present #4000, plus 1 automatic 3D follow-up
   * if that capture has < 15 passes); `'3d'` = first heavy 3D frame (>= 20 passes or >= 50 draws+dispatches);
   * integer `N >= 2` = explicit present #N.
   */
  function resolveFrameGraphTraceConfig(value, extraOpts) {
    const extra = extraOpts && typeof extraOpts === 'object' ? extraOpts : null;
    const buildCfg = (src, mode, triggerPresent, triggerDelayMs, defaultFollowup) => ({
      enabled: true, mode, triggerPresent, triggerDelayMs,
      autoFollowup3d: src && src.autoFollowup3d !== undefined ? Boolean(src.autoFollowup3d) : extra && extra.autoFollowup3d !== undefined ? Boolean(extra.autoFollowup3d) : defaultFollowup,
      lightFramePassThreshold: clampedInt((src && src.lightFramePassThreshold) || (extra && extra.lightFramePassThreshold), LIGHT_FRAME_MAX_PASSES, MAX_PASSES_PER_FRAME),
      minPassCount3d: clampedInt((src && src.minPassCount3d) || (extra && extra.minPassCount3d), HEAVY_3D_MIN_PASSES, MAX_PASSES_PER_FRAME),
      minDrawDispatch3d: clampedInt((src && src.minDrawDispatch3d) || (extra && extra.minDrawDispatch3d), HEAVY_3D_MIN_DRAWS_DISPATCHES, 100000),
      count: clampedInt((src && src.count) || (extra && extra.count), 1, 16),
      maxPasses: clampedInt((src && src.maxPasses) || (extra && extra.maxPasses), MAX_PASSES_PER_FRAME, MAX_PASSES_PER_FRAME),
      maxProbeTargets: clampedInt((src && src.maxProbeTargets) || (extra && extra.maxProbeTargets), MAX_PROBE_TARGETS, MAX_PROBE_TARGETS),
      maxDagDepth: clampedInt((src && src.maxDagDepth) || (extra && extra.maxDagDepth), MAX_DAG_DEPTH, MAX_DAG_DEPTH),
      logFn: src && typeof src.logFn === 'function' ? src.logFn : extra && typeof extra.logFn === 'function' ? extra.logFn : defaultLogFn,
      now: src && typeof src.now === 'function' ? src.now : extra && typeof extra.now === 'function' ? extra.now : defaultNowMs,
    });

    if (value && typeof value === 'object') {
      if (value.enabled === false) return null;
      const modeNorm = typeof value.mode === 'string' ? value.mode.trim().toLowerCase() : '';
      if (modeNorm === '3d') {
        const tp = Number.isInteger(value.triggerPresent) && value.triggerPresent > 0 ? value.triggerPresent : 1;
        const td = typeof value.triggerDelayMs === 'number' && value.triggerDelayMs >= 0 ? value.triggerDelayMs : Infinity;
        return buildCfg(value, '3d', tp, td, false);
      }
      const triggerPresent = Number.isInteger(value.triggerPresent) && value.triggerPresent > 0 ? value.triggerPresent : DEFAULT_TRIGGER_PRESENT;
      const triggerDelayMs =
        typeof value.triggerDelayMs === 'number' && value.triggerDelayMs >= 0
          ? value.triggerDelayMs
          : Number.isInteger(value.triggerPresent) && value.triggerPresent > 0 && value.triggerDelayMs === undefined
            ? Infinity
            : DEFAULT_TRIGGER_DELAY_MS;
      const mode = modeNorm || (Number.isFinite(triggerDelayMs) ? 'default' : 'explicit');
      return buildCfg(value, mode, triggerPresent, triggerDelayMs, mode === 'default');
    }

    if (typeof value === 'string' && value.trim().toLowerCase() === '3d') {
      return buildCfg(null, '3d', 1, Infinity, false);
    }

    let rawNum = 0;
    if (value === true || value === 'true') rawNum = 1;
    else if (typeof value === 'string' && /^\d{1,8}$/.test(value.trim())) rawNum = Number(value.trim());
    else if (typeof value === 'number' && Number.isInteger(value) && value > 0) rawNum = value;
    if (rawNum <= 0) return null;

    const isDefault = rawNum === 1;
    return buildCfg(
      null,
      isDefault ? 'default' : 'explicit',
      isDefault ? DEFAULT_TRIGGER_PRESENT : rawNum,
      isDefault ? DEFAULT_TRIGGER_DELAY_MS : Infinity,
      isDefault
    );
  }

  function decodeHalfFloat(bits) {
    const h = bits & 0xffff;
    const sign = (h & 0x8000) !== 0 ? -1 : 1;
    const exp = (h >>> 10) & 0x1f;
    const frac = h & 0x03ff;
    if (exp === 0) return frac === 0 ? (sign < 0 ? -0 : 0) : sign * Math.pow(2, -14) * (frac / 1024);
    if (exp === 31) return frac === 0 ? sign * Infinity : NaN;
    return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
  }

  function decodeUnsignedSmallFloat(bits, mantBits) {
    const exp = (bits >>> mantBits) & 0x1f;
    const scale = 1 << mantBits;
    const mant = bits & (scale - 1);
    if (exp === 0) return mant === 0 ? 0 : Math.pow(2, -14) * (mant / scale);
    if (exp === 31) return mant === 0 ? Infinity : NaN;
    return Math.pow(2, exp - 15) * (1 + mant / scale);
  }

  function toDataView(bytes) {
    if (!bytes) return null;
    if (bytes instanceof DataView) return bytes;
    if (bytes instanceof ArrayBuffer) return new DataView(bytes);
    return ArrayBuffer.isView(bytes) ? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength) : null;
  }

  /** Computes center + 4-quadrant 8x8 regions for textures >= 16x16, or 1 bounded block for smaller textures. */
  function computeProbeRegions(width, height) {
    const w = width | 0;
    const h = height | 0;
    if (w <= 0 || h <= 0) return [];
    if (w < PROBE_BLOCK_SIZE * 2 || h < PROBE_BLOCK_SIZE * 2) {
      return [{ x: 0, y: 0, width: Math.min(w, PROBE_BLOCK_SIZE), height: Math.min(h, PROBE_BLOCK_SIZE) }];
    }
    const maxX = w - PROBE_BLOCK_SIZE;
    const maxY = h - PROBE_BLOCK_SIZE;
    const clamp = (v, hi) => (v < 0 ? 0 : v > hi ? hi : v);
    const half = PROBE_BLOCK_SIZE >> 1;
    const cx = clamp((w >> 1) - half, maxX), cy = clamp((h >> 1) - half, maxY);
    const q1x = clamp(Math.floor(w * 0.25) - half, maxX), q3x = clamp(Math.floor(w * 0.75) - half, maxX);
    const q1y = clamp(Math.floor(h * 0.25) - half, maxY), q3y = clamp(Math.floor(h * 0.75) - half, maxY);
    return [
      { x: cx, y: cy, width: PROBE_BLOCK_SIZE, height: PROBE_BLOCK_SIZE },
      { x: q1x, y: q1y, width: PROBE_BLOCK_SIZE, height: PROBE_BLOCK_SIZE },
      { x: q3x, y: q1y, width: PROBE_BLOCK_SIZE, height: PROBE_BLOCK_SIZE },
      { x: q1x, y: q3y, width: PROBE_BLOCK_SIZE, height: PROBE_BLOCK_SIZE },
      { x: q3x, y: q3y, width: PROBE_BLOCK_SIZE, height: PROBE_BLOCK_SIZE },
    ];
  }

  function accumulateRegionLuma(view, baseOffset, fmt, w, h, bpp, stride, acc) {
    const minRowBytes = w * bpp;
    const isBgra = fmt === 'bgra8unorm' || fmt === 'bgra8unorm-srgb';
    const isRgba8 = fmt === 'rgba8unorm' || fmt === 'rgba8unorm-srgb' || isBgra;
    const isRgba16f = fmt === 'rgba16float';
    const isRgba32f = fmt === 'rgba32float';
    const isRgb10a2 = fmt === 'rgb10a2unorm';
    const isRg11b10 = fmt === 'rg11b10ufloat';
    const isR16f = fmt === 'r16float', isRg16f = fmt === 'rg16float';
    const isR32f = fmt === 'r32float', isRg32f = fmt === 'rg32float';
    const isR8 = fmt === 'r8unorm', isRg8 = fmt === 'rg8unorm';

    for (let y = 0; y < h; y += 1) {
      const rowBase = baseOffset + y * stride;
      if (rowBase + minRowBytes > view.byteLength) break;
      for (let x = 0; x < w; x += 1) {
        const off = rowBase + x * bpp;
        let r = 0, g = 0, b = 0, a = 1, ch = 3;
        if (isRgba8) {
          r = view.getUint8(off + (isBgra ? 2 : 0)) / 255;
          g = view.getUint8(off + 1) / 255;
          b = view.getUint8(off + (isBgra ? 0 : 2)) / 255;
          a = view.getUint8(off + 3) / 255;
        } else if (isRgba16f) {
          r = decodeHalfFloat(view.getUint16(off, true));
          g = decodeHalfFloat(view.getUint16(off + 2, true));
          b = decodeHalfFloat(view.getUint16(off + 4, true));
          a = decodeHalfFloat(view.getUint16(off + 6, true));
        } else if (isRgba32f) {
          r = view.getFloat32(off, true); g = view.getFloat32(off + 4, true);
          b = view.getFloat32(off + 8, true); a = view.getFloat32(off + 12, true);
        } else if (isRgb10a2) {
          const word = view.getUint32(off, true);
          r = (word & 0x3ff) / 1023; g = ((word >>> 10) & 0x3ff) / 1023;
          b = ((word >>> 20) & 0x3ff) / 1023; a = ((word >>> 30) & 0x3) / 3;
        } else if (isRg11b10) {
          const word = view.getUint32(off, true);
          r = decodeUnsignedSmallFloat(word & 0x7ff, 6);
          g = decodeUnsignedSmallFloat((word >>> 11) & 0x7ff, 6);
          b = decodeUnsignedSmallFloat((word >>> 22) & 0x3ff, 5);
        } else if (isR16f) { r = decodeHalfFloat(view.getUint16(off, true)); ch = 1; }
        else if (isRg16f) { r = decodeHalfFloat(view.getUint16(off, true)); g = decodeHalfFloat(view.getUint16(off + 2, true)); ch = 2; }
        else if (isR32f) { r = view.getFloat32(off, true); ch = 1; }
        else if (isRg32f) { r = view.getFloat32(off, true); g = view.getFloat32(off + 4, true); ch = 2; }
        else if (isR8) { r = view.getUint8(off) / 255; ch = 1; }
        else if (isRg8) { r = view.getUint8(off) / 255; g = view.getUint8(off + 1) / 255; ch = 2; }
        else continue;

        acc.totalPixels += 1;
        if (Number.isNaN(r) || (ch >= 2 && Number.isNaN(g)) || (ch >= 3 && (Number.isNaN(b) || Number.isNaN(a)))) {
          acc.hasNaN = true;
          continue;
        }
        const luma = ch === 1 ? r : ch === 2 ? 0.2126 * r + 0.7152 * g : 0.2126 * r + 0.7152 * g + 0.0722 * b;
        const rgbNonZero = ch === 1 ? r !== 0 : ch === 2 ? (r !== 0 || g !== 0) : (r !== 0 || g !== 0 || b !== 0);
        if (Number.isFinite(luma)) {
          const nl = luma === 0 ? 0 : luma;
          if (nl < acc.minLuma) acc.minLuma = nl;
          if (nl > acc.maxLuma) acc.maxLuma = nl;
          acc.finitePixels += 1;
          if (rgbNonZero) acc.nonZeroPixels += 1;
        } else if (rgbNonZero) {
          acc.nonZeroPixels += 1;
        }
      }
    }
  }

  function finalizeLumaAcc(acc) {
    return {
      nonZeroPixels: acc.nonZeroPixels,
      totalPixels: acc.totalPixels,
      minLuma: acc.finitePixels > 0 ? round6(acc.minLuma) : null,
      maxLuma: acc.finitePixels > 0 ? round6(acc.maxLuma) : null,
      hasNaN: acc.hasNaN,
    };
  }

  /** Computes `{ nonZeroPixels, totalPixels, minLuma, maxLuma, hasNaN }` (black opaque clears count as 0). */
  function computePixelLumaStats(bytes, format, width, height, bytesPerRow) {
    const fmt = typeof format === 'string' ? format.toLowerCase() : '';
    const bpp = bytesPerPixelForColorFormat(fmt);
    const w = width | 0, h = height | 0;
    const view = toDataView(bytes);
    if (!view || bpp <= 0 || w <= 0 || h <= 0) return null;
    const minRowBytes = w * bpp;
    const stride = bytesPerRow && bytesPerRow >= minRowBytes ? Math.floor(bytesPerRow) : minRowBytes;
    const acc = { nonZeroPixels: 0, totalPixels: 0, finitePixels: 0, minLuma: Infinity, maxLuma: -Infinity, hasNaN: false };
    accumulateRegionLuma(view, 0, fmt, w, h, bpp, stride, acc);
    return finalizeLumaAcc(acc);
  }

  function summarizeMultiRegionLuma(bytes, format, regionSlices) {
    const fmt = typeof format === 'string' ? format.toLowerCase() : '';
    const bpp = bytesPerPixelForColorFormat(fmt);
    const view = toDataView(bytes);
    if (!view || bpp <= 0 || !Array.isArray(regionSlices) || regionSlices.length === 0) return null;
    const acc = { nonZeroPixels: 0, totalPixels: 0, finitePixels: 0, minLuma: Infinity, maxLuma: -Infinity, hasNaN: false };
    for (let i = 0; i < regionSlices.length; i += 1) {
      const s = regionSlices[i];
      if (s) accumulateRegionLuma(view, s.offset, fmt, s.width, s.height, bpp, s.bytesPerRow, acc);
    }
    return finalizeLumaAcc(acc);
  }

  function sanitizeResourceId(id) {
    if (id === 'swapchain' || id === SWAPCHAIN_TEXTURE_ID) return 'swapchain';
    if (typeof id === 'number' && Number.isInteger(id) && id >= 0) return id;
    if (typeof id === 'string' && /^\d{1,12}$/.test(id)) return Number(id);
    return null;
  }
  function sanitizeFormat(fmt) {
    if (typeof fmt !== 'string') return null;
    const s = fmt.trim().toLowerCase();
    return SAFE_FORMAT_RE.test(s) ? s : null;
  }
  function sanitizeOp(op) {
    if (typeof op !== 'string') return null;
    const s = op.trim().toLowerCase();
    return SAFE_OP_RE.test(s) ? s : null;
  }
  function sanitizeHash(hash) {
    if (hash === null || hash === undefined) return null;
    const s = String(hash).trim();
    return SAFE_HASH_RE.test(s) ? s : null;
  }
  function sanitizeIdList(list, maxLen) {
    if (!Array.isArray(list) || list.length === 0) return [];
    const out = [], seen = new Set();
    for (let i = 0; i < list.length && out.length < maxLen; i += 1) {
      const id = sanitizeResourceId(list[i]);
      if (id !== null && !seen.has(id)) { seen.add(id); out.push(id); }
    }
    return out;
  }

  function extractExplicitTexId(obj) {
    if (!obj || typeof obj !== 'object') return null;
    for (let i = 0; i < 4; i += 1) {
      const v = i === 0 ? obj.textureId : i === 1 ? obj.texId : i === 2 ? obj.viewTexId : obj.id;
      if (v === 'swapchain' || v === SWAPCHAIN_TEXTURE_ID) return 'swapchain';
      if (typeof v === 'number' && Number.isInteger(v) && v >= 0) return v;
      if (typeof v === 'string' && /^\d{1,12}$/.test(v)) return Number(v);
    }
    return null;
  }
  function resolveAttachmentRawId(att) {
    if (!att || typeof att !== 'object') return null;
    if (att.isSwapchain === true) return 'swapchain';
    const direct = extractExplicitTexId(att);
    if (direct !== null) return direct;
    if (att.view && typeof att.view === 'object') {
      if (att.view.isSwapchain === true) return 'swapchain';
      const fromView = extractExplicitTexId(att.view);
      if (fromView !== null) return fromView;
    }
    return null;
  }
  function isSwapchainColorAttachment(att, rawTid, swapchainSet) {
    if (!att || typeof att !== 'object') return false;
    if (att.isSwapchain === true || (att.view && att.view.isSwapchain === true)) return true;
    if (rawTid === 'swapchain' || rawTid === SWAPCHAIN_TEXTURE_ID || rawTid === 0) return true;
    if (swapchainSet && rawTid !== null && swapchainSet.has(rawTid)) return true;
    if (!(typeof rawTid === 'number' && rawTid > 0) && att.format === null && !(att.width > 0) && !(att.height > 0)) return true;
    return false;
  }
  function resolveColorAttachmentId(att, swapchainSet) {
    if (!att || typeof att !== 'object') return null;
    const rawTid = resolveAttachmentRawId(att);
    if (isSwapchainColorAttachment(att, rawTid, swapchainSet)) return 'swapchain';
    return sanitizeResourceId(rawTid);
  }

  function sanitizePassRecord(raw, fallbackIndex) {
    const src = raw && typeof raw === 'object' ? raw : {};
    const kind = src.kind === 'compute' ? 'compute' : 'render';
    const colors = [];
    if (kind === 'render' && Array.isArray(src.colorAttachments)) {
      for (let i = 0, cap = Math.min(src.colorAttachments.length, 8); i < cap; i += 1) {
        const att = src.colorAttachments[i];
        if (!att || typeof att !== 'object') continue;
        const tid = resolveColorAttachmentId(att, null);
        if (tid === null) continue;
        colors.push({
          textureId: tid, format: sanitizeFormat(att.format),
          width: Number.isFinite(att.width) && att.width > 0 ? att.width | 0 : 0,
          height: Number.isFinite(att.height) && att.height > 0 ? att.height | 0 : 0,
          loadOp: sanitizeOp(att.loadOp) || 'load', storeOp: sanitizeOp(att.storeOp) || 'store',
        });
      }
    }
    let depthAttachment = null;
    if (kind === 'render' && src.depthAttachment && typeof src.depthAttachment === 'object') {
      const rawDtid = resolveAttachmentRawId(src.depthAttachment);
      const dtid = rawDtid === 'swapchain' || rawDtid === 0 ? null : sanitizeResourceId(rawDtid);
      if (dtid !== null) depthAttachment = { textureId: dtid, format: sanitizeFormat(src.depthAttachment.format) };
    }
    const toNonNeg = (v) => (Number.isFinite(v) && v > 0 ? v | 0 : 0);
    const out = {
      index: Number.isInteger(src.index) && src.index >= 0 ? src.index : fallbackIndex | 0,
      kind,
      pipelineId: typeof src.pipelineId === 'number' && Number.isInteger(src.pipelineId) && src.pipelineId >= 0 ? src.pipelineId : null,
      vsHash: kind === 'render' ? sanitizeHash(src.vsHash) : null,
      fsHash: kind === 'render' ? sanitizeHash(src.fsHash) : null,
      csHash: kind === 'compute' ? sanitizeHash(src.csHash) : null,
      drawCount: toNonNeg(src.drawCount),
      indirectDrawCount: toNonNeg(src.indirectDrawCount),
      dispatchCount: toNonNeg(src.dispatchCount),
      indirectDispatchCount: toNonNeg(src.indirectDispatchCount),
      skippedDraws: toNonNeg(src.skippedDraws),
      skippedDispatches: toNonNeg(src.skippedDispatches),
      dummyBindings: toNonNeg(src.dummyBindings),
      colorAttachments: colors,
      depthAttachment,
      readTextures: sanitizeIdList(src.readTextures, MAX_READ_TEXTURES_PER_PASS),
      readBuffers: sanitizeIdList(src.readBuffers, MAX_READ_BUFFERS_PER_PASS),
    };
    const wt = sanitizeIdList(src.writtenTextures, MAX_WRITTEN_TEXTURES_PER_PASS);
    const wb = sanitizeIdList(src.writtenBuffers, MAX_WRITTEN_BUFFERS_PER_PASS);
    if (wt.length > 0) out.writtenTextures = wt;
    if (wb.length > 0) out.writtenBuffers = wb;
    return out;
  }

  function lookupTargetProbe(targetProbes, textureId) {
    if (!targetProbes || textureId === null || textureId === undefined) return null;
    if (targetProbes instanceof Map) {
      const hit = targetProbes.get(textureId) || targetProbes.get(String(textureId)) || null;
      return hit || (textureId === 'swapchain' ? targetProbes.get(0) || targetProbes.get('0') || null : null);
    }
    const key = String(textureId);
    if (Object.prototype.hasOwnProperty.call(targetProbes, key)) return targetProbes[key];
    if (textureId === 'swapchain' && Object.prototype.hasOwnProperty.call(targetProbes, '0')) return targetProbes['0'];
    return null;
  }

  /**
   * Walks backwards from presented swapchain texture ID(s) through `reads -> writtenByPass` edges
   * (depth <= maxDagDepth, cycle-safe) and identifies `firstZeroOutputPasses` and `nonZeroProducers`.
   */
  function walkBackwardsFromSwapchain(passes, targetProbes, opts) {
    const list = Array.isArray(passes) ? passes : EMPTY_ARRAY;
    const options = opts && typeof opts === 'object' ? opts : {};
    const maxDepth = clampedInt(options.maxDagDepth || options.maxDepth, MAX_DAG_DEPTH, MAX_DAG_DEPTH);

    const swapchainSet = new Set();
    if (Array.isArray(options.swapchainTextureIds)) {
      for (let i = 0; i < options.swapchainTextureIds.length; i += 1) {
        const sid = sanitizeResourceId(options.swapchainTextureIds[i]);
        if (sid !== null) swapchainSet.add(sid);
      }
    }
    if (swapchainSet.size === 0) swapchainSet.add('swapchain');

    const passByIndex = new Map();
    const writersByResource = new Map();
    const swapchainPassIndices = [];
    const addWriter = (rKind, id, passIdx) => {
      if (id === null || id === undefined) return;
      const k = rKind + ':' + String(id);
      let arr = writersByResource.get(k);
      if (!arr) { arr = []; writersByResource.set(k, arr); }
      if (arr.length === 0 || arr[arr.length - 1] !== passIdx) arr.push(passIdx);
    };

    for (let i = 0; i < list.length; i += 1) {
      const p = list[i];
      if (!p) continue;
      const idx = Number.isInteger(p.index) ? p.index : i;
      passByIndex.set(idx, p);
      let writesSwapchain = false;
      if (Array.isArray(p.colorAttachments)) {
        for (let ci = 0; ci < p.colorAttachments.length; ci += 1) {
          const att = p.colorAttachments[ci];
          if (!att || typeof att !== 'object') continue;
          const rawTid = resolveAttachmentRawId(att);
          const isSwap = isSwapchainColorAttachment(att, rawTid, swapchainSet);
          const tid = isSwap ? 'swapchain' : sanitizeResourceId(rawTid);
          if (tid === null) continue;
          addWriter('tex', tid, idx);
          if (isSwap || swapchainSet.has(tid)) writesSwapchain = true;
          if (isSwap && typeof rawTid === 'number' && rawTid > 0) addWriter('tex', rawTid, idx);
        }
      }
      if (p.depthAttachment && typeof p.depthAttachment === 'object') {
        const rawDtid = resolveAttachmentRawId(p.depthAttachment);
        const dtid = rawDtid === 'swapchain' || rawDtid === 0 ? null : sanitizeResourceId(rawDtid);
        if (dtid !== null) addWriter('tex', dtid, idx);
      }
      if (Array.isArray(p.writtenTextures)) for (let ti = 0; ti < p.writtenTextures.length; ti += 1) {
        const tid = sanitizeResourceId(p.writtenTextures[ti]);
        if (tid !== null) { addWriter('tex', tid, idx); if (swapchainSet.has(tid)) writesSwapchain = true; }
      }
      if (Array.isArray(p.writtenBuffers)) for (let bi = 0; bi < p.writtenBuffers.length; bi += 1) {
        const bid = sanitizeResourceId(p.writtenBuffers[bi]);
        if (bid !== null) addWriter('buf', bid, idx);
      }
      if (writesSwapchain) swapchainPassIndices.push(idx);
    }

    const findProducer = (rKind, id, consumerIdx) => {
      const arr = writersByResource.get(rKind + ':' + String(id));
      if (!arr || arr.length === 0) return null;
      let latestBefore = null, latestOther = null;
      for (let i = 0; i < arr.length; i += 1) {
        if (arr[i] < consumerIdx) latestBefore = arr[i];
        if (arr[i] !== consumerIdx) latestOther = arr[i];
      }
      return latestBefore !== null ? latestBefore : latestOther;
    };

    const visited = new Set(), depthByPass = new Map(), upstreamByPass = new Map(), seenEdges = new Set();
    const dagEdges = [], queue = [];
    let maxDepthReached = 0, cyclesSkipped = 0;
    for (let i = swapchainPassIndices.length - 1; i >= 0; i -= 1) {
      const r = swapchainPassIndices[i];
      if (!visited.has(r)) { visited.add(r); depthByPass.set(r, 0); upstreamByPass.set(r, new Set()); queue.push(r); }
    }
    for (let qHead = 0; qHead < queue.length; qHead += 1) {
      const curIdx = queue[qHead], curDepth = depthByPass.get(curIdx);
      if (curDepth > maxDepthReached) maxDepthReached = curDepth;
      const pass = passByIndex.get(curIdx);
      if (!pass) continue;
      const handleRead = (rKind, rawId) => {
        const id = sanitizeResourceId(rawId);
        if (id === null) return;
        const producerIdx = findProducer(rKind, id, curIdx);
        if (producerIdx === null) return;
        const edgeKey = `${producerIdx}->${curIdx}:${rKind}:${id}`;
        if (!seenEdges.has(edgeKey)) {
          seenEdges.add(edgeKey);
          dagEdges.push({ fromPass: producerIdx, toPass: curIdx, resourceKind: rKind === 'tex' ? 'texture' : 'buffer', resourceId: id });
        }
        upstreamByPass.get(curIdx).add(producerIdx);
        if (visited.has(producerIdx)) { if (producerIdx >= curIdx) cyclesSkipped += 1; return; }
        if (curDepth + 1 > maxDepth) return;
        visited.add(producerIdx); depthByPass.set(producerIdx, curDepth + 1); upstreamByPass.set(producerIdx, new Set()); queue.push(producerIdx);
      };
      if (Array.isArray(pass.readTextures)) for (let i = 0; i < pass.readTextures.length; i += 1) handleRead('tex', pass.readTextures[i]);
      if (Array.isArray(pass.readBuffers)) for (let i = 0; i < pass.readBuffers.length; i += 1) handleRead('buf', pass.readBuffers[i]);
    }

    const chainMeta = new Map(), chainIndices = Array.from(visited).sort((a, b) => a - b), nonZeroProducers = [];
    for (let i = 0; i < chainIndices.length; i += 1) {
      const idx = chainIndices[i], p = passByIndex.get(idx), outputTexIds = [], seenOut = new Set();
      if (Array.isArray(p.colorAttachments)) for (let ci = 0; ci < p.colorAttachments.length; ci += 1) {
        const tid = resolveColorAttachmentId(p.colorAttachments[ci], swapchainSet);
        if (tid !== null && !seenOut.has(tid)) { seenOut.add(tid); outputTexIds.push(tid); }
      }
      if (Array.isArray(p.writtenTextures)) for (let ti = 0; ti < p.writtenTextures.length; ti += 1) {
        const tid = sanitizeResourceId(p.writtenTextures[ti]);
        if (tid !== null && !seenOut.has(tid)) { seenOut.add(tid); outputTexIds.push(tid); }
      }
      let probedCount = 0, nonZeroTargets = 0, hasNaNOutput = false, maxTargetLuma = null;
      for (let ti = 0; ti < outputTexIds.length; ti += 1) {
        const probe = lookupTargetProbe(targetProbes, outputTexIds[ti]);
        if (!probe) continue;
        probedCount += 1;
        if (probe.nonZeroPixels > 0) nonZeroTargets += 1;
        if (probe.hasNaN) hasNaNOutput = true;
        if (typeof probe.maxLuma === 'number' && Number.isFinite(probe.maxLuma) && (maxTargetLuma === null || probe.maxLuma > maxTargetLuma)) maxTargetLuma = probe.maxLuma;
      }
      const hasNonZeroOutput = nonZeroTargets > 0;
      const node = {
        passIndex: idx, depth: depthByPass.get(idx), kind: p.kind, pipelineId: p.pipelineId,
        vsHash: p.vsHash || null, fsHash: p.fsHash || null, csHash: p.csHash || null, outputTextureIds: outputTexIds,
        readsFromPasses: Array.from(upstreamByPass.get(idx) || []).sort((a, b) => a - b),
        probedOutputs: probedCount, hasNonZeroOutput, allZeroOutput: probedCount > 0 && nonZeroTargets === 0,
        hasNaNOutput, maxLuma: maxTargetLuma,
        skippedDraws: p.skippedDraws || 0, skippedDispatches: p.skippedDispatches || 0, dummyBindings: p.dummyBindings || 0,
      };
      chainMeta.set(idx, node);
      if (hasNonZeroOutput) nonZeroProducers.push({ passIndex: idx, kind: p.kind, pipelineId: p.pipelineId, vsHash: node.vsHash, fsHash: node.fsHash, csHash: node.csHash, outputTextureIds: outputTexIds, maxLuma: maxTargetLuma });
    }

    const firstZeroOutputPasses = [];
    for (let i = 0; i < chainIndices.length; i += 1) {
      const idx = chainIndices[i], node = chainMeta.get(idx);
      const hasDirectDefect = node.skippedDraws > 0 || node.skippedDispatches > 0 || node.dummyBindings > 0;
      const zeroOrNaN = node.allZeroOutput || node.hasNaNOutput;
      if (!zeroOrNaN && !hasDirectDefect) continue;
      let anyUpstreamAllZero = false, anyUpstreamNonZero = false;
      for (let u = 0; u < node.readsFromPasses.length; u += 1) {
        const up = chainMeta.get(node.readsFromPasses[u]);
        if (!up) continue;
        if (up.allZeroOutput || up.hasNaNOutput) anyUpstreamAllZero = true;
        if (up.hasNonZeroOutput) anyUpstreamNonZero = true;
      }
      if (hasDirectDefect || (zeroOrNaN && (!anyUpstreamAllZero || anyUpstreamNonZero))) {
        const reasons = [];
        if (node.allZeroOutput) reasons.push('all_zero_output');
        if (node.hasNaNOutput) reasons.push('nan_output');
        if (node.skippedDraws > 0) reasons.push('skipped_draws');
        if (node.skippedDispatches > 0) reasons.push('skipped_dispatches');
        if (node.dummyBindings > 0) reasons.push('dummy_bindings');
        firstZeroOutputPasses.push({
          passIndex: idx, depth: node.depth, kind: node.kind, pipelineId: node.pipelineId,
          vsHash: node.vsHash, fsHash: node.fsHash, csHash: node.csHash,
          outputTextureIds: node.outputTextureIds, readsFromPasses: node.readsFromPasses,
          skippedDraws: node.skippedDraws, skippedDispatches: node.skippedDispatches, dummyBindings: node.dummyBindings, reasons,
        });
      }
    }
    return { swapchainTextureIds: Array.from(swapchainSet), swapchainPassIndices, swapchainChain: chainIndices.map((idx) => chainMeta.get(idx)), dagEdges, maxDepthReached, cyclesSkipped, firstZeroOutputPasses, nonZeroProducers };
  }

  /**
   * Probes up to 24 unique copy-compatible 2D color targets into ONE reusable staging buffer,
   * maps once after `onSubmittedWorkDone()`, and skips unsupported/depth/MSAA formats cleanly.
   */
  async function probeWrittenTargets(device, targets, opts) {
    const options = opts && typeof opts === 'object' ? opts : {};
    if (!device || typeof device.createBuffer !== 'function' || typeof device.createCommandEncoder !== 'function' || !device.queue || typeof device.queue.submit !== 'function' || !Array.isArray(targets) || targets.length === 0) {
      return { targetProbes: {}, probedCount: 0, skippedTargets: 0, stagingBuffer: options.stagingBuffer || null };
    }
    const maxTargets = clampedInt(options.maxProbeTargets, MAX_PROBE_TARGETS, MAX_PROBE_TARGETS);
    const planned = [], seenIds = new Set();
    let totalBlocks = 0, skippedTargets = 0;

    for (let i = 0; i < targets.length && planned.length < maxTargets; i += 1) {
      const t = targets[i];
      if (!t || typeof t !== 'object') continue;
      const tid = sanitizeResourceId(t.textureId !== undefined ? t.textureId : t.id);
      if (tid === null || seenIds.has(tid)) continue;
      seenIds.add(tid);
      const tex = t.texture || null;
      const dim = t.dimension || (tex && tex.dimension) || '2d';
      const sampleCount = t.sampleCount !== undefined ? t.sampleCount : tex && tex.sampleCount !== undefined ? tex.sampleCount : 1;
      const fmt = sanitizeFormat(t.format || (tex && tex.format) || '');
      const usage = t.usage !== undefined ? t.usage : tex && tex.usage;
      const width = ((t.width || (tex && tex.width) || 0) | 0), height = ((t.height || (tex && tex.height) || 0) | 0);
      if (!tex || tex.destroyed === true || dim !== '2d' || sampleCount > 1 || !fmt || !isCopyCompatibleColorFormat(fmt) || (typeof usage === 'number' && (usage & GPU_TEXTURE_USAGE_COPY_SRC) === 0) || width <= 0 || height <= 0) {
        skippedTargets += 1; continue;
      }
      const regions = computeProbeRegions(width, height), bpp = bytesPerPixelForColorFormat(fmt);
      const slices = regions.map((reg, r) => ({ x: reg.x, y: reg.y, width: reg.width, height: reg.height, bytesPerRow: align256(reg.width * bpp), offset: (totalBlocks + r) * BYTES_PER_BLOCK_SLICE }));
      totalBlocks += regions.length;
      planned.push({ textureId: tid, texture: tex, format: fmt, width, height, slices, scopePromise: null, submitted: false });
    }
    if (planned.length === 0 || totalBlocks === 0) return { targetProbes: {}, probedCount: 0, skippedTargets, stagingBuffer: options.stagingBuffer || null };

    const requiredBytes = totalBlocks * BYTES_PER_BLOCK_SLICE;
    let stagingBuffer = options.stagingBuffer || null;
    if (!stagingBuffer || stagingBuffer.destroyed === true || (typeof stagingBuffer.size === 'number' && stagingBuffer.size < requiredBytes)) {
      if (stagingBuffer && typeof stagingBuffer.destroy === 'function') { try { stagingBuffer.destroy(); } catch (_) {} }
      try {
        stagingBuffer = device.createBuffer({ size: Math.max(requiredBytes, MAX_PROBE_TARGETS * MAX_BLOCKS_PER_TARGET * BYTES_PER_BLOCK_SLICE), usage: GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_MAP_READ, label: 'frame_graph_tracer_staging' });
      } catch (_) { return { targetProbes: {}, probedCount: 0, skippedTargets: skippedTargets + planned.length, stagingBuffer: null }; }
    }

    const hasErrorScope = typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
    const cmdBuffers = [];
    for (let i = 0; i < planned.length; i += 1) {
      const job = planned[i];
      let scopePushed = false;
      try {
        if (hasErrorScope) { device.pushErrorScope('validation'); scopePushed = true; }
        const encoder = device.createCommandEncoder({ label: 'frame_graph_tracer_probe' });
        for (let r = 0; r < job.slices.length; r += 1) {
          const s = job.slices[r];
          encoder.copyTextureToBuffer({ texture: job.texture, mipLevel: 0, origin: { x: s.x, y: s.y, z: 0 }, aspect: 'all' }, { buffer: stagingBuffer, offset: s.offset, bytesPerRow: s.bytesPerRow, rowsPerImage: s.height }, { width: s.width, height: s.height, depthOrArrayLayers: 1 });
        }
        cmdBuffers.push(encoder.finish());
        job.submitted = true;
      } catch (_) { job.submitted = false; } finally {
        if (scopePushed) {
          try {
            const popped = device.popErrorScope();
            if (job.submitted) job.scopePromise = popped && typeof popped.then === 'function' ? popped.then((err) => err || null, () => ({ message: 'popErrorScope rejected' })) : popped || null;
            else if (popped && typeof popped.catch === 'function') popped.catch(() => null);
          } catch (_) { job.scopePromise = null; }
        }
      }
    }
    if (cmdBuffers.length === 0) return { targetProbes: {}, probedCount: 0, skippedTargets: skippedTargets + planned.length, stagingBuffer };
    try { device.queue.submit(cmdBuffers); } catch (_) { return { targetProbes: {}, probedCount: 0, skippedTargets: skippedTargets + planned.length, stagingBuffer }; }

    const targetProbes = {};
    let probedCount = 0, mapped = false;
    try {
      if (typeof device.queue.onSubmittedWorkDone === 'function') await device.queue.onSubmittedWorkDone();
      await stagingBuffer.mapAsync(GPU_MAP_MODE_READ, 0, requiredBytes);
      mapped = true;
      const bytes = new Uint8Array(stagingBuffer.getMappedRange(0, requiredBytes));
      for (let i = 0; i < planned.length; i += 1) {
        const job = planned[i];
        if (!job.submitted || (job.scopePromise !== null && job.scopePromise !== undefined && (await job.scopePromise))) { skippedTargets += 1; continue; }
        const stats = summarizeMultiRegionLuma(bytes, job.format, job.slices);
        if (stats) { targetProbes[String(job.textureId)] = Object.assign({ textureId: job.textureId, format: job.format, width: job.width, height: job.height }, stats); probedCount += 1; }
      }
    } catch (_) {} finally {
      if (mapped && typeof stagingBuffer.unmap === 'function') { try { stagingBuffer.unmap(); } catch (_) {} }
    }
    return { targetProbes, probedCount, skippedTargets, stagingBuffer };
  }

  function sanitizeTraceReport(report) {
    const src = report && typeof report === 'object' ? report : {};
    const rawPasses = Array.isArray(src.passes) ? src.passes : [];
    const cap = Math.min(rawPasses.length, MAX_PASSES_PER_FRAME), passes = new Array(cap);
    for (let i = 0; i < cap; i += 1) passes[i] = sanitizePassRecord(rawPasses[i], i);
    const targetProbes = {};
    if (src.targetProbes && typeof src.targetProbes === 'object') {
      const keys = Object.keys(src.targetProbes);
      for (let i = 0; i < keys.length && i < MAX_PROBE_TARGETS; i += 1) {
        const p = src.targetProbes[keys[i]];
        if (!p || typeof p !== 'object') continue;
        const rawKeyTid = p.textureId !== undefined ? p.textureId : keys[i];
        const tid = rawKeyTid === 0 || rawKeyTid === '0' ? 'swapchain' : sanitizeResourceId(rawKeyTid);
        if (tid === null) continue;
        targetProbes[String(tid)] = {
          textureId: tid, format: sanitizeFormat(p.format),
          width: Number.isFinite(p.width) && p.width > 0 ? p.width | 0 : 0,
          height: Number.isFinite(p.height) && p.height > 0 ? p.height | 0 : 0,
          nonZeroPixels: Number.isFinite(p.nonZeroPixels) && p.nonZeroPixels > 0 ? p.nonZeroPixels | 0 : 0,
          totalPixels: Number.isFinite(p.totalPixels) && p.totalPixels > 0 ? p.totalPixels | 0 : 0,
          minLuma: typeof p.minLuma === 'number' && Number.isFinite(p.minLuma) ? round6(p.minLuma) : null,
          maxLuma: typeof p.maxLuma === 'number' && Number.isFinite(p.maxLuma) ? round6(p.maxLuma) : null,
          hasNaN: Boolean(p.hasNaN),
        };
      }
    }
    const dag = src.dag && typeof src.dag === 'object' ? src.dag : walkBackwardsFromSwapchain(passes, targetProbes, { swapchainTextureIds: src.swapchainTextureIds, maxDagDepth: src.maxDagDepth });
    return {
      version: 1, frameIndex: Number.isFinite(src.frameIndex) ? src.frameIndex | 0 : 0,
      presentCount: Number.isFinite(src.presentCount) ? src.presentCount | 0 : 0,
      elapsedMs: Number.isFinite(src.elapsedMs) ? Math.round(src.elapsedMs) : 0,
      captureIndex: Number.isFinite(src.captureIndex) ? src.captureIndex | 0 : 1,
      passCount: passes.length, truncatedPasses: Boolean(src.truncatedPasses || rawPasses.length > MAX_PASSES_PER_FRAME),
      probedTargetCount: Object.keys(targetProbes).length,
      swapchainTextureIds: dag.swapchainTextureIds, swapchainPassIndices: dag.swapchainPassIndices,
      maxDepthReached: dag.maxDepthReached, cyclesSkipped: dag.cyclesSkipped,
      firstZeroOutputPasses: dag.firstZeroOutputPasses, nonZeroProducers: dag.nonZeroProducers,
      dagEdges: dag.dagEdges, swapchainChain: dag.swapchainChain, targetProbes, passes,
    };
  }

  function formatTraceLogLine(report) {
    return '[frame_graph_trace] ' + JSON.stringify(sanitizeTraceReport(report));
  }

  // --- Processor introspection helpers (only invoked during the 1 captured frame) ---

  function hashFromShaderMod(m) {
    return m && typeof m === 'object' ? (m.__pg6Shader && m.__pg6Shader.hash) || m.resolvedHash || m.requestedHash || m.hashHex || null : null;
  }

  function resolvePipelineHashes(processor, kind, pipelineId) {
    const out = { vsHash: null, fsHash: null, csHash: null };
    if (!processor || pipelineId === null || pipelineId === undefined) return out;
    const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : null;
    const mods = processor.shaderModules || null;
    const hashFromId = (sid) => (sid && mods ? hashFromShaderMod(mods.get(sid) || null) : null);
    const diag = processor._diagnosticsTracker || null;

    if (kind === 'compute') {
      const cMeta = (rsExt && rsExt.computePipelineMeta && rsExt.computePipelineMeta.get(pipelineId)) ||
        (processor._computePipelineMeta && processor._computePipelineMeta.get(pipelineId)) || null;
      let csHash = cMeta ? cMeta.csHash || hashFromId(cMeta.csId || cMeta.csShaderId || 0) : null;
      if (!csHash && diag && diag._computePipelines) csHash = (diag._computePipelines.get(pipelineId) || {}).csHash || null;
      if (!csHash && typeof processor._resolveShaderHashForPipeline === 'function') csHash = processor._resolveShaderHashForPipeline(pipelineId, 'compute');
      out.csHash = sanitizeHash(csHash);
      return out;
    }

    const pMeta = processor._pipelineMeta ? processor._pipelineMeta.get(pipelineId) || null : null;
    let vsHash = (pMeta && (pMeta.vertexShaderHash || pMeta.vsHash)) || null;
    let fsHash = (pMeta && (pMeta.fragmentShaderHash || pMeta.fsHash)) || null;
    if (!vsHash && pMeta && (pMeta.vsShaderId || pMeta.vsId)) vsHash = hashFromId(pMeta.vsShaderId || pMeta.vsId);
    if (!fsHash && pMeta && (pMeta.fsShaderId || pMeta.fsId)) fsHash = hashFromId(pMeta.fsShaderId || pMeta.fsId);
    if ((!vsHash || !fsHash) && rsExt && rsExt.pendingAsyncRenderPipelines) {
      const tok = rsExt.pendingAsyncRenderPipelines.get(pipelineId);
      if (tok) {
        if (!vsHash) vsHash = hashFromId(tok.shaderIdA || tok._rawShaderIdA || 0);
        if (!fsHash) fsHash = hashFromId(tok.shaderIdB || tok._rawShaderIdB || 0);
      }
    }
    if ((!vsHash || !fsHash) && processor._pendingRangedPipelines) {
      const r = processor._pendingRangedPipelines.get(pipelineId);
      if (r && Array.isArray(r.shaderIds)) {
        if (!vsHash && r.shaderIds[0]) vsHash = hashFromId(r.shaderIds[0]);
        if (!fsHash && r.shaderIds[1]) fsHash = hashFromId(r.shaderIds[1]);
      }
    }
    if ((!vsHash || !fsHash) && diag && diag._renderPipelines) {
      const d = diag._renderPipelines.get(pipelineId);
      if (d) { if (!vsHash && d.vsHash) vsHash = d.vsHash; if (!fsHash && d.fsHash) fsHash = d.fsHash; }
    }
    out.vsHash = sanitizeHash(vsHash);
    out.fsHash = sanitizeHash(fsHash);
    return out;
  }

  function buildObjectIdLookup(map) {
    const rev = new WeakMap();
    if (map && typeof map.entries === 'function') {
      for (const [id, obj] of map.entries()) if (obj && typeof obj === 'object') rev.set(obj, id);
    }
    return rev;
  }

  function extractBindGroupEntryIds(desc, passRec, texRev, bufRev, groupSlot, bgId) {
    const entries = Array.isArray(desc) ? desc : desc && Array.isArray(desc.entries) ? desc.entries : null;
    if (!entries) return;
    const pushUnique = (arr, id, cap) => {
      const sid = sanitizeResourceId(id);
      if (sid !== null && arr.length < cap && !arr.includes(sid)) arr.push(sid);
    };
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      if (!e || typeof e !== 'object') continue;
      if (e.entryUsedDummy === true || e.isDummy === true) {
        if (!passRec._seenDummies) passRec._seenDummies = new Set();
        const dKey = `${groupSlot}:${bgId}:${e.binding !== undefined ? e.binding : i}`;
        if (!passRec._seenDummies.has(dKey)) { passRec._seenDummies.add(dKey); passRec.dummyBindings += 1; }
        continue;
      }
      const br = e.boundResource && typeof e.boundResource === 'object' ? e.boundResource : null;
      const res = e.resource && typeof e.resource === 'object' ? e.resource : null;
      let texId = (Number.isInteger(e.textureId) && e.textureId > 0 && e.textureId) ||
        (Number.isInteger(e.planeTextureId) && e.planeTextureId > 0 && e.planeTextureId) ||
        (br && Number.isInteger(br.textureId) && br.textureId > 0 && br.textureId) ||
        (res && Number.isInteger(res.textureId) && res.textureId > 0 && res.textureId) || 0;
      if (!texId && texRev) {
        const texObj = e.texture || e.textureObj || (br && (br.texture || br._wgpuOwnerTexture)) || (res && (res.texture || res._wgpuOwnerTexture)) || null;
        if (texObj && typeof texObj === 'object') texId = texRev.get(texObj) || 0;
      }
      if (texId > 0) {
        const isWr = e.isWritableTexture === true || e.storageTextureAccess === 'write-only' || e.storageTextureAccess === 'read-write' ||
          e.type === 'storage-texture' || e.type === 'write-only' || e.type === 'read-write' || (e.kind === 'storage-texture' && e.access !== 'read-only');
        const isWo = e.storageTextureAccess === 'write-only' || e.type === 'write-only';
        if (isWr) pushUnique(passRec.writtenTextures, texId, MAX_WRITTEN_TEXTURES_PER_PASS);
        if (!isWo) pushUnique(passRec.readTextures, texId, MAX_READ_TEXTURES_PER_PASS);
        continue;
      }
      let bufId = (Number.isInteger(e.bufferId) && e.bufferId > 0 && e.bufferId) ||
        (br && Number.isInteger(br.bufferId) && br.bufferId > 0 && br.bufferId) ||
        (res && Number.isInteger(res.bufferId) && res.bufferId > 0 && res.bufferId) || 0;
      if (!bufId && bufRev) {
        const bufObj = e.buffer || e.bufferObj || (br && br.buffer) || (res && res.buffer) || null;
        if (bufObj && typeof bufObj === 'object') bufId = bufRev.get(bufObj) || 0;
      }
      if (bufId > 0) {
        const t = e.type || e.kind || e.bufferType;
        if (e.isWritableBuffer === true || t === 'storage' || e.access === 'read-write') pushUnique(passRec.writtenBuffers, bufId, MAX_WRITTEN_BUFFERS_PER_PASS);
        pushUnique(passRec.readBuffers, bufId, MAX_READ_BUFFERS_PER_PASS);
      }
    }
  }

  function snapshotActivePassBindGroups(processor, passRec, texRev, bufRev) {
    if (!processor || !processor._presentState || !passRec) return;
    const ps = processor._presentState;
    const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : null;
    for (let g = 0; g < 4; g += 1) {
      const bg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
      const bgId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
      const desc = (bg && bg._aliasDesc) || (ps.activeGroupDescs && ps.activeGroupDescs[g]) ||
        (bgId && rsExt && rsExt.bindGroupDescriptors ? rsExt.bindGroupDescriptors.get(bgId) : null) ||
        (bgId && processor._bindGroupMeta ? processor._bindGroupMeta.get(bgId) : null) || null;
      if (desc) extractBindGroupEntryIds(desc, passRec, texRev, bufRev, g, bgId || 0);
    }
  }

  function readDispatchCounters(processor, passDispatch) {
    const tr = passDispatch && passDispatch._viewDimGuardTracker ? passDispatch._viewDimGuardTracker : null;
    return {
      pendingSkips: (processor && processor._pendingAsyncPipelineSkips) || 0,
      noPipeDisp: (passDispatch && passDispatch._noPipelineDispatchSkips) || 0,
      overLimDisp: (passDispatch && passDispatch._overLimitDispatchSkips) || 0,
      bglDisp: (passDispatch && passDispatch._bglMismatchDispatchSkips) || 0,
      indSkips: (passDispatch && passDispatch._indirectValidationSkips) || 0,
      dummies: tr ? (tr.viewDimDummySubstitutions || 0) + (tr.sampleTypeDummySubstitutions || 0) : 0,
    };
  }

  function isHeavy3dFrame(hint, cfg) {
    if (!hint || typeof hint !== 'object') return false;
    if (hint.isHeavy3d === true) return true;
    const minP = (cfg && cfg.minPassCount3d) || HEAVY_3D_MIN_PASSES;
    const minD = (cfg && cfg.minDrawDispatch3d) || HEAVY_3D_MIN_DRAWS_DISPATCHES;
    if (Number.isFinite(hint.passCount) && hint.passCount >= minP) return true;
    const dd = (Number.isFinite(hint.drawCount) ? hint.drawCount : 0) + (Number.isFinite(hint.indirectDrawCount) ? hint.indirectDrawCount : 0) +
      (Number.isFinite(hint.dispatchCount) ? hint.dispatchCount : 0) + (Number.isFinite(hint.indirectDispatchCount) ? hint.indirectDispatchCount : 0) +
      (Number.isFinite(hint.drawDispatchCount) ? hint.drawDispatchCount : 0);
    return dd >= minD;
  }

  function estimateFrameComplexity(proc, cfg) {
    const cmds = proc && Array.isArray(proc._passCommands) ? proc._passCommands : null;
    if (!cmds || cmds.length === 0) return { passCount: 0, drawDispatchCount: 0, isHeavy3d: false };
    const minP = (cfg && cfg.minPassCount3d) || HEAVY_3D_MIN_PASSES;
    const minD = (cfg && cfg.minDrawDispatch3d) || HEAVY_3D_MIN_DRAWS_DISPATCHES;
    let passCount = 0, drawDispatchCount = 0, inCompute = false, inImplicitRender = false;
    for (let i = 0, n = cmds.length; i < n; i += 1) {
      const c = cmds[i];
      if (!c) continue;
      const t = c.type;
      if (t === 'renderState') {
        const k = (c._wgpuMeta && c._wgpuMeta.kind) || c._rsPassOp || c.kind;
        if (k === 'beginRenderPass') { passCount += 1; inCompute = false; inImplicitRender = false; }
        else if (k === 'endRenderPass') inImplicitRender = false;
      } else if (t === 'dispatchCompute' || t === 'dispatchIndirect') {
        drawDispatchCount += 1;
        if (!inCompute) { passCount += 1; inCompute = true; inImplicitRender = false; }
      } else if (t === 'draw' || t === 'drawIndexed' || t === 'drawIndirect' || t === 'drawIndexedIndirect') {
        drawDispatchCount += 1;
        if (inCompute) { inCompute = false; passCount += 1; inImplicitRender = true; }
        else if (!inImplicitRender && passCount === 0) { passCount += 1; inImplicitRender = true; }
      }
      if (passCount >= minP || drawDispatchCount >= minD) return { passCount, drawDispatchCount, isHeavy3d: true };
    }
    return { passCount, drawDispatchCount, isHeavy3d: false };
  }

  function resolveTexMeta(processor, id) {
    if (!processor || !(id > 0) || id === SWAPCHAIN_TEXTURE_ID) return null;
    const rsExt = typeof processor._getRenderStateExtension === 'function' ? processor._getRenderStateExtension() : null;
    const tpExt = typeof processor._getTexturePacketsExtension === 'function' ? processor._getTexturePacketsExtension() : null;
    return (rsExt && rsExt.textureMeta && rsExt.textureMeta.get(id)) ||
      (tpExt && tpExt._textureMeta && tpExt._textureMeta.get(id)) ||
      (processor._textureMeta && processor._textureMeta.get(id)) || null;
  }

  function makeSwapchainColorAtt(processor, ps, swapCtx, loadOp, storeOp, fmtHint) {
    const tex = (ps && ps.swapchainTexture) || (swapCtx && (swapCtx.swapchainTexture || swapCtx.canvasTexture)) || null;
    return {
      textureId: 'swapchain',
      format: sanitizeFormat(fmtHint || (tex && tex.format) || (processor && (processor._swapchainFormat || processor.format)) || 'bgra8unorm'),
      width: ((tex && tex.width) || (processor && processor._viewportWidth) || 0) | 0,
      height: ((tex && tex.height) || (processor && processor._viewportHeight) || 0) | 0,
      loadOp: sanitizeOp(loadOp) || 'load',
      storeOp: sanitizeOp(storeOp) || 'store',
    };
  }

  function extractRenderPassAttachments(processor, isSwapchain, descriptor, texRev, swapCtx) {
    const ps = processor ? processor._presentState : null;
    const colorAttachments = [];
    let depthAttachment = null;
    if (isSwapchain) {
      colorAttachments.push(makeSwapchainColorAtt(processor, ps, swapCtx, ps && ps.renderPassOpened ? 'load' : 'clear', 'store', null));
      return { colorAttachments, depthAttachment };
    }
    if (!descriptor || typeof descriptor !== 'object') return { colorAttachments, depthAttachment };
    const activeAtts = ps && Array.isArray(ps.activeRenderPassAttachments) ? ps.activeRenderPassAttachments : [];
    const swapTexA = ps && ps.swapchainTexture ? ps.swapchainTexture : null;
    const swapTexB = swapCtx ? swapCtx.swapchainTexture : null;
    const swapTexC = swapCtx ? swapCtx.canvasTexture : null;
    const swapViewA = ps && ps.swapchainView ? ps.swapchainView : null;
    const swapViewB = swapCtx ? swapCtx.swapchainView : null;
    const swapViewC = swapCtx ? swapCtx.canvasView : null;

    const resolveAtt = (att, isColor, slotHint) => {
      const viewObj = att.view && typeof att.view === 'object' ? att.view : null;
      const idAtt = extractExplicitTexId(att);
      const idView = extractExplicitTexId(viewObj);
      const idSlot = extractExplicitTexId(slotHint);
      const explicitPos = (typeof idAtt === 'number' && idAtt > 0 && idAtt) ||
        (typeof idView === 'number' && idView > 0 && idView) ||
        (typeof idSlot === 'number' && idSlot > 0 && idSlot) || 0;
      const texObj = (att.texture && typeof att.texture === 'object' && att.texture) ||
        (viewObj && ((viewObj.texture && typeof viewObj.texture === 'object' && viewObj.texture) ||
          (viewObj._wgpuOwnerTexture && typeof viewObj._wgpuOwnerTexture === 'object' && viewObj._wgpuOwnerTexture))) ||
        (slotHint && slotHint.texture && typeof slotHint.texture === 'object' && slotHint.texture) ||
        (explicitPos > 0 && processor && processor.textures ? processor.textures.get(explicitPos) : null) || null;
      const revId = !explicitPos && texObj ? ((texRev && texRev.get(texObj)) || extractExplicitTexId(texObj)) : null;
      const posId = explicitPos || (typeof revId === 'number' && revId > 0 ? revId : 0);
      const isSwap = isColor && Boolean(
        att.isSwapchain === true || (viewObj && viewObj.isSwapchain === true) || (slotHint && slotHint.isSwapchain === true) ||
        idAtt === 'swapchain' || idView === 'swapchain' || idSlot === 'swapchain' ||
        (viewObj && (viewObj === swapViewA || viewObj === swapViewB || viewObj === swapViewC)) ||
        (texObj && (texObj === swapTexA || texObj === swapTexB || texObj === swapTexC)) ||
        (!posId && (idAtt === 0 || idView === 0 || idSlot === 0))
      );
      if (isSwap) return makeSwapchainColorAtt(processor, ps, swapCtx, att.loadOp, att.storeOp, (slotHint && slotHint.format) || (att.format) || (viewObj && viewObj.format) || null);
      const tm = resolveTexMeta(processor, posId);
      const format = sanitizeFormat((slotHint && slotHint.format) || (att.format) || (viewObj && viewObj.format) || (tm && tm.format) || (texObj && texObj.format) || '');
      const width = ((slotHint && slotHint.width) || (tm && tm.width) || (texObj && texObj.width) || 0) | 0;
      const height = ((slotHint && slotHint.height) || (tm && tm.height) || (texObj && texObj.height) || 0) | 0;
      if (!isColor) return posId > 0 ? { textureId: posId, format } : null;
      if (!posId && !texObj && format === null && width === 0 && height === 0) {
        return makeSwapchainColorAtt(processor, ps, swapCtx, att.loadOp, att.storeOp, null);
      }
      if (!posId) return null;
      return { textureId: posId, format, width, height, loadOp: sanitizeOp(att.loadOp) || 'load', storeOp: sanitizeOp(att.storeOp) || 'store' };
    };

    const rawColors = Array.isArray(descriptor.colorAttachments) ? descriptor.colorAttachments : [];
    for (let i = 0, cursor = 0; i < rawColors.length; i += 1) {
      const att = rawColors[i];
      if (!att || !att.view) continue;
      let slotHint = null;
      while (cursor < activeAtts.length) {
        const cand = activeAtts[cursor++];
        if (cand && cand.isColor) { slotHint = cand; break; }
      }
      const resolved = resolveAtt(att, true, slotHint);
      if (resolved) colorAttachments.push(resolved);
    }
    if (descriptor.depthStencilAttachment && descriptor.depthStencilAttachment.view) {
      let depthSlot = null;
      for (let i = 0; i < activeAtts.length; i += 1) if (activeAtts[i] && !activeAtts[i].isColor) { depthSlot = activeAtts[i]; break; }
      depthAttachment = resolveAtt(descriptor.depthStencilAttachment, false, depthSlot);
    }
    return { colorAttachments, depthAttachment };
  }

  function syncPassAttachmentsFromDecoded(processor, passRec, decoded, swapCtx) {
    if (!processor || !passRec || !decoded || typeof decoded !== 'object') return;
    const ps = processor._presentState || null;
    const activeAtts = ps && Array.isArray(ps.activeRenderPassAttachments) ? ps.activeRenderPassAttachments : [];
    const reloadColors = ps && ps.activeRenderPassDesc && Array.isArray(ps.activeRenderPassDesc.colorAttachments) ? ps.activeRenderPassDesc.colorAttachments : null;
    if (Array.isArray(decoded.colors) && decoded.colors.length > 0) {
      const nextColors = [];
      for (let i = 0, cap = Math.min(decoded.colors.length, 8); i < cap; i += 1) {
        const c = decoded.colors[i];
        if (!c || (reloadColors && (!reloadColors[i] || !reloadColors[i].view))) continue;
        const rawTid = extractExplicitTexId(c);
        const prev = passRec.colorAttachments && passRec.colorAttachments[nextColors.length];
        if (c.isSwapchain === true || rawTid === 'swapchain' || rawTid === SWAPCHAIN_TEXTURE_ID || rawTid === 0) {
          nextColors.push(makeSwapchainColorAtt(processor, ps, swapCtx, c.loadOp || (prev && prev.loadOp), c.storeOp || (prev && prev.storeOp), c.view && c.view.format));
        } else if (typeof rawTid === 'number' && rawTid > 0) {
          let slot = null;
          for (let j = 0; j < activeAtts.length; j += 1) if (activeAtts[j] && activeAtts[j].isColor && activeAtts[j].textureId === rawTid) { slot = activeAtts[j]; break; }
          const tm = resolveTexMeta(processor, rawTid);
          const texObj = (slot && slot.texture) || (processor.textures ? processor.textures.get(rawTid) : null) || null;
          nextColors.push({
            textureId: rawTid,
            format: sanitizeFormat((slot && slot.format) || (c.view && c.view.format) || (tm && tm.format) || (texObj && texObj.format) || (prev && prev.format) || ''),
            width: ((slot && slot.width) || (tm && tm.width) || (texObj && texObj.width) || (prev && prev.width) || 0) | 0,
            height: ((slot && slot.height) || (tm && tm.height) || (texObj && texObj.height) || (prev && prev.height) || 0) | 0,
            loadOp: sanitizeOp(c.loadOp) || (prev && prev.loadOp) || 'load',
            storeOp: sanitizeOp(c.storeOp) || (prev && prev.storeOp) || 'store',
          });
        }
      }
      if (nextColors.length > 0) passRec.colorAttachments = nextColors;
    }
    const d = decoded.depthStencil;
    if (d && typeof d === 'object') {
      const dtid = extractExplicitTexId(d);
      if (typeof dtid === 'number' && dtid > 0 && dtid !== SWAPCHAIN_TEXTURE_ID) {
        const tm = resolveTexMeta(processor, dtid);
        const texObj = processor.textures ? processor.textures.get(dtid) : null;
        passRec.depthAttachment = { textureId: dtid, format: sanitizeFormat((d.view && d.view.format) || (tm && tm.format) || (texObj && texObj.format) || '') };
      }
    }
  }

  const DISABLED_TRACER = Object.freeze({
    enabled: false,
    isEnabled() { return false; },
    isArmed() { return false; },
    isAwaiting3d() { return false; },
    isCapturing() { return false; },
    shouldTrigger() { return false; },
    beginFrameCapture() { return false; },
    recordPass() { return null; },
    beginPass() { return null; },
    endPass() {},
    finishFrameCapture() { return RESOLVED_NULL; },
    getLastReport() { return null; },
    disarm() {},
  });

  function createFrameGraphTracer(opts, extraOpts) {
    const cfg = resolveFrameGraphTraceConfig(opts, extraOpts);
    if (!cfg || cfg.enabled !== true) return DISABLED_TRACER;

    const startMs = cfg.now();
    let armed = true, capturing = false, finishing = false, capturesRemaining = cfg.count, capturesCompleted = 0, seenPresents = 0;
    let awaiting3dCapture = cfg.mode === '3d', followup3dArmed = cfg.mode === '3d';
    let passes = [], truncatedPasses = false, currentPass = null, currentFrameMeta = null;
    let lastReport = null, stagingBuffer = null, uninstallHook = null;

    function destroyStagingBuffer() {
      if (stagingBuffer && typeof stagingBuffer.destroy === 'function') { try { stagingBuffer.destroy(); } catch (_) {} }
      stagingBuffer = null;
    }

    function disarm() {
      armed = false; capturing = false; awaiting3dCapture = false; currentPass = null;
      if (typeof uninstallHook === 'function') { try { uninstallHook(); } catch (_) {} uninstallHook = null; }
      destroyStagingBuffer();
    }

    function abortFrameCapture() {
      capturing = false; passes = []; truncatedPasses = false; currentPass = null; currentFrameMeta = null;
    }

    function shouldTrigger(presentCount, elapsedMs, frameHint) {
      if (!armed || capturing || finishing || capturesRemaining <= 0) return false;
      if (awaiting3dCapture) return isHeavy3dFrame(frameHint, cfg);
      const pCount = Number.isFinite(presentCount) ? presentCount : seenPresents;
      const elapsed = Number.isFinite(elapsedMs) ? elapsedMs : Math.max(0, cfg.now() - startMs);
      return pCount >= cfg.triggerPresent || (Number.isFinite(cfg.triggerDelayMs) && elapsed >= cfg.triggerDelayMs);
    }

    function beginFrameCapture(meta) {
      if (!armed || finishing || capturesRemaining <= 0) return false;
      capturing = true; passes = []; truncatedPasses = false; currentPass = null;
      const m = meta && typeof meta === 'object' ? meta : {};
      currentFrameMeta = {
        frameIndex: Number.isFinite(m.frameIndex) ? m.frameIndex | 0 : seenPresents,
        presentCount: Number.isFinite(m.presentCount) ? m.presentCount | 0 : seenPresents,
        elapsedMs: Number.isFinite(m.elapsedMs) ? m.elapsedMs : Math.max(0, cfg.now() - startMs),
        swapchainTextureIds: Array.isArray(m.swapchainTextureIds) ? m.swapchainTextureIds : ['swapchain'],
      };
      return true;
    }

    function finalizeCurrentPass() {
      if (!currentPass) return;
      const rec = currentPass;
      currentPass = null;
      if (passes.length < cfg.maxPasses) passes.push(sanitizePassRecord(rec, passes.length));
      else truncatedPasses = true;
    }

    function beginPass(passDesc) {
      if (!capturing) return null;
      finalizeCurrentPass();
      if (passes.length >= cfg.maxPasses) { truncatedPasses = true; return null; }
      const src = passDesc && typeof passDesc === 'object' ? passDesc : {};
      currentPass = {
        index: passes.length, kind: src.kind === 'compute' ? 'compute' : 'render',
        pipelineId: Number.isInteger(src.pipelineId) && src.pipelineId >= 0 ? src.pipelineId : null,
        vsHash: src.vsHash || null, fsHash: src.fsHash || null, csHash: src.csHash || null,
        drawCount: src.drawCount || 0, indirectDrawCount: src.indirectDrawCount || 0,
        dispatchCount: src.dispatchCount || 0, indirectDispatchCount: src.indirectDispatchCount || 0,
        skippedDraws: src.skippedDraws || 0, skippedDispatches: src.skippedDispatches || 0, dummyBindings: src.dummyBindings || 0,
        colorAttachments: Array.isArray(src.colorAttachments) ? src.colorAttachments.slice() : [],
        depthAttachment: src.depthAttachment || null,
        readTextures: Array.isArray(src.readTextures) ? src.readTextures.slice() : [],
        readBuffers: Array.isArray(src.readBuffers) ? src.readBuffers.slice() : [],
        writtenTextures: Array.isArray(src.writtenTextures) ? src.writtenTextures.slice() : [],
        writtenBuffers: Array.isArray(src.writtenBuffers) ? src.writtenBuffers.slice() : [],
      };
      return currentPass;
    }

    function recordPass(passDesc) {
      if (!capturing) return null;
      finalizeCurrentPass();
      if (passes.length >= cfg.maxPasses) { truncatedPasses = true; return null; }
      const clean = sanitizePassRecord(passDesc, passes.length);
      passes.push(clean);
      return clean;
    }

    function collectWrittenTargetDescriptors(passList, textureMap, swapchainTex) {
      const out = [], seen = new Set();
      const pushTarget = (rawTid, fmt, w, h) => {
        const tid = rawTid === 0 || rawTid === SWAPCHAIN_TEXTURE_ID ? 'swapchain' : rawTid;
        if (tid === null || tid === undefined || seen.has(tid)) return;
        seen.add(tid);
        if (tid === 'swapchain') {
          if (swapchainTex) {
            out.push({
              textureId: 'swapchain', texture: swapchainTex,
              format: fmt || swapchainTex.format || 'bgra8unorm',
              width: w || swapchainTex.width || 0, height: h || swapchainTex.height || 0,
              usage: swapchainTex.usage, sampleCount: swapchainTex.sampleCount !== undefined ? swapchainTex.sampleCount : 1,
              dimension: swapchainTex.dimension || '2d',
            });
          }
          return;
        }
        const entry = textureMap instanceof Map
          ? textureMap.get(tid) || textureMap.get(String(tid)) || null
          : textureMap && typeof textureMap === 'object' ? textureMap[tid] || textureMap[String(tid)] || null : null;
        if (!entry) return;
        const tex = entry.texture && typeof entry.texture === 'object' ? entry.texture : entry;
        out.push({
          textureId: tid, texture: tex, format: fmt || entry.format || tex.format || '',
          width: w || entry.width || tex.width || 0, height: h || entry.height || tex.height || 0,
          usage: entry.usage !== undefined ? entry.usage : tex.usage,
          sampleCount: entry.sampleCount !== undefined ? entry.sampleCount : tex.sampleCount !== undefined ? tex.sampleCount : 1,
          dimension: entry.dimension || tex.dimension || '2d',
        });
      };
      // Reverse pass order prioritizes swapchain and its immediate upstream targets within the 24-target cap.
      for (let i = passList.length - 1; i >= 0; i -= 1) {
        const p = passList[i];
        if (!p) continue;
        if (Array.isArray(p.colorAttachments)) for (let ci = 0; ci < p.colorAttachments.length; ci += 1) {
          const att = p.colorAttachments[ci];
          if (att) pushTarget(resolveColorAttachmentId(att, null), att.format, att.width, att.height);
        }
        if (Array.isArray(p.writtenTextures)) for (let ti = 0; ti < p.writtenTextures.length; ti += 1) pushTarget(p.writtenTextures[ti], null, 0, 0);
      }
      return out;
    }

    async function finishFrameCapture(device, textureLookup, finishOpts) {
      if (!capturing) return null;
      finalizeCurrentPass();
      capturing = false;
      finishing = true;
      capturesCompleted += 1;
      capturesRemaining = Math.max(0, capturesRemaining - 1);

      const meta = currentFrameMeta || { frameIndex: seenPresents, presentCount: seenPresents, elapsedMs: 0, swapchainTextureIds: ['swapchain'] };
      const capturedPasses = passes.slice();
      const wasTruncated = truncatedPasses;
      passes = []; truncatedPasses = false; currentFrameMeta = null;

      if (capturesRemaining === 0 && cfg.autoFollowup3d && !followup3dArmed && capturedPasses.length < cfg.lightFramePassThreshold) {
        followup3dArmed = true;
        awaiting3dCapture = true;
        capturesRemaining = 1;
      }

      try {
        const fo = finishOpts && typeof finishOpts === 'object' ? finishOpts : {};
        let targetProbes = fo.targetProbes && typeof fo.targetProbes === 'object' ? fo.targetProbes : null;
        if (!targetProbes && device) {
          const probeRes = await probeWrittenTargets(
            device, collectWrittenTargetDescriptors(capturedPasses, textureLookup, fo.swapchainTexture || null),
            { maxProbeTargets: cfg.maxProbeTargets, stagingBuffer }
          );
          stagingBuffer = probeRes.stagingBuffer;
          targetProbes = probeRes.targetProbes;
        }
        const dag = walkBackwardsFromSwapchain(capturedPasses, targetProbes || {}, {
          swapchainTextureIds: fo.swapchainTextureIds || meta.swapchainTextureIds, maxDagDepth: cfg.maxDagDepth,
        });
        const report = sanitizeTraceReport({
          frameIndex: meta.frameIndex, presentCount: meta.presentCount, elapsedMs: meta.elapsedMs,
          captureIndex: capturesCompleted, truncatedPasses: wasTruncated,
          swapchainTextureIds: dag.swapchainTextureIds, maxDagDepth: cfg.maxDagDepth,
          targetProbes: targetProbes || {}, dag, passes: capturedPasses,
        });
        lastReport = report;
        try { cfg.logFn(formatTraceLogLine(report)); } catch (_) {}
        return report;
      } finally {
        finishing = false;
        if (capturesRemaining <= 0) disarm();
      }
    }

    function installOnProcessor(device, processor) {
      if (!processor || !processor._passDispatch || !armed) return false;
      const passDispatch = processor._passDispatch;
      if (typeof passDispatch.attachFrameGraphTracer === 'function') passDispatch.attachFrameGraphTracer(tracer);
      else passDispatch._frameGraphTracer = tracer;
      processor._frameGraphTracer = tracer;

      const flushWasOwn = Object.prototype.hasOwnProperty.call(passDispatch, 'flushPresent');
      const origFlushPresent = passDispatch.flushPresent;
      if (typeof origFlushPresent !== 'function') return false;

      uninstallHook = () => {
        if (passDispatch.flushPresent === wrappedFlushPresent) {
          if (flushWasOwn) passDispatch.flushPresent = origFlushPresent;
          else delete passDispatch.flushPresent;
        }
        if (passDispatch._frameGraphTracer === tracer) passDispatch._frameGraphTracer = null;
        if (processor._frameGraphTracer === tracer) processor._frameGraphTracer = null;
      };
      if (device && device.lost && typeof device.lost.then === 'function') device.lost.then(() => disarm(), () => {});

      function wrapPassObject(pass, passRec, isCompute) {
        if (!pass || typeof pass !== 'object') return pass;
        const wrapMethod = (name, onCall) => {
          const orig = pass[name];
          if (typeof orig !== 'function') return;
          pass[name] = function (...args) { onCall(args); return orig.apply(pass, args); };
        };
        if (isCompute) {
          const noteCompute = (isInd) => {
            if (isInd) passRec.indirectDispatchCount += 1; else passRec.dispatchCount += 1;
            const pid = processor._presentState ? processor._presentState.activeComputePipelineId : null;
            if (pid !== null && pid !== undefined) {
              passRec.pipelineId = pid;
              if (!passRec.csHash) passRec.csHash = resolvePipelineHashes(processor, 'compute', pid).csHash;
            }
          };
          wrapMethod('dispatchWorkgroups', () => noteCompute(false));
          wrapMethod('dispatchWorkgroupsIndirect', () => noteCompute(true));
        } else {
          wrapMethod('draw', () => { passRec.drawCount += 1; });
          wrapMethod('drawIndexed', () => { passRec.drawCount += 1; });
          wrapMethod('drawIndirect', () => { passRec.indirectDrawCount += 1; });
          wrapMethod('drawIndexedIndirect', () => { passRec.indirectDrawCount += 1; });
        }
        return pass;
      }

      function wrappedFlushPresent(proc, opts) {
        if ((opts && opts.readbackOnly === true) || !armed || capturing || finishing) return origFlushPresent.call(this, proc, opts);
        seenPresents += 1;
        const effectivePresent = Math.max(seenPresents, (proc._presentCount || 0) + 1);
        const elapsedMs = Math.max(0, cfg.now() - startMs);
        const hasCmdList = Array.isArray(proc._passCommands);
        const speculative3d = awaiting3dCapture && !hasCmdList;
        const frameHint = awaiting3dCapture && hasCmdList ? estimateFrameComplexity(proc, cfg) : null;
        if (!speculative3d && !shouldTrigger(effectivePresent, elapsedMs, frameHint)) return origFlushPresent.call(this, proc, opts);

        beginFrameCapture({ frameIndex: (proc.frameCount || 0) + 1, presentCount: effectivePresent, elapsedMs });
        const texRev = buildObjectIdLookup(proc.textures);
        const bufRev = buildObjectIdLookup(proc.buffers);
        const swapCtx = { canvasTexture: null, swapchainTexture: null, canvasView: null, swapchainView: null };
        let lastCounters = readDispatchCounters(proc, this);

        const hookNames = ['ensurePresentRenderPass', 'beginExtensionRenderPass', 'ensurePresentComputePass', 'endPresentActivePass', 'executePresentRenderDraw', 'passSetBindGroup', '_updatePassFormatsFromDecodedBeginRenderPass'];
        const savedHooks = {};
        for (let i = 0; i < hookNames.length; i += 1) {
          const k = hookNames[i];
          savedHooks[k] = { hadOwn: Object.prototype.hasOwnProperty.call(this, k), fn: this[k] };
        }
        const presentSurface = proc._presentSurface || null;
        const acquireWasOwn = presentSurface ? Object.prototype.hasOwnProperty.call(presentSurface, 'acquirePresentTarget') : false;
        const origAcquireTarget = presentSurface && typeof presentSurface.acquirePresentTarget === 'function' ? presentSurface.acquirePresentTarget : null;

        const noteSwapFromState = (p) => {
          const ps = p && p._presentState;
          if (!ps) return;
          if (ps.swapchainTexture && !swapCtx.swapchainTexture) swapCtx.swapchainTexture = ps.swapchainTexture;
          if (ps.swapchainView && !swapCtx.swapchainView) swapCtx.swapchainView = ps.swapchainView;
        };

        const openRenderPassRec = (p, pass, pid, isSwap, descriptor) => {
          const hashes = resolvePipelineHashes(p, 'render', pid);
          const atts = extractRenderPassAttachments(p, isSwap, descriptor, texRev, swapCtx);
          const rec = beginPass({ kind: 'render', pipelineId: pid, vsHash: hashes.vsHash, fsHash: hashes.fsHash, colorAttachments: atts.colorAttachments, depthAttachment: atts.depthAttachment });
          if (rec) { snapshotActivePassBindGroups(p, rec, texRev, bufRev); wrapPassObject(pass, rec, false); }
        };

        const flushActive = () => {
          const cur = readDispatchCounters(proc, this);
          if (currentPass) {
            if (currentPass.kind === 'render' && currentPass.colorAttachments.length === 0 && proc._presentState && Array.isArray(proc._presentState.activeRenderPassAttachments) && proc._presentState.activeRenderPassAttachments.length > 0) {
              const colors = [];
              for (let i = 0; i < proc._presentState.activeRenderPassAttachments.length; i += 1) {
                const s = proc._presentState.activeRenderPassAttachments[i];
                if (s && s.isColor) colors.push(s);
              }
              if (colors.length > 0) syncPassAttachmentsFromDecoded(proc, currentPass, { colors }, swapCtx);
            }
            snapshotActivePassBindGroups(proc, currentPass, texRev, bufRev);
            const dDummy = Math.max(0, cur.dummies - lastCounters.dummies);
            if (dDummy > 0) currentPass.dummyBindings += dDummy;
            if (currentPass.kind === 'compute') {
              const dDispSkip = Math.max(0, cur.noPipeDisp - lastCounters.noPipeDisp) + Math.max(0, cur.overLimDisp - lastCounters.overLimDisp) +
                Math.max(0, cur.bglDisp - lastCounters.bglDisp) + Math.max(0, cur.indSkips - lastCounters.indSkips) + Math.max(0, cur.pendingSkips - lastCounters.pendingSkips);
              if (dDispSkip > 0) currentPass.skippedDispatches += dDispSkip;
            }
            finalizeCurrentPass();
          }
          lastCounters = cur;
        };

        if (origAcquireTarget) {
          presentSurface.acquirePresentTarget = function (...args) {
            const res = origAcquireTarget.apply(this, args);
            if (res && typeof res === 'object') {
              if (res.canvasTexture) swapCtx.canvasTexture = res.canvasTexture;
              if (res.swapchainTexture) swapCtx.swapchainTexture = res.swapchainTexture;
              if (res.canvasView) swapCtx.canvasView = res.canvasView;
              if (res.swapchainView) swapCtx.swapchainView = res.swapchainView;
            }
            return res;
          };
        }

        this.ensurePresentRenderPass = function (p, pipelineIdHint) {
          const prevPass = p._presentState ? p._presentState.activePass : null;
          const pass = savedHooks.ensurePresentRenderPass.fn.call(this, p, pipelineIdHint);
          if (pass && pass !== prevPass) {
            flushActive(); noteSwapFromState(p);
            const pid = pipelineIdHint !== undefined && pipelineIdHint !== null ? pipelineIdHint : p._presentState ? p._presentState.activePipelineId : null;
            openRenderPassRec(p, pass, pid, true, null);
          }
          return pass;
        };

        this.beginExtensionRenderPass = function (p, descriptor) {
          flushActive(); noteSwapFromState(p);
          const pass = savedHooks.beginExtensionRenderPass.fn.call(this, p, descriptor);
          if (pass) openRenderPassRec(p, pass, p._presentState ? p._presentState.activePipelineId : null, false, descriptor);
          return pass;
        };

        if (typeof savedHooks._updatePassFormatsFromDecodedBeginRenderPass.fn === 'function') {
          this._updatePassFormatsFromDecodedBeginRenderPass = function (p, decoded) {
            const res = savedHooks._updatePassFormatsFromDecodedBeginRenderPass.fn.call(this, p, decoded);
            if (currentPass && currentPass.kind === 'render' && decoded) syncPassAttachmentsFromDecoded(p, currentPass, decoded, swapCtx);
            return res;
          };
        }

        this.ensurePresentComputePass = function (p, pipelineIdHint) {
          const prevPass = p._presentState ? p._presentState.activePass : null;
          const pass = savedHooks.ensurePresentComputePass.fn.call(this, p, pipelineIdHint);
          if (pass && pass !== prevPass) {
            flushActive();
            const pid = pipelineIdHint !== undefined && pipelineIdHint !== null ? pipelineIdHint : p._presentState ? p._presentState.activeComputePipelineId : null;
            const rec = beginPass({ kind: 'compute', pipelineId: pid, csHash: resolvePipelineHashes(p, 'compute', pid).csHash });
            if (rec) { snapshotActivePassBindGroups(p, rec, texRev, bufRev); wrapPassObject(pass, rec, true); }
          }
          return pass;
        };

        this.endPresentActivePass = function (p) { flushActive(); return savedHooks.endPresentActivePass.fn.call(this, p); };

        this.executePresentRenderDraw = function (p, drawOpName, cmd, isIndexed, indirectBuffer) {
          const prevDrawn = p._drawCallCount || 0;
          const res = savedHooks.executePresentRenderDraw.fn.call(this, p, drawOpName, cmd, isIndexed, indirectBuffer);
          if (currentPass && currentPass.kind === 'render') {
            const pid = p._presentState ? p._presentState.activePipelineId : null;
            if (pid !== null && pid !== undefined) {
              currentPass.pipelineId = pid;
              if (!currentPass.vsHash || !currentPass.fsHash) {
                const hashes = resolvePipelineHashes(p, 'render', pid);
                if (!currentPass.vsHash) currentPass.vsHash = hashes.vsHash;
                if (!currentPass.fsHash) currentPass.fsHash = hashes.fsHash;
              }
            }
            if ((p._drawCallCount || 0) === prevDrawn) currentPass.skippedDraws += 1;
            snapshotActivePassBindGroups(p, currentPass, texRev, bufRev);
          }
          return res;
        };

        this.passSetBindGroup = function (p, pass, slot, bindGroup, dynamicOffsets) {
          const res = savedHooks.passSetBindGroup.fn.call(this, p, pass, slot, bindGroup, dynamicOffsets);
          if (currentPass) snapshotActivePassBindGroups(p, currentPass, texRev, bufRev);
          return res;
        };

        let result;
        try {
          result = origFlushPresent.call(this, proc, opts);
        } finally {
          flushActive();
          if (origAcquireTarget) { if (acquireWasOwn) presentSurface.acquirePresentTarget = origAcquireTarget; else delete presentSurface.acquirePresentTarget; }
          for (let i = 0; i < hookNames.length; i += 1) { const k = hookNames[i]; if (savedHooks[k].hadOwn) this[k] = savedHooks[k].fn; else delete this[k]; }
        }

        if (speculative3d) {
          let dd = 0;
          for (let i = 0; i < passes.length; i += 1) dd += (passes[i].drawCount || 0) + (passes[i].indirectDrawCount || 0) + (passes[i].dispatchCount || 0) + (passes[i].indirectDispatchCount || 0);
          if (!isHeavy3dFrame({ passCount: passes.length, drawDispatchCount: dd }, cfg)) { abortFrameCapture(); return result; }
        }

        const cTex = swapCtx.canvasTexture;
        const sTex = swapCtx.swapchainTexture || (proc._presentState && proc._presentState.swapchainTexture) || null;
        const probeSwapTex = (cTex && (typeof cTex.usage !== 'number' || (cTex.usage & GPU_TEXTURE_USAGE_COPY_SRC) !== 0)) ? cTex : (sTex || cTex || null);
        const finishPromise = finishFrameCapture(proc.device || device, proc.textures, { swapchainTexture: probeSwapTex });
        if (finishPromise && typeof finishPromise.catch === 'function') proc._lastFrameGraphTracePromise = finishPromise.catch(() => null);
        return result;
      }

      passDispatch.flushPresent = wrappedFlushPresent;
      return true;
    }

    const tracer = {
      enabled: true,
      config: Object.freeze({
        mode: cfg.mode, triggerPresent: cfg.triggerPresent, triggerDelayMs: cfg.triggerDelayMs,
        autoFollowup3d: cfg.autoFollowup3d, lightFramePassThreshold: cfg.lightFramePassThreshold,
        minPassCount3d: cfg.minPassCount3d, minDrawDispatch3d: cfg.minDrawDispatch3d,
        count: cfg.count, maxPasses: cfg.maxPasses, maxProbeTargets: cfg.maxProbeTargets, maxDagDepth: cfg.maxDagDepth,
      }),
      isEnabled() { return true; },
      isArmed() { return armed; },
      isAwaiting3d() { return armed && awaiting3dCapture; },
      isCapturing() { return capturing; },
      shouldTrigger, beginFrameCapture, beginPass, recordPass, endPass: finalizeCurrentPass,
      finishFrameCapture, installOnProcessor, getLastReport() { return lastReport; }, disarm,
    };
    return tracer;
  }

  function installIfEnabled(device, processor, value, opts) {
    const cfg = resolveFrameGraphTraceConfig(value, opts);
    if (!cfg) return null;
    const tracer = createFrameGraphTracer(cfg);
    if (!tracer || !tracer.enabled) return null;
    if (processor && typeof tracer.installOnProcessor === 'function') tracer.installOnProcessor(device, processor);
    return tracer;
  }

  const api = {
    DEFAULT_TRIGGER_PRESENT, DEFAULT_TRIGGER_DELAY_MS, LIGHT_FRAME_MAX_PASSES,
    HEAVY_3D_MIN_PASSES, HEAVY_3D_MIN_DRAWS_DISPATCHES, MAX_PASSES_PER_FRAME,
    MAX_READ_TEXTURES_PER_PASS, MAX_READ_BUFFERS_PER_PASS, MAX_PROBE_TARGETS,
    MAX_DAG_DEPTH, PROBE_BLOCK_SIZE, BYTES_PER_BLOCK_SLICE, DISABLED_TRACER,
    resolveFrameGraphTraceConfig, isCopyCompatibleColorFormat, bytesPerPixelForColorFormat,
    computeProbeRegions, computePixelLumaStats, summarizeMultiRegionLuma,
    estimateFrameComplexity, probeWrittenTargets, walkBackwardsFromSwapchain,
    sanitizeTraceReport, formatTraceLogLine, createFrameGraphTracer, installIfEnabled,
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root && typeof root === 'object') root.PlayGta6FrameGraphTracer = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
