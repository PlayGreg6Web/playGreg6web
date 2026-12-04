'use strict';

// Standalone, opt-in 3D-world frame visual probe for WebGPU workers and Node tests.
// Zero overhead when disabled; 100% lossless, read-only GPU texture readback + pass telemetry.
// UMD dual-compatible: classic Web Workers (importScripts -> globalThis.PlayGta6FrameVisualProbe)
// and Node CommonJS (module.exports). Zero top-level lexical declarations (idempotent double-load).
(function (root) {
  if (root && typeof root === 'object' && root.PlayGta6FrameVisualProbe) {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PlayGta6FrameVisualProbe;
    return;
  }

  const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
  const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
  const GPU_TEXTURE_USAGE_COPY_SRC = 0x0001;
  const GPU_MAP_MODE_READ = 0x0001;
  const WEBGPU_BYTES_PER_ROW_ALIGN = 256;
  const MAX_UNIQUE_UINT_SAMPLES = 256;
  const MAX_RECORDED_PASSES = 2048;
  const MAX_COLOR_TARGETS_PER_PASS = 16;
  const EMPTY_ARRAY = Object.freeze([]);
  const RESOLVED_EMPTY = Promise.resolve(EMPTY_ARRAY);
  const DEFAULT_HEAVY_FRAMES = Object.freeze([1, 10, 30, 55, 80]);
  const DEFAULT_MAX_READBACK_BYTES = 200 * 1024 * 1024;
  const DEFAULT_CONFIG = Object.freeze({
    enabled: false,
    heavyFrames: DEFAULT_HEAVY_FRAMES,
    minDrawsForHeavy: 100,
    minPassesForHeavy: 10,
    maxTexturesPerCapture: 64,
    maxReadbackBytes: DEFAULT_MAX_READBACK_BYTES,
  });

  const FORMAT_BPP = Object.freeze({
    rgba8unorm: 4, 'rgba8unorm-srgb': 4, bgra8unorm: 4, 'bgra8unorm-srgb': 4,
    rgb10a2unorm: 4, rg11b10ufloat: 4, r16float: 2, r32float: 4, depth32float: 4, r32uint: 4,
    rgba16float: 8, rg32float: 8, rg32uint: 8, rgba32float: 16,
  });
  const UNCOPYABLE_DEPTH_FORMATS = Object.freeze({
    depth32float: 1,
    depth24plus: 1,
    'depth24plus-stencil8': 1,
    'depth32float-stencil8': 1,
  });
  const READABLE_FLOAT_TWIN_FORMATS = Object.freeze({ r32float: 1, r16float: 1 });
  const TIER0_EXPOSURE_FMTS = Object.freeze({ rgba32float: 1, r32float: 1, rgba16float: 1, rg32float: 1 });
  const TIER1_HDR_FMTS = Object.freeze({ rgba16float: 1, rg11b10ufloat: 1, rgba32float: 1, rgb10a2unorm: 1 });
  const TIER2_DEPTH_VIS_FMTS = Object.freeze({
    depth32float: 1, 'depth32float-stencil8': 1, depth24plus: 1, 'depth24plus-stencil8': 1,
    r32uint: 1, rg32uint: 1, r32float: 1,
  });
  const TIER3_GBUFFER_FMTS = Object.freeze({
    rgba8unorm: 1, 'rgba8unorm-srgb': 1, bgra8unorm: 1, 'bgra8unorm-srgb': 1,
    rg16float: 1, r16float: 1,
  });
  const TIER_COUNT = 5;
  const QUOTA_MIN_CAP = 16;
  const BASE_TIER_QUOTAS = Object.freeze([12, 24, 12, 16, 0]);
  const BASE_TIER_QUOTA_SUM = 64;

  function isUncopyableDepthFormat(format) {
    if (typeof format !== 'string' || !format) return false;
    return Object.prototype.hasOwnProperty.call(UNCOPYABLE_DEPTH_FORMATS, format.toLowerCase());
  }

  function defaultLogFn(line) {
    if (typeof console !== 'undefined' && typeof console.log === 'function') console.log(line);
  }

  function alignBytesPerRow(unaligned) {
    const n = Number(unaligned);
    return Number.isFinite(n) && n > 0 ? Math.ceil(n / WEBGPU_BYTES_PER_ROW_ALIGN) * WEBGPU_BYTES_PER_ROW_ALIGN : 0;
  }

  function bytesPerPixelForFormat(format) {
    if (typeof format !== 'string' || !format) return 0;
    const key = format.toLowerCase();
    return Object.prototype.hasOwnProperty.call(FORMAT_BPP, key) ? FORMAT_BPP[key] : 0;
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

  function isCompressedFormat(fmt) {
    return fmt.indexOf('bc') === 0 || fmt.indexOf('etc2') === 0 || fmt.indexOf('eac') === 0 || fmt.indexOf('astc') === 0;
  }

  function classifyTextureTier(entry) {
    const fmt = typeof entry.format === 'string' ? entry.format.toLowerCase() : '';
    const w = entry.width | 0;
    const h = entry.height | 0;
    if (entry.isSwapchain) return { tier: 0, subTier: 0 };
    if (w >= 1 && w <= 4 && h >= 1 && h <= 4 && TIER0_EXPOSURE_FMTS[fmt]) return { tier: 0, subTier: 1 };
    if (w > 1920 || h > 1080) return { tier: 4, subTier: 0 };
    if (TIER1_HDR_FMTS[fmt] && w >= 240 && h >= 135) return { tier: 1, subTier: 0 };
    if ((TIER2_DEPTH_VIS_FMTS[fmt] || fmt.indexOf('depth24plus') === 0 || entry.floatTwinTexture) && w >= 640 && h >= 360) {
      return { tier: 2, subTier: 0 };
    }
    if (w >= 640 && h >= 360 && !isCompressedFormat(fmt)) {
      return { tier: 3, subTier: TIER3_GBUFFER_FMTS[fmt] ? 0 : 1 };
    }
    return { tier: 4, subTier: 0 };
  }

  function compareIds(a, b) {
    const na = typeof a === 'number' ? a : Number(a);
    const nb = typeof b === 'number' ? b : Number(b);
    if (Number.isFinite(na) && Number.isFinite(nb) && a !== '' && b !== '' && na !== nb) return na - nb;
    const sa = String(a === undefined || a === null ? '' : a);
    const sb = String(b === undefined || b === null ? '' : b);
    return sa < sb ? -1 : sa > sb ? 1 : 0;
  }

  function normalizeTextureItem(raw, fallbackIdx) {
    if (!raw) return null;
    let id;
    let obj;
    if (Array.isArray(raw) && raw.length >= 2 && raw[1] && typeof raw[1] === 'object') {
      id = raw[0];
      obj = raw[1];
    } else if (typeof raw === 'object') {
      obj = raw;
      id = obj.id !== undefined ? obj.id : obj.texId !== undefined ? obj.texId : fallbackIdx;
    } else {
      return null;
    }
    const gpuTex = obj.texture && typeof obj.texture === 'object' ? obj.texture : obj.gpuTexture || null;
    const format = obj.format || (gpuTex && gpuTex.format) || '';
    const width = (obj.width !== undefined ? obj.width : gpuTex && gpuTex.width) | 0;
    const height = (obj.height !== undefined ? obj.height : gpuTex && gpuTex.height) | 0;
    const dimension = obj.dimension || (gpuTex && gpuTex.dimension) || '2d';
    if (!format || width <= 0 || height <= 0 || dimension !== '2d') return null;
    const usage = obj.usage !== undefined ? obj.usage : gpuTex && gpuTex.usage;
    const sampleCount = obj.sampleCount !== undefined ? obj.sampleCount : gpuTex && gpuTex.sampleCount;
    const label = typeof obj.label === 'string' ? obj.label : gpuTex && typeof gpuTex.label === 'string' ? gpuTex.label : null;
    const floatTwinTexture =
      obj.floatTwinTexture && typeof obj.floatTwinTexture === 'object'
        ? obj.floatTwinTexture
        : obj.twinTexture && typeof obj.twinTexture === 'object'
          ? obj.twinTexture
          : null;
    const floatTwinFormat =
      typeof obj.floatTwinFormat === 'string' && obj.floatTwinFormat
        ? obj.floatTwinFormat
        : typeof obj.twinFormat === 'string' && obj.twinFormat
          ? obj.twinFormat
          : floatTwinTexture && typeof floatTwinTexture.format === 'string'
            ? floatTwinTexture.format
            : null;
    const floatTwinUsage =
      obj.floatTwinUsage !== undefined
        ? obj.floatTwinUsage
        : floatTwinTexture && floatTwinTexture.usage !== undefined
          ? floatTwinTexture.usage
          : undefined;
    const out = {
      id, format: String(format), width, height, dimension, usage,
      sampleCount: sampleCount !== undefined ? sampleCount : 1,
      isSwapchain: Boolean(obj.isSwapchain), label,
      texture: gpuTex || (typeof obj.createView === 'function' ? obj : obj.texture || null),
    };
    if (floatTwinTexture) {
      out.floatTwinTexture = floatTwinTexture;
      if (floatTwinFormat) out.floatTwinFormat = floatTwinFormat;
      if (floatTwinUsage !== undefined) out.floatTwinUsage = floatTwinUsage;
    }
    return out;
  }

  function isFullResRenderTarget(width, height) {
    return (width === 1280 && height === 720) || (width === 1920 && height === 1080);
  }

  function compareTierCandidates(a, b) {
    if (a.subTier !== b.subTier) return a.subTier - b.subTier;
    if (a.fullResRank !== b.fullResRank) return a.fullResRank - b.fullResRank;
    if (a.pixels !== b.pixels) return b.pixels - a.pixels;
    return compareIds(a.item.id, b.item.id);
  }

  function computeTierQuota(tier, quotaCap) {
    const base = BASE_TIER_QUOTAS[tier];
    if (base <= 0) return 0;
    if (quotaCap >= BASE_TIER_QUOTA_SUM) return base;
    return Math.floor((base * quotaCap) / BASE_TIER_QUOTA_SUM);
  }

  function rankAndSelectCandidates(buckets, cap, quotaCap) {
    for (let t = 0; t < TIER_COUNT; t++) {
      if (buckets[t].length > 1) buckets[t].sort(compareTierCandidates);
    }
    const out = [];
    if (quotaCap < QUOTA_MIN_CAP) {
      for (let t = 0; t < TIER_COUNT && out.length < cap; t++) {
        const list = buckets[t];
        for (let i = 0; i < list.length && out.length < cap; i++) out.push(list[i]);
      }
      return out;
    }
    const taken = [0, 0, 0, 0, 0];
    for (let t = 0; t < TIER_COUNT && out.length < cap; t++) {
      const quota = computeTierQuota(t, quotaCap);
      if (quota <= 0) continue;
      const list = buckets[t];
      const limit = list.length < quota ? list.length : quota;
      for (let i = 0; i < limit && out.length < cap; i++) {
        out.push(list[i]);
        taken[t] = i + 1;
      }
    }
    for (let t = 0; t < TIER_COUNT && out.length < cap; t++) {
      const list = buckets[t];
      for (let i = taken[t]; i < list.length && out.length < cap; i++) out.push(list[i]);
    }
    return out;
  }

  function selectProbeTextures(texturesIterable, maxCount) {
    if (!texturesIterable) return [];
    const cap = maxCount === undefined ? DEFAULT_CONFIG.maxTexturesPerCapture : maxCount | 0;
    if (cap <= 0) return [];
    const buckets = [[], [], [], [], []];
    let idx = 0;
    for (const raw of texturesIterable) {
      const norm = normalizeTextureItem(raw, idx++);
      if (!norm) continue;
      const cls = classifyTextureTier(norm);
      const tier = cls.tier >= 0 && cls.tier < TIER_COUNT ? cls.tier : TIER_COUNT - 1;
      buckets[tier].push({
        item: norm,
        tier,
        subTier: cls.subTier,
        fullResRank: isFullResRenderTarget(norm.width, norm.height) ? 0 : 1,
        pixels: norm.width * norm.height,
      });
    }
    const ranked = rankAndSelectCandidates(buckets, cap, cap);
    const out = new Array(ranked.length);
    for (let i = 0; i < ranked.length; i++) out[i] = Object.assign({ tier: ranked[i].tier }, ranked[i].item);
    return out;
  }

  function toDataView(bytes) {
    if (!bytes) return null;
    if (bytes instanceof ArrayBuffer) return new DataView(bytes);
    return ArrayBuffer.isView(bytes) ? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength) : null;
  }

  function summarizeUintTexture(view, fmt, w, h, bpp, stride) {
    const channels = fmt === 'rg32uint' ? 2 : 1;
    const minRowBytes = w * bpp;
    const pixelCount = w * h;
    const chSums = new Float64Array(channels);
    const uniqueSet = new Set();
    let nonZeroCount = 0, minUint = 0xffffffff, maxUint = 0, sampleCount = 0, sumAll = 0;
    for (let y = 0; y < h; y++) {
      const rowBase = y * stride;
      if (rowBase + minRowBytes > view.byteLength) break;
      for (let x = 0; x < w; x++) {
        const off = rowBase + x * bpp;
        const v0 = view.getUint32(off, true);
        let v1 = 0, pxNonZero = v0 !== 0;
        if (v0 < minUint) minUint = v0;
        if (v0 > maxUint) maxUint = v0;
        chSums[0] += v0; sumAll += v0; sampleCount++;
        if (channels === 2) {
          v1 = view.getUint32(off + 4, true);
          if (v1 !== 0) pxNonZero = true;
          if (v1 < minUint) minUint = v1;
          if (v1 > maxUint) maxUint = v1;
          chSums[1] += v1; sumAll += v1; sampleCount++;
        }
        if (pxNonZero) nonZeroCount++;
        if (uniqueSet.size < MAX_UNIQUE_UINT_SAMPLES) uniqueSet.add(channels === 2 ? v0 + ':' + v1 : v0);
      }
    }
    const denom = sampleCount > 0 ? sampleCount / channels : 1;
    const finalMin = sampleCount > 0 ? minUint : 0;
    const finalMax = sampleCount > 0 ? maxUint : 0;
    return {
      format: fmt, width: w, height: h, pixelCount, nonZeroCount,
      nonZeroPct: Math.round((nonZeroCount / pixelCount) * 10000) / 100,
      nanCount: 0, infCount: 0, minVal: finalMin, maxVal: finalMax,
      meanVal: sampleCount > 0 ? sumAll / sampleCount : 0,
      channelMeans: channels === 2 ? [chSums[0] / denom, chSums[1] / denom] : [chSums[0] / denom],
      minUint: finalMin, maxUint: finalMax, uniqueSampleCount: uniqueSet.size,
    };
  }

  function summarizeTextureBytes(bytes, format, width, height, bytesPerRow) {
    const fmt = typeof format === 'string' ? format.toLowerCase() : '';
    const bpp = bytesPerPixelForFormat(fmt);
    const w = width | 0, h = height | 0;
    const view = toDataView(bytes);
    if (!view || bpp <= 0 || w <= 0 || h <= 0) return null;
    const minRowBytes = w * bpp;
    const stride = bytesPerRow && bytesPerRow >= minRowBytes ? Math.floor(bytesPerRow) : minRowBytes;
    if (fmt === 'r32uint' || fmt === 'rg32uint') return summarizeUintTexture(view, fmt, w, h, bpp, stride);

    const isBgra = fmt === 'bgra8unorm' || fmt === 'bgra8unorm-srgb';
    const isRgba8 = fmt === 'rgba8unorm' || fmt === 'rgba8unorm-srgb' || isBgra;
    const isF16 = fmt === 'rgba16float';
    const isR16F = fmt === 'r16float';
    const isRg11B10 = fmt === 'rg11b10ufloat';
    const isRgb10A2 = fmt === 'rgb10a2unorm';
    const isRgba32 = fmt === 'rgba32float';
    const isRg32 = fmt === 'rg32float';
    const channels = isRg11B10 ? 3 : isRg32 ? 2 : isRgba8 || isF16 || isRgb10A2 || isRgba32 ? 4 : 1;

    const pixelCount = w * h;
    const chSums = new Float64Array(channels);
    const chCounts = new Uint32Array(channels);
    const tmp = new Float64Array(4);
    let nonZeroCount = 0, nanCount = 0, infCount = 0, finiteSum = 0, finiteCount = 0;
    let minVal = Infinity, maxVal = -Infinity;

    for (let y = 0; y < h; y++) {
      const rowBase = y * stride;
      if (rowBase + minRowBytes > view.byteLength) break;
      for (let x = 0; x < w; x++) {
        const off = rowBase + x * bpp;
        if (isRgba8) {
          tmp[0] = view.getUint8(off + (isBgra ? 2 : 0)) / 255;
          tmp[1] = view.getUint8(off + 1) / 255;
          tmp[2] = view.getUint8(off + (isBgra ? 0 : 2)) / 255;
          tmp[3] = view.getUint8(off + 3) / 255;
        } else if (isF16) {
          tmp[0] = decodeHalfFloat(view.getUint16(off, true));
          tmp[1] = decodeHalfFloat(view.getUint16(off + 2, true));
          tmp[2] = decodeHalfFloat(view.getUint16(off + 4, true));
          tmp[3] = decodeHalfFloat(view.getUint16(off + 6, true));
        } else if (isRg11B10) {
          const word = view.getUint32(off, true);
          tmp[0] = decodeUnsignedSmallFloat(word & 0x7ff, 6);
          tmp[1] = decodeUnsignedSmallFloat((word >>> 11) & 0x7ff, 6);
          tmp[2] = decodeUnsignedSmallFloat((word >>> 22) & 0x3ff, 5);
        } else if (isRgb10A2) {
          const word = view.getUint32(off, true);
          tmp[0] = (word & 0x3ff) / 1023;
          tmp[1] = ((word >>> 10) & 0x3ff) / 1023;
          tmp[2] = ((word >>> 20) & 0x3ff) / 1023;
          tmp[3] = ((word >>> 30) & 0x3) / 3;
        } else if (isRgba32) {
          tmp[0] = view.getFloat32(off, true); tmp[1] = view.getFloat32(off + 4, true);
          tmp[2] = view.getFloat32(off + 8, true); tmp[3] = view.getFloat32(off + 12, true);
        } else if (isRg32) {
          tmp[0] = view.getFloat32(off, true); tmp[1] = view.getFloat32(off + 4, true);
        } else if (isR16F) {
          tmp[0] = decodeHalfFloat(view.getUint16(off, true));
        } else {
          tmp[0] = view.getFloat32(off, true);
        }
        let pxNonZero = false;
        for (let c = 0; c < channels; c++) {
          const v = tmp[c];
          if (Number.isNaN(v)) {
            nanCount++;
          } else if (!Number.isFinite(v)) {
            infCount++; pxNonZero = true;
          } else {
            const norm = v === 0 ? 0 : v;
            if (norm !== 0) pxNonZero = true;
            if (norm < minVal) minVal = norm;
            if (norm > maxVal) maxVal = norm;
            finiteSum += norm; finiteCount++;
            chSums[c] += norm; chCounts[c]++;
          }
        }
        if (pxNonZero) nonZeroCount++;
      }
    }
    const channelMeans = new Array(channels);
    for (let c = 0; c < channels; c++) channelMeans[c] = chCounts[c] > 0 ? chSums[c] / chCounts[c] : null;
    return {
      format: fmt, width: w, height: h, pixelCount, nonZeroCount,
      nonZeroPct: Math.round((nonZeroCount / pixelCount) * 10000) / 100,
      nanCount, infCount,
      minVal: finiteCount > 0 ? minVal : null,
      maxVal: finiteCount > 0 ? maxVal : null,
      meanVal: finiteCount > 0 ? finiteSum / finiteCount : null,
      channelMeans,
    };
  }

  function sanitizeStringField(val, maxLen) {
    if (typeof val !== 'string') return null;
    const s = val.trim();
    return s ? (s.length > maxLen ? s.slice(0, maxLen) : s) : null;
  }

  function sanitizeTargetRef(target) {
    if (target === null || target === undefined) return null;
    if (typeof target === 'number' || typeof target === 'string') return target;
    if (typeof target !== 'object') return null;
    const out = {};
    if (target.id !== undefined) out.id = target.id;
    else if (target.textureId !== undefined) out.id = target.textureId;
    if (typeof target.format === 'string') out.format = target.format;
    if (Number.isFinite(target.width)) out.width = target.width | 0;
    if (Number.isFinite(target.height)) out.height = target.height | 0;
    if (typeof target.loadOp === 'string') out.loadOp = target.loadOp;
    if (typeof target.storeOp === 'string') out.storeOp = target.storeOp;
    if (typeof target.depthLoadOp === 'string') out.depthLoadOp = target.depthLoadOp;
    if (typeof target.depthStoreOp === 'string') out.depthStoreOp = target.depthStoreOp;
    return out;
  }

  function sanitizeViewport(vp) {
    if (vp === null || vp === undefined) return null;
    if (Array.isArray(vp) && vp.length >= 4) {
      return {
        x: Number.isFinite(vp[0]) ? vp[0] : 0, y: Number.isFinite(vp[1]) ? vp[1] : 0,
        width: Number.isFinite(vp[2]) ? vp[2] : 0, height: Number.isFinite(vp[3]) ? vp[3] : 0,
        minDepth: Number.isFinite(vp[4]) ? vp[4] : 0, maxDepth: Number.isFinite(vp[5]) ? vp[5] : 1,
      };
    }
    if (typeof vp !== 'object') return null;
    const out = {};
    let hasAny = false;
    if (Number.isFinite(vp.x)) { out.x = vp.x; hasAny = true; }
    if (Number.isFinite(vp.y)) { out.y = vp.y; hasAny = true; }
    if (Number.isFinite(vp.width)) { out.width = vp.width; hasAny = true; }
    else if (Number.isFinite(vp.w)) { out.width = vp.w; hasAny = true; }
    if (Number.isFinite(vp.height)) { out.height = vp.height; hasAny = true; }
    else if (Number.isFinite(vp.h)) { out.height = vp.h; hasAny = true; }
    if (Number.isFinite(vp.minDepth)) { out.minDepth = vp.minDepth; hasAny = true; }
    if (Number.isFinite(vp.maxDepth)) { out.maxDepth = vp.maxDepth; hasAny = true; }
    return hasAny ? out : null;
  }

  function sanitizePassSummary(passInfo, fallbackPassIdx) {
    const src = passInfo && typeof passInfo === 'object' ? passInfo : {};
    const rawColors = Array.isArray(src.colorTargets) ? src.colorTargets : [];
    const colorCap = rawColors.length < MAX_COLOR_TARGETS_PER_PASS ? rawColors.length : MAX_COLOR_TARGETS_PER_PASS;
    const colorTargets = new Array(colorCap);
    for (let i = 0; i < colorCap; i++) colorTargets[i] = sanitizeTargetRef(rawColors[i]);
    return {
      passIdx: Number.isFinite(src.passIdx) ? src.passIdx | 0 : fallbackPassIdx | 0,
      colorTargets,
      depthTarget: sanitizeTargetRef(src.depthTarget),
      drawCount: Number.isFinite(src.drawCount) && src.drawCount > 0 ? src.drawCount | 0 : 0,
      drawnCount: Number.isFinite(src.drawnCount) && src.drawnCount > 0 ? src.drawnCount | 0 : 0,
      skippedCount: Number.isFinite(src.skippedCount) && src.skippedCount > 0 ? src.skippedCount | 0 : 0,
      viewport: sanitizeViewport(src.viewport),
      depthCompare: sanitizeStringField(src.depthCompare, 32),
      depthWriteEnabled: typeof src.depthWriteEnabled === 'boolean' ? src.depthWriteEnabled : null,
      cullMode: sanitizeStringField(src.cullMode, 16),
      topology: sanitizeStringField(src.topology, 32),
      vertexShaderHash: sanitizeStringField(src.vertexShaderHash, 64),
      fragmentShaderHash: sanitizeStringField(src.fragmentShaderHash, 64),
    };
  }

  function destroyPendingJobs(jobs) {
    for (let i = 0; i < jobs.length; i++) {
      const j = jobs[i];
      if (!j.destroyed && j.stagingBuffer && typeof j.stagingBuffer.destroy === 'function') {
        try { j.stagingBuffer.destroy(); } catch (_) {}
        j.destroyed = true;
      }
    }
  }

  function resolveCopySpec(entry, maxBytes) {
    if (!entry || !entry.texture || entry.sampleCount > 1) return null;
    const origFmt = typeof entry.format === 'string' ? entry.format.toLowerCase() : '';
    let copyTexture = entry.texture;
    let copyFormat = origFmt;
    let copyUsage = entry.usage;
    let sourceFormat = null;
    let readVia = null;
    if (isUncopyableDepthFormat(origFmt)) {
      const twinTex = entry.floatTwinTexture || null;
      const twinFmt =
        typeof entry.floatTwinFormat === 'string' && entry.floatTwinFormat
          ? entry.floatTwinFormat.toLowerCase()
          : twinTex && typeof twinTex.format === 'string'
            ? twinTex.format.toLowerCase()
            : '';
      if (!twinTex || twinTex.destroyed === true || !READABLE_FLOAT_TWIN_FORMATS[twinFmt]) {
        return null;
      }
      copyTexture = twinTex;
      copyFormat = twinFmt;
      copyUsage =
        twinTex.usage !== undefined
          ? twinTex.usage
          : entry.floatTwinUsage !== undefined
            ? entry.floatTwinUsage
            : undefined;
      sourceFormat = origFmt;
      readVia = twinFmt + '-twin';
    }
    if (!copyTexture || copyTexture.destroyed === true) return null;
    if (typeof copyUsage === 'number' && (copyUsage & GPU_TEXTURE_USAGE_COPY_SRC) === 0) return null;
    const bpp = bytesPerPixelForFormat(copyFormat);
    if (bpp <= 0) return null;
    const bytesPerRow = alignBytesPerRow(entry.width * bpp);
    const copyBytes = bytesPerRow * entry.height;
    if (copyBytes <= 0 || copyBytes > maxBytes) return null;
    return { copyTexture, copyFormat, sourceFormat, readVia, bytesPerRow, copyBytes };
  }

  async function captureFrameTextures(device, textures, opts) {
    if (!device || typeof device.createBuffer !== 'function' || typeof device.createCommandEncoder !== 'function') return [];
    if (!device.queue || typeof device.queue.submit !== 'function') return [];
    if (!textures) return [];
    const options = opts && typeof opts === 'object' ? opts : {};
    const maxTextures = Number.isFinite(options.maxTexturesPerCapture)
      ? options.maxTexturesPerCapture | 0 : DEFAULT_CONFIG.maxTexturesPerCapture;
    const maxBytes = Number.isFinite(options.maxReadbackBytes) ? options.maxReadbackBytes : DEFAULT_CONFIG.maxReadbackBytes;
    const logFn = typeof options.logFn === 'function' ? options.logFn : defaultLogFn;
    const frameIndex = Number.isFinite(options.frameIndex) ? options.frameIndex : null;
    if (maxTextures <= 0 || maxBytes <= 0) return [];

    const buckets = [[], [], [], [], []];
    let idx = 0;
    let copyableCount = 0;
    for (const raw of textures) {
      const norm = normalizeTextureItem(raw, idx++);
      if (!norm) continue;
      const spec = resolveCopySpec(norm, maxBytes);
      if (!spec) continue;
      const cls = classifyTextureTier(norm);
      const tier = cls.tier >= 0 && cls.tier < TIER_COUNT ? cls.tier : TIER_COUNT - 1;
      buckets[tier].push({
        item: norm,
        spec,
        tier,
        subTier: cls.subTier,
        fullResRank: isFullResRenderTarget(norm.width, norm.height) ? 0 : 1,
        pixels: norm.width * norm.height,
      });
      copyableCount++;
    }
    if (copyableCount === 0) return [];
    const selected = rankAndSelectCandidates(buckets, copyableCount, maxTextures);

    const jobs = [];
    let plannedBytes = 0;
    const hasErrorScope = typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
    for (let i = 0; i < selected.length && jobs.length < maxTextures; i++) {
      const cand = selected[i];
      const entry = cand.item;
      const spec = cand.spec;
      if (plannedBytes + spec.copyBytes > maxBytes) continue;
      const { copyTexture, copyFormat, sourceFormat, readVia, bytesPerRow, copyBytes } = spec;

      let stagingBuffer = null;
      let scopePushed = false;
      let scopePromise = null;
      let submitted = false;
      try {
        if (hasErrorScope) {
          device.pushErrorScope('validation');
          scopePushed = true;
        }
        stagingBuffer = device.createBuffer({
          size: copyBytes, usage: GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_MAP_READ, label: 'frame_visual_probe_staging',
        });
        const encoder = device.createCommandEncoder({
          label: 'frame_visual_probe_readback_' + String(entry.id),
        });
        encoder.copyTextureToBuffer(
          { texture: copyTexture, mipLevel: 0, origin: { x: 0, y: 0, z: 0 }, aspect: 'all' },
          { buffer: stagingBuffer, offset: 0, bytesPerRow, rowsPerImage: entry.height },
          { width: entry.width, height: entry.height, depthOrArrayLayers: 1 }
        );
        device.queue.submit([encoder.finish()]);
        submitted = true;
      } catch (_) {
        submitted = false;
      } finally {
        if (scopePushed) {
          try {
            const popped = device.popErrorScope();
            if (submitted) {
              scopePromise =
                popped && typeof popped.then === 'function'
                  ? popped.then((err) => err || null, () => ({ message: 'popErrorScope rejected' }))
                  : popped || null;
            } else if (popped && typeof popped.catch === 'function') {
              popped.catch(() => null);
            }
          } catch (_e) {
            scopePromise = null;
          }
        }
      }
      if (!submitted) {
        if (stagingBuffer && typeof stagingBuffer.destroy === 'function') {
          try { stagingBuffer.destroy(); } catch (_e) {}
        }
        continue;
      }
      plannedBytes += copyBytes;
      jobs.push({
        id: entry.id, tier: cand.tier, format: copyFormat, sourceFormat, readVia,
        width: entry.width, height: entry.height,
        isSwapchain: entry.isSwapchain, label: entry.label,
        bytesPerRow, copyBytes, stagingBuffer, scopePromise, destroyed: false,
      });
    }
    if (jobs.length === 0) return [];

    const results = [];
    let actualReadBytes = 0;
    try {
      for (let i = 0; i < jobs.length; i++) {
        const job = jobs[i];
        let mapped = false;
        try {
          if (job.scopePromise !== null && job.scopePromise !== undefined) {
            const validationError = await job.scopePromise;
            if (validationError) continue;
          }
          await job.stagingBuffer.mapAsync(GPU_MAP_MODE_READ);
          mapped = true;
          const range = job.stagingBuffer.getMappedRange(0, job.copyBytes);
          const stats = summarizeTextureBytes(new Uint8Array(range), job.format, job.width, job.height, job.bytesPerRow);
          if (stats) {
            actualReadBytes += job.copyBytes;
            const item = {
              id: job.id, tier: job.tier, isSwapchain: job.isSwapchain, label: job.label, bytesRead: job.copyBytes, stats,
            };
            if (job.sourceFormat) item.sourceFormat = job.sourceFormat;
            if (job.readVia) item.readVia = job.readVia;
            results.push(item);
          }
        } catch (_) {
          // Non-fatal: individual staging buffer readback failed.
        } finally {
          if (mapped && typeof job.stagingBuffer.unmap === 'function') { try { job.stagingBuffer.unmap(); } catch (_e) {} }
          if (typeof job.stagingBuffer.destroy === 'function') { try { job.stagingBuffer.destroy(); } catch (_e) {} }
          job.destroyed = true;
        }
      }
    } finally {
      destroyPendingJobs(jobs);
    }
    if (results.length > 0 && typeof logFn === 'function') {
      logFn('[visual_probe_textures] ' + JSON.stringify({
        frameIndex, textureCount: results.length, totalReadbackBytes: actualReadBytes, textures: results,
      }));
    }
    return results;
  }

  const DISABLED_PROBE = Object.freeze({
    enabled: false,
    config: DEFAULT_CONFIG,
    isEnabled() { return false; },
    shouldCaptureFrame() { return false; },
    beginFrame() { return false; },
    recordPassSummary() { return false; },
    getPassSummaries() { return EMPTY_ARRAY; },
    formatPassReport() { return ''; },
    captureFrameTextures() { return RESOLVED_EMPTY; },
    noteIndirectDispatch() {},
    noteIndirectDraw() {},
    captureFrameIndirect() { return Promise.resolve(null); },
    resetIndirect() {},
    reset() {},
  });

  function resolveIndirectProbeModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6FrameIndirectProbe) {
      return globalThis.PlayGta6FrameIndirectProbe;
    }
    if (root && typeof root === 'object' && root.PlayGta6FrameIndirectProbe) {
      return root.PlayGta6FrameIndirectProbe;
    }
    if (typeof module !== 'undefined' && module.exports && typeof require === 'function') {
      try { return require('./frame_indirect_probe.js'); } catch (_) {}
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./frame_indirect_probe.js');
        if (typeof globalThis !== 'undefined' && globalThis.PlayGta6FrameIndirectProbe) {
          return globalThis.PlayGta6FrameIndirectProbe;
        }
      } catch (_) {}
    }
    return null;
  }

  function createFrameVisualProbe(opts) {
    if (!opts || opts.enabled !== true) return DISABLED_PROBE;
    const heavyList = Array.isArray(opts.heavyFrames) ? opts.heavyFrames : DEFAULT_HEAVY_FRAMES;
    const heavyFrameSet = new Set();
    for (let i = 0; i < heavyList.length; i++) {
      const n = heavyList[i] | 0;
      if (n > 0) heavyFrameSet.add(n);
    }
    const minDrawsForHeavy = Number.isFinite(opts.minDrawsForHeavy)
      ? Math.max(0, opts.minDrawsForHeavy | 0) : DEFAULT_CONFIG.minDrawsForHeavy;
    const minPassesForHeavy = Number.isFinite(opts.minPassesForHeavy)
      ? Math.max(0, opts.minPassesForHeavy | 0) : DEFAULT_CONFIG.minPassesForHeavy;
    const maxTexturesPerCapture = Number.isFinite(opts.maxTexturesPerCapture)
      ? Math.max(0, opts.maxTexturesPerCapture | 0) : DEFAULT_CONFIG.maxTexturesPerCapture;
    const maxReadbackBytes = Number.isFinite(opts.maxReadbackBytes)
      ? Math.max(0, opts.maxReadbackBytes) : DEFAULT_CONFIG.maxReadbackBytes;
    const logFn = typeof opts.logFn === 'function' ? opts.logFn : defaultLogFn;
    const indirectMod = resolveIndirectProbeModule();
    const indirectProbe =
      indirectMod && typeof indirectMod.createFrameIndirectProbe === 'function'
        ? indirectMod.createFrameIndirectProbe({ logFn })
        : null;
    const config = Object.freeze({
      enabled: true, heavyFrames: Object.freeze(Array.from(heavyFrameSet)),
      minDrawsForHeavy, minPassesForHeavy, maxTexturesPerCapture, maxReadbackBytes,
    });
    const passes = [];
    let heavyFrameCount = 0;
    let currentFrameIndex = null;

    return {
      enabled: true,
      config,
      isEnabled() { return true; },
      shouldCaptureFrame(heavyFrameIndex, drawCount, passCount) {
        if (!heavyFrameSet.has(heavyFrameIndex | 0)) return false;
        if (drawCount !== undefined && (Number.isFinite(drawCount) ? drawCount : 0) < minDrawsForHeavy) return false;
        const effectivePasses = passCount !== undefined
          ? (Number.isFinite(passCount) ? passCount : 0)
          : (passes.length > 0 ? passes.length : undefined);
        if (effectivePasses !== undefined && effectivePasses < minPassesForHeavy) return false;
        return true;
      },
      beginFrame(frameIndex, drawCount, passCount) {
        passes.length = 0;
        currentFrameIndex = Number.isFinite(frameIndex) ? frameIndex : null;
        if ((Number.isFinite(drawCount) ? drawCount : 0) < minDrawsForHeavy) return false;
        if (passCount !== undefined && (Number.isFinite(passCount) ? passCount : 0) < minPassesForHeavy) return false;
        heavyFrameCount++;
        return heavyFrameSet.has(heavyFrameCount);
      },
      recordPassSummary(passInfo) {
        if (passes.length >= MAX_RECORDED_PASSES) return false;
        passes.push(sanitizePassSummary(passInfo, passes.length));
        return true;
      },
      getPassSummaries() { return passes.slice(); },
      formatPassReport() {
        let totalDraws = 0, totalDrawn = 0, totalSkipped = 0;
        for (let i = 0; i < passes.length; i++) {
          totalDraws += passes[i].drawCount;
          totalDrawn += passes[i].drawnCount;
          totalSkipped += passes[i].skippedCount;
        }
        return '[visual_probe_passes] ' + JSON.stringify({
          frameIndex: currentFrameIndex, heavyFrame: heavyFrameCount, passCount: passes.length,
          totalDraws, totalDrawn, totalSkipped, passes,
        });
      },
      captureFrameTextures(device, textures, captureOpts) {
        const co = captureOpts && typeof captureOpts === 'object' ? captureOpts : null;
        return captureFrameTextures(device, textures, {
          maxTexturesPerCapture: co && Number.isFinite(co.maxTexturesPerCapture) ? co.maxTexturesPerCapture : maxTexturesPerCapture,
          maxReadbackBytes: co && Number.isFinite(co.maxReadbackBytes) ? co.maxReadbackBytes : maxReadbackBytes,
          logFn: co && typeof co.logFn === 'function' ? co.logFn : logFn,
          frameIndex: co && Number.isFinite(co.frameIndex) ? co.frameIndex : currentFrameIndex,
        });
      },
      noteIndirectDispatch(kind, pid, buffer, offset, ps, processor, gx, gy, gz) {
        if (indirectProbe) indirectProbe.noteIndirectDispatch(kind, pid, buffer, offset, ps, processor, gx, gy, gz);
      },
      noteIndirectDraw(kind, pid, buffer, offset, ps, processor) {
        if (indirectProbe) indirectProbe.noteIndirectDraw(kind, pid, buffer, offset, ps, processor);
      },
      captureFrameIndirect(device, captureOpts) {
        if (!indirectProbe) return Promise.resolve(null);
        const co = captureOpts && typeof captureOpts === 'object' ? captureOpts : null;
        return indirectProbe.captureFrameIndirect(device, {
          logFn: co && typeof co.logFn === 'function' ? co.logFn : logFn,
          frameIndex: co && Number.isFinite(co.frameIndex) ? co.frameIndex : currentFrameIndex,
        });
      },
      resetIndirect() {
        if (indirectProbe) indirectProbe.reset();
      },
      reset() {
        passes.length = 0;
        heavyFrameCount = 0;
        currentFrameIndex = null;
        if (indirectProbe) indirectProbe.reset();
      },
    };
  }

  const exportedApi = Object.freeze({
    DEFAULT_CONFIG, DEFAULT_MAX_READBACK_BYTES, MAX_RECORDED_PASSES, alignBytesPerRow, bytesPerPixelForFormat,
    isUncopyableDepthFormat, decodeHalfFloat, decodeUnsignedSmallFloat,
    classifyTextureTier, selectProbeTextures, summarizeTextureBytes, sanitizePassSummary,
    captureFrameTextures, createFrameVisualProbe,
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6FrameVisualProbe = exportedApi;
  else if (root && typeof root === 'object') root.PlayGta6FrameVisualProbe = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
