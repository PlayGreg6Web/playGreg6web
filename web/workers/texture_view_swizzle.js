// Channel swizzle (D3D12 Shader4ComponentMapping) for sampled texture views.
// GpuBindGroupEntry2 offset 14 (`swizzle`, docs/gpu_commands.md): 0 = identity, else bit 15 set and
// bits 0..11 hold one 3-bit selector per output channel r, g, b, a (0..3 = the view's r/g/b/a,
// 4 = constant 0, 5 = constant 1). planViewSwizzle() picks how to honour it:
//   'identity'    - absent/invalid code, or the mapping equals the identity for this view format
//                   (missing channels of r/rg/rgb formats already read as 0/0/1);
//   'swizzle'     - the device has `texture-component-swizzle`: set GPUTextureViewDescriptor.swizzle
//                   (with usage: TEXTURE_BINDING enforced at view creation);
//   'unsupported' - non-identity mapping without `texture-component-swizzle`; sample identity order.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6TextureViewSwizzle) and Node
// CommonJS (module.exports) compatible, with zero top-level lexical leaks.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6TextureViewSwizzle) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6TextureViewSwizzle;
    }
    return;
  }

  function resolveSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) return globalThis[globalKey];
    if (globalScope && globalScope[globalKey]) return globalScope[globalKey];
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
      } catch (_) {}
      if (typeof globalThis !== 'undefined' && globalThis[globalKey]) return globalThis[globalKey];
      if (globalScope && globalScope[globalKey]) return globalScope[globalKey];
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_) {}
    }
    return null;
  }

  const fastpath = resolveSiblingModule('PlayGta6BindGroupV2Fastpath', './bind_group_v2_fastpath.js');
  const internTextureViewDesc =
    fastpath && typeof fastpath.internTextureViewDesc === 'function'
      ? fastpath.internTextureViewDesc
      : null;

  const TEXTURE_COMPONENT_SWIZZLE_FEATURE = 'texture-component-swizzle';
  const SWIZZLE_PRESENT_BIT = 0x8000;
  const IDENTITY_CODE_MASK = 0 | (1 << 3) | (2 << 6) | (3 << 9); // 0x0688 ('rgba')
  const SELECTOR_CHARS = 'rgba01';
  const BC_CHANNELS = Object.freeze({ 1: 4, 2: 4, 3: 4, 4: 1, 5: 2, 6: 3, 7: 4 });
  const MAX_CHANNEL_COUNT_CACHE = 256;

  // Decoded selector strings by the 12-bit mapping; at most 6^4 = 1296 valid entries.
  const _decodeCache = new Map();
  const _channelCountCache = new Map();
  // Per-handler deduplication so repeat unsupported-swizzle calls allocate zero strings.
  const _warnedHandlers = new WeakMap();

  function decodeValidMapping(m, s0, s1, s2, s3) {
    const cached = _decodeCache.get(m);
    if (cached !== undefined) return cached;
    const str = SELECTOR_CHARS[s0] + SELECTOR_CHARS[s1] + SELECTOR_CHARS[s2] + SELECTOR_CHARS[s3];
    _decodeCache.set(m, str);
    return str;
  }

  // Returns the WebGPU swizzle string ('bgra', 'rrr1', ...) or null for identity/absent/invalid.
  function decodeViewSwizzle(code) {
    if (typeof code !== 'number' || (code & SWIZZLE_PRESENT_BIT) === 0) return null;
    const m = code & 0x0fff;
    if (m === IDENTITY_CODE_MASK) return null;
    const cached = _decodeCache.get(m);
    if (cached !== undefined) return cached;
    const s0 = m & 7;
    const s1 = (m >> 3) & 7;
    const s2 = (m >> 6) & 7;
    const s3 = (m >> 9) & 7;
    if (s0 > 5 || s1 > 5 || s2 > 5 || s3 > 5) return null;
    return decodeValidMapping(m, s0, s1, s2, s3);
  }

  function computeFormatChannelCount(format) {
    if (format.startsWith('rgba') || format.startsWith('bgra') || format.startsWith('rgb10a2')) {
      return 4;
    }
    if (format.startsWith('rgb9e5') || format.startsWith('rg11b10')) return 3;
    if (format.startsWith('rg')) {
      const c2 = format.charCodeAt(2);
      if (c2 >= 48 && c2 <= 57) return 2;
    }
    if (format.startsWith('r')) {
      const c1 = format.charCodeAt(1);
      if (c1 >= 48 && c1 <= 57) return 1;
    }
    if (format.startsWith('depth') || format.startsWith('stencil')) return 1;
    if (format.startsWith('bc')) {
      const n = format.charCodeAt(2) - 48;
      if (n >= 1 && n <= 7) return BC_CHANNELS[n];
    }
    if (format.startsWith('eac-rg')) return 2;
    if (format.startsWith('eac-r')) return 1;
    if (format.startsWith('etc2-rgb8') && !format.includes('a1')) return 3;
    return 4;
  }

  // Number of channels WebGPU returns real data for when sampling a view of `format`.
  function formatChannelCount(format) {
    if (typeof format !== 'string' || format.length === 0) return 4;
    const cached = _channelCountCache.get(format);
    if (cached !== undefined) return cached;
    const count = computeFormatChannelCount(format);
    if (_channelCountCache.size < MAX_CHANNEL_COUNT_CACHE) {
      _channelCountCache.set(format, count);
    }
    return count;
  }

  // Value a selector yields for a view with `channels` channels: 0..3 a real channel, 4 = 0, 5 = 1.
  function selectorValue(sel, channels) {
    if (sel < channels) return sel;
    if (sel === 3) return 5;
    if (sel <= 2) return 4;
    return sel;
  }

  // Coarse class of a mapping for diagnostics; zero allocations, never includes resource identity.
  function classifyViewSwizzle(swizzle) {
    if (typeof swizzle !== 'string' || swizzle.length !== 4 || swizzle === 'rgba') return 'identity';
    const c0 = swizzle.charCodeAt(0);
    const c1 = swizzle.charCodeAt(1);
    const c2 = swizzle.charCodeAt(2);
    const c3 = swizzle.charCodeAt(3);
    if (
      c0 === 48 || c0 === 49 || c1 === 48 || c1 === 49 ||
      c2 === 48 || c2 === 49 || c3 === 48 || c3 === 49
    ) {
      return 'constant';
    }
    if (c0 === c1 || c0 === c2 || c0 === c3 || c1 === c2 || c1 === c3 || c2 === c3) {
      return 'broadcast';
    }
    return 'permute';
  }

  function createSwizzlePlan() {
    return { kind: 'identity', swizzle: null };
  }

  // Fills `out` (or a new plan) with how a sampled view of `viewFormat` honours `code`.
  function planViewSwizzle(code, viewFormat, hasSwizzleFeature, out) {
    const plan = out || createSwizzlePlan();
    plan.kind = 'identity';
    plan.swizzle = null;
    if (typeof code !== 'number' || (code & SWIZZLE_PRESENT_BIT) === 0) return plan;
    const m = code & 0x0fff;
    if (m === IDENTITY_CODE_MASK) return plan;
    const s0 = m & 7;
    const s1 = (m >> 3) & 7;
    const s2 = (m >> 6) & 7;
    const s3 = (m >> 9) & 7;
    if (s0 > 5 || s1 > 5 || s2 > 5 || s3 > 5) return plan;
    const ch = formatChannelCount(viewFormat);
    if (
      selectorValue(s0, ch) === selectorValue(0, ch) &&
      selectorValue(s1, ch) === selectorValue(1, ch) &&
      selectorValue(s2, ch) === selectorValue(2, ch) &&
      selectorValue(s3, ch) === selectorValue(3, ch)
    ) {
      return plan;
    }
    plan.swizzle = decodeValidMapping(m, s0, s1, s2, s3);
    plan.kind = hasSwizzleFeature ? 'swizzle' : 'unsupported';
    return plan;
  }

  function deviceHasSwizzleFeature(device) {
    const features = device && device.features;
    if (!features) return false;
    if (typeof features.has === 'function') {
      return features.has(TEXTURE_COMPONENT_SWIZZLE_FEATURE) === true;
    }
    if (Array.isArray(features)) {
      return features.includes(TEXTURE_COMPONENT_SWIZZLE_FEATURE);
    }
    return false;
  }

  const _scratchPlan = createSwizzlePlan();
  const _scratchSwizzleOverride = { swizzle: undefined };
  const _scratchViewDesc = {
    format: undefined,
    dimension: undefined,
    aspect: undefined,
    baseMipLevel: undefined,
    mipLevelCount: undefined,
    baseArrayLayer: undefined,
    arrayLayerCount: undefined,
    swizzle: undefined,
  };

  function internSwizzledViewDesc(desc, swizzle, copyDesc) {
    if (internTextureViewDesc) {
      const s = _scratchViewDesc;
      if (desc && typeof desc === 'object') {
        s.format = typeof desc.format === 'string' && desc.format !== 'undefined' ? desc.format : undefined;
        s.dimension = typeof desc.dimension === 'string' && desc.dimension !== 'undefined' ? desc.dimension : undefined;
        s.aspect = typeof desc.aspect === 'string' && desc.aspect !== 'undefined' ? desc.aspect : undefined;
        s.baseMipLevel = typeof desc.baseMipLevel === 'number' ? desc.baseMipLevel : undefined;
        s.mipLevelCount = typeof desc.mipLevelCount === 'number' ? desc.mipLevelCount : undefined;
        s.baseArrayLayer = typeof desc.baseArrayLayer === 'number' ? desc.baseArrayLayer : undefined;
        s.arrayLayerCount = typeof desc.arrayLayerCount === 'number' ? desc.arrayLayerCount : undefined;
      } else {
        s.format = undefined;
        s.dimension = undefined;
        s.aspect = undefined;
        s.baseMipLevel = undefined;
        s.mipLevelCount = undefined;
        s.baseArrayLayer = undefined;
        s.arrayLayerCount = undefined;
      }
      s.swizzle = swizzle;
      return internTextureViewDesc(s);
    }
    if (typeof copyDesc === 'function') {
      _scratchSwizzleOverride.swizzle = swizzle;
      return copyDesc(desc, _scratchSwizzleOverride);
    }
    return { swizzle };
  }

  // Applies the entry's swizzle `code` to a sampled view descriptor. Returns `desc` unchanged when
  // nothing is needed (or unsupported), else an interned frozen descriptor carrying `swizzle`
  // (zero allocations on steady-state hit). Unsupported mappings warn once per mapping per handler.
  function applySampledViewSwizzle(handler, code, desc, viewFormat, texObj, texMeta, copyDesc) {
    if (typeof code !== 'number' || (code & SWIZZLE_PRESENT_BIT) === 0) return desc;
    if ((code & 0x0fff) === IDENTITY_CODE_MASK) return desc;
    const effFormat =
      viewFormat ||
      (texObj && typeof texObj.format === 'string' && texObj.format) ||
      (texMeta && typeof texMeta.format === 'string' && texMeta.format) ||
      (texObj && texObj.desc && texObj.desc.format) ||
      null;
    const plan = planViewSwizzle(
      code,
      effFormat,
      deviceHasSwizzleFeature(handler && handler.device),
      _scratchPlan
    );
    if (plan.kind === 'swizzle') {
      return internSwizzledViewDesc(desc, plan.swizzle, copyDesc);
    }
    if (plan.kind === 'unsupported' && handler && typeof handler._recordTelemetryWarningOnce === 'function') {
      let warned = _warnedHandlers.get(handler);
      if (!warned) {
        warned = new Set();
        _warnedHandlers.set(handler, warned);
      }
      if (!warned.has(plan.swizzle)) {
        warned.add(plan.swizzle);
        handler._recordTelemetryWarningOnce(
          `bg-view-swizzle-unsupported:${plan.swizzle}`,
          `texture view swizzle '${plan.swizzle}' (${classifyViewSwizzle(plan.swizzle)}) needs ${TEXTURE_COMPONENT_SWIZZLE_FEATURE}; sampling identity order`
        );
      }
    }
    return desc;
  }

  const api = {
    TEXTURE_COMPONENT_SWIZZLE_FEATURE,
    SWIZZLE_PRESENT_BIT,
    decodeViewSwizzle,
    formatChannelCount,
    classifyViewSwizzle,
    createSwizzlePlan,
    planViewSwizzle,
    deviceHasSwizzleFeature,
    applySampledViewSwizzle,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (globalScope) {
    globalScope.PlayGta6TextureViewSwizzle = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
