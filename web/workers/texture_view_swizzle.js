// Channel swizzle (D3D12 Shader4ComponentMapping) for sampled texture views.
// GpuBindGroupEntry2 offset 14 (`swizzle`, docs/gpu_commands.md): 0 = identity, else bit 15 set and
// bits 0..11 hold one 3-bit selector per output channel r, g, b, a (0..3 = the view's r/g/b/a,
// 4 = constant 0, 5 = constant 1). planViewSwizzle() picks how to honour it:
//   'identity' - the mapping equals the identity for this view format (missing channels of r/rg/rgb
//                formats already read as 0/0/1), so the view needs no change;
//   'swizzle'  - the device has `texture-component-swizzle`: set GPUTextureViewDescriptor.swizzle;
//   'format'   - no feature, but viewing the texture as its BGRA<->RGBA twin (a format the texture
//                allows as a view format) turns the mapping into the identity;
//   'unsupported' - none of the above; the view samples the identity order.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6TextureViewSwizzle) and Node
// CommonJS (module.exports) compatible, with zero top-level lexical leaks.

(function (globalScope) {
  'use strict';

  const TEXTURE_COMPONENT_SWIZZLE_FEATURE = 'texture-component-swizzle';
  const SWIZZLE_PRESENT_BIT = 0x8000;
  const SELECTOR_CHARS = 'rgba01';
  const IDENTITY_SWIZZLE = 'rgba';
  const BGRA_RGBA_TWIN = Object.freeze({
    rgba8unorm: 'bgra8unorm',
    'rgba8unorm-srgb': 'bgra8unorm-srgb',
    bgra8unorm: 'rgba8unorm',
    'bgra8unorm-srgb': 'rgba8unorm-srgb',
  });
  const BC_CHANNELS = Object.freeze({ 1: 4, 2: 4, 3: 4, 4: 1, 5: 2, 6: 3, 7: 4 });

  // Decoded selector strings by the 12-bit mapping; at most 6^4 distinct entries.
  const _decodeCache = new Map();

  // Returns the WebGPU swizzle string ('bgra', 'rrr1', ...) or null for identity/absent/invalid.
  function decodeViewSwizzle(code) {
    if (typeof code !== 'number' || (code & SWIZZLE_PRESENT_BIT) === 0) return null;
    const m = code & 0x0fff;
    let str = _decodeCache.get(m);
    if (str !== undefined) return str;
    str = '';
    for (let c = 0; c < 4; c += 1) {
      const sel = (m >> (3 * c)) & 7;
      if (sel > 5) {
        str = null;
        break;
      }
      str += SELECTOR_CHARS[sel];
    }
    if (str === IDENTITY_SWIZZLE) str = null;
    _decodeCache.set(m, str);
    return str;
  }

  // Number of channels WebGPU returns real data for when sampling a view of `format`.
  function formatChannelCount(format) {
    if (typeof format !== 'string' || format.length === 0) return 4;
    if (/^(rgba|bgra|rgb10a2)/.test(format)) return 4;
    if (/^(rgb9e5|rg11b10)/.test(format)) return 3;
    if (/^rg\d/.test(format)) return 2;
    if (/^r\d/.test(format)) return 1;
    if (/^(depth|stencil)/.test(format)) return 1;
    const bc = /^bc([1-7])/.exec(format);
    if (bc) return BC_CHANNELS[bc[1]];
    if (/^eac-rg/.test(format)) return 2;
    if (/^eac-r/.test(format)) return 1;
    if (/^etc2-rgb8(-|unorm)/.test(format) && !/a1/.test(format)) return 3;
    return 4;
  }

  // Value a selector yields for a view with `channels` channels: 0..3 a real channel, 4 = 0, 5 = 1.
  function selectorValue(sel, channels) {
    if (sel < channels) return sel;
    if (sel === 3) return 5;
    if (sel <= 2) return 4;
    return sel;
  }

  function isIdentityForChannels(swizzle, channels) {
    for (let c = 0; c < 4; c += 1) {
      const sel = SELECTOR_CHARS.indexOf(swizzle[c]);
      if (selectorValue(sel, channels) !== selectorValue(c, channels)) return false;
    }
    return true;
  }

  // The mapping seen through a view whose r and b channels are swapped.
  function swapRedBlue(swizzle) {
    let out = '';
    for (let c = 0; c < 4; c += 1) {
      const ch = swizzle[c];
      out += ch === 'r' ? 'b' : ch === 'b' ? 'r' : ch;
    }
    return out;
  }

  function isViewFormatAllowed(candidate, baseFormat, viewFormats) {
    if (!candidate) return false;
    if (candidate === baseFormat) return true;
    if (viewFormats && typeof viewFormats.length === 'number') {
      for (let i = 0; i < viewFormats.length; i += 1) {
        if (viewFormats[i] === candidate) return true;
      }
    }
    return false;
  }

  // Coarse class of a mapping for diagnostics; never includes resource identity.
  function classifyViewSwizzle(swizzle) {
    if (typeof swizzle !== 'string') return 'identity';
    if (/[01]/.test(swizzle)) return 'constant';
    if (new Set(swizzle).size < 4) return 'broadcast';
    return 'permute';
  }

  function createSwizzlePlan() {
    return { kind: 'identity', swizzle: null, format: null };
  }

  // Fills `out` (or a new plan) with how a sampled view of `viewFormat` honours `code`.
  // `baseFormat`/`viewFormats` describe the texture (for the BGRA<->RGBA view-format fallback).
  function planViewSwizzle(code, viewFormat, baseFormat, viewFormats, hasSwizzleFeature, out) {
    const plan = out || createSwizzlePlan();
    plan.kind = 'identity';
    plan.swizzle = null;
    plan.format = null;
    const swizzle = decodeViewSwizzle(code);
    if (swizzle === null) return plan;
    plan.swizzle = swizzle;
    if (isIdentityForChannels(swizzle, formatChannelCount(viewFormat))) return plan;
    if (hasSwizzleFeature) {
      plan.kind = 'swizzle';
      return plan;
    }
    const twin = BGRA_RGBA_TWIN[viewFormat];
    if (
      twin &&
      isViewFormatAllowed(twin, baseFormat, viewFormats) &&
      isIdentityForChannels(swapRedBlue(swizzle), 4)
    ) {
      plan.kind = 'format';
      plan.format = twin;
      return plan;
    }
    plan.kind = 'unsupported';
    return plan;
  }

  function deviceHasSwizzleFeature(device) {
    const features = device && device.features;
    return Boolean(
      features && typeof features.has === 'function' && features.has(TEXTURE_COMPONENT_SWIZZLE_FEATURE)
    );
  }

  const _scratchPlan = createSwizzlePlan();

  // Applies the entry's swizzle `code` to a sampled view descriptor. Returns `desc` unchanged when
  // nothing is needed (or possible), else a copy made by `copyDesc(desc, overrides)` that carries
  // `swizzle` or the twin `format`. Unsupported mappings warn once per mapping via the handler.
  function applySampledViewSwizzle(handler, code, desc, viewFormat, texObj, texMeta, copyDesc) {
    if ((code & SWIZZLE_PRESENT_BIT) === 0) return desc;
    const texDesc = texObj && texObj.desc;
    const baseFormat =
      (texObj && typeof texObj.format === 'string' && texObj.format) ||
      (texMeta && typeof texMeta.format === 'string' && texMeta.format) ||
      (texDesc && texDesc.format) ||
      null;
    const viewFormats =
      (texObj && texObj.viewFormats) ||
      (texDesc && texDesc.viewFormats) ||
      (texMeta && texMeta.viewFormats) ||
      null;
    const plan = planViewSwizzle(
      code,
      viewFormat || baseFormat,
      baseFormat,
      viewFormats,
      deviceHasSwizzleFeature(handler && handler.device),
      _scratchPlan
    );
    if (plan.kind === 'swizzle') return copyDesc(desc, { swizzle: plan.swizzle });
    if (plan.kind === 'format') return copyDesc(desc, { format: plan.format });
    if (plan.kind === 'unsupported' && handler && typeof handler._recordTelemetryWarningOnce === 'function') {
      handler._recordTelemetryWarningOnce(
        `bg-view-swizzle-unsupported:${plan.swizzle}`,
        `texture view swizzle '${plan.swizzle}' (${classifyViewSwizzle(plan.swizzle)}) needs ${TEXTURE_COMPONENT_SWIZZLE_FEATURE}; sampling identity order`
      );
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
