'use strict';

// Cohesive policy module for:
// 1. WebGPU `*-srgb` viewFormats & `GPUTextureViewDescriptor.usage` handling on
//    `STORAGE_BINDING` textures (Wave 3 / R5 Bug 2, ref #2419):
//    - Probes device support once per GPUDevice (WeakMap-cached, zero steady-state alloc,
//      async validation error scope safe).
//    - Preserves `*-srgb` in `textureDesc.viewFormats` on linear `STORAGE_BINDING` textures
//      when supported, so RTV/SRV sRGB views can pass `usage = texUsage & ~STORAGE_BINDING`
//      instead of linearizing to `rgba8unorm`/`bgra8unorm` (~2.2x gamma corruption).
//    - Keeps `STORAGE_BINDING` UAV views in linear format with `STORAGE_BINDING` intact.
//    - Falls back cleanly to linear if a device/mock rejects `viewFormats` or `view.usage`.
// 2. O(1) resource mutation epoch activation (#3161) for `wgpu_resource_ops.js` and
//    `wgpu_resource_texture_ops.js` (buffers, textures, samplers, destroys).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6SrgbStorageViewPolicy) and Node.js CommonJS (module.exports).

(function (root) {
  const TEXTURE_USAGE = Object.freeze({
    COPY_SRC: 0x0001,
    COPY_DST: 0x0002,
    TEXTURE_BINDING: 0x0004,
    STORAGE_BINDING: 0x0008,
    RENDER_ATTACHMENT: 0x0010,
  });

  const TEXTURE_SRGB_TO_LINEAR = Object.freeze({
    'rgba8unorm-srgb': 'rgba8unorm',
    'bgra8unorm-srgb': 'bgra8unorm',
    'bc1-rgba-unorm-srgb': 'bc1-rgba-unorm',
    'bc2-rgba-unorm-srgb': 'bc2-rgba-unorm',
    'bc3-rgba-unorm-srgb': 'bc3-rgba-unorm',
    'bc7-rgba-unorm-srgb': 'bc7-rgba-unorm',
  });

  const DEFAULT_DEPTH_STENCIL_FORMATS = new Set([
    'stencil8',
    'depth16unorm',
    'depth24plus',
    'depth24plus-stencil8',
    'depth32float',
    'depth32float-stencil8',
  ]);

  const DEFAULT_BLOCK_FORMATS = new Set([
    'bc1-rgba-unorm', 'bc1-rgba-unorm-srgb',
    'bc2-rgba-unorm', 'bc2-rgba-unorm-srgb',
    'bc3-rgba-unorm', 'bc3-rgba-unorm-srgb',
    'bc4-r-unorm', 'bc4-r-snorm',
    'bc5-rg-unorm', 'bc5-rg-snorm',
    'bc6h-rgb-ufloat', 'bc6h-rgb-float',
    'bc7-rgba-unorm', 'bc7-rgba-unorm-srgb',
  ]);

  // Per-GPUDevice WeakMap cache of whether the device supports `*-srgb` viewFormats
  // combined with `STORAGE_BINDING` + `GPUTextureViewDescriptor.usage` restriction.
  const _deviceSrgbStorageSupport = typeof WeakMap === 'function' ? new WeakMap() : null;

  // Reusable scratch result object for zero-alloc hot-path view policy resolution.
  const _viewPolicyScratch = {
    rewrittenFormat: null,
    rewrittenUsage: undefined,
    canFallbackToLinear: false,
    linearSibling: null,
  };

  function isSrgbFormat(format) {
    return typeof format === 'string' && format.endsWith('-srgb');
  }

  function getLinearSiblingFormat(format) {
    if (typeof format !== 'string' || format.length === 0) {
      return null;
    }
    return Object.prototype.hasOwnProperty.call(TEXTURE_SRGB_TO_LINEAR, format)
      ? TEXTURE_SRGB_TO_LINEAR[format]
      : null;
  }

  function isNeverStorageFormatLocal(format) {
    if (typeof format !== 'string' || format.length === 0) {
      return false;
    }
    return (
      format.endsWith('-srgb') ||
      DEFAULT_DEPTH_STENCIL_FORMATS.has(format) ||
      DEFAULT_BLOCK_FORMATS.has(format)
    );
  }

  function descriptorHasSrgbViewFormat(viewFormats) {
    if (!Array.isArray(viewFormats) || viewFormats.length === 0) {
      return false;
    }
    for (let i = 0; i < viewFormats.length; i += 1) {
      const vf = viewFormats[i];
      if (typeof vf === 'string' && vf.endsWith('-srgb')) {
        return true;
      }
    }
    return false;
  }

  function stripSrgbViewFormats(viewFormats) {
    if (!Array.isArray(viewFormats) || viewFormats.length === 0) {
      return undefined;
    }
    const filtered = [];
    for (let i = 0; i < viewFormats.length; i += 1) {
      const vf = viewFormats[i];
      if (typeof vf !== 'string' || !vf.endsWith('-srgb')) {
        filtered.push(vf);
      }
    }
    return filtered.length > 0 ? filtered : undefined;
  }

  function getCachedDeviceSrgbStorageViewSupport(device) {
    if (!device || typeof device !== 'object' || !_deviceSrgbStorageSupport) {
      return undefined;
    }
    return _deviceSrgbStorageSupport.get(device);
  }

  function markDeviceSrgbStorageViewUnsupported(device) {
    if (device && typeof device === 'object' && _deviceSrgbStorageSupport) {
      _deviceSrgbStorageSupport.set(device, false);
    }
  }

  function resetDeviceSrgbStorageViewSupport(device) {
    if (device && typeof device === 'object' && _deviceSrgbStorageSupport) {
      _deviceSrgbStorageSupport.delete(device);
    }
  }

  /**
   * Lazily probe once per GPUDevice whether `STORAGE_BINDING` textures can declare
   * `*-srgb` in `viewFormats` and create sRGB views via `GPUTextureViewDescriptor.usage`
   * excluding `STORAGE_BINDING` (standard WebGPU in Chrome/Dawn).
   *
   * Safe against both synchronous throws (strict mocks) and async GPUValidationErrors
   * (`pushErrorScope('validation')` / `popErrorScope()`).
   */
  function probeDeviceSrgbStorageViewSupport(device) {
    if (!device || typeof device !== 'object') {
      return false;
    }
    if (_deviceSrgbStorageSupport) {
      const cached = _deviceSrgbStorageSupport.get(device);
      if (cached !== undefined) {
        return cached;
      }
    }
    if (typeof device._supportsSrgbStorageViewUsage === 'boolean') {
      if (_deviceSrgbStorageSupport) {
        _deviceSrgbStorageSupport.set(device, device._supportsSrgbStorageViewUsage);
      }
      return device._supportsSrgbStorageViewUsage;
    }
    if (typeof device.createTexture !== 'function') {
      if (_deviceSrgbStorageSupport) {
        _deviceSrgbStorageSupport.set(device, false);
      }
      return false;
    }

    const hasErrorScope =
      typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
    let pushedScope = false;
    if (hasErrorScope) {
      try {
        device.pushErrorScope('validation');
        pushedScope = true;
      } catch (_) {
        pushedScope = false;
      }
    }

    let probeTex = null;
    let supported = false;
    try {
      probeTex = device.createTexture({
        label: 'playgta6-probe-srgb-storage-view-usage',
        size: { width: 1, height: 1, depthOrArrayLayers: 1 },
        mipLevelCount: 1,
        sampleCount: 1,
        dimension: '2d',
        format: 'rgba8unorm',
        usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.STORAGE_BINDING,
        viewFormats: ['rgba8unorm-srgb'],
      });
      if (probeTex && typeof probeTex.createView === 'function') {
        const srgbView = probeTex.createView({
          format: 'rgba8unorm-srgb',
          dimension: '2d',
          usage: TEXTURE_USAGE.TEXTURE_BINDING,
        });
        const storageView = probeTex.createView({
          format: 'rgba8unorm',
          dimension: '2d',
          baseMipLevel: 0,
          mipLevelCount: 1,
          usage: TEXTURE_USAGE.STORAGE_BINDING,
        });
        supported = Boolean(srgbView && storageView);
      }
    } catch (_) {
      supported = false;
    } finally {
      if (probeTex && typeof probeTex.destroy === 'function') {
        try {
          probeTex.destroy();
        } catch (_) {
          // Ignore probe cleanup errors.
        }
      }
    }

    if (_deviceSrgbStorageSupport) {
      _deviceSrgbStorageSupport.set(device, supported);
    }

    if (pushedScope) {
      try {
        const errPromise = device.popErrorScope();
        if (errPromise && typeof errPromise.then === 'function') {
          errPromise.then(
            (gpuError) => {
              if (gpuError && _deviceSrgbStorageSupport) {
                _deviceSrgbStorageSupport.set(device, false);
              }
            },
            () => {
              // Ignore rejected error-scope promise on lost/mock device.
            }
          );
        }
      } catch (_) {
        // Ignore synchronous popErrorScope errors on mock device.
      }
    }

    return supported;
  }

  /**
   * Unified texture descriptor normalizer shared by `normalizeTextureDescriptorStandalone`
   * (wgpu_resource_ops.js) and `normalizeTextureDescriptor` (wgpu_resource_texture_ops.js).
   *
   * Preserves `*-srgb` entries in `viewFormats` on linear `STORAGE_BINDING` textures when
   * the device supports `GPUTextureViewDescriptor.usage`, and strips them only when the
   * device/mock rejects them or caller explicitly sets `preserveSrgbViewFormatsWithStorage: false`.
   */
  function normalizeTextureDescriptorWithSrgbPolicy(descriptor, opts = null) {
    if (!descriptor || typeof descriptor !== 'object') {
      return { descriptor, promoted1DTo2D: false };
    }
    const processor = opts && opts.processor ? opts.processor : null;
    const device = (opts && opts.device) || (processor && processor.device) || null;
    const promote1DTo2D =
      opts && typeof opts.promote1DTo2D === 'boolean'
        ? opts.promote1DTo2D
        : !processor || processor._promote1DTo2D !== false;
    const neverStorageCheck =
      opts && typeof opts.isNeverStorageFormat === 'function'
        ? opts.isNeverStorageFormat
        : isNeverStorageFormatLocal;

    const rawDimension = descriptor.dimension || '2d';
    const is1D = rawDimension === '1d';
    const is3D = rawDimension === '3d';
    const clamp3DSampleCount =
      is3D && typeof descriptor.sampleCount === 'number' && descriptor.sampleCount > 1;
    const rawUsage = typeof descriptor.usage === 'number' ? descriptor.usage >>> 0 : 0;
    const ensureCopySrc = (rawUsage & TEXTURE_USAGE.COPY_SRC) === 0;
    const hasStorageBinding = (rawUsage & TEXTURE_USAGE.STORAGE_BINDING) !== 0;
    const rawFormat = typeof descriptor.format === 'string' ? descriptor.format : '';
    const stripStorageForFormat = hasStorageBinding && neverStorageCheck(rawFormat);
    const rawViewFormats = Array.isArray(descriptor.viewFormats) ? descriptor.viewFormats : null;

    let stripIncompatibleSrgbViewFormat = false;
    if (
      hasStorageBinding &&
      !stripStorageForFormat &&
      rawViewFormats !== null &&
      descriptorHasSrgbViewFormat(rawViewFormats)
    ) {
      let keepSrgbViewFormats;
      if (opts && typeof opts.preserveSrgbViewFormatsWithStorage === 'boolean') {
        keepSrgbViewFormats = opts.preserveSrgbViewFormatsWithStorage;
      } else if (device) {
        keepSrgbViewFormats = probeDeviceSrgbStorageViewSupport(device);
      } else {
        // Standard WebGPU (Chrome/Dawn) supports *-srgb viewFormats with STORAGE_BINDING
        // when sRGB views restrict GPUTextureViewDescriptor.usage.
        keepSrgbViewFormats = true;
      }
      if (!keepSrgbViewFormats) {
        stripIncompatibleSrgbViewFormat = true;
      }
    }

    if (
      !is1D &&
      !clamp3DSampleCount &&
      !ensureCopySrc &&
      !stripStorageForFormat &&
      !stripIncompatibleSrgbViewFormat
    ) {
      return { descriptor, promoted1DTo2D: false };
    }

    const out = { ...descriptor };
    let promoted = false;
    if (is1D) {
      const size = descriptor.size;
      let width = 1;
      if (Array.isArray(size)) {
        width = Math.max(1, Math.floor(Number(size[0]) || 1));
      } else if (size && typeof size === 'object') {
        width = Math.max(1, Math.floor(Number(size.width) || 1));
      }
      if (promote1DTo2D) {
        promoted = true;
        out.dimension = '2d';
        if (processor && typeof processor._promoted1DTo2DCount === 'number') {
          processor._promoted1DTo2DCount += 1;
        }
      } else {
        out.dimension = '1d';
      }
      out.size = { width, height: 1, depthOrArrayLayers: 1 };
      out.mipLevelCount = 1;
    } else if (clamp3DSampleCount) {
      out.sampleCount = 1;
    }

    if (stripStorageForFormat) {
      let sanitizedUsage = rawUsage & ~TEXTURE_USAGE.STORAGE_BINDING;
      if (sanitizedUsage === 0) {
        sanitizedUsage = TEXTURE_USAGE.TEXTURE_BINDING;
      }
      out.usage = sanitizedUsage | TEXTURE_USAGE.COPY_SRC;
    } else {
      if (ensureCopySrc) {
        out.usage = rawUsage | TEXTURE_USAGE.COPY_SRC;
      }
      if (stripIncompatibleSrgbViewFormat) {
        const filtered = stripSrgbViewFormats(rawViewFormats);
        if (filtered !== undefined) {
          out.viewFormats = filtered;
        } else {
          delete out.viewFormats;
        }
      }
    }
    return { descriptor: out, promoted1DTo2D: promoted };
  }

  /**
   * Create a GPUTexture with automatic fallback if a device/mock synchronously rejects
   * `STORAGE_BINDING` + `*-srgb` in `viewFormats`.
   */
  function createTextureWithSrgbStorageFallback(device, effectiveDescriptor) {
    try {
      const texture = device.createTexture(effectiveDescriptor);
      return { texture, descriptor: effectiveDescriptor, fellBack: false };
    } catch (err) {
      const hasStorage =
        effectiveDescriptor &&
        typeof effectiveDescriptor.usage === 'number' &&
        (effectiveDescriptor.usage & TEXTURE_USAGE.STORAGE_BINDING) !== 0;
      if (
        hasStorage &&
        Array.isArray(effectiveDescriptor.viewFormats) &&
        descriptorHasSrgbViewFormat(effectiveDescriptor.viewFormats)
      ) {
        markDeviceSrgbStorageViewUnsupported(device);
        const fallbackDesc = { ...effectiveDescriptor };
        const filtered = stripSrgbViewFormats(effectiveDescriptor.viewFormats);
        if (filtered !== undefined) {
          fallbackDesc.viewFormats = filtered;
        } else {
          delete fallbackDesc.viewFormats;
        }
        const texture = device.createTexture(fallbackDesc);
        return { texture, descriptor: fallbackDesc, fellBack: true };
      }
      throw err;
    }
  }

  function resolveTextureUsageFlags(texture, meta, rsMeta, texDesc) {
    if (texture && typeof texture.usage === 'number' && texture.usage > 0) {
      return texture.usage >>> 0;
    }
    if (meta && typeof meta.usage === 'number' && meta.usage > 0) {
      return meta.usage >>> 0;
    }
    if (rsMeta && typeof rsMeta.usage === 'number' && rsMeta.usage > 0) {
      return rsMeta.usage >>> 0;
    }
    if (texDesc && typeof texDesc.usage === 'number' && texDesc.usage > 0) {
      return texDesc.usage >>> 0;
    }
    return 0;
  }

  /**
   * Zero-alloc policy resolver for `createSafeTextureView` when `viewDescriptor.format`
   * requests an `*-srgb` format.
   *
   * - If `viewRequestsStorage` is true: keeps `STORAGE_BINDING` intact and linearizes format.
   * - If parent texture lacks the requested `*-srgb` format in `viewFormats`: linearizes format.
   * - If parent texture has `STORAGE_BINDING` AND includes the `*-srgb` format in `viewFormats`:
   *   - When device supports `GPUTextureViewDescriptor.usage`, keeps `*-srgb` format and sets
   *     `rewrittenUsage = texUsage & ~STORAGE_BINDING` (when `viewDescriptor.usage` omitted/0)
   *     or preserves caller's non-storage `usage`, with `canFallbackToLinear = true`.
   *   - Otherwise (non-supporting device or texture has ONLY `STORAGE_BINDING` usage), falls
   *     back cleanly to linear.
   */
  function resolveSrgbStorageViewPolicy(
    device,
    texture,
    viewDescriptor,
    meta,
    rsMeta,
    texDesc,
    texFormat,
    viewRequestsStorage,
    out = _viewPolicyScratch
  ) {
    out.rewrittenFormat = null;
    out.rewrittenUsage = undefined;
    out.canFallbackToLinear = false;
    out.linearSibling = null;

    const reqFormat = viewDescriptor ? viewDescriptor.format : null;
    if (typeof reqFormat !== 'string' || !reqFormat.endsWith('-srgb')) {
      return out;
    }
    const linearSibling = getLinearSiblingFormat(reqFormat);
    if (!linearSibling) {
      return out;
    }
    out.linearSibling = linearSibling;

    // Storage UAV views can never use an sRGB format in WebGPU; keep STORAGE_BINDING and linearize.
    if (viewRequestsStorage) {
      out.rewrittenFormat = linearSibling;
      return out;
    }

    let missingSrgbViewFormat = false;
    if (texFormat && !texFormat.endsWith('-srgb')) {
      if (Array.isArray(texture.viewFormats)) {
        missingSrgbViewFormat = !texture.viewFormats.includes(reqFormat);
      } else if (texDesc && Array.isArray(texDesc.viewFormats)) {
        missingSrgbViewFormat = !texDesc.viewFormats.includes(reqFormat);
      } else if (rsMeta && 'viewFormats' in rsMeta) {
        missingSrgbViewFormat = !(
          Array.isArray(rsMeta.viewFormats) && rsMeta.viewFormats.includes(reqFormat)
        );
      } else if (meta && 'viewFormats' in meta) {
        missingSrgbViewFormat = !(
          Array.isArray(meta.viewFormats) && meta.viewFormats.includes(reqFormat)
        );
      } else if (texDesc && typeof texDesc.format === 'string' && !Array.isArray(texDesc.viewFormats)) {
        missingSrgbViewFormat = true;
      }
    }

    if (missingSrgbViewFormat) {
      out.rewrittenFormat = linearSibling;
      return out;
    }

    const texUsage = resolveTextureUsageFlags(texture, meta, rsMeta, texDesc);
    const texHasStorageBinding = (texUsage & TEXTURE_USAGE.STORAGE_BINDING) !== 0;
    if (!texHasStorageBinding) {
      return out;
    }

    const deviceSupports = device ? probeDeviceSrgbStorageViewSupport(device) : true;
    if (!deviceSupports) {
      out.rewrittenFormat = linearSibling;
      return out;
    }

    const reqUsage = typeof viewDescriptor.usage === 'number' ? viewDescriptor.usage >>> 0 : 0;
    if (reqUsage !== 0) {
      // Caller already specified a non-storage view usage (viewRequestsStorage is false).
      out.canFallbackToLinear = true;
      return out;
    }

    const nonStorageUsage = (texUsage & ~TEXTURE_USAGE.STORAGE_BINDING) >>> 0;
    if (nonStorageUsage === 0) {
      // Texture has ONLY STORAGE_BINDING; cannot omit STORAGE_BINDING via non-zero view.usage.
      out.rewrittenFormat = linearSibling;
      return out;
    }

    out.rewrittenUsage = nonStorageUsage;
    out.canFallbackToLinear = true;
    return out;
  }

  /**
   * Execute `texture.createView(effectiveViewDesc)` with safe linear fallback if the device
   * rejects an `*-srgb` view + `usage` on a `STORAGE_BINDING` texture at runtime.
   */
  function createTextureViewWithSrgbFallback(
    processor,
    texture,
    originalViewDesc,
    effectiveViewDesc,
    srgbPolicy
  ) {
    try {
      return {
        view: texture.createView(effectiveViewDesc),
        effectiveViewDesc,
        fellBackToLinear: false,
      };
    } catch (err) {
      if (srgbPolicy && srgbPolicy.canFallbackToLinear && srgbPolicy.linearSibling) {
        markDeviceSrgbStorageViewUnsupported(processor && processor.device);
        const fallbackDesc = { ...effectiveViewDesc, format: srgbPolicy.linearSibling };
        if (
          srgbPolicy.rewrittenUsage !== undefined &&
          (!originalViewDesc || originalViewDesc.usage === undefined)
        ) {
          delete fallbackDesc.usage;
        }
        return {
          view: texture.createView(fallbackDesc),
          effectiveViewDesc: fallbackDesc,
          fellBackToLinear: true,
        };
      }
      throw err;
    }
  }

  // ---- O(1) Resource Mutation Epoch Activation (#3161) ----

  function fallbackBumpResourceMutationEpoch(processor) {
    if (!processor || typeof processor !== 'object') {
      return 0;
    }
    const next = ((processor._resourceMutationEpoch | 0) + 1) >>> 0;
    processor._resourceMutationEpoch = next;
    return next;
  }

  function resolveBumpResourceMutationEpochFn() {
    if (root && typeof root === 'object') {
      const fastIdx = root.PlayGta6BindGroupRemapFastIndex;
      if (fastIdx && typeof fastIdx.bumpResourceMutationEpoch === 'function') {
        return fastIdx.bumpResourceMutationEpoch;
      }
      const bgCodec = root.PlayGta6BindGroupPacketCodec;
      if (bgCodec && typeof bgCodec.bumpResourceMutationEpoch === 'function') {
        return bgCodec.bumpResourceMutationEpoch;
      }
    }
    return fallbackBumpResourceMutationEpoch;
  }

  function hookResourceMapForEpoch(processor, map) {
    if (!map || typeof map !== 'object' || map._playgta6EpochHooked === true) {
      return;
    }
    if (typeof map.set !== 'function' || typeof map.delete !== 'function') {
      return;
    }
    const origSet = map.set;
    const origDelete = map.delete;
    const origClear = typeof map.clear === 'function' ? map.clear : null;
    try {
      Object.defineProperty(map, '_playgta6EpochHooked', {
        value: true,
        enumerable: false,
        configurable: true,
      });
      Object.defineProperty(map, 'set', {
        value: function epochTrackedMapSet(key, val) {
          const res = origSet.call(this, key, val);
          if (processor._resourceMutationEpochTracked === true) {
            resolveBumpResourceMutationEpochFn()(processor);
          }
          return res;
        },
        enumerable: false,
        writable: true,
        configurable: true,
      });
      Object.defineProperty(map, 'delete', {
        value: function epochTrackedMapDelete(key) {
          const had = origDelete.call(this, key);
          if (had && processor._resourceMutationEpochTracked === true) {
            resolveBumpResourceMutationEpochFn()(processor);
          }
          return had;
        },
        enumerable: false,
        writable: true,
        configurable: true,
      });
      if (origClear) {
        Object.defineProperty(map, 'clear', {
          value: function epochTrackedMapClear() {
            const hadEntries = typeof this.size === 'number' ? this.size > 0 : true;
            const res = origClear.call(this);
            if (hadEntries && processor._resourceMutationEpochTracked === true) {
              resolveBumpResourceMutationEpochFn()(processor);
            }
            return res;
          },
          enumerable: false,
          writable: true,
          configurable: true,
        });
      }
    } catch (_) {
      // Non-extensible / frozen mock Map.
    }
  }

  function ensureProcessorResourceMapsHooked(processor) {
    if (!processor || typeof processor !== 'object') {
      return;
    }
    hookResourceMapForEpoch(processor, processor.buffers);
    hookResourceMapForEpoch(processor, processor.textures);
    hookResourceMapForEpoch(processor, processor.samplers);
  }

  function initResourceMutationEpochTracking(processor) {
    if (!processor || typeof processor !== 'object') {
      return false;
    }
    if (processor._resourceMutationEpochTracked === false) {
      return false;
    }
    processor._resourceMutationEpochTracked = true;
    if (typeof processor._resourceMutationEpoch !== 'number') {
      processor._resourceMutationEpoch = 1;
    }
    ensureProcessorResourceMapsHooked(processor);
    return true;
  }

  function bumpResourceMutationEpochTracked(processor) {
    if (!processor || typeof processor !== 'object') {
      return 0;
    }
    if (processor._resourceMutationEpochTracked !== false) {
      processor._resourceMutationEpochTracked = true;
      ensureProcessorResourceMapsHooked(processor);
    }
    const bumpFn = resolveBumpResourceMutationEpochFn();
    return bumpFn(processor);
  }

  function wrapSamplerCreateWithEpoch(TargetProto) {
    if (!TargetProto || typeof TargetProto.handleCreateSampler !== 'function') {
      return false;
    }
    const orig = TargetProto.handleCreateSampler;
    if (orig._playgta6EpochWrapped === true) {
      return true;
    }
    const wrapped = function handleCreateSamplerWithEpoch(processor, view, payloadOffset) {
      const result = orig.call(this, processor, view, payloadOffset);
      bumpResourceMutationEpochTracked(processor);
      return result;
    };
    wrapped._playgta6EpochWrapped = true;
    TargetProto.handleCreateSampler = wrapped;
    return true;
  }

  const api = Object.freeze({
    TEXTURE_USAGE,
    TEXTURE_SRGB_TO_LINEAR,
    isSrgbFormat,
    getLinearSiblingFormat,
    descriptorHasSrgbViewFormat,
    stripSrgbViewFormats,
    probeDeviceSrgbStorageViewSupport,
    getCachedDeviceSrgbStorageViewSupport,
    markDeviceSrgbStorageViewUnsupported,
    resetDeviceSrgbStorageViewSupport,
    normalizeTextureDescriptorWithSrgbPolicy,
    createTextureWithSrgbStorageFallback,
    resolveSrgbStorageViewPolicy,
    createTextureViewWithSrgbFallback,
    initResourceMutationEpochTracking,
    bumpResourceMutationEpochTracked,
    wrapSamplerCreateWithEpoch,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6SrgbStorageViewPolicy = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
