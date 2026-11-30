// Bind-group safety guards ported from Native Dawn executor (#2401 view-dimension dummy
// fallback & #2331 per-stage binding-limit guard) for the Browser WebGPU worker.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupLayoutGuards) and
// Node CommonJS (module.exports) compatible, with zero leaked top-level lexical bindings
// and zero-alloc hot paths.

(function (globalScope) {
  'use strict';

  const MAX_VIEW_DIM_UNFIXABLE_KINDS = 64;

  const VIEW_FIT = Object.freeze({
    SAME: 'same',
    COERCED: 'coerced',
    UNFIXABLE: 'unfixable',
  });

  const SHADER_STAGE = Object.freeze({
    VERTEX:
      typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.VERTEX === 'number'
        ? GPUShaderStage.VERTEX
        : 0x1,
    FRAGMENT:
      typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.FRAGMENT === 'number'
        ? GPUShaderStage.FRAGMENT
        : 0x2,
    COMPUTE:
      typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.COMPUTE === 'number'
        ? GPUShaderStage.COMPUTE
        : 0x4,
    ALL_RENDER:
      (typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.VERTEX === 'number'
        ? GPUShaderStage.VERTEX
        : 0x1) |
      (typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.FRAGMENT === 'number'
        ? GPUShaderStage.FRAGMENT
        : 0x2),
    ALL:
      (typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.VERTEX === 'number'
        ? GPUShaderStage.VERTEX
        : 0x1) |
      (typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.FRAGMENT === 'number'
        ? GPUShaderStage.FRAGMENT
        : 0x2) |
      (typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.COMPUTE === 'number'
        ? GPUShaderStage.COMPUTE
        : 0x4),
  });

  // WebGPU spec baseline defaults per shader stage (GPUSupportedLimits *PerShaderStage).
  const DEFAULT_STAGE_BINDING_LIMITS = Object.freeze({
    sampledTextures: 16,
    storageBuffers: 8,
    storageTextures: 4,
    uniformBuffers: 12,
    samplers: 16,
  });

  const TEX_DIM_FROM_CODE = Object.freeze(['1d', '2d', '3d']);
  const VIEW_DIM_FROM_CODE = Object.freeze([
    null,
    '1d',
    '2d',
    '2d-array',
    'cube',
    'cube-array',
    '3d',
  ]);

  // Pre-allocated scratch buffers for zero-alloc per-stage limit checking:
  // 3 stages (vertex=0, fragment=1, compute=2) x 5 categories:
  // 0: uniformBuffers, 1: storageBuffers, 2: sampledTextures, 3: samplers, 4: storageTextures.
  const STAGE_NAMES = Object.freeze(['vertex', 'fragment', 'compute']);
  const STAGE_BITS = Object.freeze([
    SHADER_STAGE.VERTEX,
    SHADER_STAGE.FRAGMENT,
    SHADER_STAGE.COMPUTE,
  ]);
  const CATEGORY_KEYS = Object.freeze([
    'uniformBuffers',
    'storageBuffers',
    'sampledTextures',
    'samplers',
    'storageTextures',
  ]);
  const CATEGORY_LABELS = Object.freeze([
    'uniform buffers',
    'storage buffers',
    'sampled textures',
    'samplers',
    'storage textures',
  ]);
  const _scratchStageCounts = new Uint32Array(15);
  const _scratchStageCaps = new Uint32Array(5);
  const _scratchResolvedLimits = {
    sampledTextures: DEFAULT_STAGE_BINDING_LIMITS.sampledTextures,
    storageBuffers: DEFAULT_STAGE_BINDING_LIMITS.storageBuffers,
    storageTextures: DEFAULT_STAGE_BINDING_LIMITS.storageTextures,
    uniformBuffers: DEFAULT_STAGE_BINDING_LIMITS.uniformBuffers,
    samplers: DEFAULT_STAGE_BINDING_LIMITS.samplers,
  };
  const _scratchViewParams = {
    textureDimension: '2d',
    depthOrArrayLayers: 1,
    width: null,
    height: null,
    viewDimension: null,
    baseArrayLayer: 0,
    arrayLayerCount: 0,
    entryViewDimension: '2d',
    isStorageTexture: false,
    multisampled: false,
  };

  // ---- View-dimension compatibility guard (#2401 parity) ----

  function normalizeTextureDimension(dim) {
    if (dim === '1d' || dim === '2d' || dim === '3d') return dim;
    if (typeof dim === 'number' && Number.isInteger(dim) && dim >= 0 && dim < 3) {
      return TEX_DIM_FROM_CODE[dim];
    }
    return '2d';
  }

  function normalizeViewDimension(dim) {
    if (
      dim === '1d' ||
      dim === '2d' ||
      dim === '2d-array' ||
      dim === 'cube' ||
      dim === 'cube-array' ||
      dim === '3d'
    ) {
      return dim;
    }
    if (typeof dim === 'number' && Number.isInteger(dim) && dim >= 0 && dim < 7) {
      return VIEW_DIM_FROM_CODE[dim];
    }
    return null;
  }

  function is2DFamilyViewDim(dim) {
    return dim === '2d' || dim === '2d-array' || dim === 'cube' || dim === 'cube-array';
  }

  function resolveEffectiveSourceViewDim(texDim, texLayers, requestedViewDim) {
    const normTex = normalizeTextureDimension(texDim);
    if (normTex === '3d') return '3d';
    if (normTex === '1d') return '1d';
    const normView = normalizeViewDimension(requestedViewDim);
    if (is2DFamilyViewDim(normView)) return normView;
    const layers =
      typeof texLayers === 'number' && Number.isFinite(texLayers) && texLayers > 1
        ? Math.floor(texLayers)
        : 1;
    return layers > 1 ? '2d-array' : '2d';
  }

  function writeViewDimResult(
    out,
    fit,
    compatible,
    useDummy,
    coercedDimension,
    coercedBaseArrayLayer,
    coercedArrayLayerCount,
    sourceViewDim,
    targetViewDim,
    mismatchKind
  ) {
    const target = out || {
      fit: VIEW_FIT.SAME,
      compatible: true,
      useDummy: false,
      coercedDimension: null,
      coercedBaseArrayLayer: null,
      coercedArrayLayerCount: null,
      sourceViewDim: '2d',
      targetViewDim: '2d',
      mismatchKind: null,
    };
    target.fit = fit;
    target.compatible = compatible;
    target.useDummy = useDummy;
    target.coercedDimension = coercedDimension;
    target.coercedBaseArrayLayer = coercedBaseArrayLayer;
    target.coercedArrayLayerCount = coercedArrayLayerCount;
    target.sourceViewDim = sourceViewDim;
    target.targetViewDim = targetViewDim;
    target.mismatchKind = mismatchKind;
    return target;
  }

  /**
   * Pure WebGPU view-dimension compatibility evaluator mirroring Native Dawn PR #2401
   * (`fit_view_to_entry` + cube square/layer checks).
   *
   * Zero-alloc when `out` scratch object is supplied.
   */
  function evaluateViewDimensionCompatibility(params, out = null) {
    const p = params || _scratchViewParams;
    const texDim = normalizeTextureDimension(p.textureDimension);
    const texLayers =
      typeof p.depthOrArrayLayers === 'number' &&
      Number.isFinite(p.depthOrArrayLayers) &&
      p.depthOrArrayLayers >= 1
        ? Math.floor(p.depthOrArrayLayers)
        : 1;
    const reqViewDim = normalizeViewDimension(p.viewDimension);
    const rawEntryDim = normalizeViewDimension(p.entryViewDimension) || '2d';
    const isStorage = Boolean(p.isStorageTexture);
    const multisampled = Boolean(p.multisampled);
    const entryDim =
      isStorage && (rawEntryDim === 'cube' || rawEntryDim === 'cube-array')
        ? '2d-array'
        : rawEntryDim;
    const baseLayer =
      typeof p.baseArrayLayer === 'number' &&
      Number.isFinite(p.baseArrayLayer) &&
      p.baseArrayLayer > 0
        ? Math.floor(p.baseArrayLayer)
        : 0;
    const reqLayerCount =
      typeof p.arrayLayerCount === 'number' &&
      Number.isFinite(p.arrayLayerCount) &&
      p.arrayLayerCount > 0
        ? Math.floor(p.arrayLayerCount)
        : 0;
    const width =
      typeof p.width === 'number' && Number.isFinite(p.width) && p.width > 0 ? p.width : null;
    const height =
      typeof p.height === 'number' && Number.isFinite(p.height) && p.height > 0 ? p.height : null;

    const sourceViewDim = resolveEffectiveSourceViewDim(texDim, texLayers, reqViewDim);

    // 1. Cross-dimension incompatibilities: no view of a 3D texture is 1D/2D/2D-array/cube,
    //    no view of a 1D texture is 2D/3D, and no view of a 2D texture is 1D/3D.
    if (texDim === '3d') {
      if (entryDim !== '3d') {
        return writeViewDimResult(
          out,
          VIEW_FIT.UNFIXABLE,
          false,
          true,
          null,
          null,
          null,
          '3d',
          entryDim,
          `3d->${entryDim}`
        );
      }
      if (reqViewDim && reqViewDim !== '3d') {
        return writeViewDimResult(
          out,
          VIEW_FIT.COERCED,
          true,
          false,
          '3d',
          null,
          null,
          '3d',
          '3d',
          null
        );
      }
      return writeViewDimResult(out, VIEW_FIT.SAME, true, false, null, null, null, '3d', '3d', null);
    }

    if (texDim === '1d') {
      if (entryDim !== '1d') {
        return writeViewDimResult(
          out,
          VIEW_FIT.UNFIXABLE,
          false,
          true,
          null,
          null,
          null,
          '1d',
          entryDim,
          `1d->${entryDim}`
        );
      }
      if (reqViewDim && reqViewDim !== '1d') {
        return writeViewDimResult(
          out,
          VIEW_FIT.COERCED,
          true,
          false,
          '1d',
          null,
          null,
          '1d',
          '1d',
          null
        );
      }
      return writeViewDimResult(out, VIEW_FIT.SAME, true, false, null, null, null, '1d', '1d', null);
    }

    // texDim === '2d'
    if (entryDim === '3d' || entryDim === '1d') {
      return writeViewDimResult(
        out,
        VIEW_FIT.UNFIXABLE,
        false,
        true,
        null,
        null,
        null,
        sourceViewDim,
        entryDim,
        `${sourceViewDim}->${entryDim}`
      );
    }

    // Multisampled textures can only be bound as '2d'.
    if (multisampled) {
      if (entryDim !== '2d' || sourceViewDim !== '2d') {
        return writeViewDimResult(
          out,
          VIEW_FIT.UNFIXABLE,
          false,
          true,
          null,
          null,
          null,
          sourceViewDim,
          entryDim,
          `${sourceViewDim}->${entryDim}`
        );
      }
      const needDimCoerce = Boolean(reqViewDim && reqViewDim !== '2d');
      return writeViewDimResult(
        out,
        needDimCoerce ? VIEW_FIT.COERCED : VIEW_FIT.SAME,
        true,
        false,
        needDimCoerce ? '2d' : null,
        null,
        null,
        '2d',
        '2d',
        null
      );
    }

    // W347 promoted 1D->2D LUT textures: a 2D texture receiving a legacy dimension:'1d' view
    // descriptor targeting a '2d' layout entry is coerced downstream by _textureView() with
    // baseArrayLayer:0, arrayLayerCount:1, mipLevelCount:1; keep it intact here.
    if (reqViewDim === '1d' && entryDim === '2d' && !multisampled) {
      return writeViewDimResult(
        out,
        VIEW_FIT.SAME,
        true,
        false,
        null,
        null,
        null,
        '2d',
        '2d',
        null
      );
    }

    const avail = texLayers > baseLayer ? texLayers - baseLayer : 0;
    const want = reqLayerCount > 0 ? Math.min(reqLayerCount, avail) : avail;

    // Cube / cube-array geometric constraints (WebGPU: square faces and >= 6 layers).
    if (entryDim === 'cube' || entryDim === 'cube-array') {
      if (
        texLayers < 6 ||
        avail < 6 ||
        (width !== null && height !== null && width !== height)
      ) {
        return writeViewDimResult(
          out,
          VIEW_FIT.UNFIXABLE,
          false,
          true,
          null,
          null,
          null,
          sourceViewDim,
          entryDim,
          `${sourceViewDim}->${entryDim}`
        );
      }
    }

    // 2. Same effective dimension within the 2D family: still verify layer range validity.
    if (sourceViewDim === entryDim) {
      if (avail < 1) {
        return writeViewDimResult(
          out,
          VIEW_FIT.UNFIXABLE,
          false,
          true,
          null,
          null,
          null,
          sourceViewDim,
          entryDim,
          `${sourceViewDim}->${entryDim}`
        );
      }
      if (entryDim === 'cube') {
        const effCount = reqLayerCount > 0 ? reqLayerCount : avail;
        if (effCount !== 6) {
          return writeViewDimResult(
            out,
            VIEW_FIT.UNFIXABLE,
            false,
            true,
            null,
            null,
            null,
            sourceViewDim,
            entryDim,
            `${sourceViewDim}->cube`
          );
        }
      } else if (entryDim === 'cube-array') {
        const effCount = reqLayerCount > 0 ? reqLayerCount : avail;
        if (effCount < 6 || effCount % 6 !== 0) {
          return writeViewDimResult(
            out,
            VIEW_FIT.UNFIXABLE,
            false,
            true,
            null,
            null,
            null,
            sourceViewDim,
            entryDim,
            `${sourceViewDim}->cube-array`
          );
        }
      }
      // If reqViewDim was non-2D (e.g. '1d' on a promoted 2D texture), coerce descriptor dimension.
      if (reqViewDim && reqViewDim !== entryDim) {
        return writeViewDimResult(
          out,
          VIEW_FIT.COERCED,
          true,
          false,
          entryDim,
          null,
          entryDim === '2d' ? 1 : null,
          sourceViewDim,
          entryDim,
          null
        );
      }
      return writeViewDimResult(
        out,
        VIEW_FIT.SAME,
        true,
        false,
        null,
        null,
        null,
        sourceViewDim,
        entryDim,
        null
      );
    }

    // 3. Coercion within the 2D family (2d / 2d-array / cube / cube-array).
    if (entryDim === '2d') {
      if (avail < 1) {
        return writeViewDimResult(
          out,
          VIEW_FIT.UNFIXABLE,
          false,
          true,
          null,
          null,
          null,
          sourceViewDim,
          '2d',
          `${sourceViewDim}->2d`
        );
      }
      return writeViewDimResult(
        out,
        VIEW_FIT.COERCED,
        true,
        false,
        '2d',
        baseLayer,
        1,
        sourceViewDim,
        '2d',
        null
      );
    }

    if (entryDim === '2d-array') {
      if (avail < 1) {
        return writeViewDimResult(
          out,
          VIEW_FIT.UNFIXABLE,
          false,
          true,
          null,
          null,
          null,
          sourceViewDim,
          '2d-array',
          `${sourceViewDim}->2d-array`
        );
      }
      return writeViewDimResult(
        out,
        VIEW_FIT.COERCED,
        true,
        false,
        '2d-array',
        baseLayer,
        reqLayerCount > 0 ? want : null,
        sourceViewDim,
        '2d-array',
        null
      );
    }

    if (entryDim === 'cube') {
      // avail >= 6 and square already verified above.
      return writeViewDimResult(
        out,
        VIEW_FIT.COERCED,
        true,
        false,
        'cube',
        baseLayer,
        6,
        sourceViewDim,
        'cube',
        null
      );
    }

    if (entryDim === 'cube-array') {
      if (want < 6) {
        return writeViewDimResult(
          out,
          VIEW_FIT.UNFIXABLE,
          false,
          true,
          null,
          null,
          null,
          sourceViewDim,
          'cube-array',
          `${sourceViewDim}->cube-array`
        );
      }
      const cubeLayers = Math.floor(want / 6) * 6;
      return writeViewDimResult(
        out,
        VIEW_FIT.COERCED,
        true,
        false,
        'cube-array',
        baseLayer,
        cubeLayers,
        sourceViewDim,
        'cube-array',
        null
      );
    }

    return writeViewDimResult(
      out,
      VIEW_FIT.UNFIXABLE,
      false,
      true,
      null,
      null,
      null,
      sourceViewDim,
      entryDim,
      `${sourceViewDim}->${entryDim}`
    );
  }

  /**
   * Convenience wrapper accepting a GPUTexture/meta object, view descriptor, and layout entry
   * (either GPUBindGroupLayoutEntry `{ texture | storageTexture }` or WGSL binding `{ kind, viewDimension }`).
   */
  function isTextureViewCompatibleWithEntry(textureInfo, viewDesc, layoutEntry, out = null) {
    const texObj = textureInfo && textureInfo.texObj ? textureInfo.texObj : textureInfo;
    const texMeta = textureInfo && textureInfo.texMeta ? textureInfo.texMeta : null;

    let textureDimension = '2d';
    if (texObj && typeof texObj.dimension === 'string') {
      textureDimension = texObj.dimension;
    } else if (texMeta && texMeta.dimension !== undefined) {
      textureDimension = texMeta.dimension;
    } else if (texObj && texObj.desc && texObj.desc.dimension !== undefined) {
      textureDimension = texObj.desc.dimension;
    } else if (textureInfo && textureInfo.textureDimension !== undefined) {
      textureDimension = textureInfo.textureDimension;
    }

    const depthOrArrayLayers =
      (texMeta && typeof texMeta.depthOrArrayLayers === 'number' ? texMeta.depthOrArrayLayers : 0) ||
      (texObj && typeof texObj.depthOrArrayLayers === 'number' ? texObj.depthOrArrayLayers : 0) ||
      (texObj &&
      texObj.desc &&
      texObj.desc.size &&
      typeof texObj.desc.size.depthOrArrayLayers === 'number'
        ? texObj.desc.size.depthOrArrayLayers
        : 0) ||
      (textureInfo && typeof textureInfo.depthOrArrayLayers === 'number'
        ? textureInfo.depthOrArrayLayers
        : 1);

    const width =
      (texMeta && typeof texMeta.width === 'number' ? texMeta.width : null) ||
      (texObj && typeof texObj.width === 'number' ? texObj.width : null) ||
      (texObj && texObj.desc && texObj.desc.size && typeof texObj.desc.size.width === 'number'
        ? texObj.desc.size.width
        : null);

    const height =
      (texMeta && typeof texMeta.height === 'number' ? texMeta.height : null) ||
      (texObj && typeof texObj.height === 'number' ? texObj.height : null) ||
      (texObj && texObj.desc && texObj.desc.size && typeof texObj.desc.size.height === 'number'
        ? texObj.desc.size.height
        : null);

    let entryViewDimension = '2d';
    let isStorageTexture = false;
    let multisampled = false;
    if (layoutEntry) {
      if (layoutEntry.storageTexture) {
        entryViewDimension = layoutEntry.storageTexture.viewDimension || '2d';
        isStorageTexture = true;
      } else if (layoutEntry.texture) {
        entryViewDimension = layoutEntry.texture.viewDimension || '2d';
        multisampled = Boolean(layoutEntry.texture.multisampled);
      } else {
        entryViewDimension = layoutEntry.viewDimension || '2d';
        isStorageTexture = layoutEntry.kind === 'storage-texture';
        multisampled = Boolean(layoutEntry.multisampled);
      }
    }

    const p = _scratchViewParams;
    p.textureDimension = textureDimension;
    p.depthOrArrayLayers = depthOrArrayLayers;
    p.width = width;
    p.height = height;
    p.viewDimension = viewDesc && viewDesc.dimension !== undefined ? viewDesc.dimension : null;
    p.baseArrayLayer =
      viewDesc && typeof viewDesc.baseArrayLayer === 'number' ? viewDesc.baseArrayLayer : 0;
    p.arrayLayerCount =
      viewDesc && typeof viewDesc.arrayLayerCount === 'number' ? viewDesc.arrayLayerCount : 0;
    p.entryViewDimension = entryViewDimension;
    p.isStorageTexture = isStorageTexture;
    p.multisampled = multisampled;
    return evaluateViewDimensionCompatibility(p, out);
  }

  function createViewDimGuardTracker(maxKinds = MAX_VIEW_DIM_UNFIXABLE_KINDS) {
    const cap =
      typeof maxKinds === 'number' && Number.isFinite(maxKinds) && maxKinds >= 0
        ? Math.floor(maxKinds)
        : MAX_VIEW_DIM_UNFIXABLE_KINDS;
    return {
      viewDimDummySubstitutions: 0,
      viewDimCoercions: 0,
      viewDimUnfixableKinds: new Map(),
      maxKinds: cap,
    };
  }

  function recordViewDimUnfixable(target, mismatchKind, maxKinds = MAX_VIEW_DIM_UNFIXABLE_KINDS) {
    if (!target || typeof target !== 'object') return false;
    target.viewDimDummySubstitutions =
      (typeof target.viewDimDummySubstitutions === 'number' ? target.viewDimDummySubstitutions : 0) +
      1;
    if (typeof mismatchKind !== 'string' || mismatchKind.length === 0) return false;
    const cap =
      typeof maxKinds === 'number' && Number.isFinite(maxKinds) && maxKinds >= 0
        ? Math.floor(maxKinds)
        : typeof target.maxKinds === 'number' && target.maxKinds >= 0
          ? Math.floor(target.maxKinds)
          : MAX_VIEW_DIM_UNFIXABLE_KINDS;
    if (cap <= 0) return false;

    let kinds = target.viewDimUnfixableKinds;
    if (!kinds) {
      kinds = new Map();
      target.viewDimUnfixableKinds = kinds;
    }
    if (kinds instanceof Map) {
      const prev = kinds.get(mismatchKind);
      if (prev !== undefined) {
        kinds.set(mismatchKind, prev + 1);
        return true;
      }
      if (kinds.size >= cap) return false;
      kinds.set(mismatchKind, 1);
      return true;
    }
    if (typeof kinds === 'object') {
      if (Object.prototype.hasOwnProperty.call(kinds, mismatchKind)) {
        kinds[mismatchKind] = (kinds[mismatchKind] || 0) + 1;
        return true;
      }
      let existingCount = 0;
      for (const k in kinds) {
        if (Object.prototype.hasOwnProperty.call(kinds, k)) {
          existingCount += 1;
          if (existingCount >= cap) return false;
        }
      }
      kinds[mismatchKind] = 1;
      return true;
    }
    return false;
  }

  function snapshotViewDimUnfixableKinds(kinds) {
    const out = {};
    if (!kinds) return out;
    if (kinds instanceof Map) {
      kinds.forEach((count, key) => {
        out[key] = count;
      });
      return out;
    }
    if (typeof kinds === 'object') {
      for (const k in kinds) {
        if (Object.prototype.hasOwnProperty.call(kinds, k)) {
          out[k] = kinds[k];
        }
      }
    }
    return out;
  }

  // ---- Per-stage binding-limit guard (#2331 parity) ----

  function pickPositiveLimit(src, primaryKey, aliasKey, fallback) {
    if (src && typeof src === 'object') {
      const v1 = src[primaryKey];
      if (typeof v1 === 'number' && Number.isFinite(v1) && v1 >= 0) {
        return Math.floor(v1);
      }
      if (aliasKey) {
        const v2 = src[aliasKey];
        if (typeof v2 === 'number' && Number.isFinite(v2) && v2 >= 0) {
          return Math.floor(v2);
        }
      }
    }
    return fallback;
  }

  function resolveStageBindingLimits(deviceOrLimits, out = null) {
    const src =
      deviceOrLimits && typeof deviceOrLimits === 'object' && deviceOrLimits.limits
        ? deviceOrLimits.limits
        : deviceOrLimits;
    const target = out || {
      sampledTextures: 0,
      storageBuffers: 0,
      storageTextures: 0,
      uniformBuffers: 0,
      samplers: 0,
    };
    target.sampledTextures = pickPositiveLimit(
      src,
      'maxSampledTexturesPerShaderStage',
      'sampledTextures',
      DEFAULT_STAGE_BINDING_LIMITS.sampledTextures
    );
    target.storageBuffers = pickPositiveLimit(
      src,
      'maxStorageBuffersPerShaderStage',
      'storageBuffers',
      DEFAULT_STAGE_BINDING_LIMITS.storageBuffers
    );
    target.storageTextures = pickPositiveLimit(
      src,
      'maxStorageTexturesPerShaderStage',
      'storageTextures',
      DEFAULT_STAGE_BINDING_LIMITS.storageTextures
    );
    target.uniformBuffers = pickPositiveLimit(
      src,
      'maxUniformBuffersPerShaderStage',
      'uniformBuffers',
      DEFAULT_STAGE_BINDING_LIMITS.uniformBuffers
    );
    target.samplers = pickPositiveLimit(
      src,
      'maxSamplersPerShaderStage',
      'samplers',
      DEFAULT_STAGE_BINDING_LIMITS.samplers
    );
    return target;
  }

  // Internal index mapping matching _scratchStageCounts / CATEGORY_KEYS:
  // 0: uniformBuffers, 1: storageBuffers, 2: sampledTextures, 3: samplers, 4: storageTextures.
  function classifyBindingCategoryIndex(entry) {
    if (!entry || typeof entry !== 'object') return -1;
    // Standard GPUBindGroupLayoutEntry shape
    if (entry.buffer) {
      const bt = entry.buffer.type;
      return !bt || bt === 'uniform' ? 0 : 1;
    }
    if (entry.sampler) return 3;
    if (entry.storageTexture) return 4;
    if (entry.texture || entry.externalTexture) return 2;

    // Parsed WGSL binding shape ({ kind: 'uniform'|'storage'|'read-only-storage'|'texture'|'storage-texture'|'sampler' })
    const kind = entry.kind;
    if (typeof kind === 'string') {
      if (kind === 'uniform') return 0;
      if (kind === 'storage' || kind === 'read-only-storage') return 1;
      if (kind === 'texture' || kind === 'external-texture') return 2;
      if (kind === 'sampler') return 3;
      if (kind === 'storage-texture') return 4;
      return -1;
    }
    // Numeric reflection/ABI layout entry shape (0 buffer, 1 sampler, 2 texture, 3 storage texture)
    if (typeof kind === 'number') {
      if (kind === 0) return !entry.subtype && !entry.bufferType ? 0 : 1;
      if (kind === 1) return 3;
      if (kind === 2) return 2;
      if (kind === 3) return 4;
    }
    return -1;
  }

  function classifyBindingCategory(entry) {
    const idx = classifyBindingCategoryIndex(entry);
    return idx >= 0 ? CATEGORY_KEYS[idx] : null;
  }

  function accumulateEntryIntoStageCounts(entry, defaultVisibility) {
    const catIdx = classifyBindingCategoryIndex(entry);
    if (catIdx < 0) return;
    const vis =
      typeof entry.visibility === 'number' && Number.isFinite(entry.visibility)
        ? entry.visibility | 0
        : defaultVisibility;
    if (vis === 0) return;
    // Count 1 per layout entry (matches Native Dawn layout_model.h; bindless binding_array
    // entries with bindingArraySize > 1 occupy a single layout slot, not N per-stage slots).
    if ((vis & SHADER_STAGE.VERTEX) !== 0) {
      _scratchStageCounts[catIdx] += 1;
    }
    if ((vis & SHADER_STAGE.FRAGMENT) !== 0) {
      _scratchStageCounts[5 + catIdx] += 1;
    }
    if ((vis & SHADER_STAGE.COMPUTE) !== 0) {
      _scratchStageCounts[10 + catIdx] += 1;
    }
  }

  function accumulateEntryList(entries, defaultVisibility) {
    if (!Array.isArray(entries)) return;
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      if (!e) continue;
      if (Array.isArray(e)) {
        accumulateEntryList(e, defaultVisibility);
      } else if (Array.isArray(e.entries)) {
        accumulateEntryList(e.entries, defaultVisibility);
      } else {
        accumulateEntryIntoStageCounts(e, defaultVisibility);
      }
    }
  }

  /**
   * Check per-stage binding counts across a single entry list, a GPUBindGroupLayoutDescriptor,
   * or an array of groups/descriptors against `device.limits` (with WebGPU spec baseline defaults).
   *
   * Mirrors Native Dawn PR #2331 (`stage_limit_excess` / `reflected_limit_excess`).
   * Zero-alloc on hot paths when `out` is supplied.
   */
  function checkPerStageBindingLimits(entriesOrGroups, deviceOrLimits, options = null, out = null) {
    const result = out || {
      ok: true,
      stage: null,
      category: null,
      count: 0,
      limit: 0,
      reason: null,
    };
    result.ok = true;
    result.stage = null;
    result.category = null;
    result.count = 0;
    result.limit = 0;
    result.reason = null;

    if (!entriesOrGroups) return result;

    const defaultVisibility =
      options && typeof options.defaultVisibility === 'number'
        ? options.defaultVisibility | 0
        : SHADER_STAGE.ALL;

    _scratchStageCounts.fill(0);
    if (Array.isArray(entriesOrGroups)) {
      accumulateEntryList(entriesOrGroups, defaultVisibility);
    } else if (Array.isArray(entriesOrGroups.entries)) {
      accumulateEntryList(entriesOrGroups.entries, defaultVisibility);
    } else {
      return result;
    }

    const lim = resolveStageBindingLimits(deviceOrLimits, _scratchResolvedLimits);
    _scratchStageCaps[0] = lim.uniformBuffers;
    _scratchStageCaps[1] = lim.storageBuffers;
    _scratchStageCaps[2] = lim.sampledTextures;
    _scratchStageCaps[3] = lim.samplers;
    _scratchStageCaps[4] = lim.storageTextures;

    for (let s = 0; s < 3; s += 1) {
      const base = s * 5;
      for (let c = 0; c < 5; c += 1) {
        const count = _scratchStageCounts[base + c];
        const cap = _scratchStageCaps[c];
        if (count > cap) {
          result.ok = false;
          result.stage = STAGE_NAMES[s];
          result.category = CATEGORY_KEYS[c];
          result.count = count;
          result.limit = cap;
          result.reason = `${CATEGORY_LABELS[c]} ${count} > ${cap} (${STAGE_NAMES[s]})`;
          return result;
        }
      }
    }
    return result;
  }

  const exportedApi = Object.freeze({
    MAX_VIEW_DIM_UNFIXABLE_KINDS,
    VIEW_FIT,
    SHADER_STAGE,
    STAGE_BITS,
    DEFAULT_STAGE_BINDING_LIMITS,
    normalizeTextureDimension,
    normalizeViewDimension,
    resolveEffectiveSourceViewDim,
    evaluateViewDimensionCompatibility,
    isTextureViewCompatibleWithEntry,
    createViewDimGuardTracker,
    recordViewDimUnfixable,
    snapshotViewDimUnfixableKinds,
    resolveStageBindingLimits,
    classifyBindingCategory,
    checkPerStageBindingLimits,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6BindGroupLayoutGuards = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6BindGroupLayoutGuards = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
