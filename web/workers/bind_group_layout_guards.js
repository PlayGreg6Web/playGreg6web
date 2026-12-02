// Bind-group safety guards ported from Native Dawn executor (#2401 view-dimension dummy
// fallback & #2331 per-stage binding-limit guard) for the Browser WebGPU worker.
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6BindGroupLayoutGuards) and
// Node CommonJS (module.exports) compatible, with zero leaked top-level lexical bindings
// and zero-alloc hot paths.

(function (globalScope) {
  'use strict';

  const MAX_VIEW_DIM_UNFIXABLE_KINDS = 64;
  const MAX_STAGE_LIMIT_OVERFLOW_KINDS = 64;
  const DEFAULT_MAX_DUMMY_VIEWS = 64;

  const GPU_TEX_USAGE_TEXTURE_BINDING = 0x04;
  const GPU_TEX_USAGE_STORAGE_BINDING = 0x08;
  const GPU_TEX_USAGE_RENDER_ATTACHMENT = 0x10;

  // Static sample-type & format lookup sets (zero-alloc on hot paths).
  const DEPTH_ONLY_FORMATS = new Set([
    'depth16unorm',
    'depth24plus',
    'depth24plus-stencil8',
    'depth32float',
    'depth32float-stencil8',
  ]);
  const FLOAT32_TEXTURE_FORMATS = new Set(['r32float', 'rg32float', 'rgba32float']);
  const NORM16_TEXTURE_FORMATS = new Set([
    'r16unorm',
    'rg16unorm',
    'rgba16unorm',
    'r16snorm',
    'rg16snorm',
    'rgba16snorm',
  ]);
  const NON_MULTISAMPLEABLE_DUMMY_FORMATS = new Set([
    'r32float',
    'rg32float',
    'rgba32float',
    'r32uint',
    'rg32uint',
    'rgba32uint',
    'r32sint',
    'rg32sint',
    'rgba32sint',
  ]);
  const SAMPLE_TYPE_DUMMY_FORMAT = Object.freeze({
    float: 'rgba8unorm',
    'unfilterable-float': 'r32float',
    depth: 'depth32float',
    sint: 'rgba8sint',
    uint: 'rgba8uint',
  });
  const SAMPLE_TYPE_MS_DUMMY_FORMAT = Object.freeze({
    float: 'rgba8unorm',
    'unfilterable-float': 'rgba8unorm',
    depth: 'depth32float',
    sint: 'rgba8sint',
    uint: 'rgba8uint',
  });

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
      if ((reqViewDim && reqViewDim !== '3d') || baseLayer > 0 || reqLayerCount > 1) {
        return writeViewDimResult(
          out,
          VIEW_FIT.COERCED,
          true,
          false,
          '3d',
          baseLayer > 0 ? 0 : null,
          reqLayerCount > 1 ? 1 : null,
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
          // A 2D texture with >6 layers (e.g., 12-layer cubemap atlas/array) requesting a 'cube'
          // view with omitted arrayLayerCount (0) is valid when clamped to arrayLayerCount=6.
          if (reqLayerCount === 0 && avail >= 6) {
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
      } else if (entryDim === '2d' && reqLayerCount > 1) {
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

  // ---- Sample-type compatibility & dummy texture view cache (#2401 parity) ----

  function deviceHasFeatureFast(deviceOrFeatures, featureName) {
    if (!deviceOrFeatures || !featureName) return false;
    const feats =
      deviceOrFeatures.features && typeof deviceOrFeatures.features.has === 'function'
        ? deviceOrFeatures.features
        : typeof deviceOrFeatures.has === 'function'
          ? deviceOrFeatures
          : null;
    if (feats) return Boolean(feats.has(featureName));
    if (Array.isArray(deviceOrFeatures.features)) {
      return deviceOrFeatures.features.indexOf(featureName) !== -1;
    }
    return false;
  }

  function normalizeSampleType(sampleType) {
    if (
      sampleType === 'float' ||
      sampleType === 'unfilterable-float' ||
      sampleType === 'depth' ||
      sampleType === 'sint' ||
      sampleType === 'uint'
    ) {
      return sampleType;
    }
    if (typeof sampleType === 'number' && Number.isInteger(sampleType)) {
      if (sampleType === 0) return 'float';
      if (sampleType === 1) return 'unfilterable-float';
      if (sampleType === 2) return 'depth';
      if (sampleType === 3) return 'sint';
      if (sampleType === 4) return 'uint';
    }
    return null;
  }

  function resolveTextureSampleType(format, deviceOrFeatures = null, aspect = null) {
    if (typeof format !== 'string' || format.length === 0 || format === 'undefined') {
      return 'float';
    }
    if (aspect === 'stencil-only') {
      return 'uint';
    }
    if (aspect === 'depth-only') {
      if (format === 'depth24plus-stencil8' || format === 'depth32float-stencil8') {
        return 'depth';
      }
    }
    if (format === 'stencil8') return 'uint';
    if (DEPTH_ONLY_FORMATS.has(format)) return 'depth';
    if (FLOAT32_TEXTURE_FORMATS.has(format)) {
      return deviceHasFeatureFast(deviceOrFeatures, 'float32-filterable')
        ? 'float'
        : 'unfilterable-float';
    }
    if (NORM16_TEXTURE_FORMATS.has(format)) {
      return 'unfilterable-float';
    }
    if (format.endsWith('uint')) return 'uint';
    if (format.endsWith('sint')) return 'sint';
    return 'float';
  }

  function isSampleTypeCompatible(format, expectedSampleType, deviceOrFeatures = null, aspect = null) {
    if (typeof format !== 'string' || format.length === 0 || format === 'undefined') {
      return true;
    }
    const expected = normalizeSampleType(expectedSampleType) || 'float';
    const actual = resolveTextureSampleType(format, deviceOrFeatures, aspect);
    if (expected === 'unfilterable-float') {
      return actual === 'float' || actual === 'unfilterable-float' || actual === 'depth';
    }
    return actual === expected;
  }

  function extractTextureFormat(textureInfo, viewDesc) {
    if (viewDesc && typeof viewDesc.format === 'string' && viewDesc.format.length > 0) {
      return viewDesc.format;
    }
    const texObj = textureInfo && textureInfo.texObj ? textureInfo.texObj : textureInfo;
    const texMeta = textureInfo && textureInfo.texMeta ? textureInfo.texMeta : null;
    if (texObj && typeof texObj.format === 'string' && texObj.format.length > 0) {
      return texObj.format;
    }
    if (texMeta && typeof texMeta.format === 'string' && texMeta.format.length > 0) {
      return texMeta.format;
    }
    if (texObj && texObj.desc && typeof texObj.desc.format === 'string' && texObj.desc.format.length > 0) {
      return texObj.desc.format;
    }
    if (textureInfo && typeof textureInfo.textureFormat === 'string' && textureInfo.textureFormat.length > 0) {
      return textureInfo.textureFormat;
    }
    if (textureInfo && typeof textureInfo.format === 'string' && textureInfo.format.length > 0) {
      return textureInfo.format;
    }
    return null;
  }

  function extractEntrySampleType(layoutEntry) {
    if (!layoutEntry || typeof layoutEntry !== 'object') return null;
    if (layoutEntry.storageTexture || layoutEntry.kind === 'storage-texture') return null;
    if (layoutEntry.texture) {
      return normalizeSampleType(layoutEntry.texture.sampleType) || 'float';
    }
    if (layoutEntry.sampleType !== undefined) {
      return normalizeSampleType(layoutEntry.sampleType);
    }
    return null;
  }

  function extractEntryStorageFormat(layoutEntry) {
    if (!layoutEntry || typeof layoutEntry !== 'object') return null;
    if (layoutEntry.storageTexture && typeof layoutEntry.storageTexture.format === 'string') {
      return layoutEntry.storageTexture.format;
    }
    if (layoutEntry.kind === 'storage-texture' && typeof layoutEntry.storageFormat === 'string') {
      return layoutEntry.storageFormat;
    }
    return null;
  }

  /**
   * Convenience wrapper accepting a GPUTexture/meta object, view descriptor, and layout entry
   * (either GPUBindGroupLayoutEntry `{ texture | storageTexture }` or WGSL binding `{ kind, viewDimension }`).
   * Also validates sampleType / storageFormat when format metadata is present.
   */
  function isTextureViewCompatibleWithEntry(
    textureInfo,
    viewDesc,
    layoutEntry,
    out = null,
    deviceOrFeatures = null
  ) {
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

    const texSampleCount =
      (texMeta && typeof texMeta.sampleCount === 'number' ? texMeta.sampleCount : 0) ||
      (texObj && typeof texObj.sampleCount === 'number' ? texObj.sampleCount : 0) ||
      (texObj && texObj.desc && typeof texObj.desc.sampleCount === 'number'
        ? texObj.desc.sampleCount
        : 0) ||
      (textureInfo && typeof textureInfo.sampleCount === 'number' ? textureInfo.sampleCount : 0);
    const texIsMultisampled =
      texSampleCount > 1 ||
      Boolean(
        (texMeta && texMeta.multisampled === true) ||
          (textureInfo && textureInfo.multisampled === true)
      );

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
    const res = evaluateViewDimensionCompatibility(p, out);

    // Check multisampled mismatch between texture and layout entry.
    res.sampleTypeCompatible = true;
    res.actualSampleType = null;
    res.expectedSampleType = null;
    res.sampleTypeMismatchKind = null;

    if (
      texSampleCount > 0 ||
      (textureInfo && typeof textureInfo.multisampled === 'boolean') ||
      (texMeta && typeof texMeta.multisampled === 'boolean')
    ) {
      if (isStorageTexture && texIsMultisampled) {
        res.fit = VIEW_FIT.UNFIXABLE;
        res.compatible = false;
        res.useDummy = true;
        res.coercedDimension = null;
        res.coercedBaseArrayLayer = null;
        res.coercedArrayLayerCount = null;
        if (!res.mismatchKind) {
          res.mismatchKind = 'ms->storage';
        }
        return res;
      }
      if (!isStorageTexture && texIsMultisampled !== multisampled) {
        res.fit = VIEW_FIT.UNFIXABLE;
        res.compatible = false;
        res.useDummy = true;
        res.coercedDimension = null;
        res.coercedBaseArrayLayer = null;
        res.coercedArrayLayerCount = null;
        if (!res.mismatchKind) {
          res.mismatchKind = texIsMultisampled ? 'ms->1x' : '1x->ms';
        }
        return res;
      }
    }

    const format = extractTextureFormat(textureInfo, viewDesc);
    if (format) {
      if (isStorageTexture) {
        const expectedStorageFmt = extractEntryStorageFormat(layoutEntry);
        if (expectedStorageFmt && format !== expectedStorageFmt) {
          res.sampleTypeCompatible = false;
          res.actualSampleType = format;
          res.expectedSampleType = expectedStorageFmt;
          res.sampleTypeMismatchKind = `storage:${format}->${expectedStorageFmt}`;
          res.fit = VIEW_FIT.UNFIXABLE;
          res.compatible = false;
          res.useDummy = true;
          res.coercedDimension = null;
          res.coercedBaseArrayLayer = null;
          res.coercedArrayLayerCount = null;
          if (!res.mismatchKind) {
            res.mismatchKind = res.sampleTypeMismatchKind;
          }
        }
      } else {
        const expectedSampleType = extractEntrySampleType(layoutEntry);
        if (expectedSampleType) {
          const aspect = viewDesc && typeof viewDesc.aspect === 'string' ? viewDesc.aspect : null;
          const actualSampleType = resolveTextureSampleType(format, deviceOrFeatures, aspect);
          res.actualSampleType = actualSampleType;
          res.expectedSampleType = expectedSampleType;
          const ok =
            expectedSampleType === 'unfilterable-float'
              ? actualSampleType === 'float' ||
                actualSampleType === 'unfilterable-float' ||
                actualSampleType === 'depth'
              : actualSampleType === expectedSampleType;
          if (!ok) {
            res.sampleTypeCompatible = false;
            res.sampleTypeMismatchKind = `sample:${actualSampleType}->${expectedSampleType}`;
            res.fit = VIEW_FIT.UNFIXABLE;
            res.compatible = false;
            res.useDummy = true;
            res.coercedDimension = null;
            res.coercedBaseArrayLayer = null;
            res.coercedArrayLayerCount = null;
            if (!res.mismatchKind) {
              res.mismatchKind = res.sampleTypeMismatchKind;
            }
          }
        }
      }
    }

    return res;
  }

  /**
   * Unified zero-alloc texture binding compatibility evaluator checking BOTH viewDimension
   * (`1d`/`2d`/`2d-array`/`3d`/`cube`/`cube-array`) and sampleType (`float`/`unfilterable-float`/
   * `uint`/`sint`/`depth`) / storage format / multisampling.
   */
  function evaluateTextureBindingCompatibility(
    textureInfo,
    viewDesc,
    layoutEntry,
    deviceOrFeatures = null,
    out = null
  ) {
    return isTextureViewCompatibleWithEntry(textureInfo, viewDesc, layoutEntry, out, deviceOrFeatures);
  }

  const DUMMY_VIEW_DIM_CODE = Object.freeze({
    '1d': 1,
    '2d': 2,
    '2d-array': 3,
    cube: 4,
    'cube-array': 5,
    '3d': 6,
  });
  const DUMMY_SAMPLE_TYPE_CODE = Object.freeze({
    float: 1,
    'unfilterable-float': 2,
    depth: 3,
    sint: 4,
    uint: 5,
    storage: 6,
  });
  const _dummyStorageFormatIds = new Map();
  let _nextDummyStorageFormatId = 1;

  function getDummyStorageFormatId(format) {
    let id = _dummyStorageFormatIds.get(format);
    if (id !== undefined) return id;
    if (_nextDummyStorageFormatId <= 255) {
      id = _nextDummyStorageFormatId;
      _nextDummyStorageFormatId += 1;
      _dummyStorageFormatIds.set(format, id);
      return id;
    }
    return -1;
  }

  function packDummyViewCacheKey(effViewDim, effSampleType, effFormat, isMs, isStorage) {
    const dimCode = DUMMY_VIEW_DIM_CODE[effViewDim] || 0;
    const stCode = DUMMY_SAMPLE_TYPE_CODE[effSampleType] || 0;
    if (!isStorage) {
      return dimCode | (stCode << 3) | (isMs ? 64 : 0);
    }
    const fmtId = getDummyStorageFormatId(effFormat);
    if (fmtId > 0) {
      return dimCode | (stCode << 3) | 128 | (fmtId << 8);
    }
    return `${effViewDim}|${effSampleType}|${effFormat}|0|1`;
  }

  function destroyTextureSafe(tex) {
    if (tex && typeof tex.destroy === 'function') {
      try {
        tex.destroy();
      } catch (_err) {
        // Ignore cleanup errors on already-lost/destroyed devices.
      }
    }
  }

  /**
   * Bounded LRU cache of dimension- and sampleType-matched dummy GPUTextureViews
   * (`1d`/`2d`/`2d-array`/`3d`/`cube`/`cube-array` x `float`/`unfilterable-float`/`uint`/`sint`/`depth`
   * + multisampled & storage textures) with zero-alloc hot hits and clean invalidation on
   * `device.lost`, `setDevice`, `clear`, and `destroy`.
   */
  class DummyTextureViewCache {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      const maxEntries =
        typeof opts.maxEntries === 'number' &&
        Number.isInteger(opts.maxEntries) &&
        opts.maxEntries >= 1
          ? opts.maxEntries
          : DEFAULT_MAX_DUMMY_VIEWS;
      this._maxEntries = maxEntries;
      this._device = opts.device || null;
      this._onTextureDestroyed =
        typeof opts.onTextureDestroyed === 'function' ? opts.onTextureDestroyed : null;
      this._entries = new Map();
      this._viewToTexture = new WeakMap();
      this._mruKey = null;
      this._destroyed = false;
      this._stats = {
        hits: 0,
        misses: 0,
        creates: 0,
        evictions: 0,
        invalidations: 0,
        errors: 0,
      };
      this._attachDeviceLost(this._device);
    }

    get size() {
      return this._entries.size;
    }

    get maxEntries() {
      return this._maxEntries;
    }

    _attachDeviceLost(device) {
      if (!device || !device.lost || typeof device.lost.then !== 'function') {
        return;
      }
      device.lost.then(
        () => {
          if (this._device === device) {
            this.onDeviceLost();
          }
        },
        () => {
          if (this._device === device) {
            this.onDeviceLost();
          }
        }
      );
    }

    setDevice(device) {
      const next = device || null;
      if (next === this._device) return false;
      this.clear();
      this._device = next;
      this._destroyed = false;
      this._attachDeviceLost(next);
      return true;
    }

    getOrCreateView(
      viewDimension = '2d',
      sampleType = 'float',
      multisampled = false,
      isStorageTexture = false,
      storageFormat = null
    ) {
      if (this._destroyed || !this._device || typeof this._device.createTexture !== 'function') {
        return null;
      }
      const isStorage = Boolean(isStorageTexture);
      const isMs = !isStorage && Boolean(multisampled);
      let effViewDim = normalizeViewDimension(viewDimension) || '2d';
      if (isStorage && (effViewDim === 'cube' || effViewDim === 'cube-array')) {
        effViewDim = '2d-array';
      }
      if (isMs) {
        effViewDim = '2d';
      }
      const effSampleType = isStorage ? 'storage' : normalizeSampleType(sampleType) || 'float';
      let effFormat;
      if (isStorage) {
        effFormat = typeof storageFormat === 'string' && storageFormat.length > 0 ? storageFormat : 'rgba8unorm';
      } else if (isMs) {
        effFormat = SAMPLE_TYPE_MS_DUMMY_FORMAT[effSampleType] || 'rgba8unorm';
        if (NON_MULTISAMPLEABLE_DUMMY_FORMATS.has(effFormat)) {
          effFormat = 'rgba8unorm';
        }
      } else {
        effFormat = SAMPLE_TYPE_DUMMY_FORMAT[effSampleType] || 'rgba8unorm';
      }

      const key = packDummyViewCacheKey(effViewDim, effSampleType, effFormat, isMs, isStorage);
      const existing = this._entries.get(key);
      if (existing !== undefined) {
        if (
          (existing.texture && existing.texture.destroyed === true) ||
          (existing.view && existing.view.destroyed === true)
        ) {
          this._entries.delete(key);
          if (this._mruKey === key) this._mruKey = null;
          this._stats.invalidations += 1;
        } else {
          if (this._mruKey !== key && this._entries.size > 1) {
            this._entries.delete(key);
            this._entries.set(key, existing);
          }
          this._mruKey = key;
          this._stats.hits += 1;
          return existing.view;
        }
      }

      this._stats.misses += 1;
      const requestedDim = effViewDim === '1d' ? '1d' : effViewDim === '3d' ? '3d' : '2d';
      const layers = effViewDim === 'cube' || effViewDim === 'cube-array' ? 6 : 1;
      const sampleCount = isMs && requestedDim === '2d' && layers === 1 ? 4 : 1;
      const usage = isStorage
        ? GPU_TEX_USAGE_STORAGE_BINDING
        : sampleCount > 1
          ? GPU_TEX_USAGE_TEXTURE_BINDING | GPU_TEX_USAGE_RENDER_ATTACHMENT
          : GPU_TEX_USAGE_TEXTURE_BINDING;

      try {
        const texture = this._device.createTexture({
          label: `dummy_view:${effViewDim}:${effFormat}`,
          size: { width: 1, height: 1, depthOrArrayLayers: layers },
          mipLevelCount: 1,
          sampleCount,
          dimension: requestedDim,
          format: effFormat,
          usage,
        });
        if (!texture || typeof texture.createView !== 'function') {
          this._stats.errors += 1;
          return null;
        }
        const actualDim = typeof texture.dimension === 'string' ? texture.dimension : requestedDim;
        const createViewDim =
          effViewDim === '1d' && actualDim === '2d'
            ? '2d'
            : actualDim === '1d' && effViewDim !== '1d'
              ? '1d'
              : effViewDim;
        const view = texture.createView({ dimension: createViewDim });
        if (!view) {
          destroyTextureSafe(texture);
          this._stats.errors += 1;
          return null;
        }
        while (this._entries.size >= this._maxEntries) {
          const oldestKey = this._entries.keys().next().value;
          if (oldestKey === undefined) break;
          const oldest = this._entries.get(oldestKey);
          this._entries.delete(oldestKey);
          if (this._mruKey === oldestKey) this._mruKey = null;
          if (oldest && oldest.texture) {
            if (this._onTextureDestroyed !== null) {
              try {
                this._onTextureDestroyed(oldest.texture, oldest.view);
              } catch (_cbErr) {
                // Never let diagnostic/invalidation hooks break dummy creation.
              }
            }
            destroyTextureSafe(oldest.texture);
          }
          this._stats.evictions += 1;
        }
        this._entries.set(key, { texture, view });
        if (view && typeof view === 'object') {
          this._viewToTexture.set(view, texture);
        }
        this._mruKey = key;
        this._stats.creates += 1;
        return view;
      } catch (_err) {
        this._stats.errors += 1;
        return null;
      }
    }

    getOrCreateViewForEntry(layoutEntry) {
      if (!layoutEntry || typeof layoutEntry !== 'object') {
        return this.getOrCreateView('2d', 'float', false, false, null);
      }
      if (layoutEntry.storageTexture) {
        return this.getOrCreateView(
          layoutEntry.storageTexture.viewDimension || '2d',
          'storage',
          false,
          true,
          layoutEntry.storageTexture.format || 'rgba8unorm'
        );
      }
      if (layoutEntry.texture) {
        return this.getOrCreateView(
          layoutEntry.texture.viewDimension || '2d',
          layoutEntry.texture.sampleType || 'float',
          Boolean(layoutEntry.texture.multisampled),
          false,
          null
        );
      }
      const isStorage = layoutEntry.kind === 'storage-texture';
      return this.getOrCreateView(
        layoutEntry.viewDimension || '2d',
        layoutEntry.sampleType || 'float',
        Boolean(layoutEntry.multisampled),
        isStorage,
        layoutEntry.storageFormat || null
      );
    }

    getTextureForView(view) {
      if (!view || typeof view !== 'object') return null;
      const mapped = this._viewToTexture.get(view);
      if (mapped !== undefined) return mapped;
      for (const entry of this._entries.values()) {
        if (entry.view === view) return entry.texture;
      }
      return null;
    }

    clear() {
      if (this._entries.size > 0) {
        for (const entry of this._entries.values()) {
          if (entry && entry.texture) {
            if (this._onTextureDestroyed !== null) {
              try {
                this._onTextureDestroyed(entry.texture, entry.view);
              } catch (_cbErr) {
                // Ignore callback errors during teardown.
              }
            }
            destroyTextureSafe(entry.texture);
          }
        }
        this._entries.clear();
        this._stats.invalidations += 1;
      }
      this._viewToTexture = new WeakMap();
      this._mruKey = null;
    }

    onDeviceLost() {
      this.clear();
    }

    destroy() {
      this._destroyed = true;
      this.clear();
      this._device = null;
    }

    getStats() {
      return {
        hits: this._stats.hits,
        misses: this._stats.misses,
        creates: this._stats.creates,
        evictions: this._stats.evictions,
        invalidations: this._stats.invalidations,
        errors: this._stats.errors,
        size: this._entries.size,
        maxEntries: this._maxEntries,
      };
    }

    resetStats() {
      this._stats.hits = 0;
      this._stats.misses = 0;
      this._stats.creates = 0;
      this._stats.evictions = 0;
      this._stats.invalidations = 0;
      this._stats.errors = 0;
    }
  }

  function createDummyTextureViewCache(options) {
    return new DummyTextureViewCache(options);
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

  function parseStageVisibilityBit(stage) {
    if (typeof stage === 'number' && Number.isFinite(stage)) {
      return stage | 0;
    }
    if (typeof stage !== 'string' || stage.length === 0) {
      return 0;
    }
    if (stage === 'vertex' || stage === 'vs' || stage === 'VERTEX') return SHADER_STAGE.VERTEX;
    if (stage === 'fragment' || stage === 'fs' || stage === 'ps' || stage === 'FRAGMENT') {
      return SHADER_STAGE.FRAGMENT;
    }
    if (stage === 'compute' || stage === 'cs' || stage === 'COMPUTE') return SHADER_STAGE.COMPUTE;
    if (stage === 'all' || stage === 'ALL') return SHADER_STAGE.ALL;
    return 0;
  }

  function resolveEntryVisibility(entry, defaultVisibility) {
    const rawVis =
      entry.visibility !== undefined
        ? entry.visibility
        : entry.layoutEntry && entry.layoutEntry.visibility !== undefined
          ? entry.layoutEntry.visibility
          : entry.stage;
    if (typeof rawVis === 'number' && Number.isFinite(rawVis)) {
      return rawVis | 0;
    }
    if (typeof rawVis === 'string') {
      const bit = parseStageVisibilityBit(rawVis);
      return bit !== 0 ? bit : defaultVisibility;
    }
    if (Array.isArray(rawVis)) {
      let mask = 0;
      for (let i = 0; i < rawVis.length; i += 1) {
        mask |= parseStageVisibilityBit(rawVis[i]);
      }
      return mask !== 0 ? mask : defaultVisibility;
    }
    return defaultVisibility;
  }

  // Internal index mapping matching _scratchStageCounts / CATEGORY_KEYS:
  // 0: uniformBuffers, 1: storageBuffers, 2: sampledTextures, 3: samplers, 4: storageTextures.
  function classifyBindingCategoryIndex(entry) {
    if (!entry || typeof entry !== 'object') return -1;
    const target =
      entry.layoutEntry && typeof entry.layoutEntry === 'object' && !Array.isArray(entry.layoutEntry)
        ? entry.layoutEntry
        : entry;
    // Standard GPUBindGroupLayoutEntry shape (camelCase + snake_case sidecar reflection fields)
    if (target.buffer) {
      const bt = target.buffer.type;
      return !bt || bt === 'uniform' ? 0 : 1;
    }
    if (target.sampler) return 3;
    if (target.storageTexture || target.storage_texture) return 4;
    if (target.texture || target.externalTexture || target.external_texture) return 2;

    // Parsed WGSL & reflection sidecar binding shapes (hyphenated & snake_case, plus ro_pack/st_spill)
    const kind = target.kind !== undefined ? target.kind : entry.kind;
    if (typeof kind === 'string') {
      if (kind === 'uniform') return 0;
      if (
        kind === 'storage' ||
        kind === 'read-only-storage' ||
        kind === 'read_only_storage' ||
        kind === 'ro_pack' ||
        kind === 'st_spill'
      ) {
        return 1;
      }
      if (kind === 'texture' || kind === 'external-texture' || kind === 'external_texture') return 2;
      if (kind === 'sampler') return 3;
      if (kind === 'storage-texture' || kind === 'storage_texture') return 4;
      return -1;
    }
    // Numeric reflection/ABI layout entry shape (0 buffer, 1 sampler, 2 texture, 3 storage texture)
    if (typeof kind === 'number') {
      if (kind === 0) return !target.subtype && !target.bufferType ? 0 : 1;
      if (kind === 1) return 3;
      if (kind === 2) return 2;
      if (kind === 3) return 4;
    }
    // Raw sidecar ro_pack (@group(3) @binding(5) read-only-storage) and
    // st_spill (@group(3) @binding(6) storage) bindings carry `source` without `buffer`/`kind`.
    const src = entry.source || target.source;
    if (src && typeof src === 'object') {
      if (
        src.ro_pack === true ||
        src.kind === 'ro_pack' ||
        src.st_spill === true ||
        src.kind === 'st_spill'
      ) {
        return 1;
      }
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
    const vis = resolveEntryVisibility(entry, defaultVisibility);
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
      } else if (Array.isArray(e.bindGroupLayouts)) {
        accumulateEntryList(e.bindGroupLayouts, defaultVisibility);
      } else if (e.desc && typeof e.desc === 'object') {
        if (Array.isArray(e.desc.entries)) {
          accumulateEntryList(e.desc.entries, defaultVisibility);
        } else if (Array.isArray(e.desc.bindGroupLayouts)) {
          accumulateEntryList(e.desc.bindGroupLayouts, defaultVisibility);
        }
      } else {
        accumulateEntryIntoStageCounts(e, defaultVisibility);
      }
    }
  }

  /**
   * Check per-stage binding counts across a single entry list, a GPUBindGroupLayoutDescriptor,
   * a GPUPipelineLayoutDescriptor (`{ bindGroupLayouts }`), or an array of groups/descriptors
   * against `device.limits` (with WebGPU spec baseline defaults).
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
    } else if (Array.isArray(entriesOrGroups.bindGroupLayouts)) {
      accumulateEntryList(entriesOrGroups.bindGroupLayouts, defaultVisibility);
    } else if (entriesOrGroups.desc && typeof entriesOrGroups.desc === 'object') {
      if (Array.isArray(entriesOrGroups.desc.entries)) {
        accumulateEntryList(entriesOrGroups.desc.entries, defaultVisibility);
      } else if (Array.isArray(entriesOrGroups.desc.bindGroupLayouts)) {
        accumulateEntryList(entriesOrGroups.desc.bindGroupLayouts, defaultVisibility);
      } else {
        return result;
      }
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

  function createStageLimitGuardTracker(maxKinds = MAX_STAGE_LIMIT_OVERFLOW_KINDS) {
    const cap =
      typeof maxKinds === 'number' && Number.isFinite(maxKinds) && maxKinds >= 0
        ? Math.floor(maxKinds)
        : MAX_STAGE_LIMIT_OVERFLOW_KINDS;
    return {
      totalSkips: 0,
      byCategory: {
        uniformBuffers: 0,
        storageBuffers: 0,
        sampledTextures: 0,
        samplers: 0,
        storageTextures: 0,
      },
      byStage: {
        vertex: 0,
        fragment: 0,
        compute: 0,
      },
      overflowKinds: new Map(),
      maxKinds: cap,
    };
  }

  function recordStageLimitOverflow(target, limitCheck, maxKinds = MAX_STAGE_LIMIT_OVERFLOW_KINDS) {
    if (!target || typeof target !== 'object') return false;
    target.totalSkips = (typeof target.totalSkips === 'number' ? target.totalSkips : 0) + 1;
    const stage = limitCheck && typeof limitCheck.stage === 'string' ? limitCheck.stage : 'unknown';
    const category =
      limitCheck && typeof limitCheck.category === 'string' ? limitCheck.category : 'unknown';
    if (target.byCategory && Object.prototype.hasOwnProperty.call(target.byCategory, category)) {
      target.byCategory[category] += 1;
    }
    if (target.byStage && Object.prototype.hasOwnProperty.call(target.byStage, stage)) {
      target.byStage[stage] += 1;
    }
    const cap =
      typeof maxKinds === 'number' && Number.isFinite(maxKinds) && maxKinds >= 0
        ? Math.floor(maxKinds)
        : typeof target.maxKinds === 'number' && target.maxKinds >= 0
          ? Math.floor(target.maxKinds)
          : MAX_STAGE_LIMIT_OVERFLOW_KINDS;
    if (cap <= 0) return false;
    let kinds = target.overflowKinds;
    if (!kinds) {
      kinds = new Map();
      target.overflowKinds = kinds;
    }
    const kindKey = `${stage}:${category}`;
    if (kinds instanceof Map) {
      const prev = kinds.get(kindKey);
      if (prev !== undefined) {
        kinds.set(kindKey, prev + 1);
        return true;
      }
      if (kinds.size >= cap) return false;
      kinds.set(kindKey, 1);
      return true;
    }
    return false;
  }

  function snapshotStageLimitTracker(target) {
    if (!target || typeof target !== 'object') {
      return {
        totalSkips: 0,
        byCategory: {
          uniformBuffers: 0,
          storageBuffers: 0,
          sampledTextures: 0,
          samplers: 0,
          storageTextures: 0,
        },
        byStage: {
          vertex: 0,
          fragment: 0,
          compute: 0,
        },
        overflowKinds: {},
        maxKinds: MAX_STAGE_LIMIT_OVERFLOW_KINDS,
      };
    }
    return {
      totalSkips: typeof target.totalSkips === 'number' ? target.totalSkips : 0,
      byCategory: {
        uniformBuffers: (target.byCategory && target.byCategory.uniformBuffers) || 0,
        storageBuffers: (target.byCategory && target.byCategory.storageBuffers) || 0,
        sampledTextures: (target.byCategory && target.byCategory.sampledTextures) || 0,
        samplers: (target.byCategory && target.byCategory.samplers) || 0,
        storageTextures: (target.byCategory && target.byCategory.storageTextures) || 0,
      },
      byStage: {
        vertex: (target.byStage && target.byStage.vertex) || 0,
        fragment: (target.byStage && target.byStage.fragment) || 0,
        compute: (target.byStage && target.byStage.compute) || 0,
      },
      overflowKinds: snapshotViewDimUnfixableKinds(target.overflowKinds),
      maxKinds:
        typeof target.maxKinds === 'number' ? target.maxKinds : MAX_STAGE_LIMIT_OVERFLOW_KINDS,
    };
  }

  // ---- Buffer binding type & dynamic offset compatibility guards (zero-alloc) ----

  const GPU_BUF_USAGE_UNIFORM = 0x0040;
  const GPU_BUF_USAGE_STORAGE = 0x0080;
  const DEFAULT_MIN_UNIFORM_ALIGN = 256;
  const DEFAULT_MIN_STORAGE_ALIGN = 256;
  const DEFAULT_MAX_UNIFORM_BINDING_SIZE = 65536;
  const DEFAULT_MAX_STORAGE_BINDING_SIZE = 134217728;
  const MAX_SCRATCH_DYN_SLOTS = 32;
  const _scratchDynBindings = new Int32Array(MAX_SCRATCH_DYN_SLOTS);
  const _scratchDynTypes = new Uint8Array(MAX_SCRATCH_DYN_SLOTS); // 0 = uniform, 1 = storage

  function normalizeBufferBindingType(rawType) {
    if (rawType === 'uniform' || rawType === 'storage' || rawType === 'read-only-storage') {
      return rawType;
    }
    if (rawType === 'read_only_storage' || rawType === 'ro_pack') return 'read-only-storage';
    if (rawType === 'st_spill') return 'storage';
    if (typeof rawType === 'number' && Number.isInteger(rawType)) {
      if (rawType === 0) return 'uniform';
      if (rawType === 1) return 'storage';
      if (rawType === 2) return 'read-only-storage';
    }
    return null;
  }

  function extractLayoutBufferType(layoutEntry) {
    if (!layoutEntry || typeof layoutEntry !== 'object') return null;
    if (layoutEntry.buffer && typeof layoutEntry.buffer === 'object') {
      return normalizeBufferBindingType(layoutEntry.buffer.type) || 'uniform';
    }
    if (layoutEntry.kind !== undefined) {
      return normalizeBufferBindingType(layoutEntry.kind);
    }
    if (layoutEntry.type !== undefined) {
      return normalizeBufferBindingType(layoutEntry.type);
    }
    return null;
  }

  function extractLayoutBufferMinBindingSize(layoutEntry) {
    if (!layoutEntry || typeof layoutEntry !== 'object') return 0;
    const raw =
      layoutEntry.buffer && typeof layoutEntry.buffer.minBindingSize === 'number'
        ? layoutEntry.buffer.minBindingSize
        : typeof layoutEntry.minBindingSize === 'number'
          ? layoutEntry.minBindingSize
          : 0;
    return Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : 0;
  }

  function writeBufferCompatResult(out, compatible, useDummy, mismatchKind, bindingType, reason) {
    const target = out || {
      compatible: true,
      useDummy: false,
      mismatchKind: null,
      bindingType: null,
      reason: null,
    };
    target.compatible = compatible;
    target.useDummy = useDummy;
    target.mismatchKind = mismatchKind;
    target.bindingType = bindingType;
    target.reason = reason;
    return target;
  }

  /**
   * Pure WebGPU buffer binding compatibility evaluator checking buffer liveness,
   * GPUBufferUsage vs binding type (uniform / storage / read-only-storage), offset alignment,
   * range bounds, maxBindingSize, storage 4-byte size alignment, and layout minBindingSize.
   * Zero-alloc when `out` scratch object is supplied; zero false positives when optional metadata is omitted.
   */
  function evaluateBufferBindingCompatibility(bufferInfo, layoutEntry, deviceOrLimits = null, out = null) {
    const bindingType = extractLayoutBufferType(layoutEntry);
    if (!bindingType) {
      return writeBufferCompatResult(
        out,
        false,
        true,
        'not-buffer-layout',
        null,
        'layout entry is not a buffer binding'
      );
    }
    if (!bufferInfo || typeof bufferInfo !== 'object') {
      return writeBufferCompatResult(
        out,
        false,
        true,
        'missing-buffer',
        bindingType,
        'missing buffer binding resource'
      );
    }
    const bufObj = bufferInfo.buffer && typeof bufferInfo.buffer === 'object' ? bufferInfo.buffer : bufferInfo;
    if (bufferInfo.destroyed === true || bufObj.destroyed === true) {
      return writeBufferCompatResult(
        out,
        false,
        true,
        'destroyed-buffer',
        bindingType,
        'buffer is destroyed'
      );
    }

    const usage =
      typeof bufferInfo.usage === 'number'
        ? bufferInfo.usage
        : typeof bufferInfo.bufferUsage === 'number'
          ? bufferInfo.bufferUsage
          : typeof bufObj.usage === 'number'
            ? bufObj.usage
            : bufObj.desc && typeof bufObj.desc.usage === 'number'
              ? bufObj.desc.usage
              : null;
    const isUniform = bindingType === 'uniform';
    const requiredUsage = isUniform ? GPU_BUF_USAGE_UNIFORM : GPU_BUF_USAGE_STORAGE;
    if (usage !== null && (usage & requiredUsage) === 0) {
      return writeBufferCompatResult(
        out,
        false,
        true,
        'usage-mismatch',
        bindingType,
        isUniform
          ? 'buffer usage lacks UNIFORM flag'
          : 'buffer usage lacks STORAGE flag'
      );
    }

    const rawOffset = bufferInfo.offset !== undefined && bufferInfo.offset !== null ? bufferInfo.offset : 0;
    if (typeof rawOffset !== 'number' || !Number.isFinite(rawOffset) || rawOffset < 0 || rawOffset !== Math.floor(rawOffset)) {
      return writeBufferCompatResult(
        out,
        false,
        true,
        'invalid-offset',
        bindingType,
        'buffer offset must be a non-negative integer'
      );
    }

    const rawSize =
      bufferInfo.size !== undefined && bufferInfo.size !== null && bufferInfo.buffer !== undefined
        ? bufferInfo.size
        : bufferInfo.bindingSize !== undefined && bufferInfo.bindingSize !== null
          ? bufferInfo.bindingSize
          : null;
    if (rawSize !== null && (typeof rawSize !== 'number' || !Number.isFinite(rawSize) || rawSize < 0)) {
      return writeBufferCompatResult(
        out,
        false,
        true,
        'invalid-size',
        bindingType,
        'buffer binding size must be a non-negative finite number'
      );
    }

    const src =
      deviceOrLimits && typeof deviceOrLimits === 'object' && deviceOrLimits.limits
        ? deviceOrLimits.limits
        : deviceOrLimits;
    const minAlign = isUniform
      ? pickPositiveLimit(src, 'minUniformBufferOffsetAlignment', 'minUniformAlign', DEFAULT_MIN_UNIFORM_ALIGN)
      : pickPositiveLimit(src, 'minStorageBufferOffsetAlignment', 'minStorageAlign', DEFAULT_MIN_STORAGE_ALIGN);
    if (rawOffset > 0 && minAlign > 1 && rawOffset % minAlign !== 0) {
      return writeBufferCompatResult(
        out,
        false,
        true,
        'unaligned-offset',
        bindingType,
        'buffer offset not aligned to device minimum'
      );
    }

    const bufferSize =
      typeof bufferInfo.bufferSize === 'number' && Number.isFinite(bufferInfo.bufferSize) && bufferInfo.bufferSize >= 0
        ? bufferInfo.bufferSize
        : typeof bufObj.size === 'number' && Number.isFinite(bufObj.size) && bufObj.size >= 0
          ? bufObj.size
          : bufObj.desc && typeof bufObj.desc.size === 'number' && Number.isFinite(bufObj.desc.size) && bufObj.desc.size >= 0
            ? bufObj.desc.size
            : null;
    if (bufferSize !== null) {
      if (rawOffset >= bufferSize) {
        return writeBufferCompatResult(
          out,
          false,
          true,
          'oob-range',
          bindingType,
          'buffer offset exceeds buffer size'
        );
      }
      if (rawSize !== null && rawSize > 0 && rawOffset + rawSize > bufferSize) {
        return writeBufferCompatResult(
          out,
          false,
          true,
          'oob-range',
          bindingType,
          'buffer offset + size exceeds buffer size'
        );
      }
    }

    const effectiveBoundSize =
      rawSize !== null && rawSize > 0
        ? rawSize
        : bufferSize !== null
          ? bufferSize - rawOffset
          : null;
    const maxBindingSize = isUniform
      ? pickPositiveLimit(src, 'maxUniformBufferBindingSize', 'maxUniformBindingSize', DEFAULT_MAX_UNIFORM_BINDING_SIZE)
      : pickPositiveLimit(src, 'maxStorageBufferBindingSize', 'maxStorageBindingSize', DEFAULT_MAX_STORAGE_BINDING_SIZE);
    if (effectiveBoundSize !== null && effectiveBoundSize > maxBindingSize) {
      return writeBufferCompatResult(
        out,
        false,
        true,
        'exceeds-max-binding-size',
        bindingType,
        'bound buffer range exceeds device max binding size'
      );
    }
    if (!isUniform && effectiveBoundSize !== null) {
      if (effectiveBoundSize < 4) {
        return writeBufferCompatResult(
          out,
          false,
          true,
          'storage-size-too-small',
          bindingType,
          'storage buffer binding size must be >= 4 bytes'
        );
      }
      if (effectiveBoundSize % 4 !== 0) {
        return writeBufferCompatResult(
          out,
          false,
          true,
          'storage-size-unaligned',
          bindingType,
          'storage buffer binding size must be 4-byte aligned'
        );
      }
    }

    const minBindingSize = extractLayoutBufferMinBindingSize(layoutEntry);
    if (minBindingSize > 0 && effectiveBoundSize !== null && effectiveBoundSize < minBindingSize) {
      return writeBufferCompatResult(
        out,
        false,
        true,
        'below-min-binding-size',
        bindingType,
        'bound buffer range smaller than layout minBindingSize'
      );
    }

    return writeBufferCompatResult(out, true, false, null, bindingType, null);
  }

  function writeDynamicOffsetsResult(out, ok, mismatchKind, failingIndex, expectedCount, actualCount, reason) {
    const target = out || {
      ok: true,
      mismatchKind: null,
      failingIndex: -1,
      expectedCount: 0,
      actualCount: 0,
      reason: null,
    };
    target.ok = ok;
    target.mismatchKind = mismatchKind;
    target.failingIndex = failingIndex;
    target.expectedCount = expectedCount;
    target.actualCount = actualCount;
    target.reason = reason;
    return target;
  }

  /**
   * Pure WebGPU dynamic-offset validator accepting either `dynamicSlotMeta` entries
   * (`[{ type, baseOffset, bindingSize, bufferSize, isDummy }]`) or raw `GPUBindGroupLayoutEntry[]`.
   * Checks exact count, non-negative integer values, alignment (uniform/storage), dummy-slot zeroing,
   * and buffer bounds when `bufferSize` is known. Zero-alloc when `out` is supplied.
   */
  function evaluateDynamicOffsetsCompatibility(
    dynamicOffsets,
    dynamicSlotsOrLayoutEntries,
    deviceOrLimits = null,
    out = null
  ) {
    const offsets =
      dynamicOffsets !== null &&
      dynamicOffsets !== undefined &&
      (Array.isArray(dynamicOffsets) || ArrayBuffer.isView(dynamicOffsets))
        ? dynamicOffsets
        : null;
    const actualCount = offsets ? offsets.length : 0;

    if (!Array.isArray(dynamicSlotsOrLayoutEntries) || dynamicSlotsOrLayoutEntries.length === 0) {
      if (actualCount !== 0) {
        return writeDynamicOffsetsResult(
          out,
          false,
          'count-mismatch',
          0,
          0,
          actualCount,
          'unexpected dynamic offsets for layout with no dynamic buffers'
        );
      }
      return writeDynamicOffsetsResult(out, true, null, -1, 0, 0, null);
    }

    const src =
      deviceOrLimits && typeof deviceOrLimits === 'object' && deviceOrLimits.limits
        ? deviceOrLimits.limits
        : deviceOrLimits;
    const uniformAlign = pickPositiveLimit(
      src,
      'minUniformBufferOffsetAlignment',
      'minUniformAlign',
      DEFAULT_MIN_UNIFORM_ALIGN
    );
    const storageAlign = pickPositiveLimit(
      src,
      'minStorageBufferOffsetAlignment',
      'minStorageAlign',
      DEFAULT_MIN_STORAGE_ALIGN
    );

    // Detect whether input is GPUBindGroupLayoutEntry[] (has `.buffer` or `.texture` or `.sampler` or `.storageTexture`)
    // vs pre-ordered dynamicSlotMeta[] (`{ type, baseOffset, bindingSize, bufferSize, isDummy }`).
    let isLayoutEntries = false;
    for (let i = 0; i < dynamicSlotsOrLayoutEntries.length; i += 1) {
      const item = dynamicSlotsOrLayoutEntries[i];
      if (!item || typeof item !== 'object') continue;
      if (
        item.buffer !== undefined ||
        item.texture !== undefined ||
        item.sampler !== undefined ||
        item.storageTexture !== undefined
      ) {
        isLayoutEntries = true;
      }
      break;
    }

    if (isLayoutEntries) {
      // Extract dynamic buffer entries in ascending binding order (WebGPU spec), zero-alloc up to 32 slots.
      let dynCount = 0;
      let overflowSlots = null;
      for (let i = 0; i < dynamicSlotsOrLayoutEntries.length; i += 1) {
        const le = dynamicSlotsOrLayoutEntries[i];
        if (!le || !le.buffer || le.buffer.hasDynamicOffset !== true) continue;
        const bNum = typeof le.binding === 'number' ? le.binding | 0 : i;
        const isStorage = (le.buffer.type || 'uniform') !== 'uniform' ? 1 : 0;
        if (dynCount < MAX_SCRATCH_DYN_SLOTS && overflowSlots === null) {
          _scratchDynBindings[dynCount] = bNum;
          _scratchDynTypes[dynCount] = isStorage;
          dynCount += 1;
        } else {
          if (overflowSlots === null) {
            overflowSlots = new Array(dynCount);
            for (let k = 0; k < dynCount; k += 1) {
              overflowSlots[k] = { binding: _scratchDynBindings[k], isStorage: _scratchDynTypes[k] };
            }
          }
          overflowSlots.push({ binding: bNum, isStorage });
          dynCount += 1;
        }
      }
      if (actualCount !== dynCount) {
        return writeDynamicOffsetsResult(
          out,
          false,
          'count-mismatch',
          0,
          dynCount,
          actualCount,
          'dynamic offset count does not match layout dynamic buffer count'
        );
      }
      if (dynCount === 0) {
        return writeDynamicOffsetsResult(out, true, null, -1, 0, 0, null);
      }
      if (overflowSlots === null) {
        // Insertion sort by ascending binding number in place (zero allocations).
        for (let i = 1; i < dynCount; i += 1) {
          const kb = _scratchDynBindings[i];
          const kt = _scratchDynTypes[i];
          let j = i - 1;
          while (j >= 0 && _scratchDynBindings[j] > kb) {
            _scratchDynBindings[j + 1] = _scratchDynBindings[j];
            _scratchDynTypes[j + 1] = _scratchDynTypes[j];
            j -= 1;
          }
          _scratchDynBindings[j + 1] = kb;
          _scratchDynTypes[j + 1] = kt;
        }
      } else {
        overflowSlots.sort((a, b) => a.binding - b.binding);
      }
      for (let i = 0; i < dynCount; i += 1) {
        const off = offsets[i];
        if (typeof off !== 'number' || !Number.isFinite(off) || off < 0 || off !== Math.floor(off)) {
          return writeDynamicOffsetsResult(
            out,
            false,
            'invalid-offset',
            i,
            dynCount,
            actualCount,
            'dynamic offset must be a non-negative integer'
          );
        }
        const isStorage = overflowSlots === null ? _scratchDynTypes[i] === 1 : overflowSlots[i].isStorage === 1;
        const align = isStorage ? storageAlign : uniformAlign;
        if (off > 0 && align > 1 && off % align !== 0) {
          return writeDynamicOffsetsResult(
            out,
            false,
            'unaligned-offset',
            i,
            dynCount,
            actualCount,
            'dynamic offset not aligned to device minimum'
          );
        }
      }
      return writeDynamicOffsetsResult(out, true, null, -1, dynCount, actualCount, null);
    }

    // dynamicSlotMeta[] path
    const expectedCount = dynamicSlotsOrLayoutEntries.length;
    if (actualCount !== expectedCount) {
      return writeDynamicOffsetsResult(
        out,
        false,
        'count-mismatch',
        0,
        expectedCount,
        actualCount,
        'dynamic offset count does not match bind group dynamic slot count'
      );
    }
    for (let i = 0; i < expectedCount; i += 1) {
      const slot = dynamicSlotsOrLayoutEntries[i];
      const off = offsets[i];
      if (typeof off !== 'number' || !Number.isFinite(off) || off < 0 || off !== Math.floor(off)) {
        return writeDynamicOffsetsResult(
          out,
          false,
          'invalid-offset',
          i,
          expectedCount,
          actualCount,
          'dynamic offset must be a non-negative integer'
        );
      }
      if (!slot) continue;
      if (slot.isDummy === true) {
        if (off !== 0) {
          return writeDynamicOffsetsResult(
            out,
            false,
            'dummy-nonzero-offset',
            i,
            expectedCount,
            actualCount,
            'non-zero dynamic offset targeting dummy fallback buffer'
          );
        }
        continue;
      }
      const align = (slot.type || 'uniform') === 'uniform' ? uniformAlign : storageAlign;
      if (off > 0 && align > 1 && off % align !== 0) {
        return writeDynamicOffsetsResult(
          out,
          false,
          'unaligned-offset',
          i,
          expectedCount,
          actualCount,
          'dynamic offset not aligned to device minimum'
        );
      }
      if (typeof slot.bufferSize === 'number' && Number.isFinite(slot.bufferSize)) {
        const baseOffset = typeof slot.baseOffset === 'number' && Number.isFinite(slot.baseOffset) ? slot.baseOffset : 0;
        const bindingSize = typeof slot.bindingSize === 'number' && Number.isFinite(slot.bindingSize) ? slot.bindingSize : 0;
        if (baseOffset + off + bindingSize > slot.bufferSize || baseOffset + off >= slot.bufferSize) {
          return writeDynamicOffsetsResult(
            out,
            false,
            'oob-offset',
            i,
            expectedCount,
            actualCount,
            'dynamic offset exceeds backing buffer bounds'
          );
        }
      }
    }
    return writeDynamicOffsetsResult(out, true, null, -1, expectedCount, actualCount, null);
  }

  const exportedApi = Object.freeze({
    MAX_VIEW_DIM_UNFIXABLE_KINDS,
    MAX_STAGE_LIMIT_OVERFLOW_KINDS,
    DEFAULT_MAX_DUMMY_VIEWS,
    VIEW_FIT,
    SHADER_STAGE,
    STAGE_BITS,
    DEFAULT_STAGE_BINDING_LIMITS,
    normalizeTextureDimension,
    normalizeViewDimension,
    normalizeSampleType,
    resolveEffectiveSourceViewDim,
    resolveTextureSampleType,
    isSampleTypeCompatible,
    evaluateViewDimensionCompatibility,
    isTextureViewCompatibleWithEntry,
    evaluateTextureBindingCompatibility,
    evaluateBufferBindingCompatibility,
    evaluateDynamicOffsetsCompatibility,
    DummyTextureViewCache,
    createDummyTextureViewCache,
    createViewDimGuardTracker,
    recordViewDimUnfixable,
    snapshotViewDimUnfixableKinds,
    resolveStageBindingLimits,
    classifyBindingCategory,
    checkPerStageBindingLimits,
    createStageLimitGuardTracker,
    recordStageLimitOverflow,
    snapshotStageLimitTracker,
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
