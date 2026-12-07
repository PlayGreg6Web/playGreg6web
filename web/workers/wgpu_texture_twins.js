// Lossless norm16, depth, r32uint bitcast, and stencil texture twin manager for the browser WebGPU worker.
// 1:1 port of runtime/gpu/native_exec/native_executor.cpp (norm16_twin + depth_twin).
//
// In WebGPU, 16-bit normalized formats (r16unorm/rg16unorm/rgba16unorm/r16snorm/rg16snorm/rgba16snorm)
// are always 'unfilterable-float', depth formats have sampleType 'depth', and r32uint/stencil8 have
// sampleType 'uint'. When a shader pipeline expects sampleType: 'float' (filtering sampler), binding the
// raw texture causes a fatal WebGPU validation error. Rather than substituting a blank dummy texture
// (which loses real 3D BRDF LUTs, heightfields, shadows, depth/stencil buffers, and R32_TYPELESS float
// bitcast views), TextureTwinManager lazily maintains a same-extent filterable float twin texture
// refreshed via fullscreen textureLoad render passes before passes that follow writes.
// The reverse case also gets a twin: an r32float or r16unorm texture bound to a sampleType 'depth' slot
// gets a depth32float twin written through frag_depth (lossless for the [0,1] depth range).
//
// Dual Browser classic Web Worker (importScripts + globalThis.PlayGta6WgpuTextureTwins,
// idempotent double-load safe) and Node.js CommonJS (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuTextureTwins) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuTextureTwins;
    }
    return;
  }

  // WebGPU GPUTextureUsage flags (spec §6.3 / playgta6_abi.h).
  const GPU_TEXTURE_USAGE_COPY_SRC = 0x01;
  const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x04;
  const GPU_TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10;
  const TWIN_TEXTURE_USAGE =
    GPU_TEXTURE_USAGE_TEXTURE_BINDING | GPU_TEXTURE_USAGE_RENDER_ATTACHMENT;

  // WebGPU GPUShaderStage.FRAGMENT = 0x2.
  const GPU_SHADER_STAGE_FRAGMENT = 0x2;

  const MAX_TWIN_VIEWS_PER_TEXTURE = 64;

  const NORM16_FORMATS = Object.freeze(
    new Set([
      'r16unorm',
      'rg16unorm',
      'rgba16unorm',
      'r16snorm',
      'rg16snorm',
      'rgba16snorm',
    ])
  );

  const DEPTH_FORMATS = Object.freeze(
    new Set([
      'depth16unorm',
      'depth24plus',
      'depth24plus-stencil8',
      'depth32float',
      'depth32float-stencil8',
    ])
  );

  const VALID_VIEW_DIMENSIONS = Object.freeze(
    new Set(['1d', '2d', '2d-array', 'cube', 'cube-array', '3d'])
  );

  const CLEAR_VALUE_ZERO = Object.freeze({ r: 0, g: 0, b: 0, a: 0 });

  // r32float / r16unorm -> depth32float twin for sampleType 'depth' bindings.
  const FLOAT_DEPTH_SOURCE_FORMAT = 'r32float';
  const FLOAT_DEPTH_TWIN_FORMAT = 'depth32float';
  // r32uint -> r32float (or r16float) 2D/3D bitcast twin for sampleType 'float' bindings (#2419).
  const UINT32_FLOAT_SOURCE_FORMAT = 'r32uint';
  // stencil8 (or combined depth-stencil stencil-only view) -> r32float (or r16float) twin.
  const STENCIL_FLOAT_SOURCE_FORMAT = 'stencil8';
  const COMBINED_DEPTH_STENCIL_FORMATS = Object.freeze(
    new Set(['depth24plus-stencil8', 'depth32float-stencil8'])
  );

  // Exact WGSL copy shaders matching runtime/gpu/native_exec/{layout_model.h,native_executor.cpp}.
  const UINT32_TO_FLOAT_COPY_WGSL =
    '@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n' +
    '  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n' +
    '  return vec4f(p[i], 0.0, 1.0);\n' +
    '}\n' +
    '@group(0) @binding(0) var src: texture_2d<u32>;\n' +
    '@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) f32 {\n' +
    '  let u = textureLoad(src, vec2i(pos.xy), 0).x;\n' +
    '  return bitcast<f32>(u);\n' +
    '}\n';

  const UINT32_TO_FLOAT_COPY_3D_WGSL =
    'struct VO { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) slice: u32 };\n' +
    '@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) s: u32) -> VO {\n' +
    '  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n' +
    '  var o: VO; o.pos = vec4f(p[i], 0.0, 1.0); o.slice = s; return o;\n' +
    '}\n' +
    '@group(0) @binding(0) var src: texture_3d<u32>;\n' +
    '@fragment fn fs(v: VO) -> @location(0) f32 {\n' +
    '  let u = textureLoad(src, vec3i(vec2i(v.pos.xy), i32(v.slice)), 0).x;\n' +
    '  return bitcast<f32>(u);\n' +
    '}\n';

  const STENCIL_TO_FLOAT_COPY_WGSL =
    '@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n' +
    '  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n' +
    '  return vec4f(p[i], 0.0, 1.0);\n' +
    '}\n' +
    '@group(0) @binding(0) var src: texture_2d<u32>;\n' +
    '@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) f32 {\n' +
    '  let u = textureLoad(src, vec2i(pos.xy), 0).x;\n' +
    '  return f32(u);\n' +
    '}\n';

  const DEPTH_COPY_WGSL =
    '@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n' +
    '  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n' +
    '  return vec4f(p[i], 0.0, 1.0);\n' +
    '}\n' +
    '@group(0) @binding(0) var src: texture_depth_2d;\n' +
    '@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) f32 {\n' +
    '  let d = textureLoad(src, vec2i(pos.xy), 0);\n' +
    '  return d;\n' +
    '}\n';

  const FLOAT_TO_DEPTH_COPY_WGSL =
    '@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n' +
    '  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n' +
    '  return vec4f(p[i], 0.0, 1.0);\n' +
    '}\n' +
    '@group(0) @binding(0) var src: texture_2d<f32>;\n' +
    '@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {\n' +
    '  return clamp(textureLoad(src, vec2i(pos.xy), 0).x, 0.0, 1.0);\n' +
    '}\n';

  const NORM16_COPY_2D_WGSL =
    '@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n' +
    '  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n' +
    '  return vec4f(p[i], 0.0, 1.0);\n' +
    '}\n' +
    '@group(0) @binding(0) var src: texture_2d<f32>;\n' +
    '@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {\n' +
    '  return textureLoad(src, vec2i(pos.xy), 0);\n' +
    '}\n';

  const NORM16_COPY_3D_WGSL =
    'struct VO { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) slice: u32 };\n' +
    '@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) s: u32) -> VO {\n' +
    '  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n' +
    '  var o: VO; o.pos = vec4f(p[i], 0.0, 1.0); o.slice = s; return o;\n' +
    '}\n' +
    '@group(0) @binding(0) var src: texture_3d<f32>;\n' +
    '@fragment fn fs(v: VO) -> @location(0) vec4f {\n' +
    '  return textureLoad(src, vec3i(vec2i(v.pos.xy), i32(v.slice)), 0);\n' +
    '}\n';

  function normalizeFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return '';
    if (NORM16_FORMATS.has(format) || DEPTH_FORMATS.has(format)) return format;
    return format.trim().toLowerCase();
  }

  function isNorm16Format(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    if (NORM16_FORMATS.has(format)) return true;
    return NORM16_FORMATS.has(format.trim().toLowerCase());
  }

  function norm16Components(format) {
    const f = normalizeFormat(format);
    if (!NORM16_FORMATS.has(f)) return 0;
    if (f.startsWith('rgba16')) return 4;
    if (f.startsWith('rg16')) return 2;
    return 1;
  }

  function isDepthFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    if (DEPTH_FORMATS.has(format)) return true;
    return DEPTH_FORMATS.has(format.trim().toLowerCase());
  }

  function isFloatDepthSourceFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    const f =
      format === FLOAT_DEPTH_SOURCE_FORMAT || format === 'r16unorm'
        ? format
        : format.trim().toLowerCase();
    return f === FLOAT_DEPTH_SOURCE_FORMAT || f === 'r16unorm';
  }

  function isUint32FloatSourceFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    return (
      format === UINT32_FLOAT_SOURCE_FORMAT ||
      format.trim().toLowerCase() === UINT32_FLOAT_SOURCE_FORMAT
    );
  }

  function isStencilFloatSourceFormat(format) {
    if (typeof format !== 'string' || format.length === 0) return false;
    return (
      format === STENCIL_FLOAT_SOURCE_FORMAT ||
      format.trim().toLowerCase() === STENCIL_FLOAT_SOURCE_FORMAT
    );
  }

  function isCombinedDepthStencilFormat(format) {
    return COMBINED_DEPTH_STENCIL_FORMATS.has(format);
  }

  function resolveEffectiveFormatForTwin(texFormat, rawViewDesc) {
    if (!isCombinedDepthStencilFormat(texFormat)) return texFormat;
    const aspect = rawViewDesc && typeof rawViewDesc.aspect === 'string' ? rawViewDesc.aspect : 'all';
    if (aspect === 'stencil-only') {
      return STENCIL_FLOAT_SOURCE_FORMAT;
    }
    if (rawViewDesc && typeof rawViewDesc.format === 'string' && rawViewDesc.format.length > 0) {
      if (isStencilFloatSourceFormat(rawViewDesc.format)) {
        return STENCIL_FLOAT_SOURCE_FORMAT;
      }
    }
    return texFormat;
  }

  // Entries of kind 'depth' and 'float-depth' share _depthTwinSources (a texId has one format).
  function isDepthMapKind(kind) {
    return kind === 'depth' || kind === 'float-depth';
  }

  function deviceHasFeature(device, name) {
    const features = device && device.features;
    if (!features) return false;
    if (typeof features.has === 'function') return features.has(name) === true;
    return Array.isArray(features) ? features.includes(name) : false;
  }

  function getNorm16TwinFormat(device, comps) {
    if (deviceHasFeature(device, 'float32-filterable')) {
      return comps === 4 ? 'rgba32float' : comps === 2 ? 'rg32float' : 'r32float';
    }
    return comps === 4 ? 'rgba16float' : comps === 2 ? 'rg16float' : 'r16float';
  }

  function getDepthTwinFormat(device) {
    return deviceHasFeature(device, 'float32-filterable') ? 'r32float' : 'r16float';
  }

  function positiveIntOr(a, b, c, fallback) {
    if (typeof a === 'number' && Number.isFinite(a) && a >= 1) return Math.floor(a);
    if (typeof b === 'number' && Number.isFinite(b) && b >= 1) return Math.floor(b);
    if (typeof c === 'number' && Number.isFinite(c) && c >= 1) return Math.floor(c);
    return fallback;
  }

  function normalizeTextureDimension(texObj, texMeta) {
    const raw =
      (texObj && typeof texObj.dimension === 'string' && texObj.dimension) ||
      (texMeta && typeof texMeta.dimension === 'string' && texMeta.dimension) ||
      (texObj && texObj.desc && typeof texObj.desc.dimension === 'string' && texObj.desc.dimension) ||
      '2d';
    if (raw === '3d' || raw === '3D') return '3d';
    if (raw === '1d' || raw === '1D') return '1d';
    return '2d';
  }

  function resolveTextureFormat(texObj, texMeta) {
    if (texMeta && typeof texMeta.format === 'string' && texMeta.format.length > 0) {
      return texMeta.format;
    }
    if (texObj && typeof texObj.format === 'string' && texObj.format.length > 0) {
      return texObj.format;
    }
    if (texObj && texObj.desc && typeof texObj.desc.format === 'string' && texObj.desc.format.length > 0) {
      return texObj.desc.format;
    }
    return null;
  }

  function resolveTextureUsage(texObj, texMeta) {
    if (texMeta && typeof texMeta.usage === 'number') return texMeta.usage;
    if (texObj && typeof texObj.usage === 'number') return texObj.usage;
    if (texObj && texObj.desc && typeof texObj.desc.usage === 'number') return texObj.desc.usage;
    return null;
  }

  function resolveTextureGeometry(texObj, texMeta) {
    const descSize = texObj && texObj.desc && texObj.desc.size ? texObj.desc.size : null;
    const width = positiveIntOr(
      texMeta && texMeta.width,
      texObj && texObj.width,
      descSize && descSize.width,
      1
    );
    const height = positiveIntOr(
      texMeta && texMeta.height,
      texObj && texObj.height,
      descSize && descSize.height,
      1
    );
    const depthOrArrayLayers = positiveIntOr(
      texMeta && texMeta.depthOrArrayLayers,
      texObj && texObj.depthOrArrayLayers,
      descSize && descSize.depthOrArrayLayers,
      1
    );
    const mipLevelCount = positiveIntOr(
      texMeta && texMeta.mipLevelCount,
      texObj && texObj.mipLevelCount,
      texObj && texObj.desc && texObj.desc.mipLevelCount,
      1
    );
    const sampleCount = positiveIntOr(
      texMeta && texMeta.sampleCount,
      texObj && texObj.sampleCount,
      texObj && texObj.desc && texObj.desc.sampleCount,
      1
    );
    const dimension = normalizeTextureDimension(texObj, texMeta);
    return {
      width,
      height,
      depthOrArrayLayers,
      mipLevelCount,
      sampleCount,
      dimension,
    };
  }

  function safeDestroyTexture(tex, retireFn) {
    if (!tex || typeof tex !== 'object' || tex.destroyed === true) return;
    if (typeof retireFn === 'function') {
      try {
        retireFn(tex, 0);
        return;
      } catch (_) {
        // Fall back to direct destroy below.
      }
    }
    if (typeof tex.destroy === 'function') {
      try {
        tex.destroy();
      } catch (_) {
        // Ignore teardown errors on already-destroyed or lost-device textures.
      }
    }
  }

  class TextureTwinManager {
    constructor(device, options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      this._device = device || null;
      this._retireTexture =
        opts && typeof opts.retireTexture === 'function' ? opts.retireTexture : null;
      this._maxViewsPerTexture =
        opts && Number.isInteger(opts.maxViewsPerTexture) && opts.maxViewsPerTexture > 0
          ? opts.maxViewsPerTexture
          : MAX_TWIN_VIEWS_PER_TEXTURE;

      this._normTwinSources = new Map(); // texId -> TwinEntry
      this._depthTwinSources = new Map(); // texId -> TwinEntry
      this._texObjToId = new Map(); // source GPUTexture -> texId
      this._dirtyDepthIds = new Set();
      this._dirtyNormIds = new Set();
      this._dirtyCount = 0;

      this._depthCopyPipelines = new Map(); // twinFormat -> { pipeline, bgl }
      this._normCopyPipelines = new Map(); // `${twinFormat}|${is3d ? '3d' : '2d'}` -> { pipeline, bgl }
      this._uint32FloatCopyPipelines = new Map(); // `${twinFormat}|${is3d ? '3d' : '2d'}` -> { pipeline, bgl }
      this._stencilFloatCopyPipelines = new Map(); // twinFormat -> { pipeline, bgl }
      this._floatDepthCopyPipeline = null; // { pipeline, bgl }
      this._depthShaderModule = null;
      this._floatDepthShaderModule = null;
      this._uint32FloatShaderModule = null;
      this._uint32Float3dShaderModule = null;
      this._stencilFloatShaderModule = null;
      this._norm2dShaderModule = null;
      this._norm3dShaderModule = null;
      this._destroyed = false;

      this._stats = {
        norm16TwinsCreated: 0,
        norm16TwinCopies: 0,
        depthTwinsCreated: 0,
        depthTwinCopies: 0,
        floatDepthTwinsCreated: 0,
        floatDepthTwinCopies: 0,
        copySlotHits: 0,
        uint32FloatTwinsCreated: 0,
        uint32FloatTwinCopies: 0,
        stencilFloatTwinsCreated: 0,
        stencilFloatTwinCopies: 0,
        twinViewHits: 0,
        twinViewMisses: 0,
      };
    }

    get dirtyCount() {
      return this._dirtyCount;
    }

    hasAnyTwins() {
      return this._normTwinSources.size > 0 || this._depthTwinSources.size > 0;
    }

    isNorm16Format(format) {
      return isNorm16Format(format);
    }

    norm16Components(format) {
      return norm16Components(format);
    }

    isDepthFormat(format) {
      return isDepthFormat(format);
    }

    getNorm16TwinFormat(device, comps) {
      if (typeof device === 'number' && comps === undefined) {
        return getNorm16TwinFormat(this._device, device);
      }
      return getNorm16TwinFormat(device || this._device, comps);
    }

    getDepthTwinFormat(device) {
      return getDepthTwinFormat(device || this._device);
    }

    canCreateTwinForFormat(texFormat, effectiveTexFormat, expectedSampleType) {
      const fmt = effectiveTexFormat || texFormat;
      if (!fmt) return false;
      if (expectedSampleType === 'depth') return isFloatDepthSourceFormat(fmt);
      if (expectedSampleType === 'unfilterable-float') {
        return isUint32FloatSourceFormat(fmt) || isStencilFloatSourceFormat(fmt);
      }
      if (expectedSampleType !== 'float') return false;
      return (
        isNorm16Format(fmt) ||
        isDepthFormat(fmt) ||
        isUint32FloatSourceFormat(fmt) ||
        isStencilFloatSourceFormat(fmt)
      );
    }

    setDevice(newDevice) {
      if (newDevice === this._device && !this._destroyed) return;
      this.onDeviceLost();
      this._device = newDevice || null;
      this._destroyed = false;
    }

    _destroyEntry(entry, immediate) {
      if (!entry || entry.destroyed) return;
      entry.destroyed = true;
      if (entry.dirty) {
        entry.dirty = false;
        if (isDepthMapKind(entry.kind)) {
          if (this._dirtyDepthIds.delete(entry.texId)) {
            this._dirtyCount = Math.max(0, this._dirtyCount - 1);
          }
        } else {
          if (this._dirtyNormIds.delete(entry.texId)) {
            this._dirtyCount = Math.max(0, this._dirtyCount - 1);
          }
        }
      }
      if (entry.sourceTexture && this._texObjToId.get(entry.sourceTexture) === entry.texId) {
        const otherMap = isDepthMapKind(entry.kind) ? this._normTwinSources : this._depthTwinSources;
        if (!otherMap.has(entry.texId)) {
          this._texObjToId.delete(entry.sourceTexture);
        }
      }
      entry.views.length = 0;
      entry.copySlots = null;
      const tex = entry.twinTexture;
      entry.twinTexture = null;
      entry.sourceTexture = null;
      if (tex) {
        safeDestroyTexture(tex, immediate ? null : this._retireTexture);
      }
    }

    _markEntryDirty(entry) {
      if (!entry || entry.destroyed) return;
      if (entry.dirty) return;
      entry.dirty = true;
      if (isDepthMapKind(entry.kind)) {
        this._dirtyDepthIds.add(entry.texId);
      } else {
        this._dirtyNormIds.add(entry.texId);
      }
      this._dirtyCount += 1;
    }

    _getOrCreateTwinEntry(kind, texId, texObj, geom, twinFormat, sourceFormat) {
      const map = isDepthMapKind(kind) ? this._depthTwinSources : this._normTwinSources;
      const existing = map.get(texId);
      if (existing) {
        if (
          !existing.destroyed &&
          existing.kind === kind &&
          existing.sourceTexture === texObj &&
          existing.twinTexture &&
          existing.twinTexture.destroyed !== true &&
          existing.twinFormat === twinFormat
        ) {
          return existing;
        }
        map.delete(texId);
        this._destroyEntry(existing, false);
      }

      if (!this._device || typeof this._device.createTexture !== 'function') {
        return null;
      }

      let twinTexture = null;
      try {
        twinTexture = this._device.createTexture({
          dimension: geom.dimension === '3d' ? '3d' : '2d',
          size: {
            width: geom.width,
            height: geom.height,
            depthOrArrayLayers: geom.depthOrArrayLayers,
          },
          mipLevelCount: geom.mipLevelCount,
          sampleCount: 1,
          format: twinFormat,
          usage: kind === 'depth' ? TWIN_TEXTURE_USAGE | GPU_TEXTURE_USAGE_COPY_SRC : TWIN_TEXTURE_USAGE,
        });
      } catch (_) {
        return null;
      }
      if (!twinTexture) return null;

      const entry = {
        kind,
        texId,
        sourceTexture: texObj,
        sourceFormat: sourceFormat || '',
        twinTexture,
        twinFormat,
        dimension: geom.dimension,
        width: geom.width,
        height: geom.height,
        depthOrArrayLayers: geom.depthOrArrayLayers,
        mipLevelCount: geom.mipLevelCount,
        writeGen: 1,
        twinGen: 0,
        dirty: false,
        destroyed: false,
        views: [],
      };
      map.set(texId, entry);
      this._texObjToId.set(texObj, texId);
      this._markEntryDirty(entry);
      if (kind === 'depth') {
        this._stats.depthTwinsCreated += 1;
      } else if (kind === 'float-depth') {
        this._stats.floatDepthTwinsCreated += 1;
      } else if (kind === 'uint32-float') {
        this._stats.uint32FloatTwinsCreated += 1;
      } else if (kind === 'stencil-float') {
        this._stats.stencilFloatTwinsCreated += 1;
      } else {
        this._stats.norm16TwinsCreated += 1;
      }
      return entry;
    }

    _getOrCreateCachedView(entry, rawViewDesc) {
      if (!entry || !entry.twinTexture || entry.twinTexture.destroyed === true) return null;
      if (typeof entry.twinTexture.createView !== 'function') return null;

      const is3d = entry.dimension === '3d';
      const maxMips = entry.mipLevelCount;
      const maxLayers = entry.depthOrArrayLayers;

      const rawBaseMip =
        rawViewDesc && typeof rawViewDesc.baseMipLevel === 'number' && rawViewDesc.baseMipLevel > 0
          ? Math.floor(rawViewDesc.baseMipLevel)
          : 0;
      const baseMip = rawBaseMip < maxMips ? rawBaseMip : maxMips - 1;
      const availMips = maxMips - baseMip;
      const rawMipCount =
        rawViewDesc && typeof rawViewDesc.mipLevelCount === 'number' && rawViewDesc.mipLevelCount > 0
          ? Math.floor(rawViewDesc.mipLevelCount)
          : 0;
      const mipCount = rawMipCount > 0 ? Math.min(rawMipCount, availMips) : availMips;

      const rawDim =
        rawViewDesc &&
        typeof rawViewDesc.dimension === 'string' &&
        rawViewDesc.dimension !== 'undefined' &&
        VALID_VIEW_DIMENSIONS.has(rawViewDesc.dimension)
          ? rawViewDesc.dimension
          : null;

      let viewDim;
      if (is3d) {
        viewDim = '3d';
      } else if (rawDim === '2d' || rawDim === '2d-array' || rawDim === 'cube' || rawDim === 'cube-array') {
        viewDim = rawDim;
      } else {
        viewDim = maxLayers > 1 ? '2d-array' : '2d';
      }

      let baseLayer = 0;
      let layerCount = 1;
      if (!is3d) {
        const rawBaseLayer =
          rawViewDesc &&
          typeof rawViewDesc.baseArrayLayer === 'number' &&
          rawViewDesc.baseArrayLayer > 0
            ? Math.floor(rawViewDesc.baseArrayLayer)
            : 0;
        const rawLayerCount =
          rawViewDesc &&
          typeof rawViewDesc.arrayLayerCount === 'number' &&
          rawViewDesc.arrayLayerCount > 0
            ? Math.floor(rawViewDesc.arrayLayerCount)
            : 0;

        if (viewDim === '2d') {
          baseLayer = rawBaseLayer < maxLayers ? rawBaseLayer : maxLayers - 1;
          layerCount = 1;
        } else if (viewDim === 'cube') {
          if (maxLayers < 6) return null;
          baseLayer = rawBaseLayer <= maxLayers - 6 ? rawBaseLayer : maxLayers - 6;
          layerCount = 6;
        } else if (viewDim === 'cube-array') {
          if (maxLayers < 6) return null;
          baseLayer = rawBaseLayer <= maxLayers - 6 ? rawBaseLayer : maxLayers - 6;
          const avail = maxLayers - baseLayer;
          const req = rawLayerCount > 0 ? Math.min(rawLayerCount, avail) : avail;
          layerCount = Math.floor(req / 6) * 6;
          if (layerCount < 6) return null;
        } else {
          // 2d-array
          baseLayer = rawBaseLayer < maxLayers ? rawBaseLayer : maxLayers - 1;
          const avail = maxLayers - baseLayer;
          layerCount = rawLayerCount > 0 ? Math.min(rawLayerCount, avail) : avail;
        }
      }

      const fmt = entry.twinFormat;
      const rawSwz = rawViewDesc && typeof rawViewDesc.swizzle === 'string' && rawViewDesc.swizzle !== '' && rawViewDesc.swizzle !== 'rgba' ? rawViewDesc.swizzle : '';
      const swizzle = rawSwz && entry.kind !== 'float-depth' && deviceHasFeature(this._device, 'texture-component-swizzle') ? rawSwz : '';
      const views = entry.views;
      // Zero-alloc linear lookup across bounded cache (<= 64 entries).
      for (let i = 0; i < views.length; i += 1) {
        const v = views[i];
        if (
          v.dim === viewDim &&
          v.baseMip === baseMip &&
          v.mipCount === mipCount &&
          v.baseLayer === baseLayer &&
          v.layerCount === layerCount &&
          v.format === fmt &&
          v.swizzle === swizzle &&
          v.view &&
          v.view.destroyed !== true
        ) {
          this._stats.twinViewHits += 1;
          return v.view;
        }
      }

      const desc = is3d
        ? {
            format: fmt,
            dimension: '3d',
            aspect: 'all',
            baseMipLevel: baseMip,
            mipLevelCount: mipCount,
          }
        : {
            format: fmt,
            dimension: viewDim,
            aspect: 'all',
            baseMipLevel: baseMip,
            mipLevelCount: mipCount,
            baseArrayLayer: baseLayer,
            arrayLayerCount: layerCount,
          };
      if (swizzle) {
        desc.swizzle = swizzle;
        desc.usage = GPU_TEXTURE_USAGE_TEXTURE_BINDING;
      }

      let view = null;
      try {
        view = entry.twinTexture.createView(desc);
      } catch (_) {
        return null;
      }
      if (!view) return null;

      this._stats.twinViewMisses += 1;
      if (views.length >= this._maxViewsPerTexture) {
        views.shift();
      }
      views.push({
        dim: viewDim,
        baseMip,
        mipCount,
        baseLayer,
        layerCount,
        format: fmt,
        swizzle,
        view,
      });
      return view;
    }

    getOrCreateTwinView(texId, texObj, texMeta, rawViewDesc, expectedSampleType) {
      if (this._destroyed || !this._device) return null;
      if (expectedSampleType !== 'float' && expectedSampleType !== 'unfilterable-float' && expectedSampleType !== 'depth') return null;
      if (!Number.isInteger(texId) || texId <= 0) return null;
      if (!texObj || typeof texObj !== 'object' || texObj.destroyed === true) return null;

      const usage = resolveTextureUsage(texObj, texMeta);
      if (usage !== null && (usage & GPU_TEXTURE_USAGE_TEXTURE_BINDING) === 0) {
        return null;
      }

      const rawFormat = resolveTextureFormat(texObj, texMeta);
      const format = normalizeFormat(rawFormat);
      if (!format) return null;

      const geom = resolveTextureGeometry(texObj, texMeta);
      if (geom.sampleCount !== 1) return null;
      if (geom.dimension === '1d') return null;

      if (expectedSampleType === 'depth') {
        if (!isFloatDepthSourceFormat(format) || geom.dimension !== '2d') return null;
        const entry = this._getOrCreateTwinEntry(
          'float-depth',
          texId,
          texObj,
          geom,
          FLOAT_DEPTH_TWIN_FORMAT,
          format
        );
        if (!entry) return null;
        return this._getOrCreateCachedView(entry, rawViewDesc);
      }

      const effectiveFormat = resolveEffectiveFormatForTwin(format, rawViewDesc);

      if (isStencilFloatSourceFormat(effectiveFormat)) {
        if (geom.dimension !== '2d') return null;
        const twinFormat = getDepthTwinFormat(this._device);
        const entry = this._getOrCreateTwinEntry(
          'stencil-float',
          texId,
          texObj,
          geom,
          twinFormat,
          format
        );
        if (!entry) return null;
        return this._getOrCreateCachedView(entry, rawViewDesc);
      }

      if (isUint32FloatSourceFormat(format)) {
        if (geom.dimension !== '2d' && geom.dimension !== '3d') return null;
        const twinFormat = getDepthTwinFormat(this._device);
        const entry = this._getOrCreateTwinEntry(
          'uint32-float',
          texId,
          texObj,
          geom,
          twinFormat,
          format
        );
        if (!entry) return null;
        return this._getOrCreateCachedView(entry, rawViewDesc);
      }

      if (expectedSampleType !== 'float') return null;

      const comps = norm16Components(format);
      if (comps > 0) {
        const twinFormat = getNorm16TwinFormat(this._device, comps);
        const entry = this._getOrCreateTwinEntry('norm16', texId, texObj, geom, twinFormat, format);
        if (!entry) return null;
        return this._getOrCreateCachedView(entry, rawViewDesc);
      }

      if (isDepthFormat(format)) {
        if (geom.dimension !== '2d') return null;
        const twinFormat = getDepthTwinFormat(this._device);
        const entry = this._getOrCreateTwinEntry('depth', texId, texObj, geom, twinFormat, format);
        if (!entry) return null;
        return this._getOrCreateCachedView(entry, rawViewDesc);
      }

      return null;
    }

    markTextureWritten(texId) {
      if (this._destroyed) return;
      if (this._normTwinSources.size === 0 && this._depthTwinSources.size === 0) return;
      const normEntry = this._normTwinSources.get(texId);
      if (normEntry && !normEntry.destroyed) {
        normEntry.writeGen += 1;
        this._markEntryDirty(normEntry);
      }
      const depthEntry = this._depthTwinSources.get(texId);
      if (depthEntry && !depthEntry.destroyed) {
        depthEntry.writeGen += 1;
        this._markEntryDirty(depthEntry);
      }
    }

    markTextureObjectWritten(texObj) {
      if (this._destroyed || !texObj || this._texObjToId.size === 0) return;
      const texId = this._texObjToId.get(texObj);
      if (texId !== undefined) {
        this.markTextureWritten(texId);
      }
    }

    _getColorCopyPipeline(
      cache,
      cacheKey,
      shaderModuleProp,
      shaderLabel,
      shaderCode,
      bglLabel,
      plLabel,
      pipeLabel,
      sampleType,
      viewDimension,
      twinFormat
    ) {
      const cached = cache.get(cacheKey);
      if (cached) return cached;
      const device = this._device;
      if (
        !device ||
        typeof device.createShaderModule !== 'function' ||
        typeof device.createRenderPipeline !== 'function'
      ) {
        return null;
      }
      try {
        let mod = this[shaderModuleProp];
        if (!mod) {
          mod = device.createShaderModule({ label: shaderLabel, code: shaderCode });
          this[shaderModuleProp] = mod;
        }
        let bgl = null;
        let layout = 'auto';
        if (
          typeof device.createBindGroupLayout === 'function' &&
          typeof device.createPipelineLayout === 'function'
        ) {
          bgl = device.createBindGroupLayout({
            label: bglLabel,
            entries: [
              {
                binding: 0,
                visibility: GPU_SHADER_STAGE_FRAGMENT,
                texture: {
                  sampleType,
                  viewDimension,
                  multisampled: false,
                },
              },
            ],
          });
          layout = device.createPipelineLayout({
            label: plLabel,
            bindGroupLayouts: [bgl],
          });
        }
        const pipeline = device.createRenderPipeline({
          label: pipeLabel,
          layout,
          vertex: { module: mod, entryPoint: 'vs' },
          fragment: { module: mod, entryPoint: 'fs', targets: [{ format: twinFormat }] },
        });
        if (!pipeline) return null;
        if (!bgl && typeof pipeline.getBindGroupLayout === 'function') {
          bgl = pipeline.getBindGroupLayout(0);
        }
        if (!bgl) return null;
        const rec = { pipeline, bgl };
        cache.set(cacheKey, rec);
        return rec;
      } catch (_) {
        return null;
      }
    }

    _getDepthCopyPipeline(twinFormat) {
      return this._getColorCopyPipeline(
        this._depthCopyPipelines,
        twinFormat,
        '_depthShaderModule',
        'playgta6-depth-twin-copy',
        DEPTH_COPY_WGSL,
        'playgta6-depth-twin-bgl',
        'playgta6-depth-twin-pl',
        `playgta6-depth-twin-${twinFormat}`,
        'depth',
        '2d',
        twinFormat
      );
    }

    _getFloatDepthCopyPipeline() {
      if (this._floatDepthCopyPipeline) return this._floatDepthCopyPipeline;
      const device = this._device;
      if (
        !device ||
        typeof device.createShaderModule !== 'function' ||
        typeof device.createRenderPipeline !== 'function' ||
        typeof device.createBindGroupLayout !== 'function' ||
        typeof device.createPipelineLayout !== 'function'
      ) {
        return null;
      }
      try {
        if (!this._floatDepthShaderModule) {
          this._floatDepthShaderModule = device.createShaderModule({
            label: 'playgta6-float-depth-twin-copy',
            code: FLOAT_TO_DEPTH_COPY_WGSL,
          });
        }
        const bgl = device.createBindGroupLayout({
          label: 'playgta6-float-depth-twin-bgl',
          entries: [
            {
              binding: 0,
              visibility: GPU_SHADER_STAGE_FRAGMENT,
              texture: {
                sampleType: 'unfilterable-float',
                viewDimension: '2d',
                multisampled: false,
              },
            },
          ],
        });
        const layout = device.createPipelineLayout({
          label: 'playgta6-float-depth-twin-pl',
          bindGroupLayouts: [bgl],
        });
        const pipeline = device.createRenderPipeline({
          label: `playgta6-float-depth-twin-${FLOAT_DEPTH_TWIN_FORMAT}`,
          layout,
          vertex: { module: this._floatDepthShaderModule, entryPoint: 'vs' },
          fragment: { module: this._floatDepthShaderModule, entryPoint: 'fs', targets: [] },
          depthStencil: {
            format: FLOAT_DEPTH_TWIN_FORMAT,
            depthWriteEnabled: true,
            depthCompare: 'always',
          },
        });
        if (!pipeline) return null;
        this._floatDepthCopyPipeline = { pipeline, bgl };
        return this._floatDepthCopyPipeline;
      } catch (_) {
        return null;
      }
    }

    _getNormCopyPipeline(twinFormat, is3d) {
      const dim = is3d ? '3d' : '2d';
      return this._getColorCopyPipeline(
        this._normCopyPipelines,
        `${twinFormat}|${dim}`,
        is3d ? '_norm3dShaderModule' : '_norm2dShaderModule',
        `playgta6-norm16-twin-copy-${dim}`,
        is3d ? NORM16_COPY_3D_WGSL : NORM16_COPY_2D_WGSL,
        `playgta6-norm16-twin-bgl-${dim}`,
        `playgta6-norm16-twin-pl-${dim}`,
        `playgta6-norm16-twin-${twinFormat}-${dim}`,
        'unfilterable-float',
        dim,
        twinFormat
      );
    }

    _getUint32FloatCopyPipeline(twinFormat, is3d) {
      const dim = is3d ? '3d' : '2d';
      return this._getColorCopyPipeline(
        this._uint32FloatCopyPipelines,
        `${twinFormat}|${dim}`,
        is3d ? '_uint32Float3dShaderModule' : '_uint32FloatShaderModule',
        is3d ? 'playgta6-uint32-float-twin-copy-3d' : 'playgta6-uint32-float-twin-copy',
        is3d ? UINT32_TO_FLOAT_COPY_3D_WGSL : UINT32_TO_FLOAT_COPY_WGSL,
        is3d ? 'playgta6-uint32-float-twin-bgl-3d' : 'playgta6-uint32-float-twin-bgl',
        is3d ? 'playgta6-uint32-float-twin-pl-3d' : 'playgta6-uint32-float-twin-pl',
        `playgta6-uint32-float-twin-${twinFormat}-${dim}`,
        'uint',
        dim,
        twinFormat
      );
    }

    _getStencilFloatCopyPipeline(twinFormat) {
      return this._getColorCopyPipeline(
        this._stencilFloatCopyPipelines,
        twinFormat,
        '_stencilFloatShaderModule',
        'playgta6-stencil-float-twin-copy',
        STENCIL_TO_FLOAT_COPY_WGSL,
        'playgta6-stencil-float-twin-bgl',
        'playgta6-stencil-float-twin-pl',
        `playgta6-stencil-float-twin-${twinFormat}`,
        'uint',
        '2d',
        twinFormat
      );
    }

    /**
     * #2419: the per-(mip, layer) copy views and bind group of an entry are reused across refreshes.
     * The entry owns fixed source / twin textures (a new texture makes a new entry) and drops its
     * slots in _destroyEntry, so a cached group never outlives the textures it references.
     */
    _copySlot(entry, idx, bgl) {
      const slots = entry.copySlots;
      const slot = slots ? slots[idx] : undefined;
      if (!slot || slot.bgl !== bgl) return null;
      this._stats.copySlotHits += 1;
      return slot;
    }

    _storeCopySlot(entry, idx, bgl, dstView, bg) {
      const slots = entry.copySlots || (entry.copySlots = []);
      const slot = { bgl, dstView, bg };
      slots[idx] = slot;
      return slot;
    }

    /** One fullscreen copy draw of `slot` into its 2D twin subresource (color, or depth when `depth`). */
    _drawTwinCopyPass(encoder, pipeline, slot, depth) {
      const pass = depth
        ? encoder.beginRenderPass({
            colorAttachments: [],
            depthStencilAttachment: {
              view: slot.dstView,
              depthLoadOp: 'clear',
              depthStoreOp: 'store',
              depthClearValue: 0,
            },
          })
        : encoder.beginRenderPass({
            colorAttachments: [
              {
                view: slot.dstView,
                loadOp: 'clear',
                storeOp: 'store',
                clearValue: CLEAR_VALUE_ZERO,
              },
            ],
          });
      if (pass) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, slot.bg);
        pass.draw(3);
        pass.end();
      }
    }

    _refreshColorTwinEntry(encoder, entry, pipeRec, is3d, srcAspect, statKey) {
      const device = this._device;
      if (
        !entry ||
        entry.destroyed ||
        !entry.sourceTexture ||
        entry.sourceTexture.destroyed === true ||
        !entry.twinTexture ||
        entry.twinTexture.destroyed === true
      ) {
        return false;
      }
      if (entry.twinGen === entry.writeGen) {
        entry.dirty = false;
        return false;
      }
      if (!pipeRec) return false;
      const { pipeline, bgl } = pipeRec;
      const mips = entry.mipLevelCount;
      for (let m = 0; m < mips; m += 1) {
        const slices = is3d
          ? Math.max(1, entry.depthOrArrayLayers >>> m)
          : entry.depthOrArrayLayers;
        if (is3d) {
          let slot = this._copySlot(entry, m, bgl);
          if (!slot) {
            const srcView = entry.sourceTexture.createView({
              dimension: '3d',
              baseMipLevel: m,
              mipLevelCount: 1,
            });
            const dstView = entry.twinTexture.createView({
              dimension: '3d',
              format: entry.twinFormat,
              aspect: 'all',
              baseMipLevel: m,
              mipLevelCount: 1,
            });
            const bg = device.createBindGroup({
              layout: bgl,
              entries: [{ binding: 0, resource: srcView }],
            });
            slot = this._storeCopySlot(entry, m, bgl, dstView, bg);
          }
          const dstView = slot.dstView;
          const bg = slot.bg;
          for (let l = 0; l < slices; l += 1) {
            const pass = encoder.beginRenderPass({
              colorAttachments: [
                {
                  view: dstView,
                  depthSlice: l,
                  loadOp: 'clear',
                  storeOp: 'store',
                  clearValue: CLEAR_VALUE_ZERO,
                },
              ],
            });
            if (pass) {
              pass.setPipeline(pipeline);
              pass.setBindGroup(0, bg);
              pass.draw(3, 1, 0, l);
              pass.end();
            }
          }
        } else {
          for (let l = 0; l < slices; l += 1) {
            let slot = this._copySlot(entry, m * slices + l, bgl);
            if (slot) {
              this._drawTwinCopyPass(encoder, pipeline, slot, false);
              continue;
            }
            const srcViewDesc = srcAspect
              ? {
                  dimension: '2d',
                  aspect: srcAspect,
                  baseMipLevel: m,
                  mipLevelCount: 1,
                  baseArrayLayer: l,
                  arrayLayerCount: 1,
                }
              : {
                  dimension: '2d',
                  baseMipLevel: m,
                  mipLevelCount: 1,
                  baseArrayLayer: l,
                  arrayLayerCount: 1,
                };
            const srcView = entry.sourceTexture.createView(srcViewDesc);
            const dstView = entry.twinTexture.createView({
              dimension: '2d',
              format: entry.twinFormat,
              aspect: 'all',
              baseMipLevel: m,
              mipLevelCount: 1,
              baseArrayLayer: l,
              arrayLayerCount: 1,
            });
            const bg = device.createBindGroup({
              layout: bgl,
              entries: [{ binding: 0, resource: srcView }],
            });
            slot = this._storeCopySlot(entry, m * slices + l, bgl, dstView, bg);
            this._drawTwinCopyPass(encoder, pipeline, slot, false);
          }
        }
      }
      entry.twinGen = entry.writeGen;
      entry.dirty = false;
      this._stats[statKey] += 1;
      return true;
    }

    _refreshDepthEntry(encoder, entry) {
      return this._refreshColorTwinEntry(
        encoder,
        entry,
        this._getDepthCopyPipeline(entry.twinFormat),
        false,
        'depth-only',
        'depthTwinCopies'
      );
    }

    _refreshFloatDepthEntry(encoder, entry) {
      const device = this._device;
      if (
        !entry ||
        entry.destroyed ||
        !entry.sourceTexture ||
        entry.sourceTexture.destroyed === true ||
        !entry.twinTexture ||
        entry.twinTexture.destroyed === true
      ) {
        return false;
      }
      if (entry.twinGen === entry.writeGen) {
        entry.dirty = false;
        return false;
      }
      const pipeRec = this._getFloatDepthCopyPipeline();
      if (!pipeRec) return false;
      const { pipeline, bgl } = pipeRec;
      const mips = entry.mipLevelCount;
      const layers = entry.depthOrArrayLayers;
      for (let m = 0; m < mips; m += 1) {
        for (let l = 0; l < layers; l += 1) {
          const cached = this._copySlot(entry, m * layers + l, bgl);
          if (cached) {
            this._drawTwinCopyPass(encoder, pipeline, cached, true);
            continue;
          }
          const srcView = entry.sourceTexture.createView({
            dimension: '2d',
            baseMipLevel: m,
            mipLevelCount: 1,
            baseArrayLayer: l,
            arrayLayerCount: 1,
          });
          const dstView = entry.twinTexture.createView({
            dimension: '2d',
            format: entry.twinFormat,
            aspect: 'all',
            baseMipLevel: m,
            mipLevelCount: 1,
            baseArrayLayer: l,
            arrayLayerCount: 1,
          });
          const bg = device.createBindGroup({
            layout: bgl,
            entries: [{ binding: 0, resource: srcView }],
          });
          this._drawTwinCopyPass(encoder, pipeline, this._storeCopySlot(entry, m * layers + l, bgl, dstView, bg), true);
        }
      }
      entry.twinGen = entry.writeGen;
      entry.dirty = false;
      this._stats.floatDepthTwinCopies += 1;
      return true;
    }

    _refreshNormEntry(encoder, entry) {
      const is3d = entry.dimension === '3d';
      return this._refreshColorTwinEntry(
        encoder,
        entry,
        this._getNormCopyPipeline(entry.twinFormat, is3d),
        is3d,
        null,
        'norm16TwinCopies'
      );
    }

    _refreshUint32FloatEntry(encoder, entry) {
      const is3d = entry.dimension === '3d';
      return this._refreshColorTwinEntry(
        encoder,
        entry,
        this._getUint32FloatCopyPipeline(entry.twinFormat, is3d),
        is3d,
        'all',
        'uint32FloatTwinCopies'
      );
    }

    _refreshStencilFloatEntry(encoder, entry) {
      const srcAspect = isCombinedDepthStencilFormat(entry.sourceFormat) ? 'stencil-only' : 'all';
      return this._refreshColorTwinEntry(
        encoder,
        entry,
        this._getStencilFloatCopyPipeline(entry.twinFormat),
        false,
        srcAspect,
        'stencilFloatTwinCopies'
      );
    }

    refreshPendingTwins(encoder) {
      // Zero-alloc steady-state fast path when no twins are dirty.
      if (this._dirtyCount === 0) return 0;
      if (
        this._destroyed ||
        !this._device ||
        !encoder ||
        typeof encoder.beginRenderPass !== 'function' ||
        typeof this._device.createBindGroup !== 'function'
      ) {
        return 0;
      }

      let refreshed = 0;
      if (this._dirtyDepthIds.size > 0) {
        for (const texId of this._dirtyDepthIds) {
          const entry = this._depthTwinSources.get(texId);
          if (!entry || entry.destroyed) continue;
          if (entry.sourceTexture && entry.sourceTexture.destroyed === true) {
            this._depthTwinSources.delete(texId);
            this._destroyEntry(entry, false);
            continue;
          }
          try {
            const copied =
              entry.kind === 'float-depth'
                ? this._refreshFloatDepthEntry(encoder, entry)
                : this._refreshDepthEntry(encoder, entry);
            if (copied) {
              refreshed += 1;
            }
          } catch (_) {
            entry.dirty = false;
          }
        }
        this._dirtyDepthIds.clear();
      }

      if (this._dirtyNormIds.size > 0) {
        for (const texId of this._dirtyNormIds) {
          const entry = this._normTwinSources.get(texId);
          if (!entry || entry.destroyed) continue;
          if (entry.sourceTexture && entry.sourceTexture.destroyed === true) {
            this._normTwinSources.delete(texId);
            this._destroyEntry(entry, false);
            continue;
          }
          try {
            let copied = false;
            if (entry.kind === 'uint32-float') {
              copied = this._refreshUint32FloatEntry(encoder, entry);
            } else if (entry.kind === 'stencil-float') {
              copied = this._refreshStencilFloatEntry(encoder, entry);
            } else {
              copied = this._refreshNormEntry(encoder, entry);
            }
            if (copied) {
              refreshed += 1;
            }
          } catch (_) {
            entry.dirty = false;
          }
        }
        this._dirtyNormIds.clear();
      }

      this._dirtyCount = 0;
      return refreshed;
    }

    destroyTexture(texId) {
      let removed = false;
      const normEntry = this._normTwinSources.get(texId);
      if (normEntry) {
        this._normTwinSources.delete(texId);
        this._destroyEntry(normEntry, false);
        removed = true;
      }
      const depthEntry = this._depthTwinSources.get(texId);
      if (depthEntry) {
        this._depthTwinSources.delete(texId);
        this._destroyEntry(depthEntry, false);
        removed = true;
      }
      return removed;
    }

    onDeviceLost() {
      for (const entry of this._normTwinSources.values()) {
        this._destroyEntry(entry, true);
      }
      for (const entry of this._depthTwinSources.values()) {
        this._destroyEntry(entry, true);
      }
      this._normTwinSources.clear();
      this._depthTwinSources.clear();
      this._texObjToId.clear();
      this._dirtyDepthIds.clear();
      this._dirtyNormIds.clear();
      this._dirtyCount = 0;
      this._depthCopyPipelines.clear();
      this._normCopyPipelines.clear();
      this._uint32FloatCopyPipelines.clear();
      this._stencilFloatCopyPipelines.clear();
      this._floatDepthCopyPipeline = null;
      this._depthShaderModule = null;
      this._floatDepthShaderModule = null;
      this._uint32FloatShaderModule = null;
      this._uint32Float3dShaderModule = null;
      this._stencilFloatShaderModule = null;
      this._norm2dShaderModule = null;
      this._norm3dShaderModule = null;
    }

    destroy() {
      if (this._destroyed) return;
      this.onDeviceLost();
      this._destroyed = true;
      this._device = null;
    }

    getStats() {
      return {
        norm16TwinsCreated: this._stats.norm16TwinsCreated,
        norm16TwinCopies: this._stats.norm16TwinCopies,
        depthTwinsCreated: this._stats.depthTwinsCreated,
        depthTwinCopies: this._stats.depthTwinCopies,
        floatDepthTwinsCreated: this._stats.floatDepthTwinsCreated,
        floatDepthTwinCopies: this._stats.floatDepthTwinCopies,
        copySlotHits: this._stats.copySlotHits,
        uint32FloatTwinsCreated: this._stats.uint32FloatTwinsCreated,
        uint32FloatTwinCopies: this._stats.uint32FloatTwinCopies,
        stencilFloatTwinsCreated: this._stats.stencilFloatTwinsCreated,
        stencilFloatTwinCopies: this._stats.stencilFloatTwinCopies,
        activeNorm16Twins: this._normTwinSources.size,
        activeDepthTwins: this._depthTwinSources.size,
        dirtyCount: this._dirtyCount,
        twinViewHits: this._stats.twinViewHits,
        twinViewMisses: this._stats.twinViewMisses,
      };
    }
  }

  function attachTextureTwinsToProcessor(processor, options) {
    if (!processor || typeof processor !== 'object') return null;
    const twins =
      options && options.textureTwins && typeof options.textureTwins === 'object'
        ? options.textureTwins
        : new TextureTwinManager(processor.device, {
            retireTexture: processor._retireGpuResourceBound,
          });
    processor._textureTwins = twins;
    processor.textureTwins = twins;
    return twins;
  }

  function destroyTextureTwinsForProcessor(processor) {
    if (!processor || !processor._textureTwins) return;
    if (typeof processor._textureTwins.destroy === 'function') {
      try {
        processor._textureTwins.destroy();
      } catch (_) {
        // Ignore teardown errors on texture twins.
      }
    }
  }

  function noteClearResultForTextureTwins(processor, textureId, clearResult) {
    if (
      clearResult &&
      clearResult.status === 'cleared' &&
      !clearResult.skippedClean &&
      processor &&
      processor._textureTwins &&
      typeof processor._textureTwins.markTextureWritten === 'function'
    ) {
      processor._textureTwins.markTextureWritten(textureId);
    }
    return clearResult;
  }

  const exportedApi = Object.freeze({
    TextureTwinManager,
    attachTextureTwinsToProcessor,
    destroyTextureTwinsForProcessor,
    noteClearResultForTextureTwins,
    NORM16_FORMATS,
    DEPTH_FORMATS,
    MAX_TWIN_VIEWS_PER_TEXTURE,
    DEPTH_COPY_WGSL,
    FLOAT_TO_DEPTH_COPY_WGSL,
    NORM16_COPY_2D_WGSL,
    NORM16_COPY_3D_WGSL,
    UINT32_TO_FLOAT_COPY_WGSL,
    UINT32_TO_FLOAT_COPY_3D_WGSL,
    STENCIL_TO_FLOAT_COPY_WGSL,
    isNorm16Format,
    norm16Components,
    isDepthFormat,
    isFloatDepthSourceFormat,
    isUint32FloatSourceFormat,
    isStencilFloatSourceFormat,
    getNorm16TwinFormat,
    getDepthTwinFormat,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuTextureTwins = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
