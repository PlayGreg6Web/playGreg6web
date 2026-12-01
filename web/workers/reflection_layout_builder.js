'use strict';

// WebGPU BindGroupLayout merging & conflict diagnostics, single-pass VertexBufferLayout
// fast path, frozen descriptor builders, and bounded LRU layout caches extracted from
// web/workers/reflection_loader.js.
// Dual classic Web Worker (globalThis.PlayGta6ReflectionLayoutBuilder) and Node.js
// CommonJS (module.exports) module with zero steady-state JSON.stringify/Object.keys calls.
(function (root) {
  if (
    root &&
    typeof root === 'object' &&
    root.PlayGta6ReflectionLayoutBuilder &&
    typeof root.PlayGta6ReflectionLayoutBuilder.buildBindGroupLayoutDescriptors === 'function' &&
    (!root.PlayGta6ReflectionParser ||
      root.PlayGta6ReflectionLayoutBuilder.TRUSTED_LAYOUT_ENTRIES ===
        root.PlayGta6ReflectionParser.TRUSTED_LAYOUT_ENTRIES)
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6ReflectionLayoutBuilder;
    }
    return;
  }

  function resolveParserModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6ReflectionParser) {
      return globalThis.PlayGta6ReflectionParser;
    }
    if (root && root.PlayGta6ReflectionParser) {
      return root.PlayGta6ReflectionParser;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./reflection_parser.js');
        if (typeof globalThis !== 'undefined' && globalThis.PlayGta6ReflectionParser) {
          return globalThis.PlayGta6ReflectionParser;
        }
        if (root && root.PlayGta6ReflectionParser) {
          return root.PlayGta6ReflectionParser;
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./reflection_parser.js');
        if (mod) return mod;
      } catch (_err) {
        // Optional sibling CommonJS module unavailable in isolated environments.
      }
    }
    return null;
  }

  const parser = resolveParserModule();

  // Lazy sibling resolver for bind_group_layout_guards.js so loading reflection_layout_builder.js
  // never triggers unexpected importScripts() calls during module initialization.
  let cachedLayoutGuards = null;
  function resolveLayoutGuards() {
    if (cachedLayoutGuards !== null) {
      return cachedLayoutGuards;
    }
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) {
      cachedLayoutGuards = globalThis.PlayGta6BindGroupLayoutGuards;
      return cachedLayoutGuards;
    }
    if (root && root.PlayGta6BindGroupLayoutGuards) {
      cachedLayoutGuards = root.PlayGta6BindGroupLayoutGuards;
      return cachedLayoutGuards;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./bind_group_layout_guards.js');
        if (mod) {
          cachedLayoutGuards = mod;
          return cachedLayoutGuards;
        }
      } catch (_err) {
        // Optional sibling CommonJS module unavailable in isolated environments.
      }
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./bind_group_layout_guards.js');
        if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) {
          cachedLayoutGuards = globalThis.PlayGta6BindGroupLayoutGuards;
          return cachedLayoutGuards;
        }
        if (root && root.PlayGta6BindGroupLayoutGuards) {
          cachedLayoutGuards = root.PlayGta6BindGroupLayoutGuards;
          return cachedLayoutGuards;
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    return null;
  }

  const _scratchStageLimitResult = {
    ok: true,
    stage: null,
    category: null,
    count: 0,
    limit: 0,
    reason: null,
  };

  /**
   * Check built `GPUBindGroupLayoutDescriptor[]` against active `GPUDevice.limits` per-stage caps
   * (`maxStorageBuffersPerShaderStage`, `maxStorageTexturesPerShaderStage`,
   * `maxUniformBuffersPerShaderStage`, `maxSampledTexturesPerShaderStage`,
   * `maxSamplersPerShaderStage`) before calling WebGPU layout/pipeline creation (#2331).
   */
  function checkBindGroupLayoutDescriptorsLimits(descriptors, deviceOrLimits, options = null, out = null) {
    const guards = resolveLayoutGuards();
    if (guards && typeof guards.checkPerStageBindingLimits === 'function') {
      return guards.checkPerStageBindingLimits(descriptors, deviceOrLimits, options, out);
    }
    const target = out || {
      ok: true,
      stage: null,
      category: null,
      count: 0,
      limit: 0,
      reason: null,
    };
    target.ok = true;
    target.stage = null;
    target.category = null;
    target.count = 0;
    target.limit = 0;
    target.reason = null;
    return target;
  }

  /**
   * Validate a texture + view descriptor against a reflected `GPUBindGroupLayoutEntry` for BOTH
   * viewDimension (`1d`/`2d`/`2d-array`/`3d`/`cube`/`cube-array`) and sampleType
   * (`float`/`unfilterable-float`/`uint`/`sint`/`depth`) compatibility (#2401).
   */
  function validateBindGroupLayoutEntryTexture(
    textureInfo,
    viewDesc,
    layoutEntry,
    deviceOrFeatures = null,
    out = null
  ) {
    const guards = resolveLayoutGuards();
    if (guards && typeof guards.evaluateTextureBindingCompatibility === 'function') {
      return guards.evaluateTextureBindingCompatibility(
        textureInfo,
        viewDesc,
        layoutEntry,
        deviceOrFeatures,
        out
      );
    }
    const target = out || {};
    target.fit = 'same';
    target.compatible = true;
    target.useDummy = false;
    target.sampleTypeCompatible = true;
    target.mismatchKind = null;
    return target;
  }

  function applyStageLimitGuardToDescriptors(descriptors, options) {
    if (
      !options ||
      typeof options !== 'object' ||
      (!options.device && !options.limits && options.enforceStageLimits !== true)
    ) {
      return descriptors;
    }
    const deviceOrLimits = options.device || options.limits || null;
    const limitCheck = checkBindGroupLayoutDescriptorsLimits(
      descriptors,
      deviceOrLimits,
      options,
      _scratchStageLimitResult
    );
    if (limitCheck.ok) {
      return descriptors;
    }
    const guards = resolveLayoutGuards();
    if (options.stageLimitTracker && guards && typeof guards.recordStageLimitOverflow === 'function') {
      guards.recordStageLimitOverflow(options.stageLimitTracker, limitCheck);
    }
    if (typeof options.onStageLimitExceeded === 'function') {
      try {
        options.onStageLimitExceeded({
          stage: limitCheck.stage,
          category: limitCheck.category,
          count: limitCheck.count,
          limit: limitCheck.limit,
          reason: limitCheck.reason,
        });
      } catch (_err) {
        // Never allow telemetry hooks to crash layout validation.
      }
    }
    if (options.throwOnStageLimitExceeded === true) {
      throw new ReflectionError(
        `Bind group layout exceeds WebGPU per-stage limit: ${limitCheck.reason}`,
        'STAGE_BINDING_LIMIT_EXCEEDED',
        {
          stage: limitCheck.stage,
          category: limitCheck.category,
          count: limitCheck.count,
          limit: limitCheck.limit,
          reason: limitCheck.reason,
        }
      );
    }
    return null;
  }

  /** Default bounded LRU cache size for immutable GPUBindGroupLayoutDescriptor[] builds. */
  const DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE = 1024;

  /** Default bounded LRU cache size for immutable GPUVertexBufferLayout[] builds. */
  const DEFAULT_VERTEX_LAYOUT_CACHE_SIZE = 1024;

  const MAX_WEBGPU_BIND_GROUPS = parser ? parser.MAX_WEBGPU_BIND_GROUPS : 4;
  const MAX_REFLECTED_GROUPS = parser ? parser.MAX_REFLECTED_GROUPS : 64;
  const RO_PACK_BIND_GROUP = parser ? parser.RO_PACK_BIND_GROUP : 3;
  const RO_PACK_BINDING = parser ? parser.RO_PACK_BINDING : 5;
  const ST_SPILL_BIND_GROUP = parser ? parser.ST_SPILL_BIND_GROUP : 3;
  const ST_SPILL_BINDING = parser ? parser.ST_SPILL_BINDING : 6;
  const U32_MAX = parser ? parser.U32_MAX : 0xffffffff;
  const SHADER_STAGE_BITS = parser
    ? parser.SHADER_STAGE_BITS
    : Object.freeze({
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
      });
  const STAGE_TO_VISIBILITY = parser
    ? parser.STAGE_TO_VISIBILITY
    : Object.freeze({
        vertex: SHADER_STAGE_BITS.VERTEX,
        fragment: SHADER_STAGE_BITS.FRAGMENT,
        compute: SHADER_STAGE_BITS.COMPUTE,
      });
  const VALID_STEP_MODES = parser ? parser.VALID_STEP_MODES : new Set(['vertex', 'instance']);
  const EMPTY_ARRAY = parser ? parser.EMPTY_ARRAY : Object.freeze([]);
  const TRUSTED_LAYOUT_ENTRIES = parser ? parser.TRUSTED_LAYOUT_ENTRIES : new WeakSet();
  const VERTEX_FORMAT_BYTE_SIZES = parser
    ? parser.VERTEX_FORMAT_BYTE_SIZES
    : Object.freeze({
        uint8: 1, uint8x2: 2, uint8x4: 4, sint8: 1, sint8x2: 2, sint8x4: 4,
        unorm8: 1, unorm8x2: 2, unorm8x4: 4, snorm8: 1, snorm8x2: 2, snorm8x4: 4,
        uint16: 2, uint16x2: 4, uint16x4: 8, sint16: 2, sint16x2: 4, sint16x4: 8,
        unorm16: 2, unorm16x2: 4, unorm16x4: 8, snorm16: 2, snorm16x2: 4, snorm16x4: 8,
        float16: 2, float16x2: 4, float16x4: 8, float32: 4, float32x2: 8, float32x3: 12, float32x4: 16,
        uint32: 4, uint32x2: 8, uint32x3: 12, uint32x4: 16, sint32: 4, sint32x2: 8, sint32x3: 12, sint32x4: 16,
        'unorm10-10-10-2': 4, 'unorm8x4-bgra': 4,
      });

  // Reuse exact error classes from reflection_parser.js for strict === / instanceof identity;
  // minimal local fallbacks keep reflection_layout_builder.js loadable in bare isolated VMs.
  const ReflectionError = parser
    ? parser.ReflectionError
    : class ReflectionError extends Error {
        constructor(message, code = 'REFLECTION_ERROR', details = undefined) {
          super(message);
          this.name = 'ReflectionError';
          this.code = code;
          if (details !== undefined) this.details = details;
        }
      };
  const ManifestValidationError = parser
    ? parser.ManifestValidationError
    : class ManifestValidationError extends ReflectionError {
        constructor(message, path = undefined) {
          super(path ? `${path}: ${message}` : message, 'MANIFEST_VALIDATION_ERROR', path ? { path } : undefined);
          this.name = 'ManifestValidationError';
          this.path = path || null;
        }
      };
  const BindingConflictError = parser
    ? parser.BindingConflictError
    : class BindingConflictError extends ReflectionError {
        constructor(group, binding, first, second, reason) {
          const detail = reason ? ` (${reason})` : '';
          super(
            `@group(${group}) @binding(${binding}) has incompatible layouts${detail}`,
            'BINDING_CONFLICT',
            { group, binding, first, second, reason: reason || null }
          );
          this.name = 'BindingConflictError';
          this.group = group;
          this.binding = binding;
          this.first = first;
          this.second = second;
          this.reason = reason || null;
        }
      };
  const VertexLayoutError = parser
    ? parser.VertexLayoutError
    : class VertexLayoutError extends ReflectionError {
        constructor(message, details = undefined) {
          super(message, 'VERTEX_LAYOUT_ERROR', details);
          this.name = 'VertexLayoutError';
        }
      };

  const isPlainObject = parser
    ? parser.isPlainObject
    : function isPlainObject(val) {
        return Boolean(val) && typeof val === 'object' && !Array.isArray(val);
      };
  const isNonNegativeInt = parser
    ? parser.isNonNegativeInt
    : function isNonNegativeInt(val) {
        return typeof val === 'number' && Number.isSafeInteger(val) && val >= 0 && val <= U32_MAX;
      };
  const hasOwn = parser
    ? parser.hasOwn
    : function hasOwn(obj, key) {
        return Object.prototype.hasOwnProperty.call(obj, key);
      };
  const getLayoutMemberKindTag = parser
    ? parser.getLayoutMemberKindTag
    : function getLayoutMemberKindTag(entry) {
        if (entry.buffer !== undefined) return 'buffer';
        if (entry.sampler !== undefined) return 'sampler';
        if (entry.texture !== undefined) return 'texture';
        if (entry.storageTexture !== undefined) return 'storageTexture';
        if (entry.externalTexture !== undefined) return 'externalTexture';
        return null;
      };
  const serializeLayoutMemberJson = parser
    ? parser.serializeLayoutMemberJson
    : function serializeLayoutMemberJson(entry) {
        if (entry.buffer) return '"buffer":{}';
        if (entry.sampler) return '"sampler":{}';
        if (entry.texture) return '"texture":{}';
        if (entry.storageTexture) return '"storageTexture":{}';
        if (entry.externalTexture) return '"externalTexture":{}';
        return '"unknown":{}';
      };
  const cloneLayoutEntry = parser
    ? parser.cloneLayoutEntry
    : function cloneLayoutEntry(entry) {
        const out = { binding: entry.binding, visibility: entry.visibility };
        if (entry.buffer) {
          out.buffer = {
            type: entry.buffer.type,
            hasDynamicOffset: Boolean(entry.buffer.hasDynamicOffset),
            minBindingSize: entry.buffer.minBindingSize,
          };
        } else if (entry.sampler) {
          out.sampler = { type: entry.sampler.type };
        } else if (entry.texture) {
          out.texture = {
            sampleType: entry.texture.sampleType,
            viewDimension: entry.texture.viewDimension,
            multisampled: Boolean(entry.texture.multisampled),
          };
        } else if (entry.storageTexture) {
          out.storageTexture = {
            access: entry.storageTexture.access,
            format: entry.storageTexture.format,
            viewDimension: entry.storageTexture.viewDimension,
          };
        } else if (entry.externalTexture) {
          out.externalTexture = {};
        }
        return out;
      };
  const validateStageName = parser
    ? parser.validateStageName
    : function validateStageName(rawStage, path) {
        if (rawStage === 'vertex' || rawStage === 'fragment' || rawStage === 'compute') return rawStage;
        if (typeof rawStage !== 'string') throw new ManifestValidationError('stage must be a string', path);
        const lower = rawStage.trim().toLowerCase();
        if (!hasOwn(STAGE_TO_VISIBILITY, lower)) throw new ManifestValidationError('unsupported shader stage', path);
        return lower;
      };
  const normalizeLayoutEntry = parser
    ? parser.normalizeLayoutEntry
    : function normalizeLayoutEntry(raw, path, fallbackVisibility) {
        const live =
          (typeof globalThis !== 'undefined' && globalThis.PlayGta6ReflectionParser) ||
          (root && root.PlayGta6ReflectionParser) ||
          null;
        if (live && typeof live.normalizeLayoutEntry === 'function') {
          return live.normalizeLayoutEntry(raw, path, fallbackVisibility);
        }
        if (!isPlainObject(raw) || !isNonNegativeInt(raw.binding)) {
          throw new ManifestValidationError('invalid layout entry', path);
        }
        const cloned = cloneLayoutEntry(raw);
        if (cloned.visibility === undefined && fallbackVisibility !== undefined) {
          cloned.visibility = fallbackVisibility;
        }
        return cloned;
      };

  // ---------------------------------------------------------------------------
  // Bounded LRU Layout Cache & Deep-Freeze Descriptor Helpers
  // ---------------------------------------------------------------------------

  function lruMapGet(map, key) {
    const val = map.get(key);
    if (val === undefined) {
      return undefined;
    }
    if (map.size > 1) {
      map.delete(key);
      map.set(key, val);
    }
    return val;
  }

  function lruMapSet(map, key, value, maxSize) {
    if (maxSize <= 0) {
      return;
    }
    if (map.has(key)) {
      map.delete(key);
    } else if (map.size >= maxSize) {
      const oldestKey = map.keys().next().value;
      map.delete(oldestKey);
    }
    map.set(key, value);
  }

  const EMPTY_GROUP_DESCRIPTOR = Object.freeze({ entries: EMPTY_ARRAY });
  const FAST_BINDING_SLOTS = 32;

  function reflectionHasRoPack(refl) {
    if (!refl) return false;
    if (refl.hasRoPack === true || refl.has_ro_pack === true) return true;
    const rp = refl.roPack !== undefined ? refl.roPack : refl.ro_pack;
    return isPlainObject(rp) && Array.isArray(rp.entries) && rp.entries.length > 0;
  }

  function reflectionHasStSpill(refl) {
    if (!refl) return false;
    if (refl.hasStSpill === true || refl.has_st_spill === true) return true;
    const sp = refl.stSpill !== undefined ? refl.stSpill : refl.st_spill;
    return isPlainObject(sp) && Array.isArray(sp.entries) && sp.entries.length > 0;
  }

  function isRawRoPackBinding(raw) {
    return (
      isPlainObject(raw) &&
      isPlainObject(raw.source) &&
      (raw.source.ro_pack === true || raw.source.kind === 'ro_pack')
    );
  }

  function isRawStSpillBinding(raw) {
    return (
      isPlainObject(raw) &&
      isPlainObject(raw.source) &&
      (raw.source.st_spill === true || raw.source.kind === 'st_spill')
    );
  }

  function groupEntriesHasBufferBinding(entries, binding, bufferType) {
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      if (e && e.binding === binding && e.buffer && e.buffer.type === bufferType) {
        return true;
      }
    }
    return false;
  }

  function deepFreezeBindGroupLayoutDescriptors(descriptors) {
    if (descriptors.length === 0) {
      return EMPTY_ARRAY;
    }
    for (let g = 0; g < descriptors.length; g += 1) {
      const desc = descriptors[g];
      if (Object.isFrozen(desc)) {
        continue;
      }
      const entries = desc.entries;
      if (entries.length === 0) {
        descriptors[g] = EMPTY_GROUP_DESCRIPTOR;
        continue;
      }
      if (!Object.isFrozen(entries)) {
        for (let i = 0; i < entries.length; i += 1) {
          const entry = entries[i];
          if (Object.isFrozen(entry)) {
            continue;
          }
          if (entry.buffer) Object.freeze(entry.buffer);
          else if (entry.sampler) Object.freeze(entry.sampler);
          else if (entry.texture) Object.freeze(entry.texture);
          else if (entry.storageTexture) Object.freeze(entry.storageTexture);
          else if (entry.externalTexture) Object.freeze(entry.externalTexture);
          Object.freeze(entry);
        }
        Object.freeze(entries);
      }
      Object.freeze(desc);
    }
    return Object.freeze(descriptors);
  }

  function deepFreezeVertexBufferLayouts(layouts) {
    if (layouts.length === 0) {
      return EMPTY_ARRAY;
    }
    for (let i = 0; i < layouts.length; i += 1) {
      const layout = layouts[i];
      const attrs = layout.attributes;
      for (let j = 0; j < attrs.length; j += 1) {
        Object.freeze(attrs[j]);
      }
      Object.freeze(attrs);
      Object.freeze(layout);
    }
    return Object.freeze(layouts);
  }

  /**
   * Build an order-independent cache key for registered stage reflections when caching
   * immutable `GPUBindGroupLayoutDescriptor[]` builds in a bounded LRU map.
   * Returns `null` if any reflection is ad-hoc/unregistered.
   */
  function buildBindGroupLayoutCacheKey(resolved, shadersByHash, maxBindGroups, requireLayoutComplete) {
    const len = resolved.length;
    if (len === 0) {
      return null;
    }
    for (let i = 0; i < len; i += 1) {
      const r = resolved[i];
      if (
        !r ||
        typeof r.hash !== 'bigint' ||
        typeof r.hashHex !== 'string' ||
        shadersByHash.get(r.hash) !== r
      ) {
        return null;
      }
    }
    const prefix = `${maxBindGroups}|${requireLayoutComplete ? 1 : 0}|`;
    if (len === 1) {
      return prefix + resolved[0].hashHex;
    }
    if (len === 2) {
      const h0 = resolved[0].hashHex;
      const h1 = resolved[1].hashHex;
      return h0 <= h1 ? `${prefix}${h0}+${h1}` : `${prefix}${h1}+${h0}`;
    }
    const hashes = new Array(len);
    for (let i = 0; i < len; i += 1) {
      hashes[i] = resolved[i].hashHex;
    }
    hashes.sort();
    return prefix + hashes.join('+');
  }

  function buildVertexLayoutCacheKey(target, strideOrOptions, extraOptions) {
    let explicitStride;
    let opts = null;
    if (typeof strideOrOptions === 'number') {
      if (!Number.isInteger(strideOrOptions) || strideOrOptions < 0) return null;
      explicitStride = strideOrOptions;
      opts = isPlainObject(extraOptions) ? extraOptions : null;
    } else if (isPlainObject(strideOrOptions)) {
      opts = strideOrOptions;
      explicitStride = opts.stride;
      if (explicitStride !== undefined && (!Number.isInteger(explicitStride) || explicitStride < 0)) {
        return null;
      }
    } else if (strideOrOptions !== undefined && strideOrOptions !== null) {
      return null;
    }

    const stepMode = opts && opts.stepMode !== undefined ? opts.stepMode : 'vertex';
    if (typeof stepMode !== 'string' || !VALID_STEP_MODES.has(stepMode)) {
      return null;
    }

    const formatOverrides = opts && isPlainObject(opts.formatOverrides) ? opts.formatOverrides : null;
    const attributeOffsets = opts && isPlainObject(opts.attributeOffsets) ? opts.attributeOffsets : null;
    const strideToken = explicitStride === undefined ? '' : String(explicitStride);

    if (formatOverrides === null && attributeOffsets === null) {
      return `${target.hashHex}|${strideToken}|${stepMode}`;
    }

    const rawInputs = Array.isArray(target.vertexInputs)
      ? target.vertexInputs
      : Array.isArray(target.vertex_inputs)
        ? target.vertex_inputs
        : null;
    if (rawInputs === null) {
      return null;
    }

    let key = `${target.hashHex}|${strideToken}|${stepMode}|f:`;
    if (formatOverrides !== null) {
      for (let i = 0; i < rawInputs.length; i += 1) {
        const item = rawInputs[i];
        if (!isPlainObject(item)) return null;
        const loc = item.location !== undefined ? item.location : item.shaderLocation;
        if (!isNonNegativeInt(loc)) return null;
        if (hasOwn(formatOverrides, loc)) {
          const fmt = formatOverrides[loc];
          if (typeof fmt !== 'string' || !hasOwn(VERTEX_FORMAT_BYTE_SIZES, fmt)) {
            return null;
          }
          key += `${loc}=${fmt},`;
        }
      }
    }
    key += '|o:';
    if (attributeOffsets !== null) {
      for (let i = 0; i < rawInputs.length; i += 1) {
        const item = rawInputs[i];
        if (!isPlainObject(item)) return null;
        const loc = item.location !== undefined ? item.location : item.shaderLocation;
        if (!isNonNegativeInt(loc)) return null;
        if (hasOwn(attributeOffsets, loc)) {
          const off = attributeOffsets[loc];
          if (!isNonNegativeInt(off)) {
            return null;
          }
          key += `${loc}=${off},`;
        }
      }
    }
    return key;
  }

  // ---------------------------------------------------------------------------
  // Multi-Stage BindGroupLayout Merging (matching shaders/src/reflect.rs)
  // ---------------------------------------------------------------------------

  /**
   * Merge `incoming` into an owned cloned `GPUBindGroupLayoutEntry` `target` in place,
   * following the exact rules of `merge_layouts` in `shaders/src/reflect.rs`.
   * Returns `null` on success, or the conflict reason string without mutating `target`.
   */
  function mergeLayoutEntriesInto(target, incoming) {
    const existingKind = getLayoutMemberKindTag(target);
    const incomingKind = getLayoutMemberKindTag(incoming);

    if (existingKind !== incomingKind) {
      return `resource kind mismatch: ${existingKind} vs ${incomingKind}`;
    }

    if (existingKind === 'buffer') {
      const a = target.buffer;
      const b = incoming.buffer;
      if (a.type !== b.type) {
        return `buffer type mismatch: ${a.type} vs ${b.type}`;
      }
      if (Boolean(a.hasDynamicOffset) !== Boolean(b.hasDynamicOffset)) {
        return `buffer hasDynamicOffset mismatch: ${Boolean(a.hasDynamicOffset)} vs ${Boolean(b.hasDynamicOffset)}`;
      }
      target.visibility |= incoming.visibility;
      const bMin = b.minBindingSize || 0;
      if (bMin > (a.minBindingSize || 0)) {
        a.minBindingSize = bMin;
      }
      return null;
    }

    if (existingKind === 'sampler') {
      if (target.sampler.type !== incoming.sampler.type) {
        return `sampler type mismatch: ${target.sampler.type} vs ${incoming.sampler.type}`;
      }
      target.visibility |= incoming.visibility;
      return null;
    }

    if (existingKind === 'texture') {
      const a = target.texture;
      const b = incoming.texture;
      if (a.viewDimension !== b.viewDimension) {
        return `texture viewDimension mismatch: ${a.viewDimension} vs ${b.viewDimension}`;
      }
      if (Boolean(a.multisampled) !== Boolean(b.multisampled)) {
        return `texture multisampled mismatch: ${Boolean(a.multisampled)} vs ${Boolean(b.multisampled)}`;
      }
      if (a.sampleType !== b.sampleType) {
        const floatPair =
          (a.sampleType === 'float' && b.sampleType === 'unfilterable-float') ||
          (a.sampleType === 'unfilterable-float' && b.sampleType === 'float');
        if (!floatPair) {
          return `texture sampleType mismatch: ${a.sampleType} vs ${b.sampleType}`;
        }
        a.sampleType = 'float';
      }
      target.visibility |= incoming.visibility;
      return null;
    }

    if (existingKind === 'storageTexture') {
      const a = target.storageTexture;
      const b = incoming.storageTexture;
      if (a.access !== b.access || a.format !== b.format || a.viewDimension !== b.viewDimension) {
        return `storageTexture mismatch: (${a.access}, ${a.format}, ${a.viewDimension}) vs (${b.access}, ${b.format}, ${b.viewDimension})`;
      }
      target.visibility |= incoming.visibility;
      return null;
    }

    if (existingKind === 'externalTexture') {
      target.visibility |= incoming.visibility;
      return null;
    }

    return `unsupported layout entry kind: ${existingKind}`;
  }

  function findReflectionBindingName(reflection, group, binding) {
    const bindings = reflection && reflection.bindings;
    if (!Array.isArray(bindings)) {
      return null;
    }
    for (let i = 0; i < bindings.length; i += 1) {
      const b = bindings[i];
      if (b && b.group === group && b.binding === binding && typeof b.name === 'string') {
        return b.name;
      }
    }
    return null;
  }

  /**
   * Lazily build a BindingConflictError side descriptor only when a merge conflict actually occurs.
   */
  function buildBindingConflictSide(reflection, stage, entryPoint, group, entry, explicitName, hasExplicitName) {
    const name = hasExplicitName
      ? explicitName
      : findReflectionBindingName(reflection, group, entry.binding);
    return {
      stage: stage || 'unknown',
      entryPoint,
      name,
      layoutJson: serializeLayoutMemberJson(entry),
    };
  }

  /**
   * Lazily scan reflections `0..conflictReflIdx` ONLY when a binding conflict occurs,
   * eliminating per-binding wrapper object allocations on the 99.99% conflict-free hot path.
   */
  function findFirstBindingConflictSide(list, conflictReflIdx, group, binding, curBglIdx, curEntryIdx, curBindingIdx) {
    for (let k = 0; k <= conflictReflIdx; k += 1) {
      const r = list[k];
      const rStage = typeof r.stage === 'string' ? validateStageName(r.stage, 'reflection.stage') : null;
      const rDefaultVis =
        typeof r.visibility === 'number'
          ? r.visibility
          : rStage
            ? STAGE_TO_VISIBILITY[rStage]
            : undefined;
      const rEntryPoint = r.entryPoint || r.entry_point || r.name || '<unnamed>';

      if (Array.isArray(r.bindGroupLayouts)) {
        const bgls = r.bindGroupLayouts;
        for (let idx = 0; idx < bgls.length; idx += 1) {
          const bgl = bgls[idx];
          if (!bgl) continue;
          const g = isNonNegativeInt(bgl.group) ? bgl.group : idx;
          if (g !== group) continue;
          const rawEntries = Array.isArray(bgl.entries) ? bgl.entries : EMPTY_ARRAY;
          for (let j = 0; j < rawEntries.length; j += 1) {
            if (k === conflictReflIdx && idx === curBglIdx && j === curEntryIdx) {
              return null;
            }
            const rawEntry = rawEntries[j];
            if (rawEntry && rawEntry.binding === binding) {
              const entry = TRUSTED_LAYOUT_ENTRIES.has(rawEntry)
                ? rawEntry
                : normalizeLayoutEntry(
                    rawEntry,
                    `reflection(${rEntryPoint}).bindGroupLayouts[${g}].entries[${j}]`,
                    rDefaultVis
                  );
              return buildBindingConflictSide(r, rStage, rEntryPoint, group, entry, null, false);
            }
          }
        }
      } else if (Array.isArray(r.bindings)) {
        const rawBindings = r.bindings;
        for (let bIdx = 0; bIdx < rawBindings.length; bIdx += 1) {
          if (k === conflictReflIdx && bIdx === curBindingIdx) {
            return null;
          }
          const raw = rawBindings[bIdx];
          if (!isPlainObject(raw) || raw.in_layout === false || raw.inLayout === false) continue;
          const g = raw.group !== undefined ? raw.group : 0;
          if (g !== group) continue;
          const source = isPlainObject(raw.layoutEntry) ? raw.layoutEntry : raw;
          if (source && source.binding === binding) {
            const entry = TRUSTED_LAYOUT_ENTRIES.has(source)
              ? source
              : normalizeLayoutEntry(
                  source,
                  `reflection(${rEntryPoint}).bindings[${bIdx}]`,
                  rDefaultVis
                );
            const explicitName = typeof raw.name === 'string' ? raw.name : null;
            return buildBindingConflictSide(r, rStage, rEntryPoint, group, entry, explicitName, true);
          }
        }
      }
    }
    return null;
  }

  /**
   * Merge one or more shader reflection objects into WebGPU `GPUBindGroupLayoutDescriptor[]`,
   * ordered densely by group (`0..maxGroup`, within `0..maxBindGroups-1`) with entries
   * sorted ascending by `binding`.
   *
   * @param {Array<object> | object} reflections
   * @param {{ maxBindGroups?: number, requireLayoutComplete?: boolean, freeze?: boolean }} [options]
   * @returns {Array<{ entries: Array<object> }>}
   */
  function buildBindGroupLayoutDescriptors(reflections, options = {}) {
    const list = Array.isArray(reflections)
      ? reflections
      : reflections && typeof reflections[Symbol.iterator] === 'function' && typeof reflections !== 'string'
        ? Array.from(reflections)
        : [reflections];

    const maxBindGroups =
      options.maxBindGroups !== undefined ? options.maxBindGroups : MAX_WEBGPU_BIND_GROUPS;
    if (!Number.isInteger(maxBindGroups) || maxBindGroups < 1 || maxBindGroups > MAX_REFLECTED_GROUPS) {
      throw new RangeError(
        `maxBindGroups must be an integer in 1..${MAX_REFLECTED_GROUPS}, got ${maxBindGroups}`
      );
    }

    const requireLayoutComplete = Boolean(options.requireLayoutComplete);
    const freezeMode = Boolean(options.freeze);

    // Fast path: single stage with pre-validated trusted bindGroupLayouts (common for compute
    // shaders & single-stage probes): skips dense slot tables, Maps, and conflict wrappers.
    if (list.length === 1) {
      const refl = list[0];
      if (!isPlainObject(refl)) {
        throw new TypeError('Shader reflection at index 0 must be an object');
      }
      if (requireLayoutComplete && (refl.layoutComplete === false || refl.layout_complete === false)) {
        const label = refl.hashHex || refl.entryPoint || refl.entry_point || '#0';
        throw new ReflectionError(
          `Shader reflection ${label} has layout_complete=false and requires offline lowering before creating a WebGPU layout`,
          'INCOMPLETE_LAYOUT',
          { shader: label, requiresLowering: refl.requiresLowering || refl.requires_lowering || [] }
        );
      }
      if (typeof refl.stage === 'string') {
        validateStageName(refl.stage, 'reflection.stage');
      }
      if (Array.isArray(refl.bindGroupLayouts)) {
        const bgls = refl.bindGroupLayouts;
        let canFastPath = true;
        let maxGroupSeen = -1;
        for (let idx = 0; idx < bgls.length; idx += 1) {
          const bgl = bgls[idx];
          if (!bgl) continue;
          const group = isNonNegativeInt(bgl.group) ? bgl.group : idx;
          if (group !== idx) {
            canFastPath = false;
            break;
          }
          const rawEntries = Array.isArray(bgl.entries) ? bgl.entries : EMPTY_ARRAY;
          if (rawEntries.length > 0) {
            if (group >= maxBindGroups) {
              throw new ReflectionError(
                `Bind group index ${group} exceeds WebGPU maxBindGroups limit (${maxBindGroups}, valid range 0..${maxBindGroups - 1})`,
                'GROUP_INDEX_OUT_OF_RANGE',
                { group, maxBindGroups }
              );
            }
            if (group > maxGroupSeen) {
              maxGroupSeen = group;
            }
            let prevB = -1;
            for (let j = 0; j < rawEntries.length; j += 1) {
              const e = rawEntries[j];
              if (!TRUSTED_LAYOUT_ENTRIES.has(e) || e.binding <= prevB) {
                canFastPath = false;
                break;
              }
              prevB = e.binding;
            }
            if (!canFastPath) break;
          }
        }
        if (canFastPath) {
          const needsRoPack = reflectionHasRoPack(refl);
          const needsStSpill = reflectionHasStSpill(refl);
          if (needsRoPack) {
            const g3 = bgls[RO_PACK_BIND_GROUP];
            const g3Entries = g3 && Array.isArray(g3.entries) ? g3.entries : EMPTY_ARRAY;
            if (!groupEntriesHasBufferBinding(g3Entries, RO_PACK_BINDING, 'read-only-storage')) {
              canFastPath = false;
            }
          }
          if (canFastPath && needsStSpill) {
            const g3 = bgls[ST_SPILL_BIND_GROUP];
            const g3Entries = g3 && Array.isArray(g3.entries) ? g3.entries : EMPTY_ARRAY;
            if (!groupEntriesHasBufferBinding(g3Entries, ST_SPILL_BINDING, 'storage')) {
              canFastPath = false;
            }
          }
        }
        if (canFastPath) {
          if (maxGroupSeen < 0) {
            return freezeMode ? EMPTY_ARRAY : [];
          }
          const descriptors = new Array(maxGroupSeen + 1);
          for (let g = 0; g <= maxGroupSeen; g += 1) {
            const bgl = bgls[g];
            const rawEntries = bgl && Array.isArray(bgl.entries) ? bgl.entries : EMPTY_ARRAY;
            const len = rawEntries.length;
            if (len === 0) {
              descriptors[g] = freezeMode ? EMPTY_GROUP_DESCRIPTOR : { entries: [] };
            } else if (freezeMode && Object.isFrozen(rawEntries)) {
              descriptors[g] = Object.freeze({ entries: rawEntries });
            } else if (freezeMode) {
              const copied = rawEntries.slice();
              Object.freeze(copied);
              descriptors[g] = Object.freeze({ entries: copied });
            } else {
              const cloned = new Array(len);
              for (let j = 0; j < len; j += 1) {
                cloned[j] = cloneLayoutEntry(rawEntries[j]);
              }
              descriptors[g] = { entries: cloned };
            }
          }
          const builtFast = freezeMode ? Object.freeze(descriptors) : descriptors;
          return applyStageLimitGuardToDescriptors(builtFast, options);
        }
      }
    }

    // Per-group dense slot tables for binding < 32 (zero Map / zero sort on 99.9% of shaders),
    // with overflow Maps only for binding >= 32.
    const denseSlots = new Array(maxBindGroups);
    const denseMaxBinding = new Int32Array(maxBindGroups);
    denseMaxBinding.fill(-1);
    const denseCounts = new Int32Array(maxBindGroups);
    const overflowMaps = new Array(maxBindGroups);
    let maxGroupSeen = -1;

    for (let i = 0; i < list.length; i += 1) {
      const refl = list[i];
      if (!isPlainObject(refl)) {
        throw new TypeError(`Shader reflection at index ${i} must be an object`);
      }
      if (requireLayoutComplete && (refl.layoutComplete === false || refl.layout_complete === false)) {
        const label = refl.hashHex || refl.entryPoint || refl.entry_point || `#${i}`;
        throw new ReflectionError(
          `Shader reflection ${label} has layout_complete=false and requires offline lowering before creating a WebGPU layout`,
          'INCOMPLETE_LAYOUT',
          { shader: label, requiresLowering: refl.requiresLowering || refl.requires_lowering || [] }
        );
      }

      const stage =
        typeof refl.stage === 'string'
          ? validateStageName(refl.stage, 'reflection.stage')
          : null;
      const defaultVisibility =
        typeof refl.visibility === 'number'
          ? refl.visibility
          : stage
            ? STAGE_TO_VISIBILITY[stage]
            : undefined;
      const entryPoint =
        refl.entryPoint || refl.entry_point || refl.name || '<unnamed>';

      if (Array.isArray(refl.bindGroupLayouts)) {
        const bgls = refl.bindGroupLayouts;
        for (let idx = 0; idx < bgls.length; idx += 1) {
          const bgl = bgls[idx];
          if (!bgl) continue;
          const group = isNonNegativeInt(bgl.group) ? bgl.group : idx;
          const rawEntries = Array.isArray(bgl.entries) ? bgl.entries : EMPTY_ARRAY;
          for (let j = 0; j < rawEntries.length; j += 1) {
            const rawEntry = rawEntries[j];
            const isTrusted = TRUSTED_LAYOUT_ENTRIES.has(rawEntry);
            const entry = isTrusted
              ? rawEntry
              : normalizeLayoutEntry(
                  rawEntry,
                  `reflection(${entryPoint}).bindGroupLayouts[${group}].entries[${j}]`,
                  defaultVisibility
                );
            if (group >= maxBindGroups) {
              throw new ReflectionError(
                `Bind group index ${group} exceeds WebGPU maxBindGroups limit (${maxBindGroups}, valid range 0..${maxBindGroups - 1})`,
                'GROUP_INDEX_OUT_OF_RANGE',
                { group, maxBindGroups }
              );
            }
            if (group > maxGroupSeen) {
              maxGroupSeen = group;
            }
            const bSlot = entry.binding;
            if (bSlot < FAST_BINDING_SLOTS) {
              let slots = denseSlots[group];
              if (slots === undefined) {
                slots = new Array(FAST_BINDING_SLOTS);
                denseSlots[group] = slots;
              }
              let existing = slots[bSlot];
              if (existing === undefined) {
                slots[bSlot] = freezeMode && isTrusted ? entry : cloneLayoutEntry(entry);
                denseCounts[group] += 1;
                if (bSlot > denseMaxBinding[group]) {
                  denseMaxBinding[group] = bSlot;
                }
              } else if (existing !== entry) {
                if (freezeMode && TRUSTED_LAYOUT_ENTRIES.has(existing)) {
                  existing = cloneLayoutEntry(existing);
                  slots[bSlot] = existing;
                }
                const reason = mergeLayoutEntriesInto(existing, entry);
                if (reason !== null) {
                  const firstSide = findFirstBindingConflictSide(list, i, group, bSlot, idx, j, -1);
                  const secondSide = buildBindingConflictSide(refl, stage, entryPoint, group, entry, null, false);
                  throw new BindingConflictError(group, bSlot, firstSide, secondSide, reason);
                }
              }
            } else {
              let ovMap = overflowMaps[group];
              if (ovMap === undefined) {
                ovMap = new Map();
                overflowMaps[group] = ovMap;
              }
              let existing = ovMap.get(bSlot);
              if (existing === undefined) {
                ovMap.set(bSlot, freezeMode && isTrusted ? entry : cloneLayoutEntry(entry));
              } else if (existing !== entry) {
                if (freezeMode && TRUSTED_LAYOUT_ENTRIES.has(existing)) {
                  existing = cloneLayoutEntry(existing);
                  ovMap.set(bSlot, existing);
                }
                const reason = mergeLayoutEntriesInto(existing, entry);
                if (reason !== null) {
                  const firstSide = findFirstBindingConflictSide(list, i, group, bSlot, idx, j, -1);
                  const secondSide = buildBindingConflictSide(refl, stage, entryPoint, group, entry, null, false);
                  throw new BindingConflictError(group, bSlot, firstSide, secondSide, reason);
                }
              }
            }
          }
        }
      } else if (Array.isArray(refl.bindings)) {
        const rawBindings = refl.bindings;
        for (let bIdx = 0; bIdx < rawBindings.length; bIdx += 1) {
          const raw = rawBindings[bIdx];
          if (!isPlainObject(raw)) {
            throw new ManifestValidationError('binding item must be an object', `bindings[${bIdx}]`);
          }
          if (raw.in_layout === false || raw.inLayout === false) {
            continue;
          }
          const group = raw.group !== undefined ? raw.group : 0;
          if (!isNonNegativeInt(group)) {
            throw new ManifestValidationError(
              `invalid group ${JSON.stringify(group)}`,
              `bindings[${bIdx}].group`
            );
          }
          const source = isPlainObject(raw.layoutEntry) ? raw.layoutEntry : raw;
          const isTrusted = TRUSTED_LAYOUT_ENTRIES.has(source);
          let entry;
          if (isTrusted) {
            entry = source;
          } else if (
            source === raw &&
            source.buffer === undefined &&
            source.sampler === undefined &&
            source.texture === undefined &&
            source.storageTexture === undefined &&
            source.storage_texture === undefined &&
            source.externalTexture === undefined &&
            source.external_texture === undefined &&
            (isRawRoPackBinding(raw) || isRawStSpillBinding(raw))
          ) {
            const isRoPack = isRawRoPackBinding(raw);
            const rawVis = raw.visibility !== undefined ? raw.visibility : defaultVisibility;
            const minSize =
              raw.min_binding_size_bytes !== undefined && raw.min_binding_size_bytes !== null
                ? raw.min_binding_size_bytes
                : raw.minBindingSizeBytes !== undefined && raw.minBindingSizeBytes !== null
                  ? raw.minBindingSizeBytes
                  : 0;
            entry = {
              binding: raw.binding !== undefined ? raw.binding : isRoPack ? RO_PACK_BINDING : ST_SPILL_BINDING,
              visibility:
                rawVis !== undefined
                  ? rawVis
                  : SHADER_STAGE_BITS.VERTEX | SHADER_STAGE_BITS.FRAGMENT | SHADER_STAGE_BITS.COMPUTE,
              buffer: {
                type: isRoPack ? 'read-only-storage' : 'storage',
                hasDynamicOffset: false,
                minBindingSize: minSize,
              },
            };
          } else {
            entry = normalizeLayoutEntry(
              source,
              `reflection(${entryPoint}).bindings[${bIdx}]`,
              defaultVisibility
            );
          }
          if (group >= maxBindGroups) {
            throw new ReflectionError(
              `Bind group index ${group} exceeds WebGPU maxBindGroups limit (${maxBindGroups}, valid range 0..${maxBindGroups - 1})`,
              'GROUP_INDEX_OUT_OF_RANGE',
              { group, maxBindGroups }
            );
          }
          if (group > maxGroupSeen) {
            maxGroupSeen = group;
          }
          const bSlot = entry.binding;
          if (bSlot < FAST_BINDING_SLOTS) {
            let slots = denseSlots[group];
            if (slots === undefined) {
              slots = new Array(FAST_BINDING_SLOTS);
              denseSlots[group] = slots;
            }
            let existing = slots[bSlot];
            if (existing === undefined) {
              slots[bSlot] = freezeMode && isTrusted ? entry : cloneLayoutEntry(entry);
              denseCounts[group] += 1;
              if (bSlot > denseMaxBinding[group]) {
                denseMaxBinding[group] = bSlot;
              }
            } else if (existing !== entry) {
              if (freezeMode && TRUSTED_LAYOUT_ENTRIES.has(existing)) {
                existing = cloneLayoutEntry(existing);
                slots[bSlot] = existing;
              }
              const reason = mergeLayoutEntriesInto(existing, entry);
              if (reason !== null) {
                const firstSide = findFirstBindingConflictSide(list, i, group, bSlot, -1, -1, bIdx);
                const explicitName = typeof raw.name === 'string' ? raw.name : null;
                const secondSide = buildBindingConflictSide(refl, stage, entryPoint, group, entry, explicitName, true);
                throw new BindingConflictError(group, bSlot, firstSide, secondSide, reason);
              }
            }
          } else {
            let ovMap = overflowMaps[group];
            if (ovMap === undefined) {
              ovMap = new Map();
              overflowMaps[group] = ovMap;
            }
            let existing = ovMap.get(bSlot);
            if (existing === undefined) {
              ovMap.set(bSlot, freezeMode && isTrusted ? entry : cloneLayoutEntry(entry));
            } else if (existing !== entry) {
              if (freezeMode && TRUSTED_LAYOUT_ENTRIES.has(existing)) {
                existing = cloneLayoutEntry(existing);
                ovMap.set(bSlot, existing);
              }
              const reason = mergeLayoutEntriesInto(existing, entry);
              if (reason !== null) {
                const firstSide = findFirstBindingConflictSide(list, i, group, bSlot, -1, -1, bIdx);
                const explicitName = typeof raw.name === 'string' ? raw.name : null;
                const secondSide = buildBindingConflictSide(refl, stage, entryPoint, group, entry, explicitName, true);
                throw new BindingConflictError(group, bSlot, firstSide, secondSide, reason);
              }
            }
          }
        }
      } else {
        throw new ManifestValidationError(
          `shader reflection '${entryPoint}' has neither bindGroupLayouts nor bindings`
        );
      }

      // Include runtime-owned group 3 ro_pack (@binding(5) read-only-storage) and
      // st_spill (@binding(6) storage) buffer entries whenever declared on the stage,
      // coexisting cleanly with rt_arena bindings 16..21 and multi-stage visibility OR-ing.
      const synthHasRoPack = reflectionHasRoPack(refl);
      const synthHasStSpill = reflectionHasStSpill(refl);
      if (synthHasRoPack || synthHasStSpill) {
        const synthVis =
          defaultVisibility !== undefined
            ? defaultVisibility
            : SHADER_STAGE_BITS.VERTEX | SHADER_STAGE_BITS.FRAGMENT | SHADER_STAGE_BITS.COMPUTE;
        for (let pass = 0; pass < 2; pass += 1) {
          const isRoPass = pass === 0;
          if (isRoPass ? !synthHasRoPack : !synthHasStSpill) continue;
          const g = isRoPass ? RO_PACK_BIND_GROUP : ST_SPILL_BIND_GROUP;
          const bSlot = isRoPass ? RO_PACK_BINDING : ST_SPILL_BINDING;
          const bufType = isRoPass ? 'read-only-storage' : 'storage';
          if (g >= maxBindGroups) {
            throw new ReflectionError(
              `Bind group index ${g} exceeds WebGPU maxBindGroups limit (${maxBindGroups}, valid range 0..${maxBindGroups - 1})`,
              'GROUP_INDEX_OUT_OF_RANGE',
              { group: g, maxBindGroups }
            );
          }
          if (g > maxGroupSeen) {
            maxGroupSeen = g;
          }
          let slots = denseSlots[g];
          if (slots === undefined) {
            slots = new Array(FAST_BINDING_SLOTS);
            denseSlots[g] = slots;
          }
          const synthEntry = {
            binding: bSlot,
            visibility: synthVis,
            buffer: {
              type: bufType,
              hasDynamicOffset: false,
              minBindingSize: 0,
            },
          };
          let existing = slots[bSlot];
          if (existing === undefined) {
            slots[bSlot] = synthEntry;
            denseCounts[g] += 1;
            if (bSlot > denseMaxBinding[g]) {
              denseMaxBinding[g] = bSlot;
            }
          } else {
            if (freezeMode && TRUSTED_LAYOUT_ENTRIES.has(existing)) {
              existing = cloneLayoutEntry(existing);
              slots[bSlot] = existing;
            }
            const reason = mergeLayoutEntriesInto(existing, synthEntry);
            if (reason !== null) {
              const firstSide = findFirstBindingConflictSide(list, i, g, bSlot, -1, -1, -1);
              const secondSide = buildBindingConflictSide(
                refl,
                stage,
                entryPoint,
                g,
                synthEntry,
                isRoPass ? 'pg6_ro_pack' : 'pg6_st_spill',
                true
              );
              throw new BindingConflictError(g, bSlot, firstSide, secondSide, reason);
            }
          }
        }
      }
    }

    if (maxGroupSeen < 0) {
      return freezeMode ? EMPTY_ARRAY : [];
    }

    const descriptors = new Array(maxGroupSeen + 1);
    for (let g = 0; g <= maxGroupSeen; g += 1) {
      const dCount = denseCounts[g];
      const ovMap = overflowMaps[g];
      const ovSize = ovMap !== undefined ? ovMap.size : 0;
      const total = dCount + ovSize;
      if (total === 0) {
        descriptors[g] = freezeMode ? EMPTY_GROUP_DESCRIPTOR : { entries: [] };
      } else {
        const entries = new Array(total);
        let writeIdx = 0;
        if (dCount > 0) {
          const slots = denseSlots[g];
          const maxB = denseMaxBinding[g];
          for (let b = 0; b <= maxB; b += 1) {
            const e = slots[b];
            if (e !== undefined) {
              entries[writeIdx] = e;
              writeIdx += 1;
            }
          }
        }
        if (ovSize > 0) {
          const ovStart = writeIdx;
          let ovSorted = true;
          let prevBinding = -1;
          for (const e of ovMap.values()) {
            if (writeIdx > ovStart && e.binding < prevBinding) {
              ovSorted = false;
            }
            prevBinding = e.binding;
            entries[writeIdx] = e;
            writeIdx += 1;
          }
          if (ovSize > 1 && !ovSorted) {
            // Sort only when overflow bindings arrived out of ascending order.
            if (dCount === 0) {
              entries.sort((a, b) => a.binding - b.binding);
            } else {
              const ovPart = entries.slice(ovStart);
              ovPart.sort((a, b) => a.binding - b.binding);
              for (let k = 0; k < ovPart.length; k += 1) {
                entries[ovStart + k] = ovPart[k];
              }
            }
          }
        }
        descriptors[g] = { entries };
      }
    }

    const built = freezeMode ? deepFreezeBindGroupLayoutDescriptors(descriptors) : descriptors;
    return applyStageLimitGuardToDescriptors(built, options);
  }

  // ---------------------------------------------------------------------------
  // Vertex Buffer Layout Builder
  // ---------------------------------------------------------------------------

  /**
   * Convert reflected vertex inputs (`[{ location, format, type? }]` or a vertex shader
   * reflection object) into WebGPU `GPUVertexBufferLayout[]`.
   *
   * @param {object | Array<object>} vertexReflection
   * @param {number | { stride?: number, stepMode?: 'vertex' | 'instance', formatOverrides?: Record<number, string>, attributeOffsets?: Record<number, number> }} [strideOrOptions]
   * @param {{ stepMode?: 'vertex' | 'instance', formatOverrides?: Record<number, string>, attributeOffsets?: Record<number, number> }} [extraOptions]
   * @returns {Array<{ arrayStride: number, stepMode: string, attributes: Array<{ shaderLocation: number, offset: number, format: string }> }>}
   */
  function buildVertexBufferLayouts(vertexReflection, strideOrOptions, extraOptions) {
    let rawInputs;
    if (Array.isArray(vertexReflection)) {
      rawInputs = vertexReflection;
    } else if (isPlainObject(vertexReflection)) {
      if (Array.isArray(vertexReflection.vertexInputs)) {
        rawInputs = vertexReflection.vertexInputs;
      } else if (Array.isArray(vertexReflection.vertex_inputs)) {
        rawInputs = vertexReflection.vertex_inputs;
      } else {
        throw new VertexLayoutError(
          'vertexReflection must be an array of vertex inputs or a shader reflection object with vertex_inputs / vertexInputs'
        );
      }
    } else {
      throw new VertexLayoutError(
        'vertexReflection must be a vertex shader reflection object or an array of vertex inputs'
      );
    }

    let explicitStride;
    let opts = null;
    if (typeof strideOrOptions === 'number') {
      explicitStride = strideOrOptions;
      opts = isPlainObject(extraOptions) ? extraOptions : null;
    } else if (isPlainObject(strideOrOptions)) {
      opts = strideOrOptions;
      explicitStride = opts.stride;
    } else if (strideOrOptions !== undefined && strideOrOptions !== null) {
      throw new VertexLayoutError(
        `stride must be a non-negative integer or options object, got ${typeof strideOrOptions}`
      );
    }

    const stepMode = opts && opts.stepMode !== undefined ? opts.stepMode : 'vertex';
    if (typeof stepMode !== 'string' || !VALID_STEP_MODES.has(stepMode)) {
      throw new VertexLayoutError(
        `Invalid vertex stepMode ${JSON.stringify(stepMode)} (expected "vertex" or "instance")`
      );
    }

    const formatOverrides = opts && isPlainObject(opts.formatOverrides) ? opts.formatOverrides : null;
    const attributeOffsets = opts && isPlainObject(opts.attributeOffsets) ? opts.attributeOffsets : null;

    const inputLen = rawInputs.length;
    if (inputLen === 0) {
      if (explicitStride !== undefined) {
        if (!Number.isInteger(explicitStride) || explicitStride < 0) {
          throw new VertexLayoutError(`stride must be a non-negative integer, got ${explicitStride}`);
        }
      }
      return [];
    }

    // Single-pass fast path when inputs are already strictly ascending by location (99.9% of reflected shaders).
    const attributes = new Array(inputLen);
    let runningOffset = 0;
    let maxEndByte = 0;
    let prevLocation = -1;
    let needsSortOrDupCheck = false;
    let normalizedInputs = null;

    for (let idx = 0; idx < inputLen; idx += 1) {
      const item = rawInputs[idx];
      if (!isPlainObject(item)) {
        throw new VertexLayoutError(`Vertex input at index ${idx} must be an object`);
      }
      const location =
        item.location !== undefined ? item.location : item.shaderLocation;
      if (!isNonNegativeInt(location)) {
        throw new VertexLayoutError(
          `Vertex input at index ${idx} has invalid location ${JSON.stringify(location)}`
        );
      }
      const overrideFmt =
        formatOverrides !== null && hasOwn(formatOverrides, location)
          ? formatOverrides[location]
          : undefined;
      const format = overrideFmt !== undefined ? overrideFmt : item.format;
      if (typeof format !== 'string' || !hasOwn(VERTEX_FORMAT_BYTE_SIZES, format)) {
        throw new VertexLayoutError(
          `Vertex input @location(${location}) has unsupported or missing GPUVertexFormat: ${JSON.stringify(format)}`,
          { location, format, type: item.type || null }
        );
      }

      const overrideOffset =
        attributeOffsets !== null && hasOwn(attributeOffsets, location)
          ? attributeOffsets[location]
          : item.offset;
      if (overrideOffset !== undefined && !isNonNegativeInt(overrideOffset)) {
        throw new VertexLayoutError(
          `Vertex input @location(${location}) has invalid byte offset ${JSON.stringify(overrideOffset)}`
        );
      }

      const byteSize = VERTEX_FORMAT_BYTE_SIZES[format];

      if (!needsSortOrDupCheck) {
        if (idx > 0 && location <= prevLocation) {
          needsSortOrDupCheck = true;
          normalizedInputs = new Array(inputLen);
          for (let prev = 0; prev < idx; prev += 1) {
            const pItem = rawInputs[prev];
            const pLoc = attributes[prev].shaderLocation;
            const pFmt = attributes[prev].format;
            const pOff =
              attributeOffsets !== null && hasOwn(attributeOffsets, pLoc)
                ? attributeOffsets[pLoc]
                : pItem.offset;
            normalizedInputs[prev] = {
              location: pLoc,
              format: pFmt,
              byteSize: VERTEX_FORMAT_BYTE_SIZES[pFmt],
              explicitOffset: pOff,
            };
          }
          normalizedInputs[idx] = {
            location,
            format,
            byteSize,
            explicitOffset: overrideOffset,
          };
        } else {
          prevLocation = location;
          const offset = overrideOffset !== undefined ? overrideOffset : runningOffset;
          const endByte = offset + byteSize;
          if (endByte > maxEndByte) {
            maxEndByte = endByte;
          }
          if (overrideOffset === undefined) {
            runningOffset = endByte;
          } else if (endByte > runningOffset) {
            runningOffset = endByte;
          }
          attributes[idx] = {
            shaderLocation: location,
            offset,
            format,
          };
        }
      } else {
        normalizedInputs[idx] = {
          location,
          format,
          byteSize,
          explicitOffset: overrideOffset,
        };
      }
    }

    if (needsSortOrDupCheck) {
      normalizedInputs.sort((a, b) => a.location - b.location);
      runningOffset = 0;
      maxEndByte = 0;
      for (let i = 0; i < inputLen; i += 1) {
        const inp = normalizedInputs[i];
        if (i > 0 && inp.location === normalizedInputs[i - 1].location) {
          throw new VertexLayoutError(`Duplicate vertex input @location(${inp.location})`, {
            location: inp.location,
          });
        }
        const offset = inp.explicitOffset !== undefined ? inp.explicitOffset : runningOffset;
        const endByte = offset + inp.byteSize;
        if (endByte > maxEndByte) {
          maxEndByte = endByte;
        }
        if (inp.explicitOffset === undefined) {
          runningOffset = endByte;
        } else if (endByte > runningOffset) {
          runningOffset = endByte;
        }
        attributes[i] = {
          shaderLocation: inp.location,
          offset,
          format: inp.format,
        };
      }
    }

    let arrayStride = maxEndByte;
    if (explicitStride !== undefined) {
      if (!Number.isInteger(explicitStride) || explicitStride < 0) {
        throw new VertexLayoutError(`stride must be a non-negative integer, got ${explicitStride}`);
      }
      if (explicitStride < maxEndByte) {
        throw new VertexLayoutError(
          `Explicit vertex stride (${explicitStride}) is smaller than required attribute extent (${maxEndByte} bytes)`,
          { stride: explicitStride, requiredBytes: maxEndByte }
        );
      }
      arrayStride = explicitStride;
    }

    return [
      {
        arrayStride,
        stepMode,
        attributes,
      },
    ];
  }

  const exportedApi = {
    DEFAULT_LAYOUT_DESCRIPTOR_CACHE_SIZE,
    DEFAULT_VERTEX_LAYOUT_CACHE_SIZE,
    MAX_WEBGPU_BIND_GROUPS,
    SHADER_STAGE_BITS,
    VERTEX_FORMAT_BYTE_SIZES,
    TRUSTED_LAYOUT_ENTRIES,
    ReflectionError,
    ManifestValidationError,
    BindingConflictError,
    VertexLayoutError,
    lruMapGet,
    lruMapSet,
    deepFreezeBindGroupLayoutDescriptors,
    deepFreezeVertexBufferLayouts,
    buildBindGroupLayoutCacheKey,
    buildVertexLayoutCacheKey,
    mergeLayoutEntriesInto,
    findReflectionBindingName,
    buildBindingConflictSide,
    buildBindGroupLayoutDescriptors,
    checkBindGroupLayoutDescriptorsLimits,
    validateBindGroupLayoutEntryTexture,
    buildVertexBufferLayouts,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6ReflectionLayoutBuilder = exportedApi;
  } else if (root) {
    root.PlayGta6ReflectionLayoutBuilder = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
