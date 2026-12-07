// Cohesive binary packet decoders and descriptor normalizers for render passes,
// copy/clear texture packets, and related WebGPU ABI v2 state packets extracted from
// render_state_packets.js (Issue #2295).
//
// Dual classic Web Worker (importScripts -> globalThis.PlayGta6RenderPassPacketCodec) and
// Node CommonJS (module.exports) compatible, with zero leaked top-level lexical bindings.

(function (globalScope) {
  'use strict';

  function resolveWgpuEnumTables() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuEnumTables) {
      return globalThis.PlayGta6WgpuEnumTables;
    }
    if (globalScope && globalScope.PlayGta6WgpuEnumTables) {
      return globalScope.PlayGta6WgpuEnumTables;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./wgpu_enum_tables.js');
      } catch (_) {
        // Sibling unavailable in mocked worker context.
      }
      if (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuEnumTables) {
        return globalThis.PlayGta6WgpuEnumTables;
      }
      if (globalScope && globalScope.PlayGta6WgpuEnumTables) {
        return globalScope.PlayGta6WgpuEnumTables;
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./wgpu_enum_tables.js');
        if (mod) return mod;
      } catch (_) {
        // Sibling unavailable in Node context.
      }
    }
    return null;
  }

  const enums = resolveWgpuEnumTables();
  if (!enums) {
    throw new Error(
      'render_pass_packet_codec.js requires wgpu_enum_tables.js (globalThis.PlayGta6WgpuEnumTables)'
    );
  }

  const {
    TEXTURE_FORMAT_NAMES,
    TEXTURE_DIMENSION_NAMES,
    VERTEX_FORMAT_NAMES,
    BLEND_FACTOR_NAMES,
    BLEND_OPERATION_NAMES,
    COMPARE_FUNCTION_NAMES,
    STENCIL_OPERATION_NAMES,
    CULL_MODE_NAMES,
    FRONT_FACE_NAMES,
    PRIMITIVE_TOPOLOGY_NAMES,
    INDEX_FORMAT_NAMES,
    VERTEX_STEP_MODE_NAMES,
    LOAD_OP_NAMES,
    STORE_OP_NAMES,
    TEXTURE_ASPECT_NAMES,
    VIEW_DIMENSION_NAMES,
    BINDING_LAYOUT_TYPE,
    BUFFER_BINDING_TYPE_NAMES,
    SAMPLER_BINDING_TYPE_NAMES,
    TEXTURE_SAMPLE_TYPE_NAMES,
    STORAGE_TEXTURE_ACCESS_NAMES,
    ADDRESS_MODE_NAMES,
    FILTER_MODE_NAMES,
    COPY_TEXTURE_PAYLOAD_BYTES,
    CLEAR_TEXTURE_PAYLOAD_BYTES,
    KEY_SIZE,
    CREATE_TEXTURE2_BYTES,
    MAX_TEXTURE_VIEW_FORMATS,
    VIEWPORT_PACKET_BYTES,
    SCISSOR_PACKET_BYTES,
    BLEND_CONSTANTS_PACKET_BYTES,
    STENCIL_REF_PACKET_BYTES,
    PRIMITIVE_TOPOLOGY_PACKET_BYTES,
    SAMPLER2_PACKET_BYTES,
    TEXTURE_VIEW_DESC_BYTES,
    BIND_GROUP_LAYOUT_ENTRY_BYTES,
    BEGIN_RENDER_PASS_BYTES,
    GPU_BUFFER_USAGE_INDIRECT,
    INDIRECT_DRAW_BYTES,
    INDIRECT_DRAW_INDEXED_BYTES,
    INDIRECT_DISPATCH_BYTES,
    DEFAULT_MAX_VERTEX_BUFFER_ARRAY_STRIDE,
    DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
    GPU_TEXTURE_USAGE_COPY_SRC,
    GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    GPU_TEXTURE_USAGE_STORAGE_BINDING,
    GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
    GPU_SHADER_STAGE_VERTEX,
    GPU_SHADER_STAGE_ALL_MASK,
    EMPTY_DYNAMIC_OFFSETS,
    EMPTY_WARNINGS,
    NORM16_TO_FLOAT16_FALLBACK,
    FLOAT32_TEXTURE_FORMATS,
    VERTEX_FORMAT_BYTE_SIZES,
    nameOf,
    finiteOr,
    isValidTargetDims,
    validTargetSize,
    deviceHasFeature,
    getDeviceLimit,
    getMaxComputeWorkgroupsPerDimension,
    isDepthTextureFormat,
    isDepthOrStencilTextureFormat,
    hasDepthAspect,
    hasStencilAspect,
    isBcCompressedFormat,
    isSrgbTextureFormat,
    resolveCompatibleViewFormats,
    isIntegerTextureFormat,
    isBlendableTextureFormat,
    blendComponentUsesDualSource,
    isStorageBindingSupported,
    isRenderAttachmentSupported,
    isMultisampleSupported,
    computeMaxMipLevels,
  } = enums;

  const MAX_SCISSOR_UINT32 = 0xffffffff;
  const DEFAULT_MAX_COLOR_ATTACHMENTS = 8;

  // W3C WebGPU spec §25.1 / Dawn Format.cpp: Render target pixel byte cost & component alignment
  // for `maxColorAttachmentBytesPerSample` validation across MRT render passes.
  const COLOR_ATTACHMENT_BYTE_COSTS = Object.freeze({
    r8unorm: Object.freeze({ bytes: 1, align: 1 }),
    r8uint: Object.freeze({ bytes: 1, align: 1 }),
    r8sint: Object.freeze({ bytes: 1, align: 1 }),
    rg8unorm: Object.freeze({ bytes: 2, align: 1 }),
    rg8uint: Object.freeze({ bytes: 2, align: 1 }),
    rg8sint: Object.freeze({ bytes: 2, align: 1 }),
    r16unorm: Object.freeze({ bytes: 2, align: 2 }),
    r16snorm: Object.freeze({ bytes: 2, align: 2 }),
    r16uint: Object.freeze({ bytes: 2, align: 2 }),
    r16sint: Object.freeze({ bytes: 2, align: 2 }),
    r16float: Object.freeze({ bytes: 2, align: 2 }),
    rgba8unorm: Object.freeze({ bytes: 4, align: 1 }),
    rgba8uint: Object.freeze({ bytes: 4, align: 1 }),
    rgba8sint: Object.freeze({ bytes: 4, align: 1 }),
    bgra8unorm: Object.freeze({ bytes: 4, align: 1 }),
    'rgba8unorm-srgb': Object.freeze({ bytes: 8, align: 1 }),
    'bgra8unorm-srgb': Object.freeze({ bytes: 8, align: 1 }),
    rg11b10ufloat: Object.freeze({ bytes: 8, align: 1 }),
    rgb10a2unorm: Object.freeze({ bytes: 8, align: 4 }),
    rgb10a2uint: Object.freeze({ bytes: 8, align: 4 }),
    rg16unorm: Object.freeze({ bytes: 4, align: 2 }),
    rg16snorm: Object.freeze({ bytes: 4, align: 2 }),
    rg16uint: Object.freeze({ bytes: 4, align: 2 }),
    rg16sint: Object.freeze({ bytes: 4, align: 2 }),
    rg16float: Object.freeze({ bytes: 4, align: 2 }),
    r32uint: Object.freeze({ bytes: 4, align: 4 }),
    r32sint: Object.freeze({ bytes: 4, align: 4 }),
    r32float: Object.freeze({ bytes: 4, align: 4 }),
    rgba16unorm: Object.freeze({ bytes: 8, align: 2 }),
    rgba16snorm: Object.freeze({ bytes: 8, align: 2 }),
    rgba16uint: Object.freeze({ bytes: 8, align: 2 }),
    rgba16sint: Object.freeze({ bytes: 8, align: 2 }),
    rgba16float: Object.freeze({ bytes: 8, align: 2 }),
    rg32uint: Object.freeze({ bytes: 8, align: 4 }),
    rg32sint: Object.freeze({ bytes: 8, align: 4 }),
    rg32float: Object.freeze({ bytes: 8, align: 4 }),
    rgba32uint: Object.freeze({ bytes: 16, align: 4 }),
    rgba32sint: Object.freeze({ bytes: 16, align: 4 }),
    rgba32float: Object.freeze({ bytes: 16, align: 4 }),
  });

  function getColorAttachmentByteCost(format) {
    if (typeof format !== 'string' || format.length === 0) return null;
    if (Object.prototype.hasOwnProperty.call(COLOR_ATTACHMENT_BYTE_COSTS, format)) {
      return COLOR_ATTACHMENT_BYTE_COSTS[format];
    }
    const lower = format.trim().toLowerCase();
    return Object.prototype.hasOwnProperty.call(COLOR_ATTACHMENT_BYTE_COSTS, lower)
      ? COLOR_ATTACHMENT_BYTE_COSTS[lower]
      : null;
  }

  function computeColorAttachmentBytesPerSample(formats) {
    if (!Array.isArray(formats) || formats.length === 0) return 0;
    let total = 0;
    for (let i = 0; i < formats.length; i += 1) {
      const fmt = formats[i];
      if (!fmt) continue;
      const cost = getColorAttachmentByteCost(fmt);
      if (!cost) continue;
      const rem = total % cost.align;
      if (rem !== 0) total += cost.align - rem;
      total += cost.bytes;
    }
    return total;
  }

  function isDestroyedAttachmentView(view) {
    if (!view || typeof view !== 'object') return true;
    if (view.destroyed === true) return true;
    if (view.texture && typeof view.texture === 'object' && view.texture.destroyed === true) {
      return true;
    }
    return false;
  }

  function resolveExplicitPositiveIntLimit(rawLimit, device, limitName) {
    if (typeof rawLimit === 'number' && Number.isFinite(rawLimit) && rawLimit >= 1) {
      return Math.floor(rawLimit);
    }
    if (
      device &&
      typeof device === 'object' &&
      device.limits &&
      typeof device.limits === 'object'
    ) {
      const devRaw = device.limits[limitName];
      if (typeof devRaw === 'number' && Number.isFinite(devRaw) && devRaw >= 1) {
        return Math.floor(devRaw);
      }
    }
    return null;
  }

  // Precomputed canonical lowercase texture format lookup set so hot validators skip
  // `.trim().toLowerCase()` string allocations on already-canonical WebGPU format names.
  const CANONICAL_TEXTURE_FORMATS = new Set();
  if (Array.isArray(TEXTURE_FORMAT_NAMES)) {
    for (let i = 0; i < TEXTURE_FORMAT_NAMES.length; i += 1) {
      const name = TEXTURE_FORMAT_NAMES[i];
      if (typeof name === 'string' && name.length > 0 && name !== 'undefined') {
        CANONICAL_TEXTURE_FORMATS.add(name);
      }
    }
  }

  // Internal synchronous scratch structs for render-pass attachment size checks (never exposed).
  const _rpScratchSize = { width: 0, height: 0 };
  const _rpScratchDsSize = { width: 0, height: 0 };
  const _rpScratchResolveSize = { width: 0, height: 0 };

  function writeCreateTexture2Error(targetOut, id, message) {
    if (targetOut) {
      targetOut.id = id;
      targetOut.error = message;
      if ('descriptor' in targetOut) delete targetOut.descriptor;
      return targetOut;
    }
    return { id, error: message };
  }

  function attachNonEnumerablePool(obj, pool) {
    Object.defineProperty(obj, '_pool', {
      value: pool,
      enumerable: false,
      configurable: false,
    });
    return pool;
  }

  function buildTextureViewKey(desc) {
    if (!desc || typeof desc !== 'object') return '';
    const fmt = desc.format || '';
    const dim = desc.dimension || '';
    const aspect = desc.aspect || '';
    const baseMip = desc.baseMipLevel || 0;
    const mipCount = desc.mipLevelCount || 0;
    const baseLayer = desc.baseArrayLayer || 0;
    const layerCount = desc.arrayLayerCount || 0;
    const swizzle = desc.swizzle && desc.swizzle !== 'rgba' ? desc.swizzle : '';
    if (!fmt && !dim && !aspect && !baseMip && !mipCount && !baseLayer && !layerCount && !swizzle) {
      return '';
    }
    const key = `${fmt}|${dim}|${aspect}|${baseMip}|${mipCount}|${baseLayer}|${layerCount}`;
    return swizzle ? `${key}|${swizzle}` : key;
  }

  // W101/W354: normalize a setBindGroup dynamicOffsets argument (Array / typed array / null) into a
  // plain array of uint32 offsets; empty/invalid input returns shared frozen EMPTY_DYNAMIC_OFFSETS
  // (or clears `out.length = 0` when an explicit scratch array `out` is supplied).
  function normalizeDynamicOffsets(raw, out = null) {
    if (!raw || !(Array.isArray(raw) || ArrayBuffer.isView(raw)) || raw.length === 0) {
      if (Array.isArray(out)) {
        out.length = 0;
        return out;
      }
      return EMPTY_DYNAMIC_OFFSETS;
    }
    const len = raw.length;
    const dst = Array.isArray(out) ? out : new Array(len);
    if (dst.length !== len) {
      dst.length = len;
    }
    for (let i = 0; i < len; i += 1) {
      const v = Number(raw[i]);
      dst[i] = Number.isFinite(v) && v > 0 ? Math.floor(v) >>> 0 : 0;
    }
    return dst;
  }

  // W101: WebGPU orders setBindGroup dynamicOffsets by ascending layout binding number over the
  // entries with buffer.hasDynamicOffset. Returns Map(binding -> dynamicOffsetIndex).
  function dynamicOffsetIndicesForLayoutEntries(entries) {
    const indices = new Map();
    if (!Array.isArray(entries) || entries.length === 0) return indices;
    let firstDynBinding = -1;
    let dynBindings = null;
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      if (e && e.buffer && e.buffer.hasDynamicOffset) {
        if (firstDynBinding === -1) {
          firstDynBinding = e.binding;
        } else {
          if (dynBindings === null) dynBindings = [firstDynBinding];
          dynBindings.push(e.binding);
        }
      }
    }
    if (firstDynBinding === -1) return indices;
    if (dynBindings === null) {
      indices.set(firstDynBinding, 0);
      return indices;
    }
    dynBindings.sort((a, b) => a - b);
    for (let i = 0; i < dynBindings.length; i += 1) indices.set(dynBindings[i], i);
    return indices;
  }

  // ---- Validators & descriptor normalizers ----

  // Validates a GPU indirect draw/dispatch command against WebGPU/Dawn spec rules:
  // live buffer, GPUBufferUsage.INDIRECT (0x0100), 4-byte offset alignment, and 16/20/12B bounds.
  function validateIndirectCommand(kind, buffer, offset, bufMeta = null, out = null) {
    const requiredBytes =
      kind === 'drawIndexedIndirect'
        ? INDIRECT_DRAW_INDEXED_BYTES
        : kind === 'dispatchIndirect'
          ? INDIRECT_DISPATCH_BYTES
          : INDIRECT_DRAW_BYTES;
    if (!buffer || buffer.destroyed === true) {
      if (out) {
        out.valid = false;
        out.reason = 'missing-or-destroyed';
        out.requiredBytes = requiredBytes;
        out.usage = null;
        out.bufferSize = null;
        return out;
      }
      return { valid: false, reason: 'missing-or-destroyed', requiredBytes };
    }
    let usage = null;
    if (typeof buffer.usage === 'number') {
      usage = buffer.usage;
    } else if (bufMeta && typeof bufMeta.usage === 'number') {
      usage = bufMeta.usage;
    } else if (buffer.desc && typeof buffer.desc.usage === 'number') {
      usage = buffer.desc.usage;
    }
    if (usage !== null && (usage & GPU_BUFFER_USAGE_INDIRECT) === 0) {
      if (out) {
        out.valid = false;
        out.reason = 'missing-indirect-usage';
        out.requiredBytes = requiredBytes;
        out.usage = usage;
        out.bufferSize = null;
        return out;
      }
      return { valid: false, reason: 'missing-indirect-usage', requiredBytes, usage };
    }
    if (
      typeof offset !== 'number' ||
      !Number.isFinite(offset) ||
      !Number.isInteger(offset) ||
      offset < 0 ||
      offset % 4 !== 0
    ) {
      if (out) {
        out.valid = false;
        out.reason = 'unaligned-or-invalid-offset';
        out.requiredBytes = requiredBytes;
        out.usage = usage;
        out.bufferSize = null;
        return out;
      }
      return { valid: false, reason: 'unaligned-or-invalid-offset', requiredBytes };
    }
    let bufferSize = null;
    if (typeof buffer.size === 'number' && Number.isFinite(buffer.size) && buffer.size >= 0) {
      bufferSize = buffer.size;
    } else if (
      bufMeta &&
      typeof bufMeta.byteSize === 'number' &&
      Number.isFinite(bufMeta.byteSize) &&
      bufMeta.byteSize >= 0
    ) {
      bufferSize = bufMeta.byteSize;
    } else if (
      buffer.desc &&
      typeof buffer.desc.size === 'number' &&
      Number.isFinite(buffer.desc.size) &&
      buffer.desc.size >= 0
    ) {
      bufferSize = buffer.desc.size;
    }
    if (bufferSize !== null && offset + requiredBytes > bufferSize) {
      if (out) {
        out.valid = false;
        out.reason = 'offset-out-of-bounds';
        out.requiredBytes = requiredBytes;
        out.usage = usage;
        out.bufferSize = bufferSize;
        return out;
      }
      return { valid: false, reason: 'offset-out-of-bounds', requiredBytes, bufferSize };
    }
    if (out) {
      out.valid = true;
      out.reason = null;
      out.requiredBytes = requiredBytes;
      out.usage = usage;
      out.bufferSize = bufferSize;
      return out;
    }
    return { valid: true, requiredBytes };
  }

  // Validates and clamps compute dispatch workgroup counts against WebGPU limits.
  // Zero or invalid dimensions are skipped; oversized dimensions are clamped to maxComputeWorkgroupsPerDimension.
  function validateComputeDispatch(x, y, z, deviceOrLimits, out = null) {
    const maxDim = getMaxComputeWorkgroupsPerDimension(deviceOrLimits);
    const fx = typeof x === 'number' && Number.isFinite(x) ? Math.floor(x) : 0;
    const fy = typeof y === 'number' && Number.isFinite(y) ? Math.floor(y) : 0;
    const fz = typeof z === 'number' && Number.isFinite(z) ? Math.floor(z) : 0;
    const dst = out || {
      skip: false,
      clamped: false,
      x: 0,
      y: 0,
      z: 0,
      maxWorkgroupsPerDimension: maxDim,
      reason: null,
    };
    dst.maxWorkgroupsPerDimension = maxDim;
    if (fx <= 0 || fy <= 0 || fz <= 0) {
      dst.skip = true;
      dst.clamped = false;
      dst.x = 0;
      dst.y = 0;
      dst.z = 0;
      dst.reason = 'zero-dimension';
      return dst;
    }
    if (fx > maxDim || fy > maxDim || fz > maxDim) {
      dst.skip = false;
      dst.clamped = true;
      dst.x = Math.min(fx, maxDim);
      dst.y = Math.min(fy, maxDim);
      dst.z = Math.min(fz, maxDim);
      dst.reason = 'exceeds-limit';
      return dst;
    }
    dst.skip = false;
    dst.clamped = false;
    dst.x = fx;
    dst.y = fy;
    dst.z = fz;
    dst.reason = null;
    return dst;
  }

  function writeVertexLayoutResult(out, valid, error) {
    if (out) {
      out.valid = valid;
      if (error !== undefined) {
        out.error = error;
      } else if ('error' in out) {
        delete out.error;
      }
      return out;
    }
    return error !== undefined ? { valid, error } : { valid };
  }

  // Validates decoded GPURenderPipelineDescriptor.vertex.buffers against WebGPU layout rules.
  // Uses a 16-bit location bitmask (zero Set allocation) and supports an optional `out` scratch target.
  function validateVertexBufferLayouts(buffers, device = null, out = null) {
    if (!Array.isArray(buffers)) {
      return writeVertexLayoutResult(out, false, 'vertex buffers must be an array');
    }
    const maxStride = getDeviceLimit(
      device,
      'maxVertexBufferArrayStride',
      DEFAULT_MAX_VERTEX_BUFFER_ARRAY_STRIDE
    );
    let usedLocationsMask = 0;
    for (let i = 0; i < buffers.length; i += 1) {
      const slot = buffers[i];
      if (slot === null) continue;
      if (!slot || typeof slot !== 'object') {
        return writeVertexLayoutResult(out, false, `vertex buffer slot ${i}: invalid layout object`);
      }
      if (slot.stepMode !== 'vertex' && slot.stepMode !== 'instance') {
        return writeVertexLayoutResult(
          out,
          false,
          `vertex buffer slot ${i}: invalid stepMode ${String(slot.stepMode)}`
        );
      }
      if (
        !Number.isInteger(slot.arrayStride) ||
        slot.arrayStride < 0 ||
        slot.arrayStride % 4 !== 0 ||
        slot.arrayStride > maxStride
      ) {
        return writeVertexLayoutResult(
          out,
          false,
          `vertex buffer slot ${i}: invalid arrayStride ${slot.arrayStride}`
        );
      }
      if (!Array.isArray(slot.attributes)) {
        return writeVertexLayoutResult(out, false, `vertex buffer slot ${i}: attributes must be an array`);
      }
      for (let j = 0; j < slot.attributes.length; j += 1) {
        const attr = slot.attributes[j];
        if (!attr || typeof attr !== 'object') {
          return writeVertexLayoutResult(out, false, `vertex buffer slot ${i} attr ${j}: invalid attribute`);
        }
        const byteSize = VERTEX_FORMAT_BYTE_SIZES[attr.format];
        if (!byteSize) {
          return writeVertexLayoutResult(
            out,
            false,
            `vertex buffer slot ${i} attr ${j}: invalid format ${String(attr.format)}`
          );
        }
        if (!Number.isInteger(attr.offset) || attr.offset < 0) {
          return writeVertexLayoutResult(
            out,
            false,
            `vertex buffer slot ${i} attr ${j}: invalid offset ${attr.offset}`
          );
        }
        const offsetAlign = Math.min(4, byteSize);
        if (attr.offset % offsetAlign !== 0) {
          return writeVertexLayoutResult(
            out,
            false,
            `vertex buffer slot ${i} attr ${j}: offset ${attr.offset} not aligned to ${offsetAlign}`
          );
        }
        const loc = attr.shaderLocation;
        if (!Number.isInteger(loc) || loc < 0 || loc >= 16) {
          return writeVertexLayoutResult(
            out,
            false,
            `vertex buffer slot ${i} attr ${j}: invalid shaderLocation ${loc}`
          );
        }
        const locBit = 1 << loc;
        if ((usedLocationsMask & locBit) !== 0) {
          return writeVertexLayoutResult(
            out,
            false,
            `vertex buffer slot ${i} attr ${j}: duplicate shaderLocation ${loc}`
          );
        }
        usedLocationsMask |= locBit;
        if (slot.arrayStride > 0 && attr.offset + byteSize > slot.arrayStride) {
          return writeVertexLayoutResult(
            out,
            false,
            `vertex buffer slot ${i} attr ${j}: offset ${attr.offset} + ${byteSize} exceeds arrayStride ${slot.arrayStride}`
          );
        }
        if (slot.arrayStride === 0 && attr.offset + byteSize > maxStride) {
          return writeVertexLayoutResult(
            out,
            false,
            `vertex buffer slot ${i} attr ${j}: offset ${attr.offset} + ${byteSize} exceeds maxVertexBufferArrayStride ${maxStride}`
          );
        }
      }
    }
    return writeVertexLayoutResult(out, true);
  }

  // Sanitizes a GPUSamplerDescriptor against Dawn validation rules:
  // finite non-negative lodMinClamp <= lodMaxClamp, and maxAnisotropy > 1 only when all filters are 'linear'.
  // When `out` is provided, populates `out` in-place with zero heap allocations (safe when `out === desc`).
  function sanitizeSamplerDescriptor(desc, out = null) {
    if (!desc || typeof desc !== 'object') return desc;
    let dst;
    if (out) {
      dst = out;
      if (dst !== desc) {
        dst.addressModeU = desc.addressModeU;
        dst.addressModeV = desc.addressModeV;
        dst.addressModeW = desc.addressModeW;
        dst.magFilter = desc.magFilter;
        dst.minFilter = desc.minFilter;
        dst.mipmapFilter = desc.mipmapFilter;
        if (desc.compare && desc.compare !== 'undefined') {
          dst.compare = desc.compare;
        } else if ('compare' in dst) {
          delete dst.compare;
        }
      }
    } else {
      dst = { ...desc };
    }
    const lodMin = Math.max(0, finiteOr(desc.lodMinClamp, 0)) || 0;
    const rawMax = finiteOr(desc.lodMaxClamp, 32);
    const lodMax = Math.max(lodMin, rawMax) || 0;
    dst.lodMinClamp = lodMin;
    dst.lodMaxClamp = lodMax;
    const rawAniso = Math.floor(finiteOr(desc.maxAnisotropy, 1));
    const allLinear =
      dst.magFilter === 'linear' && dst.minFilter === 'linear' && dst.mipmapFilter === 'linear';
    dst.maxAnisotropy = allLinear ? Math.min(16, Math.max(1, rawAniso)) : 1;
    if ('compare' in dst && (!dst.compare || dst.compare === 'undefined')) {
      delete dst.compare;
    }
    return dst;
  }

  function writeBlendSanitizeResult(out, target, stripped, reason) {
    if (out) {
      out.target = target;
      out.stripped = stripped;
      out.reason = reason;
      return out;
    }
    return { target, stripped, reason };
  }

  // W266 + Dawn parity: strips `.blend` when format is not blendable or dual-source blending is
  // unsupported, and forces srcFactor='one', dstFactor='one' for 'min'/'max' blend operations.
  // Supports optional `out` scratch target and fast-paths canonical lowercase format strings.
  function sanitizeColorTargetBlendState(target, device, colorTargetCount = 1, out = null) {
    if (!target || typeof target !== 'object' || !target.blend) {
      return writeBlendSanitizeResult(out, target, false, null);
    }
    const rawFmt = target.format;
    const format =
      typeof rawFmt === 'string'
        ? CANONICAL_TEXTURE_FORMATS.has(rawFmt)
          ? rawFmt
          : rawFmt.trim().toLowerCase()
        : '';
    if (!isBlendableTextureFormat(format, device)) {
      const cleanTarget = { ...target };
      delete cleanTarget.blend;
      let reason = 'format-not-blendable';
      if (isIntegerTextureFormat(format)) {
        reason = 'integer-format-not-blendable';
      } else if (FLOAT32_TEXTURE_FORMATS.has(format)) {
        reason = 'float32-format-not-blendable';
      }
      return writeBlendSanitizeResult(out, cleanTarget, true, reason);
    }
    const blend = target.blend;
    const usesDualSource =
      blendComponentUsesDualSource(blend.color) || blendComponentUsesDualSource(blend.alpha);
    if (usesDualSource && (!deviceHasFeature(device, 'dual-source-blending') || colorTargetCount > 1)) {
      const cleanTarget = { ...target };
      delete cleanTarget.blend;
      return writeBlendSanitizeResult(out, cleanTarget, true, 'dual-source-blending-unsupported');
    }
    let colorComp = blend.color;
    let alphaComp = blend.alpha;
    let adjusted = false;
    if (
      colorComp &&
      (colorComp.operation === 'min' || colorComp.operation === 'max') &&
      (colorComp.srcFactor !== 'one' || colorComp.dstFactor !== 'one')
    ) {
      colorComp = { ...colorComp, srcFactor: 'one', dstFactor: 'one' };
      adjusted = true;
    }
    if (
      alphaComp &&
      (alphaComp.operation === 'min' || alphaComp.operation === 'max') &&
      (alphaComp.srcFactor !== 'one' || alphaComp.dstFactor !== 'one')
    ) {
      alphaComp = { ...alphaComp, srcFactor: 'one', dstFactor: 'one' };
      adjusted = true;
    }
    if (adjusted) {
      return writeBlendSanitizeResult(
        out,
        { ...target, blend: { color: colorComp, alpha: alphaComp } },
        false,
        'min-max-blend-factors-normalized'
      );
    }
    return writeBlendSanitizeResult(out, target, false, null);
  }

  // Sanitizes a GPUTextureDescriptor against WebGPU format & device capability constraints
  // (stripping illegal STORAGE_BINDING / RENDER_ATTACHMENT usages, falling back cleanly on
  // unsupported BC compressed / optional depth / norm16 formats, preserving COPY_SRC on float
  // storage textures for #1937/#1944 readbacks, and ensuring compatible sRGB/linear viewFormats
  // for #1896/#1904).
  function sanitizeTextureDescriptor(rawDescriptor, device, options) {
    const originalFormat = rawDescriptor.format;
    const wasBc = isBcCompressedFormat(originalFormat);
    let effectiveFormat = originalFormat;
    let effectiveDimension = rawDescriptor.dimension || '2d';
    let usage = rawDescriptor.usage >>> 0;
    let sampleCount = rawDescriptor.sampleCount || 1;
    let bcFallback = false;
    let formatFallback = false;
    let depthFallback = false;
    let norm16Fallback = false;
    const strippedUsages = [];
    const warnings = [];

    const is1d = effectiveDimension === '1d';
    const is3d = effectiveDimension === '3d';
    const texWidth =
      rawDescriptor.size && typeof rawDescriptor.size.width === 'number' ? rawDescriptor.size.width : 1;
    const texHeight =
      rawDescriptor.size && typeof rawDescriptor.size.height === 'number' ? rawDescriptor.size.height : 1;
    if (wasBc && !deviceHasFeature(device, 'texture-compression-bc')) {
      bcFallback = true;
      formatFallback = true;
      effectiveFormat = isSrgbTextureFormat(originalFormat) ? 'rgba8unorm-srgb' : 'rgba8unorm';
      warnings.push({
        key: `bc-unsupported:${originalFormat}`,
        message: `texture format ${originalFormat} unavailable without texture-compression-bc; falling back to ${effectiveFormat}`,
      });
    } else if (wasBc && is3d && !deviceHasFeature(device, 'texture-compression-bc-sliced-3d')) {
      // W107 (#695): WebGPU rejects 3D BC-compressed textures without texture-compression-bc-sliced-3d.
      bcFallback = true;
      formatFallback = true;
      effectiveFormat = isSrgbTextureFormat(originalFormat) ? 'rgba8unorm-srgb' : 'rgba8unorm';
      warnings.push({
        key: `bc-3d-unsupported:${originalFormat}`,
        message: `3d texture format ${originalFormat} unavailable without texture-compression-bc-sliced-3d; falling back to ${effectiveFormat}`,
      });
    } else if (wasBc && (is1d || texWidth % 4 !== 0 || texHeight % 4 !== 0)) {
      // WebGPU rejects BC compressed textures on 1D or non-multiple-of-4 dimensions.
      bcFallback = true;
      formatFallback = true;
      effectiveFormat = isSrgbTextureFormat(originalFormat) ? 'rgba8unorm-srgb' : 'rgba8unorm';
      warnings.push({
        key: `bc-dims-invalid:${originalFormat}:${effectiveDimension}`,
        message: `BC texture format ${originalFormat} invalid for ${effectiveDimension} ${texWidth}x${texHeight}; falling back to ${effectiveFormat}`,
      });
    } else if (
      originalFormat === 'depth32float-stencil8' &&
      !deviceHasFeature(device, 'depth32float-stencil8')
    ) {
      formatFallback = true;
      depthFallback = true;
      effectiveFormat = 'depth24plus-stencil8';
      warnings.push({
        key: 'depth32float-stencil8-unsupported',
        message: 'texture format depth32float-stencil8 unavailable; falling back to depth24plus-stencil8',
      });
    } else if (
      Object.prototype.hasOwnProperty.call(NORM16_TO_FLOAT16_FALLBACK, originalFormat) &&
      !deviceHasFeature(device, 'texture-formats-tier1') &&
      !deviceHasFeature(device, 'chromium-experimental-unorm16-texture-formats')
    ) {
      formatFallback = true;
      norm16Fallback = true;
      effectiveFormat = NORM16_TO_FLOAT16_FALLBACK[originalFormat];
      warnings.push({
        key: `norm16-unsupported:${originalFormat}`,
        message: `texture format ${originalFormat} unavailable without texture-formats-tier1; falling back to ${effectiveFormat}`,
      });
    }

    // WebGPU forbids 1D and 3D depth/stencil textures.
    if (isDepthOrStencilTextureFormat(effectiveFormat) && effectiveDimension !== '2d') {
      warnings.push({
        key: `depth-dim-coerce:${effectiveDimension}:${effectiveFormat}`,
        message: `coerced ${effectiveDimension} depth/stencil texture (${effectiveFormat}) to 2d`,
      });
      effectiveDimension = '2d';
    }

    if (
      (usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0 &&
      (wasBc || !isStorageBindingSupported(effectiveFormat, device, options))
    ) {
      usage &= ~GPU_TEXTURE_USAGE_STORAGE_BINDING;
      strippedUsages.push('STORAGE_BINDING');
      warnings.push({
        key: `strip-storage:${originalFormat}`,
        message: `stripped unsupported STORAGE_BINDING usage for texture format ${originalFormat}`,
      });
    }

    if (
      (usage & GPU_TEXTURE_USAGE_RENDER_ATTACHMENT) !== 0 &&
      (effectiveDimension === '1d' || wasBc || !isRenderAttachmentSupported(effectiveFormat, device))
    ) {
      usage &= ~GPU_TEXTURE_USAGE_RENDER_ATTACHMENT;
      strippedUsages.push('RENDER_ATTACHMENT');
      warnings.push({
        key: `strip-render-attachment:${originalFormat}`,
        message: `stripped unsupported RENDER_ATTACHMENT usage for texture format ${originalFormat}`,
      });
    }

    if (sampleCount > 1) {
      // WebGPU forbids STORAGE_BINDING on multisampled textures and requires RENDER_ATTACHMENT.
      if ((usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0) {
        usage &= ~GPU_TEXTURE_USAGE_STORAGE_BINDING;
        strippedUsages.push('STORAGE_BINDING');
        warnings.push({
          key: `strip-msaa-storage:${originalFormat}`,
          message: `stripped unsupported STORAGE_BINDING usage on multisampled texture (${originalFormat})`,
        });
      }
      if (
        wasBc ||
        effectiveDimension !== '2d' ||
        (usage & GPU_TEXTURE_USAGE_RENDER_ATTACHMENT) === 0 ||
        !isMultisampleSupported(effectiveFormat, device)
      ) {
        sampleCount = 1;
      }
    }

    if (usage === 0) {
      usage = GPU_TEXTURE_USAGE_TEXTURE_BINDING;
    }

    // #2109 (CopyTexture opcode 62) & #1937/#1944 (ReadbackTexture): include COPY_SRC on every
    // created texture so any texture can serve as a copyTextureToTexture / readback source.
    usage |= GPU_TEXTURE_USAGE_COPY_SRC;

    const descriptor = {
      size: { ...rawDescriptor.size },
      mipLevelCount: rawDescriptor.mipLevelCount || 1,
      sampleCount,
      dimension: effectiveDimension,
      format: effectiveFormat,
      usage,
    };

    // #1896/#1904: strip Dawn-incompatible viewFormats (including -srgb on STORAGE_BINDING textures)
    // and auto-register compatible sRGB/linear siblings so PresentX linear sibling views and
    // GPU-to-GPU bit-exact copies never fail createView validation.
    const vfResolved = resolveCompatibleViewFormats(effectiveFormat, rawDescriptor.viewFormats, {
      bcFallback,
      depthFallback,
      norm16Fallback,
      usage,
    });
    if (vfResolved.dropped.length > 0) {
      warnings.push({
        key: `strip-view-formats:${effectiveFormat}:${vfResolved.dropped.join(',')}`,
        message: `stripped incompatible viewFormats [${vfResolved.dropped.join(', ')}] for texture format ${effectiveFormat}`,
      });
    }
    if (vfResolved.viewFormats.length > 0) {
      descriptor.viewFormats = vfResolved.viewFormats;
    }

    return {
      descriptor,
      originalFormat,
      effectiveFormat,
      strippedUsages,
      bcFallback,
      formatFallback,
      warnings,
    };
  }

  // ---- Viewport, scissor & render-pass attachment normalizers ----

  // Clamps a guest viewport to the active render target bounds and WebGPU [0, 1] depth range.
  // When `out` is provided, writes directly into `out` with zero heap allocations (safe when `out === viewport`).
  function clampViewportToTarget(viewport, targetSize, out = null) {
    const rawX = finiteOr(viewport && viewport.x, 0);
    const rawY = finiteOr(viewport && viewport.y, 0);
    const rawW = finiteOr(viewport && viewport.width, 0);
    const rawH = finiteOr(viewport && viewport.height, 0);

    let minDepth = Math.min(1, Math.max(0, finiteOr(viewport && viewport.minDepth, 0)));
    let maxDepth = Math.min(1, Math.max(0, finiteOr(viewport && viewport.maxDepth, 1)));
    if (minDepth > maxDepth) {
      const tmp = minDepth;
      minDepth = maxDepth;
      maxDepth = tmp;
    }
    minDepth = minDepth || 0;
    maxDepth = maxDepth || 0;

    const hasTarget = Boolean(targetSize && isValidTargetDims(targetSize.width, targetSize.height));
    if (!hasTarget) {
      const safeX = Number.isFinite(Math.fround(rawX)) ? Math.max(0, rawX) || 0 : 0;
      const safeY = Number.isFinite(Math.fround(rawY)) ? Math.max(0, rawY) || 0 : 0;
      const safeW = Number.isFinite(Math.fround(rawW)) ? Math.max(0, rawW) || 0 : 0;
      const safeH = Number.isFinite(Math.fround(rawH)) ? Math.max(0, rawH) || 0 : 0;
      if (out) {
        out.x = safeX;
        out.y = safeY;
        out.width = safeW;
        out.height = safeH;
        out.minDepth = minDepth;
        out.maxDepth = maxDepth;
        return out;
      }
      return {
        x: safeX,
        y: safeY,
        width: safeW,
        height: safeH,
        minDepth,
        maxDepth,
      };
    }

    const targetWidth = Math.floor(targetSize.width);
    const targetHeight = Math.floor(targetSize.height);
    if (targetWidth <= 0 || targetHeight <= 0) {
      const safeX = Number.isFinite(Math.fround(rawX)) ? Math.max(0, rawX) || 0 : 0;
      const safeY = Number.isFinite(Math.fround(rawY)) ? Math.max(0, rawY) || 0 : 0;
      const safeW = Number.isFinite(Math.fround(rawW)) ? Math.max(0, rawW) || 0 : 0;
      const safeH = Number.isFinite(Math.fround(rawH)) ? Math.max(0, rawH) || 0 : 0;
      if (out) {
        out.x = safeX;
        out.y = safeY;
        out.width = safeW;
        out.height = safeH;
        out.minDepth = minDepth;
        out.maxDepth = maxDepth;
        return out;
      }
      return { x: safeX, y: safeY, width: safeW, height: safeH, minDepth, maxDepth };
    }
    const f32RawX = Math.fround(rawX);
    const f32RawY = Math.fround(rawY);
    const f32RawW = Math.fround(rawW);
    const f32RawH = Math.fround(rawH);
    if (
      rawX >= 0 &&
      rawY >= 0 &&
      rawW >= 0 &&
      rawH >= 0 &&
      rawX + rawW <= targetWidth &&
      rawY + rawH <= targetHeight &&
      f32RawX + f32RawW <= targetWidth &&
      f32RawY + f32RawH <= targetHeight &&
      Math.fround(f32RawX + f32RawW) <= targetWidth &&
      Math.fround(f32RawY + f32RawH) <= targetHeight
    ) {
      const x = rawX || 0;
      const y = rawY || 0;
      const width = rawW || 0;
      const height = rawH || 0;
      if (out) {
        out.x = x;
        out.y = y;
        out.width = width;
        out.height = height;
        out.minDepth = minDepth;
        out.maxDepth = maxDepth;
        return out;
      }
      return {
        x,
        y,
        width,
        height,
        minDepth,
        maxDepth,
      };
    }

    let x = Math.min(Math.max(0, rawX), targetWidth) || 0;
    if (Math.fround(x) > targetWidth) {
      x = Math.max(0, Math.floor(targetWidth)) || 0;
    }
    let y = Math.min(Math.max(0, rawY), targetHeight) || 0;
    if (Math.fround(y) > targetHeight) {
      y = Math.max(0, Math.floor(targetHeight)) || 0;
    }
    let width = Math.min(Math.max(0, rawW), targetWidth - x) || 0;
    let height = Math.min(Math.max(0, rawH), targetHeight - y) || 0;
    if (
      x + width > targetWidth ||
      Math.fround(x) + Math.fround(width) > targetWidth ||
      Math.fround(Math.fround(x) + Math.fround(width)) > targetWidth
    ) {
      width = Math.max(0, Math.floor(targetWidth - Math.fround(x))) || 0;
    }
    if (
      y + height > targetHeight ||
      Math.fround(y) + Math.fround(height) > targetHeight ||
      Math.fround(Math.fround(y) + Math.fround(height)) > targetHeight
    ) {
      height = Math.max(0, Math.floor(targetHeight - Math.fround(y))) || 0;
    }
    if (out) {
      out.x = x;
      out.y = y;
      out.width = width;
      out.height = height;
      out.minDepth = minDepth;
      out.maxDepth = maxDepth;
      return out;
    }
    return { x, y, width, height, minDepth, maxDepth };
  }

  function isViewportClamped(raw, clamped) {
    if (!raw || typeof raw !== 'object') return true;
    return (
      !Number.isFinite(raw.x) ||
      !Number.isFinite(raw.y) ||
      !Number.isFinite(raw.width) ||
      !Number.isFinite(raw.height) ||
      !Number.isFinite(raw.minDepth) ||
      !Number.isFinite(raw.maxDepth) ||
      clamped.x !== raw.x ||
      clamped.y !== raw.y ||
      clamped.width !== raw.width ||
      clamped.height !== raw.height ||
      clamped.minDepth !== raw.minDepth ||
      clamped.maxDepth !== raw.maxDepth
    );
  }

  // Clamps a guest integer scissor rect to [0..targetWidth] x [0..targetHeight].
  // When `out` is provided, writes directly into `out` with zero heap allocations (safe when `out === scissor`).
  function clampScissorToTarget(scissor, targetSize, out = null) {
    const rawX =
      Math.min(MAX_SCISSOR_UINT32, Math.max(0, Math.floor(finiteOr(scissor && scissor.x, 0)))) || 0;
    const rawY =
      Math.min(MAX_SCISSOR_UINT32, Math.max(0, Math.floor(finiteOr(scissor && scissor.y, 0)))) || 0;
    const rawW =
      Math.min(MAX_SCISSOR_UINT32, Math.max(0, Math.floor(finiteOr(scissor && scissor.width, 0)))) || 0;
    const rawH =
      Math.min(MAX_SCISSOR_UINT32, Math.max(0, Math.floor(finiteOr(scissor && scissor.height, 0)))) || 0;

    const hasTarget = Boolean(targetSize && isValidTargetDims(targetSize.width, targetSize.height));
    if (!hasTarget) {
      if (out) {
        out.x = rawX;
        out.y = rawY;
        out.width = rawW;
        out.height = rawH;
        return out;
      }
      return { x: rawX, y: rawY, width: rawW, height: rawH };
    }

    const targetWidth = Math.floor(targetSize.width);
    const targetHeight = Math.floor(targetSize.height);
    if (targetWidth <= 0 || targetHeight <= 0) {
      if (out) {
        out.x = rawX;
        out.y = rawY;
        out.width = rawW;
        out.height = rawH;
        return out;
      }
      return { x: rawX, y: rawY, width: rawW, height: rawH };
    }

    if (rawX + rawW <= targetWidth && rawY + rawH <= targetHeight) {
      if (out) {
        out.x = rawX;
        out.y = rawY;
        out.width = rawW;
        out.height = rawH;
        return out;
      }
      return { x: rawX, y: rawY, width: rawW, height: rawH };
    }

    const x = Math.min(rawX, targetWidth) || 0;
    const y = Math.min(rawY, targetHeight) || 0;
    const width = Math.min(rawW, targetWidth - x) || 0;
    const height = Math.min(rawH, targetHeight - y) || 0;
    if (out) {
      out.x = x;
      out.y = y;
      out.width = width;
      out.height = height;
      return out;
    }
    return { x, y, width, height };
  }

  function isScissorClamped(raw, clamped) {
    if (!raw || typeof raw !== 'object') return true;
    return (
      !Number.isFinite(raw.x) ||
      !Number.isFinite(raw.y) ||
      !Number.isFinite(raw.width) ||
      !Number.isFinite(raw.height) ||
      clamped.x !== raw.x ||
      clamped.y !== raw.y ||
      clamped.width !== raw.width ||
      clamped.height !== raw.height
    );
  }

  function resolveAttachmentViewSize(view, explicitSize, out = null) {
    if (explicitSize && isValidTargetDims(explicitSize.width, explicitSize.height)) {
      const w = Math.floor(explicitSize.width);
      const h = Math.floor(explicitSize.height);
      if (out) {
        out.width = w;
        out.height = h;
        return out;
      }
      return { width: w, height: h };
    }
    if (!view || typeof view !== 'object') return null;
    if (isValidTargetDims(view.width, view.height)) {
      const w = Math.floor(view.width);
      const h = Math.floor(view.height);
      if (out) {
        out.width = w;
        out.height = h;
        return out;
      }
      return { width: w, height: h };
    }
    if (view.texture && typeof view.texture === 'object') {
      const tex = view.texture;
      let rawTexW = 0;
      let rawTexH = 0;
      if (isValidTargetDims(tex.width, tex.height)) {
        rawTexW = tex.width;
        rawTexH = tex.height;
      } else {
        const descSize =
          tex.desc && tex.desc.size && typeof tex.desc.size === 'object' ? tex.desc.size : null;
        if (descSize && isValidTargetDims(descSize.width, descSize.height)) {
          rawTexW = descSize.width;
          rawTexH = descSize.height;
        }
      }
      if (rawTexW > 0 && rawTexH > 0) {
        const texW = Math.floor(rawTexW);
        const texH = Math.floor(rawTexH);
        const rawMip =
          typeof view.baseMipLevel === 'number'
            ? view.baseMipLevel
            : view.desc && typeof view.desc.baseMipLevel === 'number'
              ? view.desc.baseMipLevel
              : view.viewDesc && typeof view.viewDesc.baseMipLevel === 'number'
                ? view.viewDesc.baseMipLevel
                : 0;
        const mip = Number.isFinite(rawMip) && rawMip > 0 ? Math.floor(rawMip) : 0;
        let w = texW;
        let h = texH;
        if (mip > 0) {
          if (mip >= 31) {
            w = 1;
            h = 1;
          } else if (texW <= 0x7fffffff && texH <= 0x7fffffff) {
            w = Math.max(1, texW >>> mip);
            h = Math.max(1, texH >>> mip);
          } else {
            const scale = Math.pow(2, mip);
            w = Math.max(1, Math.floor(texW / scale));
            h = Math.max(1, Math.floor(texH / scale));
          }
        }
        if (out) {
          out.width = w;
          out.height = h;
          return out;
        }
        return { width: w, height: h };
      }
    }
    return null;
  }

  function resolveAttachmentSampleCount(view, explicitSampleCount) {
    if (
      typeof explicitSampleCount === 'number' &&
      Number.isFinite(explicitSampleCount) &&
      explicitSampleCount >= 1
    ) {
      return Math.floor(explicitSampleCount);
    }
    if (!view || typeof view !== 'object') return null;
    if (typeof view.sampleCount === 'number' && Number.isFinite(view.sampleCount) && view.sampleCount >= 1) {
      return Math.floor(view.sampleCount);
    }
    if (view.texture && typeof view.texture === 'object') {
      if (typeof view.texture.sampleCount === 'number' && view.texture.sampleCount >= 1) {
        return Math.floor(view.texture.sampleCount);
      }
      if (
        view.texture.desc &&
        typeof view.texture.desc.sampleCount === 'number' &&
        view.texture.desc.sampleCount >= 1
      ) {
        return Math.floor(view.texture.desc.sampleCount);
      }
    }
    return null;
  }

  function resolveAttachmentFormat(view, explicitFormat) {
    if (typeof explicitFormat === 'string' && explicitFormat.length > 0 && explicitFormat !== 'undefined') {
      return explicitFormat;
    }
    if (!view || typeof view !== 'object') return null;
    if (typeof view.format === 'string' && view.format.length > 0 && view.format !== 'undefined') {
      return view.format;
    }
    if (view.viewDesc && typeof view.viewDesc.format === 'string' && view.viewDesc.format !== 'undefined') {
      return view.viewDesc.format;
    }
    if (view.texture && typeof view.texture === 'object') {
      if (typeof view.texture.format === 'string' && view.texture.format !== 'undefined') {
        return view.texture.format;
      }
      if (
        view.texture.desc &&
        typeof view.texture.desc.format === 'string' &&
        view.texture.desc.format !== 'undefined'
      ) {
        return view.texture.desc.format;
      }
    }
    return null;
  }

  function resolveAttachmentUsage(view, explicitUsage) {
    if (typeof explicitUsage === 'number' && Number.isFinite(explicitUsage)) return explicitUsage;
    if (!view || typeof view !== 'object') return null;
    if (view.texture && typeof view.texture === 'object') {
      if (typeof view.texture.usage === 'number') return view.texture.usage;
      if (view.texture.desc && typeof view.texture.desc.usage === 'number') return view.texture.desc.usage;
    }
    return null;
  }

  // W266/W354 + Dawn parity: normalizes a GPURenderPassDescriptor so all attachments share consistent
  // (width, height) and sampleCount, validates resolveTarget invariants, sanitizes color clearValue,
  // and enforces depth/stencil aspect + readOnly vs loadOp/storeOp/clearValue rules before Dawn sees
  // the pass descriptor. Avoids .map()/.slice()/array allocations on the common clean path.
  function _appendSanitizeWarning(warnings, key, message) {
    const list = warnings || [];
    list.push({ key, message });
    return list;
  }

  function sanitizeRenderPassAttachments(descriptor, attachmentSizes = null, out = null) {
    if (!descriptor || typeof descriptor !== 'object') {
      if (out) {
        out.descriptor = descriptor;
        out.referenceSize = null;
        out.sanitizedCount = 0;
        out.warnings = EMPTY_WARNINGS;
        return out;
      }
      return { descriptor, referenceSize: null, sanitizedCount: 0, warnings: EMPTY_WARNINGS };
    }
    const colorSizesInput =
      attachmentSizes && Array.isArray(attachmentSizes.colors) ? attachmentSizes.colors : null;
    const colorSampleCountsInput =
      attachmentSizes && Array.isArray(attachmentSizes.colorSampleCounts)
        ? attachmentSizes.colorSampleCounts
        : null;
    const colorFormatsInput =
      attachmentSizes && Array.isArray(attachmentSizes.colorFormats)
        ? attachmentSizes.colorFormats
        : null;
    const colorUsagesInput =
      attachmentSizes && Array.isArray(attachmentSizes.colorUsages)
        ? attachmentSizes.colorUsages
        : null;
    const deviceInput = attachmentSizes && attachmentSizes.device ? attachmentSizes.device : null;
    const maxColorAttachments = resolveExplicitPositiveIntLimit(
      attachmentSizes ? attachmentSizes.maxColorAttachments : null,
      deviceInput,
      'maxColorAttachments'
    );
    const maxColorAttachmentBytesPerSample = resolveExplicitPositiveIntLimit(
      attachmentSizes ? attachmentSizes.maxColorAttachmentBytesPerSample : null,
      deviceInput,
      'maxColorAttachmentBytesPerSample'
    );
    const rawColors = Array.isArray(descriptor.colorAttachments) ? descriptor.colorAttachments : null;
    const rawColorCount = rawColors ? rawColors.length : 0;
    const colorCount =
      maxColorAttachments !== null && rawColorCount > maxColorAttachments
        ? maxColorAttachments
        : rawColorCount;

    let hasReferenceSize = false;
    let refWidth = 0;
    let refHeight = 0;
    let firstRefSizeIdx = -1;
    let firstRefSampleIdx = -1;
    let referenceSampleCount = null;
    // Pass 1: locate referenceSize and referenceSampleCount from the first valid non-null attachment.
    for (let i = 0; i < colorCount; i += 1) {
      const att = rawColors[i];
      if (!att || isDestroyedAttachmentView(att.view)) continue;
      const cUsage = resolveAttachmentUsage(att.view, colorUsagesInput ? colorUsagesInput[i] : null);
      if (cUsage !== null && (cUsage & GPU_TEXTURE_USAGE_RENDER_ATTACHMENT) === 0) continue;
      const cFmt = resolveAttachmentFormat(att.view, colorFormatsInput ? colorFormatsInput[i] : null);
      if (cFmt && isDepthOrStencilTextureFormat(cFmt)) continue;
      if (!hasReferenceSize) {
        const sz = resolveAttachmentViewSize(
          att.view,
          colorSizesInput ? colorSizesInput[i] || null : null,
          _rpScratchSize
        );
        if (sz) {
          hasReferenceSize = true;
          refWidth = sz.width;
          refHeight = sz.height;
          firstRefSizeIdx = i;
        }
      }
      if (referenceSampleCount === null) {
        const sc = resolveAttachmentSampleCount(
          att.view,
          colorSampleCountsInput ? colorSampleCountsInput[i] : null
        );
        if (sc !== null) {
          referenceSampleCount = sc;
          firstRefSampleIdx = i;
        }
      }
      if (hasReferenceSize && referenceSampleCount !== null) break;
    }
    const rawDs = descriptor.depthStencilAttachment || null;
    const dsViewInvalid = rawDs ? isDestroyedAttachmentView(rawDs.view) : false;
    const dsFormatInit =
      rawDs && !dsViewInvalid
        ? resolveAttachmentFormat(rawDs.view, attachmentSizes ? attachmentSizes.depthFormat : null)
        : null;
    const dsUsageInit =
      rawDs && !dsViewInvalid
        ? resolveAttachmentUsage(rawDs.view, attachmentSizes ? attachmentSizes.depthUsage : null)
        : null;
    const dsCandidateValid = Boolean(
      rawDs &&
        !dsViewInvalid &&
        (!dsFormatInit || isDepthOrStencilTextureFormat(dsFormatInit)) &&
        (dsUsageInit === null || (dsUsageInit & GPU_TEXTURE_USAGE_RENDER_ATTACHMENT) !== 0)
    );
    const dsSize = dsCandidateValid
      ? resolveAttachmentViewSize(
          rawDs.view,
          attachmentSizes ? attachmentSizes.depthStencil : null,
          _rpScratchDsSize
        )
      : null;
    const dsSampleCount = dsCandidateValid
      ? resolveAttachmentSampleCount(rawDs.view, attachmentSizes ? attachmentSizes.depthSampleCount : null)
      : null;
    if (!hasReferenceSize && dsSize) {
      hasReferenceSize = true;
      refWidth = dsSize.width;
      refHeight = dsSize.height;
    }
    if (referenceSampleCount === null && dsSampleCount !== null) {
      referenceSampleCount = dsSampleCount;
    }

    let sanitizedCount = 0;
    let warnings = null;
    let outColors = null;
    let usedColorBytesPerSample = 0;

    if (maxColorAttachments !== null && rawColorCount > maxColorAttachments) {
      outColors = rawColors.slice(0, maxColorAttachments);
      sanitizedCount += rawColorCount - maxColorAttachments;
      warnings = _appendSanitizeWarning(
        warnings,
        `rp-color-limit-count:${rawColorCount}:${maxColorAttachments}`,
        `render pass: truncated colorAttachments from ${rawColorCount} to device limit maxColorAttachments=${maxColorAttachments}`
      );
    }

    for (let i = 0; i < colorCount; i += 1) {
      const att = rawColors[i];
      if (!att) continue;
      if (isDestroyedAttachmentView(att.view)) {
        if (!outColors) outColors = rawColors.slice(0, colorCount);
        outColors[i] = null;
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          `rp-color-view-invalid:${i}`,
          `render pass: dropped colorAttachments[${i}] with missing or destroyed view`
        );
        continue;
      }
      const attUsage = resolveAttachmentUsage(att.view, colorUsagesInput ? colorUsagesInput[i] : null);
      if (attUsage !== null && (attUsage & GPU_TEXTURE_USAGE_RENDER_ATTACHMENT) === 0) {
        if (!outColors) outColors = rawColors.slice(0, colorCount);
        outColors[i] = null;
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          `rp-color-missing-ra-usage:${i}`,
          `render pass: dropped colorAttachments[${i}] lacking RENDER_ATTACHMENT usage`
        );
        continue;
      }
      const viewFmt = resolveAttachmentFormat(att.view, colorFormatsInput ? colorFormatsInput[i] : null);
      if (viewFmt && isDepthOrStencilTextureFormat(viewFmt)) {
        if (!outColors) outColors = rawColors.slice(0, colorCount);
        outColors[i] = null;
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          `rp-color-ds-format:${i}:${viewFmt}`,
          `render pass: dropped colorAttachments[${i}] with depth-stencil format ${viewFmt}`
        );
        continue;
      }
      if (i !== firstRefSizeIdx) {
        const sz = resolveAttachmentViewSize(
          att.view,
          colorSizesInput ? colorSizesInput[i] || null : null,
          _rpScratchSize
        );
        if (hasReferenceSize && sz && (sz.width !== refWidth || sz.height !== refHeight)) {
          if (!outColors) outColors = rawColors.slice(0, colorCount);
          outColors[i] = null;
          sanitizedCount += 1;
          warnings = _appendSanitizeWarning(
            warnings,
            `rp-color-size-mismatch:${i}:${sz.width}x${sz.height}:${refWidth}x${refHeight}`,
            `render pass: dropped colorAttachments[${i}] (${sz.width}x${sz.height}) mismatched with pass target (${refWidth}x${refHeight})`
          );
          continue;
        }
      }
      const attSampleCount =
        i === firstRefSampleIdx
          ? referenceSampleCount
          : resolveAttachmentSampleCount(
              att.view,
              colorSampleCountsInput ? colorSampleCountsInput[i] : null
            );
      if (
        referenceSampleCount !== null &&
        attSampleCount !== null &&
        attSampleCount !== referenceSampleCount
      ) {
        if (!outColors) outColors = rawColors.slice(0, colorCount);
        outColors[i] = null;
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          `rp-color-sample-mismatch:${i}:${attSampleCount}:${referenceSampleCount}`,
          `render pass: dropped colorAttachments[${i}] (sampleCount=${attSampleCount}) mismatched with pass sampleCount=${referenceSampleCount}`
        );
        continue;
      }
      if (maxColorAttachmentBytesPerSample !== null && viewFmt) {
        const fmtCost = getColorAttachmentByteCost(viewFmt);
        if (fmtCost) {
          const rem = usedColorBytesPerSample % fmtCost.align;
          const aligned = rem === 0 ? usedColorBytesPerSample : usedColorBytesPerSample + (fmtCost.align - rem);
          const nextBytes = aligned + fmtCost.bytes;
          if (nextBytes > maxColorAttachmentBytesPerSample) {
            if (!outColors) outColors = rawColors.slice(0, colorCount);
            outColors[i] = null;
            sanitizedCount += 1;
            warnings = _appendSanitizeWarning(
              warnings,
              `rp-color-bytes-per-sample:${i}:${nextBytes}:${maxColorAttachmentBytesPerSample}`,
              `render pass: dropped colorAttachments[${i}] (${viewFmt}) as cumulative bytes/sample (${nextBytes}) exceeds limit (${maxColorAttachmentBytesPerSample})`
            );
            continue;
          }
          usedColorBytesPerSample = nextBytes;
        }
      }

      let cleanAtt = null;
      if (att.loadOp !== 'load' && att.loadOp !== 'clear') {
        cleanAtt = { ...att, loadOp: 'load' };
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          `rp-color-loadop:${i}`,
          `render pass: normalized invalid colorAttachments[${i}].loadOp to 'load'`
        );
      }
      const effLoadOp = cleanAtt ? cleanAtt.loadOp : att.loadOp;
      if (att.storeOp !== 'store' && att.storeOp !== 'discard') {
        if (!cleanAtt) cleanAtt = { ...att };
        cleanAtt.storeOp = 'store';
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          `rp-color-storeop:${i}`,
          `render pass: normalized invalid colorAttachments[${i}].storeOp to 'store'`
        );
      }
      if (effLoadOp === 'clear' && att.clearValue && typeof att.clearValue === 'object') {
        const cv = att.clearValue;
        const isArr = Array.isArray(cv);
        const r0 = isArr ? cv[0] : cv.r;
        const g0 = isArr ? cv[1] : cv.g;
        const b0 = isArr ? cv[2] : cv.b;
        const a0 = isArr ? cv[3] : cv.a;
        const r = finiteOr(r0, 0) || 0;
        const g = finiteOr(g0, 0) || 0;
        const b = finiteOr(b0, 0) || 0;
        const a = finiteOr(a0, 1) || 0;
        if (
          !Number.isFinite(r0) ||
          !Number.isFinite(g0) ||
          !Number.isFinite(b0) ||
          !Number.isFinite(a0)
        ) {
          if (!cleanAtt) cleanAtt = { ...att };
          cleanAtt.clearValue = { r, g, b, a };
          sanitizedCount += 1;
          warnings = _appendSanitizeWarning(
            warnings,
            `rp-color-clearvalue:${i}`,
            `render pass: sanitized non-finite colorAttachments[${i}].clearValue`
          );
        }
      } else if (effLoadOp !== 'clear' && att.clearValue !== undefined) {
        if (!cleanAtt) cleanAtt = { ...att };
        delete cleanAtt.clearValue;
        sanitizedCount += 1;
      }

      if (att.depthSlice !== undefined) {
        const viewDim =
          (att.view && typeof att.view.dimension === 'string' ? att.view.dimension : null) ||
          (att.view && att.view.viewDesc && typeof att.view.viewDesc.dimension === 'string'
            ? att.view.viewDesc.dimension
            : null) ||
          (att.view && att.view.texture && typeof att.view.texture.dimension === 'string'
            ? att.view.texture.dimension
            : null);
        if (viewDim && viewDim !== '3d') {
          if (!cleanAtt) cleanAtt = { ...att };
          delete cleanAtt.depthSlice;
          sanitizedCount += 1;
          warnings = _appendSanitizeWarning(
            warnings,
            `rp-color-depthslice-non3d:${i}:${viewDim}`,
            `render pass: stripped depthSlice on non-3d colorAttachments[${i}] (${viewDim})`
          );
        } else if (!Number.isInteger(att.depthSlice) || att.depthSlice < 0) {
          if (!cleanAtt) cleanAtt = { ...att };
          cleanAtt.depthSlice = Math.max(0, Math.floor(finiteOr(att.depthSlice, 0)));
          sanitizedCount += 1;
        }
      }

      if (att.resolveTarget) {
        let dropResolveReason = null;
        if (isDestroyedAttachmentView(att.resolveTarget)) {
          dropResolveReason = 'resolveTarget view is missing or destroyed';
        } else {
          const resolveExplicit =
            attachmentSizes && Array.isArray(attachmentSizes.resolveTargets)
              ? attachmentSizes.resolveTargets[i] || null
              : null;
          const resolveSz = resolveAttachmentViewSize(
            att.resolveTarget,
            resolveExplicit,
            _rpScratchResolveSize
          );
          const resolveSc = resolveAttachmentSampleCount(att.resolveTarget, null);
          const resolveFmt = resolveAttachmentFormat(att.resolveTarget, null);
          const resolveUsage = resolveAttachmentUsage(att.resolveTarget, null);
          if (
            hasReferenceSize &&
            resolveSz &&
            (resolveSz.width !== refWidth || resolveSz.height !== refHeight)
          ) {
            dropResolveReason = `size ${resolveSz.width}x${resolveSz.height} != ${refWidth}x${refHeight}`;
          } else if (attSampleCount !== null && attSampleCount <= 1) {
            dropResolveReason = `attachment is single-sampled (sampleCount=${attSampleCount})`;
          } else if (resolveSc !== null && resolveSc !== 1) {
            dropResolveReason = `resolveTarget must be single-sampled (sampleCount=${resolveSc})`;
          } else if (viewFmt && resolveFmt && viewFmt !== resolveFmt) {
            dropResolveReason = `format ${resolveFmt} != ${viewFmt}`;
          } else if (viewFmt && isIntegerTextureFormat(viewFmt)) {
            dropResolveReason = `integer format ${viewFmt} is not resolve-capable`;
          } else if (resolveUsage !== null && (resolveUsage & GPU_TEXTURE_USAGE_RENDER_ATTACHMENT) === 0) {
            dropResolveReason = 'resolveTarget lacks RENDER_ATTACHMENT usage';
          }
        }
        if (dropResolveReason) {
          if (!cleanAtt) cleanAtt = { ...att };
          delete cleanAtt.resolveTarget;
          sanitizedCount += 1;
          warnings = _appendSanitizeWarning(
            warnings,
            `rp-resolve-invalid:${i}:${dropResolveReason}`,
            `render pass: dropped colorAttachments[${i}].resolveTarget (${dropResolveReason})`
          );
        }
      }

      if (cleanAtt) {
        if (!outColors) outColors = rawColors.slice(0, colorCount);
        outColors[i] = cleanAtt;
      }
    }

    let outDs = rawDs;
    let dsChanged = false;
    if (rawDs) {
      const dsFormat = dsFormatInit;
      const dsUsage = dsUsageInit;
      if (dsViewInvalid) {
        outDs = null;
        dsChanged = true;
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          'rp-depth-view-invalid',
          'render pass: dropped depthStencilAttachment with missing or destroyed view'
        );
      } else if (
        hasReferenceSize &&
        dsSize &&
        (dsSize.width !== refWidth || dsSize.height !== refHeight)
      ) {
        outDs = null;
        dsChanged = true;
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          `rp-depth-size-mismatch:${dsSize.width}x${dsSize.height}:${refWidth}x${refHeight}`,
          `render pass: dropped depthStencilAttachment (${dsSize.width}x${dsSize.height}) mismatched with pass target (${refWidth}x${refHeight})`
        );
      } else if (
        referenceSampleCount !== null &&
        dsSampleCount !== null &&
        dsSampleCount !== referenceSampleCount
      ) {
        outDs = null;
        dsChanged = true;
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          `rp-depth-sample-mismatch:${dsSampleCount}:${referenceSampleCount}`,
          `render pass: dropped depthStencilAttachment (sampleCount=${dsSampleCount}) mismatched with pass sampleCount=${referenceSampleCount}`
        );
      } else if (dsFormat && !isDepthOrStencilTextureFormat(dsFormat)) {
        outDs = null;
        dsChanged = true;
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          `rp-depth-non-ds-format:${dsFormat}`,
          `render pass: dropped depthStencilAttachment with non-depth-stencil format ${dsFormat}`
        );
      } else if (dsUsage !== null && (dsUsage & GPU_TEXTURE_USAGE_RENDER_ATTACHMENT) === 0) {
        outDs = null;
        dsChanged = true;
        sanitizedCount += 1;
        warnings = _appendSanitizeWarning(
          warnings,
          'rp-depth-missing-ra-usage',
          'render pass: dropped depthStencilAttachment lacking RENDER_ATTACHMENT usage'
        );
      } else {
        let cleanDs = null;
        const hasDepth = dsFormat ? hasDepthAspect(dsFormat) : null;
        const hasStencil = dsFormat ? hasStencilAspect(dsFormat) : null;

        // Depth aspect rules:
        // 1. Stencil-only format (stencil8): forbid ALL depth fields.
        // 2. depthReadOnly: true -> forbid depthLoadOp / depthStoreOp / depthClearValue.
        // 3. hasDepth && !depthReadOnly -> require valid depthLoadOp ('load'|'clear') & depthStoreOp ('store'|'discard').
        if (hasDepth === false) {
          if (
            rawDs.depthLoadOp !== undefined ||
            rawDs.depthStoreOp !== undefined ||
            rawDs.depthClearValue !== undefined ||
            rawDs.depthReadOnly !== undefined
          ) {
            if (!cleanDs) cleanDs = { ...rawDs };
            delete cleanDs.depthLoadOp;
            delete cleanDs.depthStoreOp;
            delete cleanDs.depthClearValue;
            delete cleanDs.depthReadOnly;
            dsChanged = true;
            sanitizedCount += 1;
            warnings = _appendSanitizeWarning(
              warnings,
              `rp-depth-ops-on-stencil-only:${dsFormat}`,
              `render pass: stripped depth fields on stencil-only attachment (${dsFormat})`
            );
          }
        } else if (rawDs.depthReadOnly) {
          if (
            rawDs.depthLoadOp !== undefined ||
            rawDs.depthStoreOp !== undefined ||
            rawDs.depthClearValue !== undefined
          ) {
            if (!cleanDs) cleanDs = { ...rawDs };
            delete cleanDs.depthLoadOp;
            delete cleanDs.depthStoreOp;
            delete cleanDs.depthClearValue;
            dsChanged = true;
            sanitizedCount += 1;
            warnings = _appendSanitizeWarning(
              warnings,
              'rp-depth-readonly-ops',
              'render pass: stripped depthLoadOp/depthStoreOp/depthClearValue on depthReadOnly attachment'
            );
          }
        } else {
          const hasAnyDepthOp =
            rawDs.depthLoadOp !== undefined ||
            rawDs.depthStoreOp !== undefined ||
            rawDs.depthClearValue !== undefined;
          if (hasDepth === true || hasAnyDepthOp) {
            const rawLoad = rawDs.depthLoadOp;
            const rawStore = rawDs.depthStoreOp;
            const normLoad = rawLoad === 'clear' || rawLoad === 'load' ? rawLoad : 'load';
            const normStore = rawStore === 'discard' || rawStore === 'store' ? rawStore : 'store';
            if (rawLoad !== normLoad || rawStore !== normStore) {
              if (!cleanDs) cleanDs = { ...rawDs };
              cleanDs.depthLoadOp = normLoad;
              cleanDs.depthStoreOp = normStore;
              dsChanged = true;
              sanitizedCount += 1;
              warnings = _appendSanitizeWarning(
                warnings,
                `rp-depth-ops-norm:${String(rawLoad)}:${String(rawStore)}`,
                `render pass: normalized depthLoadOp/depthStoreOp to '${normLoad}'/'${normStore}'`
              );
            }
            if (normLoad === 'clear') {
              const rawClear = rawDs.depthClearValue;
              const clampedClear = Math.min(1, Math.max(0, finiteOr(rawClear, 1))) || 0;
              if (!Number.isFinite(rawClear) || clampedClear !== rawClear) {
                if (!cleanDs) cleanDs = { ...rawDs };
                cleanDs.depthClearValue = clampedClear;
                dsChanged = true;
                sanitizedCount += 1;
                warnings = _appendSanitizeWarning(
                  warnings,
                  `rp-depth-clear-clamp:${rawClear}`,
                  `render pass: clamped depthClearValue ${rawClear} to ${clampedClear}`
                );
              }
            } else if (rawDs.depthClearValue !== undefined) {
              if (!cleanDs) cleanDs = { ...rawDs };
              delete cleanDs.depthClearValue;
              dsChanged = true;
              sanitizedCount += 1;
            }
          }
        }

        // Stencil aspect rules (exact symmetric WebGPU invariants):
        // 1. Depth-only format (depth32float, depth24plus, depth16unorm): forbid ALL stencil fields.
        // 2. stencilReadOnly: true -> forbid stencilLoadOp / stencilStoreOp / stencilClearValue.
        // 3. hasStencil && !stencilReadOnly -> require valid stencilLoadOp & stencilStoreOp.
        if (hasStencil === false) {
          if (
            rawDs.stencilLoadOp !== undefined ||
            rawDs.stencilStoreOp !== undefined ||
            rawDs.stencilClearValue !== undefined ||
            rawDs.stencilReadOnly !== undefined
          ) {
            if (!cleanDs) cleanDs = { ...rawDs };
            delete cleanDs.stencilLoadOp;
            delete cleanDs.stencilStoreOp;
            delete cleanDs.stencilClearValue;
            delete cleanDs.stencilReadOnly;
            dsChanged = true;
            sanitizedCount += 1;
            warnings = _appendSanitizeWarning(
              warnings,
              `rp-stencil-ops-on-depth-only:${dsFormat}`,
              `render pass: stripped stencil fields on depth-only attachment (${dsFormat})`
            );
          }
        } else if (rawDs.stencilReadOnly) {
          if (
            rawDs.stencilLoadOp !== undefined ||
            rawDs.stencilStoreOp !== undefined ||
            rawDs.stencilClearValue !== undefined
          ) {
            if (!cleanDs) cleanDs = { ...rawDs };
            delete cleanDs.stencilLoadOp;
            delete cleanDs.stencilStoreOp;
            delete cleanDs.stencilClearValue;
            dsChanged = true;
            sanitizedCount += 1;
            warnings = _appendSanitizeWarning(
              warnings,
              'rp-stencil-readonly-ops',
              'render pass: stripped stencilLoadOp/stencilStoreOp/stencilClearValue on stencilReadOnly attachment'
            );
          }
        } else {
          const hasAnyStencilOp =
            rawDs.stencilLoadOp !== undefined ||
            rawDs.stencilStoreOp !== undefined ||
            rawDs.stencilClearValue !== undefined;
          if (hasStencil === true || hasAnyStencilOp) {
            const rawSLoad = rawDs.stencilLoadOp;
            const rawSStore = rawDs.stencilStoreOp;
            const normSLoad = rawSLoad === 'clear' || rawSLoad === 'load' ? rawSLoad : 'load';
            const normSStore = rawSStore === 'discard' || rawSStore === 'store' ? rawSStore : 'store';
            if (rawSLoad !== normSLoad || rawSStore !== normSStore) {
              if (!cleanDs) cleanDs = { ...rawDs };
              cleanDs.stencilLoadOp = normSLoad;
              cleanDs.stencilStoreOp = normSStore;
              dsChanged = true;
              sanitizedCount += 1;
              warnings = _appendSanitizeWarning(
                warnings,
                `rp-stencil-ops-norm:${String(rawSLoad)}:${String(rawSStore)}`,
                `render pass: normalized stencilLoadOp/stencilStoreOp to '${normSLoad}'/'${normSStore}'`
              );
            }
            if (normSLoad === 'clear') {
              const rawSClear = rawDs.stencilClearValue;
              const normSClear = finiteOr(rawSClear, 0) >>> 0;
              if (rawSClear !== normSClear) {
                if (!cleanDs) cleanDs = { ...rawDs };
                cleanDs.stencilClearValue = normSClear;
                dsChanged = true;
                sanitizedCount += 1;
              }
            } else if (rawDs.stencilClearValue !== undefined) {
              if (!cleanDs) cleanDs = { ...rawDs };
              delete cleanDs.stencilClearValue;
              dsChanged = true;
              sanitizedCount += 1;
            }
          }
        }
        if (cleanDs) outDs = cleanDs;
      }
    }

    let referenceSize = null;
    if (hasReferenceSize) {
      if (out) {
        let outPool = out._pool;
        if (!outPool) {
          outPool = attachNonEnumerablePool(out, {
            referenceSize: { width: 0, height: 0 },
          });
        }
        referenceSize = outPool.referenceSize;
        referenceSize.width = refWidth;
        referenceSize.height = refHeight;
      } else {
        referenceSize = { width: refWidth, height: refHeight };
      }
    }

    if (outColors === null && !dsChanged) {
      if (out) {
        out.descriptor = descriptor;
        out.referenceSize = referenceSize;
        out.sanitizedCount = 0;
        out.warnings = EMPTY_WARNINGS;
        return out;
      }
      return { descriptor, referenceSize, sanitizedCount: 0, warnings: EMPTY_WARNINGS };
    }
    const outDescriptor = { ...descriptor, colorAttachments: outColors || rawColors || [] };
    if (outDs) {
      outDescriptor.depthStencilAttachment = outDs;
    } else {
      delete outDescriptor.depthStencilAttachment;
    }
    const finalWarnings = warnings || EMPTY_WARNINGS;
    if (out) {
      out.descriptor = outDescriptor;
      out.referenceSize = referenceSize;
      out.sanitizedCount = sanitizedCount;
      out.warnings = finalWarnings;
      return out;
    }
    return { descriptor: outDescriptor, referenceSize, sanitizedCount, warnings: finalWarnings };
  }

  // ---- Zero-alloc scratch factory & binary packet decoders ----

  // W302: factory returning pre-allocated reusable scratch structs & typed buffers for all
  // hot render-state packet decoders so callers (e.g. wgpu_worker.js) can decode thousands of
  // per-frame state packets with zero per-packet object allocations.
  function createRenderStateScratch() {
    const bindGroupLayoutEntry = { binding: 0, visibility: 0 };
    attachNonEnumerablePool(bindGroupLayoutEntry, {
      buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 0 },
      sampler: { type: 'filtering' },
      texture: { sampleType: 'float', viewDimension: '2d', multisampled: false },
      storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' },
    });

    const createTexture2 = {
      id: 0,
      descriptor: {
        size: { width: 1, height: 1, depthOrArrayLayers: 1 },
        mipLevelCount: 1,
        sampleCount: 1,
        dimension: '2d',
        format: 'rgba8unorm',
        usage: 0,
      },
    };
    attachNonEnumerablePool(createTexture2, {
      descriptor: createTexture2.descriptor,
      size: createTexture2.descriptor.size,
      viewFormats: [],
    });

    const beginRenderPassColors = new Array(8);
    for (let i = 0; i < 8; i += 1) {
      beginRenderPassColors[i] = {
        textureId: 0,
        loadOp: 'undefined',
        storeOp: 'undefined',
        view: {},
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      };
    }
    const beginRenderPass = { colors: [], depthStencil: null };
    attachNonEnumerablePool(beginRenderPass, {
      colors: beginRenderPassColors,
      depthStencil: {
        textureId: 0,
        depthLoadOp: 0,
        depthStoreOp: 0,
        stencilLoadOp: 0,
        stencilStoreOp: 0,
        view: {},
        depthClearValue: 1,
        stencilClearValue: 0,
        depthReadOnly: false,
        stencilReadOnly: false,
      },
    });

    const pipelineTargets = new Array(8);
    const pipelineBlends = new Array(8);
    const pipelineBuffers = new Array(8);
    for (let i = 0; i < 8; i += 1) {
      pipelineTargets[i] = { format: 'rgba8unorm', writeMask: 0x0f };
      pipelineBlends[i] = {
        color: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
        alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
      };
      pipelineBuffers[i] = { arrayStride: 0, stepMode: 'vertex', attributes: [] };
    }
    const pipelineAttrs = new Array(16);
    for (let i = 0; i < 16; i += 1) {
      pipelineAttrs[i] = { format: 'float32', offset: 0, shaderLocation: 0 };
    }
    const renderPipelineKey = {
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
      multisample: { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false },
      depthStencil: undefined,
      targets: [],
      buffers: [],
      colorTargetCount: 0,
    };
    attachNonEnumerablePool(renderPipelineKey, {
      targets: pipelineTargets,
      blends: pipelineBlends,
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: false,
        stencilFront: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
        stencilBack: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
        stencilReadMask: 0,
        stencilWriteMask: 0,
        depthBias: 0,
        depthBiasSlopeScale: 0,
        depthBiasClamp: 0,
      },
      buffers: pipelineBuffers,
      attributes: pipelineAttrs,
    });

    const sanitizeRenderPass = {
      descriptor: null,
      referenceSize: null,
      sanitizedCount: 0,
      warnings: EMPTY_WARNINGS,
    };
    attachNonEnumerablePool(sanitizeRenderPass, {
      referenceSize: { width: 0, height: 0 },
    });

    return {
      viewport: { x: 0, y: 0, width: 0, height: 0, minDepth: 0, maxDepth: 1 },
      viewportClamped: { x: 0, y: 0, width: 0, height: 0, minDepth: 0, maxDepth: 1 },
      scissor: { x: 0, y: 0, width: 0, height: 0 },
      scissorClamped: { x: 0, y: 0, width: 0, height: 0 },
      blendConstants: { r: 0, g: 0, b: 0, a: 0 },
      stencilRef: { reference: 0 },
      primitiveTopology: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
      blendComponent: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
      stencilFace: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
      textureViewDesc: {},
      bindGroupLayoutEntry,
      setBindGroup2: { groupIndex: 0, bindGroupId: 0, dynamicOffsetCount: 0, dynamicOffsets: [] },
      sampler2: {
        id: 0,
        descriptor: {
          addressModeU: 'clamp-to-edge',
          addressModeV: 'clamp-to-edge',
          addressModeW: 'clamp-to-edge',
          magFilter: 'nearest',
          minFilter: 'nearest',
          mipmapFilter: 'nearest',
          lodMinClamp: 0,
          lodMaxClamp: 32,
          maxAnisotropy: 1,
        },
      },
      createTexture2,
      beginRenderPass,
      renderPipelineKey,
      sanitizeRenderPass,
      sanitizeBlend: { target: null, stripped: false, reason: null },
      vertexLayoutValidation: { valid: true },
      copyTexture: {
        dstId: 0,
        srcId: 0,
        dstMip: 0,
        srcMip: 0,
        dstX: 0,
        dstY: 0,
        dstZ: 0,
        srcX: 0,
        srcY: 0,
        srcZ: 0,
        width: 0,
        height: 0,
        depthOrArrayLayers: 0,
      },
      clearTexture: {
        textureId: 0,
        flags: 0,
      },
      computeDispatch: {
        skip: false,
        clamped: false,
        x: 0,
        y: 0,
        z: 0,
        maxWorkgroupsPerDimension: DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
        reason: null,
      },
      indirectCheck: {
        valid: true,
        reason: null,
        requiredBytes: 0,
        usage: null,
        bufferSize: null,
      },
      targetSize: { width: 0, height: 0 },
      viewportF32: new Float32Array(6),
      scissorU32: new Uint32Array(4),
      blendConstantsF32: new Float32Array(4),
      dynamicOffsetsU32: new Uint32Array(16),
    };
  }

  // Decodes an ABI v2 CreateTexture2 payload (opcode 35, 40-byte GpuCreateTexture2Payload).
  // Supports an optional pre-allocated `out` scratch target (as 4th arg, or 3rd arg when payloadBytes is omitted).
  function decodeCreateTexture2(view, offset = 0, payloadBytes, out = null) {
    let targetOut = out;
    let explicitPayloadBytes = payloadBytes;
    if (typeof payloadBytes === 'object' && payloadBytes !== null && out === null) {
      targetOut = payloadBytes;
      explicitPayloadBytes = undefined;
    }
    if (!view) {
      return writeCreateTexture2Error(
        targetOut,
        0,
        `CreateTexture2: payload 0 < ${CREATE_TEXTURE2_BYTES} bytes`
      );
    }
    const available =
      explicitPayloadBytes !== undefined ? explicitPayloadBytes : view.byteLength - offset;
    if (
      offset < 0 ||
      available < CREATE_TEXTURE2_BYTES ||
      offset + CREATE_TEXTURE2_BYTES > view.byteLength
    ) {
      return writeCreateTexture2Error(
        targetOut,
        0,
        `CreateTexture2: payload ${available} < ${CREATE_TEXTURE2_BYTES} bytes`
      );
    }
    const id = view.getUint32(offset, true);
    const rawWidth = view.getUint32(offset + 4, true);
    const rawHeight = view.getUint32(offset + 8, true);
    const rawDepth = view.getUint32(offset + 12, true);
    const rawMipLevels = view.getUint32(offset + 16, true);
    const rawSampleCount = view.getUint32(offset + 20, true);
    const usage = view.getUint32(offset + 24, true);
    const dimensionCode = view.getUint8(offset + 28);
    const formatCode = view.getUint8(offset + 29);
    const viewFormatCount = view.getUint8(offset + 30);

    const format = nameOf(TEXTURE_FORMAT_NAMES, formatCode);
    if (formatCode === 0 || !format || format === 'undefined') {
      return writeCreateTexture2Error(
        targetOut,
        id,
        `CreateTexture2 ${id}: invalid texture format code ${formatCode}`
      );
    }
    const dimension = nameOf(TEXTURE_DIMENSION_NAMES, dimensionCode);
    if (!dimension) {
      return writeCreateTexture2Error(
        targetOut,
        id,
        `CreateTexture2 ${id}: invalid dimension ${dimensionCode}`
      );
    }
    if (viewFormatCount > MAX_TEXTURE_VIEW_FORMATS) {
      return writeCreateTexture2Error(
        targetOut,
        id,
        `CreateTexture2 ${id}: view_format_count ${viewFormatCount} > ${MAX_TEXTURE_VIEW_FORMATS}`
      );
    }

    let pool = targetOut ? targetOut._pool : null;
    if (targetOut && !pool) {
      const sizeObj =
        targetOut.descriptor && targetOut.descriptor.size && typeof targetOut.descriptor.size === 'object'
          ? targetOut.descriptor.size
          : { width: 1, height: 1, depthOrArrayLayers: 1 };
      const descObj =
        targetOut.descriptor && typeof targetOut.descriptor === 'object'
          ? targetOut.descriptor
          : {
              size: sizeObj,
              mipLevelCount: 1,
              sampleCount: 1,
              dimension: '2d',
              format: 'rgba8unorm',
              usage: 0,
            };
      descObj.size = sizeObj;
      pool = attachNonEnumerablePool(targetOut, {
        descriptor: descObj,
        size: sizeObj,
        viewFormats: Array.isArray(descObj.viewFormats) ? descObj.viewFormats : [],
      });
    }

    const viewFormats = pool ? pool.viewFormats : [];
    viewFormats.length = 0;
    for (let i = 0; i < viewFormatCount; i += 1) {
      const code = view.getUint8(offset + 32 + i);
      const vf = nameOf(TEXTURE_FORMAT_NAMES, code);
      if (code === 0 || !vf || vf === 'undefined') {
        viewFormats.length = 0;
        return writeCreateTexture2Error(
          targetOut,
          id,
          `CreateTexture2 ${id}: invalid view format code ${code}`
        );
      }
      viewFormats.push(vf);
    }

    const width = Math.max(1, rawWidth);
    const height = dimension === '1d' ? 1 : Math.max(1, rawHeight);
    const depthOrArrayLayers = dimension === '1d' ? 1 : Math.max(1, rawDepth);
    const maxMips = computeMaxMipLevels(width, height, depthOrArrayLayers, dimension);
    const mipLevelCount =
      Number.isFinite(rawMipLevels) && rawMipLevels >= 1
        ? Math.min(maxMips, Math.floor(rawMipLevels))
        : 1;
    const geometryAllowsMsaa =
      dimension === '2d' && mipLevelCount <= 1 && depthOrArrayLayers === 1;
    const sampleCount = rawSampleCount >= 4 && geometryAllowsMsaa ? 4 : 1;

    if (targetOut) {
      const size = pool.size;
      size.width = width;
      size.height = height;
      size.depthOrArrayLayers = depthOrArrayLayers;
      const descriptor = pool.descriptor;
      descriptor.size = size;
      descriptor.mipLevelCount = mipLevelCount;
      descriptor.sampleCount = sampleCount;
      descriptor.dimension = dimension;
      descriptor.format = format;
      descriptor.usage = usage;
      if (viewFormats.length > 0) {
        descriptor.viewFormats = viewFormats;
      } else if ('viewFormats' in descriptor) {
        delete descriptor.viewFormats;
      }
      targetOut.id = id;
      targetOut.descriptor = descriptor;
      if ('error' in targetOut) delete targetOut.error;
      return targetOut;
    }

    const descriptor = {
      size: { width, height, depthOrArrayLayers },
      mipLevelCount,
      sampleCount,
      dimension,
      format,
      usage,
    };
    if (viewFormats.length > 0) descriptor.viewFormats = viewFormats;
    return { id, descriptor };
  }

  // Decodes a 56-byte COPY_TEXTURE (opcode 62) payload.
  // Supports optional `out` (as 4th arg, or 3rd arg when payloadBytes is omitted).
  function decodeCopyTexturePacket(view, offset = 0, payloadBytes, out = null) {
    let targetOut = out;
    let explicitPayloadBytes = payloadBytes;
    if (typeof payloadBytes === 'object' && payloadBytes !== null && out === null) {
      targetOut = payloadBytes;
      explicitPayloadBytes = undefined;
    }
    if (!view || !(offset >= 0)) return null;
    const available =
      explicitPayloadBytes !== undefined ? explicitPayloadBytes : view.byteLength - offset;
    if (!(available >= COPY_TEXTURE_PAYLOAD_BYTES) || !(offset + COPY_TEXTURE_PAYLOAD_BYTES <= view.byteLength)) {
      return null;
    }
    const dst = targetOut || {
      dstId: 0,
      srcId: 0,
      dstMip: 0,
      srcMip: 0,
      dstX: 0,
      dstY: 0,
      dstZ: 0,
      srcX: 0,
      srcY: 0,
      srcZ: 0,
      width: 0,
      height: 0,
      depthOrArrayLayers: 0,
    };
    dst.dstId = view.getUint32(offset, true);
    dst.srcId = view.getUint32(offset + 4, true);
    dst.dstMip = view.getUint32(offset + 8, true);
    dst.srcMip = view.getUint32(offset + 12, true);
    dst.dstX = view.getUint32(offset + 16, true);
    dst.dstY = view.getUint32(offset + 20, true);
    dst.dstZ = view.getUint32(offset + 24, true);
    dst.srcX = view.getUint32(offset + 28, true);
    dst.srcY = view.getUint32(offset + 32, true);
    dst.srcZ = view.getUint32(offset + 36, true);
    dst.width = view.getUint32(offset + 40, true);
    dst.height = view.getUint32(offset + 44, true);
    dst.depthOrArrayLayers = view.getUint32(offset + 48, true);
    return dst;
  }

  // Decodes an 8-byte CLEAR_TEXTURE (opcode 63) payload.
  // Supports optional `out` (as 4th arg, or 3rd arg when payloadBytes is omitted).
  function decodeClearTexturePacket(view, offset = 0, payloadBytes, out = null) {
    let targetOut = out;
    let explicitPayloadBytes = payloadBytes;
    if (typeof payloadBytes === 'object' && payloadBytes !== null && out === null) {
      targetOut = payloadBytes;
      explicitPayloadBytes = undefined;
    }
    if (!view || !(offset >= 0)) return null;
    const available =
      explicitPayloadBytes !== undefined ? explicitPayloadBytes : view.byteLength - offset;
    if (!(available >= CLEAR_TEXTURE_PAYLOAD_BYTES) || !(offset + CLEAR_TEXTURE_PAYLOAD_BYTES <= view.byteLength)) {
      return null;
    }
    const dst = targetOut || { textureId: 0, flags: 0 };
    dst.textureId = view.getUint32(offset, true);
    dst.flags = view.getUint32(offset + 4, true);
    return dst;
  }

  // Decodes a 24-byte SET_VIEWPORT (opcode 28) payload.
  // Optionally writes into pre-allocated `out` and clamps to `targetSize` in-place.
  function decodeViewportPacket(view, offset = 0, out = null, targetSize = null) {
    if (!view || !(offset >= 0) || !(offset + VIEWPORT_PACKET_BYTES <= view.byteLength)) {
      return null;
    }
    const dst = out || { x: 0, y: 0, width: 0, height: 0, minDepth: 0, maxDepth: 1 };
    dst.x = view.getFloat32(offset, true);
    dst.y = view.getFloat32(offset + 4, true);
    dst.width = view.getFloat32(offset + 8, true);
    dst.height = view.getFloat32(offset + 12, true);
    dst.minDepth = view.getFloat32(offset + 16, true);
    dst.maxDepth = view.getFloat32(offset + 20, true);
    if (targetSize) {
      return clampViewportToTarget(dst, targetSize, dst);
    }
    return dst;
  }

  // Decodes a 16-byte SET_SCISSOR_RECT (opcode 29) payload.
  // Optionally writes into pre-allocated `out` and clamps to `targetSize` in-place.
  function decodeScissorPacket(view, offset = 0, out = null, targetSize = null) {
    if (!view || !(offset >= 0) || !(offset + SCISSOR_PACKET_BYTES <= view.byteLength)) {
      return null;
    }
    const dst = out || { x: 0, y: 0, width: 0, height: 0 };
    dst.x = view.getUint32(offset, true);
    dst.y = view.getUint32(offset + 4, true);
    dst.width = view.getUint32(offset + 8, true);
    dst.height = view.getUint32(offset + 12, true);
    if (targetSize) {
      return clampScissorToTarget(dst, targetSize, dst);
    }
    return dst;
  }

  // Decodes a 16-byte SET_BLEND_CONSTANT (opcode 30) payload with W266 NaN/Infinity/-0 sanitization.
  function decodeBlendConstantsPacket(view, offset = 0, out = null) {
    if (!view || !(offset >= 0) || !(offset + BLEND_CONSTANTS_PACKET_BYTES <= view.byteLength)) {
      return null;
    }
    const dst = out || { r: 0, g: 0, b: 0, a: 0 };
    dst.r = finiteOr(view.getFloat32(offset, true), 0) || 0;
    dst.g = finiteOr(view.getFloat32(offset + 4, true), 0) || 0;
    dst.b = finiteOr(view.getFloat32(offset + 8, true), 0) || 0;
    dst.a = finiteOr(view.getFloat32(offset + 12, true), 0) || 0;
    return dst;
  }

  // Decodes a 4-byte SET_STENCIL_REFERENCE (opcode 31) payload.
  function decodeStencilRefPacket(view, offset = 0, out = null) {
    if (!view || !(offset >= 0) || !(offset + STENCIL_REF_PACKET_BYTES <= view.byteLength)) {
      return null;
    }
    const dst = out || { reference: 0 };
    dst.reference = view.getUint32(offset, true);
    return dst;
  }

  // Decodes the 5-byte primitive state block (topology, stripIndexFormat, frontFace, cullMode, unclippedDepth).
  function decodePrimitiveTopologyPacket(view, offset = 0, out = null) {
    if (!view || !(offset >= 0) || !(offset + PRIMITIVE_TOPOLOGY_PACKET_BYTES <= view.byteLength)) {
      return null;
    }
    const topology = nameOf(PRIMITIVE_TOPOLOGY_NAMES, view.getUint8(offset)) || 'triangle-list';
    const stripIndexFormat = view.getUint8(offset + 1);
    const frontFace = nameOf(FRONT_FACE_NAMES, view.getUint8(offset + 2)) || 'ccw';
    const cullMode = nameOf(CULL_MODE_NAMES, view.getUint8(offset + 3)) || 'none';
    const unclippedDepth = view.getUint8(offset + 4) !== 0;
    const dst = out || { topology, frontFace, cullMode };
    dst.topology = topology;
    dst.frontFace = frontFace;
    dst.cullMode = cullMode;
    if (stripIndexFormat !== 0 && (topology === 'triangle-strip' || topology === 'line-strip')) {
      const idxFormat = nameOf(INDEX_FORMAT_NAMES, stripIndexFormat);
      if (idxFormat && idxFormat !== 'undefined') {
        dst.stripIndexFormat = idxFormat;
      } else if ('stripIndexFormat' in dst) {
        delete dst.stripIndexFormat;
      }
    } else if ('stripIndexFormat' in dst) {
      delete dst.stripIndexFormat;
    }
    if (unclippedDepth) {
      dst.unclippedDepth = true;
    } else if ('unclippedDepth' in dst) {
      delete dst.unclippedDepth;
    }
    return dst;
  }

  // Decodes a SET_BIND_GROUP2 (opcode 33) payload (16-byte header + dynamicOffsetCount * 4 bytes).
  // Supports optional `out` (as 4th arg, or 3rd arg when payloadBytes is omitted).
  function decodeSetBindGroup2Packet(view, offset = 0, payloadBytes, out = null) {
    let targetOut = out;
    let explicitPayloadBytes = payloadBytes;
    if (typeof payloadBytes === 'object' && payloadBytes !== null && out === null) {
      targetOut = payloadBytes;
      explicitPayloadBytes = undefined;
    }
    if (!view || !(offset >= 0)) return null;
    const available =
      explicitPayloadBytes !== undefined ? explicitPayloadBytes : view.byteLength - offset;
    if (!(available >= 16) || !(offset + 16 <= view.byteLength)) return null;
    const groupIndex = view.getUint32(offset, true);
    const bindGroupId = view.getUint32(offset + 4, true);
    const count = view.getUint32(offset + 8, true);
    const required = 16 + count * 4;
    if (!(required <= available) || !(offset + required <= view.byteLength)) return null;
    const dst = targetOut || {
      groupIndex: 0,
      bindGroupId: 0,
      dynamicOffsetCount: 0,
      dynamicOffsets: [],
    };
    dst.groupIndex = groupIndex;
    dst.bindGroupId = bindGroupId;
    dst.dynamicOffsetCount = count;
    if (!Array.isArray(dst.dynamicOffsets)) {
      dst.dynamicOffsets = [];
    }
    const offsets = dst.dynamicOffsets;
    offsets.length = count;
    for (let i = 0; i < count; i += 1) {
      offsets[i] = view.getUint32(offset + 16 + i * 4, true);
    }
    return dst;
  }

  // Decodes a 24-byte CREATE_SAMPLER2 (opcode 34) payload.
  function decodeSampler2Packet(view, offset = 0, out = null) {
    if (!view || offset < 0 || offset + SAMPLER2_PACKET_BYTES > view.byteLength) {
      return null;
    }
    const id = view.getUint32(offset, true);
    const dst = out || {
      id: 0,
      descriptor: {
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
        addressModeW: 'clamp-to-edge',
        magFilter: 'nearest',
        minFilter: 'nearest',
        mipmapFilter: 'nearest',
        lodMinClamp: 0,
        lodMaxClamp: 32,
        maxAnisotropy: 1,
      },
    };
    if (!dst.descriptor || typeof dst.descriptor !== 'object') {
      dst.descriptor = {};
    }
    const desc = dst.descriptor;
    desc.addressModeU = nameOf(ADDRESS_MODE_NAMES, view.getUint8(offset + 4)) || 'clamp-to-edge';
    desc.addressModeV = nameOf(ADDRESS_MODE_NAMES, view.getUint8(offset + 5)) || 'clamp-to-edge';
    desc.addressModeW = nameOf(ADDRESS_MODE_NAMES, view.getUint8(offset + 6)) || 'clamp-to-edge';
    desc.magFilter = nameOf(FILTER_MODE_NAMES, view.getUint8(offset + 7)) || 'nearest';
    desc.minFilter = nameOf(FILTER_MODE_NAMES, view.getUint8(offset + 8)) || 'nearest';
    desc.mipmapFilter = nameOf(FILTER_MODE_NAMES, view.getUint8(offset + 9)) || 'nearest';
    desc.lodMinClamp = view.getFloat32(offset + 16, true);
    desc.lodMaxClamp = view.getFloat32(offset + 20, true);
    desc.maxAnisotropy = Math.max(1, view.getUint16(offset + 12, true));
    const compare = view.getUint8(offset + 10);
    if (compare !== 0) {
      desc.compare = nameOf(COMPARE_FUNCTION_NAMES, compare);
    } else if ('compare' in desc) {
      delete desc.compare;
    }
    dst.id = id;
    return dst;
  }

  const MONOMORPHIC_VIEW_DESC_TAG = Symbol.for('PlayGta6.MonomorphicTextureViewDesc');

  function createMonomorphicTextureViewDesc() {
    const obj = {
      format: undefined,
      dimension: undefined,
      aspect: undefined,
      baseMipLevel: undefined,
      mipLevelCount: undefined,
      baseArrayLayer: undefined,
      arrayLayerCount: undefined,
    };
    Object.defineProperty(obj, MONOMORPHIC_VIEW_DESC_TAG, {
      value: true,
      enumerable: false,
      configurable: false,
      writable: false,
    });
    return obj;
  }

  function isMonomorphicTextureViewDesc(obj) {
    return Boolean(obj && obj[MONOMORPHIC_VIEW_DESC_TAG] === true);
  }

  function decodeTextureViewDesc(view, offset = 0, out = null) {
    if (!view || !(offset >= 0) || !(offset + TEXTURE_VIEW_DESC_BYTES <= view.byteLength)) {
      return null;
    }
    // Fast path: all-zero 16-byte default view descriptor (most render pass attachments).
    const w0 = view.getUint32(offset, true);
    const w1 = view.getUint32(offset + 4, true);
    const w2 = view.getUint32(offset + 8, true);
    const w3 = view.getUint32(offset + 12, true);
    const isMono = Boolean(out && out[MONOMORPHIC_VIEW_DESC_TAG] === true);
    if ((w0 | w1 | w2 | w3) === 0) {
      if (!out) return {};
      if (isMono) {
        out.format = undefined;
        out.dimension = undefined;
        out.aspect = undefined;
        out.baseMipLevel = undefined;
        out.mipLevelCount = undefined;
        out.baseArrayLayer = undefined;
        out.arrayLayerCount = undefined;
        return out;
      }
      if ('format' in out) delete out.format;
      if ('dimension' in out) delete out.dimension;
      if ('aspect' in out) delete out.aspect;
      if ('baseMipLevel' in out) delete out.baseMipLevel;
      if ('mipLevelCount' in out) delete out.mipLevelCount;
      if ('baseArrayLayer' in out) delete out.baseArrayLayer;
      if ('arrayLayerCount' in out) delete out.arrayLayerCount;
      return out;
    }
    const desc = out || {};
    const format = w0 & 0xff;
    const dimension = (w0 >>> 8) & 0xff;
    const aspect = (w0 >>> 16) & 0xff;
    const baseMipLevel = w1 & 0xffff;
    const mipLevelCount = w1 >>> 16;
    const baseArrayLayer = w2;
    const arrayLayerCount = w3;
    if (isMono) {
      desc.format = format !== 0 ? nameOf(TEXTURE_FORMAT_NAMES, format) : undefined;
      desc.dimension = dimension !== 0 ? nameOf(VIEW_DIMENSION_NAMES, dimension) : undefined;
      desc.aspect = aspect !== 0 ? nameOf(TEXTURE_ASPECT_NAMES, aspect) : undefined;
      desc.baseMipLevel = baseMipLevel !== 0 ? baseMipLevel : undefined;
      desc.mipLevelCount = mipLevelCount !== 0 ? mipLevelCount : undefined;
      desc.baseArrayLayer = baseArrayLayer !== 0 ? baseArrayLayer : undefined;
      desc.arrayLayerCount = arrayLayerCount !== 0 ? arrayLayerCount : undefined;
      return desc;
    }
    if (format !== 0) desc.format = nameOf(TEXTURE_FORMAT_NAMES, format);
    else if (out && 'format' in desc) delete desc.format;
    if (dimension !== 0) desc.dimension = nameOf(VIEW_DIMENSION_NAMES, dimension);
    else if (out && 'dimension' in desc) delete desc.dimension;
    if (aspect !== 0) desc.aspect = nameOf(TEXTURE_ASPECT_NAMES, aspect);
    else if (out && 'aspect' in desc) delete desc.aspect;
    if (baseMipLevel !== 0) desc.baseMipLevel = baseMipLevel;
    else if (out && 'baseMipLevel' in desc) delete desc.baseMipLevel;
    if (mipLevelCount !== 0) desc.mipLevelCount = mipLevelCount;
    else if (out && 'mipLevelCount' in desc) delete desc.mipLevelCount;
    if (baseArrayLayer !== 0) desc.baseArrayLayer = baseArrayLayer;
    else if (out && 'baseArrayLayer' in desc) delete desc.baseArrayLayer;
    if (arrayLayerCount !== 0) desc.arrayLayerCount = arrayLayerCount;
    else if (out && 'arrayLayerCount' in desc) delete desc.arrayLayerCount;
    return desc;
  }

  function decodeBindGroupLayoutEntry(view, offset = 0, out = null) {
    if (!view || offset < 0 || offset + BIND_GROUP_LAYOUT_ENTRY_BYTES > view.byteLength) {
      return null;
    }
    const binding = view.getUint32(offset, true);
    let visibility = view.getUint32(offset + 4, true) & GPU_SHADER_STAGE_ALL_MASK;
    const type = view.getUint8(offset + 8);
    const subtype = view.getUint8(offset + 9);
    const dimension = view.getUint8(offset + 10);
    const flags = view.getUint8(offset + 11);
    const storageFormat = view.getUint8(offset + 12);
    const bindingArraySize = view.getUint16(offset + 14, true);
    const viewDimension = dimension !== 0 ? nameOf(VIEW_DIMENSION_NAMES, dimension) : '2d';

    let bufferType;
    let samplerType;
    let sampleType;
    let access;
    let format;
    if (type === BINDING_LAYOUT_TYPE.BUFFER) {
      bufferType = nameOf(BUFFER_BINDING_TYPE_NAMES, subtype);
      if (!bufferType) return null;
      // WebGPU forbids read-write 'storage' buffers in the vertex stage (e.g., root-signature layouts
      // that tag all entries Vertex|Fragment). Strip the illegal VERTEX visibility bit cleanly.
      if (bufferType === 'storage' && (visibility & GPU_SHADER_STAGE_VERTEX) !== 0) {
        visibility &= ~GPU_SHADER_STAGE_VERTEX;
      }
    } else if (type === BINDING_LAYOUT_TYPE.SAMPLER) {
      samplerType = nameOf(SAMPLER_BINDING_TYPE_NAMES, subtype);
      if (!samplerType) return null;
    } else if (type === BINDING_LAYOUT_TYPE.TEXTURE) {
      sampleType = nameOf(TEXTURE_SAMPLE_TYPE_NAMES, subtype);
      if (!sampleType || !viewDimension || viewDimension === 'undefined') return null;
    } else if (type === BINDING_LAYOUT_TYPE.STORAGE_TEXTURE) {
      access = nameOf(STORAGE_TEXTURE_ACCESS_NAMES, subtype);
      format = storageFormat !== 0 ? nameOf(TEXTURE_FORMAT_NAMES, storageFormat) : undefined;
      if (!access || !format || format === 'undefined' || !viewDimension || viewDimension === 'undefined') {
        return null;
      }
      if ((access === 'write-only' || access === 'read-write') && (visibility & GPU_SHADER_STAGE_VERTEX) !== 0) {
        visibility &= ~GPU_SHADER_STAGE_VERTEX;
      }
    } else {
      return null;
    }

    let pool = null;
    let entry;
    if (out) {
      entry = out;
      pool =
        out._pool ||
        attachNonEnumerablePool(out, {
          buffer: { type: 'uniform', hasDynamicOffset: false, minBindingSize: 0 },
          sampler: { type: 'filtering' },
          texture: { sampleType: 'float', viewDimension: '2d', multisampled: false },
          storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' },
        });
      if ('buffer' in entry) delete entry.buffer;
      if ('sampler' in entry) delete entry.sampler;
      if ('texture' in entry) delete entry.texture;
      if ('storageTexture' in entry) delete entry.storageTexture;
      entry.binding = binding;
      entry.visibility = visibility;
    } else {
      entry = { binding, visibility };
    }

    if (type === BINDING_LAYOUT_TYPE.BUFFER) {
      const mbsLo = view.getUint32(offset + 16, true);
      const mbsHi = view.getUint32(offset + 20, true);
      const minBindingSize =
        mbsHi === 0
          ? mbsLo
          : mbsHi < 0x200000
            ? mbsHi * 4294967296 + mbsLo
            : Number(view.getBigUint64(offset + 16, true));
      if (pool) {
        const b = pool.buffer;
        b.type = bufferType;
        b.hasDynamicOffset = (flags & 0x1) !== 0;
        b.minBindingSize = minBindingSize;
        entry.buffer = b;
      } else {
        entry.buffer = {
          type: bufferType,
          hasDynamicOffset: (flags & 0x1) !== 0,
          minBindingSize,
        };
      }
    } else if (type === BINDING_LAYOUT_TYPE.SAMPLER) {
      if (pool) {
        pool.sampler.type = samplerType;
        entry.sampler = pool.sampler;
      } else {
        entry.sampler = { type: samplerType };
      }
    } else if (type === BINDING_LAYOUT_TYPE.TEXTURE) {
      if (pool) {
        const t = pool.texture;
        t.sampleType = sampleType;
        t.viewDimension = viewDimension;
        t.multisampled = (flags & 0x2) !== 0;
        entry.texture = t;
      } else {
        entry.texture = {
          sampleType,
          viewDimension,
          multisampled: (flags & 0x2) !== 0,
        };
      }
    } else {
      if (pool) {
        const st = pool.storageTexture;
        st.access = access;
        st.format = format;
        st.viewDimension = viewDimension;
        entry.storageTexture = st;
      } else {
        entry.storageTexture = {
          access,
          format,
          viewDimension,
        };
      }
    }
    if (bindingArraySize >= 1) {
      entry.bindingArraySize = bindingArraySize;
    } else if (out && 'bindingArraySize' in entry) {
      delete entry.bindingArraySize;
    }
    return entry;
  }

  function decodeBlendComponent(view, offset = 0, out = null) {
    if (!view || offset < 0 || offset + 3 > view.byteLength) {
      return null;
    }
    const operation = nameOf(BLEND_OPERATION_NAMES, view.getUint8(offset)) || 'add';
    const srcFactor = nameOf(BLEND_FACTOR_NAMES, view.getUint8(offset + 1)) || 'one';
    const dstFactor = nameOf(BLEND_FACTOR_NAMES, view.getUint8(offset + 2)) || 'zero';
    if (out) {
      out.operation = operation;
      out.srcFactor = srcFactor;
      out.dstFactor = dstFactor;
      return out;
    }
    return { operation, srcFactor, dstFactor };
  }

  function decodeStencilFace(view, offset = 0, out = null) {
    if (!view || offset < 0 || offset + 4 > view.byteLength) {
      return null;
    }
    const compareCode = view.getUint8(offset);
    const compareRaw = compareCode !== 0 ? nameOf(COMPARE_FUNCTION_NAMES, compareCode) : undefined;
    const compare = compareRaw && compareRaw !== 'undefined' ? compareRaw : 'always';
    const failOp = nameOf(STENCIL_OPERATION_NAMES, view.getUint8(offset + 1)) || 'keep';
    const depthFailOp = nameOf(STENCIL_OPERATION_NAMES, view.getUint8(offset + 2)) || 'keep';
    const passOp = nameOf(STENCIL_OPERATION_NAMES, view.getUint8(offset + 3)) || 'keep';
    if (out) {
      out.compare = compare;
      out.failOp = failOp;
      out.depthFailOp = depthFailOp;
      out.passOp = passOp;
      return out;
    }
    return { compare, failOp, depthFailOp, passOp };
  }

  // Decodes a GpuRenderPipelineKey at `base` into the GPURenderPipelineDescriptor parts it determines.
  // Returns { primitive, multisample, depthStencil?, targets, buffers, colorTargetCount }.
  // When `out` is provided, reuses pooled sub-objects and resets all dirty fields for zero-alloc decoding.
  function decodeRenderPipelineKey(view, base = 0, out = null) {
    if (!view || base < 0 || base + KEY_SIZE > view.byteLength) {
      return null;
    }
    let pool = out ? out._pool : null;
    if (out && !pool) {
      const pTargets = new Array(8);
      const pBlends = new Array(8);
      const pBuffers = new Array(8);
      for (let i = 0; i < 8; i += 1) {
        pTargets[i] = { format: 'rgba8unorm', writeMask: 0x0f };
        pBlends[i] = {
          color: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
          alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
        };
        pBuffers[i] = { arrayStride: 0, stepMode: 'vertex', attributes: [] };
      }
      const pAttrs = new Array(16);
      for (let i = 0; i < 16; i += 1) {
        pAttrs[i] = { format: 'float32', offset: 0, shaderLocation: 0 };
      }
      pool = attachNonEnumerablePool(out, {
        targets: pTargets,
        blends: pBlends,
        depthStencil: {
          format: 'depth24plus',
          depthWriteEnabled: false,
          stencilFront: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
          stencilBack: { compare: 'always', failOp: 'keep', depthFailOp: 'keep', passOp: 'keep' },
          stencilReadMask: 0,
          stencilWriteMask: 0,
          depthBias: 0,
          depthBiasSlopeScale: 0,
          depthBiasClamp: 0,
        },
        buffers: pBuffers,
        attributes: pAttrs,
      });
    }

    const colorTargetCount = Math.min(view.getUint32(base + 20, true), 8);
    let targets;
    if (out) {
      targets = Array.isArray(out.targets) ? out.targets : [];
      targets.length = colorTargetCount;
    } else {
      targets = new Array(colorTargetCount);
    }
    for (let i = 0; i < colorTargetCount; i += 1) {
      const o = base + 24 + 12 * i;
      const format = view.getUint8(o);
      if (format === 0) {
        targets[i] = null;
        continue;
      }
      const targetFormat = nameOf(TEXTURE_FORMAT_NAMES, format);
      const writeMask = view.getUint8(o + 2) & 0x0f;
      const blendEnable = view.getUint8(o + 1) !== 0;
      if (pool) {
        const target = pool.targets[i];
        target.format = targetFormat;
        target.writeMask = writeMask;
        if (blendEnable) {
          const blend = pool.blends[i];
          decodeBlendComponent(view, o + 4, blend.color);
          decodeBlendComponent(view, o + 8, blend.alpha);
          target.blend = blend;
        } else if ('blend' in target) {
          delete target.blend;
        }
        targets[i] = target;
      } else {
        const target = { format: targetFormat, writeMask };
        if (blendEnable) {
          target.blend = {
            color: decodeBlendComponent(view, o + 4),
            alpha: decodeBlendComponent(view, o + 8),
          };
        }
        targets[i] = target;
      }
    }

    const ds = base + 120;
    let depthStencil;
    const dsFormat = view.getUint8(ds);
    const dsFormatName = dsFormat !== 0 ? nameOf(TEXTURE_FORMAT_NAMES, dsFormat) : undefined;
    if (dsFormatName && dsFormatName !== 'undefined') {
      const hasDepth = isDepthTextureFormat(dsFormatName);
      const rawDepthCompare = view.getUint8(ds + 2);
      const mappedCompare = rawDepthCompare !== 0 ? nameOf(COMPARE_FUNCTION_NAMES, rawDepthCompare) : undefined;
      const validCompare = mappedCompare && mappedCompare !== 'undefined' ? mappedCompare : undefined;
      if (pool) {
        depthStencil = pool.depthStencil;
        depthStencil.format = dsFormatName;
        depthStencil.depthWriteEnabled = hasDepth ? Boolean(view.getUint8(ds + 1) !== 0) : false;
        decodeStencilFace(view, ds + 4, depthStencil.stencilFront);
        decodeStencilFace(view, ds + 8, depthStencil.stencilBack);
        depthStencil.stencilReadMask = view.getUint32(ds + 12, true);
        depthStencil.stencilWriteMask = view.getUint32(ds + 16, true);
        depthStencil.depthBias = view.getInt32(ds + 20, true);
        depthStencil.depthBiasSlopeScale = finiteOr(view.getFloat32(ds + 24, true), 0);
        depthStencil.depthBiasClamp = finiteOr(view.getFloat32(ds + 28, true), 0);
        if (hasDepth) {
          depthStencil.depthCompare = validCompare || 'always';
        } else if (validCompare === 'always') {
          depthStencil.depthCompare = 'always';
        } else if ('depthCompare' in depthStencil) {
          delete depthStencil.depthCompare;
        }
      } else {
        depthStencil = {
          format: dsFormatName,
          depthWriteEnabled: hasDepth ? Boolean(view.getUint8(ds + 1) !== 0) : false,
          stencilFront: decodeStencilFace(view, ds + 4),
          stencilBack: decodeStencilFace(view, ds + 8),
          stencilReadMask: view.getUint32(ds + 12, true),
          stencilWriteMask: view.getUint32(ds + 16, true),
          depthBias: view.getInt32(ds + 20, true),
          depthBiasSlopeScale: finiteOr(view.getFloat32(ds + 24, true), 0),
          depthBiasClamp: finiteOr(view.getFloat32(ds + 28, true), 0),
        };
        if (hasDepth) {
          // Depth-containing formats (e.g. depth24plus-stencil8, depth32float) must always carry a
          // valid GPUCompareFunction; default to 'always' when depth test is disabled (code 0).
          depthStencil.depthCompare = validCompare || 'always';
        } else if (validCompare === 'always') {
          depthStencil.depthCompare = 'always';
        }
      }
    }

    const primitiveOut = out && out.primitive && typeof out.primitive === 'object' ? out.primitive : null;
    const primitive = decodePrimitiveTopologyPacket(view, base + 152, primitiveOut);

    const ms = base + 160;
    let multisample;
    if (out && out.multisample && typeof out.multisample === 'object') {
      multisample = out.multisample;
      multisample.count = view.getUint32(ms, true) || 1;
      multisample.mask = view.getUint32(ms + 4, true);
      multisample.alphaToCoverageEnabled = view.getUint8(ms + 8) !== 0;
    } else {
      multisample = {
        count: view.getUint32(ms, true) || 1,
        mask: view.getUint32(ms + 4, true),
        alphaToCoverageEnabled: view.getUint8(ms + 8) !== 0,
      };
    }

    const bufferCount = Math.min(view.getUint32(base + 172, true), 8);
    const attributeCount = Math.min(view.getUint32(base + 176, true), 16);
    let buffers;
    if (out) {
      buffers = Array.isArray(out.buffers) ? out.buffers : [];
      buffers.length = bufferCount;
    } else {
      buffers = new Array(bufferCount);
    }
    for (let i = 0; i < bufferCount; i += 1) {
      const o = base + 180 + 8 * i;
      const stepMode = view.getUint8(o + 4);
      if (stepMode === 0) {
        buffers[i] = null;
        continue;
      }
      if (pool) {
        const slot = pool.buffers[i];
        slot.arrayStride = view.getUint32(o, true);
        slot.stepMode = nameOf(VERTEX_STEP_MODE_NAMES, stepMode);
        slot.attributes.length = 0;
        buffers[i] = slot;
      } else {
        buffers[i] = {
          arrayStride: view.getUint32(o, true),
          stepMode: nameOf(VERTEX_STEP_MODE_NAMES, stepMode),
          attributes: [],
        };
      }
    }
    for (let i = 0; i < attributeCount; i += 1) {
      const o = base + 244 + 8 * i;
      const bufferIndex = view.getUint8(o + 6);
      if (bufferIndex >= bufferCount) continue;
      const slot = buffers[bufferIndex];
      if (!slot) continue;
      if (pool) {
        const attr = pool.attributes[i];
        attr.format = nameOf(VERTEX_FORMAT_NAMES, view.getUint8(o + 4));
        attr.offset = view.getUint32(o, true);
        attr.shaderLocation = view.getUint8(o + 5);
        slot.attributes.push(attr);
      } else {
        slot.attributes.push({
          format: nameOf(VERTEX_FORMAT_NAMES, view.getUint8(o + 4)),
          offset: view.getUint32(o, true),
          shaderLocation: view.getUint8(o + 5),
        });
      }
    }

    if (out) {
      out.primitive = primitive;
      out.multisample = multisample;
      out.depthStencil = depthStencil;
      out.targets = targets;
      out.buffers = buffers;
      out.colorTargetCount = colorTargetCount;
      return out;
    }
    return { primitive, multisample, depthStencil, targets, buffers, colorTargetCount };
  }

  function decodeBeginRenderPass(view, offset = 0, out = null) {
    if (!view || !(offset >= 0) || !(offset + BEGIN_RENDER_PASS_BYTES <= view.byteLength)) {
      return null;
    }
    let pool = out ? out._pool : null;
    if (out && !pool) {
      const useMonoViews = Boolean(out._monomorphicViews === true);
      const pColors = new Array(8);
      for (let i = 0; i < 8; i += 1) {
        pColors[i] = {
          textureId: 0,
          loadOp: 'undefined',
          storeOp: 'undefined',
          view: useMonoViews ? createMonomorphicTextureViewDesc() : {},
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        };
      }
      pool = attachNonEnumerablePool(out, {
        colors: pColors,
        depthStencil: {
          textureId: 0,
          depthLoadOp: 0,
          depthStoreOp: 0,
          stencilLoadOp: 0,
          stencilStoreOp: 0,
          view: useMonoViews ? createMonomorphicTextureViewDesc() : {},
          depthClearValue: 1,
          stencilClearValue: 0,
          depthReadOnly: false,
          stencilReadOnly: false,
        },
      });
    }

    const colorCount = Math.min(view.getUint32(offset, true), 8);
    let colors;
    if (out) {
      colors = Array.isArray(out.colors) ? out.colors : [];
      colors.length = colorCount;
    } else {
      colors = new Array(colorCount);
    }
    for (let i = 0; i < colorCount; i += 1) {
      const o = offset + 8 + 40 * i;
      const textureId = view.getUint32(o, true);
      if (textureId === 0) {
        colors[i] = null;
        continue;
      }
      if (pool) {
        const slot = pool.colors[i];
        slot.textureId = textureId;
        slot.loadOp = nameOf(LOAD_OP_NAMES, view.getUint8(o + 4));
        slot.storeOp = nameOf(STORE_OP_NAMES, view.getUint8(o + 5));
        decodeTextureViewDesc(view, o + 8, slot.view);
        slot.clearValue.r = view.getFloat32(o + 24, true);
        slot.clearValue.g = view.getFloat32(o + 28, true);
        slot.clearValue.b = view.getFloat32(o + 32, true);
        slot.clearValue.a = view.getFloat32(o + 36, true);
        colors[i] = slot;
      } else {
        colors[i] = {
          textureId,
          loadOp: nameOf(LOAD_OP_NAMES, view.getUint8(o + 4)),
          storeOp: nameOf(STORE_OP_NAMES, view.getUint8(o + 5)),
          view: decodeTextureViewDesc(view, o + 8),
          clearValue: {
            r: view.getFloat32(o + 24, true),
            g: view.getFloat32(o + 28, true),
            b: view.getFloat32(o + 32, true),
            a: view.getFloat32(o + 36, true),
          },
        };
      }
    }
    const d = offset + 328;
    let depthStencil = null;
    const dsTexture = view.getUint32(d, true);
    if (dsTexture !== 0) {
      if (pool) {
        depthStencil = pool.depthStencil;
        depthStencil.textureId = dsTexture;
        depthStencil.depthLoadOp = view.getUint8(d + 4);
        depthStencil.depthStoreOp = view.getUint8(d + 5);
        depthStencil.stencilLoadOp = view.getUint8(d + 6);
        depthStencil.stencilStoreOp = view.getUint8(d + 7);
        decodeTextureViewDesc(view, d + 8, depthStencil.view);
        depthStencil.depthClearValue = view.getFloat32(d + 24, true);
        depthStencil.stencilClearValue = view.getUint32(d + 28, true);
        depthStencil.depthReadOnly = view.getUint8(d + 32) !== 0;
        depthStencil.stencilReadOnly = view.getUint8(d + 33) !== 0;
      } else {
        depthStencil = {
          textureId: dsTexture,
          depthLoadOp: view.getUint8(d + 4),
          depthStoreOp: view.getUint8(d + 5),
          stencilLoadOp: view.getUint8(d + 6),
          stencilStoreOp: view.getUint8(d + 7),
          view: decodeTextureViewDesc(view, d + 8),
          depthClearValue: view.getFloat32(d + 24, true),
          stencilClearValue: view.getUint32(d + 28, true),
          depthReadOnly: view.getUint8(d + 32) !== 0,
          stencilReadOnly: view.getUint8(d + 33) !== 0,
        };
      }
    }
    if (out) {
      out.colors = colors;
      out.depthStencil = depthStencil;
      return out;
    }
    return { colors, depthStencil };
  }

  const exportedApi = Object.freeze({
    // Scratch factory & binary packet decoders
    createRenderStateScratch,
    createMonomorphicTextureViewDesc,
    isMonomorphicTextureViewDesc,
    decodeViewportPacket,
    decodeScissorPacket,
    decodeBlendConstantsPacket,
    decodeStencilRefPacket,
    decodePrimitiveTopologyPacket,
    decodeBlendComponent,
    decodeStencilFace,
    decodeSetBindGroup2Packet,
    decodeSampler2Packet,
    decodeTextureViewDesc,
    decodeBindGroupLayoutEntry,
    decodeCreateTexture2,
    decodeRenderPipelineKey,
    decodeBeginRenderPass,
    decodeCopyTexturePacket,
    decodeClearTexturePacket,
    // Descriptor normalizers & validators
    clampViewportToTarget,
    isViewportClamped,
    clampScissorToTarget,
    isScissorClamped,
    sanitizeTextureDescriptor,
    sanitizeColorTargetBlendState,
    sanitizeRenderPassAttachments,
    sanitizeSamplerDescriptor,
    validateIndirectCommand,
    validateComputeDispatch,
    validateVertexBufferLayouts,
    normalizeDynamicOffsets,
    dynamicOffsetIndicesForLayoutEntries,
    buildTextureViewKey,
    resolveAttachmentViewSize,
    resolveAttachmentSampleCount,
    resolveAttachmentFormat,
    resolveAttachmentUsage,
    COLOR_ATTACHMENT_BYTE_COSTS,
    DEFAULT_MAX_COLOR_ATTACHMENTS,
    getColorAttachmentByteCost,
    computeColorAttachmentBytesPerSample,
    isDestroyedAttachmentView,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6RenderPassPacketCodec = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6RenderPassPacketCodec = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
