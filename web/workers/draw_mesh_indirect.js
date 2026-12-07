'use strict';

// Mesh-shader compute-then-draw orchestration, GPU-clamped indirect draw/dispatch
// helpers, multi-pass instanced draw helpers, indirect draw core, and draw-state
// validation / normalization / fallback-profile selection / RectList expansion
// extracted from web/workers/draw_executor.js (Wave-14 Track 2 / Issue #2353).
//
// Zero external dependencies (lazy optional lookup for web/workers/indirect_draw.js);
// UMD export for classic Web Workers (importScripts + globalThis.PlayGta6DrawMeshIndirect)
// and Node.js CommonJS (module.exports).

(function (root) {
  const FALLBACK_PROFILE = Object.freeze({
    DEFAULT: 'default',
    FULLSCREEN_TRIANGLE_CBV: 'fullscreen_triangle_cbv',
    TEXTURED_QUAD_24B: 'textured_quad_24b',
    SPLASH_RECT_24B: 'splash_rect_24b',
  });

  const FALLBACK_PROFILE_ALIASES = Object.freeze({
    default: FALLBACK_PROFILE.DEFAULT,
    minimal: FALLBACK_PROFILE.DEFAULT,
    fullscreen_triangle_cbv: FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    fullscreen_cbv: FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    'fullscreen-triangle-cbv': FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    'fullscreen-cbv': FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    textured_quad_24b: FALLBACK_PROFILE.TEXTURED_QUAD_24B,
    textured_24b: FALLBACK_PROFILE.TEXTURED_QUAD_24B,
    'textured-quad-24b': FALLBACK_PROFILE.TEXTURED_QUAD_24B,
    'textured-24b': FALLBACK_PROFILE.TEXTURED_QUAD_24B,
    splash_rect_24b: FALLBACK_PROFILE.SPLASH_RECT_24B,
    'splash-rect-24b': FALLBACK_PROFILE.SPLASH_RECT_24B,
    rectlist_24b: FALLBACK_PROFILE.SPLASH_RECT_24B,
    'rectlist-24b': FALLBACK_PROFILE.SPLASH_RECT_24B,
    frame1_splash_24b: FALLBACK_PROFILE.SPLASH_RECT_24B,
    'frame1-splash-24b': FALLBACK_PROFILE.SPLASH_RECT_24B,
  });

  const TEXTURED_QUAD_VERTEX_STRIDE = 24;
  const FRAME1_CBV_MIN_BYTES = 256;
  const UNIFORM_OFFSET_ALIGNMENT = 256;
  const VERTEX_OFFSET_ALIGNMENT = 4;
  const I32_MIN = -0x80000000;
  const I32_MAX = 0x7fffffff;
  const DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION = 65535;
  const DEFAULT_MAX_INDIRECT_BATCH_COUNT = 4096;

  // BindGroupCache owner kind constants (matching web/workers/bind_group_cache.js).
  const BG_OWNER_LAYOUT = 1;
  const BG_OWNER_PIPELINE = 2;

  // Integer status codes for zero-allocation index/indirect buffer validation.
  const IB_STATUS_INVALID = 0;
  const IB_STATUS_INVALID_RANGE = 1;
  const IB_STATUS_ELIDED = 3;

  const INDIRECT_STATUS_INVALID = 0;
  const INDIRECT_STATUS_INVALID_RANGE = 1;
  const INDIRECT_STATUS_OK = 2;

  const FALLBACK_VERTEX_LAYOUT_24B = Object.freeze({
    arrayStride: TEXTURED_QUAD_VERTEX_STRIDE,
    stepMode: 'vertex',
    attributes: Object.freeze([
      Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x4' }),
      Object.freeze({ shaderLocation: 1, offset: 16, format: 'float32x2' }),
    ]),
  });

  /**
   * Exact real Frame-1 24-byte splash pass vertex layout (G37 / G47):
   *   POSITION: R32G32B32_FLOAT (float32x3 @ 0, @location(0))
   *   COLOR:    R8G8B8A8_UNORM  (unorm8x4  @ 12, @location(1))
   *   TEXCOORD: R32G32_FLOAT    (float32x2 @ 16, @location(2))
   */
  const FRAME1_SPLASH_VERTEX_LAYOUT_24B = Object.freeze({
    arrayStride: TEXTURED_QUAD_VERTEX_STRIDE,
    stepMode: 'vertex',
    attributes: Object.freeze([
      Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x3' }),
      Object.freeze({ shaderLocation: 1, offset: 12, format: 'unorm8x4' }),
      Object.freeze({ shaderLocation: 2, offset: 16, format: 'float32x2' }),
    ]),
  });

  // WebGPU GPUBufferUsage / GPUTextureUsage bitmasks with headless/Node fallbacks.
  const BUFFER_USAGE = Object.freeze({
    COPY_DST:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_DST === 'number'
        ? GPUBufferUsage.COPY_DST
        : 0x0008,
    INDEX:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.INDEX === 'number'
        ? GPUBufferUsage.INDEX
        : 0x0010,
    VERTEX:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.VERTEX === 'number'
        ? GPUBufferUsage.VERTEX
        : 0x0020,
    UNIFORM:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.UNIFORM === 'number'
        ? GPUBufferUsage.UNIFORM
        : 0x0040,
    INDIRECT:
      typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.INDIRECT === 'number'
        ? GPUBufferUsage.INDIRECT
        : 0x0100,
  });

  const TEXTURE_USAGE = Object.freeze({
    COPY_DST:
      typeof GPUTextureUsage !== 'undefined' && typeof GPUTextureUsage.COPY_DST === 'number'
        ? GPUTextureUsage.COPY_DST
        : 0x02,
    TEXTURE_BINDING:
      typeof GPUTextureUsage !== 'undefined' &&
      typeof GPUTextureUsage.TEXTURE_BINDING === 'number'
        ? GPUTextureUsage.TEXTURE_BINDING
        : 0x04,
  });

  // 64-bit FNV-1a constants matching web/workers/wgsl_pack_loader.js & wgpu_worker.js.
  const FNV1A_64_OFFSET_BASIS = 0xcbf29ce484222325n;
  const FNV1A_64_PRIME = 0x00000100000001b3n;
  const U64_MASK = 0xffffffffffffffffn;

  const IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  const _f32ScratchBuf = new ArrayBuffer(4);
  const _f32ScratchU8 = new Uint8Array(_f32ScratchBuf);
  const _f32ScratchF32 = new Float32Array(_f32ScratchBuf);
  const _emptyU8 = new Uint8Array(0);
  const _scratchBgMeta = { hasCbv: false, hasTexture: false, hasSampler: false };

  const RE_ENTRY_VERTEX = /@vertex\b[\s\S]*?\bfn\s+([A-Za-z_][A-Za-z0-9_]*)/;
  const RE_ENTRY_FRAGMENT = /@fragment\b[\s\S]*?\bfn\s+([A-Za-z_][A-Za-z0-9_]*)/;
  const RE_ENTRY_COMPUTE = /@compute\b[\s\S]*?\bfn\s+([A-Za-z_][A-Za-z0-9_]*)/;
  const RE_ENTRY_FALLBACK = /\bfn\s+([A-Za-z_][A-Za-z0-9_]*)/;
  const RE_SPLASH_VS =
    /@location\(0\)[\s\S]*?vec3<f32>[\s\S]*?@location\(1\)[\s\S]*?vec4<f32>[\s\S]*?@location\(2\)[\s\S]*?vec2<f32>/;
  const RE_UNIFORM_G0B0 = /@group\(0\)\s+@binding\(0\)\s+var<uniform>/;
  const RE_TEX2D_G0B1 = /@group\(0\)\s+@binding\(1\)[\s\S]*?texture_2d<f32>/;
  const RE_SAMPLER_G0B2 = /@group\(0\)\s+@binding\(2\)[\s\S]*?sampler/;
  const RE_QUAD_VS = /@location\(0\)[\s\S]*?vec4<f32>[\s\S]*?@location\(1\)[\s\S]*?vec2<f32>/;
  const RE_TEX2D_G0B0 = /@group\(0\)\s+@binding\(0\)[\s\S]*?texture_2d<f32>/;
  const RE_SAMPLER_G0B1 = /@group\(0\)\s+@binding\(1\)[\s\S]*?sampler/;

  function readF32LE(bytes, off) {
    if (IS_LITTLE_ENDIAN) {
      _f32ScratchU8[0] = bytes[off];
      _f32ScratchU8[1] = bytes[off + 1];
      _f32ScratchU8[2] = bytes[off + 2];
      _f32ScratchU8[3] = bytes[off + 3];
    } else {
      _f32ScratchU8[3] = bytes[off];
      _f32ScratchU8[2] = bytes[off + 1];
      _f32ScratchU8[1] = bytes[off + 2];
      _f32ScratchU8[0] = bytes[off + 3];
    }
    return _f32ScratchF32[0];
  }

  function writeF32LE(bytes, off, value) {
    _f32ScratchF32[0] = value;
    if (IS_LITTLE_ENDIAN) {
      bytes[off] = _f32ScratchU8[0];
      bytes[off + 1] = _f32ScratchU8[1];
      bytes[off + 2] = _f32ScratchU8[2];
      bytes[off + 3] = _f32ScratchU8[3];
    } else {
      bytes[off] = _f32ScratchU8[3];
      bytes[off + 1] = _f32ScratchU8[2];
      bytes[off + 2] = _f32ScratchU8[1];
      bytes[off + 3] = _f32ScratchU8[0];
    }
  }

  function copyVertex24B(dst, dstOff, src, srcOff) {
    for (let k = 0; k < 24; k += 1) {
      dst[dstOff + k] = src[srcOff + k];
    }
  }

  function buildCoercedViewDescriptor(
    viewDescriptor,
    formatCoerced,
    effFormat,
    effDim,
    effBaseLayer,
    effLayerCount,
    effBaseMip,
    effMipCount
  ) {
    const createDesc = {};
    if (viewDescriptor && typeof viewDescriptor === 'object') {
      for (const k in viewDescriptor) {
        if (Object.prototype.hasOwnProperty.call(viewDescriptor, k)) {
          createDesc[k] = viewDescriptor[k];
        }
      }
    }
    if (formatCoerced) createDesc.format = effFormat;
    if (effDim !== '') createDesc.dimension = effDim;
    if (effBaseLayer !== '') createDesc.baseArrayLayer = effBaseLayer;
    if (effLayerCount !== '') createDesc.arrayLayerCount = effLayerCount;
    if (effBaseMip !== '') createDesc.baseMipLevel = effBaseMip;
    if (effMipCount !== '') createDesc.mipLevelCount = effMipCount;
    return createDesc;
  }

  function normalizeProfileName(profile) {
    if (typeof profile !== 'string') {
      return FALLBACK_PROFILE.DEFAULT;
    }
    const key = profile.trim().toLowerCase();
    if (key.length === 0) {
      return FALLBACK_PROFILE.DEFAULT;
    }
    if (Object.prototype.hasOwnProperty.call(FALLBACK_PROFILE_ALIASES, key)) {
      return FALLBACK_PROFILE_ALIASES[key];
    }
    return FALLBACK_PROFILE.DEFAULT;
  }

  function toNonNegativeInt(value, fallback) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      return fallback;
    }
    return Math.trunc(value);
  }

  function normalizeSignedBaseVertex(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return 0;
    }
    const t = Math.trunc(value);
    if (t < I32_MIN) return I32_MIN;
    if (t > I32_MAX) return I32_MAX;
    return t | 0;
  }

  function fnv1a64Hex(text) {
    const str = typeof text === 'string' ? text : String(text || '');
    let hash = FNV1A_64_OFFSET_BASIS;
    for (let i = 0; i < str.length; i += 1) {
      hash ^= BigInt(str.charCodeAt(i) & 0xff);
      hash = (hash * FNV1A_64_PRIME) & U64_MASK;
    }
    return `0x${hash.toString(16).padStart(16, '0')}`;
  }

  function extractEntryPoint(wgsl, stageName) {
    const defaultName = stageName === 'fragment' ? 'fs_main' : 'vs_main';
    if (typeof wgsl !== 'string' || wgsl.length === 0) {
      return defaultName;
    }
    let re;
    if (stageName === 'vertex') {
      re = RE_ENTRY_VERTEX;
    } else if (stageName === 'fragment') {
      re = RE_ENTRY_FRAGMENT;
    } else if (stageName === 'compute') {
      re = RE_ENTRY_COMPUTE;
    } else {
      re = new RegExp(`@${stageName}\\b[\\s\\S]*?\\bfn\\s+([A-Za-z_][A-Za-z0-9_]*)`);
    }
    const match = re.exec(wgsl);
    if (match) {
      return match[1];
    }
    const fallback = RE_ENTRY_FALLBACK.exec(wgsl);
    return fallback ? fallback[1] : defaultName;
  }

  function isTruthyResourceItem(item) {
    if (item === null || item === undefined || item === false) {
      return false;
    }
    if (typeof item === 'object') {
      if (item.destroyed === true) return false;
      if ('buffer' in item && item.buffer === null && item.present !== true) return false;
      if ('texture' in item && item.texture === null && !item.textureView && item.present !== true) return false;
      if ('sampler' in item && item.sampler === null && item.present !== true) return false;
    }
    return true;
  }

  function hasAnyTruthyValue(collection) {
    if (!collection) {
      return false;
    }
    if (Array.isArray(collection)) {
      for (let i = 0; i < collection.length; i += 1) {
        if (isTruthyResourceItem(collection[i])) return true;
      }
      return false;
    }
    if (collection instanceof Map) {
      for (const item of collection.values()) {
        if (isTruthyResourceItem(item)) return true;
      }
      return false;
    }
    if (typeof collection === 'object') {
      for (const k in collection) {
        if (Object.prototype.hasOwnProperty.call(collection, k) && isTruthyResourceItem(collection[k])) {
          return true;
        }
      }
    }
    return false;
  }

  function inspectSingleBindGroupMeta(group, out) {
    if (!group || typeof group !== 'object') {
      return;
    }
    if (group.hasCbv === true || group.hasBoundCbv === true || group.cbv || group.cbvBuffer || group.uniformBuffer) {
      out.hasCbv = true;
    }
    if (
      group.hasTexture === true ||
      group.hasBoundTexture === true ||
      group.hasSampledTexture === true ||
      group.hasSrv === true ||
      group.texture ||
      group.textureView ||
      group.srv
    ) {
      out.hasTexture = true;
    }
    if (group.hasSampler === true || group.hasBoundSampler === true || group.sampler) {
      out.hasSampler = true;
    }

    const entries = Array.isArray(group.entries)
      ? group.entries
      : group.desc && Array.isArray(group.desc.entries)
        ? group.desc.entries
        : null;
    if (!entries) {
      return;
    }
    for (let j = 0; j < entries.length; j += 1) {
      const entry = entries[j];
      if (!entry || typeof entry !== 'object') {
        continue;
      }
      const rawType = typeof entry.type === 'string' ? entry.type : '';
      const rawKind = typeof entry.kind === 'string' ? entry.kind : '';
      const type =
        rawType === 'uniform' ||
        rawType === 'cbv' ||
        rawType === 'texture' ||
        rawType === 'srv' ||
        rawType === 'sampled-texture' ||
        rawType === 'sampler' ||
        rawType === ''
          ? rawType
          : rawType.toLowerCase();
      const kind =
        rawKind === 'cbv' ||
        rawKind === 'uniform' ||
        rawKind === 'srv' ||
        rawKind === 'texture' ||
        rawKind === 'sampler' ||
        rawKind === 'gputextureview' ||
        rawKind === 'gpusampler' ||
        rawKind === ''
          ? rawKind
          : rawKind.toLowerCase();
      const resourceType = entry.resourceType;
      const resource = entry.resource;
      const rawResKind =
        resource && typeof resource === 'object' && typeof resource.kind === 'string'
          ? resource.kind
          : '';
      const resKind =
        rawResKind === '' ||
        rawResKind === 'gputextureview' ||
        rawResKind === 'gputexture' ||
        rawResKind === 'gpusampler'
          ? rawResKind
          : rawResKind.toLowerCase();

      if (
        type === 'uniform' ||
        type === 'cbv' ||
        kind === 'cbv' ||
        kind === 'uniform' ||
        entry.isCbv === true ||
        resourceType === 0 ||
        resourceType === 'buffer' ||
        (resource && typeof resource === 'object' && resource.buffer)
      ) {
        out.hasCbv = true;
      }
      if (
        type === 'texture' ||
        type === 'srv' ||
        type === 'sampled-texture' ||
        kind === 'srv' ||
        kind === 'texture' ||
        kind === 'gputextureview' ||
        resKind === 'gputextureview' ||
        resKind === 'gputexture' ||
        entry.isTexture === true ||
        resourceType === 1 ||
        resourceType === 'textureView' ||
        resourceType === 'texture' ||
        entry.textureView ||
        entry.texture
      ) {
        out.hasTexture = true;
      }
      if (
        type === 'sampler' ||
        kind === 'sampler' ||
        kind === 'gpusampler' ||
        resKind === 'gpusampler' ||
        entry.isSampler === true ||
        resourceType === 2 ||
        resourceType === 'sampler' ||
        entry.sampler
      ) {
        out.hasSampler = true;
      }
    }
  }

  function inspectBindGroupMetaInto(bindGroups, out) {
    out.hasCbv = false;
    out.hasTexture = false;
    out.hasSampler = false;
    if (!bindGroups) {
      return out;
    }
    if (Array.isArray(bindGroups)) {
      for (let i = 0; i < bindGroups.length; i += 1) {
        inspectSingleBindGroupMeta(bindGroups[i], out);
      }
    } else if (bindGroups instanceof Map) {
      for (const group of bindGroups.values()) {
        inspectSingleBindGroupMeta(group, out);
      }
    } else if (typeof bindGroups === 'object') {
      for (const k in bindGroups) {
        if (Object.prototype.hasOwnProperty.call(bindGroups, k)) {
          inspectSingleBindGroupMeta(bindGroups[k], out);
        }
      }
    }
    return out;
  }

  function inspectBindGroupMeta(bindGroups, out) {
    const target =
      out !== undefined && out !== null && typeof out === 'object'
        ? out
        : { hasCbv: false, hasTexture: false, hasSampler: false };
    return inspectBindGroupMetaInto(bindGroups, target);
  }

  function collectionHasStride(collection, targetStride) {
    if (!collection) return false;
    if (Array.isArray(collection)) {
      for (let i = 0; i < collection.length; i += 1) {
        const item = collection[i];
        if (item && typeof item === 'object' && (item.stride === targetStride || item.arrayStride === targetStride)) {
          return true;
        }
      }
      return false;
    }
    if (collection instanceof Map) {
      for (const item of collection.values()) {
        if (item && typeof item === 'object' && (item.stride === targetStride || item.arrayStride === targetStride)) {
          return true;
        }
      }
      return false;
    }
    if (typeof collection === 'object') {
      for (const k in collection) {
        if (!Object.prototype.hasOwnProperty.call(collection, k)) continue;
        const item = collection[k];
        if (item && typeof item === 'object' && (item.stride === targetStride || item.arrayStride === targetStride)) {
          return true;
        }
      }
    }
    return false;
  }

  function hasVertexStride(drawState, targetStride) {
    if (
      drawState.vertexStride === targetStride ||
      drawState.arrayStride === targetStride ||
      drawState.vertexBufferStride === targetStride
    ) {
      return true;
    }
    if (collectionHasStride(drawState.vertexBuffers, targetStride)) {
      return true;
    }
    return collectionHasStride(
      drawState.vertexBufferLayouts || drawState.vertexLayouts,
      targetStride
    );
  }

  function isRectListTopology(topology) {
    if (typeof topology !== 'string') {
      return false;
    }
    const norm = topology.trim().toLowerCase();
    return (
      norm === 'rect-list' ||
      norm === 'rectlist' ||
      norm === 'd3d_primitive_topology_rectlist'
    );
  }

  function isRectListDrawState(drawState) {
    if (!drawState || typeof drawState !== 'object') {
      return false;
    }
    if (drawState.isRectList === true || isRectListTopology(drawState.topology)) {
      return true;
    }
    const pipe =
      drawState.pipeline && typeof drawState.pipeline === 'object' ? drawState.pipeline : null;
    if (pipe && (pipe.isRectList === true || isRectListTopology(pipe.topology))) {
      return true;
    }
    return false;
  }

  /**
   * Expand Xbox `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` 24-byte vertices (3 vertices per quad:
   * `v0, v1, v2`) into WebGPU `triangle-list` vertices (6 vertices per quad:
   * `[v0, v1, v2, v1, v3, v2]`).
   *
   * Zero per-quad `subarray` / `DataView` allocations. Pass an optional preallocated
   * `outBytes` `Uint8Array` to avoid allocating the output buffer on hot paths.
   *
   * @param {Uint8Array | ArrayBufferView | ArrayBuffer} srcBytes
   * @param {number} [vertexCount]
   * @param {Uint8Array} [outBytes]
   * @returns {Uint8Array}
   */
  function expandRectListVertices24B(srcBytes, vertexCount, outBytes) {
    let bytes;
    if (srcBytes instanceof Uint8Array) {
      bytes = srcBytes;
    } else if (ArrayBuffer.isView(srcBytes)) {
      bytes = new Uint8Array(srcBytes.buffer, srcBytes.byteOffset, srcBytes.byteLength);
    } else if (srcBytes instanceof ArrayBuffer) {
      bytes = new Uint8Array(srcBytes);
    } else {
      return new Uint8Array(0);
    }

    const stride = TEXTURED_QUAD_VERTEX_STRIDE;
    const maxAvailableVerts = Math.floor(bytes.byteLength / stride);
    const effectiveVerts =
      vertexCount === undefined || vertexCount === null
        ? maxAvailableVerts
        : Math.min(toNonNegativeInt(vertexCount, 0), maxAvailableVerts);

    const rectCount = Math.floor(effectiveVerts / 3);
    if (rectCount <= 0) {
      return outBytes instanceof Uint8Array ? _emptyU8 : new Uint8Array(0);
    }

    const neededBytes = rectCount * 6 * stride;
    const out =
      outBytes instanceof Uint8Array && outBytes.byteLength >= neededBytes
        ? outBytes
        : new Uint8Array(neededBytes);

    for (let r = 0; r < rectCount; r += 1) {
      const v0Off = r * 72; // r * 3 * 24
      const v1Off = v0Off + 24;
      const v2Off = v1Off + 24;
      const dstBase = r * 144; // r * 6 * 24

      // Triangle 1: [v0, v1, v2]
      copyVertex24B(out, dstBase, bytes, v0Off);
      copyVertex24B(out, dstBase + 24, bytes, v1Off);
      copyVertex24B(out, dstBase + 48, bytes, v2Off);

      // Triangle 2: [v1, v3, v2]
      copyVertex24B(out, dstBase + 72, bytes, v1Off);

      const v3DstOff = dstBase + 96;
      const x3 = readF32LE(bytes, v1Off + 0) + readF32LE(bytes, v2Off + 0) - readF32LE(bytes, v0Off + 0);
      const y3 = readF32LE(bytes, v1Off + 4) + readF32LE(bytes, v2Off + 4) - readF32LE(bytes, v0Off + 4);
      const z3 = readF32LE(bytes, v1Off + 8) + readF32LE(bytes, v2Off + 8) - readF32LE(bytes, v0Off + 8);
      writeF32LE(out, v3DstOff + 0, x3);
      writeF32LE(out, v3DstOff + 4, y3);
      writeF32LE(out, v3DstOff + 8, z3);

      // color3 = color2 (unorm8x4 bytes 12..15)
      out[v3DstOff + 12] = bytes[v2Off + 12];
      out[v3DstOff + 13] = bytes[v2Off + 13];
      out[v3DstOff + 14] = bytes[v2Off + 14];
      out[v3DstOff + 15] = bytes[v2Off + 15];

      const u3 =
        readF32LE(bytes, v1Off + 16) + readF32LE(bytes, v2Off + 16) - readF32LE(bytes, v0Off + 16);
      const v3 =
        readF32LE(bytes, v1Off + 20) + readF32LE(bytes, v2Off + 20) - readF32LE(bytes, v0Off + 20);
      writeF32LE(out, v3DstOff + 16, u3);
      writeF32LE(out, v3DstOff + 20, v3);

      copyVertex24B(out, dstBase + 120, bytes, v2Off);
    }

    return out.byteLength === neededBytes ? out : out.subarray(0, neededBytes);
  }

  /**
   * Pure helper that selects the appropriate G34/G47 built-in fallback WGSL profile from active
   * draw state when real shaders are missing or fallback-routed.
   *
   * @param {object | null | undefined} drawState
   * @returns {'default' | 'fullscreen_triangle_cbv' | 'textured_quad_24b' | 'splash_rect_24b'}
   */
  function selectFallbackShaderProfile(drawState) {
    if (!drawState || typeof drawState !== 'object') {
      return FALLBACK_PROFILE.DEFAULT;
    }

    const vertexCount = toNonNegativeInt(drawState.vertexCount, 0);
    const has24BStride = hasVertexStride(drawState, TEXTURED_QUAD_VERTEX_STRIDE);

    // 0. Xbox RECTLIST draw with Frame-1 24-byte vertex stride (POSITION + COLOR + TEXCOORD).
    if (isRectListDrawState(drawState) && has24BStride) {
      return FALLBACK_PROFILE.SPLASH_RECT_24B;
    }

    const bgInfo = inspectBindGroupMetaInto(drawState.bindGroups, _scratchBgMeta);

    const hasBoundCbv =
      drawState.hasBoundCbv === true ||
      drawState.hasCbv === true ||
      toNonNegativeInt(drawState.cbvCount, 0) > 0 ||
      Boolean(drawState.cbv || drawState.cbvBuffer || drawState.uniformBuffer) ||
      hasAnyTruthyValue(drawState.cbvs) ||
      hasAnyTruthyValue(drawState.uniformBuffers) ||
      bgInfo.hasCbv;

    const hasBoundTexture =
      drawState.hasBoundTexture === true ||
      drawState.hasTexture === true ||
      drawState.hasSampledTexture === true ||
      drawState.hasBoundSampledTexture === true ||
      drawState.hasBoundSrv === true ||
      toNonNegativeInt(drawState.textureCount, 0) > 0 ||
      toNonNegativeInt(drawState.srvCount, 0) > 0 ||
      Boolean(drawState.texture || drawState.textureView || drawState.srv) ||
      hasAnyTruthyValue(drawState.textures) ||
      hasAnyTruthyValue(drawState.textureViews) ||
      hasAnyTruthyValue(drawState.srvs) ||
      bgInfo.hasTexture;

    const hasBoundSampler =
      drawState.hasBoundSampler === true ||
      drawState.hasSampler === true ||
      toNonNegativeInt(drawState.samplerCount, 0) > 0 ||
      Boolean(drawState.sampler) ||
      hasAnyTruthyValue(drawState.samplers) ||
      bgInfo.hasSampler;

    // 1. Frame-1 DrawInstanced(3, 1) with bound CBV and no sampled texture.
    if (vertexCount === 3 && hasBoundCbv && !hasBoundTexture) {
      return FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV;
    }

    // 2. 24-byte-stride vertex buffer with bound texture or sampler.
    if (has24BStride && (hasBoundTexture || hasBoundSampler)) {
      return FALLBACK_PROFILE.TEXTURED_QUAD_24B;
    }

    return FALLBACK_PROFILE.DEFAULT;
  }

  function resolveIndirectDrawModule() {
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6IndirectDraw &&
      typeof globalThis.PlayGta6IndirectDraw.GpuIndirectClampPass === 'function'
    ) {
      return globalThis.PlayGta6IndirectDraw;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./indirect_draw.js');
      } catch (_err) {
        // Optional helper unavailable in this worker context.
      }
      if (
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6IndirectDraw &&
        typeof globalThis.PlayGta6IndirectDraw.GpuIndirectClampPass === 'function'
      ) {
        return globalThis.PlayGta6IndirectDraw;
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./indirect_draw.js');
        if (mod && typeof mod.GpuIndirectClampPass === 'function') {
          return mod;
        }
      } catch (_err) {
        // Optional helper unavailable in this Node context.
      }
    }
    return null;
  }

  function unwrapRouterResultInto(raw, stageName, out) {
    if (raw === null || raw === undefined) {
      return null;
    }
    if (typeof raw === 'string' && raw.length > 0) {
      const target = out || {
        wgsl: null,
        source: null,
        entryPoint: null,
        resolvedHash: null,
        profile: null,
      };
      target.wgsl = raw;
      target.source = 'builtin';
      target.entryPoint = extractEntryPoint(raw, stageName);
      target.resolvedHash = null;
      target.profile = null;
      return target;
    }
    if (typeof raw === 'object') {
      const wgsl =
        typeof raw.wgsl === 'string'
          ? raw.wgsl
          : typeof raw.code === 'string'
            ? raw.code
            : typeof raw.source === 'string' && raw.source.includes('fn ')
              ? raw.source
              : null;
      if (!wgsl || wgsl.length === 0) {
        return null;
      }
      const source =
        typeof raw.source === 'string' && !raw.source.includes('fn ') ? raw.source : 'builtin';
      const entryPoint =
        typeof raw.entryPoint === 'string' && raw.entryPoint.length > 0
          ? raw.entryPoint
          : extractEntryPoint(wgsl, stageName);
      const profile =
        typeof raw.profile === 'string' && raw.profile.length > 0
          ? normalizeProfileName(raw.profile)
          : null;
      const target = out || {
        wgsl: null,
        source: null,
        entryPoint: null,
        resolvedHash: null,
        profile: null,
      };
      target.wgsl = wgsl;
      target.source = source;
      target.entryPoint = entryPoint;
      target.resolvedHash = raw.resolvedHash !== undefined ? raw.resolvedHash : null;
      target.profile = profile;
      return target;
    }
    return null;
  }

  function unwrapRouterResult(raw, stageName) {
    return unwrapRouterResultInto(raw, stageName, null);
  }

  function inferEffectiveProfileFromWgsl(vsResult, fsResult) {
    const vsProfile = vsResult && vsResult.profile ? vsResult.profile : null;
    const fsProfile = fsResult && fsResult.profile ? fsResult.profile : null;
    if (vsProfile && fsProfile && vsProfile === fsProfile) {
      return vsProfile;
    }

    const vsCode = vsResult && typeof vsResult.wgsl === 'string' ? vsResult.wgsl : '';
    const fsCode = fsResult && typeof fsResult.wgsl === 'string' ? fsResult.wgsl : '';

    if (
      RE_SPLASH_VS.test(vsCode) &&
      RE_UNIFORM_G0B0.test(fsCode) &&
      RE_TEX2D_G0B1.test(fsCode) &&
      RE_SAMPLER_G0B2.test(fsCode)
    ) {
      return FALLBACK_PROFILE.SPLASH_RECT_24B;
    }
    if (RE_UNIFORM_G0B0.test(vsCode) || RE_UNIFORM_G0B0.test(fsCode)) {
      return FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV;
    }
    if (
      RE_QUAD_VS.test(vsCode) &&
      RE_TEX2D_G0B0.test(fsCode) &&
      RE_SAMPLER_G0B1.test(fsCode)
    ) {
      return FALLBACK_PROFILE.TEXTURED_QUAD_24B;
    }

    return vsProfile || fsProfile || FALLBACK_PROFILE.DEFAULT;
  }

  function isValidGpuBuffer(buffer, requiredUsage) {
    if (!buffer || typeof buffer !== 'object') {
      return false;
    }
    if (buffer.destroyed === true) {
      return false;
    }
    if (
      typeof requiredUsage === 'number' &&
      requiredUsage !== 0 &&
      typeof buffer.usage === 'number' &&
      (buffer.usage & requiredUsage) === 0
    ) {
      return false;
    }
    return true;
  }

  function validateIndirectBufferStatus(indirectBuffer, indirectOffset, indexed) {
    if (!isValidGpuBuffer(indirectBuffer, BUFFER_USAGE.INDIRECT)) {
      return INDIRECT_STATUS_INVALID;
    }
    if (!Number.isSafeInteger(indirectOffset) || indirectOffset < 0 || indirectOffset % 4 !== 0) {
      return INDIRECT_STATUS_INVALID_RANGE;
    }
    const minBytes = indexed ? 20 : 16;
    if (!Number.isSafeInteger(indirectOffset + minBytes)) {
      return INDIRECT_STATUS_INVALID_RANGE;
    }
    if (indirectBuffer.size !== undefined && indirectBuffer.size !== null) {
      if (
        typeof indirectBuffer.size !== 'number' ||
        !Number.isSafeInteger(indirectBuffer.size) ||
        indirectBuffer.size < minBytes ||
        indirectOffset + minBytes > indirectBuffer.size
      ) {
        return INDIRECT_STATUS_INVALID_RANGE;
      }
    }
    return INDIRECT_STATUS_OK;
  }

  function isValidIndirectBuffer(indirectBuffer, indirectOffset, indexed) {
    return validateIndirectBufferStatus(indirectBuffer, indirectOffset, indexed) === INDIRECT_STATUS_OK;
  }

  function validateComputeIndirectBufferStatus(indirectBuffer, indirectOffset) {
    if (!isValidGpuBuffer(indirectBuffer, BUFFER_USAGE.INDIRECT)) {
      return INDIRECT_STATUS_INVALID;
    }
    if (!Number.isSafeInteger(indirectOffset) || indirectOffset < 0 || indirectOffset % 4 !== 0) {
      return INDIRECT_STATUS_INVALID_RANGE;
    }
    const minBytes = 12; // 3 x u32 workgroup counts
    if (!Number.isSafeInteger(indirectOffset + minBytes)) {
      return INDIRECT_STATUS_INVALID_RANGE;
    }
    if (indirectBuffer.size !== undefined && indirectBuffer.size !== null) {
      if (
        typeof indirectBuffer.size !== 'number' ||
        !Number.isSafeInteger(indirectBuffer.size) ||
        indirectBuffer.size < minBytes ||
        indirectOffset + minBytes > indirectBuffer.size
      ) {
        return INDIRECT_STATUS_INVALID_RANGE;
      }
    }
    return INDIRECT_STATUS_OK;
  }

  function isValidCbvBinding(entry) {
    if (!entry) {
      return false;
    }
    const buffer = entry.buffer !== undefined ? entry.buffer : entry;
    if (!isValidGpuBuffer(buffer, BUFFER_USAGE.UNIFORM)) {
      return false;
    }
    const offset = entry.offset !== undefined ? entry.offset : 0;
    if (!Number.isInteger(offset) || offset < 0 || offset % UNIFORM_OFFSET_ALIGNMENT !== 0) {
      return false;
    }
    const bufSize = typeof buffer.size === 'number' && Number.isFinite(buffer.size) ? buffer.size : null;
    const explicitSize =
      entry.size !== undefined && entry.size !== null
        ? entry.size
        : bufSize !== null
          ? bufSize - offset
          : null;
    if (explicitSize !== null) {
      if (!Number.isFinite(explicitSize) || explicitSize < FRAME1_CBV_MIN_BYTES) {
        return false;
      }
      if (bufSize !== null && offset + explicitSize > bufSize) {
        return false;
      }
    }
    return true;
  }

  function isValidVertexBufferParts(buffer, offset, size, stride, requiredBytes, expectedStride) {
    if (!isValidGpuBuffer(buffer, BUFFER_USAGE.VERTEX)) {
      return false;
    }
    const normOffset = offset !== undefined && offset !== null ? offset : 0;
    if (
      !Number.isSafeInteger(normOffset) ||
      normOffset < 0 ||
      normOffset % VERTEX_OFFSET_ALIGNMENT !== 0
    ) {
      return false;
    }
    if (
      expectedStride !== undefined &&
      expectedStride !== null &&
      stride !== undefined &&
      stride !== null
    ) {
      if (!Number.isFinite(stride) || stride <= 0 || stride !== expectedStride) {
        return false;
      }
    }
    const hasExplicitSize = size !== undefined && size !== null;
    if (hasExplicitSize) {
      if (!Number.isSafeInteger(size) || size <= 0) {
        return false;
      }
      if (!Number.isSafeInteger(normOffset + size)) {
        return false;
      }
      if (requiredBytes > 0 && size < requiredBytes) {
        return false;
      }
    }
    if (buffer.size !== undefined && buffer.size !== null) {
      if (
        typeof buffer.size !== 'number' ||
        !Number.isSafeInteger(buffer.size) ||
        buffer.size <= 0
      ) {
        return false;
      }
      const bufSize = buffer.size;
      if (normOffset >= bufSize) {
        return false;
      }
      const explicitSize = hasExplicitSize ? size : bufSize - normOffset;
      if (explicitSize <= 0 || normOffset + explicitSize > bufSize) {
        return false;
      }
      if (requiredBytes > 0 && explicitSize < requiredBytes) {
        return false;
      }
    }
    return true;
  }

  function isValidVertexBufferBinding(entry, requiredBytes, expectedStride) {
    if (!entry) {
      return false;
    }
    const buffer = entry.buffer !== undefined ? entry.buffer : entry;
    return isValidVertexBufferParts(
      buffer,
      entry.offset,
      entry.size,
      entry.stride,
      requiredBytes,
      expectedStride
    );
  }

  function isValidTextureOrView(resource) {
    if (!resource || typeof resource !== 'object') {
      return false;
    }
    if (resource.destroyed === true) {
      return false;
    }
    return true;
  }

  function resolveTextureView(resource) {
    if (!isValidTextureOrView(resource)) {
      return null;
    }
    if (resource.textureView && isValidTextureOrView(resource.textureView)) {
      return resource.textureView;
    }
    if (resource.texture && isValidTextureOrView(resource.texture)) {
      if (typeof resource.texture.createView === 'function') {
        try {
          return resource.texture.createView();
        } catch (_err) {
          return null;
        }
      }
    }
    if (typeof resource.createView === 'function') {
      try {
        return resource.createView();
      } catch (_err) {
        return null;
      }
    }
    return resource;
  }

  function isValidSampler(resource) {
    if (!resource || typeof resource !== 'object') {
      return false;
    }
    if (resource.destroyed === true) {
      return false;
    }
    if (resource.sampler && typeof resource.sampler === 'object') {
      return resource.sampler.destroyed !== true;
    }
    return true;
  }

  function unwrapSampler(resource) {
    if (!isValidSampler(resource)) {
      return null;
    }
    return resource.sampler && typeof resource.sampler === 'object' ? resource.sampler : resource;
  }

  function getResourceGeneration(resource) {
    if (resource && typeof resource === 'object' && typeof resource.generation === 'number') {
      return resource.generation;
    }
    return 0;
  }

  function buildTextureViewDescriptorKey(viewDesc) {
    if (!viewDesc || typeof viewDesc !== 'object') {
      return '';
    }
    const format = viewDesc.format !== undefined && viewDesc.format !== null ? viewDesc.format : '';
    const dimension =
      viewDesc.dimension !== undefined && viewDesc.dimension !== null ? viewDesc.dimension : '';
    const aspect = viewDesc.aspect !== undefined && viewDesc.aspect !== null ? viewDesc.aspect : '';
    const baseMip =
      viewDesc.baseMipLevel !== undefined && viewDesc.baseMipLevel !== null
        ? viewDesc.baseMipLevel
        : '';
    const mipCount =
      viewDesc.mipLevelCount !== undefined && viewDesc.mipLevelCount !== null
        ? viewDesc.mipLevelCount
        : '';
    const baseLayer =
      viewDesc.baseArrayLayer !== undefined && viewDesc.baseArrayLayer !== null
        ? viewDesc.baseArrayLayer
        : '';
    const layerCount =
      viewDesc.arrayLayerCount !== undefined && viewDesc.arrayLayerCount !== null
        ? viewDesc.arrayLayerCount
        : '';
    const usage = viewDesc.usage !== undefined && viewDesc.usage !== null ? viewDesc.usage : '';
    if (
      format === '' &&
      dimension === '' &&
      aspect === '' &&
      baseMip === '' &&
      mipCount === '' &&
      baseLayer === '' &&
      layerCount === '' &&
      usage === ''
    ) {
      return '';
    }
    return `${format}|${dimension}|${aspect}|${baseMip}|${mipCount}|${baseLayer}|${layerCount}|${usage}`;
  }

  function hasAlphaBlendDescriptor(pipe) {
    if (!pipe || typeof pipe !== 'object') {
      return false;
    }
    if (pipe.alphaBlended === true || pipe.blendEnabled === true) {
      return true;
    }
    if (pipe.blend && typeof pipe.blend === 'object') {
      return true;
    }
    const desc = pipe.desc;
    if (desc && desc.fragment && Array.isArray(desc.fragment.targets)) {
      const targets = desc.fragment.targets;
      for (let i = 0; i < targets.length; i += 1) {
        const t = targets[i];
        if (t && t.blend && typeof t.blend === 'object') {
          return true;
        }
      }
    }
    return false;
  }

  function createComputeResultObject() {
    return {
      executed: false,
      skipped: false,
      reason: null,
      indirect: false,
      indirectOffset: 0,
      workgroupCountX: 0,
      workgroupCountY: 0,
      workgroupCountZ: 0,
      pipelineElided: false,
      bindGroupsElided: 0,
      bindGroupCacheHits: 0,
      bindGroupCacheMisses: 0,
      clamped: false,
      clampedBuffer: null,
      clampedOffset: 0,
    };
  }

  function resetComputeResultInPlace(result, indirect, indirectOffset, x, y, z) {
    result.executed = false;
    result.skipped = false;
    result.reason = null;
    result.indirect = indirect;
    result.indirectOffset = indirectOffset;
    result.workgroupCountX = x;
    result.workgroupCountY = y;
    result.workgroupCountZ = z;
    result.pipelineElided = false;
    result.bindGroupsElided = 0;
    result.bindGroupCacheHits = 0;
    result.bindGroupCacheMisses = 0;
    result.clamped = false;
    result.clampedBuffer = null;
    result.clampedOffset = 0;
    return result;
  }

  /**
   * Initialize preallocated zero-allocation scratch structs for compute dispatch,
   * GPU-clamped indirect arguments, mesh-shader compute-then-draw, and multi-pass
   * instanced draws directly on `target` (`DrawExecutor` instance).
   */
  function initMeshIndirectScratch(target) {
    target._reusableComputeResult = createComputeResultObject();
    target._scratchClampOptions = {
      srcBuffer: null,
      srcOffset: 0,
      dstBuffer: null,
      dstOffset: 0,
      countBuffer: null,
      countOffset: 0,
      commandCount: 1,
      stride: undefined,
      maxVertexCount: undefined,
      maxIndexCount: undefined,
      maxInstanceCount: undefined,
      maxWorkgroupsX: undefined,
      maxWorkgroupsY: undefined,
      maxWorkgroupsZ: undefined,
      maxMeshVerticesPerGroup: undefined,
      maxMeshTotalVertices: undefined,
      indirectFirstInstance: undefined,
      maxIndirectBatchCount: undefined,
      clampBatch: true,
    };
    target._scratchClampResult = {
      ok: false,
      encoded: false,
      kind: 'draw',
      commandCount: 0,
      workgroupsX: 0,
      dstBuffer: null,
      dstOffset: 0,
      dstByteLength: 0,
      recordBytes: 0,
      stride: 0,
      zeroedFirstInstance: false,
      hasCountBuffer: false,
      cacheHit: false,
      reason: null,
    };
    target._reusableMeshResult = {
      ok: false,
      executed: false,
      skipped: false,
      elided: false,
      reason: null,
      indirectDispatch: false,
      dispatchClamped: false,
      drawClamped: false,
      indexed: false,
      drawsIssued: 0,
      drawIndirectBuffer: null,
      drawIndirectOffset: 0,
      zeroedFirstInstance: false,
    };
    target._reusableMultiPassResult = {
      ok: false,
      executed: 0,
      skipped: 0,
      elided: 0,
      clamped: 0,
      fallbackDirect: 0,
      firstInstanceClamped: 0,
      reason: null,
    };
    target._scratchMeshComputeArgs = {
      pipeline: null,
      bindGroups: null,
      workgroupCountX: 0,
      workgroupCountY: 1,
      workgroupCountZ: 1,
      indirect: false,
      indirectBuffer: null,
      indirectOffset: 0,
      reuseResult: true,
    };
    target._scratchMeshDrawArgs = {
      pipeline: null,
      indirect: true,
      indirectBuffer: null,
      indirectOffset: 0,
      reuseResult: true,
    };
    target._scratchReuseDrawOpts = { reuseResult: true };
    // Preallocated zero-allocation save/restore slots for mesh-draw Stage 4 render overrides.
    target._meshSavedBgSlots = new Int32Array(8);
    target._meshSavedBgHad = new Uint8Array(8);
    target._meshSavedBgRaw = new Array(8).fill(null);
    target._meshSavedBgMeta = new Array(8).fill(null);
    target._meshSavedBgHasDyn = new Uint8Array(8);
    target._meshSavedBgDynSource = new Array(8).fill(null);
    target._meshSavedBgDynStart = new Int32Array(8);
    target._meshSavedBgDynLength = new Int32Array(8);
    target._meshSavedVbSlots = new Int32Array(16);
    target._meshSavedVbHad = new Uint8Array(16);
    target._meshSavedVbBufs = new Array(16).fill(null);
    target._meshSavedVbOffsets = new Float64Array(16);
    target._meshSavedVbSizes = new Array(16).fill(null);
    target._meshSavedVbStrides = new Array(16).fill(null);
    target._meshSavedVbOptsScratch = { offset: 0, size: null, stride: null };
  }

  /**
   * Release all GPU buffer/pipeline/bind-group references retained on mesh/indirect scratch
   * structs (call on executor `reset()` or `destroy()`).
   */
  function resetMeshIndirectScratch(target) {
    if (!target || typeof target !== 'object') {
      return;
    }
    if (target._reusableComputeResult) {
      target._reusableComputeResult.clamped = false;
      target._reusableComputeResult.clampedBuffer = null;
      target._reusableComputeResult.clampedOffset = 0;
    }
    if (target._reusableIndirectResult && 'clampedBuffer' in target._reusableIndirectResult) {
      target._reusableIndirectResult.clamped = false;
      target._reusableIndirectResult.clampedBuffer = null;
      target._reusableIndirectResult.clampedOffset = 0;
      target._reusableIndirectResult.zeroedFirstInstance = false;
    }
    if (target._scratchClampOptions) {
      target._scratchClampOptions.srcBuffer = null;
      target._scratchClampOptions.dstBuffer = null;
      target._scratchClampOptions.countBuffer = null;
    }
    if (target._scratchClampResult) {
      target._scratchClampResult.dstBuffer = null;
    }
    if (target._reusableMeshResult) {
      target._reusableMeshResult.drawIndirectBuffer = null;
    }
    if (target._scratchMeshComputeArgs) {
      target._scratchMeshComputeArgs.pipeline = null;
      target._scratchMeshComputeArgs.bindGroups = null;
      target._scratchMeshComputeArgs.indirectBuffer = null;
    }
    if (target._scratchMeshDrawArgs) {
      target._scratchMeshDrawArgs.pipeline = null;
      target._scratchMeshDrawArgs.indirectBuffer = null;
    }
    if (target._meshSavedBgRaw) {
      for (let i = 0; i < 8; i += 1) {
        target._meshSavedBgRaw[i] = null;
        target._meshSavedBgMeta[i] = null;
        target._meshSavedBgDynSource[i] = null;
      }
    }
    if (target._meshSavedVbBufs) {
      for (let i = 0; i < 16; i += 1) {
        target._meshSavedVbBufs[i] = null;
        target._meshSavedVbSizes[i] = null;
        target._meshSavedVbStrides[i] = null;
      }
    }
    if (target._meshSavedVbOptsScratch) {
      target._meshSavedVbOptsScratch.offset = 0;
      target._meshSavedVbOptsScratch.size = null;
      target._meshSavedVbOptsScratch.stride = null;
    }
  }

  function supportsIndirectFirstInstance(exec) {
    if (exec._indirectFirstInstanceOverride !== null) {
      return exec._indirectFirstInstanceOverride;
    }
    return Boolean(
      exec._device &&
        exec._device.features &&
        typeof exec._device.features.has === 'function' &&
        exec._device.features.has('indirect-first-instance')
    );
  }

  function getIndirectClampExecutor(exec) {
    if (exec._indirectClampExecutor && exec._indirectClampExecutor.destroyed !== true) {
      return exec._indirectClampExecutor;
    }
    if (
      !exec._device ||
      typeof exec._device.createShaderModule !== 'function' ||
      typeof exec._device.createComputePipeline !== 'function'
    ) {
      return null;
    }
    const mod = resolveIndirectDrawModule();
    if (!mod || typeof mod.GpuIndirectClampPass !== 'function') {
      return null;
    }
    exec._indirectClampExecutor = new mod.GpuIndirectClampPass({
      device: exec._device,
      indirectFirstInstance: supportsIndirectFirstInstance(exec),
      maxComputeWorkgroupsPerDimension:
        exec._maxComputeWorkgroupsOverride !== null
          ? exec._maxComputeWorkgroupsOverride
          : undefined,
    });
    exec._ownsIndirectClampExecutor = true;
    return exec._indirectClampExecutor;
  }

  function resolveExecutorMaxComputeWorkgroups(exec) {
    if (typeof exec._cachedMaxComputeWorkgroups === 'number' && exec._cachedMaxComputeWorkgroups >= 1) {
      return exec._cachedMaxComputeWorkgroups;
    }
    if (exec._maxComputeWorkgroupsOverride !== null) {
      exec._cachedMaxComputeWorkgroups = exec._maxComputeWorkgroupsOverride;
      return exec._maxComputeWorkgroupsOverride;
    }
    const limits = exec._device && exec._device.limits;
    if (limits) {
      const lim = limits.maxComputeWorkgroupsPerDimension;
      if (typeof lim === 'number' && lim >= 1) {
        const limit = Math.floor(lim);
        exec._cachedMaxComputeWorkgroups = limit;
        return limit;
      }
    }
    return DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION;
  }

  function executeComputeCore(
    exec,
    pass,
    args,
    indirect,
    rawX,
    rawY,
    rawZ,
    indirectBuffer,
    indirectOffset
  ) {
    let x = indirect ? 0 : toNonNegativeInt(rawX, 0);
    let y = indirect ? 0 : toNonNegativeInt(rawY, 0);
    let z = indirect ? 0 : toNonNegativeInt(rawZ, 0);
    if (!indirect && x > 0 && y > 0 && z > 0) {
      const maxWg = resolveExecutorMaxComputeWorkgroups(exec);
      if (x > maxWg) x = maxWg;
      if (y > maxWg) y = maxWg;
      if (z > maxWg) z = maxWg;
    }
    const reuse = exec._reuseDrawResult || (args !== null && args.reuseResult === true);
    const result = resetComputeResultInPlace(
      reuse ? exec._reusableComputeResult : createComputeResultObject(),
      indirect,
      indirect && Number.isInteger(indirectOffset) && indirectOffset >= 0 ? indirectOffset : 0,
      x,
      y,
      z
    );

    if (exec._destroyed) {
      exec._stats.skippedComputeDispatches += 1;
      result.skipped = true;
      result.reason = 'executor-destroyed';
      return result;
    }

    if (
      !pass ||
      typeof pass !== 'object' ||
      typeof pass.setPipeline !== 'function' ||
      (indirect
        ? typeof pass.dispatchWorkgroupsIndirect !== 'function'
        : typeof pass.dispatchWorkgroups !== 'function')
    ) {
      exec._stats.skippedComputeDispatches += 1;
      result.skipped = true;
      result.reason = 'invalid-compute-pass';
      return result;
    }

    if (indirect) {
      if (validateComputeIndirectBufferStatus(indirectBuffer, indirectOffset) !== INDIRECT_STATUS_OK) {
        exec._stats.skippedComputeDispatches += 1;
        result.skipped = true;
        result.reason = 'invalid-indirect-buffer';
        return result;
      }
    } else if (x <= 0 || y <= 0 || z <= 0) {
      exec._stats.skippedComputeDispatches += 1;
      result.skipped = true;
      result.reason = 'zero-workgroup-count';
      return result;
    }

    const rawPipeline =
      args !== null && args.pipeline !== undefined ? args.pipeline : exec._activeComputePipeline;
    const computePipeline =
      rawPipeline && typeof rawPipeline === 'object' && rawPipeline.pipeline
        ? rawPipeline.pipeline
        : rawPipeline;
    if (!computePipeline || typeof computePipeline !== 'object' || computePipeline.destroyed === true) {
      exec._stats.skippedComputeDispatches += 1;
      result.skipped = true;
      result.reason = 'no-compute-pipeline';
      return result;
    }

    try {
      const pipeBound = exec._bindPipelineOnPass(pass, computePipeline);
      result.pipelineElided = !pipeBound;

      let bindGroupsElided = 0;
      const explicitBindGroups = args !== null && Array.isArray(args.bindGroups) ? args.bindGroups : null;

      if (explicitBindGroups !== null) {
        for (let i = 0; i < explicitBindGroups.length; i += 1) {
          const spec = explicitBindGroups[i];
          if (!spec || typeof spec !== 'object') {
            continue;
          }
          const groupIndex = Number.isInteger(spec.groupIndex) ? spec.groupIndex : i;
          if (!Number.isInteger(groupIndex) || groupIndex < 0) {
            exec._stats.bindGroupGuards += 1;
            exec._stats.skippedBindGroupBindings += 1;
            continue;
          }
          let bg = null;
          if (Array.isArray(spec.entries) && !spec.bindGroup && spec.kind !== 'GPUBindGroup') {
            const hitsBefore = exec._stats.bindGroupCacheHits;
            const missesBefore = exec._stats.bindGroupCacheMisses;
            const specLabel = typeof spec.label === 'string' ? spec.label : null;
            if (spec.layout) {
              bg =
                exec._device && typeof exec._device.createBindGroup === 'function'
                  ? exec._getOrCreateBindGroupStructured(
                      BG_OWNER_LAYOUT,
                      spec.layout,
                      groupIndex >= 0 ? groupIndex : -1,
                      spec.entries,
                      specLabel
                    )
                  : ((exec._stats.bindGroupErrors += 1), null);
            } else {
              bg =
                exec._device &&
                typeof exec._device.createBindGroup === 'function' &&
                typeof computePipeline.getBindGroupLayout === 'function' &&
                groupIndex >= 0
                  ? exec._getOrCreateBindGroupStructured(
                      BG_OWNER_PIPELINE,
                      computePipeline,
                      groupIndex,
                      spec.entries,
                      specLabel
                    )
                  : ((exec._stats.bindGroupErrors += 1), null);
            }
            result.bindGroupCacheHits += exec._stats.bindGroupCacheHits - hitsBefore;
            result.bindGroupCacheMisses += exec._stats.bindGroupCacheMisses - missesBefore;
            if (!bg) {
              exec._stats.skippedComputeDispatches += 1;
              result.skipped = true;
              result.reason = 'compute-bindgroup-failed';
              return result;
            }
          } else {
            bg = spec.bindGroup !== undefined ? spec.bindGroup : spec;
          }
          if (!exec._isBindGroupLive(bg)) {
            exec._stats.bindGroupGuards += 1;
            exec._stats.skippedBindGroupBindings += 1;
            continue;
          }
          const dynOffsets = spec.dynamicOffsets !== undefined ? spec.dynamicOffsets : null;
          const dynStart =
            spec.dynamicOffsetsDataStart !== undefined ? spec.dynamicOffsetsDataStart : 0;
          const dynLen =
            spec.dynamicOffsetsDataLength !== undefined ? spec.dynamicOffsetsDataLength : -1;
          const bound = exec._bindBindGroupOnPass(pass, groupIndex, bg, dynOffsets, dynStart, dynLen, true);
          if (!bound) {
            bindGroupsElided += 1;
          }
        }
      } else {
        // Bind staged bind groups with O(1) _dirtyBgMask bitmask elision (slots 0..7 + overflow).
        let bgMask = exec._stagedBgMask;
        let fastElided = 0;
        if (bgMask !== 0) {
          const elideBg = exec._elideRedundantBindGroups;
          const dirtyBg = exec._dirtyBgMask;
          const boundBg = exec._boundBgMask;
          const bgGroups = exec._stagedBgGroups;
          const boundBgGroups = exec._boundBgGroups;
          const bgHasDyn = exec._stagedBgHasDyn;
          const bgDynSrc = exec._stagedBgDynSource;
          const bgDynStart = exec._stagedBgDynStart;
          const bgDynLen = exec._stagedBgDynLength;
          while (bgMask !== 0) {
            const bit = bgMask & -bgMask;
            const slot = 31 - Math.clz32(bit);
            bgMask ^= bit;
            const bg = bgGroups[slot];
            if (!exec._isBindGroupLive(bg)) {
              exec._boundBgMask &= ~bit;
              boundBgGroups[slot] = null;
              exec._boundBgHasDyn[slot] = 0;
              exec._boundBgDynLen[slot] = 0;
              exec._dirtyBgMask |= bit;
              exec._stats.bindGroupGuards += 1;
              exec._stats.skippedBindGroupBindings += 1;
              continue;
            }
            const hasDyn = bgHasDyn[slot];
            if (
              elideBg &&
              (dirtyBg & bit) === 0 &&
              (boundBg & bit) !== 0 &&
              boundBgGroups[slot] === bg &&
              (hasDyn === 0 ||
                exec._fastDynamicOffsetsEqual(slot, 1, bgDynSrc[slot], bgDynStart[slot], bgDynLen[slot]))
            ) {
              fastElided += 1;
              continue;
            }
            const bound = exec._bindFastBindGroupOnPassSynced(
              pass,
              slot,
              bit,
              bg,
              hasDyn,
              bgDynSrc[slot],
              bgDynStart[slot],
              bgDynLen[slot],
              true
            );
            if (!bound) {
              fastElided += 1;
            }
          }
        }
        if (fastElided > 0) {
          bindGroupsElided += fastElided;
          exec._stats.redundantBindGroupSkips += fastElided;
          exec._stats.elidedBindGroupSets += fastElided;
          exec._stats.totalElidedStateCalls += fastElided;
          exec._totalStateCalls += fastElided;
        }
        if (exec._stagedBgOverflow !== null && exec._stagedBgOverflow.size > 0) {
          for (const [groupIndex, entry] of exec._stagedBgOverflow.entries()) {
            if (!entry || !exec._isBindGroupLive(entry.bindGroup)) {
              if (exec._boundBgOverflow !== null) {
                exec._boundBgOverflow.delete(groupIndex);
              }
              exec._stats.bindGroupGuards += 1;
              exec._stats.skippedBindGroupBindings += 1;
              continue;
            }
            const bound = exec._bindBindGroupOnPass(
              pass,
              groupIndex,
              entry.bindGroup,
              entry.dynamicOffsets || null,
              entry.dynStart || 0,
              entry.dynLen !== undefined ? entry.dynLen : -1,
              true
            );
            if (!bound) {
              bindGroupsElided += 1;
            }
          }
        }
      }

      result.bindGroupsElided = bindGroupsElided;
      if (indirect) {
        pass.dispatchWorkgroupsIndirect(indirectBuffer, indirectOffset);
      } else {
        pass.dispatchWorkgroups(x, y, z);
      }
      exec._stats.computeDispatches += 1;
      result.executed = true;
      return result;
    } catch (err) {
      exec._clearBoundPassState();
      exec._stats.passErrors += 1;
      exec._stats.skippedComputeDispatches += 1;
      exec._warn('Compute dispatch execution failed', {
        error: String(err && err.message ? err.message : err),
      });
      result.skipped = true;
      result.reason = 'pass-error';
      return result;
    }
  }

  function executeCompute(exec, pass, computeArgs = {}) {
    const args = computeArgs && typeof computeArgs === 'object' ? computeArgs : null;
    const indirect = Boolean(args && (args.indirect === true || args.indirectBuffer));
    if (
      indirect &&
      args &&
      args.clamp === true &&
      (args.commandEncoder || args.clampComputePass)
    ) {
      return executeClampedDispatchIndirect(
        exec,
        args.commandEncoder || null,
        pass,
        args
      );
    }
    const rawX = args ? (args.workgroupCountX !== undefined ? args.workgroupCountX : args.x) : 0;
    const rawY = args
      ? args.workgroupCountY !== undefined
        ? args.workgroupCountY
        : args.y !== undefined
          ? args.y
          : 1
      : 1;
    const rawZ = args
      ? args.workgroupCountZ !== undefined
        ? args.workgroupCountZ
        : args.z !== undefined
          ? args.z
          : 1
      : 1;
    const indirectBuffer = args && args.indirectBuffer !== undefined ? args.indirectBuffer : null;
    const indirectOffset = args && args.indirectOffset !== undefined ? args.indirectOffset : 0;
    return executeComputeCore(exec, pass, args, indirect, rawX, rawY, rawZ, indirectBuffer, indirectOffset);
  }

  function clampIndirectArgs(exec, passOrEncoder, kind, indirectBuffer, indirectOffset = 0, options, out) {
    const target =
      out !== undefined && out !== null && typeof out === 'object'
        ? out
        : options && options.reuseResult === true
          ? exec._scratchClampResult
          : null;
    const clampExec =
      (options && options.clampExecutor) || getIndirectClampExecutor(exec);
    if (!clampExec) {
      if (target) {
        target.ok = false;
        target.encoded = false;
        target.kind = kind;
        target.commandCount = 0;
        target.workgroupsX = 0;
        target.dstBuffer = null;
        target.dstOffset = 0;
        target.dstByteLength = 0;
        target.recordBytes = 0;
        target.stride = 0;
        target.zeroedFirstInstance = false;
        target.hasCountBuffer = false;
        target.cacheHit = false;
        target.reason = 'clamp-executor-unavailable';
        return target;
      }
      return {
        ok: false,
        encoded: false,
        kind,
        commandCount: 0,
        workgroupsX: 0,
        dstBuffer: null,
        dstOffset: 0,
        dstByteLength: 0,
        recordBytes: 0,
        stride: 0,
        zeroedFirstInstance: false,
        hasCountBuffer: false,
        cacheHit: false,
        reason: 'clamp-executor-unavailable',
      };
    }

    const opts = exec._scratchClampOptions;
    opts.srcBuffer = indirectBuffer;
    opts.srcOffset = indirectOffset;
    opts.dstBuffer = options && options.dstBuffer !== undefined ? options.dstBuffer : null;
    opts.dstOffset = options && options.dstOffset !== undefined ? options.dstOffset : 0;
    opts.countBuffer = options && options.countBuffer !== undefined ? options.countBuffer : null;
    opts.countOffset = options && options.countOffset !== undefined ? options.countOffset : 0;
    opts.commandCount =
      options && options.commandCount !== undefined
        ? options.commandCount
        : options && options.count !== undefined
          ? options.count
          : 1;
    opts.stride = options && options.stride !== undefined ? options.stride : undefined;
    opts.maxVertexCount =
      options && options.maxVertexCount !== undefined ? options.maxVertexCount : undefined;
    opts.maxIndexCount =
      options && options.maxIndexCount !== undefined ? options.maxIndexCount : undefined;
    opts.maxInstanceCount =
      options && options.maxInstanceCount !== undefined ? options.maxInstanceCount : undefined;
    opts.maxWorkgroupsX =
      options && options.maxWorkgroupsX !== undefined ? options.maxWorkgroupsX : undefined;
    opts.maxWorkgroupsY =
      options && options.maxWorkgroupsY !== undefined ? options.maxWorkgroupsY : undefined;
    opts.maxWorkgroupsZ =
      options && options.maxWorkgroupsZ !== undefined ? options.maxWorkgroupsZ : undefined;
    opts.maxMeshVerticesPerGroup =
      options && options.maxMeshVerticesPerGroup !== undefined
        ? options.maxMeshVerticesPerGroup
        : undefined;
    opts.maxMeshTotalVertices =
      options && options.maxMeshTotalVertices !== undefined
        ? options.maxMeshTotalVertices
        : undefined;
    opts.indirectFirstInstance =
      options && options.indirectFirstInstance !== undefined
        ? options.indirectFirstInstance
        : supportsIndirectFirstInstance(exec);
    opts.maxIndirectBatchCount =
      options && options.maxIndirectBatchCount !== undefined
        ? options.maxIndirectBatchCount
        : undefined;
    opts.clampBatch = !options || options.clampBatch !== false;

    let res;
    try {
      res = clampExec.encodeClamp(passOrEncoder, kind, opts, target);
    } finally {
      opts.srcBuffer = null;
      opts.dstBuffer = null;
      opts.countBuffer = null;
    }
    if (res.ok && res.encoded) {
      // If the clamp compute shader encoded directly onto a compute pass currently tracked
      // by exec, its setPipeline/setBindGroup(0) invalidated our tracked pass state.
      if (passOrEncoder && exec._boundPass === passOrEncoder) {
        exec._clearBoundPassState();
      }
      exec._stats.indirectClampPasses += 1;
      if (res.zeroedFirstInstance) {
        exec._stats.indirectFirstInstanceClamped += res.commandCount;
      }
    }
    return res;
  }

  function executeClampedDrawIndirectCore(exec, encoder, renderPass, drawArgs, forceIndexed) {
    const args = drawArgs && typeof drawArgs === 'object' ? drawArgs : null;
    const indexed = forceIndexed !== null ? forceIndexed : Boolean(args && args.indexed);
    const srcBuf = args && args.indirectBuffer !== undefined ? args.indirectBuffer : null;
    const srcOff = args && args.indirectOffset !== undefined ? args.indirectOffset : 0;
    const clampTarget = args && args.clampComputePass ? args.clampComputePass : encoder;

    const clampRes = clampIndirectArgs(
      exec,
      clampTarget,
      indexed ? 'drawIndexed' : 'draw',
      srcBuf,
      srcOff,
      args,
      exec._scratchClampResult
    );
    const clampOk = clampRes.ok;
    const clampEncoded = clampRes.encoded;
    const clampDstBuf = clampRes.dstBuffer;
    const clampDstOff = clampRes.dstOffset;
    const clampStride = clampRes.stride > 0 ? clampRes.stride : indexed ? 20 : 16;
    const clampCount = clampRes.commandCount > 0 ? clampRes.commandCount : 1;
    const clampZeroedFirstInstance = clampRes.zeroedFirstInstance;
    const clampReason = clampRes.reason;
    exec._scratchClampResult.dstBuffer = null;

    if (!clampOk) {
      const result = exec._acquireDrawResult(
        indexed,
        true,
        0,
        0,
        Number.isInteger(srcOff) && srcOff >= 0 ? srcOff : 0,
        args !== null ? args.reuseResult : false
      );
      exec._recordSkip('invalid-indirect-buffer', true);
      result.skipped = true;
      result.reason = clampReason || 'indirect-clamp-failed';
      return result;
    }
    if (!clampEncoded) {
      const result = exec._acquireDrawResult(
        indexed,
        true,
        0,
        0,
        clampDstOff,
        args !== null ? args.reuseResult : false
      );
      exec._recordSkip('zero-draw-count', false);
      result.skipped = true;
      result.reason = 'zero-draw-count';
      return result;
    }

    let drawRes = null;
    let drawsIssued = 0;
    if (clampCount === 1) {
      drawRes = executeDrawIndirectCore(exec, renderPass, args, indexed, clampDstBuf, clampDstOff);
      if (drawRes.executed) {
        drawsIssued = 1;
      }
    } else {
      let lastFailReason = null;
      for (let i = 0, off = clampDstOff; i < clampCount; i += 1, off += clampStride) {
        drawRes = executeDrawIndirectCore(exec, renderPass, args, indexed, clampDstBuf, off);
        if (drawRes.executed) {
          drawsIssued += 1;
        } else if (lastFailReason === null) {
          lastFailReason = drawRes.reason;
        }
      }
      if (drawRes !== null) {
        drawRes.executed = drawsIssued > 0;
        drawRes.skipped = drawsIssued === 0;
        drawRes.reason = drawsIssued > 0 ? null : lastFailReason;
        drawRes.indirectOffset = clampDstOff;
        drawRes.drawsIssued = drawsIssued;
      }
    }
    if (drawsIssued > 0) {
      exec._stats.clampedIndirectDraws += drawsIssued;
    }
    drawRes.clamped = true;
    drawRes.clampedBuffer = clampDstBuf;
    drawRes.clampedOffset = clampDstOff;
    drawRes.zeroedFirstInstance = clampZeroedFirstInstance;
    return drawRes;
  }

  function executeClampedDrawIndirect(exec, encoder, renderPass, drawArgs = {}) {
    return executeClampedDrawIndirectCore(exec, encoder, renderPass, drawArgs, null);
  }

  function executeClampedDrawIndexedIndirect(exec, encoder, renderPass, drawArgs = {}) {
    return executeClampedDrawIndirectCore(exec, encoder, renderPass, drawArgs, true);
  }

  function executeClampedDispatchIndirect(exec, encoder, computePass, computeArgs = {}) {
    const args = computeArgs && typeof computeArgs === 'object' ? computeArgs : null;
    const srcBuf = args && args.indirectBuffer !== undefined ? args.indirectBuffer : null;
    const srcOff = args && args.indirectOffset !== undefined ? args.indirectOffset : 0;
    const clampTarget = args && args.clampComputePass ? args.clampComputePass : encoder;

    const clampRes = clampIndirectArgs(
      exec,
      clampTarget,
      'dispatch',
      srcBuf,
      srcOff,
      args,
      exec._scratchClampResult
    );
    const clampOk = clampRes.ok;
    const clampEncoded = clampRes.encoded;
    const clampDstBuf = clampRes.dstBuffer;
    const clampDstOff = clampRes.dstOffset;
    const clampReason = clampRes.reason;
    exec._scratchClampResult.dstBuffer = null;

    if (!clampOk) {
      exec._stats.skippedComputeDispatches += 1;
      const reuse = exec._reuseDrawResult || (args !== null && args.reuseResult === true);
      const r = resetComputeResultInPlace(
        reuse ? exec._reusableComputeResult : createComputeResultObject(),
        true,
        0,
        0,
        0,
        0
      );
      r.skipped = true;
      r.reason = clampReason || 'indirect-clamp-failed';
      return r;
    }
    if (!clampEncoded) {
      exec._stats.skippedComputeDispatches += 1;
      const reuse = exec._reuseDrawResult || (args !== null && args.reuseResult === true);
      const r = resetComputeResultInPlace(
        reuse ? exec._reusableComputeResult : createComputeResultObject(),
        true,
        clampDstOff,
        0,
        0,
        0
      );
      r.skipped = true;
      r.reason = 'zero-workgroup-count';
      return r;
    }

    const ownedPass = !computePass;
    const targetPass =
      computePass ||
      (encoder && typeof encoder.beginComputePass === 'function'
        ? encoder.beginComputePass(args && args.computePassDescriptor)
        : null);

    const cArgs = exec._scratchMeshComputeArgs;
    cArgs.pipeline = args && args.pipeline !== undefined ? args.pipeline : exec._activeComputePipeline;
    cArgs.bindGroups = args && args.bindGroups !== undefined ? args.bindGroups : null;
    cArgs.workgroupCountX = 0;
    cArgs.workgroupCountY = 0;
    cArgs.workgroupCountZ = 0;
    cArgs.indirect = true;
    cArgs.indirectBuffer = clampDstBuf;
    cArgs.indirectOffset = clampDstOff;
    cArgs.reuseResult = Boolean(exec._reuseDrawResult || (args !== null && args.reuseResult === true));

    let execRes;
    try {
      execRes = executeCompute(exec, targetPass, cArgs);
    } finally {
      cArgs.pipeline = null;
      cArgs.bindGroups = null;
      cArgs.indirectBuffer = null;
      if (ownedPass && targetPass && typeof targetPass.end === 'function') {
        targetPass.end();
        exec._clearBoundPassState();
      }
    }
    if (execRes.executed) {
      exec._stats.clampedIndirectDispatches += 1;
    }
    execRes.clamped = true;
    execRes.clampedBuffer = clampDstBuf;
    execRes.clampedOffset = clampDstOff;
    return execRes;
  }

  function executeMeshComputeDraw(exec, commandEncoder, meshSpec, out) {
    const spec = meshSpec && typeof meshSpec === 'object' ? meshSpec : null;
    const reuse =
      exec._reuseDrawResult || (spec !== null && spec.reuseResult === true);
    const result =
      out !== undefined && out !== null && typeof out === 'object'
        ? out
        : spec && spec.out && typeof spec.out === 'object'
          ? spec.out
          : reuse
            ? exec._reusableMeshResult
            : {
                ok: false,
                executed: false,
                skipped: false,
                elided: false,
                reason: null,
                indirectDispatch: false,
                dispatchClamped: false,
                drawClamped: false,
                indexed: false,
                drawsIssued: 0,
                drawIndirectBuffer: null,
                drawIndirectOffset: 0,
                zeroedFirstInstance: false,
              };

    result.ok = false;
    result.executed = false;
    result.skipped = false;
    result.elided = false;
    result.reason = null;
    result.indirectDispatch = false;
    result.dispatchClamped = false;
    result.drawClamped = false;
    result.indexed = false;
    result.drawsIssued = 0;
    result.drawIndirectBuffer = null;
    result.drawIndirectOffset = 0;
    result.zeroedFirstInstance = false;

    if (exec._destroyed) {
      exec._recordSkip('executor-destroyed', false);
      result.skipped = true;
      result.reason = 'executor-destroyed';
      return result;
    }
    if (!spec) {
      exec._recordSkip('invalid-mesh-spec', false);
      result.skipped = true;
      result.reason = 'invalid-mesh-spec';
      return result;
    }

    const indexed = Boolean(spec.indexed);
    const indirectDispatch = Boolean(
      spec.indirectDispatch === true || spec.dispatchIndirectBuffer
    );
    result.indexed = indexed;
    result.indirectDispatch = indirectDispatch;

    const drawCount =
      spec.drawCount !== undefined ? toNonNegativeInt(spec.drawCount, -1) : 1;
    if (drawCount < 0) {
      exec._recordSkip('invalid-draw-count', true);
      result.skipped = true;
      result.reason = 'invalid-draw-count';
      return result;
    }
    if (drawCount === 0) {
      exec._stats.meshZeroCountElided += 1;
      result.ok = true;
      result.elided = true;
      result.skipped = true;
      result.reason = 'zero-draw-count';
      return result;
    }

    let gx = 0;
    let gy = 1;
    let gz = 1;
    if (!indirectDispatch) {
      gx = toNonNegativeInt(
        spec.workgroupCountX !== undefined
          ? spec.workgroupCountX
          : spec.meshGroupsX !== undefined
            ? spec.meshGroupsX
            : spec.x,
        0
      );
      gy = toNonNegativeInt(
        spec.workgroupCountY !== undefined
          ? spec.workgroupCountY
          : spec.meshGroupsY !== undefined
            ? spec.meshGroupsY
            : spec.y !== undefined
              ? spec.y
              : 1,
        0
      );
      gz = toNonNegativeInt(
        spec.workgroupCountZ !== undefined
          ? spec.workgroupCountZ
          : spec.meshGroupsZ !== undefined
            ? spec.meshGroupsZ
            : spec.z !== undefined
              ? spec.z
              : 1,
        0
      );
      if (gx <= 0 || gy <= 0 || gz <= 0) {
        exec._stats.meshZeroCountElided += 1;
        result.ok = true;
        result.elided = true;
        result.skipped = true;
        result.reason = 'zero-workgroup-count';
        return result;
      }
      const maxWg = resolveExecutorMaxComputeWorkgroups(exec);
      if (gx > maxWg) gx = maxWg;
      if (gy > maxWg) gy = maxWg;
      if (gz > maxWg) gz = maxWg;
    }

    const meshPipeline =
      spec.meshPipeline !== undefined ? spec.meshPipeline : exec._activeComputePipeline;
    if (!meshPipeline || typeof meshPipeline !== 'object' || meshPipeline.destroyed === true) {
      exec._stats.skippedComputeDispatches += 1;
      exec._recordSkip('no-mesh-pipeline', false);
      result.skipped = true;
      result.reason = 'no-mesh-pipeline';
      return result;
    }

    const renderPipeline =
      spec.renderPipeline !== undefined ? spec.renderPipeline : exec._activePipeline;

    // Stage 1: Optional GPU clamp of indirect mesh dispatch buffer.
    let dispatchBuf = spec.dispatchIndirectBuffer || null;
    let dispatchOff = spec.dispatchIndirectOffset || 0;
    const canClamp = Boolean(spec.clampExecutor || getIndirectClampExecutor(exec));

    if (indirectDispatch && spec.clampDispatch !== false && canClamp) {
      const clampTarget = spec.clampComputePass || commandEncoder;
      if (
        clampTarget &&
        (typeof clampTarget.beginComputePass === 'function' ||
          typeof clampTarget.dispatchWorkgroups === 'function')
      ) {
        const clampOpts = exec._scratchClampOptions;
        clampOpts.srcBuffer = dispatchBuf;
        clampOpts.srcOffset = dispatchOff;
        clampOpts.dstBuffer = spec.clampedDispatchBuffer || null;
        clampOpts.dstOffset = spec.clampedDispatchOffset || 0;
        clampOpts.countBuffer = spec.dispatchCountBuffer || null;
        clampOpts.countOffset = spec.dispatchCountOffset || 0;
        clampOpts.commandCount = 1;
        clampOpts.stride = 12;
        clampOpts.maxVertexCount = undefined;
        clampOpts.maxIndexCount = undefined;
        clampOpts.maxInstanceCount = undefined;
        clampOpts.maxWorkgroupsX = spec.maxWorkgroupsX;
        clampOpts.maxWorkgroupsY = spec.maxWorkgroupsY;
        clampOpts.maxWorkgroupsZ = spec.maxWorkgroupsZ;
        clampOpts.maxMeshVerticesPerGroup = undefined;
        clampOpts.maxMeshTotalVertices = undefined;
        clampOpts.indirectFirstInstance = undefined;
        clampOpts.maxIndirectBatchCount = undefined;
        clampOpts.clampBatch = true;

        const clampExec = spec.clampExecutor || getIndirectClampExecutor(exec);
        let cRes;
        let cOk = false;
        let cEncoded = false;
        let cDstBuf = null;
        let cDstOff = 0;
        let cReason = null;
        try {
          cRes = clampExec.encodeClamp(
            clampTarget,
            'dispatch',
            clampOpts,
            exec._scratchClampResult
          );
          cOk = cRes.ok;
          cEncoded = cRes.encoded;
          cDstBuf = cRes.dstBuffer;
          cDstOff = cRes.dstOffset;
          cReason = cRes.reason;
        } finally {
          clampOpts.srcBuffer = null;
          clampOpts.dstBuffer = null;
          clampOpts.countBuffer = null;
          exec._scratchClampResult.dstBuffer = null;
        }
        if (!cOk) {
          exec._stats.skippedComputeDispatches += 1;
          exec._recordSkip('invalid-indirect-buffer', true);
          result.skipped = true;
          result.reason = cReason || 'dispatch-clamp-failed';
          return result;
        }
        if (!cEncoded) {
          exec._stats.meshZeroCountElided += 1;
          result.ok = true;
          result.elided = true;
          result.skipped = true;
          result.reason = 'zero-workgroup-count';
          return result;
        }
        if (exec._boundPass === clampTarget) {
          exec._clearBoundPassState();
        }
        exec._stats.indirectClampPasses += 1;
        exec._stats.clampedIndirectDispatches += 1;
        dispatchBuf = cDstBuf;
        dispatchOff = cDstOff;
        result.dispatchClamped = true;
      }
    }

    // Stage 2: Mesh compute pass (writes generated geometry + draw-indirect args).
    const ownedComputePass = !spec.computePass;
    const computePass =
      spec.computePass ||
      (commandEncoder && typeof commandEncoder.beginComputePass === 'function'
        ? commandEncoder.beginComputePass(spec.computePassDescriptor)
        : null);
    if (!computePass || typeof computePass.setPipeline !== 'function') {
      if (ownedComputePass && computePass && typeof computePass.end === 'function') {
        computePass.end();
      }
      exec._stats.skippedComputeDispatches += 1;
      exec._recordSkip('invalid-compute-pass', false);
      result.skipped = true;
      result.reason = 'invalid-compute-pass';
      return result;
    }

    const cArgs = exec._scratchMeshComputeArgs;
    cArgs.pipeline = meshPipeline;
    cArgs.bindGroups = Array.isArray(spec.meshBindGroups) ? spec.meshBindGroups : null;
    cArgs.workgroupCountX = indirectDispatch ? 0 : gx;
    cArgs.workgroupCountY = indirectDispatch ? 0 : gy;
    cArgs.workgroupCountZ = indirectDispatch ? 0 : gz;
    cArgs.indirect = indirectDispatch;
    cArgs.indirectBuffer = indirectDispatch ? dispatchBuf : null;
    cArgs.indirectOffset = indirectDispatch ? dispatchOff : 0;
    cArgs.reuseResult = true;

    let compRes;
    try {
      compRes = executeCompute(exec, computePass, cArgs);
    } finally {
      cArgs.pipeline = null;
      cArgs.bindGroups = null;
      cArgs.indirectBuffer = null;
      if (ownedComputePass && typeof computePass.end === 'function') {
        computePass.end();
        exec._clearBoundPassState();
      }
    }
    if (!compRes.executed) {
      exec._recordSkip(compRes.reason || 'mesh-compute-failed', false);
      result.skipped = true;
      result.reason = compRes.reason || 'mesh-compute-failed';
      return result;
    }

    // Stage 3: Optional GPU clamp of generated draw-indirect arguments.
    const recordBytes = indexed ? 20 : 16;
    let drawBuf = spec.drawIndirectBuffer || null;
    let drawOff = spec.drawIndirectOffset || 0;
    let drawStride = spec.drawStride !== undefined ? spec.drawStride : recordBytes;
    let effectiveDrawCount = drawCount;

    if (spec.clampDrawIndirect !== false && canClamp) {
      const clampTarget = spec.drawClampComputePass || commandEncoder;
      if (
        clampTarget &&
        (typeof clampTarget.beginComputePass === 'function' ||
          typeof clampTarget.dispatchWorkgroups === 'function')
      ) {
        const clampOpts = exec._scratchClampOptions;
        clampOpts.srcBuffer = drawBuf;
        clampOpts.srcOffset = drawOff;
        clampOpts.dstBuffer = spec.clampedDrawBuffer || null;
        clampOpts.dstOffset = spec.clampedDrawOffset || 0;
        clampOpts.countBuffer = spec.drawCountBuffer || null;
        clampOpts.countOffset = spec.drawCountOffset || 0;
        clampOpts.commandCount = drawCount;
        clampOpts.stride = drawStride;
        clampOpts.maxVertexCount = spec.maxVertexCount;
        clampOpts.maxIndexCount = spec.maxIndexCount;
        clampOpts.maxInstanceCount = spec.maxInstanceCount;
        clampOpts.maxWorkgroupsX = undefined;
        clampOpts.maxWorkgroupsY = undefined;
        clampOpts.maxWorkgroupsZ = undefined;
        clampOpts.maxMeshVerticesPerGroup = undefined;
        clampOpts.maxMeshTotalVertices = undefined;
        clampOpts.indirectFirstInstance =
          spec.indirectFirstInstance !== undefined
            ? spec.indirectFirstInstance
            : supportsIndirectFirstInstance(exec);
        clampOpts.maxIndirectBatchCount = spec.maxIndirectBatchCount;
        clampOpts.clampBatch = spec.clampBatch !== false;

        const clampExec = spec.clampExecutor || getIndirectClampExecutor(exec);
        let dOk = false;
        let dEncoded = false;
        let dDstBuf = null;
        let dDstOff = 0;
        let dStride = drawStride;
        let dCount = effectiveDrawCount;
        let dZeroFirst = false;
        let dReason = null;
        try {
          const dClamp = clampExec.encodeClamp(
            clampTarget,
            indexed ? 'drawIndexed' : 'draw',
            clampOpts,
            exec._scratchClampResult
          );
          dOk = dClamp.ok;
          dEncoded = dClamp.encoded;
          dDstBuf = dClamp.dstBuffer;
          dDstOff = dClamp.dstOffset;
          dStride = dClamp.stride;
          dCount = dClamp.commandCount;
          dZeroFirst = dClamp.zeroedFirstInstance;
          dReason = dClamp.reason;
        } finally {
          clampOpts.srcBuffer = null;
          clampOpts.dstBuffer = null;
          clampOpts.countBuffer = null;
          exec._scratchClampResult.dstBuffer = null;
        }
        if (!dOk) {
          exec._recordSkip('invalid-indirect-buffer', true);
          result.skipped = true;
          result.reason = dReason || 'draw-clamp-failed';
          return result;
        }
        if (!dEncoded) {
          exec._stats.meshZeroCountElided += 1;
          result.ok = true;
          result.elided = true;
          result.skipped = true;
          result.reason = 'zero-draw-count';
          return result;
        }
        if (exec._boundPass === clampTarget) {
          exec._clearBoundPassState();
        }
        exec._stats.indirectClampPasses += 1;
        if (dZeroFirst) {
          exec._stats.indirectFirstInstanceClamped += dCount;
        }
        drawBuf = dDstBuf;
        drawOff = dDstOff;
        drawStride = dStride;
        effectiveDrawCount = dCount;
        result.drawClamped = true;
        result.zeroedFirstInstance = dZeroFirst;
      }
    } else {
      if (
        effectiveDrawCount > 1 &&
        (!Number.isSafeInteger(drawStride) || drawStride < recordBytes || drawStride % 4 !== 0)
      ) {
        exec._recordSkip('invalid-indirect-buffer', true);
        result.skipped = true;
        result.reason = 'INVALID_STRIDE';
        return result;
      }
      const maxBatch =
        typeof spec.maxIndirectBatchCount === 'number' &&
        Number.isInteger(spec.maxIndirectBatchCount) &&
        spec.maxIndirectBatchCount >= 1
          ? spec.maxIndirectBatchCount
          : DEFAULT_MAX_INDIRECT_BATCH_COUNT;
      if (effectiveDrawCount > maxBatch) {
        if (spec.clampBatch === false) {
          exec._recordSkip('invalid-indirect-buffer', true);
          result.skipped = true;
          result.reason = 'BATCH_LIMIT_EXCEEDED';
          return result;
        }
        effectiveDrawCount = maxBatch;
      }
    }

    // Stage 4: Render pass over generated mesh vertex/index buffers + indirect draw args.
    const ownedRenderPass = !spec.renderPass;
    const renderPass =
      spec.renderPass ||
      (commandEncoder && typeof commandEncoder.beginRenderPass === 'function'
        ? commandEncoder.beginRenderPass(spec.renderPassDescriptor)
        : null);
    if (!renderPass || typeof renderPass.setPipeline !== 'function') {
      if (ownedRenderPass && renderPass && typeof renderPass.end === 'function') {
        renderPass.end();
      }
      exec._recordSkip('invalid-render-pass', false);
      result.skipped = true;
      result.reason = 'invalid-render-pass';
      return result;
    }

    // Snapshot any staged render state slots temporarily overridden by this mesh draw so
    // consecutive mesh draws never leak extra bind groups, vertex buffers, index buffers,
    // or pipelines into subsequent draws while preserving pre-staged global bindings.
    const hasPipelineOverride = renderPipeline !== undefined && renderPipeline !== null;
    const savedPipeline = hasPipelineOverride ? exec._activePipeline : null;

    let savedBgCount = 0;
    let savedBgMask = 0;
    let savedBgOverflow = null;
    let savedVbCount = 0;
    let savedVbMask = 0;
    let savedVbOverflow = null;
    const hasIbOverride = Boolean(indexed && spec.indexBuffer);
    let savedHasIb = false;
    let savedIbBuf = null;
    let savedIbFmt = 'uint16';
    let savedIbOff = 0;
    let savedIbSize = null;

    let drawsIssued = 0;
    let lastFailReason = null;
    let renderBgFailed = false;
    const dArgs = exec._scratchMeshDrawArgs;

    try {
      if (hasPipelineOverride) {
        exec.setPipeline(renderPipeline);
      }

      const realRenderPipeline =
        renderPipeline && typeof renderPipeline === 'object' && renderPipeline.pipeline
          ? renderPipeline.pipeline
          : renderPipeline;

      if (Array.isArray(spec.renderBindGroups)) {
        for (let i = 0; i < spec.renderBindGroups.length; i += 1) {
          const bg = spec.renderBindGroups[i];
          if (!bg) continue;
          const groupIndex = Number.isInteger(bg.groupIndex) ? bg.groupIndex : i;
          if (!Number.isInteger(groupIndex) || groupIndex < 0) {
            continue;
          }
          if (groupIndex < 8) {
            const bit = 1 << groupIndex;
            if ((savedBgMask & bit) === 0) {
              savedBgMask |= bit;
              const idx = savedBgCount;
              savedBgCount += 1;
              exec._meshSavedBgSlots[idx] = groupIndex;
              const had = (exec._stagedBgMask & bit) !== 0 ? 1 : 0;
              exec._meshSavedBgHad[idx] = had;
              if (had === 1) {
                exec._meshSavedBgRaw[idx] = exec._stagedBgRaw[groupIndex];
                exec._meshSavedBgMeta[idx] = exec._stagedBgMeta[groupIndex];
                exec._meshSavedBgHasDyn[idx] = exec._stagedBgHasDyn[groupIndex];
                exec._meshSavedBgDynSource[idx] = exec._stagedBgDynSource[groupIndex];
                exec._meshSavedBgDynStart[idx] = exec._stagedBgDynStart[groupIndex];
                exec._meshSavedBgDynLength[idx] = exec._stagedBgDynLength[groupIndex];
              }
            }
          } else {
            if (savedBgOverflow === null) savedBgOverflow = [];
            let alreadySaved = false;
            for (let s = 0; s < savedBgOverflow.length; s += 1) {
              if (savedBgOverflow[s].slot === groupIndex) {
                alreadySaved = true;
                break;
              }
            }
            if (!alreadySaved) {
              const prevRec =
                exec._stagedBgOverflow !== null ? exec._stagedBgOverflow.get(groupIndex) : undefined;
              savedBgOverflow.push(
                prevRec
                  ? {
                      slot: groupIndex,
                      had: true,
                      bindGroup: prevRec.bindGroup,
                      dynamicOffsets: prevRec.dynamicOffsets,
                      dynStart: prevRec.dynStart,
                      dynLen: prevRec.dynLen,
                    }
                  : { slot: groupIndex, had: false }
              );
            }
          }

          let handle = null;
          const builtFromEntries =
            Array.isArray(bg.entries) && !bg.bindGroup && bg.kind !== 'GPUBindGroup';
          if (builtFromEntries) {
            const bgLabel = typeof bg.label === 'string' ? bg.label : null;
            if (bg.layout) {
              handle =
                exec._device && typeof exec._device.createBindGroup === 'function'
                  ? exec._getOrCreateBindGroupStructured(
                      BG_OWNER_LAYOUT,
                      bg.layout,
                      groupIndex,
                      bg.entries,
                      bgLabel
                    )
                  : null;
            } else if (
              exec._device &&
              typeof exec._device.createBindGroup === 'function' &&
              realRenderPipeline &&
              typeof realRenderPipeline.getBindGroupLayout === 'function'
            ) {
              handle = exec._getOrCreateBindGroupStructured(
                BG_OWNER_PIPELINE,
                realRenderPipeline,
                groupIndex,
                bg.entries,
                bgLabel
              );
            }
            if (!handle) {
              renderBgFailed = true;
              lastFailReason = 'render-bindgroup-failed';
              exec._recordSkip('render-bindgroup-failed', false);
              break;
            }
          } else {
            handle = bg.bindGroup !== undefined ? bg.bindGroup : bg;
          }
          if (handle) {
            exec.setBindGroup(
              groupIndex,
              handle,
              bg.dynamicOffsets || null,
              bg.dynamicOffsetsDataStart,
              bg.dynamicOffsetsDataLength
            );
          }
        }
      }

      if (!renderBgFailed && Array.isArray(spec.vertexBuffers)) {
        for (let i = 0; i < spec.vertexBuffers.length; i += 1) {
          const vb = spec.vertexBuffers[i];
          if (!vb) continue;
          const slot = Number.isInteger(vb.slot) ? vb.slot : i;
          if (!Number.isInteger(slot) || slot < 0) {
            continue;
          }
          if (slot < 16) {
            const bit = 1 << slot;
            if ((savedVbMask & bit) === 0) {
              savedVbMask |= bit;
              const idx = savedVbCount;
              savedVbCount += 1;
              exec._meshSavedVbSlots[idx] = slot;
              const had = (exec._stagedVbMask & bit) !== 0 ? 1 : 0;
              exec._meshSavedVbHad[idx] = had;
              if (had === 1) {
                exec._meshSavedVbBufs[idx] = exec._stagedVbBuffers[slot];
                exec._meshSavedVbOffsets[idx] = exec._stagedVbOffsets[slot];
                exec._meshSavedVbSizes[idx] = exec._stagedVbSizes[slot];
                exec._meshSavedVbStrides[idx] = exec._stagedVbStrides[slot];
              }
            }
          } else {
            if (savedVbOverflow === null) savedVbOverflow = [];
            let alreadySaved = false;
            for (let s = 0; s < savedVbOverflow.length; s += 1) {
              if (savedVbOverflow[s].slot === slot) {
                alreadySaved = true;
                break;
              }
            }
            if (!alreadySaved) {
              const prevRec =
                exec._stagedVbOverflow !== null ? exec._stagedVbOverflow.get(slot) : undefined;
              savedVbOverflow.push(
                prevRec
                  ? {
                      slot,
                      had: true,
                      buffer: prevRec.buffer,
                      offset: prevRec.offset,
                      size: prevRec.size,
                      stride: prevRec.stride,
                    }
                  : { slot, had: false }
              );
            }
          }
          const buf = vb.buffer !== undefined ? vb.buffer : vb;
          if (vb.stride !== undefined || vb.arrayStride !== undefined) {
            const vbOpts = exec._meshSavedVbOptsScratch;
            vbOpts.offset = vb.offset !== undefined ? vb.offset : 0;
            vbOpts.size = vb.size !== undefined ? vb.size : null;
            vbOpts.stride = vb.stride !== undefined ? vb.stride : vb.arrayStride;
            exec.setVertexBuffer(slot, buf, vbOpts);
          } else {
            exec.setVertexBuffer(
              slot,
              buf,
              vb.offset !== undefined ? vb.offset : 0,
              vb.size !== undefined ? vb.size : null
            );
          }
        }
      }

      if (!renderBgFailed && hasIbOverride) {
        savedHasIb = exec._hasStagedIb;
        if (savedHasIb) {
          savedIbBuf = exec._stagedIbBuffer;
          savedIbFmt = exec._stagedIbFormat;
          savedIbOff = exec._stagedIbOffset;
          savedIbSize = exec._stagedIbSize;
        }
        const ib = spec.indexBuffer;
        const ibBuf = ib.buffer !== undefined ? ib.buffer : ib;
        const ibFmt = ib.format || ib.indexFormat || 'uint32';
        exec.setIndexBuffer(
          ibBuf,
          ibFmt,
          ib.offset !== undefined ? ib.offset : 0,
          ib.size !== undefined ? ib.size : null
        );
      }

      if (!renderBgFailed) {
        dArgs.pipeline = renderPipeline;
        dArgs.indirect = true;
        dArgs.reuseResult = true;

        for (let i = 0, off = drawOff; i < effectiveDrawCount; i += 1, off += drawStride) {
          dArgs.indirectBuffer = drawBuf;
          dArgs.indirectOffset = off;
          const dr = executeDrawIndirectCore(exec, renderPass, dArgs, indexed, drawBuf, off);
          if (dr.executed) {
            drawsIssued += 1;
          } else if (lastFailReason === null) {
            lastFailReason = dr.reason;
          }
        }
      }
    } finally {
      dArgs.pipeline = null;
      dArgs.indirectBuffer = null;
      if (hasPipelineOverride) {
        exec.setPipeline(savedPipeline);
      }
      for (let i = 0; i < savedBgCount; i += 1) {
        const slot = exec._meshSavedBgSlots[i];
        if (exec._meshSavedBgHad[i] === 1) {
          const raw = exec._meshSavedBgRaw[i];
          const meta = exec._meshSavedBgMeta[i];
          if (exec._meshSavedBgHasDyn[i] === 1) {
            const dynLen = exec._meshSavedBgDynLength[i];
            exec.setBindGroup(
              slot,
              raw,
              exec._meshSavedBgDynSource[i],
              exec._meshSavedBgDynStart[i],
              dynLen >= 0 ? dynLen : undefined
            );
            if (meta !== null) {
              exec._stagedBgMeta[slot] = meta;
            }
          } else if (meta !== null) {
            exec.setBindGroup(slot, raw, meta);
          } else {
            exec.setBindGroup(slot, raw);
          }
        } else {
          exec.setBindGroup(slot, null);
        }
        exec._meshSavedBgRaw[i] = null;
        exec._meshSavedBgMeta[i] = null;
        exec._meshSavedBgDynSource[i] = null;
      }
      if (savedBgOverflow !== null) {
        for (let i = 0; i < savedBgOverflow.length; i += 1) {
          const rec = savedBgOverflow[i];
          if (rec.had) {
            exec.setBindGroup(
              rec.slot,
              rec.bindGroup,
              rec.dynamicOffsets || null,
              rec.dynStart,
              rec.dynLen >= 0 ? rec.dynLen : undefined
            );
          } else {
            exec.setBindGroup(rec.slot, null);
          }
        }
      }
      for (let i = 0; i < savedVbCount; i += 1) {
        const slot = exec._meshSavedVbSlots[i];
        if (exec._meshSavedVbHad[i] === 1) {
          const vbOpts = exec._meshSavedVbOptsScratch;
          vbOpts.offset = exec._meshSavedVbOffsets[i];
          vbOpts.size = exec._meshSavedVbSizes[i];
          vbOpts.stride = exec._meshSavedVbStrides[i];
          exec.setVertexBuffer(slot, exec._meshSavedVbBufs[i], vbOpts);
        } else {
          exec.setVertexBuffer(slot, null);
        }
        exec._meshSavedVbBufs[i] = null;
        exec._meshSavedVbSizes[i] = null;
        exec._meshSavedVbStrides[i] = null;
      }
      if (savedVbOverflow !== null) {
        for (let i = 0; i < savedVbOverflow.length; i += 1) {
          const rec = savedVbOverflow[i];
          if (rec.had) {
            const vbOpts = exec._meshSavedVbOptsScratch;
            vbOpts.offset = rec.offset;
            vbOpts.size = rec.size;
            vbOpts.stride = rec.stride;
            exec.setVertexBuffer(rec.slot, rec.buffer, vbOpts);
          } else {
            exec.setVertexBuffer(rec.slot, null);
          }
        }
      }
      if (!renderBgFailed && hasIbOverride) {
        if (savedHasIb) {
          exec.setIndexBuffer(savedIbBuf, savedIbFmt, savedIbOff, savedIbSize);
        } else {
          exec.setIndexBuffer(null);
        }
      }
      if (ownedRenderPass && typeof renderPass.end === 'function') {
        renderPass.end();
        exec._clearBoundPassState();
      }
    }

    if (drawsIssued > 0) {
      exec._stats.meshComputeDraws += 1;
      if (indirectDispatch) {
        exec._stats.meshIndirectComputeDraws += 1;
      }
      if (result.drawClamped) {
        exec._stats.clampedIndirectDraws += drawsIssued;
      }
    }

    result.ok = drawsIssued > 0;
    result.executed = drawsIssued > 0;
    result.skipped = drawsIssued === 0;
    result.drawsIssued = drawsIssued;
    result.drawIndirectBuffer = drawBuf;
    result.drawIndirectOffset = drawOff;
    result.reason = drawsIssued > 0 ? null : lastFailReason || 'mesh-draw-failed';
    return result;
  }

  function executeMultiPassInstancedDraw(exec, pass, spec, out) {
    const hasSpec = spec && typeof spec === 'object';
    const reuse =
      exec._reuseDrawResult || (hasSpec && spec.reuseResult === true);
    const result =
      out !== undefined && out !== null && typeof out === 'object'
        ? out
        : hasSpec && spec.out && typeof spec.out === 'object'
          ? spec.out
          : reuse
            ? exec._reusableMultiPassResult
            : {
                ok: false,
                executed: 0,
                skipped: 0,
                elided: 0,
                clamped: 0,
                fallbackDirect: 0,
                firstInstanceClamped: 0,
                reason: null,
              };

    result.ok = false;
    result.executed = 0;
    result.skipped = 0;
    result.elided = 0;
    result.clamped = 0;
    result.fallbackDirect = 0;
    result.firstInstanceClamped = 0;
    result.reason = null;

    if (exec._destroyed) {
      exec._recordSkip('executor-destroyed', false);
      result.reason = 'executor-destroyed';
      return result;
    }

    const draws = hasSpec
      ? Array.isArray(spec.draws)
        ? spec.draws
        : Array.isArray(spec.passes)
          ? spec.passes
          : null
      : null;
    if (!draws) {
      result.reason = 'invalid-draws-list';
      return result;
    }
    if (draws.length === 0) {
      result.ok = true;
      return result;
    }

    const policy =
      hasSpec && typeof spec.firstInstancePolicy === 'string'
        ? spec.firstInstancePolicy
        : 'clamp';
    const hasFirstInstanceFeature = supportsIndirectFirstInstance(exec);
    const clampEncoder =
      hasSpec && (spec.clampComputePass || spec.commandEncoder)
        ? spec.clampComputePass || spec.commandEncoder
        : null;

    for (let i = 0; i < draws.length; i += 1) {
      const entry = draws[i];
      if (!entry || typeof entry !== 'object') {
        result.skipped += 1;
        continue;
      }
      const targetPass = entry.pass || pass;
      if (entry.pipeline !== undefined && entry.pipeline !== null) {
        exec.setPipeline(entry.pipeline);
      }
      if (Array.isArray(entry.bindGroups)) {
        for (let b = 0; b < entry.bindGroups.length; b += 1) {
          const bg = entry.bindGroups[b];
          if (!bg) continue;
          const groupIdx = Number.isInteger(bg.groupIndex) ? bg.groupIndex : b;
          const handle = bg.bindGroup !== undefined ? bg.bindGroup : bg;
          exec.setBindGroup(
            groupIdx,
            handle,
            bg.dynamicOffsets || null,
            bg.dynamicOffsetsDataStart,
            bg.dynamicOffsetsDataLength
          );
        }
      }
      if (Array.isArray(entry.vertexBuffers)) {
        for (let v = 0; v < entry.vertexBuffers.length; v += 1) {
          const vb = entry.vertexBuffers[v];
          if (!vb) continue;
          const slot = Number.isInteger(vb.slot) ? vb.slot : v;
          const buf = vb.buffer !== undefined ? vb.buffer : vb;
          if (vb.stride !== undefined || vb.arrayStride !== undefined) {
            const vbOpts = exec._meshSavedVbOptsScratch;
            vbOpts.offset = vb.offset || 0;
            vbOpts.size = vb.size !== undefined ? vb.size : null;
            vbOpts.stride = vb.stride !== undefined ? vb.stride : vb.arrayStride;
            exec.setVertexBuffer(slot, buf, vbOpts);
          } else {
            exec.setVertexBuffer(slot, buf, vb.offset || 0, vb.size !== undefined ? vb.size : null);
          }
        }
      }
      if (entry.indexBuffer) {
        const ib = entry.indexBuffer;
        const ibBuf = ib.buffer !== undefined ? ib.buffer : ib;
        const ibFmt = ib.format || ib.indexFormat || 'uint32';
        exec.setIndexBuffer(ibBuf, ibFmt, ib.offset || 0, ib.size !== undefined ? ib.size : null);
      }

      const indexed = Boolean(entry.indexed);
      const indirect = Boolean(entry.indirect === true || entry.indirectBuffer);
      const baseVertex = normalizeSignedBaseVertex(entry.baseVertex);
      const firstInstance = toNonNegativeInt(entry.firstInstance, 0);

      if (!indirect) {
        const count = indexed
          ? toNonNegativeInt(entry.indexCount, 0)
          : toNonNegativeInt(entry.vertexCount, 0);
        const instanceCount = toNonNegativeInt(
          entry.instanceCount !== undefined ? entry.instanceCount : 1,
          0
        );
        if (count <= 0 || instanceCount <= 0) {
          exec._recordSkip('zero-draw-count', false);
          result.elided += 1;
          result.skipped += 1;
          continue;
        }
        const dr = exec._executeDrawCore(
          targetPass,
          exec._scratchReuseDrawOpts,
          indexed,
          count,
          instanceCount,
          toNonNegativeInt(entry.firstVertex, 0),
          toNonNegativeInt(entry.firstIndex, 0),
          baseVertex,
          firstInstance
        );
        if (dr.executed) {
          result.executed += 1;
        } else {
          result.skipped += 1;
          if (result.reason === null) result.reason = dr.reason;
        }
        continue;
      }

      // Indirect draw entry inside multi-pass instanced batch.
      const needsFirstInstanceGate =
        !hasFirstInstanceFeature &&
        (firstInstance > 0 || entry.clamp === true || entry.gpuWritten === true);

      if (needsFirstInstanceGate && policy === 'strict') {
        exec._recordSkip('indirect-first-instance-unsupported', false);
        result.skipped += 1;
        if (result.reason === null) result.reason = 'indirect-first-instance-unsupported';
        continue;
      }

      if (
        needsFirstInstanceGate &&
        policy === 'fallback-direct' &&
        (indexed ? entry.indexCount > 0 : entry.vertexCount > 0)
      ) {
        const count = indexed
          ? toNonNegativeInt(entry.indexCount, 0)
          : toNonNegativeInt(entry.vertexCount, 0);
        const instanceCount = toNonNegativeInt(
          entry.instanceCount !== undefined ? entry.instanceCount : 1,
          0
        );
        const dr = exec._executeDrawCore(
          targetPass,
          exec._scratchReuseDrawOpts,
          indexed,
          count,
          instanceCount,
          toNonNegativeInt(entry.firstVertex, 0),
          toNonNegativeInt(entry.firstIndex, 0),
          baseVertex,
          firstInstance
        );
        if (dr.executed) {
          result.executed += 1;
          result.fallbackDirect += 1;
        } else {
          result.skipped += 1;
          if (result.reason === null) result.reason = dr.reason;
        }
        continue;
      }

      let drawBuf = entry.indirectBuffer || null;
      let drawOff = entry.indirectOffset || 0;
      const entryClampTarget =
        entry.clampComputePass || entry.commandEncoder || clampEncoder;
      let didClamp = false;

      if ((entry.clamp === true || needsFirstInstanceGate) && entryClampTarget) {
        const clampRes = clampIndirectArgs(
          exec,
          entryClampTarget,
          indexed ? 'drawIndexed' : 'draw',
          drawBuf,
          drawOff,
          entry,
          exec._scratchClampResult
        );
        const clampOk = clampRes.ok;
        const clampEncoded = clampRes.encoded;
        const clampDstBuf = clampRes.dstBuffer;
        const clampDstOff = clampRes.dstOffset;
        const clampZeroFirst = clampRes.zeroedFirstInstance;
        const clampReason = clampRes.reason;
        exec._scratchClampResult.dstBuffer = null;
        if (!clampOk) {
          exec._recordSkip('invalid-indirect-buffer', true);
          result.skipped += 1;
          if (result.reason === null) result.reason = clampReason || 'indirect-clamp-failed';
          continue;
        }
        if (!clampEncoded) {
          result.elided += 1;
          result.skipped += 1;
          continue;
        }
        drawBuf = clampDstBuf;
        drawOff = clampDstOff;
        didClamp = true;
        result.clamped += 1;
        if (clampZeroFirst) {
          result.firstInstanceClamped += 1;
        }
      }

      const dArgs = exec._scratchMeshDrawArgs;
      dArgs.pipeline = entry.pipeline !== undefined ? entry.pipeline : exec._activePipeline;
      dArgs.indirect = true;
      dArgs.indirectBuffer = drawBuf;
      dArgs.indirectOffset = drawOff;
      dArgs.reuseResult = true;
      let dr;
      try {
        dr = executeDrawIndirectCore(exec, targetPass, dArgs, indexed, drawBuf, drawOff);
      } finally {
        dArgs.pipeline = null;
        dArgs.indirectBuffer = null;
      }
      if (dr.executed) {
        result.executed += 1;
        if (didClamp) {
          exec._stats.clampedIndirectDraws += 1;
        }
      } else {
        result.skipped += 1;
        if (result.reason === null) result.reason = dr.reason;
      }
    }

    if (result.executed > 0) {
      exec._stats.multiPassInstancedDraws += 1;
      exec._stats.multiPassInstancedSubDraws += result.executed;
    }
    result.ok = result.executed > 0 || (result.elided > 0 && result.skipped === result.elided);
    return result;
  }

  function executeDrawIndirectCore(exec, pass, args, indexed, indirectBuffer, indirectOffset) {
    const safeOffset =
      Number.isInteger(indirectOffset) && indirectOffset >= 0 ? indirectOffset : 0;
    const result = exec._acquireDrawResult(
      indexed,
      true,
      0,
      0,
      safeOffset,
      args !== null ? args.reuseResult : false
    );
    if (result.clampedBuffer !== undefined || result.clamped !== undefined) {
      result.clamped = false;
      result.clampedBuffer = null;
      result.clampedOffset = 0;
      result.zeroedFirstInstance = false;
    }

    if (exec._destroyed) {
      exec._recordSkip('executor-destroyed', false);
      result.skipped = true;
      result.reason = 'executor-destroyed';
      return result;
    }

    if (
      !pass ||
      typeof pass !== 'object' ||
      typeof pass.setPipeline !== 'function' ||
      (indexed
        ? typeof pass.drawIndexedIndirect !== 'function'
        : typeof pass.drawIndirect !== 'function')
    ) {
      exec._recordSkip('invalid-render-pass', false);
      result.skipped = true;
      result.reason = 'invalid-render-pass';
      return result;
    }

    const indStatus = validateIndirectBufferStatus(indirectBuffer, indirectOffset, indexed);
    if (indStatus !== INDIRECT_STATUS_OK) {
      exec._recordSkip('invalid-indirect-buffer', indStatus === INDIRECT_STATUS_INVALID_RANGE);
      result.skipped = true;
      result.reason = 'invalid-indirect-buffer';
      return result;
    }

    const activePipe =
      args !== null && args.pipeline !== undefined ? args.pipeline : exec._activePipeline;
    const isFallback = exec._needsFallbackRoutingFast(args, activePipe);
    result.isFallback = isFallback;

    if (!isFallback) {
      const realPipeline =
        activePipe && activePipe.pipeline ? activePipe.pipeline : activePipe;

      try {
        const bound = exec._bindPipelineOnPass(pass, realPipeline);
        result.pipelineElided = !bound;
        exec._bindPassDynamicState(pass, args, result);
        exec._bindNormalResources(pass, result);
        if (indexed) {
          const ibStatus = exec._validateAndBindIndexBuffer(pass, 1, 0);
          if (ibStatus === IB_STATUS_INVALID || ibStatus === IB_STATUS_INVALID_RANGE) {
            exec._recordSkip('invalid-index-buffer', ibStatus === IB_STATUS_INVALID_RANGE);
            result.skipped = true;
            result.reason = 'invalid-index-buffer';
            return result;
          }
          result.indexBufferElided = ibStatus === IB_STATUS_ELIDED;
          pass.drawIndexedIndirect(indirectBuffer, indirectOffset);
        } else {
          pass.drawIndirect(indirectBuffer, indirectOffset);
        }
        exec._stats.totalDraws += 1;
        exec._stats.normalDraws += 1;
        exec._stats.indirectDraws += 1;
        const pipeFlags =
          activePipe && typeof activePipe === 'object' ? exec._getPipelineMetaFlags(activePipe) : 0;
        exec._recordExecutedDrawVisibility(args, activePipe, false, pipeFlags);
        exec._recordExecutedDrawCategory(args, activePipe, 0, null, pipeFlags);
        result.executed = true;
        return result;
      } catch (err) {
        exec._clearBoundPassState();
        exec._stats.passErrors += 1;
        exec._recordSkip('pass-error', false);
        exec._warn('Normal indirect draw execution failed', {
          error: String(err && err.message ? err.message : err),
        });
        result.skipped = true;
        result.reason = 'pass-error';
        return result;
      }
    }

    if (!exec._enableShaderFallback && !exec._shaderFallbackRouter) {
      exec._recordSkip('no-pipeline', false);
      result.skipped = true;
      result.reason = 'no-pipeline';
      return result;
    }

    const drawState = exec._populateScratchDrawState(
      args,
      indexed,
      true,
      args !== null && args.vertexCount !== undefined ? args.vertexCount : 0,
      0,
      1,
      0,
      0,
      0,
      0
    );

    const resolved = exec._resolveFallbackShadersInto(exec._scratchResolvedFallback, drawState);
    if (!resolved) {
      exec._recordSkip('shader-resolve-failed', false);
      result.skipped = true;
      result.reason = 'shader-resolve-failed';
      return result;
    }

    result.profile = resolved.selectedProfile;
    result.effectiveProfile = resolved.effectiveProfile;

    const fallbackPipeline = exec._getOrCreateFallbackPipeline(resolved, drawState);
    if (!fallbackPipeline) {
      exec._recordSkip('pipeline-creation-failed', false);
      result.skipped = true;
      result.reason = 'pipeline-creation-failed';
      return result;
    }

    try {
      const bound = exec._bindPipelineOnPass(pass, fallbackPipeline);
      result.pipelineElided = !bound;
    } catch (err) {
      exec._clearBoundPassState();
      exec._stats.passErrors += 1;
      exec._recordSkip('pass-error', false);
      exec._warn('pass.setPipeline failed on fallback indirect draw', {
        profile: resolved.effectiveProfile,
        error: String(err && err.message ? err.message : err),
      });
      result.skipped = true;
      result.reason = 'pass-error';
      return result;
    }

    if (resolved.effectiveProfile === FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV) {
      const bgRes = exec._bindFallbackGroupForCbv(pass, fallbackPipeline, drawState);
      result.substitutedCbv = bgRes.substitutedCbv;
      result.bindGroupCacheHit = bgRes.cacheHit;
      if (bgRes.bindGroupElided) result.bindGroupsElided += 1;
      if (!bgRes.ok) {
        exec._recordSkip('fallback-cbv-bind-failed', false);
        result.skipped = true;
        result.reason = 'fallback-cbv-bind-failed';
        return result;
      }
    } else if (resolved.effectiveProfile === FALLBACK_PROFILE.TEXTURED_QUAD_24B) {
      const bgRes = exec._bindFallbackGroupForTexturedQuad(pass, fallbackPipeline, drawState);
      result.substitutedTexture = bgRes.substitutedTexture;
      result.substitutedSampler = bgRes.substitutedSampler;
      result.bindGroupCacheHit = bgRes.cacheHit;
      if (bgRes.bindGroupElided) result.bindGroupsElided += 1;
      if (!bgRes.ok) {
        exec._recordSkip('fallback-texture-bind-failed', false);
        result.skipped = true;
        result.reason = 'fallback-texture-bind-failed';
        return result;
      }

      const vbRes = exec._bindFallbackVertexBuffer24B(pass, drawState, 1, 0);
      result.substitutedVertexBuffer = vbRes.substitutedVertexBuffer;
      if (vbRes.vertexBufferElided) result.vertexBuffersElided += 1;
      if (!vbRes.ok) {
        exec._recordSkip('fallback-vb-bind-failed', false);
        result.skipped = true;
        result.reason = 'fallback-vb-bind-failed';
        return result;
      }
    } else if (resolved.effectiveProfile === FALLBACK_PROFILE.SPLASH_RECT_24B) {
      const bgRes = exec._bindFallbackGroupForSplashRect(pass, fallbackPipeline, drawState);
      result.substitutedCbv = bgRes.substitutedCbv;
      result.substitutedTexture = bgRes.substitutedTexture;
      result.substitutedSampler = bgRes.substitutedSampler;
      result.bindGroupCacheHit = bgRes.cacheHit;
      if (bgRes.bindGroupElided) result.bindGroupsElided += 1;
      if (!bgRes.ok) {
        exec._recordSkip('fallback-splash-bind-failed', false);
        result.skipped = true;
        result.reason = 'fallback-splash-bind-failed';
        return result;
      }

      const vbRes = exec._bindFallbackVertexBufferSplashRect24B(pass, drawState, 1, 0);
      result.substitutedVertexBuffer = vbRes.substitutedVertexBuffer;
      if (vbRes.vertexBufferElided) result.vertexBuffersElided += 1;
      if (!vbRes.ok) {
        exec._recordSkip('fallback-vb-bind-failed', false);
        result.skipped = true;
        result.reason = 'fallback-vb-bind-failed';
        return result;
      }
    }

    try {
      exec._bindPassDynamicState(pass, args, result);
      if (indexed) {
        const ibStatus = exec._validateAndBindIndexBuffer(pass, 1, 0);
        if (ibStatus === IB_STATUS_INVALID || ibStatus === IB_STATUS_INVALID_RANGE) {
          exec._recordSkip('invalid-index-buffer', ibStatus === IB_STATUS_INVALID_RANGE);
          result.skipped = true;
          result.reason = 'invalid-index-buffer';
          return result;
        }
        result.indexBufferElided = ibStatus === IB_STATUS_ELIDED;
        pass.drawIndexedIndirect(indirectBuffer, indirectOffset);
      } else {
        pass.drawIndirect(indirectBuffer, indirectOffset);
      }
    } catch (err) {
      exec._clearBoundPassState();
      exec._stats.passErrors += 1;
      exec._recordSkip('pass-error', false);
      exec._warn('Fallback indirect draw submission failed', {
        profile: resolved.effectiveProfile,
        error: String(err && err.message ? err.message : err),
      });
      result.skipped = true;
      result.reason = 'pass-error';
      return result;
    }

    exec._stats.totalDraws += 1;
    exec._stats.fallbackDraws += 1;
    exec._stats.indirectDraws += 1;
    const countedProfile = Object.prototype.hasOwnProperty.call(
      exec._stats.fallbackProfileCounts,
      resolved.selectedProfile
    )
      ? resolved.selectedProfile
      : FALLBACK_PROFILE.DEFAULT;
    exec._stats.fallbackProfileCounts[countedProfile] += 1;
    const pipeFlags =
      activePipe && typeof activePipe === 'object' ? exec._getPipelineMetaFlags(activePipe) : 0;
    exec._recordExecutedDrawVisibility(args, activePipe, true, pipeFlags);
    exec._recordExecutedDrawCategory(args, activePipe, 0, resolved.effectiveProfile, pipeFlags);

    result.executed = true;
    return result;
  }

  const exportedApi = Object.freeze({
    FALLBACK_PROFILE,
    FALLBACK_PROFILE_ALIASES,
    TEXTURED_QUAD_VERTEX_STRIDE,
    FRAME1_CBV_MIN_BYTES,
    UNIFORM_OFFSET_ALIGNMENT,
    VERTEX_OFFSET_ALIGNMENT,
    I32_MIN,
    I32_MAX,
    DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
    INDIRECT_STATUS_INVALID,
    INDIRECT_STATUS_INVALID_RANGE,
    INDIRECT_STATUS_OK,
    FALLBACK_VERTEX_LAYOUT_24B,
    FRAME1_SPLASH_VERTEX_LAYOUT_24B,
    BUFFER_USAGE,
    TEXTURE_USAGE,
    buildCoercedViewDescriptor,
    normalizeProfileName,
    toNonNegativeInt,
    normalizeSignedBaseVertex,
    fnv1a64Hex,
    extractEntryPoint,
    isTruthyResourceItem,
    hasAnyTruthyValue,
    inspectSingleBindGroupMeta,
    inspectBindGroupMeta,
    collectionHasStride,
    hasVertexStride,
    isRectListTopology,
    isRectListDrawState,
    expandRectListVertices24B,
    selectFallbackShaderProfile,
    resolveIndirectDrawModule,
    unwrapRouterResultInto,
    unwrapRouterResult,
    inferEffectiveProfileFromWgsl,
    isValidGpuBuffer,
    validateIndirectBufferStatus,
    isValidIndirectBuffer,
    validateComputeIndirectBufferStatus,
    isValidCbvBinding,
    isValidVertexBufferParts,
    isValidVertexBufferBinding,
    isValidTextureOrView,
    resolveTextureView,
    isValidSampler,
    unwrapSampler,
    getResourceGeneration,
    buildTextureViewDescriptorKey,
    hasAlphaBlendDescriptor,
    initMeshIndirectScratch,
    resetMeshIndirectScratch,
    supportsIndirectFirstInstance,
    getIndirectClampExecutor,
    executeComputeCore,
    executeCompute,
    clampIndirectArgs,
    executeClampedDrawIndirect,
    executeClampedDrawIndexedIndirect,
    executeClampedDispatchIndirect,
    executeMeshComputeDraw,
    executeMultiPassInstancedDraw,
    executeDrawIndirectCore,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6DrawMeshIndirect = exportedApi;
  } else if (root) {
    root.PlayGta6DrawMeshIndirect = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
