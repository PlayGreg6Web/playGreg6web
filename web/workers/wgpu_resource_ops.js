'use strict';

// Buffer, texture, sampler, shader-module, pipeline, bind-group, texture-view caching,
// copy-texture (opcode 62), clear-texture (opcode 63), GFX10 compute detiling, render-target
// pool & transient memory trim, deferred GPU resource destruction, and GPU memory accounting
// extracted from web/workers/wgpu_worker.js (Wave-13 Track 3 / Issue #2336).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuResourceOps) and Node.js CommonJS (module.exports).

(function (root) {
  const OPCODES = Object.freeze({
    CREATE_BUFFER: 3,
    WRITE_BUFFER: 4,
    CREATE_SHADER_MODULE: 5,
    CREATE_RENDER_PIPELINE: 8,
    DESTROY_RESOURCE: 11,
    CREATE_TEXTURE: 12,
    WRITE_TEXTURE: 13,
    CREATE_SAMPLER: 14,
    CREATE_BIND_GROUP: 15,
    CREATE_COMPUTE_PIPELINE: 19,
    CREATE_BIND_GROUP_LAYOUT: 22,
    CREATE_PIPELINE_LAYOUT: 23,
    CREATE_RENDER_PIPELINE2: 24,
    CREATE_COMPUTE_PIPELINE2: 25,
    CREATE_BIND_GROUP2: 32,
    CREATE_SAMPLER2: 34,
    CREATE_TEXTURE2: 35,
  });

  const SHADER_STAGE = Object.freeze({
    VERTEX: 0,
    FRAGMENT: 1,
    COMPUTE: 2,
  });

  const PRIMITIVE_TOPOLOGY = Object.freeze({
    TRIANGLE_LIST: 0,
    TRIANGLE_STRIP: 1,
    LINE_LIST: 2,
    LINE_STRIP: 3,
    POINT_LIST: 4,
  });

  const TOPOLOGY_NAMES = Object.freeze([
    'triangle-list',
    'triangle-strip',
    'line-list',
    'line-strip',
    'point-list',
  ]);

  const BUFFER_USAGE = Object.freeze({
    MAP_READ: 0x0001,
    MAP_WRITE: 0x0002,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    INDEX: 0x0010,
    VERTEX: 0x0020,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
    INDIRECT: 0x0100,
    QUERY_RESOLVE: 0x0200,
  });

  const PROMOTABLE_SHADER_GEOMETRY_BUFFER_USAGE =
    BUFFER_USAGE.VERTEX |
    BUFFER_USAGE.INDEX |
    BUFFER_USAGE.UNIFORM |
    BUFFER_USAGE.STORAGE |
    BUFFER_USAGE.INDIRECT;
  const PROMOTED_SHADER_BUFFER_USAGE =
    BUFFER_USAGE.STORAGE | BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_SRC;

  const TEXTURE_USAGE = Object.freeze({
    COPY_SRC: 0x0001,
    COPY_DST: 0x0002,
    TEXTURE_BINDING: 0x0004,
    STORAGE_BINDING: 0x0008,
    RENDER_ATTACHMENT: 0x0010,
  });

  const TEXTURE_FORMAT = Object.freeze({
    RGBA8_UNORM: 0,
    BGRA8_UNORM: 1,
    RGBA16_FLOAT: 2,
    DEPTH24_PLUS: 3,
    DEPTH32_FLOAT: 4,
    BC7_RGBA_UNORM: 5,
  });

  const TEXTURE_FORMAT_NAMES = Object.freeze([
    'rgba8unorm',
    'bgra8unorm',
    'rgba16float',
    'depth24plus',
    'depth32float',
    'bc7-rgba-unorm',
  ]);

  // ABI v2 CreateTexture2 WebGPU texture format codes (docs/gpu_commands.md).
  const TEXTURE_FORMAT_NAMES_V2 = Object.freeze([
    'undefined', 'r8unorm', 'r8snorm', 'r8uint', 'r8sint', 'r16unorm', 'r16snorm', 'r16uint',
    'r16sint', 'r16float', 'rg8unorm', 'rg8snorm', 'rg8uint', 'rg8sint', 'r32uint', 'r32sint',
    'r32float', 'rg16unorm', 'rg16snorm', 'rg16uint', 'rg16sint', 'rg16float', 'rgba8unorm',
    'rgba8unorm-srgb', 'rgba8snorm', 'rgba8uint', 'rgba8sint', 'bgra8unorm', 'bgra8unorm-srgb',
    'rgb9e5ufloat', 'rgb10a2uint', 'rgb10a2unorm', 'rg11b10ufloat', 'rg32uint', 'rg32sint',
    'rg32float', 'rgba16unorm', 'rgba16snorm', 'rgba16uint', 'rgba16sint', 'rgba16float',
    'rgba32uint', 'rgba32sint', 'rgba32float', 'stencil8', 'depth16unorm', 'depth24plus',
    'depth24plus-stencil8', 'depth32float', 'depth32float-stencil8', 'bc1-rgba-unorm',
    'bc1-rgba-unorm-srgb', 'bc2-rgba-unorm', 'bc2-rgba-unorm-srgb', 'bc3-rgba-unorm',
    'bc3-rgba-unorm-srgb', 'bc4-r-unorm', 'bc4-r-snorm', 'bc5-rg-unorm', 'bc5-rg-snorm',
    'bc6h-rgb-ufloat', 'bc6h-rgb-float', 'bc7-rgba-unorm', 'bc7-rgba-unorm-srgb',
  ]);

  const TEXTURE_DIMENSION = Object.freeze({
    DIM_1D: 0,
    DIM_2D: 1,
    DIM_3D: 2,
  });

  const TEXTURE_DIMENSION_NAMES = Object.freeze(['1d', '2d', '3d']);

  const ADDRESS_MODE = Object.freeze({
    CLAMP_TO_EDGE: 0,
    REPEAT: 1,
    MIRROR_REPEAT: 2,
  });

  const ADDRESS_MODE_NAMES = Object.freeze(['clamp-to-edge', 'repeat', 'mirror-repeat']);

  const FILTER_MODE = Object.freeze({
    NEAREST: 0,
    LINEAR: 1,
  });

  const FILTER_MODE_NAMES = Object.freeze(['nearest', 'linear']);

  const BIND_RESOURCE_TYPE = Object.freeze({
    BUFFER: 0,
    TEXTURE_VIEW: 1,
    SAMPLER: 2,
  });

  const TEXTURE_SRGB_TO_LINEAR = Object.freeze({
    'rgba8unorm-srgb': 'rgba8unorm',
    'bgra8unorm-srgb': 'bgra8unorm',
    'bc1-rgba-unorm-srgb': 'bc1-rgba-unorm',
    'bc2-rgba-unorm-srgb': 'bc2-rgba-unorm',
    'bc3-rgba-unorm-srgb': 'bc3-rgba-unorm',
    'bc7-rgba-unorm-srgb': 'bc7-rgba-unorm',
  });

  const MAX_CACHED_VIEWS_PER_TEXTURE = 32;
  const MAX_CACHED_BIND_GROUPS = 512;
  const MAX_CACHED_BUILTIN_SHADER_MODULES = 64;

  // Pre-allocated frozen view descriptors for zero-alloc CreateBindGroup / createTrackedTexture lookups.
  const FROZEN_ASPECT_VIEW_DESC_DEPTH = Object.freeze({ aspect: 'depth-only' });
  const FROZEN_ASPECT_VIEW_DESC_STENCIL = Object.freeze({ aspect: 'stencil-only' });
  const FROZEN_VIEW_DIM_DESCS = Object.freeze({
    '2d': Object.freeze({ dimension: '2d' }),
    '2d-array': Object.freeze({ dimension: '2d-array' }),
    cube: Object.freeze({ dimension: 'cube' }),
    'cube-array': Object.freeze({ dimension: 'cube-array' }),
    '3d': Object.freeze({ dimension: '3d' }),
  });
  const FROZEN_STORAGE_VIEW_DESCS = Object.freeze({
    '2d': Object.freeze({
      dimension: '2d',
      baseMipLevel: 0,
      mipLevelCount: 1,
      usage: TEXTURE_USAGE.STORAGE_BINDING,
      baseArrayLayer: 0,
      arrayLayerCount: 1,
    }),
    '2d-array': Object.freeze({
      dimension: '2d-array',
      baseMipLevel: 0,
      mipLevelCount: 1,
      usage: TEXTURE_USAGE.STORAGE_BINDING,
    }),
    '3d': Object.freeze({
      dimension: '3d',
      baseMipLevel: 0,
      mipLevelCount: 1,
      usage: TEXTURE_USAGE.STORAGE_BINDING,
    }),
  });

  function computeMipDim(v, m) {
    return m >= 32 ? 1 : Math.max(1, v >>> m);
  }

  function roundUpToBlock(v, b) {
    return b <= 1 ? v : Math.ceil(v / b) * b;
  }
  const DEFAULT_MAX_DEFERRED_GPU_DESTROYS = 2048;
  const DEFAULT_MAX_DEFERRED_GPU_DESTROY_BYTES = 256 * 1024 * 1024;
  const ASYNC_DEFERRED_DESTROY_FLUSH_BYTES = 128 * 1024 * 1024; // 128 MiB -> proactive async queue.onSubmittedWorkDone() flush
  const HIGH_LIVE_VRAM_PRESSURE_BYTES = 1024 * 1024 * 1024; // 1 GiB live VRAM -> tighter 64 MiB deferred-destroy cap
  const HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES = 64 * 1024 * 1024;
  const STALL_VRAM_PRESSURE_BYTES = Math.floor(1.25 * 1024 * 1024 * 1024); // 1.25 GiB live+deferred VRAM -> stall-time fence reclaim
  const STALL_TEXTURE_CHURN_INTERVAL = 64; // Proactively fence-drain deferred destroys every N texture create/destroy ops even without Present
  const DEFAULT_OVERSIZED_RT_RECLAIM_IDLE_FRAMES = 2;
  const DEFAULT_OVERSIZED_RT_RECLAIM_INTERVAL_FRAMES = 2;
  const DEFAULT_MAX_WGSL_COMPILE_BYTES = 4 * 1024 * 1024;
  const DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES = 4 * 1024 * 1024;
  const DEFAULT_MAX_CONCURRENT_SHADER_COMPILES = 1;
  const DEFAULT_SHADER_COMPILE_SLICE_BUDGET_MS = 8;
  const DEFAULT_SHADER_COMPILE_INFO_TIMEOUT_MS = 15000;
  const DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS = 16;
  const DEFAULT_STALLED_PIPELINE_CAPACITY_YIELD_MS = 32;
  const DEFAULT_MAX_PENDING_RANGED_PIPELINES = 2048;
  const DEFAULT_HEAVY_SHADER_YIELD_BYTES = 64 * 1024;
  const DEFAULT_HEAVY_SHADER_YIELD_MS = 4;
  const DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS = 8;
  const DEFAULT_STALLED_SHADER_YIELD_MS = 16;
  const DEFAULT_MEGA_SHADER_COMPILE_BYTES = 256 * 1024;
  const DEFAULT_MEGA_SHADER_COOLDOWN_MS = 300;
  const DEFAULT_READBACK_DEFER_MAX_MS = 250;
  const DEFAULT_MEGA_PIPELINE_DEFER_MAX_MS = 2000;
  const DEFAULT_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS = 4;
  const DEFAULT_BROWSER_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS = 2;
  const MAX_SYNC_RANGED_SHADERS_PER_SLICE = 2;

  function isNodeNonBrowserRuntimeLocal() {
    return (
      typeof process !== 'undefined' &&
      Boolean(process.versions && process.versions.node) &&
      typeof window === 'undefined'
    );
  }
  const MAX_OVERSIZED_SHADER_HASHES = 8192;

  const DEFAULT_CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS = new Set([
    'stencil8',
    'depth16unorm',
    'depth24plus',
    'depth24plus-stencil8',
    'depth32float',
    'depth32float-stencil8',
  ]);

  const DEFAULT_TEXTURE_FORMAT_BPP = Object.freeze({
    r8unorm: 1, r8snorm: 1, r8uint: 1, r8sint: 1, stencil8: 1,
    r16unorm: 2, r16snorm: 2, r16uint: 2, r16sint: 2, r16float: 2,
    rg8unorm: 2, rg8snorm: 2, rg8uint: 2, rg8sint: 2, depth16unorm: 2,
    r32uint: 4, r32sint: 4, r32float: 4,
    rg16unorm: 4, rg16snorm: 4, rg16uint: 4, rg16sint: 4, rg16float: 4,
    rgba8unorm: 4, 'rgba8unorm-srgb': 4, rgba8snorm: 4, rgba8uint: 4, rgba8sint: 4,
    bgra8unorm: 4, 'bgra8unorm-srgb': 4, rgb9e5ufloat: 4, rgb10a2uint: 4, rgb10a2unorm: 4,
    rg11b10ufloat: 4, depth24plus: 4, 'depth24plus-stencil8': 4, depth32float: 4,
    rg32uint: 8, rg32sint: 8, rg32float: 8,
    rgba16unorm: 8, rgba16snorm: 8, rgba16uint: 8, rgba16sint: 8, rgba16float: 8,
    'depth32float-stencil8': 8,
    rgba32uint: 16, rgba32sint: 16, rgba32float: 16,
  });

  const DEFAULT_TEXTURE_BLOCK_FORMAT_BYTES = Object.freeze({
    'bc1-rgba-unorm': 8, 'bc1-rgba-unorm-srgb': 8,
    'bc2-rgba-unorm': 16, 'bc2-rgba-unorm-srgb': 16,
    'bc3-rgba-unorm': 16, 'bc3-rgba-unorm-srgb': 16,
    'bc4-r-unorm': 8, 'bc4-r-snorm': 8,
    'bc5-rg-unorm': 16, 'bc5-rg-snorm': 16,
    'bc6h-rgb-ufloat': 16, 'bc6h-rgb-float': 16,
    'bc7-rgba-unorm': 16, 'bc7-rgba-unorm-srgb': 16,
  });

  const DEFAULT_FALLBACK_PROFILE = Object.freeze({
    DEFAULT: 'default',
    FULLSCREEN_TRIANGLE_CBV: 'fullscreen_triangle_cbv',
    TEXTURED_QUAD_24B: 'textured_quad_24b',
    SPLASH_RECT_24B: 'splash_rect_24b',
  });

  const DEFAULT_TEXTURED_QUAD_24B_STRIDE = 24;
  const DEFAULT_FALLBACK_VERTEX_LAYOUT_24B = Object.freeze({
    arrayStride: 24,
    stepMode: 'vertex',
    attributes: Object.freeze([
      Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x4' }),
      Object.freeze({ shaderLocation: 1, offset: 16, format: 'float32x2' }),
    ]),
  });
  const DEFAULT_FALLBACK_VERTEX_LAYOUT_SPLASH_RECT_24B = Object.freeze({
    arrayStride: 24,
    stepMode: 'vertex',
    attributes: Object.freeze([
      Object.freeze({ shaderLocation: 0, offset: 0, format: 'float32x3' }),
      Object.freeze({ shaderLocation: 1, offset: 12, format: 'unorm8x4' }),
      Object.freeze({ shaderLocation: 2, offset: 16, format: 'float32x2' }),
    ]),
  });

  const DEFAULT_DRAIN_OPTS_IMMEDIATE = Object.freeze({ immediate: true });
  const DEFAULT_DRAIN_OPTS_DEFERRED = Object.freeze({ immediate: false });

  function toNonNegativeInt(value, fallback = 0) {
    if (value === undefined || value === null || value === '') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return fallback;
    }
    return Math.floor(n);
  }

  function deviceSupportsComputeDetile(device) {
    if (!device || typeof device !== 'object') {
      return false;
    }
    return (
      typeof device.createShaderModule === 'function' &&
      typeof device.createBindGroupLayout === 'function' &&
      typeof device.createPipelineLayout === 'function' &&
      typeof device.createComputePipeline === 'function' &&
      typeof device.createBuffer === 'function' &&
      typeof device.createBindGroup === 'function' &&
      device.queue !== null &&
      device.queue !== undefined &&
      typeof device.queue.writeBuffer === 'function'
    );
  }

  function toUint8ArrayView(buf) {
    if (buf instanceof Uint8Array) {
      return buf;
    }
    if (ArrayBuffer.isView(buf)) {
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    if (
      buf instanceof ArrayBuffer ||
      (typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer)
    ) {
      return new Uint8Array(buf);
    }
    return null;
  }

  function defaultEstimateTextureBytes(
    width,
    height,
    depthOrArrayLayers,
    mipLevelCount,
    format,
    dimension,
    sampleCount = 1
  ) {
    const baseW = Math.max(1, Math.floor(Number(width) || 1));
    const baseH = Math.max(1, Math.floor(Number(height) || 1));
    const baseD = Math.max(1, Math.floor(Number(depthOrArrayLayers) || 1));
    const mips = Math.max(1, Math.min(32, Math.floor(Number(mipLevelCount) || 1)));
    const samples = Math.max(1, Math.floor(Number(sampleCount) || 1));
    const fmt = typeof format === 'string' ? format.trim().toLowerCase() : 'rgba8unorm';
    const is3D = dimension === '3d';
    const blockBytes = DEFAULT_TEXTURE_BLOCK_FORMAT_BYTES[fmt] || 0;
    const bpp = blockBytes > 0 ? 0 : DEFAULT_TEXTURE_FORMAT_BPP[fmt] || 4;
    let total = 0;
    for (let m = 0; m < mips; m += 1) {
      const mw = Math.max(1, baseW >>> m);
      const mh = Math.max(1, baseH >>> m);
      const md = is3D ? Math.max(1, baseD >>> m) : baseD;
      if (blockBytes > 0) {
        total += Math.ceil(mw / 4) * Math.ceil(mh / 4) * blockBytes * md;
      } else {
        total += mw * mh * md * bpp * samples;
      }
    }
    return total;
  }

  function defaultSanitizeGpuErrorDetail(err) {
    const raw =
      err && typeof err === 'object' && typeof err.message === 'string'
        ? err.message
        : String(err || 'unknown error');
    return raw.slice(0, 256);
  }

  function defaultStageCodeToName(stage) {
    if (stage === SHADER_STAGE.VERTEX) return 'vertex';
    if (stage === SHADER_STAGE.FRAGMENT) return 'fragment';
    if (stage === SHADER_STAGE.COMPUTE) return 'compute';
    return null;
  }

  function defaultFnv1a64Hex(input) {
    const str = String(input || '');
    let hash = 0xcbf29ce484222325n;
    const prime = 0x00000100000001b3n;
    const mask = 0xffffffffffffffffn;
    for (let i = 0; i < str.length; i += 1) {
      hash ^= BigInt(str.charCodeAt(i) & 0xff);
      hash = (hash * prime) & mask;
    }
    return `0x${hash.toString(16).padStart(16, '0')}`;
  }

  function defaultWgslDeclaresGroup0(code) {
    return typeof code === 'string' && code.length > 0 && /@group\(\s*0\s*\)/.test(code);
  }

  function defaultExtractWgslEntryPoint(code, stage) {
    if (typeof code === 'string') {
      const stageName = defaultStageCodeToName(stage);
      const re = stageName
        ? new RegExp(`@${stageName}\\b[\\s\\S]*?fn\\s+([A-Za-z_][A-Za-z0-9_]*)`)
        : /fn\s+([A-Za-z_][A-Za-z0-9_]*)/;
      const m = code.match(re);
      if (m && m[1]) return m[1];
    }
    return stage === SHADER_STAGE.FRAGMENT
      ? 'fs_main'
      : stage === SHADER_STAGE.COMPUTE
        ? 'cs_main'
        : 'vs_main';
  }

  /**
   * Normalize guest CreateBuffer usage flags to match Native Dawn parity
   * (`native_executor.cpp:4349-4353` & `layout_model.h:472`).
   *
   * D3D12 root CBVs can address any buffer (including `STORAGE | COPY_DST = 0x88`)
   * and aliasing read-only storage bindings can require copies, so any buffer with
   * `STORAGE (0x80)` and neither `MAP_READ (0x01)` nor `MAP_WRITE (0x02)` also
   * receives `UNIFORM (0x40)` and `COPY_SRC (0x04)`.
   */
  function normalizeGuestBufferUsage(usage) {
    const raw = (Number(usage) || 0) >>> 0;
    const hasStorage = (raw & BUFFER_USAGE.STORAGE) !== 0;
    const hasMapAccess = (raw & (BUFFER_USAGE.MAP_READ | BUFFER_USAGE.MAP_WRITE)) !== 0;
    if (hasStorage && !hasMapAccess) {
      return (raw | BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_SRC) >>> 0;
    }
    return raw;
  }

  /**
   * Decode a v1 CreateBuffer packet payload (16 bytes).
   */
  function decodeCreateBufferPayload(view, payloadOffset) {
    const id = view.getUint32(payloadOffset, true);
    const usage = view.getUint32(payloadOffset + 4, true);
    const byteSize = Number(view.getBigUint64(payloadOffset + 8, true));
    const safeBytes = Number.isFinite(byteSize) && byteSize > 0 ? Math.trunc(byteSize) : 0;
    return { id, usage, byteSize, safeBytes };
  }

  /**
   * Decode a v1 CreateTexture packet payload (32 bytes) into a WebGPU texture descriptor.
   */
  function decodeCreateTexturePayload(view, payloadOffset) {
    const id = view.getUint32(payloadOffset, true);
    const width = view.getUint32(payloadOffset + 4, true);
    const height = view.getUint32(payloadOffset + 8, true);
    const depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 12, true));
    const mipLevelCount = Math.max(1, view.getUint32(payloadOffset + 16, true));
    const formatCode = view.getUint32(payloadOffset + 20, true);
    const usage = view.getUint32(payloadOffset + 24, true);
    const dimensionCode = view.getUint32(payloadOffset + 28, true);
    const format = TEXTURE_FORMAT_NAMES[formatCode] || 'rgba8unorm';
    const dimension = TEXTURE_DIMENSION_NAMES[dimensionCode] || '2d';
    return {
      id,
      was1D: dimension === '1d',
      descriptor: {
        size: { width, height, depthOrArrayLayers },
        mipLevelCount,
        format,
        usage,
        dimension,
      },
    };
  }

  /**
   * Decode an ABI v2 CreateTexture2 packet payload (40 bytes) into a WebGPU texture descriptor.
   */
  function decodeCreateTexture2Payload(view, payloadOffset) {
    const id = view.getUint32(payloadOffset, true);
    const width = Math.max(1, view.getUint32(payloadOffset + 4, true));
    const height = Math.max(1, view.getUint32(payloadOffset + 8, true));
    const depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 12, true));
    const mipLevelCount = Math.max(1, view.getUint32(payloadOffset + 16, true));
    const sampleCount = Math.max(1, view.getUint32(payloadOffset + 20, true));
    const usage = view.getUint32(payloadOffset + 24, true);
    const dimensionCode = view.getUint8(payloadOffset + 28);
    const formatCode = view.getUint8(payloadOffset + 29);
    const viewFormatCount = Math.min(8, view.getUint8(payloadOffset + 30));
    const format = (formatCode > 0 && TEXTURE_FORMAT_NAMES_V2[formatCode]) || 'rgba8unorm';
    const dimension = TEXTURE_DIMENSION_NAMES[dimensionCode] || '2d';
    const descriptor = {
      size: { width, height, depthOrArrayLayers },
      mipLevelCount,
      sampleCount,
      format,
      usage,
      dimension,
    };
    if (viewFormatCount > 0) {
      const viewFormats = [];
      for (let i = 0; i < viewFormatCount; i += 1) {
        const code = view.getUint8(payloadOffset + 32 + i);
        const name = code > 0 ? TEXTURE_FORMAT_NAMES_V2[code] : undefined;
        if (name) {
          viewFormats.push(name);
        }
      }
      if (viewFormats.length > 0) {
        descriptor.viewFormats = viewFormats;
      }
    }
    return { id, was1D: dimension === '1d', descriptor };
  }

  /**
   * Decode a v1 CreateSampler packet payload (32 bytes).
   */
  function decodeCreateSamplerPayload(view, payloadOffset) {
    const id = view.getUint32(payloadOffset, true);
    const addressModeU = ADDRESS_MODE_NAMES[view.getUint32(payloadOffset + 4, true)] || 'clamp-to-edge';
    const addressModeV = ADDRESS_MODE_NAMES[view.getUint32(payloadOffset + 8, true)] || 'clamp-to-edge';
    const addressModeW = ADDRESS_MODE_NAMES[view.getUint32(payloadOffset + 12, true)] || 'clamp-to-edge';
    const magFilter = FILTER_MODE_NAMES[view.getUint32(payloadOffset + 16, true)] || 'nearest';
    const minFilter = FILTER_MODE_NAMES[view.getUint32(payloadOffset + 20, true)] || 'nearest';
    const mipmapFilter = FILTER_MODE_NAMES[view.getUint32(payloadOffset + 24, true)] || 'nearest';
    const maxAnisotropy = Math.max(1, view.getUint32(payloadOffset + 28, true));
    return {
      id,
      descriptor: {
        addressModeU,
        addressModeV,
        addressModeW,
        magFilter,
        minFilter,
        mipmapFilter,
        maxAnisotropy,
      },
    };
  }

  const COPY_TEXTURE_FLAG_TRANSCODE = 1;

  function resolveTextureCopyTranscodeApi(injectedApi = null) {
    if (injectedApi && typeof injectedApi.planTextureCopyTranscode === 'function') {
      return injectedApi;
    }
    if (
      root &&
      root.PlayGta6TextureCopyTranscode &&
      typeof root.PlayGta6TextureCopyTranscode.planTextureCopyTranscode === 'function'
    ) {
      return root.PlayGta6TextureCopyTranscode;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./texture_copy_transcode.js');
        if (
          root &&
          root.PlayGta6TextureCopyTranscode &&
          typeof root.PlayGta6TextureCopyTranscode.planTextureCopyTranscode === 'function'
        ) {
          return root.PlayGta6TextureCopyTranscode;
        }
      } catch (_) {
        // Optional sibling unavailable in isolated worker mock.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./texture_copy_transcode.js');
        if (mod && typeof mod.planTextureCopyTranscode === 'function') {
          return mod;
        }
      } catch (_) {
        // Optional sibling unavailable in Node context.
      }
    }
    return null;
  }

  /**
   * Decode a CopyTexture (opcode 62, 56 bytes) packet payload.
   */
  function decodeCopyTexturePayload(view, payloadOffset) {
    return {
      dstId: view.getUint32(payloadOffset, true),
      srcId: view.getUint32(payloadOffset + 4, true),
      dstMip: view.getUint32(payloadOffset + 8, true),
      srcMip: view.getUint32(payloadOffset + 12, true),
      dstX: view.getUint32(payloadOffset + 16, true),
      dstY: view.getUint32(payloadOffset + 20, true),
      dstZ: view.getUint32(payloadOffset + 24, true),
      srcX: view.getUint32(payloadOffset + 28, true),
      srcY: view.getUint32(payloadOffset + 32, true),
      srcZ: view.getUint32(payloadOffset + 36, true),
      width: view.getUint32(payloadOffset + 40, true),
      height: view.getUint32(payloadOffset + 44, true),
      depthOrArrayLayers: view.getUint32(payloadOffset + 48, true),
      reserved: view.getUint32(payloadOffset + 52, true),
    };
  }

  /**
   * Build the deterministic texture-view cache key for a view descriptor.
   */
  function buildTextureViewCacheKey(viewDescriptor, effFormat, effDimension) {
    if (!viewDescriptor || typeof viewDescriptor !== 'object') {
      return '__default__';
    }
    const fmt = effFormat !== undefined && effFormat !== null ? effFormat : (viewDescriptor.format ?? '');
    const dim = effDimension !== undefined && effDimension !== null ? effDimension : (viewDescriptor.dimension ?? '');
    const effAspect = viewDescriptor.aspect ?? '';
    const effBaseMip = viewDescriptor.baseMipLevel ?? '';
    const effMipCount = viewDescriptor.mipLevelCount ?? '';
    const effBaseLayer = viewDescriptor.baseArrayLayer ?? '';
    const effLayerCount = viewDescriptor.arrayLayerCount ?? '';
    const effUsage = viewDescriptor.usage ?? '';
    return `${fmt}|${dim}|${effAspect}|${effBaseMip}|${effMipCount}|${effBaseLayer}|${effLayerCount}|${effUsage}`;
  }

  const COMBINED_DEPTH_STENCIL_ASPECT_FORMATS = Object.freeze({
    'depth24plus-stencil8': Object.freeze({
      'depth-only': 'depth24plus',
      'stencil-only': 'stencil8',
    }),
    'depth32float-stencil8': Object.freeze({
      'depth-only': 'depth32float',
      'stencil-only': 'stencil8',
    }),
  });

  function isNeverStorageFormat(format) {
    if (typeof format !== 'string' || format.length === 0) {
      return false;
    }
    return (
      format.endsWith('-srgb') ||
      DEFAULT_CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS.has(format) ||
      (DEFAULT_TEXTURE_BLOCK_FORMAT_BYTES[format] || 0) > 0
    );
  }

  /**
   * Normalize a WebGPU texture descriptor (1D->2D promotion, COPY_SRC guarantee, 3D sampleCount
   * sanitization, non-storage format STORAGE_BINDING sanitization, and device-aware sRGB
   * viewFormats preservation on STORAGE_BINDING textures) without requiring a
   * WgpuCommandProcessor instance.
   */
  function normalizeTextureDescriptorStandalone(descriptor, opts = null) {
    const policy =
      _srgbStorageViewPolicyMod || (root && root.PlayGta6SrgbStorageViewPolicy) || null;
    if (policy && typeof policy.normalizeTextureDescriptorWithSrgbPolicy === 'function') {
      const mergedOpts =
        opts && typeof opts === 'object'
          ? { ...opts, isNeverStorageFormat }
          : { isNeverStorageFormat };
      return policy.normalizeTextureDescriptorWithSrgbPolicy(descriptor, mergedOpts);
    }
    return { descriptor, promoted1DTo2D: false };
  }

  function _bumpResourceEpochTracked(processor) {
    if (!processor || typeof processor !== 'object') {
      return 0;
    }
    const policy =
      _srgbStorageViewPolicyMod || (root && root.PlayGta6SrgbStorageViewPolicy) || null;
    if (policy && typeof policy.bumpResourceMutationEpochTracked === 'function') {
      return policy.bumpResourceMutationEpochTracked(processor);
    }
    if (processor._resourceMutationEpochTracked !== false) {
      processor._resourceMutationEpochTracked = true;
    }
    const next = ((processor._resourceMutationEpoch | 0) + 1) >>> 0;
    processor._resourceMutationEpoch = next;
    return next;
  }

  /**
   * Pure validation helper for CopyTexture (opcode 62) geometry, format compatibility,
   * block alignment, self-copy subresource overlap, and whole-only depth/stencil/MSAA rules.
   */
  function validateCopyTextureRegion(dstInfo, srcInfo, params) {
    if (params && typeof params.reserved === 'number' && ((params.reserved >>> 0) & COPY_TEXTURE_FLAG_TRANSCODE) !== 0) {
      const transcodeApi = resolveTextureCopyTranscodeApi();
      if (!transcodeApi) {
        return {
          status: 'invalid',
          error: 'CopyTexture: transcode helper unavailable',
        };
      }
      return transcodeApi.planTextureCopyTranscode(dstInfo, srcInfo, params);
    }
    if (!dstInfo || !srcInfo) {
      return {
        status: 'missing',
        error: `CopyTexture: unknown texture ${!dstInfo ? params.dstId : params.srcId}`,
      };
    }
    if (
      (srcInfo.texture && srcInfo.texture.destroyed === true) ||
      (dstInfo.texture && dstInfo.texture.destroyed === true)
    ) {
      return {
        status: 'missing',
        error: `CopyTexture: destroyed texture ${srcInfo.texture && srcInfo.texture.destroyed === true ? params.srcId : params.dstId}`,
      };
    }
    if (
      dstInfo.dimension !== srcInfo.dimension ||
      (dstInfo.dimension !== '2d' && dstInfo.dimension !== '3d') ||
      dstInfo.promoted1D ||
      srcInfo.promoted1D ||
      dstInfo.bc3dFallback ||
      srcInfo.bc3dFallback
    ) {
      return { status: 'invalid', error: 'CopyTexture: textures are not both 2D or both 3D' };
    }
    const dstBaseFmt = TEXTURE_SRGB_TO_LINEAR[dstInfo.format] || dstInfo.format;
    const srcBaseFmt = TEXTURE_SRGB_TO_LINEAR[srcInfo.format] || srcInfo.format;
    if (!dstBaseFmt || dstBaseFmt !== srcBaseFmt || dstInfo.sampleCount !== srcInfo.sampleCount) {
      return {
        status: 'invalid',
        error: 'CopyTexture: formats or sample counts are not copy-compatible',
      };
    }
    if (
      typeof srcInfo.usage === 'number' &&
      srcInfo.usage !== 0 &&
      (srcInfo.usage & TEXTURE_USAGE.COPY_SRC) === 0
    ) {
      return {
        status: 'invalid',
        error: `CopyTexture: source texture ${params.srcId} lacks COPY_SRC usage`,
      };
    }
    if (
      typeof dstInfo.usage === 'number' &&
      dstInfo.usage !== 0 &&
      (dstInfo.usage & TEXTURE_USAGE.COPY_DST) === 0
    ) {
      return {
        status: 'invalid',
        error: `CopyTexture: destination texture ${params.dstId} lacks COPY_DST usage`,
      };
    }
    if (params.srcMip >= srcInfo.mipLevelCount || params.dstMip >= dstInfo.mipLevelCount) {
      return { status: 'invalid', error: 'CopyTexture: mip level out of range' };
    }
    if (params.width === 0 || params.height === 0 || params.depthOrArrayLayers === 0) {
      return { status: 'noop' };
    }
    const isCompressed = (DEFAULT_TEXTURE_BLOCK_FORMAT_BYTES[dstInfo.format] || 0) > 0;
    const bw = isCompressed ? 4 : 1;
    const bh = isCompressed ? 4 : 1;
    const is3D = dstInfo.dimension === '3d';
    const sw = roundUpToBlock(computeMipDim(srcInfo.width, params.srcMip), bw);
    const sh = roundUpToBlock(computeMipDim(srcInfo.height, params.srcMip), bh);
    const dw = roundUpToBlock(computeMipDim(dstInfo.width, params.dstMip), bw);
    const dh = roundUpToBlock(computeMipDim(dstInfo.height, params.dstMip), bh);
    const sd = is3D ? computeMipDim(srcInfo.depthOrArrayLayers, params.srcMip) : srcInfo.depthOrArrayLayers;
    const dd = is3D ? computeMipDim(dstInfo.depthOrArrayLayers, params.dstMip) : dstInfo.depthOrArrayLayers;
    if (
      params.srcX + params.width > sw ||
      params.srcY + params.height > sh ||
      params.srcZ + params.depthOrArrayLayers > sd ||
      params.dstX + params.width > dw ||
      params.dstY + params.height > dh ||
      params.dstZ + params.depthOrArrayLayers > dd
    ) {
      return { status: 'invalid', error: 'CopyTexture: region out of range' };
    }
    if (
      (bw > 1 && (params.srcX % bw !== 0 || params.dstX % bw !== 0 || params.width % bw !== 0)) ||
      (bh > 1 && (params.srcY % bh !== 0 || params.dstY % bh !== 0 || params.height % bh !== 0))
    ) {
      return { status: 'invalid', error: 'CopyTexture: compressed region is not block aligned' };
    }
    const sameTexture =
      (srcInfo.texture !== undefined && srcInfo.texture !== null && srcInfo.texture === dstInfo.texture) ||
      (params.srcId !== undefined && params.dstId !== undefined && params.srcId === params.dstId);
    if (sameTexture && params.srcMip === params.dstMip) {
      const layersOverlap =
        is3D ||
        (params.srcZ < params.dstZ + params.depthOrArrayLayers &&
          params.dstZ < params.srcZ + params.depthOrArrayLayers);
      if (layersOverlap) {
        return {
          status: 'invalid',
          error: 'CopyTexture: overlapping same-texture subresource copy is forbidden by WebGPU',
        };
      }
    }
    const wholeOnly =
      DEFAULT_CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS.has(dstInfo.format) || dstInfo.sampleCount > 1;
    if (
      wholeOnly &&
      (params.width !== sw ||
        params.height !== sh ||
        params.depthOrArrayLayers !== sd ||
        sw !== dw ||
        sh !== dh ||
        sd !== dd ||
        params.srcX !== 0 ||
        params.srcY !== 0 ||
        params.srcZ !== 0 ||
        params.dstX !== 0 ||
        params.dstY !== 0 ||
        params.dstZ !== 0)
    ) {
      return {
        status: 'invalid',
        error: 'CopyTexture: depth/stencil or multisampled textures are copied whole',
      };
    }
    return { status: 'valid' };
  }

  class WgpuResourceOps {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._estimateTextureBytes =
        typeof opts.estimateTextureBytes === 'function'
          ? opts.estimateTextureBytes
          : defaultEstimateTextureBytes;
      this._sanitizeGpuErrorDetail =
        typeof opts.sanitizeGpuErrorDetail === 'function'
          ? opts.sanitizeGpuErrorDetail
          : defaultSanitizeGpuErrorDetail;
      this._applyRtBvhPreludeIfNeeded =
        typeof opts.applyRtBvhPreludeIfNeeded === 'function'
          ? opts.applyRtBvhPreludeIfNeeded
          : (code) => code;
      this._compactWgslForMetadata =
        typeof opts.compactWgslForMetadata === 'function'
          ? opts.compactWgslForMetadata
          : (code) => code;
      this._fnv1a64Hex =
        typeof opts.fnv1a64Hex === 'function' ? opts.fnv1a64Hex : defaultFnv1a64Hex;
      this._extractWgslEntryPoint =
        typeof opts.extractWgslEntryPoint === 'function'
          ? opts.extractWgslEntryPoint
          : defaultExtractWgslEntryPoint;
      this._stageCodeToName =
        typeof opts.stageCodeToName === 'function' ? opts.stageCodeToName : defaultStageCodeToName;
      this._normalizeFallbackProfileName =
        typeof opts.normalizeFallbackProfileName === 'function'
          ? opts.normalizeFallbackProfileName
          : (p) => (typeof p === 'string' && p.length > 0 ? p : DEFAULT_FALLBACK_PROFILE.DEFAULT);
      this._selectFallbackShaderProfile =
        typeof opts.selectFallbackShaderProfile === 'function'
          ? opts.selectFallbackShaderProfile
          : () => DEFAULT_FALLBACK_PROFILE.DEFAULT;
      this._callFallbackRouterResolve =
        typeof opts.callFallbackRouterResolve === 'function'
          ? opts.callFallbackRouterResolve
          : (router, hash, stageName, hintProfile, resolveOpts) =>
              router && typeof router.resolve === 'function'
                ? router.resolve(hash, stageName, hintProfile, resolveOpts)
                : null;
      this._wgslDeclaresGroup0 =
        typeof opts.wgslDeclaresGroup0 === 'function'
          ? opts.wgslDeclaresGroup0
          : defaultWgslDeclaresGroup0;
      this._resolveSubsystemCtor =
        typeof opts.resolveSubsystemCtor === 'function'
          ? opts.resolveSubsystemCtor
          : (injected) => (typeof injected === 'function' ? injected : null);
      this._resolveGpuDetilerApi =
        typeof opts.resolveGpuDetilerApi === 'function' ? opts.resolveGpuDetilerApi : () => null;
      this._textureCopyTranscodeApi =
        opts.textureCopyTranscodeApi &&
        typeof opts.textureCopyTranscodeApi.planTextureCopyTranscode === 'function'
          ? opts.textureCopyTranscodeApi
          : null;
      this._normalizeShaderHashBigInt =
        typeof opts.normalizeShaderHashBigInt === 'function'
          ? opts.normalizeShaderHashBigInt
          : () => null;
      this._formatShaderHashHex =
        typeof opts.formatShaderHashHex === 'function'
          ? opts.formatShaderHashHex
          : (v) => `0x${BigInt(v).toString(16).padStart(16, '0')}`;
      this._parseHashOnlyShaderPayload =
        typeof opts.parseHashOnlyShaderPayload === 'function'
          ? opts.parseHashOnlyShaderPayload
          : () => null;
      this._unwrapPackLookupResult =
        typeof opts.unwrapPackLookupResult === 'function'
          ? opts.unwrapPackLookupResult
          : (raw) => (typeof raw === 'string' ? { wgsl: raw } : raw);
      this._lookupFromPackCache =
        typeof opts.lookupFromPackCache === 'function' ? opts.lookupFromPackCache : () => null;
      this._resolvePackCacheHasKey =
        typeof opts.resolvePackCacheHasKey === 'function'
          ? opts.resolvePackCacheHasKey
          : () => ({ matched: false, key: null });

      this._clearTextureDepthStencilFormats =
        opts.CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS || DEFAULT_CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS;
      this._textureFormatBpp = opts.TEXTURE_FORMAT_BPP || DEFAULT_TEXTURE_FORMAT_BPP;
      this._textureBlockFormatBytes =
        opts.TEXTURE_BLOCK_FORMAT_BYTES || DEFAULT_TEXTURE_BLOCK_FORMAT_BYTES;
      this._fallbackProfile = opts.FALLBACK_PROFILE || DEFAULT_FALLBACK_PROFILE;
      this._texturedQuad24bStride =
        typeof opts.TEXTURED_QUAD_24B_STRIDE === 'number'
          ? opts.TEXTURED_QUAD_24B_STRIDE
          : DEFAULT_TEXTURED_QUAD_24B_STRIDE;
      this._fallbackVertexLayout24b =
        opts.FALLBACK_VERTEX_LAYOUT_24B || DEFAULT_FALLBACK_VERTEX_LAYOUT_24B;
      this._fallbackVertexLayoutSplashRect24b =
        opts.FALLBACK_VERTEX_LAYOUT_SPLASH_RECT_24B || DEFAULT_FALLBACK_VERTEX_LAYOUT_SPLASH_RECT_24B;
      this._compactWgslThresholdChars =
        typeof opts.COMPACT_WGSL_THRESHOLD_CHARS === 'number'
          ? opts.COMPACT_WGSL_THRESHOLD_CHARS
          : 2048;
      this._drainDeferredOptsImmediate =
        opts.DRAIN_DEFERRED_OPTS_IMMEDIATE || DEFAULT_DRAIN_OPTS_IMMEDIATE;
      this._drainDeferredOptsDeferred =
        opts.DRAIN_DEFERRED_OPTS_DEFERRED || DEFAULT_DRAIN_OPTS_DEFERRED;

      // #2392: Bounded chunked upload fallback scratch and O(1) bind-group meta reverse index
      // so destroyed buffers/textures immediately release strong JS references.
      this._defaultMaxDirectWriteChunkBytes = 4 * 1024 * 1024;
      this._defaultMaxDirectWriteTextureChunkBytes = 2 * 1024 * 1024;
      this._fallbackWriteScratch = null; this._cachedWriteSrcBuf = null; this._cachedWriteSrcBytes = null;
      this._sharedWriteBufferQueue = null;
      this._sharedWriteBufferSupported = null;
      this._directSharedWriteBufferCalls = 0;
      this._sharedWriteBufferFallbackCount = 0;
      this._pendingEncoderTextureWrites = typeof WeakMap === 'function' ? new WeakMap() : null;
      this._pendingEncoderCopyOrClearTextures = typeof WeakMap === 'function' ? new WeakMap() : null;
      this._queuedCopyTextures = new Set();
      this._bindGroupMetaRefs = typeof WeakMap === 'function' ? new WeakMap() : null;
      this._bindGroupMetaOwnedDeps = typeof WeakMap === 'function' ? new WeakMap() : null;
      this._destroyed = false;
      if (
        opts.processor &&
        typeof opts.processor === 'object' &&
        _srgbStorageViewPolicyMod &&
        typeof _srgbStorageViewPolicyMod.initResourceMutationEpochTracking === 'function'
      ) {
        _srgbStorageViewPolicyMod.initResourceMutationEpochTracking(opts.processor);
      }
      const kindMod = _resourceKindIndexMod || resolveKindIndexMod();
      if (kindMod && typeof kindMod.wrapWgpuResourceOpsCreateMethods === 'function') {
        kindMod.wrapWgpuResourceOpsCreateMethods(WgpuResourceOps.prototype);
      }
    }

    get isDestroyed() {
      return this._destroyed;
    }

    /**
     * Record a pending GPU detile / staged texture write on `encoder` so subsequent direct
     * `queue.writeTexture` or dependent `CopyTexture` calls to the same texture flush `encoder`
     * first (#2543 / #2553 / #2556).
     */
    recordPendingEncoderTextureWrite(processor, encoder, texture) {
      if (!encoder || !texture) {
        return;
      }
      const helper = processor && processor._stagingHelper;
      if (helper && typeof helper.recordPendingEncoderTextureWrite === 'function') {
        helper.recordPendingEncoderTextureWrite(encoder, texture);
        return;
      }
      if (!this._pendingEncoderTextureWrites) {
        return;
      }
      let set = this._pendingEncoderTextureWrites.get(encoder);
      if (!set) {
        set = typeof WeakSet === 'function' ? new WeakSet() : new Set();
        this._pendingEncoderTextureWrites.set(encoder, set);
      }
      set.add(texture);
    }

    /**
     * Record a batched CopyTexture / ClearTexture reference on `encoder` so a subsequent direct
     * `queue.writeTexture` touching `texture` flushes `encoder` first without forcing flushes
     * between chained batched copies on the same encoder.
     */
    recordPendingEncoderCopyOrClearTexture(processor, encoder, texture) {
      if (!encoder || !texture) {
        return;
      }
      const helper = processor && processor._stagingHelper;
      if (helper && typeof helper.recordPendingEncoderCopyOrClearTexture === 'function') {
        helper.recordPendingEncoderCopyOrClearTexture(encoder, texture);
        return;
      }
      if (!this._pendingEncoderCopyOrClearTextures) {
        return;
      }
      let set = this._pendingEncoderCopyOrClearTextures.get(encoder);
      if (!set) {
        set = typeof WeakSet === 'function' ? new WeakSet() : new Set();
        this._pendingEncoderCopyOrClearTextures.set(encoder, set);
      }
      set.add(texture);
    }

    /**
     * Check whether `encoder` has a pending GPU detile, staged upload, or batched copy/clear
     * referencing `texture` (used before direct `queue.writeTexture` so it cannot overtake `encoder`).
     */
    hasPendingEncoderTextureWrite(processor, encoder, texture) {
      if (!encoder || !texture) {
        return false;
      }
      const helper = processor && processor._stagingHelper;
      if (helper && typeof helper.hasPendingEncoderTextureWrite === 'function') {
        if (helper.hasPendingEncoderTextureWrite(encoder, texture)) {
          return true;
        }
      }
      if (this._pendingEncoderTextureWrites) {
        const set = this._pendingEncoderTextureWrites.get(encoder);
        if (set && set.has(texture)) {
          return true;
        }
      }
      if (this._pendingEncoderCopyOrClearTextures) {
        const copySet = this._pendingEncoderCopyOrClearTextures.get(encoder);
        if (copySet && copySet.has(texture)) {
          return true;
        }
      }
      return false;
    }

    /**
     * Check whether `encoder` specifically has a pending staged upload or GPU detile targeting
     * `texture` (used by selective flush in `copyTextureFromView` / `clearTextureById`).
     */
    hasPendingEncoderUploadOrDetile(processor, encoder, texture) {
      if (!encoder || !texture) {
        return false;
      }
      const helper = processor && processor._stagingHelper;
      if (helper && typeof helper.hasPendingEncoderUploadOrDetile === 'function') {
        if (helper.hasPendingEncoderUploadOrDetile(encoder, texture)) {
          return true;
        }
      } else if (helper && typeof helper.hasPendingEncoderTextureWrite === 'function') {
        if (helper.hasPendingEncoderTextureWrite(encoder, texture)) {
          return true;
        }
      }
      if (this._pendingEncoderTextureWrites) {
        const set = this._pendingEncoderTextureWrites.get(encoder);
        if (set && set.has(texture)) {
          return true;
        }
      }
      const tpExt =
        processor && typeof processor._getTexturePacketsExtension === 'function'
          ? processor._getTexturePacketsExtension()
          : null;
      if (tpExt && tpExt._pendingStagedTextures && tpExt._pendingStagedTextures.has(texture)) {
        return true;
      }
      return false;
    }

    /**
     * Clear tracked pending texture writes for a flushed/consumed `encoder`.
     */
    clearPendingEncoderTextureWrites(processor, encoder) {
      const helper = processor && processor._stagingHelper;
      if (helper && typeof helper.clearPendingEncoderTextureWrites === 'function') {
        helper.clearPendingEncoderTextureWrites(encoder);
      }
      if (encoder && this._pendingEncoderTextureWrites) {
        this._pendingEncoderTextureWrites.delete(encoder);
      }
      if (encoder && this._pendingEncoderCopyOrClearTextures) {
        this._pendingEncoderCopyOrClearTextures.delete(encoder);
      }
    }

    /**
     * Check whether a queued `CopyTexture` command in `processor._passCommands` references `texture`.
     */
    hasQueuedCopyTexture(texture) {
      return this._queuedCopyTextures.size > 0 && Boolean(texture && this._queuedCopyTextures.has(texture));
    }

    /**
     * Record a texture touched by a queued pass-stream copy or clear so subsequent `WriteTexture`
     * packets stay strictly ordered after it.
     */
    recordQueuedCopyTexture(texture) {
      if (texture) {
        this._queuedCopyTextures.add(texture);
      }
    }

    /**
     * Clear queued `CopyTexture` texture tracking when `_passCommands` is flushed or reset.
     */
    clearQueuedCopyTextures() {
      if (this._queuedCopyTextures.size > 0) {
        this._queuedCopyTextures.clear();
      }
    }

    /**
     * Reset device-bound probe caches, scratch buffers, reverse indexes, and pending tracking
     * on device loss or explicit reset. When `processor` is supplied, also clears processor-hosted
     * view/bind-group/interstage/transcode caches cleanly.
     */
    resetForDeviceLoss(processor = null) {
      this._fallbackWriteScratch = null; this._cachedWriteSrcBuf = null; this._cachedWriteSrcBytes = null;
      this._sharedWriteBufferQueue = null;
      this._sharedWriteBufferSupported = null;
      this._pendingEncoderTextureWrites = typeof WeakMap === 'function' ? new WeakMap() : null;
      this._pendingEncoderCopyOrClearTextures = typeof WeakMap === 'function' ? new WeakMap() : null;
      this._queuedCopyTextures.clear();
      if (processor) {
        if (this._bindGroupMetaRefs) {
          const refMap = this._bindGroupMetaRefs.get(processor);
          if (refMap) {
            refMap.clear();
            this._bindGroupMetaRefs.delete(processor);
          }
        }
        if (this._bindGroupMetaOwnedDeps) {
          const ownedMap = this._bindGroupMetaOwnedDeps.get(processor);
          if (ownedMap) {
            ownedMap.clear();
            this._bindGroupMetaOwnedDeps.delete(processor);
          }
        }
        if (processor._textureViewCache) {
          if (typeof processor._textureViewCache.clear === 'function') {
            for (const perTex of processor._textureViewCache.values()) {
              if (perTex && typeof perTex.clear === 'function') {
                perTex.clear();
              }
            }
            processor._textureViewCache.clear();
          } else if (typeof WeakMap === 'function') {
            processor._textureViewCache = new WeakMap();
          }
        }
        this.clearBindGroupReuseCache(processor);
        if (processor._interstageCodeLru && typeof processor._interstageCodeLru.clear === 'function') {
          for (const rec of processor._interstageCodeLru.values()) {
            if (rec && rec.entry && rec.entry._interstageCode) {
              rec.entry._interstageCode = null;
            }
          }
          processor._interstageCodeLru.clear();
          processor._interstageCodeBytes = 0;
        }
        if (
          processor._cachedBuiltinShaderModules &&
          typeof processor._cachedBuiltinShaderModules.clear === 'function'
        ) {
          processor._cachedBuiltinShaderModules.clear();
        }
        if (
          processor._transcodeScratchPool &&
          typeof processor._transcodeScratchPool.reset === 'function'
        ) {
          try {
            processor._transcodeScratchPool.reset();
          } catch (_) {
            // Ignore teardown errors on lost device transcode scratch buffers.
          }
        }
        if (Array.isArray(processor._rangedShaderCompileQueue)) {
          this.clearRangedShaderCompileQueue(processor);
        }
        if (processor._resourceKindIndex && typeof processor._resourceKindIndex.clear === 'function') {
          processor._resourceKindIndex.clear();
        }
        if (
          processor._resourceMutationEpochTracked === true ||
          typeof processor._resourceMutationEpoch === 'number'
        ) {
          _bumpResourceEpochTracked(processor);
        }
      } else {
        this._bindGroupMetaRefs = typeof WeakMap === 'function' ? new WeakMap() : null;
        this._bindGroupMetaOwnedDeps = typeof WeakMap === 'function' ? new WeakMap() : null;
      }
    }

    /**
     * Handle GPU device loss immediately, releasing all scratch buffers, pending write sets,
     * reverse indexes, and (when `processor` is supplied) processor-hosted resource caches.
     */
    onDeviceLost(processor = null) {
      this.resetForDeviceLoss(processor);
    }

    /**
     * Reset helper caches and counters cleanly without permanently destroying the instance.
     */
    reset(processor = null) {
      this.resetForDeviceLoss(processor);
      this._directSharedWriteBufferCalls = 0;
      this._sharedWriteBufferFallbackCount = 0;
    }

    /**
     * Idempotently release all retained scratch buffers, maps, and references.
     */
    destroy(processor = null) {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      this.resetForDeviceLoss(processor);
      this._textureCopyTranscodeApi = null;
    }

    _invalidateCachedViewsForTexture(processor, texture) {
      if (!processor || !texture || !processor._textureViewCache) {
        return null;
      }
      const perTex = processor._textureViewCache.get(texture);
      processor._textureViewCache.delete(texture);
      if (!perTex || perTex.size === 0) {
        return null;
      }
      const hasBgDeps = Boolean(processor._bindGroupDeps && processor._bindGroupDeps.size > 0);
      let viewSet = null;
      for (const cachedView of perTex.values()) {
        if (!cachedView || typeof cachedView !== 'object') {
          continue;
        }
        if (hasBgDeps) {
          processor._invalidateBindGroupReuseFor(null, cachedView);
        } else if (processor._gpuObjectIds) {
          processor._gpuObjectIds.delete(cachedView);
        }
        if (viewSet === null) {
          viewSet = new Set();
        }
        viewSet.add(cachedView);
      }
      perTex.clear();
      return viewSet;
    }

    _cleanupOptionalTwinMap(processor, twinMap, id) {
      if (!twinMap || typeof twinMap.get !== 'function' || typeof twinMap.delete !== 'function') {
        return;
      }
      const twin = twinMap.get(id);
      if (twin === undefined) {
        return;
      }
      twinMap.delete(id);
      const twinTex = twin && typeof twin === 'object' && twin.texture ? twin.texture : twin;
      if (twinTex && typeof twinTex === 'object') {
        this._invalidateCachedViewsForTexture(processor, twinTex);
        if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
          processor._invalidateBindGroupReuseFor(null, twinTex);
        }
        if (typeof twinTex.destroy === 'function') {
          processor._retireOrDestroyGpuResource(twinTex, 0);
        }
      }
    }

    _cleanupOptionalTextureTwins(processor, id) {
      if (!processor) {
        return;
      }
      if (processor._depthTwins) this._cleanupOptionalTwinMap(processor, processor._depthTwins, id);
      if (processor.depthTwins && processor.depthTwins !== processor._depthTwins) {
        this._cleanupOptionalTwinMap(processor, processor.depthTwins, id);
      }
      if (processor._norm16Twins) this._cleanupOptionalTwinMap(processor, processor._norm16Twins, id);
      if (processor.norm16Twins && processor.norm16Twins !== processor._norm16Twins) {
        this._cleanupOptionalTwinMap(processor, processor.norm16Twins, id);
      }
    }

    _dropShadowBufferIfNotReplaying(processor, id) {
      if (!processor || processor._replayingResources) {
        return;
      }
      if (processor.replayShadows && typeof processor.replayShadows.delete === 'function') {
        processor.replayShadows.delete(id);
      } else if (processor._shadowBuffers && typeof processor._shadowBuffers.delete === 'function') {
        processor._shadowBuffers.delete(id);
      }
    }

    _maybeTrimStagingHelperAfterDestroy(processor) {
      const helper = processor && processor._stagingHelper;
      if (
        !helper ||
        helper._destroyed ||
        typeof helper.trimIdleSlabs !== 'function'
      ) {
        return null;
      }
      const idleBytes = typeof helper._idleBytes === 'number' ? helper._idleBytes : 0;
      if (idleBytes <= 0) {
        return null;
      }
      const effectiveBudget =
        typeof helper._effectiveMaxPoolBytes === 'number'
          ? helper._effectiveMaxPoolBytes
          : typeof helper._maxPoolBytes === 'number'
            ? helper._maxPoolBytes
            : 0;
      const totalBytes =
        typeof helper.totalBytes === 'number' ? helper.totalBytes : idleBytes;
      const maxPoolBytes =
        typeof helper._maxPoolBytes === 'number' ? helper._maxPoolBytes : effectiveBudget;
      if (idleBytes > effectiveBudget || totalBytes > maxPoolBytes) {
        return helper.trimIdleSlabs(effectiveBudget, {
          level: helper._pressureLevel || 'moderate',
          backingPool: null,
        });
      }
      return null;
    }

    destroyBufferIfPresent(processor, id) {
      const existing = processor.buffers.get(id);
      if (existing) {
        if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
          processor._invalidateBindGroupReuseFor(`buf:${id}`, existing);
        }
        this._pruneBindGroupMetaForResource(processor, `buf:${id}`, existing);
        this._dropShadowBufferIfNotReplaying(processor, id);
        const rsExt =
          processor.extension || processor.renderStateProcessor || processor._renderStatePackets || null;
        if (rsExt && typeof rsExt.invalidatePaddedBuffersForSource === 'function') {
          rsExt.invalidatePaddedBuffersForSource(id);
        }
        const meta = processor._bufferMeta.get(id);
        const trackedBytes =
          meta && typeof meta.byteSize === 'number' && meta.byteSize > 0 ? meta.byteSize : 0;
        const deferredBytes =
          trackedBytes > 0
            ? trackedBytes
            : typeof existing.size === 'number' && existing.size > 0
              ? existing.size
              : 0;
        if (trackedBytes > 0) {
          processor._liveBufferBytes = Math.max(0, processor._liveBufferBytes - trackedBytes);
        }
        let retired = false;
        if (processor.resourceRegistry && typeof processor.resourceRegistry.retire === 'function') {
          retired = Boolean(processor.resourceRegistry.retire('buffer', id));
          if (
            retired &&
            processor.resourceRegistry._hasFenceDonePending &&
            typeof processor.resourceRegistry.collectFenceDone === 'function'
          ) {
            processor.resourceRegistry.collectFenceDone();
          }
        }
        if (!retired) {
          processor._retireOrDestroyGpuResource(existing, deferredBytes);
        }
        processor.buffers.delete(id);
        processor._bufferMeta.delete(id);
        if (processor._resourceKindIndex) processor._resourceKindIndex.unmark(id, _KIND_BUFFER);
        _bumpResourceEpochTracked(processor);
        return true;
      }
      return false;
    }

    destroyTextureIfPresent(processor, id) {
      const existing = processor.textures.get(id);
      const existingView = processor.textureViews.get(id) || null;
      let destroyedAny = false;
      let cachedViewSet = null;
      if (existing) {
        destroyedAny = true;
        cachedViewSet = this._invalidateCachedViewsForTexture(processor, existing);
        if (this._queuedCopyTextures.size > 0) {
          this._queuedCopyTextures.delete(existing);
        }
        if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
          processor._invalidateBindGroupReuseFor(`tex:${id}`, existing);
        }
        if (cachedViewSet !== null) {
          cachedViewSet.add(existing);
          if (existingView) {
            cachedViewSet.add(existingView);
          }
          this._pruneBindGroupMetaForResource(processor, `tex:${id}`, cachedViewSet);
        } else {
          this._pruneBindGroupMetaForResource(processor, `tex:${id}`, existing, existingView);
        }
        const meta = processor._textureMeta.get(id);
        const byteSize =
          meta && typeof meta.byteSize === 'number' && meta.byteSize > 0 ? meta.byteSize : 0;
        if (byteSize > 0) {
          processor._liveTextureBytes = Math.max(0, processor._liveTextureBytes - byteSize);
        }
        let retiredTex = false;
        if (processor.resourceRegistry && typeof processor.resourceRegistry.retire === 'function') {
          retiredTex = Boolean(processor.resourceRegistry.retire('texture', id));
          processor.resourceRegistry.retire('textureView', id);
          if (
            processor.resourceRegistry._hasFenceDonePending &&
            typeof processor.resourceRegistry.collectFenceDone === 'function'
          ) {
            processor.resourceRegistry.collectFenceDone();
          } else if (
            retiredTex &&
            typeof processor.resourceRegistry.collect === 'function' &&
            processor._liveTextureBytes + processor._liveBufferBytes >= HIGH_LIVE_VRAM_PRESSURE_BYTES &&
            processor.resourceRegistry._pendingRetireBytes >= HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES
          ) {
            processor.resourceRegistry.collect(false);
          }
        }
        if (!retiredTex) {
          processor._retireOrDestroyGpuResource(existing, byteSize);
        }
        processor.textures.delete(id);
        processor._textureMeta.delete(id);
        if (processor._textureObjMeta) {
          processor._textureObjMeta.delete(existing);
        }
      } else {
        if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
          processor._invalidateBindGroupReuseFor(`tex:${id}`, null);
        }
        if (processor._textureMeta && processor._textureMeta.has(id)) {
          const orphanMeta = processor._textureMeta.get(id);
          if (orphanMeta && typeof orphanMeta.byteSize === 'number' && orphanMeta.byteSize > 0) {
            processor._liveTextureBytes = Math.max(0, processor._liveTextureBytes - orphanMeta.byteSize);
          }
          if (orphanMeta && orphanMeta.texture && processor._textureObjMeta) {
            processor._textureObjMeta.delete(orphanMeta.texture);
          }
          processor._textureMeta.delete(id);
        }
      }
      if (existingView) {
        if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
          processor._invalidateBindGroupReuseFor(`texv:${id}`, existingView);
        }
        if (cachedViewSet !== null) {
          this._pruneBindGroupMetaForResource(processor, `texv:${id}`, cachedViewSet);
        } else {
          this._pruneBindGroupMetaForResource(processor, `texv:${id}`, existingView, existing || null);
        }
        if (!existing && processor.resourceRegistry && typeof processor.resourceRegistry.retire === 'function') {
          processor.resourceRegistry.retire('textureView', id);
        }
      } else if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
        processor._invalidateBindGroupReuseFor(`texv:${id}`, null);
      }
      processor.textureViews.delete(id);
      if (
        processor._textureClearTracker &&
        typeof processor._textureClearTracker.deleteTexture === 'function'
      ) {
        processor._textureClearTracker.deleteTexture(id);
      }
      if (
        processor._textureTwins &&
        typeof processor._textureTwins.destroyTexture === 'function'
      ) {
        processor._textureTwins.destroyTexture(id);
      }
      this._cleanupOptionalTextureTwins(processor, id);
      if (destroyedAny || existingView) {
        if (processor._resourceKindIndex) processor._resourceKindIndex.unmark(id, _KIND_ANY_TEX);
        _bumpResourceEpochTracked(processor);
      }
      if (destroyedAny) {
        this.maybeReclaimStallTimeVram(processor);
      }
      return destroyedAny;
    }

    handleDestroyResource(processor, id) {
      const opsIdx = processor._resourceKindIndex || null;
      const regIdx = (processor.resourceRegistry && processor.resourceRegistry._kindIndex) || null;
      const rawMask = (opsIdx ? opsIdx.take(id) : 0) | (regIdx ? regIdx.get(id) : 0);
      const mask = rawMask !== 0 ? rawMask : _KIND_ALL;
      const fallback = rawMask === 0;
      // Notify extensions BEFORE deleting processor.textures/buffers (#2764/#2767).
      if (processor.extension && typeof processor.extension.destroyResource === 'function') processor.extension.destroyResource(id, mask);
      const hasBgDeps = Boolean(processor._bindGroupDeps && processor._bindGroupDeps.size > 0);
      const bgBudget = processor._bindGroupBudget && !processor._bindGroupBudget.destroyed && processor._bindGroupBudget.trackedDependencyCount > 0 ? processor._bindGroupBudget : null;
      let destroyedBuffer = false; let destroyedTexture = false;
      if ((mask & _KIND_BUFFER) !== 0) {
        destroyedBuffer = Boolean(processor._destroyBufferIfPresent(id));
        if (!destroyedBuffer) { this._dropShadowBufferIfNotReplaying(processor, id); processor._bufferMeta.delete(id); }
      }
      if ((mask & _KIND_ANY_TEX) !== 0) destroyedTexture = Boolean(processor._destroyTextureIfPresent(id));
      if (
        processor.resourceRegistry && typeof processor.resourceRegistry.retireHandle === 'function' &&
        (fallback || (regIdx ? regIdx.get(id) !== 0 : (mask & ~(_KIND_BUFFER | _KIND_ANY_TEX)) !== 0))
      ) processor.resourceRegistry.retireHandle(id);
      if ((mask & _KIND_SAMPLER) !== 0) {
        const smp = processor.samplers.get(id) || null;
        if (smp) { this._pruneBindGroupMetaForResource(processor, `smp:${id}`, smp); processor.samplers.delete(id); }
        if (hasBgDeps && (smp || fallback)) processor._invalidateBindGroupReuseFor(`smp:${id}`, smp);
        if (bgBudget && typeof bgBudget.pruneByResource === 'function') bgBudget.pruneByResource(id, 3);
      }
      if ((mask & _KIND_BIND_GROUP) !== 0) {
        const bg = processor.bindGroups.get(id) || null;
        if (hasBgDeps && (bg || fallback)) processor._invalidateBindGroupReuseFor(`bg:${id}`, bg);
        if (typeof processor._onBindGroupDestroyed === 'function') processor._onBindGroupDestroyed(id);
        processor.bindGroups.delete(id); processor._bindGroupKinds.delete(id); processor._bindGroupMeta.delete(id);
        this._unlinkBindGroupMetaRefs(processor, id); processor._invalidateSpecializedBindGroupsFor(id);
      }
      if ((mask & _KIND_BGL) !== 0) {
        const hadBgl = processor._v2BindGroupLayouts.delete(id);
        if (hasBgDeps && (hadBgl || fallback)) processor._invalidateBindGroupReuseFor(`bgl:${id}`, null);
        if (bgBudget && typeof bgBudget.pruneByResource === 'function') bgBudget.pruneByResource(id, 4);
      }
      if ((mask & _KIND_PL) !== 0) processor._v2PipelineLayouts.delete(id);
      if ((mask & _KIND_SHADER) !== 0) {
        const sh = processor.shaderModules.get(id);
        if (sh && sh.lazyRanged) {
          sh.lazyRanged = null;
          processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
        }
        this._releaseGraphicsInterstageCode(processor, id);
        if (processor._shaderModuleLru) processor._shaderModuleLru.delete(id);
        processor.shaderModules.delete(id); processor._shaderModuleGenerations.delete(id); processor._shaderReflectionKeys.delete(id);
        if ((processor._inFlightRangedShaders.delete(id) || sh !== undefined) && processor._pendingRangedPipelines.size > 0) {
          for (const [pipeId, rec] of processor._pendingRangedPipelines.entries()) {
            if (rec && Array.isArray(rec.shaderIds) && rec.shaderIds.includes(id)) processor._pendingRangedPipelines.delete(pipeId);
          }
        }
      }
      if ((mask & _KIND_ANY_PIPE) !== 0) {
        const pipe = ((mask & _KIND_PIPELINE) !== 0 ? processor.pipelines.get(id) : null) || ((mask & _KIND_COMPUTE) !== 0 ? processor.computePipelines.get(id) : null) || null;
        if (hasBgDeps && (pipe || fallback)) processor._invalidateBindGroupReuseFor(`pipe:${id}`, pipe);
        if ((mask & _KIND_PIPELINE) !== 0) {
          processor.pipelines.delete(id); processor._pipelineMeta.delete(id); processor._invalidateSpecializedPipelinesFor(id);
          processor._pipelineBindGroupLayouts.delete(id); processor._pipelineReflectionGroups.delete(id);
        }
        if ((mask & _KIND_COMPUTE) !== 0) {
          processor.computePipelines.delete(id); if (processor._computePipelineMeta) processor._computePipelineMeta.delete(id);
          processor._computePipelineBindGroupLayouts.delete(id); processor._computePipelineReflectionGroups.delete(id);
        }
        if (processor._pendingRangedPipelines.size > 0) processor._pendingRangedPipelines.delete(id);
        if (processor._releasedPipelines && processor._releasedPipelines.size > 0) processor._releasedPipelines.delete(id);
        if (processor._pipelineBudget) processor._pipelineBudget.noteRemoved(id);
        if (processor.asyncPipelineCache && typeof processor.asyncPipelineCache.delete === 'function') processor.asyncPipelineCache.delete(id);
        if (bgBudget && typeof bgBudget.pruneByResource === 'function') bgBudget.pruneByResource(id, 5);
      }
      if (destroyedBuffer || destroyedTexture) this._maybeTrimStagingHelperAfterDestroy(processor);
      else if (fallback || (mask & _KIND_BG_ENTRY_RES) !== 0) _bumpResourceEpochTracked(processor);
    }

    /**
     * W371 (#1077): Accurate live GPU buffer, texture, staging-pool, scratch, and
     * deferred-destroy byte accounting across the processor and wired subsystems.
     */
    getGpuMemoryStats(processor, precomputed = null) {
      const stagingStats =
        precomputed && precomputed.stagingPool !== undefined
          ? precomputed.stagingPool
          : processor.stagingPool && typeof processor.stagingPool.getStats === 'function'
            ? processor.stagingPool.getStats()
            : null;
      const rtStats =
        precomputed && precomputed.resourceTable !== undefined
          ? precomputed.resourceTable
          : processor.resourceTable && typeof processor.resourceTable.getStats === 'function'
            ? processor.resourceTable.getStats()
            : null;

      const resourceTableBufferBytes = toNonNegativeInt(rtStats && rtStats.liveBufferBytes, 0);
      const resourceTableTextureBytes = toNonNegativeInt(rtStats && rtStats.liveTextureBytes, 0);
      const resourceTablePeakBufferBytes = toNonNegativeInt(rtStats && rtStats.peakBufferBytes, 0);
      const resourceTablePeakTextureBytes = toNonNegativeInt(rtStats && rtStats.peakTextureBytes, 0);
      const resourceTableScratchBytes = toNonNegativeInt(rtStats && rtStats.writeScratchBytes, 0);
      const resourceTablePendingDestroys = toNonNegativeInt(
        rtStats && (rtStats.pendingDeferredDestroys ?? rtStats.pendingDeferredDestroyCount),
        0
      );
      const resourceTablePendingBytes = toNonNegativeInt(
        rtStats && rtStats.pendingDeferredDestroyBytes,
        0
      );

      const liveBufferBytes = processor._liveBufferBytes + resourceTableBufferBytes;
      const peakBufferBytes = Math.max(
        processor._peakBufferBytes + resourceTablePeakBufferBytes,
        liveBufferBytes
      );
      const liveTextureBytes = processor._liveTextureBytes + resourceTableTextureBytes;
      const peakTextureBytes = Math.max(
        processor._peakTextureBytes + resourceTablePeakTextureBytes,
        liveTextureBytes
      );
      const stagingPoolBytes = toNonNegativeInt(
        stagingStats && (stagingStats.stagingPoolBytes ?? stagingStats.allocatedBytes),
        0
      );
      const stagingPoolPeakBytes = toNonNegativeInt(
        stagingStats && (stagingStats.peakAllocatedBytes ?? stagingStats.peakBytes),
        0
      );
      const stagingScratchBytes = toNonNegativeInt(stagingStats && stagingStats.scratchBytes, 0);
      const directWriteScratchBytes =
        processor._directWriteScratch && typeof processor._directWriteScratch.byteLength === 'number'
          ? processor._directWriteScratch.byteLength
          : 0;
      const pendingDeferredDestroys =
        processor._deferredGpuDestroys.length +
        processor._inFlightDeferredDestroys.size +
        resourceTablePendingDestroys;
      const pendingDeferredDestroyBytes =
        processor._pendingDeferredDestroyBytes + resourceTablePendingBytes;
      const totalLiveGpuBytes = liveBufferBytes + liveTextureBytes + stagingPoolBytes;
      const aux = _auxPoolTrimmerMod && typeof _auxPoolTrimmerMod.getAuxPoolStats === 'function' ? _auxPoolTrimmerMod.getAuxPoolStats(processor) : null;

      return {
        liveBufferBytes,
        peakBufferBytes,
        liveTextureBytes,
        peakTextureBytes,
        stagingPoolBytes,
        stagingPoolPeakBytes,
        stagingScratchBytes,
        directWriteScratchBytes,
        resourceTableBufferBytes,
        resourceTableTextureBytes,
        resourceTableScratchBytes,
        pendingDeferredDestroys,
        pendingDeferredDestroyBytes,
        deferredHighWaterFlushes: processor._deferredHighWaterFlushes,
        stallVramReclaimPasses: toNonNegativeInt(processor._stallVramReclaimPasses, 0),
        totalLiveGpuBytes,
        auxPoolBytes: aux ? aux.auxPoolBytes : 0,
        auxPoolBreakdown: aux ? aux.breakdown : { detileSrcBytes: 0, paddedBufferBytes: 0, passAliasBufferBytes: 0, passAliasTextureBytes: 0 },
      };
    }
  }

  function resolveSiblingModule(globalKey, relPath) {
    let mod = root && root[globalKey];
    if (!mod && typeof importScripts === 'function') {
      try {
        importScripts(relPath);
        mod = root && root[globalKey];
      } catch (_) {
        // Optional sibling module unavailable in isolated worker mock.
      }
    }
    if (!mod && typeof require === 'function') {
      try {
        mod = require(relPath);
      } catch (_) {
        // Optional sibling module unavailable in Node context.
      }
    }
    return mod || null;
  }

  const _srgbStorageViewPolicyMod = resolveSiblingModule(
    'PlayGta6SrgbStorageViewPolicy',
    './srgb_storage_view_policy.js'
  );
  const _auxPoolTrimmerMod = resolveSiblingModule('PlayGta6WgpuAuxPoolTrimmer', './wgpu_aux_pool_trimmer.js');
  function resolveKindIndexMod() {
    if (root && root.PlayGta6ResourceKindIndex) return root.PlayGta6ResourceKindIndex;
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6ResourceKindIndex) return globalThis.PlayGta6ResourceKindIndex;
    if (typeof require === 'function') {
      try { return require('./resource_kind_index.js'); } catch (_) {}
    }
    return null;
  }
  const _resourceKindIndexMod = resolveKindIndexMod();
  const _KIND_BUFFER = 1, _KIND_TEXTURE = 2, _KIND_SAMPLER = 4, _KIND_BIND_GROUP = 8,
    _KIND_BGL = 16, _KIND_PIPELINE = 32, _KIND_SHADER = 64, _KIND_VIEW = 512,
    _KIND_COMPUTE = 2048, _KIND_PL = 4096, _KIND_PENDING_PIPE = 8192,
    _KIND_ANY_TEX = _KIND_TEXTURE | _KIND_VIEW,
    _KIND_ANY_PIPE = _KIND_PIPELINE | _KIND_COMPUTE | _KIND_PENDING_PIPE,
    _KIND_BG_ENTRY_RES = _KIND_BUFFER | _KIND_ANY_TEX | _KIND_SAMPLER | _KIND_BGL, _KIND_ALL = 0xffff;

  const SHARED_RESOURCE_OPS_DEPS = Object.freeze({
    ADDRESS_MODE_NAMES,
    ASYNC_DEFERRED_DESTROY_FLUSH_BYTES,
    BIND_RESOURCE_TYPE,
    BUFFER_USAGE,
    COMBINED_DEPTH_STENCIL_ASPECT_FORMATS,
    COPY_TEXTURE_FLAG_TRANSCODE,
    DEFAULT_BROWSER_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS,
    DEFAULT_CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS,
    DEFAULT_HEAVY_SHADER_YIELD_BYTES,
    DEFAULT_HEAVY_SHADER_YIELD_MS,
    DEFAULT_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS,
    DEFAULT_MEGA_PIPELINE_DEFER_MAX_MS,
    DEFAULT_MEGA_SHADER_COMPILE_BYTES,
    DEFAULT_MEGA_SHADER_COOLDOWN_MS,
    DEFAULT_OVERSIZED_RT_RECLAIM_IDLE_FRAMES,
    DEFAULT_READBACK_DEFER_MAX_MS,
    DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS,
    DEFAULT_STALLED_PIPELINE_CAPACITY_YIELD_MS,
    DEFAULT_STALLED_SHADER_YIELD_MS,
    FILTER_MODE_NAMES,
    FROZEN_ASPECT_VIEW_DESC_DEPTH,
    FROZEN_ASPECT_VIEW_DESC_STENCIL,
    FROZEN_STORAGE_VIEW_DESCS,
    FROZEN_VIEW_DIM_DESCS,
    HIGH_LIVE_VRAM_PRESSURE_BYTES,
    HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES,
    MAX_CACHED_BIND_GROUPS,
    MAX_CACHED_BUILTIN_SHADER_MODULES,
    MAX_CACHED_VIEWS_PER_TEXTURE,
    MAX_OVERSIZED_SHADER_HASHES,
    MAX_SYNC_RANGED_SHADERS_PER_SLICE,
    OPCODES,
    PROMOTABLE_SHADER_GEOMETRY_BUFFER_USAGE,
    PROMOTED_SHADER_BUFFER_USAGE,
    SHADER_STAGE,
    STALL_TEXTURE_CHURN_INTERVAL,
    STALL_VRAM_PRESSURE_BYTES,
    TEXTURE_DIMENSION_NAMES,
    TEXTURE_FORMAT_NAMES,
    TEXTURE_FORMAT_NAMES_V2,
    TEXTURE_SRGB_TO_LINEAR,
    TEXTURE_USAGE,
    TOPOLOGY_NAMES,
    computeMipDim,
    deviceSupportsComputeDetile,
    isNeverStorageFormat,
    isNodeNonBrowserRuntimeLocal,
    normalizeGuestBufferUsage,
    resolveTextureCopyTranscodeApi,
    roundUpToBlock,
    srgbStorageViewPolicy: _srgbStorageViewPolicyMod,
    auxPoolTrimmer: _auxPoolTrimmerMod,
    toNonNegativeInt,
    toUint8ArrayView,
  });

  const _installWgpuResourceMemoryOpsMod = resolveSiblingModule('PlayGta6WgpuResourceMemoryOps', './wgpu_resource_memory_ops.js');
  if (_installWgpuResourceMemoryOpsMod && typeof _installWgpuResourceMemoryOpsMod.installWgpuResourceMemoryOps === 'function') {
    _installWgpuResourceMemoryOpsMod.installWgpuResourceMemoryOps(WgpuResourceOps.prototype, SHARED_RESOURCE_OPS_DEPS);
  }
  const _installWgpuResourceShaderQueueOpsMod = resolveSiblingModule('PlayGta6WgpuResourceShaderQueueOps', './wgpu_resource_shader_queue_ops.js');
  if (_installWgpuResourceShaderQueueOpsMod && typeof _installWgpuResourceShaderQueueOpsMod.installWgpuResourceShaderQueueOps === 'function') {
    _installWgpuResourceShaderQueueOpsMod.installWgpuResourceShaderQueueOps(WgpuResourceOps.prototype, SHARED_RESOURCE_OPS_DEPS);
  }
  const _installWgpuResourceShaderCompileOpsMod = resolveSiblingModule('PlayGta6WgpuResourceShaderCompileOps', './wgpu_resource_shader_compile_ops.js');
  if (_installWgpuResourceShaderCompileOpsMod && typeof _installWgpuResourceShaderCompileOpsMod.installWgpuResourceShaderCompileOps === 'function') {
    _installWgpuResourceShaderCompileOpsMod.installWgpuResourceShaderCompileOps(WgpuResourceOps.prototype, SHARED_RESOURCE_OPS_DEPS);
  }
  const _installWgpuResourcePipelineBindGroupOpsMod = resolveSiblingModule('PlayGta6WgpuResourcePipelineBindGroupOps', './wgpu_resource_pipeline_bindgroup_ops.js');
  if (_installWgpuResourcePipelineBindGroupOpsMod && typeof _installWgpuResourcePipelineBindGroupOpsMod.installWgpuResourcePipelineBindGroupOps === 'function') {
    _installWgpuResourcePipelineBindGroupOpsMod.installWgpuResourcePipelineBindGroupOps(WgpuResourceOps.prototype, SHARED_RESOURCE_OPS_DEPS);
    if (
      _srgbStorageViewPolicyMod &&
      typeof _srgbStorageViewPolicyMod.wrapSamplerCreateWithEpoch === 'function'
    ) {
      _srgbStorageViewPolicyMod.wrapSamplerCreateWithEpoch(WgpuResourceOps.prototype);
    }
  }
  const _installWgpuResourceTextureOpsMod = resolveSiblingModule('PlayGta6WgpuResourceTextureOps', './wgpu_resource_texture_ops.js');
  if (_installWgpuResourceTextureOpsMod && typeof _installWgpuResourceTextureOpsMod.installWgpuResourceTextureOps === 'function') {
    _installWgpuResourceTextureOpsMod.installWgpuResourceTextureOps(WgpuResourceOps.prototype, SHARED_RESOURCE_OPS_DEPS);
  }
  const _installWgpuResourceDetileCopyOpsMod = resolveSiblingModule('PlayGta6WgpuResourceDetileCopyOps', './wgpu_resource_detile_copy_ops.js');
  if (_installWgpuResourceDetileCopyOpsMod && typeof _installWgpuResourceDetileCopyOpsMod.installWgpuResourceDetileCopyOps === 'function') {
    _installWgpuResourceDetileCopyOpsMod.installWgpuResourceDetileCopyOps(WgpuResourceOps.prototype, SHARED_RESOURCE_OPS_DEPS);
  }
  if (_resourceKindIndexMod && typeof _resourceKindIndexMod.wrapWgpuResourceOpsCreateMethods === 'function') {
    _resourceKindIndexMod.wrapWgpuResourceOpsCreateMethods(WgpuResourceOps.prototype);
  }

  function createWgpuResourceOps(options) {
    return new WgpuResourceOps(options);
  }

  const api = {
    WgpuResourceOps,
    createWgpuResourceOps,
    SHADER_STAGE,
    PRIMITIVE_TOPOLOGY,
    TOPOLOGY_NAMES,
    BUFFER_USAGE,
    TEXTURE_USAGE,
    TEXTURE_FORMAT,
    TEXTURE_FORMAT_NAMES,
    TEXTURE_FORMAT_NAMES_V2,
    TEXTURE_DIMENSION,
    TEXTURE_DIMENSION_NAMES,
    ADDRESS_MODE,
    ADDRESS_MODE_NAMES,
    FILTER_MODE,
    FILTER_MODE_NAMES,
    BIND_RESOURCE_TYPE,
    TEXTURE_SRGB_TO_LINEAR,
    MAX_CACHED_VIEWS_PER_TEXTURE,
    MAX_CACHED_BIND_GROUPS,
    MAX_CACHED_BUILTIN_SHADER_MODULES,
    DEFAULT_MAX_DEFERRED_GPU_DESTROYS,
    DEFAULT_MAX_DEFERRED_GPU_DESTROY_BYTES,
    ASYNC_DEFERRED_DESTROY_FLUSH_BYTES,
    STALL_VRAM_PRESSURE_BYTES,
    STALL_TEXTURE_CHURN_INTERVAL,
    DEFAULT_OVERSIZED_RT_RECLAIM_IDLE_FRAMES,
    DEFAULT_OVERSIZED_RT_RECLAIM_INTERVAL_FRAMES,
    DEFAULT_MAX_WGSL_COMPILE_BYTES,
    DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES,
    DEFAULT_MAX_CONCURRENT_SHADER_COMPILES,
    DEFAULT_SHADER_COMPILE_SLICE_BUDGET_MS,
    DEFAULT_SHADER_COMPILE_INFO_TIMEOUT_MS,
    DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS,
    DEFAULT_STALLED_PIPELINE_CAPACITY_YIELD_MS,
    DEFAULT_MAX_PENDING_RANGED_PIPELINES,
    DEFAULT_HEAVY_SHADER_YIELD_BYTES,
    DEFAULT_HEAVY_SHADER_YIELD_MS,
    DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS,
    DEFAULT_STALLED_SHADER_YIELD_MS,
    MAX_SYNC_RANGED_SHADERS_PER_SLICE,
    MAX_OVERSIZED_SHADER_HASHES,
    deviceSupportsComputeDetile,
    toUint8ArrayView,
    normalizeGuestBufferUsage,
    decodeCreateBufferPayload,
    decodeCreateTexturePayload,
    decodeCreateTexture2Payload,
    decodeCreateSamplerPayload,
    decodeCopyTexturePayload,
    buildTextureViewCacheKey,
    normalizeTextureDescriptorStandalone,
    validateCopyTextureRegion,
    COPY_TEXTURE_FLAG_TRANSCODE,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuResourceOps = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
