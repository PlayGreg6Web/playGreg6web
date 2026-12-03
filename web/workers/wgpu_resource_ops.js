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
  const DEFAULT_COMPILE_ON_FIRST_USE_MAX_PENDING_RANGED_PIPELINES = 8192;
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
   * sanitization, and non-storage format STORAGE_BINDING sanitization) without requiring a
   * WgpuCommandProcessor instance.
   */
  function normalizeTextureDescriptorStandalone(descriptor, opts = null) {
    if (!descriptor || typeof descriptor !== 'object') {
      return { descriptor, promoted1DTo2D: false };
    }
    const promote1DTo2D = !opts || opts.promote1DTo2D !== false;
    const rawDimension = descriptor.dimension || '2d';
    const is1D = rawDimension === '1d';
    const is3D = rawDimension === '3d';
    const clamp3DSampleCount =
      is3D && typeof descriptor.sampleCount === 'number' && descriptor.sampleCount > 1;
    const rawUsage = typeof descriptor.usage === 'number' ? descriptor.usage >>> 0 : 0;
    const ensureCopySrc = (rawUsage & TEXTURE_USAGE.COPY_SRC) === 0;
    const hasStorageBinding = (rawUsage & TEXTURE_USAGE.STORAGE_BINDING) !== 0;
    const rawFormat = typeof descriptor.format === 'string' ? descriptor.format : '';
    const stripStorageForFormat = hasStorageBinding && isNeverStorageFormat(rawFormat);
    const rawViewFormats = Array.isArray(descriptor.viewFormats) ? descriptor.viewFormats : null;
    let hasIncompatibleSrgbViewFormat = false;
    if (hasStorageBinding && !stripStorageForFormat && rawViewFormats !== null) {
      for (let i = 0; i < rawViewFormats.length; i += 1) {
        const vf = rawViewFormats[i];
        if (typeof vf === 'string' && vf.endsWith('-srgb')) {
          hasIncompatibleSrgbViewFormat = true;
          break;
        }
      }
    }
    if (
      !is1D &&
      !clamp3DSampleCount &&
      !ensureCopySrc &&
      !stripStorageForFormat &&
      !hasIncompatibleSrgbViewFormat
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
      if (hasIncompatibleSrgbViewFormat) {
        const filtered = [];
        for (let i = 0; i < rawViewFormats.length; i += 1) {
          const vf = rawViewFormats[i];
          if (typeof vf !== 'string' || !vf.endsWith('-srgb')) {
            filtered.push(vf);
          }
        }
        if (filtered.length > 0) {
          out.viewFormats = filtered;
        } else {
          delete out.viewFormats;
        }
      }
    }
    return { descriptor: out, promoted1DTo2D: promoted };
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
      this._fallbackWriteScratch = null;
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
      this._fallbackWriteScratch = null;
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

    /**
     * Stage a `WriteTexture` into a temporary COPY_SRC GPUBuffer and enqueue `copyBufferToTexture`
     * onto `processor._passCommands` so it executes strictly AFTER an earlier queued `CopyTexture`
     * touching the same texture in stream order.
     */
    enqueueOrderedWriteTexture(processor, texture, rawData, params) {
      if (
        !processor ||
        !processor.device ||
        typeof processor.device.createBuffer !== 'function' ||
        !processor.device.queue ||
        typeof processor.device.queue.writeBuffer !== 'function' ||
        !Array.isArray(processor._passCommands) ||
        !texture ||
        !rawData ||
        !params
      ) {
        return false;
      }
      let src =
        rawData instanceof Uint8Array
          ? rawData
          : ArrayBuffer.isView(rawData)
            ? new Uint8Array(rawData.buffer, rawData.byteOffset, rawData.byteLength)
            : new Uint8Array(rawData);
      const width = Math.max(0, params.width | 0);
      const height = Math.max(0, params.height | 0);
      const depthOrArrayLayers = Math.max(1, params.depthOrArrayLayers | 0);
      if (width === 0 || height === 0 || src.byteLength === 0) {
        return false;
      }
      const mipLevel = Math.max(0, params.mipLevel | 0);
      const originX = Math.max(0, params.originX | 0);
      const originY = Math.max(0, params.originY | 0);
      const originZ = Math.max(0, params.originZ | 0);
      const aspect = params.aspect || 'all';

      const fmtKey =
        typeof params.format === 'string' && params.format.length > 0
          ? params.format.trim().toLowerCase()
          : texture && typeof texture.format === 'string'
            ? texture.format.trim().toLowerCase()
            : '';
      const isBlock = (this._textureBlockFormatBytes[fmtKey] || 0) > 0;
      const bw = isBlock ? 4 : 1;
      const bh = isBlock ? 4 : 1;
      const bpb = this._textureBlockFormatBytes[fmtKey] || this._textureFormatBpp[fmtKey] || 4;
      const blocksX = Math.ceil(width / bw);
      const blocksY = Math.ceil(height / bh);
      const tightRowBytes = blocksX * bpb;
      const srcBytesPerRow =
        typeof params.bytesPerRow === 'number' && params.bytesPerRow > 0
          ? params.bytesPerRow
          : tightRowBytes;
      const srcRowsPerImage =
        typeof params.rowsPerImage === 'number' && params.rowsPerImage > 0
          ? params.rowsPerImage
          : blocksY;
      const alignedBytesPerRow = Math.ceil(Math.max(1, tightRowBytes) / 256) * 256;
      const totalRows = blocksY * depthOrArrayLayers;
      const totalBytes = alignedBytesPerRow * totalRows;
      const bufSize = Math.ceil(Math.max(4, totalBytes) / 4) * 4;

      const srcOffsetBase = typeof params.offset === 'number' && params.offset > 0 ? params.offset : 0;
      const availBytes = Math.max(0, src.byteLength - srcOffsetBase);
      let stagedBytes;
      if (
        srcBytesPerRow === alignedBytesPerRow &&
        srcRowsPerImage === blocksY &&
        availBytes >= totalBytes &&
        !(typeof SharedArrayBuffer !== 'undefined' && src.buffer instanceof SharedArrayBuffer)
      ) {
        stagedBytes =
          srcOffsetBase === 0 && src.byteLength === totalBytes
            ? src
            : src.subarray(srcOffsetBase, srcOffsetBase + totalBytes);
      } else {
        stagedBytes = new Uint8Array(totalBytes);
        for (let z = 0; z < depthOrArrayLayers; z += 1) {
          for (let y = 0; y < blocksY; y += 1) {
            const srcRowOff = srcOffsetBase + (z * srcRowsPerImage + y) * srcBytesPerRow;
            const dstRowOff = (z * blocksY + y) * alignedBytesPerRow;
            const copyLen = Math.min(tightRowBytes, Math.max(0, src.byteLength - srcRowOff));
            if (copyLen > 0) {
              stagedBytes.set(src.subarray(srcRowOff, srcRowOff + copyLen), dstRowOff);
            }
          }
        }
      }

      const stagingBuffer = processor.device.createBuffer({
        label: 'playgta6-ordered-write-texture-staging',
        size: bufSize,
        usage: BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST,
      });
      this._writeBufferChunkedDirect(processor, stagingBuffer, 0, stagedBytes);
      // Drop CPU-side staging slice references immediately before enqueueing the pass command closure.
      stagedBytes = null;
      src = null;
      rawData = null;
      if (typeof processor._deferGpuDestroy === 'function') {
        processor._deferGpuDestroy(stagingBuffer, bufSize);
      }

      const copySrc = {
        buffer: stagingBuffer,
        offset: 0,
        bytesPerRow: alignedBytesPerRow,
        rowsPerImage: blocksY,
      };
      const copyDst = {
        texture,
        mipLevel,
        origin: { x: originX, y: originY, z: originZ },
        aspect,
      };
      const copySize = {
        width: isBlock ? blocksX * bw : width,
        height: isBlock ? blocksY * bh : height,
        depthOrArrayLayers,
      };
      processor._passCommands.push({
        type: 'copyBufferToTexture',
        _wgpuMeta: { kind: 'OrderedWriteTexture' },
        run: (pc) => {
          if (pc && typeof pc.endPass === 'function') {
            pc.endPass();
          }
          if (
            texture &&
            texture.destroyed !== true &&
            stagingBuffer &&
            stagingBuffer.destroyed !== true &&
            pc &&
            pc.encoder &&
            typeof pc.encoder.copyBufferToTexture === 'function'
          ) {
            pc.encoder.copyBufferToTexture(copySrc, copyDst, copySize);
            if (
              processor._textureTwins &&
              typeof processor._textureTwins.markTextureObjectWritten === 'function'
            ) {
              processor._textureTwins.markTextureObjectWritten(texture);
            }
          }
        },
      });
      return true;
    }

    _getMaxDirectWriteChunkBytes(processor) {
      const helper = processor && processor._stagingHelper;
      const raw =
        helper && typeof helper._maxDirectWriteChunkBytes === 'number'
          ? helper._maxDirectWriteChunkBytes
          : this._defaultMaxDirectWriteChunkBytes;
      if (!Number.isFinite(raw) || raw < 4) {
        return this._defaultMaxDirectWriteChunkBytes;
      }
      const floored = Math.floor(raw);
      const aligned = floored - (floored % 4);
      return aligned >= 4 ? aligned : 4;
    }

    _getMaxDirectWriteTextureChunkBytes(processor) {
      const helper = processor && processor._stagingHelper;
      const raw =
        helper && typeof helper._maxDirectWriteTextureChunkBytes === 'number'
          ? helper._maxDirectWriteTextureChunkBytes
          : this._defaultMaxDirectWriteTextureChunkBytes;
      return Number.isFinite(raw) && raw >= 256
        ? Math.floor(raw)
        : this._defaultMaxDirectWriteTextureChunkBytes;
    }

    _acquireBoundedScratch(processor, requiredBytes, chunkMax) {
      if (requiredBytes <= 0 || requiredBytes > chunkMax) {
        return null;
      }
      if (processor && typeof processor._acquireDirectWriteScratch === 'function') {
        const s = processor._acquireDirectWriteScratch(requiredBytes);
        if (s && s.byteLength >= requiredBytes && s.byteLength <= chunkMax) {
          return s;
        }
      }
      const helper = processor && processor._stagingHelper;
      if (helper && typeof helper.acquireDirectWriteScratch === 'function') {
        const s = helper.acquireDirectWriteScratch(requiredBytes);
        if (s && s.byteLength >= requiredBytes && s.byteLength <= chunkMax) {
          return s;
        }
      }
      if (
        this._fallbackWriteScratch &&
        this._fallbackWriteScratch.byteLength >= requiredBytes &&
        this._fallbackWriteScratch.byteLength <= chunkMax
      ) {
        return this._fallbackWriteScratch;
      }
      const allocBytes =
        this._fallbackWriteScratch && this._fallbackWriteScratch.byteLength <= chunkMax
          ? Math.min(chunkMax, Math.max(requiredBytes, this._fallbackWriteScratch.byteLength * 2))
          : requiredBytes;
      this._fallbackWriteScratch = new Uint8Array(allocBytes);
      return this._fallbackWriteScratch;
    }

    /**
     * #2392: Bounded, 4-byte-aligned chunked `queue.writeBuffer` upload reusing a single
     * bounded scratch `Uint8Array` (<= chunkMax) with zero oversized temporary allocations.
     */
    _writeBufferChunkedDirect(processor, buffer, dstOffset, dataView) {
      const queue = processor && processor.device && processor.device.queue;
      if (
        !queue ||
        typeof queue.writeBuffer !== 'function' ||
        !buffer ||
        buffer.destroyed === true ||
        !dataView
      ) {
        return 0;
      }
      const dataLen = dataView.byteLength;
      if (dataLen === 0) {
        return 0;
      }
      const isShared =
        typeof SharedArrayBuffer !== 'undefined' && dataView.buffer instanceof SharedArrayBuffer;
      const chunkMax = this._getMaxDirectWriteChunkBytes(processor);
      let calls = 0;

      if (dataLen > chunkMax) {
        for (let off = 0; off < dataLen; off += chunkMax) {
          const rawLen = Math.min(chunkMax, dataLen - off);
          const rem = rawLen % 4;
          const alignedLen = rem === 0 ? rawLen : rawLen + (4 - rem);
          const srcSlice = dataView.subarray(off, off + rawLen);
          if (!isShared && rem === 0) {
            queue.writeBuffer(buffer, dstOffset + off, srcSlice);
          } else {
            const scratch = this._acquireBoundedScratch(processor, alignedLen, chunkMax);
            const dst = scratch
              ? scratch.byteLength === alignedLen
                ? scratch
                : scratch.subarray(0, alignedLen)
              : new Uint8Array(alignedLen);
            dst.set(srcSlice, 0);
            if (rem !== 0) {
              dst.fill(0, rawLen, alignedLen);
            }
            queue.writeBuffer(buffer, dstOffset + off, dst);
          }
          calls += 1;
        }
        if (typeof processor._chunkedWriteBufferUploads === 'number') {
          processor._chunkedWriteBufferUploads += 1;
        }
        return calls;
      }

      const rem = dataLen % 4;
      if (!isShared && rem === 0) {
        queue.writeBuffer(buffer, dstOffset, dataView);
        return 1;
      }
      // #2153: Direct zero-copy SharedArrayBuffer queue.writeBuffer on modern WebGPU queues
      // with automatic one-time per-queue TypeError probe fallback to bounded reusable scratch.
      if (isShared && rem === 0) {
        if (queue !== this._sharedWriteBufferQueue) {
          this._sharedWriteBufferQueue = queue;
          this._sharedWriteBufferSupported = null;
        }
        if (this._sharedWriteBufferSupported !== false) {
          try {
            queue.writeBuffer(buffer, dstOffset, dataView);
            this._sharedWriteBufferSupported = true;
            this._directSharedWriteBufferCalls += 1;
            return 1;
          } catch (error) {
            if (!(error instanceof TypeError) && (!error || error.name !== 'TypeError')) {
              throw error;
            }
            this._sharedWriteBufferSupported = false;
            this._sharedWriteBufferFallbackCount += 1;
          }
        }
      }
      const alignedLen = rem === 0 ? dataLen : dataLen + (4 - rem);
      const scratch = this._acquireBoundedScratch(processor, alignedLen, chunkMax);
      const dst = scratch
        ? scratch.byteLength === alignedLen
          ? scratch
          : scratch.subarray(0, alignedLen)
        : new Uint8Array(alignedLen);
      dst.set(dataView, 0);
      if (rem !== 0) {
        dst.fill(0, dataLen, alignedLen);
      }
      queue.writeBuffer(buffer, dstOffset, dst);
      return 1;
    }

    _unlinkBindGroupMetaRefs(processor, bgId) {
      if (!this._bindGroupMetaOwnedDeps || !this._bindGroupMetaRefs || !processor) {
        return;
      }
      const ownedMap = this._bindGroupMetaOwnedDeps.get(processor);
      if (!ownedMap) {
        return;
      }
      const prevDeps = ownedMap.get(bgId);
      if (!prevDeps) {
        return;
      }
      ownedMap.delete(bgId);
      const refMap = this._bindGroupMetaRefs.get(processor);
      if (!refMap) {
        return;
      }
      for (let i = 0; i < prevDeps.length; i += 1) {
        const set = refMap.get(prevDeps[i]);
        if (set) {
          set.delete(bgId);
          if (set.size === 0) {
            refMap.delete(prevDeps[i]);
          }
        }
      }
    }

    _trackBindGroupMetaRefs(processor, bgId, resourceDepKeys) {
      if (!this._bindGroupMetaOwnedDeps || !this._bindGroupMetaRefs || !processor) {
        return;
      }
      this._unlinkBindGroupMetaRefs(processor, bgId);
      if (!Array.isArray(resourceDepKeys) || resourceDepKeys.length === 0) {
        return;
      }
      let ownedMap = this._bindGroupMetaOwnedDeps.get(processor);
      if (!ownedMap) {
        ownedMap = new Map();
        this._bindGroupMetaOwnedDeps.set(processor, ownedMap);
      }
      let refMap = this._bindGroupMetaRefs.get(processor);
      if (!refMap) {
        refMap = new Map();
        this._bindGroupMetaRefs.set(processor, refMap);
      }
      const tracked = [];
      for (let i = 0; i < resourceDepKeys.length; i += 1) {
        const dk = resourceDepKeys[i];
        if (
          !dk ||
          (!dk.startsWith('buf:') &&
            !dk.startsWith('tex:') &&
            !dk.startsWith('texv:') &&
            !dk.startsWith('smp:'))
        ) {
          continue;
        }
        tracked.push(dk);
        let set = refMap.get(dk);
        if (!set) {
          set = new Set();
          refMap.set(dk, set);
        }
        set.add(bgId);
      }
      if (tracked.length > 0) {
        ownedMap.set(bgId, tracked);
      }
    }

    _pruneBindGroupMetaForResource(processor, depKey, destroyedObj, destroyedObjAlt = null) {
      if (!this._bindGroupMetaRefs || !processor || !processor._bindGroupMeta || !depKey) {
        return 0;
      }
      const refMap = this._bindGroupMetaRefs.get(processor);
      if (!refMap) {
        return 0;
      }
      const bgIds = refMap.get(depKey);
      if (!bgIds || bgIds.size === 0) {
        return 0;
      }
      const snapshotIds = Array.from(bgIds);
      refMap.delete(depKey);
      const isSet = destroyedObj instanceof Set;
      const hasAnyTarget = Boolean(destroyedObj || destroyedObjAlt);
      let pruned = 0;
      for (let i = 0; i < snapshotIds.length; i += 1) {
        const bgId = snapshotIds[i];
        const meta = processor._bindGroupMeta.get(bgId);
        if (meta && Array.isArray(meta.entries) && meta.entries.length > 0) {
          if (hasAnyTarget) {
            const kept = [];
            let droppedAny = false;
            for (let j = 0; j < meta.entries.length; j += 1) {
              const entry = meta.entries[j];
              const res = entry && entry.resource;
              let matches = false;
              if (res && typeof res === 'object') {
                if (isSet) {
                  matches =
                    destroyedObj.has(res) ||
                    (res.buffer !== undefined && res.buffer !== null && destroyedObj.has(res.buffer)) ||
                    (destroyedObjAlt !== null &&
                      (res === destroyedObjAlt || res.buffer === destroyedObjAlt));
                } else {
                  matches =
                    (destroyedObj !== null &&
                      destroyedObj !== undefined &&
                      (res === destroyedObj || res.buffer === destroyedObj)) ||
                    (destroyedObjAlt !== null &&
                      (res === destroyedObjAlt || res.buffer === destroyedObjAlt));
                }
              }
              if (matches) {
                droppedAny = true;
              } else {
                kept.push(entry);
              }
            }
            if (droppedAny) {
              meta.entries = kept;
              pruned += 1;
            }
          } else {
            meta.entries = [];
            pruned += 1;
          }
        }
        if (typeof processor._invalidateSpecializedBindGroupsFor === 'function') {
          processor._invalidateSpecializedBindGroupsFor(bgId);
        }
      }
      return pruned;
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

    getBindGroupLayout(processor, pipelineId, groupIndex) {
      const reflectedRender = processor._pipelineBindGroupLayouts.get(pipelineId);
      if (reflectedRender && reflectedRender[groupIndex]) {
        return reflectedRender[groupIndex];
      }
      const reflectedCompute = processor._computePipelineBindGroupLayouts.get(pipelineId);
      if (reflectedCompute && reflectedCompute[groupIndex]) {
        return reflectedCompute[groupIndex];
      }
      const pipeline = processor.pipelines.get(pipelineId) || processor.computePipelines.get(pipelineId);
      if (pipeline && typeof pipeline.getBindGroupLayout === 'function') {
        return pipeline.getBindGroupLayout(groupIndex);
      }
      return null;
    }

    /**
     * Acquire a transient render-target texture + view from RenderTargetPool.
     *
     * @param {object} desc
     * @param {string} [label]
     */
    acquireRenderTarget(processor, desc, label) {
      if (processor._destroyed) {
        throw new Error('WgpuCommandProcessor has been destroyed');
      }
      if (!processor.rtPool) {
        if (processor._rtPoolExplicitlyDisabled) {
          throw new Error('RenderTargetPool is disabled on this WgpuCommandProcessor');
        }
        const RtPoolCtor = this._resolveSubsystemCtor(
          processor._RenderTargetPoolCtor,
          'PlayGta6RenderTargetPool',
          'RenderTargetPool',
          './rt_pool.js'
        );
        if (!RtPoolCtor || !processor.device || typeof processor.device.createTexture !== 'function') {
          throw new Error(
            'RenderTargetPool unavailable; load ./rt_pool.js or inject rtPool'
          );
        }
        processor.rtPool = new RtPoolCtor({
          ...(processor._rtPoolOptions || {}),
          device: processor.device,
        });
        processor._ownsRtPool = true;
      }
      return processor.rtPool.acquire(desc, label);
    }

    /**
     * Release a previously acquired transient render-target back into RenderTargetPool
     * for same-frame aliasing or cross-frame reuse.
     *
     * @param {object | number} entry
     * @returns {boolean}
     */
    releaseRenderTarget(processor, entry) {
      if (processor._destroyed || !processor.rtPool || processor.rtPool.isDestroyed) {
        return false;
      }
      return processor.rtPool.release(entry);
    }

    /**
     * W285: Aggressively reclaim idle oversized render targets (e.g. 4K Bink2 targets before
     * Main Menu / In-Game) when `rtPool.reclaimOversizedIdle` is supported.
     *
     * @param {number} [maxIdleFrames=2]
     * @returns {{ reclaimedCount: number, reclaimedBytes: number }}
     */
    reclaimOversizedRenderTargets(processor, maxIdleFrames = processor._oversizedRtReclaimIdleFrames) {
      if (
        processor._destroyed ||
        !processor.rtPool ||
        processor.rtPool.isDestroyed ||
        typeof processor.rtPool.reclaimOversizedIdle !== 'function'
      ) {
        return { reclaimedCount: 0, reclaimedBytes: 0 };
      }
      try {
        const result = processor.rtPool.reclaimOversizedIdle(maxIdleFrames);
        const reclaimedCount = toNonNegativeInt(result && result.reclaimedCount, 0);
        const reclaimedBytes = toNonNegativeInt(result && result.reclaimedBytes, 0);
        if (reclaimedBytes > 0) {
          processor._reclaimedOversizedBytes += reclaimedBytes;
        }
        return { reclaimedCount, reclaimedBytes };
      } catch (_) {
        return { reclaimedCount: 0, reclaimedBytes: 0 };
      }
    }

    /**
     * W332 / W319 / W285: Soft memory pressure & scene-transition transient memory trim.
     * Safely trims oversized idle staging slabs via `stagingPool.trimForSceneTransition?.()`
     * and reclaims unused / oversized idle render targets via `rtPool.reclaimUnused?.()` or
     * `rtPool.reclaimOversizedIdle?.()`, returning combined and per-subsystem reclaimed stats.
     *
     * @param {number | { maxIdleFrames?: number, stagingOptions?: object }} [options]
     * @returns {{
     *   reclaimedCount: number,
     *   reclaimedBytes: number,
     *   stagingReclaimedSlabs: number,
     *   stagingReclaimedBytes: number,
     *   rtReclaimedCount: number,
     *   rtReclaimedBytes: number,
     * }}
     */
    trimTransientMemory(processor, options = {}) {
      if (processor._destroyed) {
        return {
          reclaimedCount: 0,
          reclaimedBytes: 0,
          stagingReclaimedSlabs: 0,
          stagingReclaimedBytes: 0,
          rtReclaimedCount: 0,
          rtReclaimedBytes: 0,
        };
      }

      const opts =
        options && typeof options === 'object'
          ? options
          : typeof options === 'number' && Number.isFinite(options) && options >= 0
            ? { maxIdleFrames: Math.floor(options) }
            : {};
      const maxIdleFrames =
        opts.maxIdleFrames !== undefined &&
        typeof opts.maxIdleFrames === 'number' &&
        Number.isFinite(opts.maxIdleFrames) &&
        opts.maxIdleFrames >= 0
          ? Math.floor(opts.maxIdleFrames)
          : processor._oversizedRtReclaimIdleFrames;

      let stagingReclaimedSlabs = 0;
      let stagingReclaimedBytes = 0;
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.trimForSceneTransition === 'function'
      ) {
        try {
          const trimRes =
            opts.stagingOptions && typeof opts.stagingOptions === 'object'
              ? processor.stagingPool.trimForSceneTransition(opts.stagingOptions)
              : processor.stagingPool.trimForSceneTransition();
          stagingReclaimedSlabs = toNonNegativeInt(
            trimRes &&
              (trimRes.reclaimedSlabs !== undefined ? trimRes.reclaimedSlabs : trimRes.reclaimedCount),
            0
          );
          stagingReclaimedBytes = toNonNegativeInt(trimRes && trimRes.reclaimedBytes, 0);
          if (stagingReclaimedBytes > 0) {
            processor._stagingSceneTransitionTrimBytes += stagingReclaimedBytes;
          }
        } catch (_) {
          // Staging pool trim errors must never break scene transitions.
        }
      }

      // #2392: Also reclaim idle staging slabs on WgpuStagingPool (_stagingHelper) and forward
      // optional memory-pressure level to both _stagingHelper and resourceTable.
      if (processor._stagingHelper && !processor._stagingHelper._destroyed) {
        try {
          if (
            typeof opts.level === 'string' &&
            typeof processor._stagingHelper.onMemoryPressure === 'function'
          ) {
            const mpRes = processor._stagingHelper.onMemoryPressure(opts.level, {
              backingPool: null,
              hasPendingGpuDetile: Boolean(processor._hasPendingGpuDetile),
            });
            const hSlabs = toNonNegativeInt(mpRes && mpRes.slabsTrimmed, 0);
            const hBytes = toNonNegativeInt(mpRes && mpRes.bytesReclaimed, 0);
            stagingReclaimedSlabs += hSlabs;
            stagingReclaimedBytes += hBytes;
            if (hBytes > 0) {
              processor._stagingSceneTransitionTrimBytes += hBytes;
            }
          } else if (
            typeof processor._stagingHelper.trimIdleSlabs === 'function' &&
            processor._stagingHelper.idleBytes > 0
          ) {
            const targetBytes =
              typeof opts.stagingTargetBytes === 'number' && Number.isFinite(opts.stagingTargetBytes)
                ? Math.max(0, Math.floor(opts.stagingTargetBytes))
                : 0;
            const hRes = processor._stagingHelper.trimIdleSlabs(targetBytes, {
              backingPool: null,
            });
            const hSlabs = toNonNegativeInt(hRes && hRes.slabsTrimmed, 0);
            const hBytes = toNonNegativeInt(hRes && hRes.bytesReclaimed, 0);
            stagingReclaimedSlabs += hSlabs;
            stagingReclaimedBytes += hBytes;
            if (hBytes > 0) {
              processor._stagingSceneTransitionTrimBytes += hBytes;
            }
          }
        } catch (_) {
          // Staging helper trim errors must never break scene transitions.
        }
      }

      let rtReclaimedCount = 0;
      let rtReclaimedBytes = 0;
      if (processor.rtPool && !processor.rtPool.isDestroyed) {
        if (typeof processor.rtPool.reclaimUnused === 'function') {
          try {
            const rtRes = processor.rtPool.reclaimUnused(maxIdleFrames);
            rtReclaimedCount = toNonNegativeInt(
              rtRes && (rtRes.reclaimedCount !== undefined ? rtRes.reclaimedCount : rtRes.evictedCount),
              0
            );
            rtReclaimedBytes = toNonNegativeInt(
              rtRes && (rtRes.reclaimedBytes !== undefined ? rtRes.reclaimedBytes : rtRes.evictedBytes),
              0
            );
            if (rtReclaimedBytes > 0) {
              processor._reclaimedOversizedBytes += rtReclaimedBytes;
            }
          } catch (_) {
            // RT pool reclaimUnused errors must never break scene transitions.
          }
        } else if (typeof processor.rtPool.reclaimOversizedIdle === 'function') {
          const rtRes = processor.reclaimOversizedRenderTargets(maxIdleFrames);
          rtReclaimedCount = rtRes.reclaimedCount;
          rtReclaimedBytes = rtRes.reclaimedBytes;
        }
      }

      let scratchBytesReleased = 0;
      if (this._fallbackWriteScratch) {
        scratchBytesReleased += this._fallbackWriteScratch.byteLength;
        this._fallbackWriteScratch = null;
      }
      if (processor._directWriteScratch) {
        scratchBytesReleased += processor._directWriteScratch.byteLength;
        processor._directWriteScratch = null;
      }
      if (processor._cachedCmdBuffer && processor._cachedCmdBuffer.byteLength > 4 * 1024 * 1024) {
        scratchBytesReleased += processor._cachedCmdBuffer.byteLength;
        processor._cachedCmdBuffer = null;
        processor._cachedCmdView = null;
      }
      if (
        processor._transcodeScratchPool &&
        typeof processor._transcodeScratchPool.reset === 'function'
      ) {
        try {
          const retireFn = processor._isFrameOrBatchActive()
            ? (buf) => this._deferTranscodeScratchDestroy(processor, buf, buf && buf.size ? buf.size : 0)
            : null;
          processor._transcodeScratchPool.reset(retireFn);
        } catch (_) {
          // Ignore transcode scratch pool trim errors.
        }
      }
      if (processor.resourceTable && !processor.resourceTable._destroyed) {
        if (
          typeof opts.level === 'string' &&
          typeof processor.resourceTable.onMemoryPressure === 'function'
        ) {
          try {
            const rtMp = processor.resourceTable.onMemoryPressure(opts.level);
            scratchBytesReleased += toNonNegativeInt(rtMp && rtMp.scratchBytesReclaimed, 0);
          } catch (_) {
            // Ignore resourceTable pressure errors.
          }
        } else if (typeof processor.resourceTable.trimWriteScratch === 'function') {
          try {
            scratchBytesReleased += toNonNegativeInt(processor.resourceTable.trimWriteScratch(), 0);
          } catch (_) {
            // Ignore scratch trim errors.
          }
        }
      }

      // #1077: Reclaim evicted low-priority (and optionally stale) pipelines on scene transitions.
      if (processor.pipelineCache) {
        try {
          if (typeof processor.pipelineCache.evictLowPriority === 'function') {
            processor.pipelineCache.evictLowPriority();
          }
          if (
            typeof opts.pipelineMaxAgeMs === 'number' &&
            Number.isFinite(opts.pipelineMaxAgeMs) &&
            opts.pipelineMaxAgeMs >= 0 &&
            typeof processor.pipelineCache.evictOlderThan === 'function'
          ) {
            processor.pipelineCache.evictOlderThan(opts.pipelineMaxAgeMs);
          }
        } catch (_) {
          // Pipeline cache trimming must never disrupt scene transitions.
        }
      }

      // #1077: Trim replay shadow buffer copies down to 16 MiB during scene transitions.
      const shadowTrimTargetBytes = 16 * 1024 * 1024;
      if (
        processor.replayShadows &&
        typeof processor.replayShadows.trimToBytes === 'function' &&
        processor._shadowBufferBytes > shadowTrimTargetBytes
      ) {
        processor.replayShadows.trimToBytes(shadowTrimTargetBytes);
      }

      let deferredDestroysFlushed = 0;
      if (!processor._isFrameOrBatchActive()) {
        deferredDestroysFlushed += processor._drainDeferredGpuDestroys(null, this._drainDeferredOptsImmediate);
        if (
          processor.resourceTable &&
          !processor.resourceTable._destroyed &&
          typeof processor.resourceTable.flushDeferredDestroys === 'function'
        ) {
          try {
            deferredDestroysFlushed += toNonNegativeInt(processor.resourceTable.flushDeferredDestroys(), 0);
          } catch (_) {
            // Ignore resource table deferred destroy flush errors.
          }
        }
        if (processor.resourceRegistry && typeof processor.resourceRegistry.collect === 'function') {
          try {
            const regRes = processor.resourceRegistry.collect(true);
            deferredDestroysFlushed += toNonNegativeInt(regRes && regRes.destroyedCount, 0);
          } catch (_) {
            // Ignore resourceRegistry collect errors during scene transitions.
          }
        }
      } else if (
        processor.resourceRegistry &&
        typeof processor.resourceRegistry.collectFenceDone === 'function'
      ) {
        try {
          const regRes = processor.resourceRegistry.collectFenceDone();
          deferredDestroysFlushed += toNonNegativeInt(regRes && regRes.destroyedCount, 0);
        } catch (_) {
          // Ignore resourceRegistry fence-done collect errors.
        }
      }

      return {
        reclaimedCount: rtReclaimedCount + stagingReclaimedSlabs,
        reclaimedBytes: rtReclaimedBytes + stagingReclaimedBytes,
        stagingReclaimedSlabs,
        stagingReclaimedBytes,
        rtReclaimedCount,
        rtReclaimedBytes,
      };
    }

    /**
     * W285 / W332: Mark an explicit scene transition (e.g. Intro Video -> Main Menu -> In-Game)
     * and immediately trim transient staging slabs & idle oversized render targets.
     *
     * @param {number} [maxIdleFrames=2]
     * @returns {{
     *   reclaimedCount: number,
     *   reclaimedBytes: number,
     *   stagingReclaimedSlabs: number,
     *   stagingReclaimedBytes: number,
     *   rtReclaimedCount: number,
     *   rtReclaimedBytes: number,
     * }}
     */
    notifySceneTransition(processor, maxIdleFrames = processor._oversizedRtReclaimIdleFrames) {
      processor._pendingSceneTransition = true;
      return processor.trimTransientMemory({ maxIdleFrames });
    }

    /**
     * #2392: Coordinate lossless GPU-process memory pressure across `_stagingHelper`,
     * `resourceTable`, `stagingPool`, `replayShadows`, and deferred GPU destroys.
     *
     * @param {object} processor
     * @param {'normal' | 'low' | 'moderate' | 'high' | 'critical'} level
     * @param {{ maxIdleFrames?: number }} [options]
     */
    onMemoryPressure(processor, level, options = {}) {
      if (!processor || processor._destroyed) {
        return {
          level: typeof level === 'string' ? level : 'normal',
          slabsTrimmed: 0,
          bytesReclaimed: 0,
          deferredDestroysFlushed: 0,
        };
      }
      const normalized =
        typeof level === 'string' ? level.trim().toLowerCase() : 'normal';
      let slabsTrimmed = 0;
      let bytesReclaimed = 0;
      let deferredDestroysFlushed = 0;

      if (normalized === 'high' || normalized === 'critical') {
        if (this._fallbackWriteScratch) {
          bytesReclaimed += this._fallbackWriteScratch.byteLength;
          this._fallbackWriteScratch = null;
        }
        if (processor._directWriteScratch) {
          bytesReclaimed += processor._directWriteScratch.byteLength;
          processor._directWriteScratch = null;
        }
        if (processor._cachedCmdBuffer && processor._cachedCmdBuffer.byteLength > 4 * 1024 * 1024) {
          bytesReclaimed += processor._cachedCmdBuffer.byteLength;
          processor._cachedCmdBuffer = null;
          processor._cachedCmdView = null;
        }
        if (
          processor._transcodeScratchPool &&
          typeof processor._transcodeScratchPool.reset === 'function'
        ) {
          try {
            const st =
              typeof processor._transcodeScratchPool.getStats === 'function'
                ? processor._transcodeScratchPool.getStats()
                : null;
            const poolBytes = toNonNegativeInt(st && st.totalBytes, 0);
            const activeFrame =
              typeof processor._isFrameOrBatchActive === 'function' && processor._isFrameOrBatchActive();
            const retireFn = activeFrame
              ? (buf) => this._deferTranscodeScratchDestroy(processor, buf, buf && buf.size ? buf.size : 0)
              : null;
            processor._transcodeScratchPool.reset(retireFn);
            bytesReclaimed += poolBytes;
          } catch (_) {
            // Ignore transcode scratch pool pressure errors.
          }
        }
      }

      if (
        processor._stagingHelper &&
        !processor._stagingHelper._destroyed &&
        typeof processor._stagingHelper.onMemoryPressure === 'function'
      ) {
        const res = processor._stagingHelper.onMemoryPressure(normalized, {
          backingPool: processor.stagingPool || null,
          hasPendingGpuDetile: Boolean(processor._hasPendingGpuDetile),
        });
        slabsTrimmed += toNonNegativeInt(res && res.slabsTrimmed, 0);
        bytesReclaimed += toNonNegativeInt(res && res.bytesReclaimed, 0);
      }

      if (
        processor.rtPool &&
        !processor.rtPool.isDestroyed &&
        (normalized === 'moderate' || normalized === 'high' || normalized === 'critical')
      ) {
        try {
          if (typeof processor.rtPool.onMemoryPressure === 'function') {
            const rtPoolRes = processor.rtPool.onMemoryPressure(normalized);
            const rtBytes = toNonNegativeInt(rtPoolRes && rtPoolRes.reclaimedBytes, 0);
            bytesReclaimed += rtBytes;
            if (rtBytes > 0) {
              processor._reclaimedOversizedBytes += rtBytes;
            }
          } else if (typeof processor.rtPool.reclaimUnused === 'function') {
            const rtPoolRes = processor.rtPool.reclaimUnused(normalized === 'critical' ? 0 : 1);
            const rtBytes = toNonNegativeInt(
              rtPoolRes && (rtPoolRes.reclaimedBytes !== undefined ? rtPoolRes.reclaimedBytes : rtPoolRes.evictedBytes),
              0
            );
            bytesReclaimed += rtBytes;
            if (rtBytes > 0) {
              processor._reclaimedOversizedBytes += rtBytes;
            }
          }
        } catch (_) {
          // Ignore RT pool pressure errors.
        }
      }

      if (
        processor.resourceTable &&
        !processor.resourceTable._destroyed &&
        typeof processor.resourceTable.onMemoryPressure === 'function'
      ) {
        const rtRes = processor.resourceTable.onMemoryPressure(normalized);
        bytesReclaimed += toNonNegativeInt(rtRes && rtRes.scratchBytesReclaimed, 0);
        deferredDestroysFlushed += toNonNegativeInt(rtRes && rtRes.deferredDestroysFlushed, 0);
      }

      if (
        processor.replayShadows &&
        (normalized === 'moderate' || normalized === 'high' || normalized === 'critical')
      ) {
        if (typeof processor.replayShadows.onMemoryPressure === 'function') {
          const sRes = processor.replayShadows.onMemoryPressure(normalized);
          bytesReclaimed += toNonNegativeInt(sRes && sRes.reclaimedBytes, 0);
        } else if (typeof processor.replayShadows.trimToBytes === 'function') {
          const maxTotal =
            typeof processor._shadowBufferTotalMaxBytes === 'number' && processor._shadowBufferTotalMaxBytes > 0
              ? processor._shadowBufferTotalMaxBytes
              : 64 * 1024 * 1024;
          const shadowTarget =
            normalized === 'critical'
              ? 0
              : normalized === 'high'
                ? Math.floor(maxTotal * 0.25)
                : Math.floor(maxTotal * 0.5);
          const sRes = processor.replayShadows.trimToBytes(shadowTarget);
          bytesReclaimed += toNonNegativeInt(sRes && sRes.reclaimedBytes, 0);
        }
      }

      const frameActive =
        typeof processor._isFrameOrBatchActive === 'function' && processor._isFrameOrBatchActive();
      if (processor.resourceRegistry) {
        try {
          if (typeof processor.resourceRegistry.onMemoryPressure === 'function') {
            const regRes = processor.resourceRegistry.onMemoryPressure(normalized, {
              force: normalized === 'critical' && !frameActive,
            });
            deferredDestroysFlushed += toNonNegativeInt(regRes && regRes.destroyedCount, 0);
            bytesReclaimed += toNonNegativeInt(regRes && regRes.freedBytes, 0);
          } else if (typeof processor.resourceRegistry.collect === 'function') {
            const regRes = processor.resourceRegistry.collect(normalized === 'critical' && !frameActive);
            deferredDestroysFlushed += toNonNegativeInt(regRes && regRes.destroyedCount, 0);
            bytesReclaimed += toNonNegativeInt(regRes && regRes.freedBytes, 0);
          }
        } catch (_) {
          // Ignore resourceRegistry pressure errors.
        }
      }

      if (
        (normalized === 'high' || normalized === 'critical') &&
        !frameActive &&
        typeof processor._drainDeferredGpuDestroys === 'function'
      ) {
        deferredDestroysFlushed += toNonNegativeInt(
          processor._drainDeferredGpuDestroys(null, this._drainDeferredOptsImmediate),
          0
        );
      }

      return {
        level: normalized,
        slabsTrimmed,
        bytesReclaimed,
        deferredDestroysFlushed,
      };
    }

    resolveShaderReflection(processor, shaderId, shaderEntry, stageName) {
      if (
        !processor.reflectionRegistry ||
        typeof processor.reflectionRegistry.getShaderReflection !== 'function'
      ) {
        return null;
      }
      if (typeof processor.reflectionRegistry.getStats === 'function') {
        const stats = processor.reflectionRegistry.getStats();
        if (stats && stats.shaderCount === 0) {
          return null;
        }
      }

      const explicitKey = processor._shaderReflectionKeys.get(shaderId);
      if (explicitKey !== undefined) {
        const hit = processor.reflectionRegistry.getShaderReflection(explicitKey);
        if (hit) return hit;
      }

      if (shaderEntry) {
        const hashCandidates = [
          shaderEntry.hashHex,
          shaderEntry.resolvedHash,
          shaderEntry.requestedHash,
        ];
        for (let hi = 0; hi < hashCandidates.length; hi += 1) {
          const h = hashCandidates[hi];
          if (typeof h === 'string' && h.length > 0) {
            const byHash = processor.reflectionRegistry.getShaderReflection(h);
            if (byHash) return byHash;
          }
        }
      }

      if (shaderEntry && shaderEntry.entryPoint && stageName) {
        const byStageName = processor.reflectionRegistry.getShaderReflection(
          `${stageName}:${shaderEntry.entryPoint}`
        );
        if (byStageName) return byStageName;
      }

      return null;
    }

    buildReflectedPipelineLayout(processor, reflections, label) {
      if (
        !processor.reflectionRegistry ||
        !Array.isArray(reflections) ||
        reflections.length === 0 ||
        !processor.device ||
        typeof processor.device.createPipelineLayout !== 'function'
      ) {
        return null;
      }

      const cache = processor.pipelineCache;
      const hasCacheBgl =
        Boolean(cache) &&
        (typeof cache.createBindGroupLayoutFromReflection === 'function' ||
          typeof cache.getOrCreateBindGroupLayout === 'function');
      if (!hasCacheBgl && typeof processor.device.createBindGroupLayout !== 'function') {
        return null;
      }

      const capturedBgls = [];
      const capturedGroupDescs = [];
      let overLimitBgl = false;
      const collectorCache = {
        createBindGroupLayoutFromReflection: (desc) => {
          let bgl;
          if (cache && typeof cache.createBindGroupLayoutFromReflection === 'function') {
            bgl = cache.createBindGroupLayoutFromReflection(desc);
          } else if (cache && typeof cache.getOrCreateBindGroupLayout === 'function') {
            bgl = cache.getOrCreateBindGroupLayout(desc);
          } else {
            const guards =
              (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) || null;
            if (guards && typeof guards.checkPerStageBindingLimits === 'function') {
              const check = guards.checkPerStageBindingLimits(desc, processor.device);
              if (!check.ok) {
                overLimitBgl = true;
                return null;
              }
            }
            bgl = processor.device.createBindGroupLayout(desc);
          }
          if (!bgl) {
            overLimitBgl = true;
            return null;
          }
          capturedBgls.push(bgl);
          capturedGroupDescs.push(desc);
          return bgl;
        },
      };

      const layoutOptions = label ? { label } : {};
      const pipelineLayout = processor.reflectionRegistry.buildPipelineLayout(
        processor.device,
        collectorCache,
        reflections,
        layoutOptions
      );
      if (!pipelineLayout || overLimitBgl) {
        return null;
      }
      return {
        pipelineLayout,
        bindGroupLayouts: capturedBgls,
        groupDescriptors: capturedGroupDescs,
      };
    }

    isFrameOrBatchActive(processor) {
      return Boolean(
        processor._pendingEncoder !== null ||
          (Array.isArray(processor._passCommands) && processor._passCommands.length > 0) ||
          processor._frameBegunForIndex >= 0
      );
    }

    retireOrDestroyGpuResource(processor, resource, byteSize = 0) {
      if (!resource || typeof resource.destroy !== 'function') {
        return;
      }
      const recordedBytes =
        byteSize > 0
          ? byteSize
          : processor._deferredResourceBytes !== null
            ? processor._deferredResourceBytes.get(resource) || 0
            : 0;
      if (recordedBytes > 0 && processor._deferredResourceBytes !== null) {
        processor._deferredResourceBytes.set(resource, recordedBytes);
      }
      if (processor._isFrameOrBatchActive()) {
        if (
          !processor._inFlightDeferredDestroys.has(resource) &&
          !processor._deferredGpuDestroysSet.has(resource)
        ) {
          processor._deferredGpuDestroysSet.add(resource);
          processor._deferredGpuDestroys.push(resource);
          if (recordedBytes > 0) {
            processor._pendingDeferredDestroyBytes += recordedBytes;
            processor._queuedDeferredDestroyBytes =
              (typeof processor._queuedDeferredDestroyBytes === 'number'
                ? processor._queuedDeferredDestroyBytes
                : 0) + recordedBytes;
          }
          // W371 / #1077: Prevent unbounded pre-present deferred-destroy accumulation during
          // long loading bursts where many buffers/textures are overwritten before Present.
          // Under high live VRAM (>= 1 GiB), tighten the high-water byte cap to 64 MiB so
          // churned world-streaming textures are destroyed promptly instead of ballooning peak VRAM.
          // Measure only queued (not already in-flight) deferred-destroy bytes so resources
          // already submitted to a GPU fence do not trigger repeated redundant high-water flushes
          // on every subsequent destroy, and throttle mid-frame flushes (while passCommands are
          // non-empty and drain cannot run yet) to once per effectiveMaxDestroyBytes delta.
          const liveVramBytes =
            (typeof processor._liveTextureBytes === 'number' ? processor._liveTextureBytes : 0) +
            (typeof processor._liveBufferBytes === 'number' ? processor._liveBufferBytes : 0);
          const underHighLiveVram = liveVramBytes >= HIGH_LIVE_VRAM_PRESSURE_BYTES;
          const effectiveMaxDestroyBytes = underHighLiveVram
            ? Math.min(processor._maxDeferredGpuDestroyBytes, HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES)
            : processor._maxDeferredGpuDestroyBytes;
          const queuedDeferredBytes =
            typeof processor._queuedDeferredDestroyBytes === 'number'
              ? processor._queuedDeferredDestroyBytes
              : processor._pendingDeferredDestroyBytes;
          const hasPassCommands =
            Array.isArray(processor._passCommands) && processor._passCommands.length > 0;
          if (
            processor._deferredGpuDestroys.length >= processor._maxDeferredGpuDestroys ||
            queuedDeferredBytes >= effectiveMaxDestroyBytes
          ) {
            if (processor._pendingEncoder !== null && !processor._hasPendingUploadCommands) {
              processor._pendingEncoder = null;
            }
            if (processor._pendingEncoder !== null && processor._hasPendingUploadCommands) {
              const lastMidFrameFlushBytes =
                typeof processor._lastMidFrameDeferredFlushBytes === 'number'
                  ? processor._lastMidFrameDeferredFlushBytes
                  : 0;
              const shouldFlushMidFrame =
                !hasPassCommands ||
                queuedDeferredBytes - lastMidFrameFlushBytes >= effectiveMaxDestroyBytes;
              if (shouldFlushMidFrame) {
                processor._deferredHighWaterFlushes += 1;
                if (hasPassCommands) {
                  processor._lastMidFrameDeferredFlushBytes = queuedDeferredBytes;
                }
                processor._flushPendingUploads(false);
                if (processor._pendingEncoder === null && !hasPassCommands) {
                  processor._drainDeferredGpuDestroys();
                }
              }
            } else if (processor._pendingEncoder === null && !hasPassCommands) {
              processor._deferredHighWaterFlushes += 1;
              processor._drainDeferredGpuDestroys();
            }
            if (underHighLiveVram) {
              if (this._fallbackWriteScratch) {
                this._fallbackWriteScratch = null;
              }
              if (
                processor.replayShadows &&
                typeof processor.replayShadows.trimToBytes === 'function' &&
                processor.replayShadows.totalBytes > 16 * 1024 * 1024
              ) {
                processor.replayShadows.trimToBytes(16 * 1024 * 1024);
              }
            }
          }
          // #2419 / #663: Proactive async queue.onSubmittedWorkDone() flush whenever the deferred
          // destroy backlog exceeds 128 MiB (even while pass commands are still awaiting Present),
          // so freed 3D-world textures/buffers are destroyed immediately once the GPU finishes
          // the submitted batch instead of sitting stranded across slow scene-entry frames.
          if (
            processor._pendingDeferredDestroyBytes > ASYNC_DEFERRED_DESTROY_FLUSH_BYTES &&
            processor._deferredGpuDestroys.length > 0
          ) {
            this._maybeScheduleAsyncDeferredDestroyFlush(processor);
          }
        }
        return;
      }
      try {
        resource.destroy();
      } catch (_) {
        // Ignore teardown errors on already-destroyed or lost-device resources.
      }
    }

    _maybeScheduleAsyncDeferredDestroyFlush(processor) {
      if (
        !processor ||
        processor._destroyed ||
        processor._deviceLost ||
        processor._deviceRecovering ||
        !processor.device ||
        processor._asyncDeferredDestroyFlushInFlight === true
      ) {
        return false;
      }
      if (
        !Array.isArray(processor._deferredGpuDestroys) ||
        processor._deferredGpuDestroys.length === 0 ||
        processor._pendingDeferredDestroyBytes <= ASYNC_DEFERRED_DESTROY_FLUSH_BYTES
      ) {
        return false;
      }
      if (
        processor._pendingEncoder !== null &&
        processor._hasPendingUploadCommands &&
        (!Array.isArray(processor._passCommands) || processor._passCommands.length === 0) &&
        typeof processor._flushPendingUploads === 'function'
      ) {
        processor._flushPendingUploads(false);
      }
      if (processor._deferredGpuDestroys.length === 0) {
        return false;
      }

      let workDonePromise = null;
      if (typeof processor._getWorkDoneFence === 'function') {
        workDonePromise = processor._getWorkDoneFence();
      } else {
        let queue = null;
        try {
          queue = processor.device ? processor.device.queue : null;
        } catch (err) {
          if (typeof processor._noteWorkDoneFenceFailure === 'function') {
            processor._noteWorkDoneFenceFailure(err);
          }
          return false;
        }
        if (!queue || typeof queue.onSubmittedWorkDone !== 'function') {
          return false;
        }
        try {
          workDonePromise = queue.onSubmittedWorkDone();
        } catch (err) {
          if (typeof processor._noteWorkDoneFenceFailure === 'function') {
            processor._noteWorkDoneFenceFailure(err);
          }
          return false;
        }
      }
      if (!workDonePromise || typeof workDonePromise.then !== 'function') {
        return false;
      }

      const batch = processor._deferredGpuDestroys;
      processor._deferredGpuDestroys = [];
      processor._deferredGpuDestroysSet.clear();
      processor._queuedDeferredDestroyBytes = 0;
      processor._lastMidFrameDeferredFlushBytes = 0;
      for (let i = 0; i < batch.length; i += 1) {
        const res = batch[i];
        if (res) {
          processor._inFlightDeferredDestroys.add(res);
        }
      }

      processor._asyncDeferredDestroyFlushInFlight = true;
      processor._deferredHighWaterFlushes =
        (typeof processor._deferredHighWaterFlushes === 'number'
          ? processor._deferredHighWaterFlushes
          : 0) + 1;
      const deviceGen = processor._deviceGeneration;

      const finalize = () => {
        if (processor._deviceGeneration === deviceGen) {
          processor._asyncDeferredDestroyFlushInFlight = false;
        }
        for (let i = 0; i < batch.length; i += 1) {
          const res = batch[i];
          if (!processor._inFlightDeferredDestroys.delete(res)) {
            continue;
          }
          processor._decrementDeferredDestroyBytes(res);
          if (res && typeof res.destroy === 'function') {
            try {
              res.destroy();
            } catch (_) {
              // Ignore teardown errors after device loss or duplicate destroy.
            }
          }
          processor._deferredDestroyCount += 1;
        }
        if (
          processor._inFlightDeferredDestroys.size === 0 &&
          processor._deferredGpuDestroys.length === 0
        ) {
          processor._pendingDeferredDestroyBytes = 0;
        }
        if (
          !processor._destroyed &&
          !processor._deviceLost &&
          !processor._deviceRecovering &&
          processor._deviceGeneration === deviceGen &&
          processor._pendingDeferredDestroyBytes > ASYNC_DEFERRED_DESTROY_FLUSH_BYTES &&
          Array.isArray(processor._deferredGpuDestroys) &&
          processor._deferredGpuDestroys.length > 0
        ) {
          this._maybeScheduleAsyncDeferredDestroyFlush(processor);
        }
      };

      Promise.resolve(workDonePromise)
        .then(finalize, finalize)
        .catch(() => {});
      return true;
    }

    decrementDeferredDestroyBytes(processor, res) {
      if (!res || processor._deferredResourceBytes === null) {
        return;
      }
      const bytes = processor._deferredResourceBytes.get(res) || 0;
      if (bytes > 0) {
        processor._pendingDeferredDestroyBytes = Math.max(0, processor._pendingDeferredDestroyBytes - bytes);
      }
    }

    drainDeferredGpuDestroys(processor, workDoneFence = null, { immediate = false } = {}) {
      if (!Array.isArray(processor._deferredGpuDestroys) || processor._deferredGpuDestroys.length === 0) {
        return 0;
      }
      const batch = processor._deferredGpuDestroys;
      processor._deferredGpuDestroys = [];
      processor._deferredGpuDestroysSet.clear();
      processor._queuedDeferredDestroyBytes = 0;
      processor._lastMidFrameDeferredFlushBytes = 0;

      if (immediate) {
        for (let i = 0; i < batch.length; i += 1) {
          const res = batch[i];
          processor._inFlightDeferredDestroys.delete(res);
          processor._decrementDeferredDestroyBytes(res);
          if (res && typeof res.destroy === 'function') {
            try {
              res.destroy();
            } catch (_) {
              // Destroying objects on a lost or torn-down device is safe to ignore.
            }
          }
          processor._deferredDestroyCount += 1;
        }
        if (processor._inFlightDeferredDestroys.size === 0 && processor._deferredGpuDestroys.length === 0) {
          processor._pendingDeferredDestroyBytes = 0;
        }
        return batch.length;
      }

      let fence = workDoneFence;
      if (!fence || typeof fence.then !== 'function') {
        fence = processor._getWorkDoneFence();
      }
      if (fence && typeof fence.then === 'function') {
        for (let i = 0; i < batch.length; i += 1) {
          const res = batch[i];
          if (res) {
            processor._inFlightDeferredDestroys.add(res);
          }
        }
        const finalize = () => {
          for (let i = 0; i < batch.length; i += 1) {
            const res = batch[i];
            if (!processor._inFlightDeferredDestroys.delete(res)) {
              continue;
            }
            processor._decrementDeferredDestroyBytes(res);
            if (res && typeof res.destroy === 'function') {
              try {
                res.destroy();
              } catch (_) {
                // Ignore teardown errors after device loss or duplicate destroy.
              }
            }
            processor._deferredDestroyCount += 1;
          }
          if (processor._inFlightDeferredDestroys.size === 0 && processor._deferredGpuDestroys.length === 0) {
            processor._pendingDeferredDestroyBytes = 0;
          }
        };
        Promise.resolve(fence)
          .then(finalize, finalize)
          .catch(() => {});
        return batch.length;
      }

      for (let i = 0; i < batch.length; i += 1) {
        const res = batch[i];
        processor._inFlightDeferredDestroys.delete(res);
        processor._decrementDeferredDestroyBytes(res);
        if (res && typeof res.destroy === 'function') {
          try {
            res.destroy();
          } catch (_) {
            // Ignore teardown errors after device loss or duplicate destroy.
          }
        }
        processor._deferredDestroyCount += 1;
      }
      if (processor._inFlightDeferredDestroys.size === 0 && processor._deferredGpuDestroys.length === 0) {
        processor._pendingDeferredDestroyBytes = 0;
      }
      return batch.length;
    }

    /**
     * Publicly flush deferred GPU destroys (fence-gated by default, or immediate when requested).
     */
    flushDeferredDestroys(processor, options = {}) {
      const immediate = Boolean(options && options.immediate === true);
      let count = 0;
      if (immediate) {
        const before = processor._deferredDestroyCount;
        processor._flushAllDeferredGpuDestroysImmediate();
        count += Math.max(0, processor._deferredDestroyCount - before);
        if (
          processor.resourceTable &&
          !processor.resourceTable._destroyed &&
          typeof processor.resourceTable.flushDeferredDestroys === 'function'
        ) {
          count += toNonNegativeInt(processor.resourceTable.flushDeferredDestroys(), 0);
        }
        return count;
      }
      count += processor._drainDeferredGpuDestroys(null, this._drainDeferredOptsDeferred);
      if (
        processor.resourceTable &&
        !processor.resourceTable._destroyed &&
        typeof processor.resourceTable.endFrame === 'function' &&
        !processor._isFrameOrBatchActive()
      ) {
        processor.resourceTable.endFrame(processor.device ? processor.device.queue : undefined);
      }
      return count;
    }

    _hasUnsealedRegistryRetirements(registry) {
      if (!registry || typeof registry !== 'object') {
        return false;
      }
      const pending = registry._pendingRetire;
      if (Array.isArray(pending)) {
        for (let i = 0; i < pending.length; i += 1) {
          const entry = pending[i];
          if (entry && !entry.destroyed && !entry.hasFence) {
            return true;
          }
        }
        return false;
      }
      return typeof registry._pendingRetireBytes === 'number' && registry._pendingRetireBytes > 0;
    }

    /**
     * Lossless stall-time VRAM reclamation (#1077 / #2419 / #663):
     * During long world-loading stretches with high texture churn and no `Present` calls,
     * proactively flush pending GPU uploads, fence-seal unsealed registry retirements via
     * `onSubmittedWorkDone` so `collectFenceDone()` runs automatically when GPU work finishes,
     * drain deferred destroys, reclaim idle pooled render targets, and under >= 1.25 GiB
     * pressure trim replay shadows. Never drops mip levels, downscales, or destroys live textures.
     *
     * @param {object} processor
     * @param {{ force?: boolean, pressureBytes?: number }} [options]
     */
    reclaimStallTimeVram(processor, options = null) {
      if (!processor || processor._destroyed) {
        return {
          triggered: false,
          underPressure: false,
          directDrained: 0,
          registrySealed: false,
          registryDestroyed: 0,
          rtReclaimedBytes: 0,
          shadowReclaimedBytes: 0,
        };
      }

      const opts = options && typeof options === 'object' ? options : null;
      const liveTexBytes =
        typeof processor._liveTextureBytes === 'number' && processor._liveTextureBytes > 0
          ? processor._liveTextureBytes
          : 0;
      const pendingDirectBytes =
        typeof processor._pendingDeferredDestroyBytes === 'number' &&
        processor._pendingDeferredDestroyBytes > 0
          ? processor._pendingDeferredDestroyBytes
          : 0;
      const pendingRegistryBytes =
        processor.resourceRegistry &&
        typeof processor.resourceRegistry._pendingRetireBytes === 'number' &&
        processor.resourceRegistry._pendingRetireBytes > 0
          ? processor.resourceRegistry._pendingRetireBytes
          : 0;
      const pendingTableBytes =
        processor.resourceTable &&
        typeof processor.resourceTable._pendingDeferredDestroyBytes === 'number' &&
        processor.resourceTable._pendingDeferredDestroyBytes > 0
          ? processor.resourceTable._pendingDeferredDestroyBytes
          : 0;
      const deferredDestroyBytes = pendingDirectBytes + pendingRegistryBytes + pendingTableBytes;
      const pressureThreshold =
        opts && typeof opts.pressureBytes === 'number' && opts.pressureBytes > 0
          ? opts.pressureBytes
          : typeof processor._stallVramPressureBytes === 'number' &&
              processor._stallVramPressureBytes > 0
            ? processor._stallVramPressureBytes
            : STALL_VRAM_PRESSURE_BYTES;
      const underPressure = liveTexBytes + deferredDestroyBytes >= pressureThreshold;

      let registryDestroyed = 0;
      if (
        processor.resourceRegistry &&
        processor.resourceRegistry._hasFenceDonePending &&
        typeof processor.resourceRegistry.collectFenceDone === 'function'
      ) {
        try {
          const doneRes = processor.resourceRegistry.collectFenceDone();
          registryDestroyed += toNonNegativeInt(doneRes && doneRes.destroyedCount, 0);
        } catch (_) {
          // Ignore fence-done sweep errors.
        }
      }

      const inPass = Array.isArray(processor._passCommands) && processor._passCommands.length > 0;
      if (inPass) {
        return {
          triggered: registryDestroyed > 0,
          underPressure,
          directDrained: 0,
          registrySealed: false,
          registryDestroyed,
          rtReclaimedBytes: 0,
          shadowReclaimedBytes: 0,
        };
      }

      if (processor._pendingEncoder !== null && !processor._hasPendingUploadCommands) {
        processor._pendingEncoder = null;
      } else if (
        processor._pendingEncoder !== null &&
        processor._hasPendingUploadCommands &&
        typeof processor._flushPendingUploads === 'function'
      ) {
        processor._flushPendingUploads(false);
      }

      const hasDirectPending =
        Array.isArray(processor._deferredGpuDestroys) && processor._deferredGpuDestroys.length > 0;
      const hasRegistryUnsealed = Boolean(
        processor.resourceRegistry &&
          typeof processor.resourceRegistry.endFrame === 'function' &&
          this._hasUnsealedRegistryRetirements(processor.resourceRegistry)
      );
      const hasTablePending = Boolean(
        processor.resourceTable &&
          !processor.resourceTable._destroyed &&
          typeof processor.resourceTable.endFrame === 'function' &&
          (pendingTableBytes > 0 ||
            (Array.isArray(processor.resourceTable._deferredDestroys) &&
              processor.resourceTable._deferredDestroys.length > 0))
      );

      let fence = null;
      if (
        (hasDirectPending || hasRegistryUnsealed || hasTablePending || Boolean(opts && opts.force)) &&
        typeof processor._getWorkDoneFence === 'function'
      ) {
        fence = processor._getWorkDoneFence();
      }

      let directDrained = 0;
      if (hasDirectPending && typeof processor._drainDeferredGpuDestroys === 'function') {
        directDrained = toNonNegativeInt(
          processor._drainDeferredGpuDestroys(
            fence,
            fence === null ? this._drainDeferredOptsImmediate : this._drainDeferredOptsDeferred
          ),
          0
        );
      }

      let registrySealed = false;
      if (hasRegistryUnsealed) {
        try {
          processor.resourceRegistry.endFrame(fence);
          registrySealed = true;
          if (fence && typeof fence.then === 'function') {
            const sweepFenceDone = () => {
              if (
                !processor._destroyed &&
                processor.resourceRegistry &&
                typeof processor.resourceRegistry.collectFenceDone === 'function'
              ) {
                try {
                  processor.resourceRegistry.collectFenceDone();
                } catch (_) {
                  // Ignore fence-done sweep errors after teardown or device loss.
                }
              }
            };
            if (fence instanceof Promise) {
              fence.then(sweepFenceDone, sweepFenceDone);
            } else {
              Promise.resolve(fence)
                .then(() => Promise.resolve())
                .then(sweepFenceDone, sweepFenceDone);
            }
          }
        } catch (_) {
          // Ignore registry fence-seal errors.
        }
      }

      if (hasTablePending) {
        try {
          processor.resourceTable.endFrame(processor.device ? processor.device.queue : undefined);
        } catch (_) {
          // Ignore resourceTable fence-drain errors.
        }
      }

      let rtReclaimedBytes = 0;
      if (
        processor.rtPool &&
        !processor.rtPool.isDestroyed &&
        typeof processor.rtPool.reclaimUnused === 'function'
      ) {
        try {
          const idleFrames = underPressure
            ? 0
            : typeof processor._oversizedRtReclaimIdleFrames === 'number'
              ? processor._oversizedRtReclaimIdleFrames
              : DEFAULT_OVERSIZED_RT_RECLAIM_IDLE_FRAMES;
          const rtRes = processor.rtPool.reclaimUnused(idleFrames);
          rtReclaimedBytes = toNonNegativeInt(
            rtRes &&
              (rtRes.reclaimedBytes !== undefined ? rtRes.reclaimedBytes : rtRes.evictedBytes),
            0
          );
          if (rtReclaimedBytes > 0) {
            processor._reclaimedOversizedBytes =
              (typeof processor._reclaimedOversizedBytes === 'number'
                ? processor._reclaimedOversizedBytes
                : 0) + rtReclaimedBytes;
          }
        } catch (_) {
          // Ignore RT pool reclaim errors.
        }
      }

      let shadowReclaimedBytes = 0;
      if (underPressure) {
        if (this._fallbackWriteScratch) {
          this._fallbackWriteScratch = null;
        }
        if (processor.replayShadows) {
          try {
            if (typeof processor.replayShadows.onMemoryPressure === 'function') {
              const sRes = processor.replayShadows.onMemoryPressure('high');
              shadowReclaimedBytes = toNonNegativeInt(sRes && sRes.reclaimedBytes, 0);
            } else if (
              typeof processor.replayShadows.trimToBytes === 'function' &&
              processor.replayShadows.totalBytes > 16 * 1024 * 1024
            ) {
              const sRes = processor.replayShadows.trimToBytes(16 * 1024 * 1024);
              shadowReclaimedBytes = toNonNegativeInt(sRes && sRes.reclaimedBytes, 0);
            }
          } catch (_) {
            // Ignore replay shadow trim errors.
          }
        }
      }

      processor._stallVramReclaimPasses =
        (typeof processor._stallVramReclaimPasses === 'number'
          ? processor._stallVramReclaimPasses
          : 0) + 1;
      if (underPressure && (directDrained > 0 || registrySealed || hasTablePending)) {
        processor._deferredHighWaterFlushes =
          (typeof processor._deferredHighWaterFlushes === 'number'
            ? processor._deferredHighWaterFlushes
            : 0) + 1;
      }

      return {
        triggered: true,
        underPressure,
        directDrained,
        registrySealed,
        registryDestroyed,
        rtReclaimedBytes,
        shadowReclaimedBytes,
      };
    }

    /**
     * Zero-alloc hot-path check invoked on texture create/destroy during loading stalls.
     */
    maybeReclaimStallTimeVram(processor) {
      if (!processor || processor._destroyed) {
        return null;
      }
      const nextOps =
        (typeof processor._stallTextureChurnOps === 'number'
          ? processor._stallTextureChurnOps
          : 0) + 1;
      processor._stallTextureChurnOps = nextOps;

      const liveTexBytes =
        typeof processor._liveTextureBytes === 'number' && processor._liveTextureBytes > 0
          ? processor._liveTextureBytes
          : 0;
      const queuedDirectBytes =
        typeof processor._queuedDeferredDestroyBytes === 'number'
          ? Math.max(0, processor._queuedDeferredDestroyBytes)
          : typeof processor._pendingDeferredDestroyBytes === 'number' &&
              processor._pendingDeferredDestroyBytes > 0
            ? processor._pendingDeferredDestroyBytes
            : 0;
      const pendingRegistryBytes =
        processor.resourceRegistry &&
        typeof processor.resourceRegistry._pendingRetireBytes === 'number' &&
        processor.resourceRegistry._pendingRetireBytes > 0
          ? processor.resourceRegistry._pendingRetireBytes
          : 0;
      const pendingTableBytes =
        processor.resourceTable &&
        typeof processor.resourceTable._pendingDeferredDestroyBytes === 'number' &&
        processor.resourceTable._pendingDeferredDestroyBytes > 0
          ? processor.resourceTable._pendingDeferredDestroyBytes
          : 0;
      const deferredDestroyBytes = queuedDirectBytes + pendingRegistryBytes + pendingTableBytes;

      const pressureThreshold =
        typeof processor._stallVramPressureBytes === 'number' &&
        processor._stallVramPressureBytes > 0
          ? processor._stallVramPressureBytes
          : STALL_VRAM_PRESSURE_BYTES;
      const churnInterval =
        typeof processor._stallTextureChurnInterval === 'number' &&
        processor._stallTextureChurnInterval > 0
          ? processor._stallTextureChurnInterval
          : STALL_TEXTURE_CHURN_INTERVAL;

      const overPressure = liveTexBytes + deferredDestroyBytes >= pressureThreshold;
      const overPressureMinDeferredBytes = Math.min(
        HIGH_PRESSURE_DEFERRED_GPU_DESTROY_BYTES,
        Math.floor(pressureThreshold / 2)
      );
      const urgentOverPressure =
        overPressure && deferredDestroyBytes >= overPressureMinDeferredBytes;
      const hitInterval = nextOps >= churnInterval;
      if (!urgentOverPressure && !hitInterval) {
        return null;
      }

      const hasReclaimableDeferred =
        deferredDestroyBytes > 0 ||
        (Array.isArray(processor._deferredGpuDestroys) &&
          processor._deferredGpuDestroys.length > 0) ||
        Boolean(
          processor.resourceRegistry &&
            (processor.resourceRegistry._hasFenceDonePending ||
              (Array.isArray(processor.resourceRegistry._pendingRetire) &&
                processor.resourceRegistry._pendingRetire.length > 0))
        );

      if (overPressure && !hasReclaimableDeferred && !hitInterval) {
        return null;
      }

      processor._stallTextureChurnOps = 0;

      if (
        !overPressure &&
        !hasReclaimableDeferred &&
        !(processor.rtPool && !processor.rtPool.isDestroyed)
      ) {
        return null;
      }

      return this.reclaimStallTimeVram(processor);
    }

    flushAllDeferredGpuDestroysImmediate(processor, alreadyDestroyed = null) {
      const seen = alreadyDestroyed instanceof Set ? alreadyDestroyed : new Set();
      const pending = Array.isArray(processor._deferredGpuDestroys) ? processor._deferredGpuDestroys : [];
      processor._deferredGpuDestroys = [];
      processor._deferredGpuDestroysSet.clear();
      processor._queuedDeferredDestroyBytes = 0;
      processor._lastMidFrameDeferredFlushBytes = 0;
      for (let i = 0; i < pending.length; i += 1) {
        const res = pending[i];
        if (!res) continue;
        processor._inFlightDeferredDestroys.delete(res);
        processor._decrementDeferredDestroyBytes(res);
        if (seen.has(res)) continue;
        seen.add(res);
        if (typeof res.destroy === 'function') {
          try {
            res.destroy();
          } catch (_) {
            // Destroying objects of a lost or torn-down device may throw; safe to ignore.
          }
        }
        processor._deferredDestroyCount += 1;
      }
      if (processor._inFlightDeferredDestroys && processor._inFlightDeferredDestroys.size > 0) {
        const inFlight = Array.from(processor._inFlightDeferredDestroys);
        processor._inFlightDeferredDestroys.clear();
        for (let i = 0; i < inFlight.length; i += 1) {
          const res = inFlight[i];
          if (!res || seen.has(res)) continue;
          seen.add(res);
          processor._decrementDeferredDestroyBytes(res);
          if (typeof res.destroy === 'function') {
            try {
              res.destroy();
            } catch (_) {
              // Destroying objects of a lost or torn-down device may throw; safe to ignore.
            }
          }
          processor._deferredDestroyCount += 1;
        }
      }
      processor._pendingDeferredDestroyBytes = 0;
      processor._asyncDeferredDestroyFlushInFlight = false;
    }

    getGpuObjectId(processor, obj) {
      if (!obj || typeof obj !== 'object') {
        return 0;
      }
      let id = processor._gpuObjectIds.get(obj);
      if (id === undefined) {
        id = processor._nextGpuObjectId;
        processor._nextGpuObjectId += 1;
        processor._gpuObjectIds.set(obj, id);
      }
      return id;
    }

    clearBindGroupReuseCache(processor) {
      if (processor._bindGroupReuseCache) {
        processor._bindGroupReuseCache.clear();
      }
      if (processor._bindGroupDeps) {
        processor._bindGroupDeps.clear();
      }
      processor._gpuObjectIds = new WeakMap();
    }

    evictBindGroupReuseKey(processor, sigKey) {
      const rec = processor._bindGroupReuseCache.get(sigKey);
      if (!rec) {
        return;
      }
      processor._bindGroupReuseCache.delete(sigKey);
      const deps = rec.depKeys;
      for (let i = 0; i < deps.length; i += 1) {
        const dk = deps[i];
        const set = processor._bindGroupDeps.get(dk);
        if (set) {
          set.delete(sigKey);
          if (set.size === 0) {
            processor._bindGroupDeps.delete(dk);
          }
        }
      }
    }

    invalidateBindGroupReuseFor(processor, depKey, obj = null) {
      if (depKey && processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
        const set = processor._bindGroupDeps.get(depKey);
        if (set) {
          const keys = Array.from(set);
          for (let i = 0; i < keys.length; i += 1) {
            processor._evictBindGroupReuseKey(keys[i]);
          }
        }
      }
      if (obj && typeof obj === 'object' && processor._gpuObjectIds) {
        const objId = processor._gpuObjectIds.get(obj);
        if (objId !== undefined) {
          const objDepKey = `obj:${objId}`;
          const objSet = processor._bindGroupDeps.get(objDepKey);
          if (objSet) {
            const keys = Array.from(objSet);
            for (let i = 0; i < keys.length; i += 1) {
              processor._evictBindGroupReuseKey(keys[i]);
            }
          }
          processor._gpuObjectIds.delete(obj);
        }
      }
    }

    /**
     * Zero-array/object-allocation bind-group reuse key computation for cache lookups.
     * Avoids allocating `objIds` / `entriesSnapshot` on `_bindGroupReuseCache` hits.
     */
    computeBindGroupReuseKey(processor, layout, finalEntries) {
      if (!layout || typeof layout !== 'object' || !Array.isArray(finalEntries)) {
        return null;
      }
      if (layout.destroyed === true) {
        return null;
      }
      const layoutObjId = processor._getGpuObjectId(layout);
      if (layoutObjId === 0) {
        return null;
      }
      let key = `${layoutObjId}|${finalEntries.length}`;
      for (let i = 0; i < finalEntries.length; i += 1) {
        const entry = finalEntries[i];
        if (!entry || typeof entry !== 'object') {
          return null;
        }
        const res = entry.resource;
        if (!res || typeof res !== 'object') {
          return null;
        }
        if (res.buffer && typeof res.buffer === 'object') {
          if (res.buffer.destroyed === true) {
            return null;
          }
          const bufObjId = processor._getGpuObjectId(res.buffer);
          if (bufObjId === 0) {
            return null;
          }
          const off = res.offset !== undefined ? res.offset : 0;
          const sz = res.size !== undefined ? res.size : '';
          key += `|${entry.binding}:B:${bufObjId}:${off}:${sz}`;
        } else {
          if (res.destroyed === true) {
            return null;
          }
          const resObjId = processor._getGpuObjectId(res);
          if (resObjId === 0) {
            return null;
          }
          key += `|${entry.binding}:O:${resObjId}`;
        }
      }
      return key;
    }

    buildBindGroupReuseSignature(processor, layout, finalEntries) {
      if (!layout || typeof layout !== 'object' || !Array.isArray(finalEntries)) {
        return null;
      }
      if (layout.destroyed === true) {
        return null;
      }
      const layoutObjId = processor._getGpuObjectId(layout);
      if (layoutObjId === 0) {
        return null;
      }
      let key = `${layoutObjId}|${finalEntries.length}`;
      const objIds = [layoutObjId];
      const entriesSnapshot = new Array(finalEntries.length);
      for (let i = 0; i < finalEntries.length; i += 1) {
        const entry = finalEntries[i];
        if (!entry || typeof entry !== 'object') {
          return null;
        }
        const res = entry.resource;
        if (!res || typeof res !== 'object') {
          return null;
        }
        if (res.buffer && typeof res.buffer === 'object') {
          if (res.buffer.destroyed === true) {
            return null;
          }
          const bufObjId = processor._getGpuObjectId(res.buffer);
          if (bufObjId === 0) {
            return null;
          }
          const off = res.offset !== undefined ? res.offset : 0;
          const sz = res.size !== undefined ? res.size : '';
          key += `|${entry.binding}:B:${bufObjId}:${off}:${sz}`;
          objIds.push(bufObjId);
          entriesSnapshot[i] = {
            binding: entry.binding,
            isBuffer: true,
            obj: res.buffer,
            offset: off,
            size: res.size,
          };
        } else {
          if (res.destroyed === true) {
            return null;
          }
          const resObjId = processor._getGpuObjectId(res);
          if (resObjId === 0) {
            return null;
          }
          key += `|${entry.binding}:O:${resObjId}`;
          objIds.push(resObjId);
          entriesSnapshot[i] = {
            binding: entry.binding,
            isBuffer: false,
            obj: res,
            offset: 0,
            size: undefined,
          };
        }
      }
      return { sigKey: key, objIds, entriesSnapshot };
    }

    isBindGroupCacheEntryLive(processor, cached, layout, finalEntries) {
      if (!cached || !cached.bindGroup || cached.layout !== layout || layout.destroyed === true) {
        return false;
      }
      const snap = cached.entriesSnapshot;
      if (!Array.isArray(snap) || !Array.isArray(finalEntries) || snap.length !== finalEntries.length) {
        return false;
      }
      for (let i = 0; i < snap.length; i += 1) {
        const prev = snap[i];
        const cur = finalEntries[i];
        if (!cur || cur.binding !== prev.binding) {
          return false;
        }
        const res = cur.resource;
        if (!res || typeof res !== 'object') {
          return false;
        }
        if (prev.isBuffer) {
          if (
            res.buffer !== prev.obj ||
            res.buffer.destroyed === true ||
            (res.offset !== undefined ? res.offset : 0) !== prev.offset ||
            res.size !== prev.size
          ) {
            return false;
          }
        } else if (res !== prev.obj || res.destroyed === true) {
          return false;
        }
      }
      return true;
    }

    storeBindGroupReuseEntry(processor, sigKey, bindGroup, layout, entriesSnapshot, depKeys) {
      if (processor._bindGroupReuseCache.has(sigKey)) {
        processor._evictBindGroupReuseKey(sigKey);
      } else if (processor._bindGroupReuseCache.size >= MAX_CACHED_BIND_GROUPS) {
        const oldestKey = processor._bindGroupReuseCache.keys().next().value;
        if (oldestKey !== undefined) {
          processor._evictBindGroupReuseKey(oldestKey);
        }
      }
      const uniqueDeps = [];
      const seen = new Set();
      for (let i = 0; i < depKeys.length; i += 1) {
        const dk = depKeys[i];
        if (dk && !seen.has(dk)) {
          seen.add(dk);
          uniqueDeps.push(dk);
          let set = processor._bindGroupDeps.get(dk);
          if (!set) {
            set = new Set();
            processor._bindGroupDeps.set(dk, set);
          }
          set.add(sigKey);
        }
      }
      processor._bindGroupReuseCache.set(sigKey, {
        bindGroup,
        layout,
        entriesSnapshot,
        depKeys: uniqueDeps,
        depKeySet: seen,
      });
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
      if (destroyedAny) {
        this.maybeReclaimStallTimeVram(processor);
      }
      return destroyedAny;
    }

    handleCreateBuffer(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const usage = view.getUint32(payloadOffset + 4, true);
      let effectiveUsage = normalizeGuestBufferUsage(usage);
      const byteSize = Number(view.getBigUint64(payloadOffset + 8, true));
      const safeBytes = Number.isFinite(byteSize) && byteSize > 0 ? Math.trunc(byteSize) : 0;
      // Mirror Native Dawn #2227/#2226 and D3D12/Xbox Series aliasing (#2419, #663) when enabled
      // on the live browser worker: any non-mappable shader/geometry buffer (VERTEX, INDEX, UNIFORM,
      // STORAGE, INDIRECT) gains STORAGE | UNIFORM | COPY_SRC so vertex-pulling / skinning /
      // relocation / CBV shaders bind real buffers cleanly and undersized buffers can be zero-pad
      // copied instead of falling back to all-zero dummies (buffer_usage_mismatch).
      // normalizeGuestBufferUsage already covers the STORAGE case unconditionally.
      if (
        processor._promoteStorageBufferUniform === true &&
        (usage & (BUFFER_USAGE.MAP_READ | BUFFER_USAGE.MAP_WRITE)) === 0 &&
        (usage & PROMOTABLE_SHADER_GEOMETRY_BUFFER_USAGE) !== 0
      ) {
        effectiveUsage = (effectiveUsage | PROMOTED_SHADER_BUFFER_USAGE) >>> 0;
      }
      processor._destroyBufferIfPresent(id);
      const buffer = processor.device.createBuffer({
        size: byteSize,
        usage: effectiveUsage,
      });
      processor.buffers.set(id, buffer);
      processor._bufferMeta.set(id, {
        usage: effectiveUsage,
        requestedUsage: usage,
        byteSize: safeBytes,
      });
      processor._liveBufferBytes += safeBytes;
      if (processor._liveBufferBytes > processor._peakBufferBytes) {
        processor._peakBufferBytes = processor._liveBufferBytes;
      }
      if (processor._deferredResourceBytes !== null && buffer && typeof buffer === 'object') {
        processor._deferredResourceBytes.set(buffer, safeBytes);
      }
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('buffer', id, buffer, {
          byteSize: safeBytes,
          label: `buffer:${id}`,
        });
      }
    }

    handleWriteBuffer(processor, view, payloadOffset, payloadBytes) {
      const id = view.getUint32(payloadOffset, true);
      const dstOffset = view.getUint32(payloadOffset + 4, true);
      const dataLen = view.getUint32(payloadOffset + 8, true);
      if (dataLen === 0 || 16 + dataLen > payloadBytes) return;

      const buffer = processor.buffers.get(id);
      if (!buffer || buffer.destroyed === true) return;

      const data = new Uint8Array(view.buffer, view.byteOffset + payloadOffset + 16, dataLen);

      if (processor._stagingHelper && typeof processor._stagingHelper.writeBuffer === 'function') {
        processor._stagingHelper.writeBuffer(processor, buffer, dstOffset, data);
      } else {
        this._writeBufferChunkedDirect(processor, buffer, dstOffset, data);
      }
      // Keep zero-padded CBV/storage twins live across per-frame WriteBuffer updates.
      const rsExt =
        processor.extension || processor.renderStateProcessor || processor._renderStatePackets || null;
      if (
        rsExt &&
        rsExt._paddedBuffersBySourceId &&
        rsExt._paddedBuffersBySourceId.size > 0 &&
        typeof rsExt.syncPaddedBuffersForWrite === 'function'
      ) {
        rsExt.syncPaddedBuffersForWrite(id, dstOffset, data);
      }
    }

    resolveShaderPayload(processor, id, stage, rawCode, trimmed, hashOnlyHex) {
      const stageName = this._stageCodeToName(stage) || 'vertex';
      let code = rawCode;
      let hashHex = null;
      let entryPoint = null;
      let source = 'inline';
      let requestedHash = null;
      let resolvedHash = null;
      let fallbackProfile = null;
      let lookupHashHex = null;

      if (trimmed.length === 0 || hashOnlyHex !== null) {
        lookupHashHex = hashOnlyHex;
        if (!lookupHashHex) {
          const explicitKey = processor._shaderReflectionKeys.get(id);
          const explicitBigInt =
            explicitKey !== undefined ? this._normalizeShaderHashBigInt(explicitKey) : null;
          lookupHashHex =
            explicitBigInt !== null
              ? this._formatShaderHashHex(explicitBigInt)
              : this._fnv1a64Hex(`empty:${stageName}:${id}`);
        }
        requestedHash = lookupHashHex;

        if (
          processor.shaderFallbackRouter &&
          typeof processor.shaderFallbackRouter.resolve === 'function'
        ) {
          let hintProfile = processor._defaultFallbackProfile;
          // W346: Skip lookahead fallback-profile command-buffer scan when the requested hash
          // is already present in the router's WGSL pack (100% of live pack-backed shaders) or
          // indexed in a ranged WGSL pack TOC that defers fallback pipeline compilation.
          const routerPackLoader = processor.shaderFallbackRouter._packLoader;
          const knownCompileFailure =
            typeof processor.shaderFallbackRouter.hasCompileFailure === 'function' &&
            processor.shaderFallbackRouter.hasCompileFailure(lookupHashHex);
          const isPackHit =
            !knownCompileFailure &&
            Boolean(routerPackLoader && this._lookupFromPackCache(routerPackLoader, lookupHashHex));
          const rangedCandidate = processor.wgslPackCache || routerPackLoader || null;
          const isRangedTocHit =
            !isPackHit &&
            !knownCompileFailure &&
            !processor._oversizedShaderHashes.has(lookupHashHex) &&
            Boolean(
              rangedCandidate &&
                typeof rangedCandidate.getWgslAsync === 'function' &&
                this._resolvePackCacheHasKey(rangedCandidate, lookupHashHex).matched
            );
          if (!isPackHit && !(isRangedTocHit && processor._deferRangedFallbackPipelines)) {
            const pendingHints = processor._ensureCommandStreamFallbackProfiles();
            if (pendingHints && pendingHints.has(id)) {
              hintProfile = pendingHints.get(id);
            } else if (processor._explicitFallbackDrawContext) {
              hintProfile = this._selectFallbackShaderProfile(processor._explicitFallbackDrawContext);
            }
          }
          const resolved = this._callFallbackRouterResolve(
            processor.shaderFallbackRouter,
            lookupHashHex,
            stageName,
            hintProfile,
            isRangedTocHit ? { rangedPending: true } : null
          );
          if (resolved && typeof resolved.wgsl === 'string' && resolved.wgsl.length > 0) {
            code = resolved.wgsl;
            source = resolved.source || 'fallback';
            requestedHash = resolved.requestedHash || lookupHashHex;
            resolvedHash = resolved.resolvedHash !== undefined ? resolved.resolvedHash : null;
            hashHex = resolvedHash || this._fnv1a64Hex(code);
            entryPoint = resolved.entryPoint || this._extractWgslEntryPoint(code, stage);
            if (source === 'builtin' && !isRangedTocHit) {
              fallbackProfile = this._normalizeFallbackProfileName(resolved.profile || hintProfile);
              processor._recordFallbackProfileUsage(fallbackProfile);
            }
          }
        } else if (processor.wgslPackCache) {
          const packHit = this._lookupFromPackCache(processor.wgslPackCache, lookupHashHex);
          if (packHit && typeof packHit.wgsl === 'string' && packHit.wgsl.length > 0) {
            code = packHit.wgsl;
            source = 'pack';
            resolvedHash = lookupHashHex;
            hashHex = lookupHashHex;
            entryPoint = packHit.entryPoint || this._extractWgslEntryPoint(code, stage);
          }
        }
      }

      if (hashHex === null) {
        hashHex = this._fnv1a64Hex(code);
      }
      if (entryPoint === null) {
        entryPoint = this._extractWgslEntryPoint(code, stage);
      }
      if (requestedHash === null) {
        requestedHash = hashHex;
      }
      if (resolvedHash === null && source === 'inline') {
        resolvedHash = hashHex;
      }
      return { code, hashHex, entryPoint, source, requestedHash, resolvedHash, fallbackProfile, lookupHashHex };
    }

    recordOversizedShaderHash(processor, hashHex) {
      if (typeof hashHex !== 'string' || hashHex.length === 0) {
        return;
      }
      if (processor._oversizedShaderHashes.has(hashHex)) {
        return;
      }
      if (processor._oversizedShaderHashes.size >= MAX_OVERSIZED_SHADER_HASHES) {
        const oldest = processor._oversizedShaderHashes.values().next().value;
        if (oldest !== undefined) {
          processor._oversizedShaderHashes.delete(oldest);
        }
      }
      processor._oversizedShaderHashes.add(hashHex);
    }

    clearRangedShaderCompileQueue(processor) {
      processor._rangedShaderCompileQueueGen += 1;
      if (processor._rangedShaderCompilePumpTimer !== null) {
        clearTimeout(processor._rangedShaderCompilePumpTimer);
        processor._rangedShaderCompilePumpTimer = null;
      }
      if (processor._rangedShaderCompileActiveTimers && processor._rangedShaderCompileActiveTimers.size > 0) {
        for (const timerId of processor._rangedShaderCompileActiveTimers) {
          clearTimeout(timerId);
        }
        processor._rangedShaderCompileActiveTimers.clear();
      }
      processor._rangedShaderCompileMicrotaskPending = false;
      processor._rangedShaderCompileYielding = false;
      processor._rangedShaderWaitingForReadbacks = false;
      processor._rangedShaderReadbackYieldStartMs = 0;
      processor._consecutiveGraphicsRangedCompiles = 0;
      processor._rangedShaderMegaInFlight = false;
      processor._rangedShaderWaitingForPipelineIdle = false;
      processor._rangedShaderPipelineYieldStartMs = 0;
      processor._rangedShaderTurnSyncCompiles = 0;
      processor._rangedShaderTurnStartMs = 0;
      processor._lastRangedShaderCompileDurationMs = 0;
      processor._activeRangedShaderCompiles = 0;
      if (Array.isArray(processor._rangedShaderCompileQueue) && processor._rangedShaderCompileQueue.length > 0) {
        const queued = processor._rangedShaderCompileQueue;
        processor._rangedShaderCompileQueue = [];
        for (let i = 0; i < queued.length; i += 1) {
          const job = queued[i];
          if (job && typeof job.resolve === 'function') {
            try {
              job.resolve(null);
            } catch (_) {
              // Ignore teardown resolver errors.
            }
          }
        }
      }
    }

    isAsyncPipelineCacheAtCapacity(processor) {
      const cache = processor.asyncPipelineCache;
      if (!cache) {
        return false;
      }
      let inFlight = 0;
      let limit = 0;
      if (typeof cache._inFlight === 'number' && typeof cache.maxConcurrentCompiles === 'number') {
        inFlight = cache._inFlight;
        limit = cache.maxConcurrentCompiles;
      } else if (typeof cache.getStats === 'function') {
        try {
          const st = cache.getStats();
          if (st && typeof st === 'object') {
            inFlight =
              typeof st.activeCompiles === 'number'
                ? st.activeCompiles
                : typeof st.inFlight === 'number'
                  ? st.inFlight
                  : 0;
            limit =
              typeof st.maxConcurrentCompiles === 'number'
                ? st.maxConcurrentCompiles
                : typeof st.maxConcurrent === 'number'
                  ? st.maxConcurrent
                  : 0;
          }
        } catch (_) {
          return false;
        }
      }
      return limit > 0 && inFlight >= limit;
    }

    scheduleRangedShaderCompilePump(processor, useMacrotask, delayMs = 0) {
      if (processor._destroyed || processor._deviceLost || processor._deviceRecovering) {
        return;
      }
      if (useMacrotask) {
        if (processor._rangedShaderCompilePumpTimer !== null) {
          return;
        }
        processor._rangedShaderCompileYields += 1;
        const waitMs = typeof delayMs === 'number' && delayMs > 0 ? delayMs : 0;
        processor._rangedShaderCompilePumpTimer = setTimeout(() => {
          processor._rangedShaderCompilePumpTimer = null;
          processor._rangedShaderTurnSyncCompiles = 0;
          processor._rangedShaderTurnStartMs = 0;
          processor._pumpRangedShaderCompileQueue();
        }, waitMs);
        return;
      }
      if (processor._rangedShaderCompileMicrotaskPending || processor._rangedShaderCompilePumpTimer !== null) {
        return;
      }
      processor._rangedShaderCompileMicrotaskPending = true;
      Promise.resolve().then(() => {
        processor._rangedShaderCompileMicrotaskPending = false;
        processor._pumpRangedShaderCompileQueue();
      });
    }

    enqueueRangedShaderCompile(processor, runCompile, meta = null) {
      const stage = meta && meta.stage !== undefined ? meta.stage : null;
      const isGraphics =
        stage === SHADER_STAGE.COMPUTE
          ? false
          : typeof stage === 'string'
            ? stage.trim().toLowerCase() !== 'compute'
            : true;
      const rawBytes =
        meta && typeof meta.byteLength === 'number'
          ? meta.byteLength
          : meta && typeof meta.wgslBytes === 'number'
            ? meta.wgslBytes
            : Number.MAX_SAFE_INTEGER;
      const byteLength = Number.isFinite(rawBytes) && rawBytes >= 0 ? rawBytes : Number.MAX_SAFE_INTEGER;
      const shaderId = meta && meta.shaderId !== undefined ? meta.shaderId : undefined;
      let demandPromoted = Boolean(meta && meta.demandPromoted === true);
      if (
        !demandPromoted &&
        shaderId !== undefined &&
        processor._pendingRangedPipelines &&
        processor._pendingRangedPipelines.size > 0
      ) {
        for (const rec of processor._pendingRangedPipelines.values()) {
          if (rec && rec.promotedDemand === true && Array.isArray(rec.shaderIds) && rec.shaderIds.includes(shaderId)) {
            demandPromoted = true;
            break;
          }
        }
      }
      return new Promise((resolve) => {
        processor._rangedShaderCompileQueue.push({
          runCompile,
          resolve,
          shaderId,
          stage,
          isGraphics,
          byteLength,
          demandPromoted,
          seq: ++processor._rangedShaderCompileSeq,
        });
        processor._pumpRangedShaderCompileQueue();
      });
    }

    _selectNextRangedShaderIndex(processor) {
      const q = processor && processor._rangedShaderCompileQueue;
      const len = Array.isArray(q) ? q.length : 0;
      if (len === 0) return -1;
      if (len === 1) return 0;

      const consecutiveGraphics = processor._consecutiveGraphicsRangedCompiles || 0;
      const consecutiveCompute = processor._consecutiveComputeRangedCompiles || 0;
      const defaultGraphicsQuota = isNodeNonBrowserRuntimeLocal()
        ? DEFAULT_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS
        : DEFAULT_BROWSER_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS;
      const graphicsQuota =
        typeof processor._maxConsecutiveGraphicsRangedShaders === 'number' &&
        processor._maxConsecutiveGraphicsRangedShaders > 0
          ? processor._maxConsecutiveGraphicsRangedShaders
          : defaultGraphicsQuota;
      const computeQuota =
        typeof processor._maxConsecutiveComputeRangedShaders === 'number' &&
        processor._maxConsecutiveComputeRangedShaders > 0
          ? processor._maxConsecutiveComputeRangedShaders
          : DEFAULT_BROWSER_MAX_CONSECUTIVE_GRAPHICS_RANGED_SHADERS;
      const graphicsQuotaReached = consecutiveGraphics >= graphicsQuota;
      const computeQuotaReached = consecutiveCompute >= computeQuota;

      if (graphicsQuotaReached) {
        let bestComputeIdx = -1;
        let bestComputeDemand = false;
        let bestComputeBytes = Number.MAX_SAFE_INTEGER;
        let bestComputeSeq = Number.MAX_SAFE_INTEGER;
        for (let i = 0; i < len; i += 1) {
          const cand = q[i];
          if (!cand || cand.isGraphics !== false) continue;
          const candBytes =
            typeof cand.byteLength === 'number' ? cand.byteLength : Number.MAX_SAFE_INTEGER;
          // Never promote >= 256 KiB mega compute shaders ahead of normal (< 256 KiB) shaders.
          if (candBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES) continue;
          const candDemand = cand.demandPromoted === true;
          const candSeq = typeof cand.seq === 'number' ? cand.seq : i;
          if (
            bestComputeIdx === -1 ||
            (candDemand && !bestComputeDemand) ||
            (candDemand === bestComputeDemand &&
              (candBytes < bestComputeBytes ||
                (candBytes === bestComputeBytes && candSeq < bestComputeSeq)))
          ) {
            bestComputeIdx = i;
            bestComputeDemand = candDemand;
            bestComputeBytes = candBytes;
            bestComputeSeq = candSeq;
          }
        }
        if (bestComputeIdx !== -1) {
          return bestComputeIdx;
        }
      }

      if (computeQuotaReached) {
        let bestGraphicsIdx = -1;
        let bestGraphicsDemand = false;
        let bestGraphicsBytes = Number.MAX_SAFE_INTEGER;
        let bestGraphicsSeq = Number.MAX_SAFE_INTEGER;
        for (let i = 0; i < len; i += 1) {
          const cand = q[i];
          if (!cand || cand.isGraphics === false) continue;
          const candBytes =
            typeof cand.byteLength === 'number' ? cand.byteLength : Number.MAX_SAFE_INTEGER;
          if (candBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES) continue;
          const candDemand = cand.demandPromoted === true;
          const candSeq = typeof cand.seq === 'number' ? cand.seq : i;
          if (
            bestGraphicsIdx === -1 ||
            (candDemand && !bestGraphicsDemand) ||
            (candDemand === bestGraphicsDemand &&
              (candBytes < bestGraphicsBytes ||
                (candBytes === bestGraphicsBytes && candSeq < bestGraphicsSeq)))
          ) {
            bestGraphicsIdx = i;
            bestGraphicsDemand = candDemand;
            bestGraphicsBytes = candBytes;
            bestGraphicsSeq = candSeq;
          }
        }
        if (bestGraphicsIdx !== -1) {
          return bestGraphicsIdx;
        }
      }

      let bestIdx = 0;
      let best = q[0];
      for (let i = 1; i < len; i += 1) {
        const cand = q[i];
        const candGraphics = cand && cand.isGraphics !== false;
        const bestGraphics = best && best.isGraphics !== false;
        const candDemand = Boolean(cand && cand.demandPromoted === true);
        const bestDemand = Boolean(best && best.demandPromoted === true);
        const candBytes =
          cand && typeof cand.byteLength === 'number' ? cand.byteLength : Number.MAX_SAFE_INTEGER;
        const bestBytes =
          best && typeof best.byteLength === 'number' ? best.byteLength : Number.MAX_SAFE_INTEGER;
        const candNonMega = candBytes < DEFAULT_MEGA_SHADER_COMPILE_BYTES;
        const bestNonMega = bestBytes < DEFAULT_MEGA_SHADER_COMPILE_BYTES;
        const candDemandNonMega = candDemand && candNonMega;
        const bestDemandNonMega = bestDemand && bestNonMega;
        const candSeq = cand && typeof cand.seq === 'number' ? cand.seq : i;
        const bestSeq = best && typeof best.seq === 'number' ? best.seq : bestIdx;
        if (
          (candNonMega && !bestNonMega) ||
          (candNonMega === bestNonMega &&
            ((candDemandNonMega && !bestDemandNonMega) ||
              (candDemandNonMega === bestDemandNonMega &&
                ((candGraphics && !bestGraphics) ||
                  (candGraphics === bestGraphics &&
                    ((candDemand && !bestDemand) ||
                      (candDemand === bestDemand &&
                        (candBytes < bestBytes ||
                          (candBytes === bestBytes && candSeq < bestSeq)))))))))
        ) {
          bestIdx = i;
          best = cand;
        }
      }
      return bestIdx;
    }

    dequeueNextRangedShaderCompileJob(processor) {
      const q = processor._rangedShaderCompileQueue;
      const len = q.length;
      if (len === 0) {
        return null;
      }
      const bestIdx = this._selectNextRangedShaderIndex(processor);
      const best = q[bestIdx];
      const last = q.pop();
      if (bestIdx < q.length) {
        q[bestIdx] = last;
      }
      if (best && best.isGraphics === false) {
        processor._consecutiveGraphicsRangedCompiles = 0;
        let hasWaitingNonMegaGraphics = false;
        for (let i = 0; i < q.length; i += 1) {
          const item = q[i];
          if (
            item &&
            item.isGraphics !== false &&
            typeof item.byteLength === 'number' &&
            item.byteLength < DEFAULT_MEGA_SHADER_COMPILE_BYTES
          ) {
            hasWaitingNonMegaGraphics = true;
            break;
          }
        }
        processor._consecutiveComputeRangedCompiles = hasWaitingNonMegaGraphics
          ? (processor._consecutiveComputeRangedCompiles || 0) + 1
          : 0;
      } else if (best) {
        processor._consecutiveComputeRangedCompiles = 0;
        let hasWaitingNonMegaCompute = false;
        for (let i = 0; i < q.length; i += 1) {
          const item = q[i];
          if (
            item &&
            item.isGraphics === false &&
            typeof item.byteLength === 'number' &&
            item.byteLength < DEFAULT_MEGA_SHADER_COMPILE_BYTES
          ) {
            hasWaitingNonMegaCompute = true;
            break;
          }
        }
        processor._consecutiveGraphicsRangedCompiles = hasWaitingNonMegaCompute
          ? (processor._consecutiveGraphicsRangedCompiles || 0) + 1
          : 0;
      }
      return best;
    }

    drainRangedShaderCompileQueue(processor) {
      return processor._pumpRangedShaderCompileQueue();
    }

    _hasPendingReadbacksForShaderDefer(processor) {
      return Boolean(
        processor &&
          (processor._inFlightReadbackMaps > 0 ||
            processor._readbackFlushWanted === true ||
            (Array.isArray(processor._recordedReadbacks) && processor._recordedReadbacks.length > 0))
      );
    }

    _hasAsyncPipelineWork(processor) {
      const cache = processor && processor.asyncPipelineCache;
      if (!cache) return false;
      if (typeof cache._inFlight === 'number' && typeof cache._queue === 'object' && cache._queue) {
        return cache._inFlight > 0 || cache._queue.length > 0;
      }
      return processor._isAsyncPipelineCacheAtCapacity();
    }

    _peekNextRangedShaderByteLength(processor) {
      const bestIdx = this._selectNextRangedShaderIndex(processor);
      if (bestIdx < 0) return 0;
      const best = processor._rangedShaderCompileQueue[bestIdx];
      return best && typeof best.byteLength === 'number' && Number.isFinite(best.byteLength)
        ? best.byteLength
        : 0;
    }

    _resolveMegaShaderCooldownMs(processor) {
      if (
        processor &&
        typeof processor._megaShaderCooldownMs === 'number' &&
        Number.isFinite(processor._megaShaderCooldownMs) &&
        processor._megaShaderCooldownMs >= 0
      ) {
        return Math.floor(processor._megaShaderCooldownMs);
      }
      return isNodeNonBrowserRuntimeLocal() ? 0 : DEFAULT_MEGA_SHADER_COOLDOWN_MS;
    }

    _shouldAwaitMegaPackCompilationInfo(processor, codeBytes) {
      if (!(codeBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES)) return false;
      if (processor && typeof processor._awaitMegaPackShaderCompilationInfo === 'boolean') {
        return processor._awaitMegaPackShaderCompilationInfo;
      }
      return !isNodeNonBrowserRuntimeLocal();
    }

    pumpRangedShaderCompileQueue(processor) {
      if (processor._destroyed || processor._deviceLost || processor._deviceRecovering || !processor.device) {
        processor._clearRangedShaderCompileQueue();
        return;
      }
      if (processor._rangedShaderCompileYielding === true) {
        return;
      }
      if (processor._rangedShaderMegaInFlight === true) {
        return;
      }
      const queueGen = processor._rangedShaderCompileQueueGen;
      const maxConc = processor._maxConcurrentShaderCompiles;
      const budgetMs = processor._shaderCompileSliceBudgetMs;
      const maxSyncPerSlice =
        typeof processor._maxSyncRangedShadersPerSlice === 'number' &&
        processor._maxSyncRangedShadersPerSlice >= 0
          ? processor._maxSyncRangedShadersPerSlice
          : MAX_SYNC_RANGED_SHADERS_PER_SLICE;
      const nowStartMs = processor._getNowMs();
      if (
        typeof processor._rangedShaderTurnSyncCompiles !== 'number' ||
        processor._rangedShaderTurnSyncCompiles <= 0
      ) {
        processor._rangedShaderTurnSyncCompiles = 0;
        processor._rangedShaderTurnStartMs = nowStartMs;
      }
      const sliceStartMs =
        typeof processor._rangedShaderTurnStartMs === 'number' && processor._rangedShaderTurnStartMs > 0
          ? processor._rangedShaderTurnStartMs
          : nowStartMs;
      let startedInSlice = 0;
      let bypassedPipelineCapacity = false;

      while (
        processor._rangedShaderCompileQueue.length > 0 &&
        processor._rangedShaderMegaInFlight !== true &&
        (maxConc === 0 || processor._activeRangedShaderCompiles < maxConc)
      ) {
        // #2419 / #663: Yield ranged shader compiles while GPU readbacks (`mapAsync`) are active so
        // heavy `createShaderModule` calls never starve guest readback fences into 2s timeouts.
        if (this._hasPendingReadbacksForShaderDefer(processor)) {
          const nowRb = processor._getNowMs();
          if (!processor._rangedShaderReadbackYieldStartMs) {
            processor._rangedShaderReadbackYieldStartMs = nowRb;
          }
          if (nowRb - processor._rangedShaderReadbackYieldStartMs < DEFAULT_READBACK_DEFER_MAX_MS) {
            processor._rangedShaderWaitingForReadbacks = true;
            processor._rangedShaderTurnSyncCompiles = 0;
            processor._rangedShaderTurnStartMs = 0;
            processor._scheduleRangedShaderCompilePump(true, DEFAULT_STALLED_SHADER_YIELD_MS);
            return;
          }
          processor._rangedShaderReadbackYieldStartMs = 0;
          processor._rangedShaderWaitingForReadbacks = false;
        } else {
          processor._rangedShaderReadbackYieldStartMs = 0;
          processor._rangedShaderWaitingForReadbacks = false;
        }

        const nextJobBytes = this._peekNextRangedShaderByteLength(processor);
        const nextIsMega = nextJobBytes >= DEFAULT_MEGA_SHADER_COMPILE_BYTES;
        if (nextIsMega && processor._activeRangedShaderCompiles > 0) {
          return;
        }

        // Wave-5 (#663, #1077, #2419): Yield shader compilation when AsyncPipelineCache is already at
        // capacity so shader compiles and pipeline compiles never pile up on Dawn simultaneously,
        // bounded by `_maxPipelineCapacityYieldMs` (or extended backoff for mega-shaders / stalls)
        // so slow compiles never starve Present or fence readbacks.
        if (
          processor._isAsyncPipelineCacheAtCapacity() ||
          (nextIsMega && this._hasAsyncPipelineWork(processor))
        ) {
          const nowMs = processor._getNowMs();
          const recentCompileStalled =
            typeof processor._lastRangedShaderCompileDurationMs === 'number' &&
            processor._lastRangedShaderCompileDurationMs >= DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS;
          const baseMaxYieldMs = processor._maxPipelineCapacityYieldMs;
          const effectiveMaxYieldMs =
            baseMaxYieldMs === 0
              ? 0
              : nextIsMega
                ? Math.max(baseMaxYieldMs, DEFAULT_MEGA_PIPELINE_DEFER_MAX_MS)
                : recentCompileStalled
                  ? Math.max(baseMaxYieldMs, DEFAULT_STALLED_PIPELINE_CAPACITY_YIELD_MS)
                  : baseMaxYieldMs;
          const yieldStepMs = nextIsMega
            ? Math.min(64, effectiveMaxYieldMs > 0 ? effectiveMaxYieldMs : 64)
            : recentCompileStalled
              ? Math.min(
                  DEFAULT_STALLED_SHADER_YIELD_MS,
                  effectiveMaxYieldMs > 0 ? effectiveMaxYieldMs : DEFAULT_STALLED_SHADER_YIELD_MS
                )
              : DEFAULT_HEAVY_SHADER_YIELD_MS;
          if (processor._rangedShaderPipelineYieldStartMs === 0) {
            processor._rangedShaderPipelineYieldStartMs = nowMs;
          }
          const yieldElapsedMs = nowMs - processor._rangedShaderPipelineYieldStartMs;
          const canStillYield =
            effectiveMaxYieldMs === 0 ||
            yieldElapsedMs < effectiveMaxYieldMs;
          if (canStillYield) {
            processor._rangedShaderTurnSyncCompiles = 0;
            processor._rangedShaderTurnStartMs = 0;
            processor._scheduleRangedShaderCompilePump(true, yieldStepMs);
            if (
              !processor._rangedShaderWaitingForPipelineIdle &&
              processor.asyncPipelineCache &&
              typeof processor.asyncPipelineCache.whenIdle === 'function'
            ) {
              processor._rangedShaderWaitingForPipelineIdle = true;
              Promise.resolve(processor.asyncPipelineCache.whenIdle()).then(
                () => {
                  processor._rangedShaderWaitingForPipelineIdle = false;
                  processor._rangedShaderPipelineYieldStartMs = 0;
                  processor._lastRangedShaderCompileDurationMs = 0;
                  if (processor._destroyed || processor._deviceLost || processor._deviceRecovering) {
                    return;
                  }
                  if (processor._rangedShaderCompileQueue.length > 0 && !processor._rangedShaderCompileYielding) {
                    processor._rangedShaderTurnSyncCompiles = 0;
                    processor._rangedShaderTurnStartMs = 0;
                    // Schedule via macrotask instead of pumping synchronously in the microtask so
                    // wgpu_worker drains gpuRing Present/readbacks before any queued mega-shader.
                    processor._scheduleRangedShaderCompilePump(true, DEFAULT_STALLED_SHADER_YIELD_MS);
                  }
                },
                () => {
                  processor._rangedShaderWaitingForPipelineIdle = false;
                  processor._rangedShaderPipelineYieldStartMs = 0;
                  processor._lastRangedShaderCompileDurationMs = 0;
                }
              );
            }
            return;
          }
          // Pipeline capacity yield cap reached: allow forward progress for ONE shader compile,
          // then yield a macrotask before attempting another while pipelines stay saturated.
          processor._rangedShaderPipelineYieldStartMs = 0;
          bypassedPipelineCapacity = true;
        } else {
          processor._rangedShaderPipelineYieldStartMs = 0;
        }

        if (startedInSlice > 0 && budgetMs > 0) {
          const elapsed = processor._getNowMs() - sliceStartMs;
          if (elapsed >= budgetMs) {
            processor._scheduleRangedShaderCompilePump(true);
            return;
          }
        }

        const job = processor._dequeueNextRangedShaderCompileJob();
        if (!job) {
          continue;
        }
        const isHeavyShader =
          typeof job.byteLength === 'number' &&
          Number.isFinite(job.byteLength) &&
          job.byteLength > DEFAULT_HEAVY_SHADER_YIELD_BYTES;
        const isMegaShader =
          typeof job.byteLength === 'number' &&
          Number.isFinite(job.byteLength) &&
          job.byteLength >= DEFAULT_MEGA_SHADER_COMPILE_BYTES;
        startedInSlice += 1;
        processor._activeRangedShaderCompiles += 1;
        if (isMegaShader) {
          processor._rangedShaderMegaInFlight = true;
        }
        if (processor._activeRangedShaderCompiles > processor._peakConcurrentRangedShaderCompiles) {
          processor._peakConcurrentRangedShaderCompiles = processor._activeRangedShaderCompiles;
        }

        const compileStartMs = processor._getNowMs();
        let outcome = null;
        try {
          outcome = job.runCompile();
        } catch (_) {
          outcome = null;
        }
        const compileDurationMs = Math.max(0, processor._getNowMs() - compileStartMs);

        if (!outcome || typeof outcome !== 'object') {
          // Job was superseded, oversized, or threw before creating a shader module — release slot immediately.
          if (processor._rangedShaderCompileQueueGen === queueGen) {
            processor._activeRangedShaderCompiles = Math.max(0, processor._activeRangedShaderCompiles - 1);
            if (isMegaShader) processor._rangedShaderMegaInFlight = false;
          }
          job.resolve(null);
          continue;
        }

        processor._lastRangedShaderCompileDurationMs = compileDurationMs;
        const isSlowCompile = compileDurationMs >= DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS;

        const compilationPromise =
          outcome.compilationPromise && typeof outcome.compilationPromise.then === 'function'
            ? outcome.compilationPromise
            : null;
        const finalize = typeof outcome.finalize === 'function' ? outcome.finalize : null;

        if (compilationPromise) {
          let settled = false;
          let timeoutId = null;
          const onSettled = (timedOut) => {
            if (settled) {
              return;
            }
            settled = true;
            if (timeoutId !== null) {
              clearTimeout(timeoutId);
              processor._rangedShaderCompileActiveTimers.delete(timeoutId);
              timeoutId = null;
            }
            if (processor._rangedShaderCompileQueueGen !== queueGen) {
              job.resolve(null);
              return;
            }
            processor._activeRangedShaderCompiles = Math.max(0, processor._activeRangedShaderCompiles - 1);
            if (isMegaShader) processor._rangedShaderMegaInFlight = false;
            if (timedOut) {
              processor._rangedShaderCompileTimeouts += 1;
              processor._logDiagnostic(
                'warn',
                `[wgpu_worker] ranged shader getCompilationInfo() timed out after ${processor._shaderCompileInfoTimeoutMs}ms (queued=${processor._rangedShaderCompileQueue.length}, frame=${processor.frameCount}); releasing compile slot`
              );
            }
            let result = null;
            if (finalize) {
              try {
                result = finalize();
              } catch (_) {
                result = null;
              }
            }
            job.resolve(result);
            if (
              !processor._destroyed &&
              !processor._deviceLost &&
              !processor._deviceRecovering &&
              processor._rangedShaderCompileQueue.length > 0
            ) {
              const elapsedAfter = processor._getNowMs() - sliceStartMs;
              const megaCooldown = isMegaShader ? this._resolveMegaShaderCooldownMs(processor) : 0;
              const needMacrotaskYield =
                isMegaShader ||
                isSlowCompile ||
                isHeavyShader ||
                bypassedPipelineCapacity ||
                (budgetMs > 0 && elapsedAfter >= budgetMs);
              const baseDelay = isSlowCompile
                ? processor._isAsyncPipelineCacheAtCapacity()
                  ? DEFAULT_STALLED_SHADER_YIELD_MS
                  : DEFAULT_HEAVY_SHADER_YIELD_MS
                : isHeavyShader || bypassedPipelineCapacity
                  ? DEFAULT_HEAVY_SHADER_YIELD_MS
                  : 0;
              processor._scheduleRangedShaderCompilePump(
                needMacrotaskYield,
                megaCooldown > baseDelay ? megaCooldown : baseDelay
              );
            }
          };
          if (processor._shaderCompileInfoTimeoutMs > 0) {
            timeoutId = setTimeout(() => {
              onSettled(true);
            }, processor._shaderCompileInfoTimeoutMs);
            processor._rangedShaderCompileActiveTimers.add(timeoutId);
          }
          compilationPromise.then(
            () => onSettled(false),
            () => onSettled(false)
          );
        } else {
          // #2419 / #663: Non-blocking pack shader path: release the compile slot and commit
          // immediately after device.createShaderModule() returns so pending CreateRenderPipeline2
          // calls are unblocked without waiting on Dawn's getCompilationInfo() IPC wire.
          // Cap synchronous compiles per macrotask slice and always yield after any slow (>=8ms)
          // or heavy (>64 KiB) compile so wgpu_worker.onmessage (drain-ring / Present / mapAsync)
          // can never starve and trip the guest render-hang watchdog.
          if (processor._rangedShaderCompileQueueGen === queueGen) {
            processor._activeRangedShaderCompiles = Math.max(0, processor._activeRangedShaderCompiles - 1);
            if (isMegaShader) processor._rangedShaderMegaInFlight = false;
          }
          processor._rangedShaderTurnSyncCompiles += 1;
          let result = null;
          if (finalize) {
            try {
              result = finalize();
            } catch (_) {
              result = null;
            }
          }
          job.resolve(result);
          if (
            processor._destroyed ||
            processor._deviceLost ||
            processor._deviceRecovering ||
            processor._rangedShaderCompileQueueGen !== queueGen
          ) {
            return;
          }
          const hasMoreRangedWork =
            processor._rangedShaderCompileQueue.length > 0 ||
            (processor._inFlightRangedShaders && processor._inFlightRangedShaders.size > 0);
          if (hasMoreRangedWork) {
            const elapsedAfter = processor._getNowMs() - sliceStartMs;
            const hitSyncSliceCap =
              maxSyncPerSlice > 0 && processor._rangedShaderTurnSyncCompiles >= maxSyncPerSlice;
            const megaCooldown =
              isMegaShader || compileDurationMs >= 250
                ? this._resolveMegaShaderCooldownMs(processor)
                : 0;
            const needMacrotaskYield =
              isMegaShader ||
              megaCooldown > 0 ||
              isSlowCompile ||
              isHeavyShader ||
              bypassedPipelineCapacity ||
              hitSyncSliceCap ||
              (budgetMs > 0 && elapsedAfter >= budgetMs);
            if (needMacrotaskYield) {
              processor._rangedShaderCompileYields += 1;
              processor._rangedShaderCompileYielding = true;
              const baseDelay = isSlowCompile
                ? processor._isAsyncPipelineCacheAtCapacity()
                  ? DEFAULT_STALLED_SHADER_YIELD_MS
                  : DEFAULT_HEAVY_SHADER_YIELD_MS
                : isHeavyShader || bypassedPipelineCapacity
                  ? DEFAULT_HEAVY_SHADER_YIELD_MS
                  : 0;
              const yieldDelay = megaCooldown > baseDelay ? megaCooldown : baseDelay;
              const timerId = setTimeout(() => {
                processor._rangedShaderCompileActiveTimers.delete(timerId);
                if (processor._rangedShaderCompilePumpTimer === timerId) {
                  processor._rangedShaderCompilePumpTimer = null;
                }
                if (processor._rangedShaderCompileQueueGen !== queueGen) {
                  return;
                }
                processor._rangedShaderCompileYielding = false;
                processor._rangedShaderTurnSyncCompiles = 0;
                processor._rangedShaderTurnStartMs = 0;
                if (
                  !processor._destroyed &&
                  !processor._deviceLost &&
                  !processor._deviceRecovering &&
                  processor._rangedShaderCompileQueue.length > 0
                ) {
                  processor._pumpRangedShaderCompileQueue();
                }
              }, yieldDelay);
              processor._rangedShaderCompileActiveTimers.add(timerId);
              if (processor._rangedShaderCompilePumpTimer === null) {
                processor._rangedShaderCompilePumpTimer = timerId;
              }
              return;
            }
          } else {
            processor._rangedShaderTurnSyncCompiles = 0;
            processor._rangedShaderTurnStartMs = 0;
          }
        }
      }
    }

    _getMaxWgslCompileBytesForStage(processor, stage) {
      const isGraphicsStage = stage === SHADER_STAGE.VERTEX || stage === SHADER_STAGE.FRAGMENT;
      if (
        isGraphicsStage &&
        typeof processor._maxGraphicsWgslCompileBytes === 'number' &&
        processor._maxGraphicsWgslCompileBytes >= 0
      ) {
        return processor._maxGraphicsWgslCompileBytes;
      }
      return processor._maxWgslCompileBytes;
    }

    compileShaderModuleEntry(processor, id, entry, allowDirectThrowOnEmpty) {
      if (!processor.device) {
        return null;
      }
      if (entry.oversizedRejected === true) {
        return null;
      }
      const stageName = this._stageCodeToName(entry.stage) || 'vertex';
      const recordCompileFailure = () => {
        if (
          !processor.shaderFallbackRouter ||
          typeof processor.shaderFallbackRouter.recordMissingShader !== 'function'
        ) {
          return;
        }
        const failHash = entry.requestedHash || entry.hashHex;
        if (!failHash) {
          return;
        }
        try {
          processor.shaderFallbackRouter.recordMissingShader(
            failHash,
            stageName,
            'compile_failed'
          );
        } catch (_) {
          // Never allow telemetry tracking errors to interrupt shader compilation.
        }
      };

      const maxBytes = this._getMaxWgslCompileBytesForStage(processor, entry.stage);
      const rawCodeLen = typeof entry.code === 'string' ? entry.code.length : 0;
      let code =
        maxBytes > 0 && rawCodeLen > maxBytes
          ? entry.code
          : this._applyRtBvhPreludeIfNeeded(entry.code);
      let codeBytes = typeof code === 'string' ? code.length : 0;

      // Wave-4 (#663, #1077, #2419): Hard WGSL single-shader byte-size cap (default 4 MiB).
      // Permits real un-collapsed 3D compute/graphics shaders (500 KiB - 3 MiB) while still
      // blocking pathologically oversized/corrupt payloads before device.createShaderModule().
      if (maxBytes > 0 && codeBytes > maxBytes) {
        processor._oversizedWgslFallbacks += 1;
        const failHash = entry.requestedHash || entry.hashHex;
        if (failHash) {
          processor._recordOversizedShaderHash(failHash);
        }
        recordCompileFailure();
        if (
          processor.shaderFallbackRouter &&
          typeof processor.shaderFallbackRouter.resolve === 'function' &&
          entry.source !== 'builtin'
        ) {
          const hintProfile = entry.fallbackProfile || processor._defaultFallbackProfile;
          const lookupKey = failHash || this._fnv1a64Hex(`oversized:${stageName}:${id}`);
          const fb = this._callFallbackRouterResolve(
            processor.shaderFallbackRouter,
            lookupKey,
            stageName,
            hintProfile
          );
          if (
            fb &&
            typeof fb.wgsl === 'string' &&
            fb.wgsl.length > 0 &&
            fb.wgsl.length <= maxBytes &&
            fb.source !== 'pack'
          ) {
            const fbCode = this._applyRtBvhPreludeIfNeeded(fb.wgsl);
            if (typeof fbCode === 'string' && fbCode.length > 0 && fbCode.length <= maxBytes) {
              entry.code = fb.wgsl;
              entry.codeLen = fb.wgsl.length;
              entry.isInlineCode = false;
              entry.source = fb.source || 'builtin';
              entry.entryPoint = fb.entryPoint || this._extractWgslEntryPoint(fb.wgsl, entry.stage);
              entry.fallbackProfile = this._normalizeFallbackProfileName(fb.profile || hintProfile);
              entry.oversizedFallback = true;
              processor._recordFallbackProfileUsage(entry.fallbackProfile);
              code = fbCode;
              codeBytes = fbCode.length;
            } else {
              entry.oversizedRejected = true;
              return null;
            }
          } else {
            entry.oversizedRejected = true;
            return null;
          }
        } else {
          entry.oversizedRejected = true;
          return null;
        }
      }

      let module = null;
      let compilationInfoPromise = null;
      const canReuseBuiltinModule =
        entry.source === 'builtin' &&
        !allowDirectThrowOnEmpty &&
        typeof code === 'string' &&
        code.length > 0;
      const builtinCacheKey = canReuseBuiltinModule ? `${entry.stage}:${code}` : null;
      const cachedBuiltin =
        builtinCacheKey !== null ? processor._cachedBuiltinShaderModules.get(builtinCacheKey) || null : null;

      if (cachedBuiltin && cachedBuiltin.module) {
        module = cachedBuiltin.module;
        compilationInfoPromise = cachedBuiltin.compilationInfoPromise || null;
      } else {
        const shaderStallStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
        const shaderStallHash = entry.requestedHash || entry.hashHex || null;
        if (allowDirectThrowOnEmpty && !entry.oversizedFallback) {
          module = processor.device.createShaderModule({ code });
        } else {
          try {
            module = processor.device.createShaderModule({ code });
          } catch (err) {
            if (processor._gpuStallWarnMs > 0) {
              processor._maybeWarnGpuStall('createShaderModule', shaderStallStartMs, shaderStallHash);
            }
            recordCompileFailure();
            if (!entry.oversizedFallback) {
              processor._recordOpValidationError('CreateShaderModule', err);
            }
            return null;
          }
        }
        if (processor._gpuStallWarnMs > 0) {
          processor._maybeWarnGpuStall('createShaderModule', shaderStallStartMs, shaderStallHash);
        }
        // #2419: pipeline compile stalls name the shaders (pack hash + WGSL size) they waited on.
        if (module && typeof module === 'object') {
          try {
            Object.defineProperty(module, '__pg6Shader', {
              value: { hash: shaderStallHash, bytes: codeBytes },
              configurable: true,
            });
          } catch (_) {
            // Non-extensible module objects (test doubles): stall logs show '?'.
          }
        }
        const isPrevalidatedShader =
          entry.source === 'pack' || entry.source === 'builtin' || entry.source === 'fallback';
        const isMegaPackShader =
          entry.source === 'pack' && this._shouldAwaitMegaPackCompilationInfo(processor, codeBytes);
        const shouldInspectCompilationInfo =
          !isPrevalidatedShader ||
          isMegaPackShader ||
          processor._awaitPackShaderCompilationInfo === true ||
          processor._inspectPackShaderCompilationInfo === true ||
          this._awaitPackShaderCompilationInfo === true ||
          this._inspectPackShaderCompilationInfo === true;
        if (shouldInspectCompilationInfo && module && typeof module.getCompilationInfo === 'function') {
          try {
            compilationInfoPromise = Promise.resolve(module.getCompilationInfo()).then(
              (info) => {
                if (processor._gpuStallWarnMs > 0) {
                  const infoMs = processor._getNowMs() - shaderStallStartMs;
                  if (infoMs > processor._gpuStallWarnMs) {
                    processor._logDiagnostic(
                      'warn',
                      `[wgpu_worker] GPU stall: op=shaderCompilationInfo durationMs=${Math.round(infoMs)} id=${id} stage=${stageName} shader=${shaderStallHash || 'inline'} bytes=${codeBytes} frame=${processor.frameCount}`
                    );
                  }
                }
                if (processor._destroyed || !info || !Array.isArray(info.messages)) {
                  return;
                }
                let hadError = false;
                for (let i = 0; i < info.messages.length; i += 1) {
                  const m = info.messages[i];
                  if (m && m.type === 'error') {
                    hadError = true;
                    const loc =
                      typeof m.lineNum === 'number' && m.lineNum > 0 ? ` (line ${m.lineNum})` : '';
                    processor._recordOpValidationError(
                      'CreateShaderModule',
                      `shader ${id}${loc}: ${m.message || 'WGSL compilation error'}`
                    );
                  }
                }
                if (hadError) {
                  recordCompileFailure();
                }
              },
              () => {}
            );
          } catch (_) {
            compilationInfoPromise = null;
            // Non-fatal: ignore compilation info inspection errors on mock devices.
          }
        }
        if (builtinCacheKey !== null && module) {
          if (
            !processor._cachedBuiltinShaderModules.has(builtinCacheKey) &&
            processor._cachedBuiltinShaderModules.size >= MAX_CACHED_BUILTIN_SHADER_MODULES
          ) {
            const oldestKey = processor._cachedBuiltinShaderModules.keys().next().value;
            if (oldestKey !== undefined) {
              processor._cachedBuiltinShaderModules.delete(oldestKey);
            }
          }
          processor._cachedBuiltinShaderModules.set(builtinCacheKey, {
            module,
            compilationInfoPromise,
          });
        }
      }
      entry.module = module;
      entry._compilationInfoPromise = compilationInfoPromise;
      processor._materializedShaderCount += 1;
      if (typeof processor._noteShaderModuleLive === 'function') {
        processor._noteShaderModuleLive(id, entry);
      }
      processor._registerShaderModuleWithPipelineCache(id, entry, code);
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        const byteSize =
          entry.isInlineCode && code === entry.code
            ? Math.max(0, Math.trunc(entry.codeLen || 0))
            : codeBytes;
        processor.resourceRegistry.register('shaderModule', id, module, {
          byteSize,
          label: `shaderModule:${id}`,
        });
      }
      // Retain graphics VS & FS WGSL before >4 KiB metadata compaction so CreateRenderPipeline2 can
      // run VS->PS inter-stage compatibility patching and fragment output location inspection even
      // in ranged shader-pack mode (strictly LRU-bounded for #1077 memory hygiene).
      if (
        (entry.stage === SHADER_STAGE.VERTEX || entry.stage === SHADER_STAGE.FRAGMENT) &&
        typeof code === 'string' &&
        code.length > 0
      ) {
        this._retainGraphicsInterstageCode(processor, id, entry, code);
      }
      // Capture full static reachable @group(0..3) bindings + exact struct/array minBindingSize
      // BEFORE >2 KiB metadata compaction strips struct definitions and function bodies (#2419, #663).
      if (
        entry.source !== 'builtin' &&
        typeof code === 'string' &&
        code.length > 0 &&
        code.trim() !== '@group(0) // compacted'
      ) {
        let bgCodec =
          (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupPacketCodec) ||
          this._cachedBindGroupPacketCodec ||
          null;
        if (!bgCodec && typeof require === 'function') {
          try {
            bgCodec = require('./bind_group_packet_codec.js');
            this._cachedBindGroupPacketCodec = bgCodec;
          } catch (_) {
            bgCodec = null;
          }
        }
        if (bgCodec && typeof bgCodec.parseWgslStaticReachableBindings === 'function') {
          const stageName = this._stageCodeToName(entry.stage);
          try {
            entry._parsedWgslBindings = bgCodec.parseWgslStaticReachableBindings(
              code,
              stageName || null,
              entry.entryPoint || null
            );
          } catch (_) {
            // Non-fatal: downstream can fall back to reflection/code parsing.
          }
        }
      }
      // #1077: Release full WGSL text after GPUShaderModule compilation, retaining only a compact
      // metadata stub (@group(0..3) bindings + stage entry points) for downstream pipeline creation.
      if (
        entry.source !== 'builtin' &&
        typeof entry.code === 'string' &&
        entry.code.length > this._compactWgslThresholdChars
      ) {
        entry.code = this._compactWgslForMetadata(entry.code);
        entry._wasCompacted = true;
      }
      return entry;
    }

    _retainGraphicsInterstageCode(processor, id, entry, code) {
      if (!entry || typeof code !== 'string' || code.length === 0) return;
      if (entry.stage === SHADER_STAGE.FRAGMENT) {
        const pipeCodec =
          (typeof globalThis !== 'undefined' && globalThis.PlayGta6PipelinePacketCodec) || null;
        if (pipeCodec && typeof pipeCodec.parseWgslFragmentOutputLocations === 'function') {
          const parsedOuts = pipeCodec.parseWgslFragmentOutputLocations(code, entry.entryPoint || null);
          if (parsedOuts instanceof Set) {
            entry._fragmentOutputLocations = parsedOuts;
          }
        }
        // #1077 / #2085: fragment stages that declare FSSM `ps_inputs` inter-stage reflection keep
        // their full WGSL outside the LRU so CreateRenderPipeline2 can always apply the
        // SPI_PS_INPUT_CNTL `@location` remap after post-compile metadata compaction.
        if (processor.reflectionRegistry) {
          const refl =
            typeof processor._resolveShaderReflection === 'function'
              ? processor._resolveShaderReflection(id, entry, 'fragment')
              : null;
          const psInputs =
            refl &&
            (Array.isArray(refl.psInputs)
              ? refl.psInputs
              : Array.isArray(refl.ps_inputs)
                ? refl.ps_inputs
                : null);
          if (psInputs && psInputs.length > 0) {
            this._releaseGraphicsInterstageCode(processor, id);
            entry._interstageCode = code;
            return;
          }
        }
      }
      // Small shaders are not compacted by _compactWgslForMetadata, so entry.code already holds the
      // full text; still expose _interstageCode only when compaction will strip entry.code or when
      // code differs from entry.code (e.g. RT BVH prelude), bounded by a 24 MiB / 1024-entry LRU.
      const willCompact =
        entry.source !== 'builtin' &&
        typeof entry.code === 'string' &&
        entry.code.length > this._compactWgslThresholdChars;
      if (!willCompact && entry.code === code) {
        entry._interstageCode = code;
        return;
      }
      const MAX_INTERSTAGE_CODE_BYTES = 24 * 1024 * 1024;
      const MAX_INTERSTAGE_CODE_ENTRIES = 1024;
      const byteLen = code.length;
      if (byteLen > MAX_INTERSTAGE_CODE_BYTES) return;
      if (!processor._interstageCodeLru) {
        processor._interstageCodeLru = new Map();
        processor._interstageCodeBytes = 0;
      }
      const lru = processor._interstageCodeLru;
      const prev = lru.get(id);
      if (prev) {
        lru.delete(id);
        processor._interstageCodeBytes = Math.max(0, (processor._interstageCodeBytes || 0) - prev.bytes);
      }
      while (
        lru.size > 0 &&
        (lru.size >= MAX_INTERSTAGE_CODE_ENTRIES ||
          (processor._interstageCodeBytes || 0) + byteLen > MAX_INTERSTAGE_CODE_BYTES)
      ) {
        const oldestId = lru.keys().next().value;
        if (oldestId === undefined) break;
        const oldest = lru.get(oldestId);
        lru.delete(oldestId);
        if (oldest) {
          processor._interstageCodeBytes = Math.max(
            0,
            (processor._interstageCodeBytes || 0) - oldest.bytes
          );
          if (oldest.entry && oldest.entry._interstageCode) {
            oldest.entry._interstageCode = null;
          }
        }
      }
      entry._interstageCode = code;
      lru.set(id, { entry, bytes: byteLen });
      processor._interstageCodeBytes = (processor._interstageCodeBytes || 0) + byteLen;
    }

    _releaseGraphicsInterstageCode(processor, id) {
      if (!processor || !processor._interstageCodeLru) return;
      const prev = processor._interstageCodeLru.get(id);
      if (!prev) return;
      processor._interstageCodeLru.delete(id);
      processor._interstageCodeBytes = Math.max(0, (processor._interstageCodeBytes || 0) - prev.bytes);
      if (prev.entry) {
        prev.entry._interstageCode = null;
      }
    }

    triggerLazyRangedShaderResolve(processor, id, entry) {
      if (!entry || !entry.lazyRanged) {
        return null;
      }
      const lazy = entry.lazyRanged;
      entry.lazyRanged = null;
      processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
      if (processor._shaderModuleGenerations.get(id) !== lazy.shaderGen) {
        return null;
      }
      return processor._scheduleRangedShaderResolve(
        id,
        lazy.stage,
        lazy.lookupHashHex,
        lazy.shaderGen,
        lazy.packCache,
        lazy.lookupKey
      );
    }

    /**
     * W106: return the shader module entry for `id`, materializing the underlying GPUShaderModule
     * on first pipeline reference when `lazyShaderCompile` is enabled.
     */
    ensureShaderModule(processor, id) {
      const entry = processor.shaderModules.get(id);
      if (!entry) {
        return null;
      }
      if (entry.module) {
        if (typeof processor._noteShaderModuleLive === 'function') {
          processor._noteShaderModuleLive(id, entry);
        }
        return entry;
      }
      if (entry.lazyRanged) {
        processor._triggerLazyRangedShaderResolve(id, entry);
        return null;
      }
      if (entry.pendingRanged || entry.oversizedRejected) {
        return null;
      }
      if (entry._evictedByLru === true && typeof processor._rematerializeEvictedShaderEntry === 'function') {
        return processor._rematerializeEvictedShaderEntry(id, entry);
      }
      return processor._compileShaderModuleEntry(id, entry, false);
    }

    /**
     * W136: await settlement of all currently in-flight ranged shader fetches and queued compiles.
     */
    async flushPendingRangedShaders(processor) {
      while (processor._inFlightRangedShaders.size > 0) {
        const pending = Array.from(processor._inFlightRangedShaders.values(), (r) => r.promise).filter(Boolean);
        if (pending.length === 0) {
          break;
        }
        await Promise.allSettled(pending);
      }
    }

    isRangedShaderPending(processor, shaderId) {
      if (!shaderId) {
        return false;
      }
      if (processor._inFlightRangedShaders.has(shaderId)) {
        return true;
      }
      const entry = processor.shaderModules.get(shaderId);
      return Boolean(entry && entry.pendingRanged === true);
    }

    copyPacketPayload(view, payloadOffset, payloadBytes) {
      const raw = new Uint8Array(view.buffer, view.byteOffset + payloadOffset, payloadBytes);
      return raw.slice();
    }

    _isCompileOnFirstUse(processor) {
      return Boolean(
        processor &&
          processor.asyncPipelineCache &&
          processor.asyncPipelineCache._compileOnFirstUse === true
      );
    }

    _materializePendingRangedPipeline(processor, rec) {
      const view = new DataView(rec.payload.buffer, rec.payload.byteOffset, rec.payload.byteLength);
      if (rec.opcode === OPCODES.CREATE_RENDER_PIPELINE) {
        processor._handleCreateRenderPipeline(view, 0);
      } else if (rec.opcode === OPCODES.CREATE_COMPUTE_PIPELINE) {
        processor._handleCreateComputePipeline(view, 0);
      } else if (
        rec.opcode === OPCODES.CREATE_RENDER_PIPELINE2 ||
        rec.opcode === OPCODES.CREATE_COMPUTE_PIPELINE2
      ) {
        processor._dispatchExtensionPacket(rec.opcode, view, 0, rec.payload.byteLength);
      }
      if (rec.promotedDemand === true && processor.asyncPipelineCache) {
        const targetKind =
          rec.kind === 'compute' || rec.kind === 'compute2' ? 'compute' : 'render';
        if (typeof processor.asyncPipelineCache.promoteOnDraw === 'function') {
          processor.asyncPipelineCache.promoteOnDraw(rec.id, targetKind);
        } else if (typeof processor.asyncPipelineCache.promote === 'function') {
          processor.asyncPipelineCache.promote(rec.id, 'critical', targetKind);
        }
      }
    }

    promotePendingRangedPipeline(processor, pipelineId) {
      const pendingMap = processor && processor._pendingRangedPipelines;
      if (!pendingMap) {
        return false;
      }
      const rec = pendingMap.get(pipelineId) || null;
      if (!rec) {
        return false;
      }
      if (rec.deviceGeneration !== processor._deviceGeneration) {
        pendingMap.delete(pipelineId);
        return false;
      }
      const firstPromotion = rec.promotedDemand !== true;
      rec.promotedDemand = true;
      const sids = rec.shaderIds;
      if (Array.isArray(sids) && sids.length > 0) {
        if (processor.shaderModules && typeof processor._triggerLazyRangedShaderResolve === 'function') {
          for (let i = 0; i < sids.length; i += 1) {
            const sid = sids[i];
            const entry = processor.shaderModules.get(sid);
            if (entry && entry.lazyRanged) {
              processor._triggerLazyRangedShaderResolve(sid, entry);
            }
          }
        }
        if (firstPromotion) {
          const q = processor._rangedShaderCompileQueue;
          if (Array.isArray(q) && q.length > 0) {
            for (let i = 0; i < q.length; i += 1) {
              const job = q[i];
              if (job && job.shaderId !== undefined && sids.includes(job.shaderId)) {
                job.demandPromoted = true;
              }
            }
          }
        }
      }
      if (
        this._isCompileOnFirstUse(processor) &&
        !processor._destroyed &&
        !processor._deviceLost &&
        !processor._deviceRecovering &&
        processor.device &&
        Array.isArray(sids) &&
        sids.length > 0
      ) {
        let stillPending = false;
        let allShadersReady = true;
        let anyShaderFailed = false;
        for (let i = 0; i < sids.length; i += 1) {
          const sid = sids[i];
          if (processor._isRangedShaderPending(sid)) {
            stillPending = true;
            allShadersReady = false;
            break;
          }
          const entry = processor.shaderModules ? processor.shaderModules.get(sid) : null;
          if (!entry || entry.pendingRanged || entry.lazyRanged) {
            allShadersReady = false;
          } else if (entry.rangedFailed || entry.oversizedRejected) {
            allShadersReady = false;
            anyShaderFailed = true;
          }
        }
        if (!stillPending) {
          if (allShadersReady) {
            pendingMap.delete(pipelineId);
            this._materializePendingRangedPipeline(processor, rec);
          } else if (anyShaderFailed) {
            pendingMap.delete(pipelineId);
          }
        }
      }
      return firstPromotion;
    }

    registerPendingRangedPipeline(processor, id, kind, opcode, shaderIds, view, payloadOffset, payloadBytes) {
      const deferUntilFirstUse = this._isCompileOnFirstUse(processor);
      const uniqueShaderIds = [];
      let anyPending = false;
      let deferredOnly = false;
      for (let i = 0; i < shaderIds.length; i += 1) {
        const sid = shaderIds[i];
        if (!sid) {
          continue;
        }
        if (!uniqueShaderIds.includes(sid)) {
          uniqueShaderIds.push(sid);
        }
        const entry = processor.shaderModules.get(sid);
        if (entry && entry.lazyRanged && !deferUntilFirstUse) {
          processor._triggerLazyRangedShaderResolve(sid, entry);
        }
        const sidPending = processor._isRangedShaderPending(sid);
        if (sidPending) {
          anyPending = true;
        }
        if (
          (entry && entry.pendingRanged === true) ||
          (sidPending && (!entry || entry.rangedFailed === true || (!entry.module && !entry.code)))
        ) {
          deferredOnly = true;
        }
      }
      if (!anyPending) {
        processor._pendingRangedPipelines.delete(id);
        return { pending: false, deferredOnly: false };
      }
      const maxPending =
        deferUntilFirstUse &&
        processor._maxPendingRangedPipelines === DEFAULT_MAX_PENDING_RANGED_PIPELINES
          ? DEFAULT_COMPILE_ON_FIRST_USE_MAX_PENDING_RANGED_PIPELINES
          : processor._maxPendingRangedPipelines;
      if (
        !processor._pendingRangedPipelines.has(id) &&
        processor._pendingRangedPipelines.size >= maxPending
      ) {
        const oldestId = processor._pendingRangedPipelines.keys().next().value;
        if (oldestId !== undefined) {
          processor._pendingRangedPipelines.delete(oldestId);
        }
      }
      processor._pendingRangedPipelines.set(id, {
        id,
        kind,
        opcode,
        shaderIds: uniqueShaderIds,
        payload: processor._copyPacketPayload(view, payloadOffset, payloadBytes),
        deviceGeneration: processor._deviceGeneration,
        deferredOnly,
        hadReadyShader: false,
      });
      return { pending: true, deferredOnly };
    }

    onRangedShaderSettled(processor, shaderId, succeeded) {
      if (processor._destroyed || processor._deviceLost || processor._deviceRecovering || !processor.device) {
        return;
      }
      if (processor._pendingRangedPipelines.size === 0) {
        return;
      }
      const deferUntilFirstUse = this._isCompileOnFirstUse(processor);
      const readyToBuild = [];
      for (const [pipeId, rec] of processor._pendingRangedPipelines.entries()) {
        if (!rec || rec.deviceGeneration !== processor._deviceGeneration) {
          processor._pendingRangedPipelines.delete(pipeId);
          continue;
        }
        if (!rec.shaderIds.includes(shaderId)) {
          continue;
        }
        if (succeeded) {
          rec.hadReadyShader = true;
        }
        if (deferUntilFirstUse && rec.promotedDemand !== true) {
          continue;
        }
        let stillPending = false;
        for (let i = 0; i < rec.shaderIds.length; i += 1) {
          if (processor._isRangedShaderPending(rec.shaderIds[i])) {
            stillPending = true;
            break;
          }
        }
        if (!stillPending) {
          processor._pendingRangedPipelines.delete(pipeId);
          if (rec.hadReadyShader) {
            readyToBuild.push(rec);
          }
        }
      }

      for (let i = 0; i < readyToBuild.length; i += 1) {
        const rec = readyToBuild[i];
        if (processor._destroyed || processor._deviceLost || processor._deviceRecovering || !processor.device) {
          break;
        }
        if (rec.deviceGeneration !== processor._deviceGeneration) {
          continue;
        }
        let allShadersReady = true;
        for (let j = 0; j < rec.shaderIds.length; j += 1) {
          const entry = processor.shaderModules.get(rec.shaderIds[j]);
          if (!entry || entry.pendingRanged || entry.rangedFailed || entry.oversizedRejected) {
            allShadersReady = false;
            break;
          }
        }
        if (!allShadersReady) {
          // #2419: building an earlier pipeline of this batch can LRU-evict a shader this one
          // needs; eviction re-arms it as lazy/pending ranged. Re-queue instead of dropping the
          // pipeline (it would never be rebuilt: draws then hit "render pipeline N not found").
          let requeue = false;
          for (let j = 0; j < rec.shaderIds.length; j += 1) {
            const sid = rec.shaderIds[j];
            const entry = processor.shaderModules.get(sid);
            if (entry && entry.lazyRanged) {
              processor._triggerLazyRangedShaderResolve(sid, entry);
            }
            if (processor._isRangedShaderPending(sid)) {
              requeue = true;
            }
          }
          if (requeue) {
            processor._pendingRangedPipelines.set(rec.id, rec);
          }
          continue;
        }
        this._materializePendingRangedPipeline(processor, rec);
      }
    }

    invalidatePipelinesReferencingShader(processor, shaderId) {
      for (const [pipeId, pipeMeta] of processor._pipelineMeta.entries()) {
        if (pipeMeta && (pipeMeta.vsShaderId === shaderId || pipeMeta.fsShaderId === shaderId)) {
          processor._invalidateSpecializedPipelinesFor(pipeId);
        }
      }
    }

    scheduleRangedShaderResolve(processor, id, stage, lookupHashHex, shaderGen, packCache, lookupKey) {
      const existing = processor._inFlightRangedShaders.get(id);
      if (
        existing &&
        existing.hashHex === lookupHashHex &&
        existing.stage === stage &&
        existing.deviceGeneration === processor._deviceGeneration &&
        existing.packCache === packCache
      ) {
        existing.gen = shaderGen;
        return existing.promise;
      }

      const deviceGeneration = processor._deviceGeneration;
      const record = {
        id,
        stage,
        hashHex: lookupHashHex,
        gen: shaderGen,
        deviceGeneration,
        packCache,
        promise: null,
      };
      processor._inFlightRangedShaders.set(id, record);
      processor._rangedShaderFetches += 1;

      const isStillCurrent = () =>
        !processor._destroyed &&
        !processor._deviceLost &&
        !processor._deviceRecovering &&
        Boolean(processor.device) &&
        processor._deviceGeneration === deviceGeneration &&
        processor._shaderModuleGenerations.get(id) === record.gen;

      const cleanup = () => {
        if (processor._inFlightRangedShaders.get(id) === record) {
          processor._inFlightRangedShaders.delete(id);
        }
      };

      const stageName = this._stageCodeToName(stage) || 'vertex';

      const recordRangedPackHit = () => {
        if (
          processor.shaderFallbackRouter &&
          typeof processor.shaderFallbackRouter.recordPackHit === 'function'
        ) {
          try {
            processor.shaderFallbackRouter.recordPackHit(lookupHashHex, stageName);
          } catch (_) {
            // Never allow telemetry tracking errors to interrupt shader resolution.
          }
        }
      };

      const failCurrent = (errMsg) => {
        const cur = processor.shaderModules.get(id);
        if (cur && cur.lazyRanged) {
          cur.lazyRanged = null;
          processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
        }
        if (cur && cur.pendingRanged) {
          cur.pendingRanged = false;
          cur.rangedFailed = true;
          if (
            !cur.module &&
            cur.source !== 'pack' &&
            cur.source !== 'builtin' &&
            cur.source !== 'fallback'
          ) {
            processor.shaderModules.delete(id);
          }
        }
        processor._rangedShaderErrors += 1;
        if (errMsg !== undefined && errMsg !== null) {
          processor._recordOpValidationError('CreateShaderModule', errMsg);
          if (
            processor.shaderFallbackRouter &&
            typeof processor.shaderFallbackRouter.recordMissingShader === 'function' &&
            lookupHashHex
          ) {
            try {
              processor.shaderFallbackRouter.recordMissingShader(lookupHashHex, stageName, 'not_in_pack');
            } catch (_) {
              // Never allow telemetry tracking errors to interrupt shader resolution.
            }
          }
        }
        processor._onRangedShaderSettled(id, false);
      };

      const commitCompiledEntry = (compiled) => {
        const prev = processor.shaderModules.get(id);
        if (prev && prev.lazyRanged) {
          prev.lazyRanged = null;
          processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
        }
        processor.shaderModules.set(id, compiled);
        processor._shaderModuleGenerations.set(id, ++processor._nextShaderModuleGen);
        processor._invalidatePipelinesReferencingShader(id);
        processor._rangedShaderReady += 1;
        if (compiled && compiled.source === 'pack') {
          recordRangedPackHit();
        }
        processor._onRangedShaderSettled(id, true);
        return compiled;
      };

      let fetchPromise;
      try {
        fetchPromise = Promise.resolve(packCache.getWgslAsync(lookupKey));
      } catch (err) {
        cleanup();
        if (isStillCurrent()) {
          failCurrent(err);
        }
        return Promise.resolve(null);
      }

      const settledPromise = fetchPromise
        .then(
          (rawResult) => {
            if (!isStillCurrent()) {
              cleanup();
              return null;
            }
            const hit = this._unwrapPackLookupResult(rawResult);
            const wgsl = hit && typeof hit.wgsl === 'string' ? hit.wgsl : null;
            if (!wgsl || wgsl.length === 0) {
              cleanup();
              failCurrent(`shader ${id}: ranged WGSL fetch for ${lookupHashHex} returned empty payload`);
              return null;
            }
            let metaEntryPoint = hit && hit.entryPoint ? hit.entryPoint : null;
            if (!metaEntryPoint && typeof packCache.getShaderMetadata === 'function') {
              try {
                const meta = packCache.getShaderMetadata(lookupKey);
                if (meta && typeof meta.entryPoint === 'string' && meta.entryPoint.length > 0) {
                  metaEntryPoint = meta.entryPoint;
                }
              } catch (_) {
                // Optional metadata lookup failure is non-fatal.
              }
            }
            const realEntry = {
              module: null,
              stage,
              code: wgsl,
              codeLen: wgsl.length,
              isInlineCode: false,
              hashHex: lookupHashHex,
              entryPoint: metaEntryPoint || this._extractWgslEntryPoint(wgsl, stage),
              source: 'pack',
              requestedHash: lookupHashHex,
              resolvedHash: lookupHashHex,
              fallbackProfile: null,
              _rangedPackRef: { packCache, lookupKey, lookupHashHex },
            };
            // Wave-5 (#663, #1077): Quarantine oversized ranged WGSL immediately BEFORE ever
            // entering _rangedShaderCompileQueue or calling device.createShaderModule().
            const maxBytes = this._getMaxWgslCompileBytesForStage(processor, stage);
            if (maxBytes > 0 && wgsl.length > maxBytes) {
              const compiled = processor._compileShaderModuleEntry(id, realEntry, false);
              cleanup();
              if (!isStillCurrent()) {
                return null;
              }
              if (!compiled) {
                if (realEntry.oversizedRejected) {
                  const cur = processor.shaderModules.get(id);
                  if (cur && cur.pendingRanged) {
                    cur.pendingRanged = false;
                    cur.oversizedRejected = true;
                  }
                  processor._onRangedShaderSettled(id, false);
                  return null;
                }
                failCurrent(null);
                return null;
              }
              return commitCompiledEntry(compiled);
            }
            return processor._enqueueRangedShaderCompile(
              () => {
                if (!isStillCurrent()) {
                  cleanup();
                  return null;
                }
                const compiled = processor._compileShaderModuleEntry(id, realEntry, false);
                const isPrevalidated = Boolean(
                  compiled &&
                    (compiled.source === 'pack' ||
                      compiled.source === 'builtin' ||
                      compiled.source === 'fallback')
                );
                const isMegaPackShader =
                  compiled &&
                  compiled.source === 'pack' &&
                  this._shouldAwaitMegaPackCompilationInfo(processor, wgsl.length);
                const awaitCompileInfo = Boolean(
                  compiled &&
                    compiled._compilationInfoPromise &&
                    (!isPrevalidated ||
                      isMegaPackShader ||
                      processor._awaitPackShaderCompilationInfo === true ||
                      this._awaitPackShaderCompilationInfo === true)
                );
                return {
                  compilationPromise: awaitCompileInfo ? compiled._compilationInfoPromise : null,
                  finalize: () => {
                    cleanup();
                    if (!isStillCurrent()) {
                      return null;
                    }
                    if (!compiled) {
                      if (realEntry.oversizedRejected) {
                        const cur = processor.shaderModules.get(id);
                        if (cur && cur.pendingRanged) {
                          cur.pendingRanged = false;
                          cur.oversizedRejected = true;
                        }
                        processor._onRangedShaderSettled(id, false);
                        return null;
                      }
                      failCurrent(null);
                      return null;
                    }
                    return commitCompiledEntry(compiled);
                  },
                };
              },
              { shaderId: id, stage, byteLength: wgsl.length }
            );
          },
          (err) => {
            cleanup();
            if (
              !processor._destroyed &&
              processor._deviceGeneration === deviceGeneration &&
              processor._shaderModuleGenerations.get(id) === record.gen
            ) {
              failCurrent(err);
            }
            return null;
          }
        )
        .then(
          (res) => {
            cleanup();
            return res;
          },
          () => {
            cleanup();
            return null;
          }
        );

      record.promise = settledPromise;
      return settledPromise;
    }

    handleCreateShaderModule(processor, view, payloadOffset, payloadBytes) {
      const id = view.getUint32(payloadOffset, true);
      const stage = view.getUint32(payloadOffset + 4, true);
      const codeLen = view.getUint32(payloadOffset + 8, true);
      if (16 + codeLen > payloadBytes) {
        processor._recordOpValidationError(
          'CreateShaderModule',
          `shader ${id}: truncated payload (${payloadBytes}B < ${16 + codeLen}B)`
        );
        return;
      }

      const rawBytes = new Uint8Array(view.buffer, view.byteOffset + payloadOffset + 16, codeLen);
      const isShared = typeof SharedArrayBuffer !== 'undefined' && view.buffer instanceof SharedArrayBuffer;
      const rawCode = processor._decoder.decode(isShared ? rawBytes.slice() : rawBytes);
      const trimmed = rawCode.trim();
      const hashOnlyHex = this._parseHashOnlyShaderPayload(trimmed);

      const prevShaderEntry = processor.shaderModules.get(id);
      this._releaseGraphicsInterstageCode(processor, id);
      if (processor._shaderModuleLru) {
        processor._shaderModuleLru.delete(id);
      }
      if (prevShaderEntry && prevShaderEntry.lazyRanged) {
        prevShaderEntry.lazyRanged = null;
        processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
      }

      const shaderGen = ++processor._nextShaderModuleGen;
      processor._shaderModuleGenerations.set(id, shaderGen);

      const resolved = processor._resolveShaderPayload(id, stage, rawCode, trimmed, hashOnlyHex);

      // W136: On sync miss for a hash lookup, check whether a ranged pack cache indexes this hash
      // and supports on-demand HTTP 206 Range resolution via `getWgslAsync(hash)`.
      let rangedPackCache = null;
      let rangedLookupKey = null;
      const isQuarantinedOversized =
        resolved.lookupHashHex !== null && processor._oversizedShaderHashes.has(resolved.lookupHashHex);
      if (resolved.source !== 'pack' && resolved.lookupHashHex !== null && !isQuarantinedOversized) {
        const candidatePackCache =
          processor.wgslPackCache ||
          (processor.shaderFallbackRouter && processor.shaderFallbackRouter._packLoader) ||
          null;
        if (candidatePackCache && typeof candidatePackCache.getWgslAsync === 'function') {
          const alreadyInMemory =
            processor.shaderFallbackRouter &&
            processor.shaderFallbackRouter._packLoader !== candidatePackCache
              ? this._lookupFromPackCache(candidatePackCache, resolved.lookupHashHex)
              : null;
          if (!alreadyInMemory) {
            const hasCheck = this._resolvePackCacheHasKey(candidatePackCache, resolved.lookupHashHex);
            if (hasCheck.matched) {
              rangedPackCache = candidatePackCache;
              rangedLookupKey = hasCheck.key;
            }
          }
        }
      }

      const wasInFlightRanged = processor._inFlightRangedShaders.has(id);
      const stageMaxWgslBytes = this._getMaxWgslCompileBytesForStage(processor, stage);
      if (rangedPackCache && stageMaxWgslBytes > 0 && typeof rangedPackCache.getShaderMetadata === 'function') {
        let rangedKnownBytes = null;
        try {
          const meta = rangedPackCache.getShaderMetadata(rangedLookupKey);
          if (meta && typeof meta.length === 'number' && Number.isFinite(meta.length) && meta.length > 0) {
            rangedKnownBytes = meta.length;
          }
        } catch (_) {
          // Optional metadata lookup failure is non-fatal.
        }
        if (rangedKnownBytes !== null && rangedKnownBytes > stageMaxWgslBytes) {
          // Wave-5 (#663, #1077): Quarantine oversized ranged shaders immediately from index metadata
          // BEFORE HTTP 206 fetch, _rangedShaderCompileQueue, or device.createShaderModule().
          processor._inFlightRangedShaders.delete(id);
          processor._oversizedWgslFallbacks += 1;
          if (resolved.lookupHashHex) {
            processor._recordOversizedShaderHash(resolved.lookupHashHex);
          }
          if (
            processor.shaderFallbackRouter &&
            typeof processor.shaderFallbackRouter.recordMissingShader === 'function' &&
            resolved.lookupHashHex
          ) {
            try {
              processor.shaderFallbackRouter.recordMissingShader(
                resolved.lookupHashHex,
                this._stageCodeToName(stage) || 'vertex',
                'compile_failed'
              );
            } catch (_) {
              // Never allow telemetry tracking errors to interrupt shader compilation.
            }
          }
          if (
            processor.shaderFallbackRouter &&
            resolved.source === 'builtin' &&
            typeof resolved.code === 'string' &&
            resolved.code.length > 0 &&
            resolved.code.length <= stageMaxWgslBytes
          ) {
            const fbEntry = {
              module: null,
              stage,
              code: resolved.code,
              codeLen: resolved.code.length,
              isInlineCode: false,
              hashHex: resolved.hashHex,
              entryPoint: resolved.entryPoint,
              source: resolved.source,
              requestedHash: resolved.requestedHash,
              resolvedHash: resolved.resolvedHash,
              fallbackProfile: resolved.fallbackProfile,
              oversizedFallback: true,
            };
            const compiledFb = processor._compileShaderModuleEntry(id, fbEntry, false);
            if (compiledFb) {
              processor.shaderModules.set(id, compiledFb);
            }
            if (wasInFlightRanged || processor._pendingRangedPipelines.size > 0) {
              processor._onRangedShaderSettled(id, Boolean(compiledFb));
            }
            return;
          }
          if (wasInFlightRanged) {
            processor.shaderModules.delete(id);
          }
          if (wasInFlightRanged || processor._pendingRangedPipelines.size > 0) {
            processor._onRangedShaderSettled(id, false);
          }
          return;
        }
      }
      if (!rangedPackCache) {
        processor._inFlightRangedShaders.delete(id);
      }

      const entry = {
        module: null,
        stage,
        code: resolved.code,
        codeLen,
        isInlineCode: resolved.code === rawCode,
        hashHex: resolved.hashHex,
        entryPoint: resolved.entryPoint,
        source: resolved.source,
        requestedHash: resolved.requestedHash,
        resolvedHash: resolved.resolvedHash,
        fallbackProfile: resolved.fallbackProfile,
      };

      // Wave-4 (#663, #1077): Defer throwaway builtin fallback shader & pipeline compilation when
      // a ranged shader-pack index match exists so we compile 1 real pipeline instead of 2 per PSO.
      if (
        rangedPackCache &&
        (processor.shaderFallbackRouter === null || processor._deferRangedFallbackPipelines)
      ) {
        entry.pendingRanged = true;
        if (processor._lazyRangedShaderCompile) {
          processor._inFlightRangedShaders.delete(id);
          entry.lazyRanged = {
            stage,
            lookupHashHex: resolved.lookupHashHex,
            shaderGen,
            packCache: rangedPackCache,
            lookupKey: rangedLookupKey,
          };
          processor._deferredShaderCount += 1;
          processor._liveDeferredRangedShaderCount += 1;
          processor.shaderModules.set(id, entry);
          if (processor._pendingRangedPipelines.size > 0) {
            const deferUntilFirstUse = this._isCompileOnFirstUse(processor);
            for (const rec of processor._pendingRangedPipelines.values()) {
              if (
                rec &&
                (!deferUntilFirstUse || rec.promotedDemand === true) &&
                Array.isArray(rec.shaderIds) &&
                rec.shaderIds.includes(id)
              ) {
                processor._triggerLazyRangedShaderResolve(id, entry);
                break;
              }
            }
          }
          return;
        }
        processor.shaderModules.set(id, entry);
        processor._scheduleRangedShaderResolve(
          id,
          stage,
          resolved.lookupHashHex,
          shaderGen,
          rangedPackCache,
          rangedLookupKey
        );
        return;
      }

      const isEntryOversized =
        stageMaxWgslBytes > 0 &&
        typeof entry.code === 'string' &&
        entry.code.length > stageMaxWgslBytes;
      const shouldDefer =
        !isEntryOversized &&
        (processor._lazyShaderCompile === true ||
          (processor._lazyShaderCompile === 'pack' && entry.source === 'pack'));
      if (shouldDefer) {
        processor._deferredShaderCount += 1;
        processor.shaderModules.set(id, entry);
        if (rangedPackCache) {
          processor._scheduleRangedShaderResolve(
            id,
            stage,
            resolved.lookupHashHex,
            shaderGen,
            rangedPackCache,
            rangedLookupKey
          );
        } else if (wasInFlightRanged || processor._pendingRangedPipelines.size > 0) {
          processor._onRangedShaderSettled(id, true);
        }
        return;
      }

      const allowDirectThrowOnEmpty =
        processor.shaderFallbackRouter === null &&
        !processor._captureValidationErrors &&
        processor._validationErrorCallbacks.size === 0 &&
        trimmed.length === 0;
      const compiled = processor._compileShaderModuleEntry(id, entry, allowDirectThrowOnEmpty);
      if (compiled) {
        processor.shaderModules.set(id, compiled);
      }
      if (rangedPackCache) {
        processor._scheduleRangedShaderResolve(
          id,
          stage,
          resolved.lookupHashHex,
          shaderGen,
          rangedPackCache,
          rangedLookupKey
        );
      } else if (wasInFlightRanged || processor._pendingRangedPipelines.size > 0) {
        processor._onRangedShaderSettled(id, Boolean(compiled));
      }
    }

    handleCreateRenderPipeline(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const vsShaderId = view.getUint32(payloadOffset + 4, true);
      const fsShaderId = view.getUint32(payloadOffset + 8, true);
      const vertexStride = view.getUint32(payloadOffset + 12, true);
      const topologyCode = view.getUint32(payloadOffset + 16, true);
      // Reserved pipeline flags at payloadOffset + 20 for future blend/depth state.

      const pendingRanged = processor._registerPendingRangedPipeline(
        id,
        'render',
        OPCODES.CREATE_RENDER_PIPELINE,
        fsShaderId !== 0 ? [vsShaderId, fsShaderId] : [vsShaderId],
        view,
        payloadOffset,
        24
      );
      if (pendingRanged.deferredOnly) {
        return;
      }

      const vsEntry = processor.ensureShaderModule(vsShaderId);
      if (!vsEntry) {
        processor._recordOpValidationError(
          'CreateRenderPipeline',
          `pipeline ${id}: unknown vertex shader module ${vsShaderId}`
        );
        return;
      }
      const fsEntry = fsShaderId !== 0 ? processor.ensureShaderModule(fsShaderId) : null;
      if (fsShaderId !== 0 && !fsEntry) {
        processor._recordOpValidationError(
          'CreateRenderPipeline',
          `pipeline ${id}: unknown fragment shader module ${fsShaderId}`
        );
        return;
      }

      const isFallback = Boolean(
        (vsEntry && vsEntry.source === 'builtin') || (fsEntry && fsEntry.source === 'builtin')
      );
      const usesFallbackShader = Boolean(
        (vsEntry && (vsEntry.source === 'builtin' || vsEntry.source === 'fallback')) ||
          (fsEntry && (fsEntry.source === 'builtin' || fsEntry.source === 'fallback'))
      );
      const isRealPack = Boolean(
        vsEntry && vsEntry.source === 'pack' && (fsShaderId === 0 || (fsEntry && fsEntry.source === 'pack'))
      );
      const expectsGroup0 = Boolean(
        this._wgslDeclaresGroup0(vsEntry && vsEntry.code) || this._wgslDeclaresGroup0(fsEntry && fsEntry.code)
      );
      const effectiveFallbackProfile =
        vsEntry && vsEntry.fallbackProfile && vsEntry.fallbackProfile !== this._fallbackProfile.DEFAULT
          ? vsEntry.fallbackProfile
          : fsEntry && fsEntry.fallbackProfile && fsEntry.fallbackProfile !== this._fallbackProfile.DEFAULT
            ? fsEntry.fallbackProfile
            : isFallback
              ? this._fallbackProfile.DEFAULT
              : null;

      const vsRefl = processor._resolveShaderReflection(vsShaderId, vsEntry, 'vertex');
      const fsRefl = fsEntry ? processor._resolveShaderReflection(fsShaderId, fsEntry, 'fragment') : null;
      if (processor.pipelineCache && typeof processor.pipelineCache.registerShaderModuleReflection === 'function') {
        if (vsRefl && vsEntry && vsEntry.module) {
          try {
            processor.pipelineCache.registerShaderModuleReflection(vsEntry.module, vsRefl);
          } catch (_) {
            // Non-fatal: ignore custom mock registration errors.
          }
        }
        if (fsRefl && fsEntry && fsEntry.module) {
          try {
            processor.pipelineCache.registerShaderModuleReflection(fsEntry.module, fsRefl);
          } catch (_) {
            // Non-fatal: ignore custom mock registration errors.
          }
        }
      }
      const matchedRefls = [];
      if (vsRefl) matchedRefls.push(vsRefl);
      if (fsRefl) matchedRefls.push(fsRefl);

      const reflected = processor._buildReflectedPipelineLayout(matchedRefls, `render-pipeline-${id}`);
      if (reflected) {
        processor._pipelineBindGroupLayouts.set(id, reflected.bindGroupLayouts);
        processor._pipelineReflectionGroups.set(id, reflected.groupDescriptors || []);
      } else {
        processor._pipelineBindGroupLayouts.delete(id);
        processor._pipelineReflectionGroups.delete(id);
      }

      const topology = TOPOLOGY_NAMES[topologyCode] || 'triangle-list';
      let vertexBuffers;
      if (effectiveFallbackProfile === this._fallbackProfile.FULLSCREEN_TRIANGLE_CBV && !vsRefl) {
        vertexBuffers = [];
      } else if (
        effectiveFallbackProfile === this._fallbackProfile.SPLASH_RECT_24B &&
        vertexStride === this._texturedQuad24bStride &&
        !vsRefl
      ) {
        vertexBuffers = [
          {
            arrayStride: this._fallbackVertexLayoutSplashRect24b.arrayStride,
            stepMode: this._fallbackVertexLayoutSplashRect24b.stepMode,
            attributes: this._fallbackVertexLayoutSplashRect24b.attributes.map((a) => ({ ...a })),
          },
        ];
      } else if (
        effectiveFallbackProfile === this._fallbackProfile.TEXTURED_QUAD_24B &&
        vertexStride === this._texturedQuad24bStride &&
        !vsRefl
      ) {
        vertexBuffers = [
          {
            arrayStride: this._fallbackVertexLayout24b.arrayStride,
            stepMode: this._fallbackVertexLayout24b.stepMode,
            attributes: this._fallbackVertexLayout24b.attributes.map((a) => ({ ...a })),
          },
        ];
      } else {
        vertexBuffers =
          vertexStride > 0
            ? [
                {
                  arrayStride: vertexStride,
                  attributes: [
                    {
                      shaderLocation: 0,
                      offset: 0,
                      format: vertexStride >= 12 ? 'float32x3' : vertexStride >= 8 ? 'float32x2' : 'float32',
                    },
                  ],
                },
              ]
            : [];
      }

      if (
        vsRefl &&
        vertexStride > 0 &&
        Array.isArray(vsRefl.vertexInputs) &&
        vsRefl.vertexInputs.length > 0 &&
        processor.reflectionRegistry &&
        typeof processor.reflectionRegistry.buildVertexBufferLayouts === 'function'
      ) {
        try {
          const reflectedVbl = processor.reflectionRegistry.buildVertexBufferLayouts(vsRefl, vertexStride);
          if (Array.isArray(reflectedVbl) && reflectedVbl.length > 0) {
            vertexBuffers = reflectedVbl;
          }
        } catch (_) {
          // Keep default single-attribute vertex layout when stride/format overrides don't match.
        }
      }

      const descriptor = {
        layout: reflected ? reflected.pipelineLayout : 'auto',
        vertex: {
          module: vsEntry.module,
          entryPoint: vsRefl && vsRefl.entryPoint ? vsRefl.entryPoint : 'vs_main',
          buffers: vertexBuffers,
        },
        primitive: {
          topology,
        },
      };

      if (fsEntry) {
        descriptor.fragment = {
          module: fsEntry.module,
          entryPoint: fsRefl && fsRefl.entryPoint ? fsRefl.entryPoint : 'fs_main',
          targets: [{ format: processor._getRenderTargetFormat() }],
        };
      }

      const vsGen = processor._shaderModuleGenerations.get(vsShaderId) || 0;
      const fsGen = fsShaderId !== 0 ? processor._shaderModuleGenerations.get(fsShaderId) || 0 : 0;
      const rtFormat = fsEntry ? processor._getRenderTargetFormat() : 'none';
      const renderFastKey = `v1r:${vsGen}:${fsGen}:${vertexStride}:${topology}:${rtFormat}:${reflected ? 'r' : 'a'}:${effectiveFallbackProfile || ''}`;

      let pipeline;
      const pipeStallStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
      const pipeStallShaderHash =
        (vsEntry && (vsEntry.requestedHash || vsEntry.hashHex)) ||
        (fsEntry && (fsEntry.requestedHash || fsEntry.hashHex)) ||
        null;
      try {
        if (processor.pipelineCache && typeof processor.pipelineCache.getFastRenderPipeline === 'function') {
          pipeline = processor.pipelineCache.getFastRenderPipeline(renderFastKey, descriptor);
        } else if (
          processor.pipelineCache &&
          typeof processor.pipelineCache.getOrCreateRenderPipeline === 'function'
        ) {
          pipeline = processor.pipelineCache.getOrCreateRenderPipeline(descriptor, renderFastKey);
        } else {
          pipeline = processor.device.createRenderPipeline(descriptor);
        }
      } catch (err) {
        if (processor._gpuStallWarnMs > 0) {
          processor._maybeWarnGpuStall('createRenderPipeline', pipeStallStartMs, pipeStallShaderHash);
        }
        if (!pendingRanged.pending) {
          processor._recordOpValidationError('CreateRenderPipeline', err);
        }
        return;
      }
      if (processor._gpuStallWarnMs > 0) {
        processor._maybeWarnGpuStall('createRenderPipeline', pipeStallStartMs, pipeStallShaderHash);
      }
      if (!pipeline) {
        // W268 negative-cached (quarantined) or failed pipeline compile — skip cleanly.
        return;
      }
      const prevPipeline = processor.pipelines.get(id);
      if (prevPipeline && prevPipeline !== pipeline) {
        processor._invalidateBindGroupReuseFor(`pipe:${id}`, prevPipeline);
      }
      processor.pipelines.set(id, pipeline);
      processor._pipelineMeta.set(id, {
        id,
        vsShaderId,
        fsShaderId,
        vertexStride,
        topology,
        isV2: false,
        hasReflectedLayout: Boolean(reflected),
        isRealPack,
        isFallback,
        usesFallbackShader,
        expectsGroup0,
        fallbackProfile: effectiveFallbackProfile,
      });
      processor._invalidateSpecializedPipelinesFor(id);
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('renderPipeline', id, pipeline, {
          byteSize: 0,
          label: `renderPipeline:${id}`,
        });
      }
      if (typeof processor._evictColdShaderModules === 'function') {
        processor._evictColdShaderModules();
      }
    }

    normalizeTextureDescriptor(processor, descriptor) {
      if (!descriptor || typeof descriptor !== 'object') {
        return descriptor;
      }
      const rawDimension = descriptor.dimension || '2d';
      const is1D = rawDimension === '1d';
      const is3D = rawDimension === '3d';
      const clamp3DSampleCount =
        is3D && typeof descriptor.sampleCount === 'number' && descriptor.sampleCount > 1;
      const rawUsage = typeof descriptor.usage === 'number' ? descriptor.usage >>> 0 : 0;
      const ensureCopySrc = (rawUsage & TEXTURE_USAGE.COPY_SRC) === 0;
      const hasStorageBinding = (rawUsage & TEXTURE_USAGE.STORAGE_BINDING) !== 0;
      const rawFormat = typeof descriptor.format === 'string' ? descriptor.format : '';
      const stripStorageForFormat = hasStorageBinding && isNeverStorageFormat(rawFormat);
      const rawViewFormats = Array.isArray(descriptor.viewFormats) ? descriptor.viewFormats : null;
      let hasIncompatibleSrgbViewFormat = false;
      if (hasStorageBinding && !stripStorageForFormat && rawViewFormats !== null) {
        for (let i = 0; i < rawViewFormats.length; i += 1) {
          const vf = rawViewFormats[i];
          if (typeof vf === 'string' && vf.endsWith('-srgb')) {
            hasIncompatibleSrgbViewFormat = true;
            break;
          }
        }
      }
      if (
        !is1D &&
        !clamp3DSampleCount &&
        !ensureCopySrc &&
        !stripStorageForFormat &&
        !hasIncompatibleSrgbViewFormat
      ) {
        return descriptor;
      }
      const out = { ...descriptor };
      if (is1D) {
        const size = descriptor.size;
        let width = 1;
        if (Array.isArray(size)) {
          width = Math.max(1, Math.floor(Number(size[0]) || 1));
        } else if (size && typeof size === 'object') {
          width = Math.max(1, Math.floor(Number(size.width) || 1));
        }
        if (processor._promote1DTo2D !== false) {
          processor._promoted1DTo2DCount += 1;
          out.dimension = '2d';
        } else {
          out.dimension = '1d';
        }
        out.size = {
          width,
          height: 1,
          depthOrArrayLayers: 1,
        };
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
        if (hasIncompatibleSrgbViewFormat) {
          const filtered = [];
          for (let i = 0; i < rawViewFormats.length; i += 1) {
            const vf = rawViewFormats[i];
            if (typeof vf !== 'string' || !vf.endsWith('-srgb')) {
              filtered.push(vf);
            }
          }
          if (filtered.length > 0) {
            out.viewFormats = filtered;
          } else {
            delete out.viewFormats;
          }
        }
      }
      return out;
    }

    createSafeTextureView(processor, texture, viewDescriptor = null, textureId = null) {
      if (!texture || typeof texture.createView !== 'function') {
        return null;
      }
      if (!viewDescriptor || typeof viewDescriptor !== 'object') {
        let perTex = processor._textureViewCache ? processor._textureViewCache.get(texture) : null;
        if (perTex) {
          const cachedDefault = perTex.get('__default__');
          if (cachedDefault !== undefined) {
            if (cachedDefault.destroyed !== true) {
              if (perTex.size > 1) {
                perTex.delete('__default__');
                perTex.set('__default__', cachedDefault);
              }
              processor._textureViewCacheHits += 1;
              return cachedDefault;
            }
            perTex.delete('__default__');
          }
        }
        processor._textureViewCacheMisses += 1;
        const defaultView = texture.createView();
        if (defaultView && typeof defaultView === 'object') {
          try {
            if (defaultView._wgpuOwnerTexture === undefined) {
              Object.defineProperty(defaultView, '_wgpuOwnerTexture', {
                value: texture,
                writable: true,
                configurable: true,
                enumerable: false,
              });
            }
            if (
              typeof texture.width === 'number' &&
              texture.width > 0 &&
              defaultView.texture === undefined
            ) {
              Object.defineProperty(defaultView, 'texture', {
                value: texture,
                writable: true,
                configurable: true,
                enumerable: false,
              });
            }
          } catch (_) {
            // Non-extensible / frozen mock view.
          }
        }
        if (defaultView && processor._textureViewCache) {
          if (!perTex) {
            perTex = new Map();
            processor._textureViewCache.set(texture, perTex);
          } else if (perTex.size >= MAX_CACHED_VIEWS_PER_TEXTURE) {
            const oldestKey = perTex.keys().next().value;
            if (oldestKey !== undefined) {
              perTex.delete(oldestKey);
            }
          }
          perTex.set('__default__', defaultView);
        }
        return defaultView;
      }

      const meta =
        (textureId !== null && textureId !== undefined && processor._textureMeta
          ? processor._textureMeta.get(textureId) || null
          : null) ||
        (processor._textureObjMeta ? processor._textureObjMeta.get(texture) || null : null);
      let rsMeta = null;
      if (textureId !== null && textureId !== undefined && typeof processor._getRenderStateExtension === 'function') {
        const renderStateExt = processor._getRenderStateExtension();
        if (
          renderStateExt &&
          renderStateExt.textureMeta &&
          typeof renderStateExt.textureMeta.get === 'function'
        ) {
          rsMeta = renderStateExt.textureMeta.get(textureId) || null;
        }
      }
      const texDesc = texture.desc && typeof texture.desc === 'object' ? texture.desc : null;
      const texDescSize = texDesc && typeof texDesc.size === 'object' ? texDesc.size : null;

      const texDim =
        (typeof texture.dimension === 'string' && texture.dimension) ||
        (texDesc && typeof texDesc.dimension === 'string' && texDesc.dimension) ||
        (rsMeta && typeof rsMeta.dimension === 'string' && rsMeta.dimension) ||
        (meta && typeof meta.dimension === 'string' && meta.dimension) ||
        null;
      const texFormat =
        (typeof texture.format === 'string' && texture.format) ||
        (rsMeta && typeof rsMeta.format === 'string' && rsMeta.format) ||
        (meta && typeof meta.format === 'string' && meta.format) ||
        (texDesc && typeof texDesc.format === 'string' && texDesc.format) ||
        null;
      const texLayers =
        (typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers > 0
          ? Math.floor(texture.depthOrArrayLayers)
          : 0) ||
        (texDescSize && typeof texDescSize.depthOrArrayLayers === 'number' && texDescSize.depthOrArrayLayers > 0
          ? Math.floor(texDescSize.depthOrArrayLayers)
          : 0) ||
        (rsMeta && typeof rsMeta.depthOrArrayLayers === 'number' && rsMeta.depthOrArrayLayers > 0
          ? Math.floor(rsMeta.depthOrArrayLayers)
          : 0) ||
        (meta && typeof meta.depthOrArrayLayers === 'number' && meta.depthOrArrayLayers > 0
          ? Math.floor(meta.depthOrArrayLayers)
          : 0);
      const texMips =
        (typeof texture.mipLevelCount === 'number' && texture.mipLevelCount > 0
          ? Math.floor(texture.mipLevelCount)
          : 0) ||
        (texDesc && typeof texDesc.mipLevelCount === 'number' && texDesc.mipLevelCount > 0
          ? Math.floor(texDesc.mipLevelCount)
          : 0) ||
        (rsMeta && typeof rsMeta.mipLevelCount === 'number' && rsMeta.mipLevelCount > 0
          ? Math.floor(rsMeta.mipLevelCount)
          : 0) ||
        (meta && typeof meta.mipLevelCount === 'number' && meta.mipLevelCount > 0
          ? Math.floor(meta.mipLevelCount)
          : 0);

      let rewrittenFormat = null;
      let rewrittenDimension = null;
      let rewrittenAspect = null;
      let rewrittenBaseLayer = undefined;
      let rewrittenLayerCount = undefined;
      let dropLayerCount = false;
      let rewrittenMipCount = undefined;

      const reqUsage = typeof viewDescriptor.usage === 'number' ? viewDescriptor.usage >>> 0 : 0;
      const viewRequestsStorage = (reqUsage & TEXTURE_USAGE.STORAGE_BINDING) !== 0;

      // 1. Dimension & array-layer normalization across 1D, 2D/2D-array/cube/cube-array, and 3D.
      if (texDim === '1d') {
        if (viewDescriptor.dimension && viewDescriptor.dimension !== '1d') {
          rewrittenDimension = '1d';
        }
      } else if (texDim === '3d') {
        // WebGPU 3D textures: view dimension must be '3d', baseArrayLayer must be 0,
        // and arrayLayerCount must be omitted or 1 (never clamped to 3D depthOrArrayLayers).
        if (viewDescriptor.dimension && viewDescriptor.dimension !== '3d') {
          rewrittenDimension = '3d';
        }
        if (typeof viewDescriptor.baseArrayLayer === 'number' && viewDescriptor.baseArrayLayer !== 0) {
          rewrittenBaseLayer = 0;
        }
        if (viewDescriptor.arrayLayerCount !== undefined && viewDescriptor.arrayLayerCount !== 1) {
          dropLayerCount = true;
        }
      } else if (texDim === '2d') {
        let targetDim = viewDescriptor.dimension || null;
        if (viewRequestsStorage && (targetDim === 'cube' || targetDim === 'cube-array')) {
          targetDim = '2d-array';
          rewrittenDimension = '2d-array';
        }
        const baseLayer =
          typeof viewDescriptor.baseArrayLayer === 'number' && Number.isFinite(viewDescriptor.baseArrayLayer)
            ? Math.max(0, Math.floor(viewDescriptor.baseArrayLayer))
            : 0;
        const availLayers = texLayers > baseLayer ? texLayers - baseLayer : 0;
        const reqLayerCount =
          typeof viewDescriptor.arrayLayerCount === 'number' && Number.isFinite(viewDescriptor.arrayLayerCount)
            ? Math.floor(viewDescriptor.arrayLayerCount)
            : undefined;
        if (targetDim === '2d') {
          if (reqLayerCount !== undefined && reqLayerCount !== 1) {
            rewrittenLayerCount = 1;
          } else if (reqLayerCount === undefined && texLayers > 1) {
            rewrittenLayerCount = 1;
          }
        } else if (targetDim === 'cube') {
          if (availLayers >= 6 && (reqLayerCount === undefined || reqLayerCount !== 6)) {
            rewrittenLayerCount = 6;
          }
        } else if (targetDim === 'cube-array') {
          if (availLayers >= 6) {
            const want = reqLayerCount !== undefined ? Math.min(reqLayerCount, availLayers) : availLayers;
            const aligned = Math.floor(want / 6) * 6;
            if (aligned >= 6 && reqLayerCount !== undefined && aligned !== reqLayerCount) {
              rewrittenLayerCount = aligned;
            }
          }
        } else if (targetDim === '2d-array' && availLayers > 0 && reqLayerCount !== undefined && reqLayerCount > availLayers) {
          rewrittenLayerCount = availLayers;
        }
      }

      // 2. Storage texture views must target a single mip level (2D, 2D-array, and 3D).
      if (viewRequestsStorage) {
        if (
          (viewDescriptor.mipLevelCount === undefined && texMips > 1) ||
          (typeof viewDescriptor.mipLevelCount === 'number' && viewDescriptor.mipLevelCount > 1)
        ) {
          rewrittenMipCount = 1;
        }
      }

      // 3. sRGB view format safety for STORAGE_BINDING textures or missing viewFormats.
      const reqFormat = viewDescriptor.format;
      if (typeof reqFormat === 'string' && reqFormat.endsWith('-srgb')) {
        const linearSibling = Object.prototype.hasOwnProperty.call(TEXTURE_SRGB_TO_LINEAR, reqFormat)
          ? TEXTURE_SRGB_TO_LINEAR[reqFormat]
          : null;
        if (linearSibling) {
          const hasStorageBinding =
            viewRequestsStorage ||
            (typeof texture.usage === 'number' &&
              (texture.usage & TEXTURE_USAGE.STORAGE_BINDING) !== 0) ||
            (meta !== null &&
              typeof meta.usage === 'number' &&
              (meta.usage & TEXTURE_USAGE.STORAGE_BINDING) !== 0) ||
            (rsMeta !== null &&
              typeof rsMeta.usage === 'number' &&
              (rsMeta.usage & TEXTURE_USAGE.STORAGE_BINDING) !== 0) ||
            (texDesc !== null &&
              typeof texDesc.usage === 'number' &&
              (texDesc.usage & TEXTURE_USAGE.STORAGE_BINDING) !== 0);

          let missingSrgbViewFormat = false;
          if (!hasStorageBinding) {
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
          }
          if (hasStorageBinding || missingSrgbViewFormat) {
            rewrittenFormat = linearSibling;
          }
        }
      }

      // 4. Depth/stencil aspect view normalization (combined depth-stencil & single-aspect formats).
      if (texFormat && DEFAULT_CLEAR_TEXTURE_DEPTH_STENCIL_FORMATS.has(texFormat)) {
        const reqAspect = viewDescriptor.aspect || 'all';
        const combinedMap = Object.prototype.hasOwnProperty.call(
          COMBINED_DEPTH_STENCIL_ASPECT_FORMATS,
          texFormat
        )
          ? COMBINED_DEPTH_STENCIL_ASPECT_FORMATS[texFormat]
          : null;
        if (combinedMap) {
          if (reqAspect === 'depth-only') {
            if (typeof reqFormat === 'string' && reqFormat.length > 0 && reqFormat !== combinedMap['depth-only']) {
              rewrittenFormat = combinedMap['depth-only'];
            }
          } else if (reqAspect === 'stencil-only') {
            if (typeof reqFormat === 'string' && reqFormat.length > 0 && reqFormat !== 'stencil8') {
              rewrittenFormat = 'stencil8';
            }
          } else if (reqFormat === 'stencil8') {
            rewrittenAspect = 'stencil-only';
          } else if (reqFormat === combinedMap['depth-only']) {
            rewrittenAspect = 'depth-only';
          }
        } else if (texFormat === 'stencil8') {
          if (reqAspect === 'depth-only') {
            rewrittenAspect = 'stencil-only';
          }
        } else if (reqAspect === 'stencil-only') {
          rewrittenAspect = 'depth-only';
        }
      }

      const needsRewrite =
        rewrittenFormat !== null ||
        rewrittenDimension !== null ||
        rewrittenAspect !== null ||
        rewrittenBaseLayer !== undefined ||
        rewrittenLayerCount !== undefined ||
        dropLayerCount ||
        rewrittenMipCount !== undefined;

      const effFormat = rewrittenFormat !== null ? rewrittenFormat : (viewDescriptor.format ?? '');
      const effDimension = rewrittenDimension !== null ? rewrittenDimension : (viewDescriptor.dimension ?? '');
      const effAspect = rewrittenAspect !== null ? rewrittenAspect : (viewDescriptor.aspect ?? '');
      const effBaseMip = viewDescriptor.baseMipLevel ?? '';
      const effMipCount = rewrittenMipCount !== undefined ? rewrittenMipCount : (viewDescriptor.mipLevelCount ?? '');
      const effBaseLayer = rewrittenBaseLayer !== undefined ? rewrittenBaseLayer : (viewDescriptor.baseArrayLayer ?? '');
      const effLayerCount = dropLayerCount
        ? ''
        : rewrittenLayerCount !== undefined
          ? rewrittenLayerCount
          : (viewDescriptor.arrayLayerCount ?? '');
      const effUsage = viewDescriptor.usage ?? '';
      const cacheKey = `${effFormat}|${effDimension}|${effAspect}|${effBaseMip}|${effMipCount}|${effBaseLayer}|${effLayerCount}|${effUsage}`;

      let perTex = processor._textureViewCache ? processor._textureViewCache.get(texture) : null;
      if (perTex) {
        const cached = perTex.get(cacheKey);
        if (cached !== undefined) {
          if (cached.destroyed !== true) {
            if (perTex.size > 1) {
              perTex.delete(cacheKey);
              perTex.set(cacheKey, cached);
            }
            processor._textureViewCacheHits += 1;
            return cached;
          }
          perTex.delete(cacheKey);
        }
      }

      processor._textureViewCacheMisses += 1;
      let createdView;
      let effectiveViewDesc = viewDescriptor;
      if (!needsRewrite) {
        createdView = texture.createView(viewDescriptor);
      } else {
        const safeDesc = { ...viewDescriptor };
        if (rewrittenDimension !== null) safeDesc.dimension = rewrittenDimension;
        if (rewrittenFormat !== null) safeDesc.format = rewrittenFormat;
        if (rewrittenAspect !== null) safeDesc.aspect = rewrittenAspect;
        if (rewrittenBaseLayer !== undefined) safeDesc.baseArrayLayer = rewrittenBaseLayer;
        if (dropLayerCount) {
          delete safeDesc.arrayLayerCount;
        } else if (rewrittenLayerCount !== undefined) {
          safeDesc.arrayLayerCount = rewrittenLayerCount;
        }
        if (rewrittenMipCount !== undefined) safeDesc.mipLevelCount = rewrittenMipCount;
        effectiveViewDesc = safeDesc;
        createdView = texture.createView(safeDesc);
      }
      if (createdView && typeof createdView === 'object') {
        try {
          if (createdView._wgpuOwnerTexture === undefined) {
            Object.defineProperty(createdView, '_wgpuOwnerTexture', {
              value: texture,
              writable: true,
              configurable: true,
              enumerable: false,
            });
          }
          if (typeof texture.width === 'number' && texture.width > 0) {
            if (createdView.texture === undefined) {
              Object.defineProperty(createdView, 'texture', {
                value: texture,
                writable: true,
                configurable: true,
                enumerable: false,
              });
            }
            if (effectiveViewDesc && typeof effectiveViewDesc === 'object' && createdView.viewDesc === undefined) {
              Object.defineProperty(createdView, 'viewDesc', {
                value: effectiveViewDesc,
                writable: true,
                configurable: true,
                enumerable: false,
              });
            }
          }
        } catch (_) {
          // Non-extensible / frozen mock view.
        }
      }
      if (createdView && processor._textureViewCache) {
        if (!perTex) {
          perTex = new Map();
          processor._textureViewCache.set(texture, perTex);
        } else if (perTex.size >= MAX_CACHED_VIEWS_PER_TEXTURE) {
          const oldestKey = perTex.keys().next().value;
          if (oldestKey !== undefined) {
            perTex.delete(oldestKey);
          }
        }
        perTex.set(cacheKey, createdView);
      }
      return createdView;
    }

    createTrackedTexture(processor, id, descriptor, was1D = false) {
      let effectiveDescriptor = processor._normalizeTextureDescriptor(descriptor);
      // Always include GPUTextureUsage.COPY_SRC (0x01) on STORAGE_BINDING (0x08) or
      // RENDER_ATTACHMENT (0x10) textures so PassAliasResolver can scratch-copy aliased
      // TextureBinding|Storage(write-only) textures cleanly without hitting unfixableTexCopySrc.
      if (
        effectiveDescriptor &&
        typeof effectiveDescriptor.usage === 'number' &&
        (effectiveDescriptor.usage & (0x08 | 0x10)) !== 0 &&
        (effectiveDescriptor.usage & 0x01) === 0
      ) {
        effectiveDescriptor = {
          ...effectiveDescriptor,
          usage: (effectiveDescriptor.usage | 0x01) >>> 0,
        };
      }
      const promotedFrom1D = Boolean(was1D && effectiveDescriptor.dimension === '2d');

      processor._destroyTextureIfPresent(id);
      const texture = processor.device.createTexture(effectiveDescriptor);
      if (texture && processor._textureViewCache) {
        processor._textureViewCache.delete(texture);
      }
      processor.textures.set(id, texture);
      let textureView = null;
      if (texture && typeof texture.createView === 'function') {
        textureView = promotedFrom1D
          ? processor._createSafeTextureView(texture, FROZEN_VIEW_DIM_DESCS['2d'], id)
          : processor._createSafeTextureView(texture, null, id);
        processor.textureViews.set(id, textureView);
      }
      const size = effectiveDescriptor.size || {};
      const sampleCount = Math.max(1, Math.floor(Number(effectiveDescriptor.sampleCount) || 1));
      const byteSize = this._estimateTextureBytes(
        size.width || 1,
        size.height || 1,
        size.depthOrArrayLayers || 1,
        effectiveDescriptor.mipLevelCount || 1,
        effectiveDescriptor.format,
        effectiveDescriptor.dimension,
        sampleCount
      );
      processor._recordTextureByteAccounting(id, texture, {
        byteSize,
        width: size.width || 1,
        height: size.height || 1,
        depthOrArrayLayers: size.depthOrArrayLayers || 1,
        mipLevelCount: effectiveDescriptor.mipLevelCount || 1,
        sampleCount,
        format: effectiveDescriptor.format || 'rgba8unorm',
        dimension: effectiveDescriptor.dimension || '2d',
        promoted1DTo2D: promotedFrom1D,
        usage: typeof effectiveDescriptor.usage === 'number' ? effectiveDescriptor.usage : 0,
        viewFormats: Array.isArray(effectiveDescriptor.viewFormats)
          ? effectiveDescriptor.viewFormats
          : null,
      });
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('texture', id, texture, {
          byteSize,
          label: `texture:${id}`,
        });
        if (textureView) {
          processor.resourceRegistry.register('textureView', id, textureView, {
            byteSize: 0,
            label: `textureView:${id}`,
          });
        }
      }
      this.maybeReclaimStallTimeVram(processor);
    }

    recordTextureByteAccounting(processor, id, texture, meta) {
      const safeBytes =
        meta && typeof meta.byteSize === 'number' && Number.isFinite(meta.byteSize) && meta.byteSize > 0
          ? Math.trunc(meta.byteSize)
          : 0;
      const prev = processor._textureMeta.get(id);
      if (prev && prev.texture === texture) {
        return;
      }
      if (prev && typeof prev.byteSize === 'number' && prev.byteSize > 0) {
        processor._liveTextureBytes = Math.max(0, processor._liveTextureBytes - prev.byteSize);
      }
      const entry = {
        texture,
        byteSize: safeBytes,
        width: meta.width || 1,
        height: meta.height || 1,
        depthOrArrayLayers: meta.depthOrArrayLayers || 1,
        mipLevelCount: meta.mipLevelCount || 1,
        sampleCount: meta.sampleCount || 1,
        format: meta.format || 'rgba8unorm',
        dimension: meta.dimension || '2d',
        promoted1DTo2D: Boolean(meta.promoted1DTo2D),
        usage: typeof meta.usage === 'number' ? meta.usage : 0,
      };
      if (meta && 'viewFormats' in meta) {
        entry.viewFormats = Array.isArray(meta.viewFormats) ? meta.viewFormats : null;
      }
      processor._textureMeta.set(id, entry);
      if (processor._textureObjMeta && texture && typeof texture === 'object') {
        processor._textureObjMeta.set(texture, entry);
      }
      processor._liveTextureBytes += safeBytes;
      if (processor._liveTextureBytes > processor._peakTextureBytes) {
        processor._peakTextureBytes = processor._liveTextureBytes;
      }
      if (processor._deferredResourceBytes !== null && texture && typeof texture === 'object') {
        processor._deferredResourceBytes.set(texture, safeBytes);
      }
      if (
        processor._textureClearTracker &&
        typeof processor._textureClearTracker.registerTexture === 'function'
      ) {
        processor._textureClearTracker.registerTexture(id, entry);
      }
    }

    /**
     * #1077: Reconcile live/peak GPU texture byte accounting for textures created by packet ABI
     * extensions (`TexturePackets` / `RenderStatePackets`), which register directly into
     * `this.textures` without going through `_createTrackedTexture`. O(1) no-op when already
     * accounted for the same `GPUTexture` instance.
     */
    reconcileTrackedTextureAfterExternalCreate(processor, id, view, payloadOffset, isV2) {
      const texture = processor.textures.get(id);
      if (!texture) {
        return;
      }
      const existing = processor._textureMeta.get(id);
      if (existing && existing.texture === texture) {
        return;
      }
      if (existing && existing.texture && existing.texture !== texture) {
        const cachedViewSet = this._invalidateCachedViewsForTexture(processor, existing.texture);
        if (this._queuedCopyTextures.size > 0) {
          this._queuedCopyTextures.delete(existing.texture);
        }
        if (processor._textureObjMeta) {
          processor._textureObjMeta.delete(existing.texture);
        }
        if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
          processor._invalidateBindGroupReuseFor(`tex:${id}`, existing.texture);
          processor._invalidateBindGroupReuseFor(`texv:${id}`, null);
        }
        if (cachedViewSet !== null) {
          cachedViewSet.add(existing.texture);
          this._pruneBindGroupMetaForResource(processor, `tex:${id}`, cachedViewSet);
          this._pruneBindGroupMetaForResource(processor, `texv:${id}`, cachedViewSet);
        } else {
          this._pruneBindGroupMetaForResource(processor, `tex:${id}`, existing.texture);
          this._pruneBindGroupMetaForResource(processor, `texv:${id}`, existing.texture);
        }
      }
      if (processor._textureViewCache) {
        processor._textureViewCache.delete(texture);
      }
      const renderStateExt = processor._getRenderStateExtension();
      const rsMeta =
        renderStateExt &&
        renderStateExt.textureMeta &&
        typeof renderStateExt.textureMeta.get === 'function'
          ? renderStateExt.textureMeta.get(id)
          : null;
      const texDesc = texture && typeof texture.desc === 'object' ? texture.desc : null;
      const texDescSize = texDesc && typeof texDesc.size === 'object' ? texDesc.size : null;

      let width =
        (rsMeta && rsMeta.width > 0 ? rsMeta.width : 0) ||
        (typeof texture.width === 'number' && texture.width > 0 ? texture.width : 0) ||
        (texDescSize && texDescSize.width > 0 ? texDescSize.width : 0);
      let height =
        (rsMeta && rsMeta.height > 0 ? rsMeta.height : 0) ||
        (typeof texture.height === 'number' && texture.height > 0 ? texture.height : 0) ||
        (texDescSize && texDescSize.height > 0 ? texDescSize.height : 0);
      let depthOrArrayLayers =
        (rsMeta && rsMeta.depthOrArrayLayers > 0 ? rsMeta.depthOrArrayLayers : 0) ||
        (typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers > 0
          ? texture.depthOrArrayLayers
          : 0) ||
        (texDescSize && texDescSize.depthOrArrayLayers > 0 ? texDescSize.depthOrArrayLayers : 0);
      let mipLevelCount =
        (rsMeta && rsMeta.mipLevelCount > 0 ? rsMeta.mipLevelCount : 0) ||
        (typeof texture.mipLevelCount === 'number' && texture.mipLevelCount > 0
          ? texture.mipLevelCount
          : 0) ||
        (texDesc && texDesc.mipLevelCount > 0 ? texDesc.mipLevelCount : 0);
      let sampleCount =
        (rsMeta && rsMeta.sampleCount > 0 ? rsMeta.sampleCount : 0) ||
        (typeof texture.sampleCount === 'number' && texture.sampleCount > 0
          ? texture.sampleCount
          : 0) ||
        (texDesc && texDesc.sampleCount > 0 ? texDesc.sampleCount : 0);
      let format =
        (rsMeta && typeof rsMeta.format === 'string' && rsMeta.format.length > 0
          ? rsMeta.format
          : null) ||
        (typeof texture.format === 'string' && texture.format.length > 0 ? texture.format : null) ||
        (texDesc && typeof texDesc.format === 'string' && texDesc.format.length > 0
          ? texDesc.format
          : null);
      let dimension =
        (rsMeta && typeof rsMeta.dimension === 'string' && rsMeta.dimension.length > 0
          ? rsMeta.dimension
          : null) ||
        (typeof texture.dimension === 'string' && texture.dimension.length > 0
          ? texture.dimension
          : null) ||
        (texDesc && typeof texDesc.dimension === 'string' && texDesc.dimension.length > 0
          ? texDesc.dimension
          : null);
      let usage =
        rsMeta && typeof rsMeta.usage === 'number'
          ? rsMeta.usage
          : typeof texture.usage === 'number'
            ? texture.usage
            : texDesc && typeof texDesc.usage === 'number'
              ? texDesc.usage
              : null;

      if (view && typeof payloadOffset === 'number') {
        if (isV2 && payloadOffset + 32 <= view.byteLength) {
          if (!width) width = Math.max(1, view.getUint32(payloadOffset + 4, true));
          if (!height) height = Math.max(1, view.getUint32(payloadOffset + 8, true));
          if (!depthOrArrayLayers) {
            depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 12, true));
          }
          if (!mipLevelCount) mipLevelCount = Math.max(1, view.getUint32(payloadOffset + 16, true));
          if (!sampleCount) sampleCount = Math.max(1, view.getUint32(payloadOffset + 20, true));
          if (usage === null) usage = view.getUint32(payloadOffset + 24, true);
          if (!dimension) {
            dimension = TEXTURE_DIMENSION_NAMES[view.getUint8(payloadOffset + 28)] || '2d';
          }
          if (!format) {
            const fmtCode = view.getUint8(payloadOffset + 29);
            format = (fmtCode > 0 && TEXTURE_FORMAT_NAMES_V2[fmtCode]) || 'rgba8unorm';
          }
        } else if (!isV2 && payloadOffset + 32 <= view.byteLength) {
          if (!width) width = Math.max(1, view.getUint32(payloadOffset + 4, true));
          if (!height) height = Math.max(1, view.getUint32(payloadOffset + 8, true));
          if (!depthOrArrayLayers) {
            depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 12, true));
          }
          if (!mipLevelCount) mipLevelCount = Math.max(1, view.getUint32(payloadOffset + 16, true));
          if (!format) {
            format = TEXTURE_FORMAT_NAMES[view.getUint32(payloadOffset + 20, true)] || 'rgba8unorm';
          }
          if (usage === null) usage = view.getUint32(payloadOffset + 24, true);
          if (!dimension) {
            dimension = TEXTURE_DIMENSION_NAMES[view.getUint32(payloadOffset + 28, true)] || '2d';
          }
        }
      }

      width = Math.max(1, width || 1);
      height = Math.max(1, height || 1);
      depthOrArrayLayers = Math.max(1, depthOrArrayLayers || 1);
      mipLevelCount = Math.max(1, mipLevelCount || 1);
      sampleCount = Math.max(1, sampleCount || 1);
      format = format || 'rgba8unorm';
      dimension = dimension || '2d';
      usage = typeof usage === 'number' ? usage : 0;

      const byteSize = this._estimateTextureBytes(
        width,
        height,
        depthOrArrayLayers,
        mipLevelCount,
        format,
        dimension,
        sampleCount
      );
      const accountedMeta = {
        byteSize,
        width,
        height,
        depthOrArrayLayers,
        mipLevelCount,
        sampleCount,
        format,
        dimension,
        usage,
      };
      if (rsMeta && 'viewFormats' in rsMeta) {
        accountedMeta.viewFormats = Array.isArray(rsMeta.viewFormats) ? rsMeta.viewFormats : null;
      } else if (Array.isArray(texture.viewFormats)) {
        accountedMeta.viewFormats = texture.viewFormats;
      } else if (texDesc && Array.isArray(texDesc.viewFormats)) {
        accountedMeta.viewFormats = texDesc.viewFormats;
      }
      processor._recordTextureByteAccounting(id, texture, accountedMeta);
      // Fix CreateTexture2 / extension byteSize: 0 blind spot in resourceRegistry so
      // resourceRegistry.totalBytes and stats.vramBytes accurately reflect 3D v2 textures
      // and soft-budget VRAM reclaim triggers reliably.
      if (
        byteSize > 0 &&
        processor.resourceRegistry &&
        typeof processor.resourceRegistry.register === 'function'
      ) {
        processor.resourceRegistry.register('texture', id, texture, {
          byteSize,
          label: `texture:${id}`,
          width,
          height,
          depthOrArrayLayers,
          mipLevelCount,
          sampleCount,
          format,
          dimension,
          usage,
        });
      }
      this.maybeReclaimStallTimeVram(processor);
    }

    handleCreateTexture(processor, view, payloadOffset) {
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

      processor._createTrackedTexture(
        id,
        {
          size: {
            width,
            height,
            depthOrArrayLayers,
          },
          mipLevelCount,
          format,
          usage,
          dimension,
        },
        dimension === '1d'
      );
    }

    handleCreateTexture2(processor, view, payloadOffset) {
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
        size: {
          width,
          height,
          depthOrArrayLayers,
        },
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
      processor._createTrackedTexture(id, descriptor, dimension === '1d');
    }

    handleWriteTexture(processor, view, payloadOffset, payloadBytes) {
      const textureId = view.getUint32(payloadOffset, true);
      const mipLevel = view.getUint32(payloadOffset + 4, true);
      const originX = view.getUint32(payloadOffset + 8, true);
      const originY = view.getUint32(payloadOffset + 12, true);
      const originZ = view.getUint32(payloadOffset + 16, true);
      const width = view.getUint32(payloadOffset + 20, true);
      const height = view.getUint32(payloadOffset + 24, true);
      const depthOrArrayLayers = Math.max(1, view.getUint32(payloadOffset + 28, true));
      const bytesPerRow = view.getUint32(payloadOffset + 32, true);
      const rowsPerImage = view.getUint32(payloadOffset + 36, true);
      const dataLen = view.getUint32(payloadOffset + 40, true);
      if (48 + dataLen > payloadBytes) return;

      const texture = processor.textures.get(textureId);
      if (!texture || texture.destroyed === true) return;

      const data = new Uint8Array(view.buffer, view.byteOffset + payloadOffset + 48, dataLen);
      const params = processor._wtParamsScratch;
      params.mipLevel = mipLevel;
      params.originX = originX;
      params.originY = originY;
      params.originZ = originZ;
      params.width = width;
      params.height = height;
      params.depthOrArrayLayers = depthOrArrayLayers;
      params.bytesPerRow = bytesPerRow;
      params.rowsPerImage = rowsPerImage;
      processor._stagingHelper.writeTexture(processor, texture, textureId, data, params);
      if (
        processor._textureTwins &&
        typeof processor._textureTwins.markTextureWritten === 'function'
      ) {
        processor._textureTwins.markTextureWritten(textureId);
      }
    }

    getGpuDetilerApi(processor) {
      if (processor._gpuDetilerApi) {
        return processor._gpuDetilerApi;
      }
      const resolved = this._resolveGpuDetilerApi(null);
      if (resolved) {
        processor._gpuDetilerApi = resolved;
      }
      return resolved;
    }

    resolveGpuDetilerCtor(processor) {
      if (typeof processor._GpuTextureDetilerCtor === 'function') {
        return processor._GpuTextureDetilerCtor;
      }
      const api = processor._getGpuDetilerApi();
      return api && typeof api.GpuTextureDetiler === 'function' ? api.GpuTextureDetiler : null;
    }

    isGpuDetilerAvailable(processor) {
      if (processor._destroyed || !processor._gpuDetilerEnabled) {
        return false;
      }
      if (processor._gpuDetiler) {
        return processor._gpuDetiler.isDestroyed !== true;
      }
      return deviceSupportsComputeDetile(processor.device) && processor._resolveGpuDetilerCtor() !== null;
    }

    ensureGpuDetiler(processor) {
      if (processor._destroyed || !processor._gpuDetilerEnabled) {
        return null;
      }
      if (processor._gpuDetiler) {
        if (processor._gpuDetiler.isDestroyed !== true) {
          return processor._gpuDetiler;
        }
        processor._gpuDetiler = null;
        processor._ownsGpuDetiler = false;
      }
      if (!deviceSupportsComputeDetile(processor.device)) {
        return null;
      }
      const Ctor = processor._resolveGpuDetilerCtor();
      if (!Ctor) {
        return null;
      }
      try {
        const detiler = processor._gpuDetilerOptions
          ? new Ctor({ ...processor._gpuDetilerOptions, device: processor.device })
          : new Ctor(processor.device);
        if (!detiler || typeof detiler !== 'object') {
          return null;
        }
        processor._gpuDetiler = detiler;
        processor._ownsGpuDetiler = true;
        return detiler;
      } catch (_) {
        return null;
      }
    }

    /**
     * #2269: Upload a GFX10-tiled 2D texture onto the GPU via the cross-GPU standard WebGPU
     * compute-shader detiler (`gpu_detiler.js`), falling back automatically to bit-exact CPU
     * `detile2DReference` + `queue.writeTexture` whenever the layout is unsupported, GPU detiling
     * is disabled/unavailable, or compute dispatch throws.
     *
     * @param {number} texId
     * @param {Uint8Array | ArrayBufferView | ArrayBuffer} tiledBytes
     * @param {object} [layoutDesc]
     * @param {object} [options]
     */
    writeTiledTextureToGpu(processor, texId, tiledBytes, layoutDesc = {}, options = {}) {
      if (processor._destroyed) {
        return { ok: false, usedGpu: false, fallback: false, error: 'processor destroyed' };
      }
      if (!processor.device || !processor.device.queue) {
        return { ok: false, usedGpu: false, fallback: false, error: 'missing GPUDevice' };
      }
      const texture = processor.textures.get(texId);
      if (!texture || texture.destroyed === true) {
        return { ok: false, usedGpu: false, fallback: false, error: 'unknown texture id' };
      }
      const srcView = toUint8ArrayView(tiledBytes);
      if (!srcView || srcView.byteLength === 0) {
        return { ok: false, usedGpu: false, fallback: false, error: 'invalid tiledBytes' };
      }

      const layout = layoutDesc && typeof layoutDesc === 'object' ? layoutDesc : {};
      const opts = options && typeof options === 'object' ? options : {};
      const texMeta = processor._textureMeta.get(texId) || null;
      const format =
        (typeof layout.format === 'string' && layout.format.length > 0 ? layout.format : null) ||
        (typeof opts.format === 'string' && opts.format.length > 0 ? opts.format : null) ||
        (texMeta && typeof texMeta.format === 'string' && texMeta.format.length > 0
          ? texMeta.format
          : null) ||
        (typeof texture.format === 'string' && texture.format.length > 0 ? texture.format : null) ||
        'rgba8unorm';
      const fmtKey = format.trim().toLowerCase();
      const bcBlockBytes = this._textureBlockFormatBytes[fmtKey] || 0;
      const defaultBlockW = bcBlockBytes > 0 ? 4 : 1;
      const defaultBlockH = bcBlockBytes > 0 ? 4 : 1;
      const defaultBytesPerBlock = bcBlockBytes > 0 ? bcBlockBytes : this._textureFormatBpp[fmtKey] || 4;

      const blockWidth =
        Number.isInteger(layout.blockWidth) && layout.blockWidth > 0
          ? layout.blockWidth
          : Number.isInteger(opts.blockWidth) && opts.blockWidth > 0
            ? opts.blockWidth
            : defaultBlockW;
      const blockHeight =
        Number.isInteger(layout.blockHeight) && layout.blockHeight > 0
          ? layout.blockHeight
          : Number.isInteger(opts.blockHeight) && opts.blockHeight > 0
            ? opts.blockHeight
            : defaultBlockH;
      const bytesPerBlock =
        Number.isInteger(layout.bytesPerBlock) && layout.bytesPerBlock > 0
          ? layout.bytesPerBlock
          : Number.isInteger(opts.bytesPerBlock) && opts.bytesPerBlock > 0
            ? opts.bytesPerBlock
            : defaultBytesPerBlock;

      const mipLevel =
        Number.isInteger(opts.mipLevel) && opts.mipLevel >= 0
          ? opts.mipLevel
          : Number.isInteger(layout.mipLevel) && layout.mipLevel >= 0
            ? layout.mipLevel
            : 0;
      const originObj =
        opts.origin && typeof opts.origin === 'object'
          ? opts.origin
          : layout.origin && typeof layout.origin === 'object'
            ? layout.origin
            : null;
      const originX =
        originObj && Number.isInteger(originObj.x) && originObj.x >= 0 ? originObj.x : 0;
      const originY =
        originObj && Number.isInteger(originObj.y) && originObj.y >= 0 ? originObj.y : 0;
      const arrayLayer =
        Number.isInteger(opts.arrayLayer) && opts.arrayLayer >= 0
          ? opts.arrayLayer
          : Number.isInteger(layout.arrayLayer) && layout.arrayLayer >= 0
            ? layout.arrayLayer
            : originObj && Number.isInteger(originObj.z) && originObj.z >= 0
              ? originObj.z
              : 0;
      const originZ =
        originObj && Number.isInteger(originObj.z) && originObj.z >= 0 ? originObj.z : arrayLayer;

      const dimension =
        opts.dimension !== undefined
          ? opts.dimension
          : layout.dimension !== undefined
            ? layout.dimension
            : (texMeta && texMeta.dimension) || texture.dimension || '2d';
      const depth =
        opts.depth !== undefined
          ? opts.depth
          : layout.depth !== undefined
            ? layout.depth
            : opts.depthOrArrayLayers !== undefined
              ? opts.depthOrArrayLayers
              : layout.depthOrArrayLayers !== undefined
                ? layout.depthOrArrayLayers
                : dimension === '3d'
                  ? (texMeta && texMeta.depthOrArrayLayers) || texture.depthOrArrayLayers || 1
                  : 1;

      const baseWidth = Math.max(1, (texMeta && texMeta.width) || texture.width || 1);
      const baseHeight = Math.max(1, (texMeta && texMeta.height) || texture.height || 1);
      const mipBaseW = mipLevel >= 31 ? 1 : Math.max(1, baseWidth >>> mipLevel);
      const mipBaseH = mipLevel >= 31 ? 1 : Math.max(1, baseHeight >>> mipLevel);
      const explicitW =
        Number.isInteger(layout.width) && layout.width > 0
          ? layout.width
          : Number.isInteger(opts.width) && opts.width > 0
            ? opts.width
            : 0;
      const explicitH =
        Number.isInteger(layout.height) && layout.height > 0
          ? layout.height
          : Number.isInteger(opts.height) && opts.height > 0
            ? opts.height
            : 0;

      const blocksX =
        Number.isInteger(layout.blocksX) && layout.blocksX > 0
          ? layout.blocksX
          : Number.isInteger(opts.blocksX) && opts.blocksX > 0
            ? opts.blocksX
            : Math.ceil((explicitW || mipBaseW) / blockWidth);
      const blocksY =
        Number.isInteger(layout.blocksY) && layout.blocksY > 0
          ? layout.blocksY
          : Number.isInteger(opts.blocksY) && opts.blocksY > 0
            ? opts.blocksY
            : Math.ceil((explicitH || mipBaseH) / blockHeight);
      const copyWidth =
        Number.isInteger(opts.copyWidth) && opts.copyWidth > 0
          ? opts.copyWidth
          : Number.isInteger(layout.copyWidth) && layout.copyWidth > 0
            ? layout.copyWidth
            : explicitW > 0
              ? Math.ceil(explicitW / blockWidth) * blockWidth
              : blocksX * blockWidth;
      const copyHeight =
        Number.isInteger(opts.copyHeight) && opts.copyHeight > 0
          ? opts.copyHeight
          : Number.isInteger(layout.copyHeight) && layout.copyHeight > 0
            ? layout.copyHeight
            : explicitH > 0
              ? Math.ceil(explicitH / blockHeight) * blockHeight
              : blocksY * blockHeight;
      const pitchInBlocks =
        Number.isInteger(layout.pitchInBlocks) && layout.pitchInBlocks > 0
          ? layout.pitchInBlocks
          : Number.isInteger(opts.pitchInBlocks) && opts.pitchInBlocks > 0
            ? opts.pitchInBlocks
            : blocksX;
      const pipeBankXor =
        layout.pipeBankXor !== undefined
          ? layout.pipeBankXor
          : opts.pipeBankXor !== undefined
            ? opts.pipeBankXor
            : 0;
      const srcByteOffset =
        Number.isInteger(layout.srcByteOffset) && layout.srcByteOffset >= 0
          ? layout.srcByteOffset
          : Number.isInteger(opts.srcByteOffset) && opts.srcByteOffset >= 0
            ? opts.srcByteOffset
            : 0;
      const dstByteOffset =
        Number.isInteger(layout.dstByteOffset) && layout.dstByteOffset >= 0
          ? layout.dstByteOffset
          : Number.isInteger(opts.dstByteOffset) && opts.dstByteOffset >= 0
            ? opts.dstByteOffset
            : 0;
      const rawSrcByteLimit =
        layout.srcByteLimit !== undefined ? layout.srcByteLimit : opts.srcByteLimit;
      const srcByteLimit =
        Number.isInteger(rawSrcByteLimit) && rawSrcByteLimit >= 0
          ? Math.min(rawSrcByteLimit, srcView.byteLength)
          : srcView.byteLength;
      const dstRowPitchBytes =
        layout.dstRowPitchBytes !== undefined ? layout.dstRowPitchBytes : opts.dstRowPitchBytes;
      const aspect =
        typeof opts.aspect === 'string'
          ? opts.aspect
          : typeof layout.aspect === 'string'
            ? layout.aspect
            : 'all';
      const swizzleMode =
        layout.swizzleMode !== undefined ? layout.swizzleMode : opts.swizzleMode;
      const d3d12Layout =
        layout.d3d12Layout !== undefined ? layout.d3d12Layout : opts.d3d12Layout;

      const detileDesc = {
        ...(swizzleMode !== undefined ? { swizzleMode } : {}),
        ...(d3d12Layout !== undefined ? { d3d12Layout } : {}),
        blocksX,
        blocksY,
        bytesPerBlock,
        blockWidth,
        blockHeight,
        copyWidth,
        copyHeight,
        pitchInBlocks,
        pipeBankXor,
        srcByteOffset,
        srcByteLimit,
        dstByteOffset,
        ...(dstRowPitchBytes !== undefined ? { dstRowPitchBytes } : {}),
        mipLevel,
        arrayLayer,
        origin: { x: originX, y: originY, z: originZ },
        aspect,
        dimension,
        depth,
      };

      // Mark texture dirty for #2530 clean-clear tracking and handle any pending deferred clear.
      if (typeof processor._noteTextureWrite === 'function') {
        const writeDepth = Number.isInteger(depth) && depth > 1 ? depth : 1;
        processor._noteTextureWrite(
          texId,
          mipLevel,
          originX,
          originY,
          originZ,
          copyWidth,
          copyHeight,
          writeDepth
        );
      }

      let fallbackReason = null;
      const detiler = processor._ensureGpuDetiler();
      if (!detiler) {
        fallbackReason = !processor._gpuDetilerEnabled
          ? 'gpu detiler disabled'
          : 'gpu detiler unavailable';
      } else if (typeof detiler.canDetile === 'function' && !detiler.canDetile(detileDesc)) {
        fallbackReason = 'layout unsupported by gpu detiler';
      } else if (typeof detiler.detileToTexture !== 'function') {
        fallbackReason = 'gpu detiler missing detileToTexture';
      } else {
        try {
          const uploadBytes = Math.ceil(srcView.byteLength / 4) * 4;
          const srcBuffer = processor._acquireGpuDetileSrcBuffer(uploadBytes);
          if (!srcBuffer) {
            fallbackReason = 'failed to allocate tiled staging buffer';
          } else {
            let encoder = opts.encoder || null;
            let ownsEncoder = false;
            let usedPendingEncoder = false;
            if (!encoder) {
              if (processor._pendingEncoder) {
                if (processor._hasPendingGpuDetile) {
                  processor._flushPendingUploads(false);
                  encoder = processor._ensurePendingEncoder();
                } else {
                  encoder = processor._pendingEncoder;
                }
                usedPendingEncoder = Boolean(encoder);
              } else if (typeof processor.device.createCommandEncoder === 'function') {
                encoder = processor.device.createCommandEncoder();
                ownsEncoder = true;
              }
            }

            if (!encoder) {
              fallbackReason = 'unable to acquire GPUCommandEncoder';
            } else {
              // #2392: Chunk srcBuffer upload <= maxWriteBufferChunkBytes with reusable
              // bounded scratch so large tiled textures never spike Dawn's upload ring.
              this._writeBufferChunkedDirect(processor, srcBuffer, 0, srcView);
              const dispatchRes = detiler.detileToTexture(encoder, {
                ...detileDesc,
                srcBuffer,
                dstTexture: texture,
              });
              if (dispatchRes && dispatchRes.ok) {
                if (ownsEncoder) {
                  if (typeof processor.device.queue.submit === 'function') {
                    processor.device.queue.submit([encoder.finish()]);
                  }
                } else if (usedPendingEncoder) {
                  processor._hasPendingUploadCommands = true;
                  processor._hasPendingGpuDetile = true;
                  this.recordPendingEncoderTextureWrite(processor, encoder, texture);
                }
                const bytesDetiled =
                  typeof dispatchRes.bytesDetiled === 'number' &&
                  Number.isFinite(dispatchRes.bytesDetiled) &&
                  dispatchRes.bytesDetiled >= 0
                    ? dispatchRes.bytesDetiled
                    : blocksX * blocksY * bytesPerBlock;
                processor._gpuDetileDispatches += 1;
                processor._gpuDetileBytes += bytesDetiled;
                return {
                  ok: true,
                  usedGpu: true,
                  fallback: false,
                  bytesDetiled,
                  bytesPerRow: dispatchRes.bytesPerRow,
                  rowsPerImage: dispatchRes.rowsPerImage,
                  workgroupsX: dispatchRes.workgroupsX,
                  workgroupsY: dispatchRes.workgroupsY,
                  copiedToTexture: dispatchRes.copiedToTexture !== false,
                  srcBuffer,
                };
              }
              fallbackReason =
                (dispatchRes && dispatchRes.reason) || 'gpu detile dispatch returned not ok';
            }
          }
        } catch (err) {
          fallbackReason = this._sanitizeGpuErrorDetail(err) || 'gpu detile dispatch threw';
        }
      }

      // Graceful bit-exact CPU fallback via detile2DReference + queue.writeTexture (never throws).
      processor._gpuDetileFallbackCount += 1;
      const api = processor._getGpuDetilerApi();
      const detileRef =
        typeof opts.detile2DReference === 'function'
          ? opts.detile2DReference
          : api && typeof api.detile2DReference === 'function'
            ? api.detile2DReference
            : null;
      if (!detileRef) {
        return {
          ok: false,
          usedGpu: false,
          fallback: true,
          reason: fallbackReason || 'gpu detiler unavailable',
          error: 'detile2DReference unavailable',
        };
      }

      const effectiveDepth = Number.isInteger(depth) && depth > 1 ? depth : 1;
      const tightRowBytes = blocksX * bytesPerBlock;
      const cpuRowPitchBytes =
        Number.isInteger(dstRowPitchBytes) && dstRowPitchBytes >= tightRowBytes
          ? dstRowPitchBytes
          : tightRowBytes;
      const sliceDstBytes = cpuRowPitchBytes * blocksY;
      let linearOut = null;
      let bytesWritten = 0;

      if (effectiveDepth === 1) {
        const refRes = detileRef(
          {
            ...(swizzleMode !== undefined ? { swizzleMode } : {}),
            ...(d3d12Layout !== undefined ? { d3d12Layout } : {}),
            blocksX,
            blocksY,
            bytesPerBlock,
            pitchInBlocks,
            pipeBankXor,
            srcByteOffset,
            srcByteLimit,
            dstByteOffset: 0,
            dstRowPitchBytes: cpuRowPitchBytes,
          },
          srcView
        );
        if (!refRes || !refRes.ok || !refRes.dstBytes) {
          return {
            ok: false,
            usedGpu: false,
            fallback: true,
            reason: fallbackReason || 'cpu fallback failed',
            error: (refRes && refRes.error) || 'detile2DReference failed',
          };
        }
        linearOut = refRes.dstBytes;
        bytesWritten = refRes.bytesWritten;
      } else {
        const footprintFn =
          api && typeof api.computeGfx10TiledFootprint2D === 'function'
            ? api.computeGfx10TiledFootprint2D
            : null;
        const decodeFn =
          api && typeof api.decodeD3d12Layout === 'function' ? api.decodeD3d12Layout : null;
        const resolvedMode =
          swizzleMode !== undefined
            ? swizzleMode
            : d3d12Layout !== undefined && decodeFn
              ? decodeFn(d3d12Layout)
              : 255;
        const sliceSrcFootprint = footprintFn
          ? footprintFn(resolvedMode, blocksX, blocksY, bytesPerBlock, pitchInBlocks)
          : 0;
        if (sliceSrcFootprint <= 0) {
          return {
            ok: false,
            usedGpu: false,
            fallback: true,
            reason: fallbackReason || 'unsupported 3d tiled layout',
            error: 'unsupported swizzleMode or bytesPerBlock',
          };
        }
        linearOut = new Uint8Array(sliceDstBytes * effectiveDepth);
        for (let z = 0; z < effectiveDepth; z += 1) {
          const refRes = detileRef(
            {
              swizzleMode: resolvedMode,
              blocksX,
              blocksY,
              bytesPerBlock,
              pitchInBlocks,
              pipeBankXor,
              srcByteOffset: srcByteOffset + z * sliceSrcFootprint,
              srcByteLimit,
              dstByteOffset: z * sliceDstBytes,
              dstRowPitchBytes: cpuRowPitchBytes,
            },
            srcView,
            linearOut
          );
          if (!refRes || !refRes.ok) {
            return {
              ok: false,
              usedGpu: false,
              fallback: true,
              reason: fallbackReason || 'cpu 3d fallback failed',
              error: (refRes && refRes.error) || 'detile2DReference failed',
            };
          }
          bytesWritten += refRes.bytesWritten;
        }
      }

      if (typeof processor.device.queue.writeTexture !== 'function') {
        return {
          ok: false,
          usedGpu: false,
          fallback: true,
          reason: fallbackReason || 'queue.writeTexture unavailable',
          error: 'device.queue.writeTexture unavailable',
        };
      }

      try {
        // #2543: Flush _pendingEncoder before CPU fallback queue.writeTexture if the same
        // texture already has a pending GPU detile or staged upload on _pendingEncoder.
        if (
          processor._pendingEncoder &&
          processor._hasPendingUploadCommands &&
          this.hasPendingEncoderTextureWrite(processor, processor._pendingEncoder, texture) &&
          typeof processor._flushPendingUploads === 'function'
        ) {
          processor._flushPendingUploads(false);
        }
        const maxTexChunk = this._getMaxDirectWriteTextureChunkBytes(processor);
        if (
          effectiveDepth === 1 &&
          linearOut.byteLength > maxTexChunk &&
          cpuRowPitchBytes > 0 &&
          copyHeight > blockHeight &&
          originY % blockHeight === 0
        ) {
          const maxBlockRows = Math.max(1, Math.floor(maxTexChunk / cpuRowPitchBytes));
          const chunkH = maxBlockRows * blockHeight;
          for (let yOff = 0; yOff < copyHeight; yOff += chunkH) {
            const sliceH = Math.min(chunkH, copyHeight - yOff);
            const sliceBlockRows = Math.ceil(sliceH / blockHeight);
            const byteStart = (yOff / blockHeight) * cpuRowPitchBytes;
            const byteEnd = Math.min(linearOut.byteLength, byteStart + sliceBlockRows * cpuRowPitchBytes);
            if (byteStart >= byteEnd) {
              break;
            }
            processor.device.queue.writeTexture(
              {
                texture,
                mipLevel,
                origin: { x: originX, y: originY + yOff, z: originZ },
                aspect,
              },
              linearOut.subarray(byteStart, byteEnd),
              {
                offset: 0,
                bytesPerRow: cpuRowPitchBytes,
                rowsPerImage: sliceBlockRows,
              },
              {
                width: copyWidth,
                height: sliceH,
                depthOrArrayLayers: 1,
              }
            );
          }
        } else {
          processor.device.queue.writeTexture(
            {
              texture,
              mipLevel,
              origin: { x: originX, y: originY, z: originZ },
              aspect,
            },
            linearOut,
            {
              offset: 0,
              bytesPerRow: cpuRowPitchBytes,
              rowsPerImage: blocksY,
            },
            {
              width: copyWidth,
              height: copyHeight,
              depthOrArrayLayers: effectiveDepth,
            }
          );
        }
        linearOut = null;
        return {
          ok: true,
          usedGpu: false,
          fallback: true,
          reason: fallbackReason,
          bytesDetiled: bytesWritten,
          bytesPerRow: cpuRowPitchBytes,
          rowsPerImage: blocksY,
        };
      } catch (err) {
        return {
          ok: false,
          usedGpu: false,
          fallback: true,
          reason: fallbackReason,
          error: this._sanitizeGpuErrorDetail(err) || 'queue.writeTexture failed',
        };
      }
    }

    /**
     * #2269: Object-argument wrapper around `writeTiledTextureToGpu`.
     *
     * @param {object} params
     */
    detileTiledTextureUpload(processor, params) {
      if (!params || typeof params !== 'object') {
        return { ok: false, usedGpu: false, fallback: false, error: 'missing params' };
      }
      const texId = params.textureId !== undefined ? params.textureId : params.texId;
      const tiledBytes =
        params.tiledBytes !== undefined
          ? params.tiledBytes
          : params.data !== undefined
            ? params.data
            : params.bytes;
      const layoutDesc =
        params.layoutDesc && typeof params.layoutDesc === 'object'
          ? params.layoutDesc
          : params.layout && typeof params.layout === 'object'
            ? params.layout
            : params;
      const opts =
        params.options && typeof params.options === 'object' ? params.options : params;
      return processor.writeTiledTextureToGpu(texId, tiledBytes, layoutDesc, opts);
    }

    handleClearTexture(processor, view, payloadOffset) {
      const textureId = view.getUint32(payloadOffset, true);
      const result = processor._clearTextureById(textureId);
      if (result.status === 'invalid' && result.error) {
        processor._recordOpValidationError('ClearTexture', result.error);
      } else if (
        result.status === 'cleared' &&
        processor._textureTwins &&
        typeof processor._textureTwins.markTextureWritten === 'function'
      ) {
        processor._textureTwins.markTextureWritten(textureId);
      }
    }

    resolveCopyTextureInfo(processor, textureId, extTextureMetaMap = null) {
      const extMeta =
        extTextureMetaMap && typeof extTextureMetaMap.get === 'function'
          ? extTextureMetaMap.get(textureId) || null
          : null;
      const base = processor._resolveClearTextureInfo(textureId, extMeta);
      if (!base) {
        return null;
      }
      let tpMeta = null;
      let bc3dFallback = Boolean(extMeta && extMeta.bcFallback && base.dimension === '3d');
      let promoted1D = Boolean(extMeta && extMeta.promoted1DTo2D);
      let ext = processor.extension;
      while (ext) {
        if (!tpMeta && ext._textureMeta && typeof ext._textureMeta.get === 'function') {
          tpMeta = ext._textureMeta.get(textureId) || null;
        }
        if (
          !bc3dFallback &&
          ext._bc3dFallbackTextures &&
          typeof ext._bc3dFallbackTextures.has === 'function' &&
          ext._bc3dFallbackTextures.has(textureId)
        ) {
          bc3dFallback = true;
        }
        if (
          !bc3dFallback &&
          ext.textureMeta &&
          typeof ext.textureMeta.get === 'function'
        ) {
          const rm = ext.textureMeta.get(textureId);
          if (rm) {
            if (rm.bcFallback && base.dimension === '3d') bc3dFallback = true;
            if (rm.promoted1DTo2D) promoted1D = true;
          }
        }
        ext = ext.next || null;
      }
      const localMeta = processor._textureMeta.get(textureId) || null;
      if (tpMeta && tpMeta.promoted1DTo2D) promoted1D = true;
      if (localMeta && localMeta.promoted1DTo2D) promoted1D = true;
      return {
        ...base,
        promoted1D,
        bc3dFallback,
      };
    }

    _getTextureCopyTranscodeApi() {
      if (this._textureCopyTranscodeApi) {
        return this._textureCopyTranscodeApi;
      }
      const api = resolveTextureCopyTranscodeApi();
      if (api) {
        this._textureCopyTranscodeApi = api;
      }
      return api;
    }

    _deferTranscodeScratchDestroy(processor, buffer, byteSize) {
      if (!buffer || typeof buffer.destroy !== 'function') {
        return;
      }
      if (
        processor &&
        Array.isArray(processor._deferredGpuDestroys) &&
        processor._deferredGpuDestroysSet &&
        processor._inFlightDeferredDestroys
      ) {
        if (
          !processor._inFlightDeferredDestroys.has(buffer) &&
          !processor._deferredGpuDestroysSet.has(buffer)
        ) {
          processor._deferredGpuDestroysSet.add(buffer);
          processor._deferredGpuDestroys.push(buffer);
          if (byteSize > 0) {
            if (processor._deferredResourceBytes !== null) {
              processor._deferredResourceBytes.set(buffer, byteSize);
            }
            processor._pendingDeferredDestroyBytes += byteSize;
            processor._queuedDeferredDestroyBytes =
              (typeof processor._queuedDeferredDestroyBytes === 'number'
                ? processor._queuedDeferredDestroyBytes
                : 0) + byteSize;
          }
          if (
            processor._pendingDeferredDestroyBytes > ASYNC_DEFERRED_DESTROY_FLUSH_BYTES &&
            processor._deferredGpuDestroys.length > 0
          ) {
            this._maybeScheduleAsyncDeferredDestroyFlush(processor);
          }
        }
        return;
      }
      try {
        buffer.destroy();
      } catch (_) {
        // Ignore teardown errors on already-destroyed or lost-device resources.
      }
    }

    encodeCopyTextureOnEncoder(encoder, copyParams, processor = null) {
      if (
        copyParams &&
        ((copyParams.srcTexture && copyParams.srcTexture.destroyed === true) ||
          (copyParams.dstTexture && copyParams.dstTexture.destroyed === true))
      ) {
        return;
      }
      if (copyParams && copyParams.transcode) {
        const transcodeApi = this._getTextureCopyTranscodeApi();
        if (!transcodeApi || typeof transcodeApi.encodeTextureCopyTranscodeOnEncoder !== 'function') {
          throw new Error('transcode helper unavailable');
        }
        const device = processor && processor.device ? processor.device : copyParams.device || null;
        let scratchPool = copyParams.scratchPool || null;
        if (!scratchPool && processor) {
          if (!processor._transcodeScratchPool && typeof transcodeApi.createTextureCopyTranscodeScratchPool === 'function') {
            processor._transcodeScratchPool = transcodeApi.createTextureCopyTranscodeScratchPool();
          }
          scratchPool = processor._transcodeScratchPool || null;
        }
        const res = transcodeApi.encodeTextureCopyTranscodeOnEncoder(
          encoder,
          device,
          copyParams,
          scratchPool,
          processor
            ? (buf, bytes) => this._deferTranscodeScratchDestroy(processor, buf, bytes)
            : null
        );
        if (processor && processor._textureTwins) {
          if (Number.isInteger(copyParams.dstTextureId) && copyParams.dstTextureId > 0) {
            processor._textureTwins.markTextureWritten(copyParams.dstTextureId);
          } else if (copyParams.dstTexture) {
            processor._textureTwins.markTextureObjectWritten(copyParams.dstTexture);
          }
        }
        return res;
      }
      if (!encoder || typeof encoder.copyTextureToTexture !== 'function') {
        throw new Error('encoder lacks copyTextureToTexture');
      }
      encoder.copyTextureToTexture(
        {
          texture: copyParams.srcTexture,
          mipLevel: copyParams.srcMip,
          origin: { x: copyParams.srcX, y: copyParams.srcY, z: copyParams.srcZ },
          aspect: 'all',
        },
        {
          texture: copyParams.dstTexture,
          mipLevel: copyParams.dstMip,
          origin: { x: copyParams.dstX, y: copyParams.dstY, z: copyParams.dstZ },
          aspect: 'all',
        },
        {
          width: copyParams.width,
          height: copyParams.height,
          depthOrArrayLayers: copyParams.depthOrArrayLayers,
        }
      );
      if (processor && processor._textureTwins) {
        if (Number.isInteger(copyParams.dstTextureId) && copyParams.dstTextureId > 0) {
          processor._textureTwins.markTextureWritten(copyParams.dstTextureId);
        } else if (copyParams.dstTexture) {
          processor._textureTwins.markTextureObjectWritten(copyParams.dstTexture);
        }
      }
    }

    /**
     * CopyTexture (opcode 62, kGpuOpcodeCopyTexture): validate against tracked texture geometry
     * (mirroring native_executor.cpp record_texture_copy / record_texture_transcode_copy) and
     * encode WebGPU copyTextureToTexture (or scratch-buffer copyTextureToBuffer ->
     * copyBufferToTexture when reserved & kCopyTextureTranscode) in stream order, ending any
     * active render/compute pass and flushing pending staged uploads.
     */
    copyTextureFromView(processor, view, payloadOffset, extTextureMetaMap = null) {
      const dstId = view.getUint32(payloadOffset, true);
      const srcId = view.getUint32(payloadOffset + 4, true);
      const dstMip = view.getUint32(payloadOffset + 8, true);
      const srcMip = view.getUint32(payloadOffset + 12, true);
      const dstX = view.getUint32(payloadOffset + 16, true);
      const dstY = view.getUint32(payloadOffset + 20, true);
      const dstZ = view.getUint32(payloadOffset + 24, true);
      const srcX = view.getUint32(payloadOffset + 28, true);
      const srcY = view.getUint32(payloadOffset + 32, true);
      const srcZ = view.getUint32(payloadOffset + 36, true);
      const width = view.getUint32(payloadOffset + 40, true);
      const height = view.getUint32(payloadOffset + 44, true);
      const depthOrArrayLayers = view.getUint32(payloadOffset + 48, true);
      const reserved = view.getUint32(payloadOffset + 52, true);
      const isTranscode = ((reserved >>> 0) & COPY_TEXTURE_FLAG_TRANSCODE) !== 0;

      const dstInfo = processor._resolveCopyTextureInfo(dstId, extTextureMetaMap);
      const srcInfo = processor._resolveCopyTextureInfo(srcId, extTextureMetaMap);
      if (!dstInfo || !srcInfo) {
        processor._copyTextureStats.missing += 1;
        return {
          status: 'missing',
          error: `CopyTexture: unknown texture ${!dstInfo ? dstId : srcId}`,
        };
      }
      if (
        (srcInfo.texture && srcInfo.texture.destroyed === true) ||
        (dstInfo.texture && dstInfo.texture.destroyed === true)
      ) {
        processor._copyTextureStats.missing += 1;
        return {
          status: 'missing',
          error: `CopyTexture: destroyed texture ${srcInfo.texture && srcInfo.texture.destroyed === true ? srcId : dstId}`,
        };
      }

      let copyParams;
      if (isTranscode) {
        const transcodeApi = this._getTextureCopyTranscodeApi();
        if (!transcodeApi || typeof transcodeApi.planTextureCopyTranscode !== 'function') {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: transcode helper unavailable',
          };
        }
        const maxBufferSize =
          processor.device &&
          processor.device.limits &&
          typeof processor.device.limits.maxBufferSize === 'number'
            ? processor.device.limits.maxBufferSize
            : 0;
        const planned = transcodeApi.planTextureCopyTranscode(
          dstInfo,
          srcInfo,
          {
            dstId,
            srcId,
            dstMip,
            srcMip,
            dstX,
            dstY,
            dstZ,
            srcX,
            srcY,
            srcZ,
            width,
            height,
            depthOrArrayLayers,
            reserved,
          },
          maxBufferSize > 0 ? { maxBufferSize } : null
        );
        if (planned.status === 'noop') {
          processor._copyTextureStats.noop += 1;
          return { status: 'noop' };
        }
        if (planned.status !== 'valid' || !planned.plan) {
          if (planned.status === 'missing') {
            processor._copyTextureStats.missing += 1;
          } else {
            processor._copyTextureStats.invalid += 1;
          }
          return {
            status: planned.status || 'invalid',
            error: planned.error || 'CopyTexture: invalid block reinterpretation',
          };
        }
        const p = planned.plan;
        copyParams = {
          transcode: true,
          srcTexture: srcInfo.texture,
          dstTexture: dstInfo.texture,
          dstTextureId: dstId,
          srcMip,
          dstMip,
          srcX,
          srcY,
          srcZ,
          dstX,
          dstY,
          dstZ,
          width: p.srcWidth,
          height: p.srcHeight,
          dstWidth: p.dstWidth,
          dstHeight: p.dstHeight,
          depthOrArrayLayers: p.depthOrArrayLayers,
          bytesPerRow: p.bytesPerRow,
          rowsPerImage: p.rowsPerImage,
          requiredBytes: p.requiredBytes,
        };
      } else {
        if (
          dstInfo.dimension !== srcInfo.dimension ||
          (dstInfo.dimension !== '2d' && dstInfo.dimension !== '3d') ||
          dstInfo.promoted1D ||
          srcInfo.promoted1D ||
          dstInfo.bc3dFallback ||
          srcInfo.bc3dFallback
        ) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: textures are not both 2D or both 3D',
          };
        }

        const dstBaseFmt = TEXTURE_SRGB_TO_LINEAR[dstInfo.format] || dstInfo.format;
        const srcBaseFmt = TEXTURE_SRGB_TO_LINEAR[srcInfo.format] || srcInfo.format;
        if (!dstBaseFmt || dstBaseFmt !== srcBaseFmt || dstInfo.sampleCount !== srcInfo.sampleCount) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: formats or sample counts are not copy-compatible',
          };
        }

        if (typeof srcInfo.usage === 'number' && srcInfo.usage !== 0 && (srcInfo.usage & TEXTURE_USAGE.COPY_SRC) === 0) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: `CopyTexture: source texture ${srcId} lacks COPY_SRC usage`,
          };
        }
        if (typeof dstInfo.usage === 'number' && dstInfo.usage !== 0 && (dstInfo.usage & TEXTURE_USAGE.COPY_DST) === 0) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: `CopyTexture: destination texture ${dstId} lacks COPY_DST usage`,
          };
        }

        if (srcMip >= srcInfo.mipLevelCount || dstMip >= dstInfo.mipLevelCount) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: mip level out of range',
          };
        }

        if (width === 0 || height === 0 || depthOrArrayLayers === 0) {
          processor._copyTextureStats.noop += 1;
          return { status: 'noop' };
        }

        const isCompressed = (this._textureBlockFormatBytes[dstInfo.format] || 0) > 0;
        const bw = isCompressed ? 4 : 1;
        const bh = isCompressed ? 4 : 1;
        const is3D = dstInfo.dimension === '3d';

        const sw = roundUpToBlock(computeMipDim(srcInfo.width, srcMip), bw);
        const sh = roundUpToBlock(computeMipDim(srcInfo.height, srcMip), bh);
        const dw = roundUpToBlock(computeMipDim(dstInfo.width, dstMip), bw);
        const dh = roundUpToBlock(computeMipDim(dstInfo.height, dstMip), bh);
        const sd = is3D ? computeMipDim(srcInfo.depthOrArrayLayers, srcMip) : srcInfo.depthOrArrayLayers;
        const dd = is3D ? computeMipDim(dstInfo.depthOrArrayLayers, dstMip) : dstInfo.depthOrArrayLayers;

        if (
          srcX + width > sw ||
          srcY + height > sh ||
          srcZ + depthOrArrayLayers > sd ||
          dstX + width > dw ||
          dstY + height > dh ||
          dstZ + depthOrArrayLayers > dd
        ) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: region out of range',
          };
        }

        if (
          (bw > 1 && (srcX % bw !== 0 || dstX % bw !== 0 || width % bw !== 0)) ||
          (bh > 1 && (srcY % bh !== 0 || dstY % bh !== 0 || height % bh !== 0))
        ) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: compressed region is not block aligned',
          };
        }

        const sameTexture =
          srcId === dstId ||
          (srcInfo.texture !== undefined &&
            srcInfo.texture !== null &&
            srcInfo.texture === dstInfo.texture);
        if (sameTexture && srcMip === dstMip) {
          const layersOverlap =
            is3D ||
            (srcZ < dstZ + depthOrArrayLayers && dstZ < srcZ + depthOrArrayLayers);
          if (layersOverlap) {
            processor._copyTextureStats.invalid += 1;
            return {
              status: 'invalid',
              error: 'CopyTexture: overlapping same-texture subresource copy is forbidden by WebGPU',
            };
          }
        }

        const wholeOnly = this._clearTextureDepthStencilFormats.has(dstInfo.format) || dstInfo.sampleCount > 1;
        if (
          wholeOnly &&
          (width !== sw ||
            height !== sh ||
            depthOrArrayLayers !== sd ||
            sw !== dw ||
            sh !== dh ||
            sd !== dd ||
            srcX !== 0 ||
            srcY !== 0 ||
            srcZ !== 0 ||
            dstX !== 0 ||
            dstY !== 0 ||
            dstZ !== 0)
        ) {
          processor._copyTextureStats.invalid += 1;
          return {
            status: 'invalid',
            error: 'CopyTexture: depth/stencil or multisampled textures are copied whole',
          };
        }

        copyParams = {
          srcTexture: srcInfo.texture,
          dstTexture: dstInfo.texture,
          dstTextureId: dstId,
          srcMip,
          dstMip,
          srcX,
          srcY,
          srcZ,
          dstX,
          dstY,
          dstZ,
          width,
          height,
          depthOrArrayLayers,
        };
      }

      // #2530: Mark destination texture dirty by CopyTexture, and flush any pending deferred clear
      // on either source or destination so the copy observes exact zeroed state and isn't wiped.
      if (
        processor._textureClearTracker &&
        typeof processor._textureClearTracker.noteCopy === 'function'
      ) {
        const needsClearFlush = processor._textureClearTracker.noteCopy(dstId, srcId);
        if (needsClearFlush && typeof processor._flushPendingTextureClearsForIds === 'function') {
          processor._flushPendingTextureClearsForIds(srcId, dstId);
        }
      }

      // Selective flush: only flush _pendingEncoder when srcTexture or dstTexture actually has
      // pending staged uploads or GPU detiles on _pendingEncoder (never flush for unrelated textures;
      // preserves #2553/#2556 detile/write ordering invariants).
      if (processor._pendingEncoder && processor._hasPendingUploadCommands) {
        const srcPending = this.hasPendingEncoderUploadOrDetile(
          processor,
          processor._pendingEncoder,
          copyParams.srcTexture
        );
        const dstPending =
          !srcPending &&
          this.hasPendingEncoderUploadOrDetile(
            processor,
            processor._pendingEncoder,
            copyParams.dstTexture
          );
        if (srcPending || dstPending) {
          processor._flushPendingUploads(false);
        }
      }

      // If pass commands are already queued in this frame, enqueue the copy in stream order so any
      // open render/compute pass finishes before the copy runs on the frame's encoder.
      if (processor._passCommands.length > 0) {
        if (copyParams && copyParams.srcTexture) {
          this._queuedCopyTextures.add(copyParams.srcTexture);
        }
        if (copyParams && copyParams.dstTexture) {
          this._queuedCopyTextures.add(copyParams.dstTexture);
        }
        processor._passCommands.push({
          type: 'copyTexture',
          copyParams,
          _wgpuMeta: { kind: isTranscode ? 'CopyTextureTranscode' : 'CopyTexture' },
          run: (pc) => {
            if (pc && typeof pc.endPass === 'function') {
              pc.endPass();
            }
            processor._encodeCopyTextureOnEncoder(pc ? pc.encoder : null, copyParams);
          },
        });
        processor._copyTextureStats.copied += 1;
        if (isTranscode) {
          processor._copyTextureStats.transcoded = (processor._copyTextureStats.transcoded || 0) + 1;
        }
        return { status: 'copied', queued: true, transcoded: isTranscode };
      }

      // No prior pass commands in this frame: batch onto _pendingEncoder instead of creating &
      // submitting a standalone CommandEncoder per copy. Track src/dst on _pendingEncoder so any
      // subsequent direct queue.writeTexture touching either texture flushes _pendingEncoder first.
      if (
        !processor.device ||
        typeof processor.device.createCommandEncoder !== 'function' ||
        !processor.device.queue ||
        typeof processor.device.queue.submit !== 'function'
      ) {
        processor._copyTextureStats.invalid += 1;
        return {
          status: 'invalid',
          error: 'CopyTexture: device lacks createCommandEncoder or queue.submit',
        };
      }
      try {
        if (typeof processor._ensurePendingEncoder === 'function') {
          const encoder = processor._ensurePendingEncoder();
          if (encoder) {
            processor._encodeCopyTextureOnEncoder(encoder, copyParams);
            processor._hasPendingUploadCommands = true;
            processor._hasPendingBatchedCopyOrClear = true;
            this.recordPendingEncoderCopyOrClearTexture(processor, encoder, copyParams.srcTexture);
            this.recordPendingEncoderCopyOrClearTexture(processor, encoder, copyParams.dstTexture);
            processor._copyTextureStats.copied += 1;
            processor._copyTextureStats.batched = (processor._copyTextureStats.batched || 0) + 1;
            if (isTranscode) {
              processor._copyTextureStats.transcoded = (processor._copyTextureStats.transcoded || 0) + 1;
            }
            return { status: 'copied', queued: false, batched: true, transcoded: isTranscode };
          }
        }
        const encoder = processor.device.createCommandEncoder();
        processor._encodeCopyTextureOnEncoder(encoder, copyParams);
        processor.device.queue.submit([encoder.finish()]);
        if (isTranscode && Array.isArray(processor._deferredGpuDestroys) && processor._deferredGpuDestroys.length > 0) {
          processor._drainDeferredGpuDestroys(null, this._drainDeferredOptsDeferred);
        }
        processor._copyTextureStats.copied += 1;
        if (isTranscode) {
          processor._copyTextureStats.transcoded = (processor._copyTextureStats.transcoded || 0) + 1;
        }
        return { status: 'copied', queued: false, transcoded: isTranscode };
      } catch (err) {
        processor._copyTextureStats.invalid += 1;
        return {
          status: 'invalid',
          error: `CopyTexture: ${String(err && err.message ? err.message : err)}`,
        };
      }
    }

    handleCopyTexture(processor, view, payloadOffset) {
      const result = processor._copyTextureFromView(view, payloadOffset);
      if ((result.status === 'invalid' || result.status === 'missing') && result.error) {
        processor._recordOpValidationError('CopyTexture', result.error);
      }
    }

    handleCreateSampler(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const addressModeU = ADDRESS_MODE_NAMES[view.getUint32(payloadOffset + 4, true)] || 'clamp-to-edge';
      const addressModeV = ADDRESS_MODE_NAMES[view.getUint32(payloadOffset + 8, true)] || 'clamp-to-edge';
      const addressModeW = ADDRESS_MODE_NAMES[view.getUint32(payloadOffset + 12, true)] || 'clamp-to-edge';
      const magFilter = FILTER_MODE_NAMES[view.getUint32(payloadOffset + 16, true)] || 'nearest';
      const minFilter = FILTER_MODE_NAMES[view.getUint32(payloadOffset + 20, true)] || 'nearest';
      const mipmapFilter = FILTER_MODE_NAMES[view.getUint32(payloadOffset + 24, true)] || 'nearest';
      const maxAnisotropy = Math.max(1, view.getUint32(payloadOffset + 28, true));

      const prevSampler = processor.samplers.get(id);
      if (prevSampler) {
        if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
          processor._invalidateBindGroupReuseFor(`smp:${id}`, prevSampler);
        }
        this._pruneBindGroupMetaForResource(processor, `smp:${id}`, prevSampler);
      }
      const sampler = processor.device.createSampler({
        addressModeU,
        addressModeV,
        addressModeW,
        magFilter,
        minFilter,
        mipmapFilter,
        maxAnisotropy,
      });
      processor.samplers.set(id, sampler);
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('sampler', id, sampler, {
          byteSize: 0,
          label: `sampler:${id}`,
        });
      }
    }

    handleCreateComputePipeline(processor, view, payloadOffset) {
      const built = processor._buildComputePipelineDescriptorV1(view, payloadOffset);
      if (!built) return;
      const csGen = processor._shaderModuleGenerations.get(built.csShaderId) || 0;
      const computeFastKey = `v1c:${csGen}:${built.reflected ? 'r' : 'a'}`;
      let pipeline;
      try {
        if (processor.pipelineCache && typeof processor.pipelineCache.getFastComputePipeline === 'function') {
          pipeline = processor.pipelineCache.getFastComputePipeline(computeFastKey, built.descriptor);
        } else if (
          processor.pipelineCache &&
          typeof processor.pipelineCache.getOrCreateComputePipeline === 'function'
        ) {
          pipeline = processor.pipelineCache.getOrCreateComputePipeline(built.descriptor, computeFastKey);
        } else {
          pipeline = processor.device.createComputePipeline(built.descriptor);
        }
      } catch (err) {
        if (!processor._pendingRangedPipelines.has(built.id)) {
          processor._recordOpValidationError('CreateComputePipeline', err);
        }
        return;
      }
      if (!pipeline) {
        // W268 negative-cached (quarantined) or failed compute pipeline compile — skip cleanly.
        return;
      }
      processor._computePipelineMeta.set(built.id, { csShaderId: built.csShaderId });
      processor._registerComputePipelineV1(built.id, pipeline);
    }

    /**
     * Decode a v1 CreateComputePipeline payload into a descriptor (reflected explicit layout when
     * available, else 'auto'). Records the reflected bind group layouts for getBindGroupLayout().
     *
     * @returns {{ id: number, csShaderId: number, reflected: boolean, descriptor: GPUComputePipelineDescriptor } | null}
     */
    buildComputePipelineDescriptorV1(processor, view, payloadOffset) {
      const id = view.getUint32(payloadOffset, true);
      const csShaderId = view.getUint32(payloadOffset + 4, true);
      // Reserved flags at payloadOffset + 8 and reserved at payloadOffset + 12.

      const csEntry = processor.ensureShaderModule(csShaderId);
      if (!csEntry) return null;

      const csRefl = processor._resolveShaderReflection(csShaderId, csEntry, 'compute');
      const reflected = csRefl
        ? processor._buildReflectedPipelineLayout([csRefl], `compute-pipeline-${id}`)
        : null;
      if (reflected) {
        processor._computePipelineBindGroupLayouts.set(id, reflected.bindGroupLayouts);
        processor._computePipelineReflectionGroups.set(id, reflected.groupDescriptors || []);
      } else {
        processor._computePipelineBindGroupLayouts.delete(id);
        processor._computePipelineReflectionGroups.delete(id);
      }

      return {
        id,
        csShaderId,
        reflected: Boolean(reflected),
        descriptor: {
          layout: reflected ? reflected.pipelineLayout : 'auto',
          compute: {
            module: csEntry.module,
            entryPoint: csRefl && csRefl.entryPoint ? csRefl.entryPoint : 'cs_main',
          },
        },
      };
    }

    registerComputePipelineV1(processor, id, pipeline) {
      const prevCompute = processor.computePipelines.get(id);
      if (prevCompute && prevCompute !== pipeline) {
        processor._invalidateBindGroupReuseFor(`pipe:${id}`, prevCompute);
      }
      processor.computePipelines.set(id, pipeline);
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('computePipeline', id, pipeline, {
          byteSize: 0,
          label: `computePipeline:${id}`,
        });
      }
      if (typeof processor._evictColdShaderModules === 'function') {
        processor._evictColdShaderModules();
      }
    }

    handleCreateBindGroup(processor, view, payloadOffset, payloadBytes) {
      const id = view.getUint32(payloadOffset, true);
      const pipelineId = view.getUint32(payloadOffset + 4, true);
      const groupIndex = view.getUint32(payloadOffset + 8, true);
      const entryCount = view.getUint32(payloadOffset + 12, true);
      if (16 + entryCount * 32 > payloadBytes) {
        processor._recordOpValidationError(
          'CreateBindGroup',
          `bind group ${id}: truncated payload (${payloadBytes}B < ${16 + entryCount * 32}B)`
        );
        return;
      }

      const renderPipeline = processor.pipelines.get(pipelineId);
      const computePipeline = processor.computePipelines.get(pipelineId);
      const pipeline = renderPipeline || computePipeline;
      const pipeMeta = processor._pipelineMeta.get(pipelineId) || null;
      const renderStateExt = processor._getRenderStateExtension();

      let layout = null;
      let layoutDepKey = pipeline ? `pipe:${pipelineId}` : `bgl:${pipelineId}`;
      if (!pipeline) {
        const bglRec =
          renderStateExt && renderStateExt.bindGroupLayouts
            ? renderStateExt.bindGroupLayouts.get(pipelineId)
            : null;
        const pendingLayout =
          bglRec && bglRec.layout
            ? null
            : processor._pendingAsyncPipelineBindGroupLayout(pipelineId, groupIndex);
        if (bglRec && bglRec.layout) {
          layout = bglRec.layout;
        } else if (pendingLayout) {
          layout = pendingLayout;
          layoutDepKey = `pipe:${pipelineId}`;
        } else {
          processor._recordOpValidationError(
            'CreateBindGroup',
            `bind group ${id}: unknown pipeline or bind group layout ${pipelineId}`
          );
          return;
        }
      } else if (pipeMeta && pipeMeta.isFallback) {
        try {
          layout = processor.getBindGroupLayout(pipelineId, groupIndex);
        } catch (_) {
          layout = null;
        }
      } else {
        try {
          layout = processor.getBindGroupLayout(pipelineId, groupIndex);
        } catch (err) {
          processor._recordOpValidationError('CreateBindGroup', err);
          return;
        }
        if (!layout) {
          processor._recordOpValidationError(
            'CreateBindGroup',
            `bind group ${id}: pipeline ${pipelineId} has no bind group layout for @group(${groupIndex})`
          );
          return;
        }
      }

      const layoutGroupForSynth = processor._getBindGroupLayoutEntriesForSynthesis(
        pipelineId,
        groupIndex,
        pipeMeta,
        renderStateExt
      );
      const layoutEntriesArr = Array.isArray(layoutGroupForSynth)
        ? layoutGroupForSynth
        : layoutGroupForSynth && Array.isArray(layoutGroupForSynth.entries)
          ? layoutGroupForSynth.entries
          : null;

      const entries = [];
      const depKeys = [`bg:${id}`, layoutDepKey];
      let hasCbv = false;
      let hasTexture = false;
      let hasSampler = false;
      for (let i = 0; i < entryCount; i++) {
        const entryOffset = payloadOffset + 16 + i * 32;
        const binding = view.getUint32(entryOffset, true);
        const resourceType = view.getUint32(entryOffset + 4, true);
        const resourceId = view.getUint32(entryOffset + 8, true);
        const offset = Number(view.getBigUint64(entryOffset + 16, true));
        const size = Number(view.getBigUint64(entryOffset + 24, true));

        if (resourceType === BIND_RESOURCE_TYPE.BUFFER) {
          const buffer = processor.buffers.get(resourceId);
          if (!buffer || buffer.destroyed === true) {
            processor._recordOpValidationError(
              'CreateBindGroup',
              `bind group ${id}: binding ${binding} unknown buffer ${resourceId}`
            );
            return;
          }
          const resource = { buffer, offset };
          if (size > 0) {
            resource.size = size;
          }
          hasCbv = true;
          depKeys.push(`buf:${resourceId}`);
          entries.push({ binding, resource });
        } else if (resourceType === BIND_RESOURCE_TYPE.TEXTURE_VIEW) {
          const texture = processor.textures.get(resourceId) || null;
          let layoutEntry = null;
          if (layoutEntriesArr !== null) {
            for (let li = 0; li < layoutEntriesArr.length; li += 1) {
              const cand = layoutEntriesArr[li];
              if (cand && cand.binding === binding) {
                layoutEntry = cand;
                break;
              }
            }
          }
          let textureView = null;
          if (texture && texture.destroyed === true) {
            textureView = null;
          } else if (texture && typeof texture.createView === 'function') {
            const texMeta = processor._textureMeta ? processor._textureMeta.get(resourceId) || null : null;
            const texFmt =
              (typeof texture.format === 'string' && texture.format) ||
              (texMeta && typeof texMeta.format === 'string' && texMeta.format) ||
              (texture.desc && typeof texture.desc.format === 'string' && texture.desc.format) ||
              null;
            const texDim =
              (typeof texture.dimension === 'string' && texture.dimension) ||
              (texMeta && typeof texMeta.dimension === 'string' && texMeta.dimension) ||
              (texture.desc && typeof texture.desc.dimension === 'string' && texture.desc.dimension) ||
              '2d';
            const isCombinedDepthStencil = Boolean(
              texFmt && Object.prototype.hasOwnProperty.call(COMBINED_DEPTH_STENCIL_ASPECT_FORMATS, texFmt)
            );
            if (isCombinedDepthStencil) {
              const wantAspect =
                layoutEntry && layoutEntry.texture && layoutEntry.texture.sampleType === 'uint'
                  ? 'stencil-only'
                  : 'depth-only';
              const wantViewDim =
                layoutEntry && layoutEntry.texture && layoutEntry.texture.viewDimension
                  ? layoutEntry.texture.viewDimension
                  : null;
              const aspectViewDesc = wantViewDim
                ? { aspect: wantAspect, dimension: wantViewDim }
                : wantAspect === 'stencil-only'
                  ? FROZEN_ASPECT_VIEW_DESC_STENCIL
                  : FROZEN_ASPECT_VIEW_DESC_DEPTH;
              textureView = processor._createSafeTextureView(texture, aspectViewDesc, resourceId);
            } else if (layoutEntry && layoutEntry.storageTexture) {
              const wantDim =
                texDim === '3d'
                  ? '3d'
                  : layoutEntry.storageTexture.viewDimension || '2d';
              const storageViewDesc =
                FROZEN_STORAGE_VIEW_DESCS[wantDim] ||
                (wantDim === '2d'
                  ? FROZEN_STORAGE_VIEW_DESCS['2d']
                  : {
                      dimension: wantDim,
                      baseMipLevel: 0,
                      mipLevelCount: 1,
                      usage: TEXTURE_USAGE.STORAGE_BINDING,
                    });
              textureView = processor._createSafeTextureView(texture, storageViewDesc, resourceId);
            } else if (
              layoutEntry &&
              layoutEntry.texture &&
              typeof layoutEntry.texture.viewDimension === 'string' &&
              layoutEntry.texture.viewDimension !== '' &&
              (layoutEntry.texture.viewDimension === 'cube' ||
                layoutEntry.texture.viewDimension === 'cube-array' ||
                layoutEntry.texture.viewDimension === '2d-array' ||
                (layoutEntry.texture.viewDimension === '2d' &&
                  texDim === '2d' &&
                  ((typeof texture.depthOrArrayLayers === 'number' && texture.depthOrArrayLayers > 1) ||
                    (texMeta && texMeta.depthOrArrayLayers > 1))))
            ) {
              const dimDesc =
                FROZEN_VIEW_DIM_DESCS[layoutEntry.texture.viewDimension] || {
                  dimension: layoutEntry.texture.viewDimension,
                };
              textureView = processor._createSafeTextureView(texture, dimDesc, resourceId);
            }
          }
          if (!textureView && (!texture || texture.destroyed !== true)) {
            const cachedDefault = processor.textureViews.get(resourceId);
            if (cachedDefault && cachedDefault.destroyed !== true) {
              textureView = cachedDefault;
            } else if (texture && typeof texture.createView === 'function') {
              textureView = processor._createSafeTextureView(texture, null, resourceId);
              if (textureView) {
                processor.textureViews.set(resourceId, textureView);
                if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
                  processor.resourceRegistry.register('textureView', resourceId, textureView, {
                    byteSize: 0,
                    label: `textureView:${resourceId}`,
                  });
                }
              }
            }
          }
          if (!textureView) {
            processor._recordOpValidationError(
              'CreateBindGroup',
              `bind group ${id}: binding ${binding} unknown texture ${resourceId}`
            );
            return;
          }
          hasTexture = true;
          depKeys.push(`tex:${resourceId}`, `texv:${resourceId}`);
          entries.push({ binding, resource: textureView });
        } else if (resourceType === BIND_RESOURCE_TYPE.SAMPLER) {
          let sampler = processor.samplers.get(resourceId);
          if (!sampler && resourceId === 0 && typeof processor.device.createSampler === 'function') {
            sampler = processor.getOrCreateDefaultSampler('filtering');
            if (sampler) {
              processor._fallbackSamplerBindingsSynthesized += 1;
            }
          }
          if (!sampler) {
            processor._recordOpValidationError(
              'CreateBindGroup',
              `bind group ${id}: binding ${binding} unknown sampler ${resourceId}`
            );
            return;
          }
          hasSampler = true;
          depKeys.push(`smp:${resourceId}`);
          entries.push({ binding, resource: sampler });
        } else {
          processor._recordOpValidationError(
            'CreateBindGroup',
            `bind group ${id}: binding ${binding} invalid resourceType ${resourceType}`
          );
          return;
        }
      }

      let finalEntries = entries;
      if (
        layoutGroupForSynth &&
        processor.device &&
        typeof processor.device.createSampler === 'function'
      ) {
        const synth = processor.synthesizeFallbackSamplerEntries(layoutGroupForSynth, finalEntries);
        if (synth && synth.synthesizedCount > 0 && Array.isArray(synth.entries)) {
          finalEntries = synth.entries;
          hasSampler = true;
        }
      }

      processor._bindGroupMeta.set(id, {
        id,
        pipelineId,
        groupIndex,
        hasCbv,
        hasTexture,
        hasSampler,
        entries: finalEntries,
      });
      this._trackBindGroupMetaRefs(processor, id, depKeys);
      processor._invalidateSpecializedBindGroupsFor(id);

      if (!layout) {
        return;
      }

      const bgKind = computePipeline && !renderPipeline ? 'compute' : 'render';
      const reuseCache = processor._bindGroupReuseCache || null;
      const sigKey = reuseCache ? this.computeBindGroupReuseKey(processor, layout, finalEntries) : null;
      if (sigKey !== null && reuseCache) {
        const cached = reuseCache.get(sigKey);
        if (cached && processor._isBindGroupCacheEntryLive(cached, layout, finalEntries)) {
          processor._bindGroupReuseHits += 1;
          // Refresh O(1) LRU recency on hit so hot 3D frame bind groups stay resident.
          if (reuseCache.size > 1) {
            reuseCache.delete(sigKey);
            reuseCache.set(sigKey, cached);
          }
          // Track this bind group ID as also referencing the cached entry so DestroyResource(id) invalidates it.
          const bgDep = `bg:${id}`;
          const alreadyTracked = cached.depKeySet
            ? cached.depKeySet.has(bgDep)
            : cached.depKeys.includes(bgDep);
          if (!alreadyTracked) {
            cached.depKeys.push(bgDep);
            if (cached.depKeySet) {
              cached.depKeySet.add(bgDep);
            }
            let set = processor._bindGroupDeps.get(bgDep);
            if (!set) {
              set = new Set();
              processor._bindGroupDeps.set(bgDep, set);
            }
            set.add(sigKey);
          }
          processor.bindGroups.set(id, cached.bindGroup);
          processor._bindGroupKinds.set(id, bgKind);
          if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
            processor.resourceRegistry.register('bindGroup', id, cached.bindGroup, {
              byteSize: 0,
              label: `bindGroup:${id}`,
            });
          }
          if (typeof processor._onBindGroupCreated === 'function') {
            processor._onBindGroupCreated(id, pipelineId || 0);
          }
          return;
        }
      }

      const prevBindGroup = processor.bindGroups.get(id) || null;
      if (prevBindGroup && processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
        processor._invalidateBindGroupReuseFor(`bg:${id}`, prevBindGroup);
      }

      let bindGroup;
      try {
        bindGroup = processor.device.createBindGroup({
          layout,
          entries: finalEntries,
        });
      } catch (err) {
        processor._recordOpValidationError('CreateBindGroup', err);
        return;
      }
      processor.bindGroups.set(id, bindGroup);
      processor._bindGroupKinds.set(id, bgKind);
      if (sigKey !== null && bindGroup && reuseCache) {
        const sigInfo = processor._buildBindGroupReuseSignature(layout, finalEntries);
        if (sigInfo) {
          for (let i = 0; i < sigInfo.objIds.length; i += 1) {
            depKeys.push(`obj:${sigInfo.objIds[i]}`);
          }
          processor._storeBindGroupReuseEntry(
            sigInfo.sigKey,
            bindGroup,
            layout,
            sigInfo.entriesSnapshot,
            depKeys
          );
        }
      }
      if (processor.resourceRegistry && typeof processor.resourceRegistry.register === 'function') {
        processor.resourceRegistry.register('bindGroup', id, bindGroup, {
          byteSize: 0,
          label: `bindGroup:${id}`,
        });
      }
      if (typeof processor._onBindGroupCreated === 'function') {
        processor._onBindGroupCreated(id, pipelineId || 0);
      }
    }

    handleDestroyResource(processor, id) {
      // Notify extensions BEFORE deleting processor.textures/buffers so extension caches
      // (e.g. RenderStatePackets._textureViewWeakCache, _textureGenerations, v2 dedup cache)
      // still observe the live GPUTexture object and bump texture generations cleanly when a
      // placed texture is evicted and later re-materialized with the same resource ID (#2764/#2767).
      if (processor.extension && typeof processor.extension.destroyResource === 'function') {
        processor.extension.destroyResource(id);
      }
      const destroyedBuffer = Boolean(processor._destroyBufferIfPresent(id));
      const destroyedTexture = Boolean(processor._destroyTextureIfPresent(id));
      this._dropShadowBufferIfNotReplaying(processor, id);
      const destroyedSampler = processor.samplers.get(id) || null;
      if (destroyedSampler) {
        this._pruneBindGroupMetaForResource(processor, `smp:${id}`, destroyedSampler);
      }
      if (processor._bindGroupDeps && processor._bindGroupDeps.size > 0) {
        processor._invalidateBindGroupReuseFor(`smp:${id}`, destroyedSampler);
        processor._invalidateBindGroupReuseFor(`bg:${id}`, processor.bindGroups.get(id) || null);
        processor._invalidateBindGroupReuseFor(
          `pipe:${id}`,
          processor.pipelines.get(id) || processor.computePipelines.get(id) || null
        );
        processor._invalidateBindGroupReuseFor(`bgl:${id}`, null);
      }
      if (
        processor._textureClearTracker &&
        typeof processor._textureClearTracker.deleteTexture === 'function'
      ) {
        processor._textureClearTracker.deleteTexture(id);
      }
      if (typeof processor._onBindGroupDestroyed === 'function') {
        processor._onBindGroupDestroyed(id);
      }
      if (processor.resourceRegistry && typeof processor.resourceRegistry.retireHandle === 'function') {
        processor.resourceRegistry.retireHandle(id);
      }
      processor._bufferMeta.delete(id);
      processor.samplers.delete(id);
      processor.bindGroups.delete(id);
      processor._bindGroupKinds.delete(id);
      processor._bindGroupMeta.delete(id);
      this._unlinkBindGroupMetaRefs(processor, id);
      processor._v2BindGroupLayouts.delete(id);
      processor._v2PipelineLayouts.delete(id);
      processor._invalidateSpecializedBindGroupsFor(id);
      const destroyedShader = processor.shaderModules.get(id);
      if (destroyedShader && destroyedShader.lazyRanged) {
        destroyedShader.lazyRanged = null;
        processor._liveDeferredRangedShaderCount = Math.max(0, processor._liveDeferredRangedShaderCount - 1);
      }
      this._releaseGraphicsInterstageCode(processor, id);
      if (processor._shaderModuleLru) {
        processor._shaderModuleLru.delete(id);
      }
      processor.shaderModules.delete(id);
      processor._shaderModuleGenerations.delete(id);
      processor._inFlightRangedShaders.delete(id);
      if (processor._pendingRangedPipelines.size > 0) {
        processor._pendingRangedPipelines.delete(id);
        for (const [pipeId, rec] of processor._pendingRangedPipelines.entries()) {
          if (rec && Array.isArray(rec.shaderIds) && rec.shaderIds.includes(id)) {
            processor._pendingRangedPipelines.delete(pipeId);
          }
        }
      }
      processor.pipelines.delete(id);
      processor._pipelineMeta.delete(id);
      processor._invalidateSpecializedPipelinesFor(id);
      processor.computePipelines.delete(id);
      if (processor._computePipelineMeta) {
        processor._computePipelineMeta.delete(id);
      }
      processor._pipelineBindGroupLayouts.delete(id);
      processor._computePipelineBindGroupLayouts.delete(id);
      processor._pipelineReflectionGroups.delete(id);
      processor._computePipelineReflectionGroups.delete(id);
      processor._shaderReflectionKeys.delete(id);
      if (processor.asyncPipelineCache && typeof processor.asyncPipelineCache.delete === 'function') {
        processor.asyncPipelineCache.delete(id);
      }
      if (destroyedBuffer || destroyedTexture) {
        this._maybeTrimStagingHelperAfterDestroy(processor);
      }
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
      };
    }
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
