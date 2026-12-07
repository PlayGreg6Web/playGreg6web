'use strict';

// Descriptor keying, 64-bit zero-alloc bind-group hashing, WebGPU format/usage
// validators, ABI v2 CreateTexture2 binary decoding, and buffer/texture/slot
// metadata normalization helpers extracted from web/workers/resource_table.js
// (Wave-15 Track 4 / Issue #2369).
//
// Zero external dependencies; UMD/CommonJS compatible for classic Web Workers
// (importScripts -> globalThis.PlayGta6ResourceTableCodec) and Node.js.

(function (globalScope) {
  const CREATE_TEXTURE2_OPCODE = 35;
  const CREATE_TEXTURE2_PAYLOAD_BYTES = 40;
  const MAX_TEXTURE_VIEW_FORMATS = 8;

  const TEXTURE_COMPRESSION_BC_FEATURE = 'texture-compression-bc';
  const BC_FALLBACK_FORMAT = 'rgba8unorm';
  const BC_FALLBACK_SRGB_FORMAT = 'rgba8unorm-srgb';

  const BUFFER_ALIGNMENT_BYTES = 4;
  const UNIFORM_BUFFER_MIN_BYTES = 16;
  const DEFAULT_MAX_WRITE_CHUNK_BYTES = 4 * 1024 * 1024; // 4 MiB cap per queue.writeBuffer (W352)
  const DEFAULT_FAST_SLOT_CAPACITY = 1024;
  const MAX_SLOT_INDEX = 0xffffffff;
  const DEFAULT_MAX_SLOTS = 0x100000000;
  const DEFAULT_MAX_OVERFLOW_SLOT_TOMBSTONES = 4096;
  const MAX_PRIMITIVE_LAYOUT_IDS = 16384;
  const DEFAULT_MAX_BIND_GROUPS = 4096;
  const DEFAULT_FAST_BIND_GROUP_BUCKETS = 512;
  const FAST_BIND_GROUP_PROBE_WINDOW = 8;
  const MAX_FAST_BIND_GROUP_ENTRIES = 64;
  const MAX_GENERATION_TOMBSTONES = 65536;
  const EMPTY_UINT8_ARRAY = new Uint8Array(0);

  // Dual-u32 FNV-1a + splitmix32 constants for zero-alloc bind-group key hashing (W320).
  const FNV1A_32_OFFSET = 0x811c9dc5;
  const FNV1A_32_PRIME = 0x01000193;
  const FNV1A_HI_OFFSET = 0x9e3779b9;
  const SPLITMIX_C1 = 0x85ebca6b;
  const SPLITMIX_C2 = 0xc2b2ae35;
  const TWO_POW_32 = 4294967296;

  const BG_KIND_BUFFER = 1;
  const BG_KIND_TEXTURE = 2;
  const BG_KIND_TEXTURE_VIEW = 3;
  const BG_KIND_SAMPLER = 4;
  const BG_KIND_SLOT = 5;
  const BG_KIND_EXT_BUFFER = 6;
  const BG_KIND_EXT_OBJECT = 7;

  function splitmix32(x) {
    let z = (x + 0x9e3779b9) >>> 0;
    z = Math.imul(z ^ (z >>> 16), SPLITMIX_C1) >>> 0;
    z = Math.imul(z ^ (z >>> 13), SPLITMIX_C2) >>> 0;
    return (z ^ (z >>> 16)) >>> 0;
  }

  function nextPowerOfTwo(n) {
    let p = 1;
    while (p < n && p < 0x40000000) {
      p <<= 1;
    }
    return p;
  }

  /**
   * Compute a zero-allocation deterministic dual-u32 (64-bit) FNV-1a + splitmix32
   * hash over `(layoutId, entryCount, bindingSlots[], resourceHandles[], generations[])`
   * with optional extra typed arrays `(kinds[], offsets[], sizes[])`.
   *
   * When `outPair` (e.g. a pre-allocated `Uint32Array(2)`) is provided, writes
   * the full 64-bit `(lo, hi)` state into `outPair[0]` and `outPair[1]`.
   * Returns a non-negative 53-bit safe integer combining both 32-bit halves with
   * zero heap allocations.
   *
   * @param {number | string} layoutId
   * @param {number} entryCount
   * @param {ArrayLike<number> | null | undefined} bindingSlots
   * @param {ArrayLike<number> | null | undefined} resourceHandles
   * @param {ArrayLike<number> | null | undefined} generations
   * @param {Uint32Array | Array<number> | null | undefined} [outPair]
   * @param {ArrayLike<number> | null | undefined} [kinds]
   * @param {ArrayLike<number> | null | undefined} [offsets]
   * @param {ArrayLike<number> | null | undefined} [sizes]
   * @returns {number}
   */
  function computeBindGroupHashFast(
    layoutId,
    entryCount,
    bindingSlots,
    resourceHandles,
    generations,
    outPair,
    kinds,
    offsets,
    sizes
  ) {
    let h1 = FNV1A_32_OFFSET;
    let h2 = FNV1A_HI_OFFSET;

    if (typeof layoutId === 'number') {
      const lo = layoutId >>> 0;
      const hi = layoutId > 0xffffffff ? Math.floor(layoutId / TWO_POW_32) >>> 0 : 0;
      h1 = Math.imul(h1 ^ lo, FNV1A_32_PRIME) >>> 0;
      h2 = Math.imul(h2 ^ (hi ^ splitmix32(lo)), FNV1A_32_PRIME) >>> 0;
    } else if (typeof layoutId === 'string') {
      const strLen = layoutId.length;
      for (let i = 0; i < strLen; i += 1) {
        const ch = layoutId.charCodeAt(i);
        h1 = Math.imul(h1 ^ ch, FNV1A_32_PRIME) >>> 0;
        h2 = Math.imul(h2 ^ splitmix32((ch + i) >>> 0), FNV1A_32_PRIME) >>> 0;
      }
    } else {
      h1 = Math.imul(h1, FNV1A_32_PRIME) >>> 0;
      h2 = Math.imul(h2 ^ 0x27d4eb2d, FNV1A_32_PRIME) >>> 0;
    }

    const count = entryCount > 0 ? entryCount >>> 0 : 0;
    h1 = Math.imul(h1 ^ count, FNV1A_32_PRIME) >>> 0;
    h2 = Math.imul(h2 ^ splitmix32(count), FNV1A_32_PRIME) >>> 0;

    const hasSlots = bindingSlots !== undefined && bindingSlots !== null;
    const hasHandles = resourceHandles !== undefined && resourceHandles !== null;
    const hasGens = generations !== undefined && generations !== null;
    const hasKinds = kinds !== undefined && kinds !== null;
    const hasOffsets = offsets !== undefined && offsets !== null;
    const hasSizes = sizes !== undefined && sizes !== null;

    for (let i = 0; i < count; i += 1) {
      const slot = hasSlots ? bindingSlots[i] >>> 0 : 0;
      const handle = hasHandles ? resourceHandles[i] >>> 0 : 0;
      const gen = hasGens ? generations[i] >>> 0 : 0;

      h1 = Math.imul(h1 ^ slot, FNV1A_32_PRIME) >>> 0;
      h1 = Math.imul(h1 ^ handle, FNV1A_32_PRIME) >>> 0;
      h1 = Math.imul(h1 ^ gen, FNV1A_32_PRIME) >>> 0;

      const idxSalt = Math.imul(i + 1, 0x27d4eb2d) >>> 0;
      h2 = Math.imul(h2 ^ splitmix32((slot ^ idxSalt) >>> 0), FNV1A_32_PRIME) >>> 0;
      h2 = Math.imul(h2 ^ splitmix32((handle ^ gen) >>> 0), FNV1A_32_PRIME) >>> 0;
      h2 = ((h2 << 13) | (h2 >>> 19)) >>> 0;
      h2 = Math.imul(h2 ^ gen, FNV1A_32_PRIME) >>> 0;

      if (hasKinds) {
        const k = kinds[i] >>> 0;
        h1 = Math.imul(h1 ^ k, FNV1A_32_PRIME) >>> 0;
        h2 = Math.imul(h2 ^ splitmix32(k), FNV1A_32_PRIME) >>> 0;
      }
      if (hasOffsets) {
        const off = offsets[i];
        if (off !== 0) {
          const offLo = off >>> 0;
          h1 = Math.imul(h1 ^ offLo, FNV1A_32_PRIME) >>> 0;
          h2 = Math.imul(h2 ^ splitmix32(offLo), FNV1A_32_PRIME) >>> 0;
          if (off > 0xffffffff) {
            const offHi = Math.floor(off / TWO_POW_32) >>> 0;
            h1 = Math.imul(h1 ^ offHi, FNV1A_32_PRIME) >>> 0;
            h2 = Math.imul(h2 ^ splitmix32(offHi), FNV1A_32_PRIME) >>> 0;
          }
        }
      }
      if (hasSizes) {
        const sz = sizes[i];
        if (sz !== -1) {
          const szLo = sz >>> 0;
          h1 = Math.imul(h1 ^ szLo, FNV1A_32_PRIME) >>> 0;
          h2 = Math.imul(h2 ^ splitmix32(szLo), FNV1A_32_PRIME) >>> 0;
          if (sz > 0xffffffff) {
            const szHi = Math.floor(sz / TWO_POW_32) >>> 0;
            h1 = Math.imul(h1 ^ szHi, FNV1A_32_PRIME) >>> 0;
            h2 = Math.imul(h2 ^ splitmix32(szHi), FNV1A_32_PRIME) >>> 0;
          }
        }
      }
    }

    const finalLo = splitmix32((h1 ^ (h2 >>> 16)) >>> 0);
    const finalHi = splitmix32((h2 ^ (finalLo >>> 16) ^ 0x517cc1b7) >>> 0);

    if (outPair !== undefined && outPair !== null) {
      outPair[0] = finalLo;
      outPair[1] = finalHi;
    }

    return (finalHi & 0x1fffff) * TWO_POW_32 + finalLo;
  }

  const SLOT_KIND_MAP = Object.freeze({
    buffer: 'buffer',
    gpubuffer: 'buffer',
    uniform: 'buffer',
    storage: 'buffer',
    'read-only-storage': 'buffer',
    texture: 'texture',
    gputexture: 'texture',
    storagetexture: 'texture',
    'storage-texture': 'texture',
    textureview: 'textureView',
    'texture-view': 'textureView',
    texture_view: 'textureView',
    gputextureview: 'textureView',
    sampler: 'sampler',
    gpusampler: 'sampler',
    shadermodule: 'shaderModule',
    'shader-module': 'shaderModule',
    shader_module: 'shaderModule',
    gpushadermodule: 'shaderModule',
    generic: 'generic',
  });

  const SLOT_KIND_LOOKUP = Object.create(null);
  for (const _sk in SLOT_KIND_MAP) {
    if (Object.prototype.hasOwnProperty.call(SLOT_KIND_MAP, _sk)) {
      SLOT_KIND_LOOKUP[_sk] = SLOT_KIND_MAP[_sk];
    }
  }
  SLOT_KIND_LOOKUP.textureView = 'textureView';
  SLOT_KIND_LOOKUP.shaderModule = 'shaderModule';
  SLOT_KIND_LOOKUP.GPUBuffer = 'buffer';
  SLOT_KIND_LOOKUP.GPUTexture = 'texture';
  SLOT_KIND_LOOKUP.GPUTextureView = 'textureView';
  SLOT_KIND_LOOKUP.GPUSampler = 'sampler';
  SLOT_KIND_LOOKUP.GPUShaderModule = 'shaderModule';

  const KNOWN_SLOT_DESCRIPTOR_KEYS = new Set([
    'kind',
    'handle',
    'id',
    'resourceId',
    'resource',
    'offset',
    'size',
    'format',
    'dimension',
    'aspect',
    'baseMipLevel',
    'mipLevelCount',
    'baseArrayLayer',
    'arrayLayerCount',
    'usage',
    'view',
    'viewParams',
  ]);

  const KNOWN_SLOT_DESCRIPTOR_LOOKUP = Object.create(null);
  for (const _k of KNOWN_SLOT_DESCRIPTOR_KEYS) {
    KNOWN_SLOT_DESCRIPTOR_LOOKUP[_k] = 1;
  }

  const KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP = Object.create(null);
  KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP.format = 1;
  KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP.dimension = 1;
  KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP.aspect = 1;
  KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP.baseMipLevel = 1;
  KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP.mipLevelCount = 1;
  KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP.baseArrayLayer = 1;
  KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP.arrayLayerCount = 1;
  KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP.usage = 1;

  const EMPTY_EXTRA_VIEW_RESULT = Object.freeze({ extraViewParams: null, extraViewKey: '' });
  const EMPTY_VIEW_FORMATS = Object.freeze([]);
  const CANONICAL_SCRATCH_KEYS = [];

  const LOWERCASE_VIEW_DIM_LOOKUP = Object.create(null);
  LOWERCASE_VIEW_DIM_LOOKUP['1d'] = '1d';
  LOWERCASE_VIEW_DIM_LOOKUP['2d'] = '2d';
  LOWERCASE_VIEW_DIM_LOOKUP['2d-array'] = '2d-array';
  LOWERCASE_VIEW_DIM_LOOKUP.cube = 'cube';
  LOWERCASE_VIEW_DIM_LOOKUP['cube-array'] = 'cube-array';
  LOWERCASE_VIEW_DIM_LOOKUP['3d'] = '3d';

  const LOWERCASE_ASPECT_LOOKUP = Object.create(null);
  LOWERCASE_ASPECT_LOOKUP.all = 'all';
  LOWERCASE_ASPECT_LOOKUP['depth-only'] = 'depth-only';
  LOWERCASE_ASPECT_LOOKUP['stencil-only'] = 'stencil-only';

  function isValidSlotIndex(slotIndex, maxSlots) {
    if (
      typeof slotIndex !== 'number' ||
      !Number.isInteger(slotIndex) ||
      slotIndex < 0 ||
      slotIndex > MAX_SLOT_INDEX
    ) {
      return false;
    }
    if (maxSlots !== undefined && slotIndex >= maxSlots) {
      return false;
    }
    return true;
  }

  function isDirectGpuResource(value) {
    if (!value || typeof value !== 'object') {
      return false;
    }
    if (
      value.kind === 'GPUBuffer' ||
      value.kind === 'GPUTexture' ||
      value.kind === 'GPUTextureView' ||
      value.kind === 'GPUSampler' ||
      value.kind === 'GPUShaderModule'
    ) {
      return true;
    }
    return typeof value.destroy === 'function' || typeof value.createView === 'function';
  }

  function normalizeSlotKind(rawKind, directResource) {
    if (typeof rawKind === 'string' && rawKind.length > 0) {
      const direct = SLOT_KIND_LOOKUP[rawKind];
      if (direct !== undefined) {
        return direct;
      }
      const lower = rawKind.toLowerCase();
      const mapped = SLOT_KIND_LOOKUP[lower];
      return mapped !== undefined ? mapped : lower;
    }
    if (directResource && typeof directResource === 'object') {
      if (typeof directResource.kind === 'string') {
        const direct = SLOT_KIND_LOOKUP[directResource.kind];
        if (direct !== undefined) {
          return direct;
        }
        const mapped = SLOT_KIND_LOOKUP[directResource.kind.toLowerCase()];
        if (mapped !== undefined) {
          return mapped;
        }
      }
      if (typeof directResource.createView === 'function') {
        return 'texture';
      }
      if (typeof directResource.destroy === 'function') {
        return 'buffer';
      }
    }
    return 'generic';
  }

  function normalizeGenerationBucket(kind) {
    const normalized = normalizeSlotKind(kind, null);
    if (
      normalized === 'buffer' ||
      normalized === 'texture' ||
      normalized === 'textureView' ||
      normalized === 'sampler' ||
      normalized === 'shaderModule'
    ) {
      return normalized;
    }
    return null;
  }

  function normalizeGenerationBucketFast(kind) {
    if (
      kind === 'buffer' ||
      kind === 'texture' ||
      kind === 'textureView' ||
      kind === 'sampler' ||
      kind === 'shaderModule'
    ) {
      return kind;
    }
    return normalizeGenerationBucket(kind);
  }

  function sortStringKeysInPlace(keys, count) {
    if (count <= 16) {
      for (let i = 1; i < count; i += 1) {
        const cur = keys[i];
        let j = i - 1;
        while (j >= 0 && keys[j] > cur) {
          keys[j + 1] = keys[j];
          j -= 1;
        }
        keys[j + 1] = cur;
      }
      return;
    }
    keys.length = count;
    keys.sort();
  }

  // Deterministic, collision-free, zero-JSON canonicalizer using type tags and
  // length-prefixed strings/keys so arbitrary characters (delimiters, quotes,
  // colons, control chars) can never collide.
  function canonicalizeExtraValue(value, depth) {
    if (value === null) return 'n';
    if (value === undefined) return 'u';
    const t = typeof value;
    if (t === 'string') {
      return `s${value.length}:${value}`;
    }
    if (t === 'number') {
      return value === 0 && 1 / value < 0 ? 'd-0' : `d${value}`;
    }
    if (t === 'boolean') {
      return value ? 'b1' : 'b0';
    }
    if (t === 'bigint') {
      return `i${value}`;
    }
    if (depth > 4) {
      return '[depth]';
    }
    if (Array.isArray(value)) {
      const len = value.length;
      if (len === 0) return 'a0[]';
      let out = `a${len}[`;
      for (let i = 0; i < len; i += 1) {
        if (i > 0) out += ',';
        out += canonicalizeExtraValue(value[i], depth + 1);
      }
      return `${out}]`;
    }
    if (ArrayBuffer.isView(value)) {
      const ctorName = value.constructor ? value.constructor.name : 'view';
      return `v${ctorName.length}:${ctorName}:${value.byteLength}`;
    }
    if (t === 'object') {
      let count = 0;
      let k0 = '';
      let k1 = '';
      let keys = null;
      for (const k in value) {
        if (!Object.prototype.hasOwnProperty.call(value, k)) continue;
        if (count === 0) {
          k0 = k;
        } else if (count === 1) {
          k1 = k;
        } else {
          if (keys === null) {
            if (depth === 0) {
              keys = CANONICAL_SCRATCH_KEYS;
              keys.length = 0;
            } else {
              keys = [];
            }
            keys[0] = k0;
            keys[1] = k1;
          }
          keys[count] = k;
        }
        count += 1;
      }
      if (count === 0) {
        return 'o0{}';
      }
      if (count === 1) {
        return `o1{k${k0.length}:${k0}=${canonicalizeExtraValue(value[k0], depth + 1)}}`;
      }
      if (count === 2) {
        if (k0 > k1) {
          const tmp = k0;
          k0 = k1;
          k1 = tmp;
        }
        return `o2{k${k0.length}:${k0}=${canonicalizeExtraValue(value[k0], depth + 1)},k${k1.length}:${k1}=${canonicalizeExtraValue(value[k1], depth + 1)}}`;
      }
      try {
        sortStringKeysInPlace(keys, count);
        let out = `o${count}{`;
        for (let i = 0; i < count; i += 1) {
          const k = keys[i];
          if (i > 0) out += ',';
          out += `k${k.length}:${k}=${canonicalizeExtraValue(value[k], depth + 1)}`;
        }
        return `${out}}`;
      } finally {
        if (keys === CANONICAL_SCRATCH_KEYS) {
          keys.length = 0;
        }
      }
    }
    const str = String(value);
    return `x${t.length}:${t}:${str.length}:${str}`;
  }

  function extractExtraViewParams(primaryObj, nestedViewObj) {
    let extra = null;
    let extraCount = 0;
    let k0 = '';
    let k1 = '';

    if (primaryObj && typeof primaryObj === 'object') {
      for (const k in primaryObj) {
        if (!Object.prototype.hasOwnProperty.call(primaryObj, k)) continue;
        if (KNOWN_SLOT_DESCRIPTOR_LOOKUP[k] === 1) continue;
        const v = primaryObj[k];
        if (v === undefined) continue;
        if (extra === null) {
          extra = Object.create(null);
        }
        if (extra[k] === undefined) {
          if (extraCount === 0) k0 = k;
          else if (extraCount === 1) k1 = k;
          extraCount += 1;
        }
        extra[k] = v;
      }
    }
    if (nestedViewObj && typeof nestedViewObj === 'object') {
      for (const k in nestedViewObj) {
        if (!Object.prototype.hasOwnProperty.call(nestedViewObj, k)) continue;
        if (KNOWN_SLOT_DESCRIPTOR_LOOKUP[k] === 1) continue;
        const v = nestedViewObj[k];
        if (v === undefined) continue;
        if (extra === null) {
          extra = Object.create(null);
        }
        if (extra[k] === undefined) {
          if (extraCount === 0) k0 = k;
          else if (extraCount === 1) k1 = k;
          extraCount += 1;
        }
        extra[k] = v;
      }
    }
    if (extra === null) {
      return EMPTY_EXTRA_VIEW_RESULT;
    }
    let extraViewKey;
    if (extraCount === 1) {
      extraViewKey = `o1{k${k0.length}:${k0}=${canonicalizeExtraValue(extra[k0], 1)}}`;
    } else if (extraCount === 2) {
      if (k0 > k1) {
        const tmp = k0;
        k0 = k1;
        k1 = tmp;
      }
      extraViewKey = `o2{k${k0.length}:${k0}=${canonicalizeExtraValue(extra[k0], 1)},k${k1.length}:${k1}=${canonicalizeExtraValue(extra[k1], 1)}}`;
    } else {
      extraViewKey = canonicalizeExtraValue(extra, 0);
    }
    return {
      extraViewParams: extra,
      extraViewKey,
    };
  }

  function extractExtraViewKeyOnly(primaryObj, nestedViewObj) {
    let extra = null;
    let extraCount = 0;
    let k0 = '';
    let v0;
    let k1 = '';
    let v1;

    if (primaryObj && typeof primaryObj === 'object') {
      for (const k in primaryObj) {
        if (!Object.prototype.hasOwnProperty.call(primaryObj, k)) continue;
        if (KNOWN_SLOT_DESCRIPTOR_LOOKUP[k] === 1) continue;
        const v = primaryObj[k];
        if (v === undefined) continue;
        if (extra === null) {
          if (extraCount === 0) {
            k0 = k;
            v0 = v;
            extraCount = 1;
          } else if (extraCount === 1) {
            if (k === k0) {
              v0 = v;
            } else {
              k1 = k;
              v1 = v;
              extraCount = 2;
            }
          } else if (k === k0) {
            v0 = v;
          } else if (k === k1) {
            v1 = v;
          } else {
            extra = Object.create(null);
            extra[k0] = v0;
            extra[k1] = v1;
            extra[k] = v;
            extraCount = 3;
          }
        } else {
          if (extra[k] === undefined) {
            extraCount += 1;
          }
          extra[k] = v;
        }
      }
    }
    if (nestedViewObj && typeof nestedViewObj === 'object') {
      for (const k in nestedViewObj) {
        if (!Object.prototype.hasOwnProperty.call(nestedViewObj, k)) continue;
        if (KNOWN_SLOT_DESCRIPTOR_LOOKUP[k] === 1) continue;
        const v = nestedViewObj[k];
        if (v === undefined) continue;
        if (extra === null) {
          if (extraCount === 0) {
            k0 = k;
            v0 = v;
            extraCount = 1;
          } else if (extraCount === 1) {
            if (k === k0) {
              v0 = v;
            } else {
              k1 = k;
              v1 = v;
              extraCount = 2;
            }
          } else if (k === k0) {
            v0 = v;
          } else if (k === k1) {
            v1 = v;
          } else {
            extra = Object.create(null);
            extra[k0] = v0;
            extra[k1] = v1;
            extra[k] = v;
            extraCount = 3;
          }
        } else {
          if (extra[k] === undefined) {
            extraCount += 1;
          }
          extra[k] = v;
        }
      }
    }
    if (extraCount === 0) {
      return '';
    }
    if (extraCount === 1) {
      return `o1{k${k0.length}:${k0}=${canonicalizeExtraValue(v0, 1)}}`;
    }
    if (extraCount === 2) {
      if (k0 > k1) {
        return `o2{k${k1.length}:${k1}=${canonicalizeExtraValue(v1, 1)},k${k0.length}:${k0}=${canonicalizeExtraValue(v0, 1)}}`;
      }
      return `o2{k${k0.length}:${k0}=${canonicalizeExtraValue(v0, 1)},k${k1.length}:${k1}=${canonicalizeExtraValue(v1, 1)}}`;
    }
    return canonicalizeExtraValue(extra, 0);
  }

  function encodeCanonicalOptionalString(raw, lowercase) {
    if (raw === undefined || raw === null) {
      return 'u';
    }
    if (typeof raw === 'string') {
      if (raw.length === 0) return 'u';
      const s = lowercase
        ? TEXTURE_FORMAT_LOOKUP[raw] ||
          LOWERCASE_VIEW_DIM_LOOKUP[raw] ||
          LOWERCASE_ASPECT_LOOKUP[raw] ||
          raw.toLowerCase()
        : raw;
      return `s${s.length}:${s}`;
    }
    return canonicalizeExtraValue(raw, 0);
  }

  function encodeCanonicalOptionalUint(raw, defaultZero) {
    if (raw === undefined || raw === null) {
      return defaultZero ? 'd0' : 'u';
    }
    const num = Number(raw);
    if (Number.isFinite(num)) {
      return `d${Math.max(0, Math.floor(num))}`;
    }
    return defaultZero ? 'd0' : 'u';
  }

  /**
   * Compute a fast, deterministic, collision-free canonical key for a WebGPU
   * `GPUTextureViewDescriptor` without using `JSON.stringify` or
   * `Object.keys().sort()` on standard descriptors.
   *
   * Known fields (`format`, `dimension`, `aspect`, `baseMipLevel`,
   * `mipLevelCount`, `baseArrayLayer`, `arrayLayerCount`, `usage`) are encoded
   * directly as length-prefixed/tagged scalars; any unknown/extra own keys are
   * deterministically canonicalized only when present.
   *
   * @param {object | null | undefined} viewDesc
   * @returns {string}
   */
  function canonicalizeTextureViewDescriptorKey(viewDesc) {
    if (viewDesc === null || viewDesc === undefined || typeof viewDesc !== 'object') {
      return 'tv:default';
    }
    let hasKnown = false;
    const f = viewDesc.format;
    const d = viewDesc.dimension;
    const a = viewDesc.aspect;
    const bm = viewDesc.baseMipLevel;
    const mc = viewDesc.mipLevelCount;
    const bl = viewDesc.baseArrayLayer;
    const lc = viewDesc.arrayLayerCount;
    const u = viewDesc.usage;
    if (
      (f !== undefined && f !== null && f !== '') ||
      (d !== undefined && d !== null && d !== '') ||
      (a !== undefined && a !== null && a !== '') ||
      (bm !== undefined && bm !== null && Number(bm) > 0) ||
      (mc !== undefined && mc !== null) ||
      (bl !== undefined && bl !== null && Number(bl) > 0) ||
      (lc !== undefined && lc !== null) ||
      (u !== undefined && u !== null)
    ) {
      hasKnown = true;
    }

    // Scan for any unknown own keys without allocating Object.keys() or extra maps for <= 2 extras.
    let extra = null;
    let extraCount = 0;
    let ek0 = '';
    let ev0;
    let ek1 = '';
    let ev1;
    for (const k in viewDesc) {
      if (!Object.prototype.hasOwnProperty.call(viewDesc, k)) continue;
      if (KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP[k] === 1) continue;
      const v = viewDesc[k];
      if (v === undefined) continue;
      if (extraCount === 0) {
        ek0 = k;
        ev0 = v;
      } else if (extraCount === 1) {
        ek1 = k;
        ev1 = v;
      } else {
        if (extra === null) {
          extra = Object.create(null);
          extra[ek0] = ev0;
          extra[ek1] = ev1;
        }
        extra[k] = v;
      }
      extraCount += 1;
    }

    if (!hasKnown && extraCount === 0) {
      return 'tv:default';
    }

    const fTok = encodeCanonicalOptionalString(f, true);
    const dTok = encodeCanonicalOptionalString(d, true);
    const aTok = encodeCanonicalOptionalString(a, true);
    const bmTok = encodeCanonicalOptionalUint(bm, true);
    const mcTok = encodeCanonicalOptionalUint(mc, false);
    const blTok = encodeCanonicalOptionalUint(bl, true);
    const lcTok = encodeCanonicalOptionalUint(lc, false);
    const uTok =
      u !== undefined && u !== null && Number.isFinite(Number(u))
        ? `d${Number(u) >>> 0}`
        : 'u';

    const base = `tv|f=${fTok}|d=${dTok}|a=${aTok}|bm=${bmTok}|mc=${mcTok}|bl=${blTok}|lc=${lcTok}|u=${uTok}`;
    if (extraCount === 0) {
      return base;
    }
    let extraKey;
    if (extraCount === 1) {
      extraKey = `o1{k${ek0.length}:${ek0}=${canonicalizeExtraValue(ev0, 1)}}`;
    } else if (extraCount === 2) {
      if (ek0 > ek1) {
        extraKey = `o2{k${ek1.length}:${ek1}=${canonicalizeExtraValue(ev1, 1)},k${ek0.length}:${ek0}=${canonicalizeExtraValue(ev0, 1)}}`;
      } else {
        extraKey = `o2{k${ek0.length}:${ek0}=${canonicalizeExtraValue(ev0, 1)},k${ek1.length}:${ek1}=${canonicalizeExtraValue(ev1, 1)}}`;
      }
    } else {
      extraKey = canonicalizeExtraValue(extra, 0);
    }
    return `${base}|x=${extraKey}`;
  }

  /**
   * Compute a fast, deterministic, collision-free canonical key for a
   * `ResourceTable.setSlot` descriptor (supporting flat and nested `view` /
   * `viewParams`, case-insensitive enum strings, and arbitrary property order)
   * without calling `JSON.stringify` or `Object.keys().sort()` on standard
   * descriptors.
   *
   * @param {object | number | null | undefined} descriptorOrHandle
   * @param {object} [viewParamsArg]
   * @returns {string}
   */
  function canonicalizeSlotDescriptorKey(descriptorOrHandle, viewParamsArg) {
    if (descriptorOrHandle === null || descriptorOrHandle === undefined) {
      return 'slot:empty';
    }
    let rawKind;
    let rawHandle = null;
    let directResource = null;
    let srcA = null;
    let srcB = null;

    if (typeof descriptorOrHandle === 'number') {
      rawHandle = descriptorOrHandle;
      if (viewParamsArg && typeof viewParamsArg === 'object') {
        srcA = viewParamsArg;
        rawKind = viewParamsArg.kind;
        srcB = viewParamsArg.view || viewParamsArg.viewParams || null;
      }
    } else if (typeof descriptorOrHandle === 'object') {
      if (isDirectGpuResource(descriptorOrHandle)) {
        directResource = descriptorOrHandle;
        if (viewParamsArg && typeof viewParamsArg === 'object') {
          srcA = viewParamsArg;
          rawKind = viewParamsArg.kind;
          srcB = viewParamsArg.view || viewParamsArg.viewParams || null;
        }
      } else {
        srcA = descriptorOrHandle;
        rawKind = descriptorOrHandle.kind;
        if (descriptorOrHandle.resource && typeof descriptorOrHandle.resource === 'object') {
          directResource = descriptorOrHandle.resource;
        }
        const candidateHandle =
          descriptorOrHandle.handle !== undefined
            ? descriptorOrHandle.handle
            : descriptorOrHandle.id !== undefined
              ? descriptorOrHandle.id
              : descriptorOrHandle.resourceId;
        if (typeof candidateHandle === 'number') {
          rawHandle = candidateHandle;
        } else if (candidateHandle && typeof candidateHandle === 'object') {
          directResource = candidateHandle;
        }
        srcB =
          (viewParamsArg && typeof viewParamsArg === 'object' ? viewParamsArg : null) ||
          descriptorOrHandle.view ||
          descriptorOrHandle.viewParams ||
          null;
      }
    } else {
      return `slot:raw:${canonicalizeExtraValue(descriptorOrHandle, 0)}`;
    }

    const kind = normalizeSlotKind(rawKind, directResource);
    const handle =
      rawHandle !== null && Number.isFinite(rawHandle) ? Math.floor(rawHandle) : null;

    const rawOffset =
      srcB && srcB.offset !== undefined
        ? srcB.offset
        : srcA && srcA.offset !== undefined
          ? srcA.offset
          : undefined;
    const rawSize =
      srcB && srcB.size !== undefined
        ? srcB.size
        : srcA && srcA.size !== undefined
          ? srcA.size
          : undefined;
    const rawFormat =
      srcB && srcB.format !== undefined
        ? srcB.format
        : srcA && srcA.format !== undefined
          ? srcA.format
          : undefined;
    const rawDimension =
      srcB && srcB.dimension !== undefined
        ? srcB.dimension
        : srcA && srcA.dimension !== undefined
          ? srcA.dimension
          : undefined;
    const rawAspect =
      srcB && srcB.aspect !== undefined
        ? srcB.aspect
        : srcA && srcA.aspect !== undefined
          ? srcA.aspect
          : undefined;
    const rawBaseMip =
      srcB && srcB.baseMipLevel !== undefined
        ? srcB.baseMipLevel
        : srcA && srcA.baseMipLevel !== undefined
          ? srcA.baseMipLevel
          : undefined;
    const rawMipCnt =
      srcB && srcB.mipLevelCount !== undefined
        ? srcB.mipLevelCount
        : srcA && srcA.mipLevelCount !== undefined
          ? srcA.mipLevelCount
          : undefined;
    const rawBaseLayer =
      srcB && srcB.baseArrayLayer !== undefined
        ? srcB.baseArrayLayer
        : srcA && srcA.baseArrayLayer !== undefined
          ? srcA.baseArrayLayer
          : undefined;
    const rawLayerCnt =
      srcB && srcB.arrayLayerCount !== undefined
        ? srcB.arrayLayerCount
        : srcA && srcA.arrayLayerCount !== undefined
          ? srcA.arrayLayerCount
          : undefined;
    const rawUsage =
      srcB && srcB.usage !== undefined
        ? srcB.usage
        : srcA && srcA.usage !== undefined
          ? srcA.usage
          : undefined;

    const offTok = encodeCanonicalOptionalUint(rawOffset, true);
    const szTok = encodeCanonicalOptionalUint(rawSize, false);
    const fmtTok = encodeCanonicalOptionalString(rawFormat, true);
    const dimTok = encodeCanonicalOptionalString(rawDimension, true);
    const aspTok = encodeCanonicalOptionalString(rawAspect, true);
    const bmTok = encodeCanonicalOptionalUint(rawBaseMip, true);
    const mcTok = encodeCanonicalOptionalUint(rawMipCnt, false);
    const blTok = encodeCanonicalOptionalUint(rawBaseLayer, true);
    const lcTok = encodeCanonicalOptionalUint(rawLayerCnt, false);
    const usageTok =
      rawUsage !== undefined && rawUsage !== null && Number.isFinite(Number(rawUsage))
        ? `d${Number(rawUsage) >>> 0}`
        : 'u';

    const extraViewKey =
      kind === 'buffer' || kind === 'sampler' ? '' : extractExtraViewKeyOnly(srcA, srcB);
    const handleTok = handle !== null ? `d${handle}` : directResource !== null ? 'r1' : 'n';
    const base = `slot|k=s${kind.length}:${kind}|h=${handleTok}|o=${offTok}|z=${szTok}|f=${fmtTok}|d=${dimTok}|a=${aspTok}|bm=${bmTok}|mc=${mcTok}|bl=${blTok}|lc=${lcTok}|u=${usageTok}`;
    return extraViewKey.length > 0 ? `${base}|x=${extraViewKey}` : base;
  }

  function cloneViewDescWithDimension(viewDesc, textureDimension) {
    const safeDesc = {};
    for (const k in viewDesc) {
      if (Object.prototype.hasOwnProperty.call(viewDesc, k)) {
        safeDesc[k] = viewDesc[k];
      }
    }
    safeDesc.dimension = textureDimension;
    return safeDesc;
  }

  // WebGPU-compatible GPUBufferUsage bitmask values (runtime/abi/playgta6_abi.h).
  const GPU_BUFFER_USAGE = Object.freeze({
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

  // WebGPU-compatible GPUTextureUsage bitmask values (runtime/abi/playgta6_abi.h).
  const GPU_TEXTURE_USAGE = Object.freeze({
    COPY_SRC: 0x0001,
    COPY_DST: 0x0002,
    TEXTURE_BINDING: 0x0004,
    STORAGE_BINDING: 0x0008,
    RENDER_ATTACHMENT: 0x0010,
  });

  // v1 GpuTextureFormat enum names (runtime/abi/playgta6_abi.h).
  const V1_TEXTURE_FORMAT_NAMES = Object.freeze([
    'rgba8unorm',
    'bgra8unorm',
    'rgba16float',
    'depth24plus',
    'depth32float',
    'bc7-rgba-unorm',
  ]);

  // v2 texture format codes ("WebGPU enum codes" in docs/gpu_commands.md & texture_packets.js).
  const TEXTURE_FORMAT_NAMES = Object.freeze([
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

  // GpuTextureDimension enum names (runtime/abi/playgta6_abi.h).
  const TEXTURE_DIMENSION_NAMES = Object.freeze(['1d', '2d', '3d']);

  // Valid GPUTextureViewDimension values per GPUTextureDimension per WebGPU spec.
  const VALID_VIEW_DIMENSIONS_BY_TEXTURE_DIMENSION = Object.freeze({
    '1d': new Set(['1d']),
    '2d': new Set(['2d', '2d-array', 'cube', 'cube-array']),
    '3d': new Set(['3d']),
  });

  /**
   * Check whether a requested `GPUTextureViewDimension` is valid for a
   * `GPUTexture` of the given `GPUTextureDimension` per WebGPU validation rules:
   * - `'1d'` texture -> `'1d'` only
   * - `'2d'` texture -> `'2d'`, `'2d-array'`, `'cube'`, `'cube-array'`
   * - `'3d'` texture -> `'3d'` only
   *
   * When `viewDimension` is `undefined` or `null`, returns `true` (WebGPU picks
   * the texture's default compatible view dimension).
   *
   * @param {string | number | null | undefined} textureDimension
   * @param {string | null | undefined} viewDimension
   * @returns {boolean}
   */
  function isViewDimensionCompatible(textureDimension, viewDimension) {
    if (viewDimension === undefined || viewDimension === null) {
      return true;
    }
    if (typeof viewDimension !== 'string') {
      return false;
    }
    let texDim;
    if (typeof textureDimension === 'string') {
      texDim =
        textureDimension === '2d' || textureDimension === '1d' || textureDimension === '3d'
          ? textureDimension
          : textureDimension.toLowerCase();
    } else if (typeof textureDimension === 'number' && Number.isInteger(textureDimension)) {
      texDim = TEXTURE_DIMENSION_NAMES[textureDimension];
    } else {
      return false;
    }
    const allowed = VALID_VIEW_DIMENSIONS_BY_TEXTURE_DIMENSION[texDim];
    if (!allowed) {
      return false;
    }
    if (allowed.has(viewDimension)) {
      return true;
    }
    return allowed.has(viewDimension.toLowerCase());
  }

  // All WebGPU BC1..BC7 4x4 block-compressed texture formats.
  const BC_TEXTURE_FORMATS = Object.freeze([
    'bc1-rgba-unorm',
    'bc1-rgba-unorm-srgb',
    'bc2-rgba-unorm',
    'bc2-rgba-unorm-srgb',
    'bc3-rgba-unorm',
    'bc3-rgba-unorm-srgb',
    'bc4-r-unorm',
    'bc4-r-snorm',
    'bc5-rg-unorm',
    'bc5-rg-snorm',
    'bc6h-rgb-ufloat',
    'bc6h-rgb-float',
    'bc7-rgba-unorm',
    'bc7-rgba-unorm-srgb',
  ]);

  const BC_FORMAT_SET = new Set(BC_TEXTURE_FORMATS);

  const TEXTURE_FORMAT_LOOKUP = Object.create(null);
  const FORMAT_BLOCK_DIM_LOOKUP = Object.create(null);
  const FORMAT_BYTES_PER_BLOCK_LOOKUP = Object.create(null);
  for (let _fi = 1; _fi < TEXTURE_FORMAT_NAMES.length; _fi += 1) {
    const _fn = TEXTURE_FORMAT_NAMES[_fi];
    TEXTURE_FORMAT_LOOKUP[_fn] = _fn;
    let _bd = 1;
    let _bpb = 4;
    if (_fn.startsWith('bc1-') || _fn.startsWith('bc4-')) {
      _bd = 4;
      _bpb = 8;
    } else if (
      _fn.startsWith('bc2-') ||
      _fn.startsWith('bc3-') ||
      _fn.startsWith('bc5-') ||
      _fn.startsWith('bc6h-') ||
      _fn.startsWith('bc7-')
    ) {
      _bd = 4;
      _bpb = 16;
    } else if (
      _fn === 'r8unorm' ||
      _fn === 'r8snorm' ||
      _fn === 'r8uint' ||
      _fn === 'r8sint' ||
      _fn === 'stencil8'
    ) {
      _bpb = 1;
    } else if (_fn.startsWith('r16') || _fn.startsWith('rg8') || _fn === 'depth16unorm') {
      _bpb = 2;
    } else if (_fn.startsWith('rg32') || _fn.startsWith('rgba16') || _fn === 'depth32float-stencil8') {
      _bpb = 8;
    } else if (_fn.startsWith('rgba32')) {
      _bpb = 16;
    }
    FORMAT_BLOCK_DIM_LOOKUP[_fn] = _bd;
    FORMAT_BYTES_PER_BLOCK_LOOKUP[_fn] = _bpb;
  }

  function isBcFormat(format) {
    if (typeof format !== 'string' || format.length < 10) {
      return false;
    }
    const c0 = format.charCodeAt(0);
    const c1 = format.charCodeAt(1);
    if ((c0 !== 98 && c0 !== 66) || (c1 !== 99 && c1 !== 67)) {
      return false;
    }
    return BC_FORMAT_SET.has(format) || BC_FORMAT_SET.has(format.toLowerCase());
  }

  /**
   * Estimate GPU VRAM footprint in bytes for a WebGPU texture across all mip levels,
   * array layers / 3D depth slices, and MSAA samples (#1077 live VRAM accounting).
   */
  function estimateTextureByteSize(
    width,
    height,
    depthOrArrayLayers = 1,
    mipLevelCount = 1,
    format = BC_FALLBACK_FORMAT,
    dimension = '2d',
    sampleCount = 1
  ) {
    const is1D = dimension === '1d';
    const is3D = dimension === '3d';
    const w0 = Math.max(1, Math.floor(Number(width) || 1));
    const h0 = is1D ? 1 : Math.max(1, Math.floor(Number(height) || 1));
    const d0 = is1D ? 1 : Math.max(1, Math.floor(Number(depthOrArrayLayers) || 1));
    const mips = Math.max(1, Math.floor(Number(mipLevelCount) || 1));
    const samples = Math.max(1, Math.floor(Number(sampleCount) || 1));

    let blockDim = 1;
    let bytesPerBlock = 4;
    if (typeof format === 'string' && format.length > 0) {
      let cachedBpb = FORMAT_BYTES_PER_BLOCK_LOOKUP[format];
      if (cachedBpb !== undefined) {
        blockDim = FORMAT_BLOCK_DIM_LOOKUP[format];
        bytesPerBlock = cachedBpb;
      } else {
        const fmt = format.toLowerCase();
        cachedBpb = FORMAT_BYTES_PER_BLOCK_LOOKUP[fmt];
        if (cachedBpb !== undefined) {
          blockDim = FORMAT_BLOCK_DIM_LOOKUP[fmt];
          bytesPerBlock = cachedBpb;
        } else if (fmt.startsWith('bc1-') || fmt.startsWith('bc4-')) {
          blockDim = 4;
          bytesPerBlock = 8;
        } else if (
          fmt.startsWith('bc2-') ||
          fmt.startsWith('bc3-') ||
          fmt.startsWith('bc5-') ||
          fmt.startsWith('bc6h-') ||
          fmt.startsWith('bc7-')
        ) {
          blockDim = 4;
          bytesPerBlock = 16;
        } else if (
          fmt === 'r8unorm' ||
          fmt === 'r8snorm' ||
          fmt === 'r8uint' ||
          fmt === 'r8sint' ||
          fmt === 'stencil8'
        ) {
          bytesPerBlock = 1;
        } else if (fmt.startsWith('r16') || fmt.startsWith('rg8') || fmt === 'depth16unorm') {
          bytesPerBlock = 2;
        } else if (
          fmt.startsWith('rg32') ||
          fmt.startsWith('rgba16') ||
          fmt === 'depth32float-stencil8'
        ) {
          bytesPerBlock = 8;
        } else if (fmt.startsWith('rgba32')) {
          bytesPerBlock = 16;
        }
      }
    }

    let total = 0;
    let mw = w0;
    let mh = h0;
    let md = d0;
    for (let mip = 0; mip < mips; mip += 1) {
      const bw = blockDim === 1 ? mw : Math.ceil(mw / blockDim);
      const bh = blockDim === 1 ? mh : Math.ceil(mh / blockDim);
      total += bw * bh * md * bytesPerBlock * samples;
      if (mw > 1) mw = Math.floor(mw / 2);
      if (!is1D && mh > 1) mh = Math.floor(mh / 2);
      if (is3D && md > 1) md = Math.floor(md / 2);
    }
    return total;
  }

  /**
   * Check whether a WebGPU device supports `texture-compression-bc`.
   * Returns `false` only when `device.features` exists and does not contain
   * `'texture-compression-bc'`.
   *
   * @param {object | null | undefined} device
   * @returns {boolean}
   */
  function deviceSupportsBc(device) {
    if (!device || !device.features) {
      return true;
    }
    const features = device.features;
    if (typeof features.has === 'function') {
      return Boolean(features.has(TEXTURE_COMPRESSION_BC_FEATURE));
    }
    if (Array.isArray(features)) {
      return features.includes(TEXTURE_COMPRESSION_BC_FEATURE);
    }
    if (typeof features[Symbol.iterator] === 'function') {
      for (const item of features) {
        if (item === TEXTURE_COMPRESSION_BC_FEATURE) {
          return true;
        }
      }
      return false;
    }
    if (typeof features === 'object') {
      return Boolean(features[TEXTURE_COMPRESSION_BC_FEATURE]);
    }
    return false;
  }

  function resolveTextureFormat(format, useV1Table = false) {
    if (typeof format === 'string' && format.length > 0 && format !== 'undefined') {
      return TEXTURE_FORMAT_LOOKUP[format] || format.toLowerCase();
    }
    if (typeof format === 'number' && Number.isInteger(format)) {
      if (useV1Table) {
        return V1_TEXTURE_FORMAT_NAMES[format] || BC_FALLBACK_FORMAT;
      }
      const name = TEXTURE_FORMAT_NAMES[format];
      if (format > 0 && name && name !== 'undefined') {
        return name;
      }
    }
    return BC_FALLBACK_FORMAT;
  }

  function resolveTextureDimension(dimension) {
    if (typeof dimension === 'string') {
      if (dimension === '2d' || dimension === '1d' || dimension === '3d') {
        return dimension;
      }
      const lower = dimension.toLowerCase();
      if (lower === '1d' || lower === '2d' || lower === '3d') {
        return lower;
      }
    }
    if (typeof dimension === 'number' && Number.isInteger(dimension)) {
      const name = TEXTURE_DIMENSION_NAMES[dimension];
      if (name) {
        return name;
      }
    }
    return '2d';
  }

  /**
   * Compute maximum valid WebGPU mip level count for texture dimensions.
   * For 1D/2D/2D-array textures this is `floor(log2(max(width, height))) + 1`;
   * for 3D textures this is `floor(log2(max(width, height, depth))) + 1`.
   *
   * @param {number} width
   * @param {number} height
   * @param {number} [depthOrArrayLayers=1]
   * @param {string} [dimension='2d']
   * @returns {number}
   */
  function computeMaxMipLevels(width, height, depthOrArrayLayers = 1, dimension = '2d') {
    const w = Math.max(1, Math.floor(Number(width) || 1));
    const h = dimension === '1d' ? 1 : Math.max(1, Math.floor(Number(height) || 1));
    const d = Math.max(1, Math.floor(Number(depthOrArrayLayers) || 1));
    const maxDim = dimension === '3d' ? Math.max(w, h, d) : Math.max(w, h);
    return Math.floor(Math.log2(maxDim)) + 1;
  }

  /**
   * Clamp a requested mip level count into `[1, maxMipLevels]`.
   *
   * @param {number | undefined} requestedMipLevels
   * @param {number} width
   * @param {number} height
   * @param {number} [depthOrArrayLayers=1]
   * @param {string} [dimension='2d']
   * @returns {{ mipLevelCount: number, maxMipLevels: number, clamped: boolean }}
   */
  function clampMipLevelCount(
    requestedMipLevels,
    width,
    height,
    depthOrArrayLayers = 1,
    dimension = '2d'
  ) {
    const maxMipLevels = computeMaxMipLevels(width, height, depthOrArrayLayers, dimension);
    if (requestedMipLevels === undefined || requestedMipLevels === null) {
      return { mipLevelCount: 1, maxMipLevels, clamped: false };
    }
    const numeric = Number(requestedMipLevels);
    if (!Number.isFinite(numeric)) {
      return { mipLevelCount: 1, maxMipLevels, clamped: true };
    }
    const truncated = Math.floor(numeric);
    const clampedValue = Math.min(maxMipLevels, Math.max(1, truncated));
    return {
      mipLevelCount: clampedValue,
      maxMipLevels,
      clamped: clampedValue !== numeric,
    };
  }

  /**
   * Clamp a texture `sampleCount` to WebGPU's valid set `{1, 4}`, falling back
   * to `1` whenever `mipLevelCount > 1` or multisampling is unsupported for the
   * texture's format/dimension/layers/usage.
   *
   * @param {number | undefined} requestedSampleCount
   * @param {{
   *   mipLevelCount?: number,
   *   format?: string,
   *   dimension?: string,
   *   depthOrArrayLayers?: number,
   *   usage?: number,
   * }} [context]
   * @returns {{ sampleCount: number, clamped: boolean }}
   */
  function clampSampleCount(requestedSampleCount, context = {}) {
    if (requestedSampleCount === undefined || requestedSampleCount === null) {
      return { sampleCount: 1, clamped: false };
    }
    const numeric = Number(requestedSampleCount);
    if (!Number.isFinite(numeric)) {
      return { sampleCount: 1, clamped: true };
    }

    const mipLevelCount = context.mipLevelCount !== undefined ? context.mipLevelCount : 1;
    const format = context.format || BC_FALLBACK_FORMAT;
    const dimension = context.dimension || '2d';
    const depthOrArrayLayers =
      context.depthOrArrayLayers !== undefined ? context.depthOrArrayLayers : 1;
    const usage = context.usage !== undefined ? context.usage >>> 0 : 0;

    const multisampleSupported =
      mipLevelCount <= 1 &&
      dimension === '2d' &&
      depthOrArrayLayers === 1 &&
      !isBcFormat(format) &&
      (usage & GPU_TEXTURE_USAGE.STORAGE_BINDING) === 0;

    let resolved;
    if (numeric <= 1) {
      resolved = 1;
    } else if (numeric >= 4 && multisampleSupported) {
      resolved = 4;
    } else {
      // Unsupported MSAA count (e.g. 2x) or texture constraints disallow MSAA.
      resolved = 1;
    }

    return {
      sampleCount: resolved,
      clamped: resolved !== numeric,
    };
  }

  /**
   * Round a single texture dimension up to a multiple of 4 (minimum 4) for BCn blocks.
   *
   * @param {number} dim
   * @returns {number}
   */
  function alignBcDimension(dim) {
    const n = Math.max(1, Math.floor(Number(dim) || 1));
    return Math.ceil(n / 4) * 4;
  }

  /**
   * Align a WebGPU `createBuffer` byte size to 4 bytes, enforcing a minimum of
   * 4 bytes (or 16 bytes when `GPUBufferUsage.UNIFORM` is present).
   * Uses floating-point ceiling rather than 32-bit bitwise ops so sizes > 2 GiB
   * never overflow.
   *
   * @param {number | bigint} requestedSize
   * @param {number} [usage=0]
   * @returns {{ requestedSize: number, alignedSize: number, padded: boolean, isUniform: boolean }}
   */
  function alignBufferSize(requestedSize, usage = 0) {
    const numeric = typeof requestedSize === 'bigint' ? Number(requestedSize) : Number(requestedSize);
    const rawSize = Number.isFinite(numeric) && numeric > 0 ? Math.floor(numeric) : 0;
    const usageFlags = Number(usage) >>> 0;
    const isUniform = (usageFlags & GPU_BUFFER_USAGE.UNIFORM) !== 0;
    const minSize = isUniform ? UNIFORM_BUFFER_MIN_BYTES : BUFFER_ALIGNMENT_BYTES;
    const aligned4 = rawSize <= 0 ? BUFFER_ALIGNMENT_BYTES : Math.ceil(rawSize / 4) * 4;
    const alignedSize = Math.max(minSize, aligned4);
    return {
      requestedSize: rawSize,
      alignedSize,
      padded: alignedSize !== rawSize,
      isUniform,
    };
  }

  /**
   * Slice an `ArrayBufferView`, `ArrayBuffer`, or `SharedArrayBuffer` into a
   * `Uint8Array` view for `queue.writeBuffer` without copying.
   *
   * @param {ArrayBufferView | ArrayBuffer | SharedArrayBuffer} data
   * @param {number} [dataOffset]
   * @param {number} [size]
   * @returns {Uint8Array}
   */
  function normalizeBufferUploadView(data, dataOffset, size) {
    if (data instanceof Uint8Array) {
      let start = 0;
      if (dataOffset !== undefined) {
        const numOff = Number(dataOffset);
        start = Number.isFinite(numOff) && numOff > 0 ? Math.floor(numOff) : 0;
      }
      const maxLen = Math.max(0, data.byteLength - start);
      let len = maxLen;
      if (size !== undefined) {
        const numSz = Number(size);
        len = Number.isFinite(numSz) && numSz > 0 ? Math.min(maxLen, Math.floor(numSz)) : 0;
      }
      if (start === 0 && len === data.byteLength) {
        return data;
      }
      return data.subarray(start, start + len);
    }
    if (ArrayBuffer.isView(data)) {
      const elemSize = data.BYTES_PER_ELEMENT || 1;
      let startBytes = 0;
      if (dataOffset !== undefined) {
        const numOff = Number(dataOffset);
        startBytes = Number.isFinite(numOff) && numOff > 0 ? Math.floor(numOff) * elemSize : 0;
      }
      const maxBytes = Math.max(0, data.byteLength - startBytes);
      let lenBytes = maxBytes;
      if (size !== undefined) {
        const numSz = Number(size);
        lenBytes =
          Number.isFinite(numSz) && numSz > 0
            ? Math.min(maxBytes, Math.floor(numSz) * elemSize)
            : 0;
      }
      return new Uint8Array(data.buffer, data.byteOffset + startBytes, lenBytes);
    }
    if (
      data instanceof ArrayBuffer ||
      (typeof SharedArrayBuffer !== 'undefined' && data instanceof SharedArrayBuffer)
    ) {
      let startBytes = 0;
      if (dataOffset !== undefined) {
        const numOff = Number(dataOffset);
        startBytes = Number.isFinite(numOff) && numOff > 0 ? Math.floor(numOff) : 0;
      }
      const maxBytes = Math.max(0, data.byteLength - startBytes);
      let lenBytes = maxBytes;
      if (size !== undefined) {
        const numSz = Number(size);
        lenBytes = Number.isFinite(numSz) && numSz > 0 ? Math.min(maxBytes, Math.floor(numSz)) : 0;
      }
      return new Uint8Array(data, startBytes, lenBytes);
    }
    throw new TypeError('writeBuffer data must be an ArrayBufferView or ArrayBuffer');
  }

  /**
   * Normalize and 4-byte-align a `queue.writeBuffer` payload so odd-length
   * CBV/VB uploads never fail WebGPU validation.
   *
   * @param {ArrayBufferView | ArrayBuffer | SharedArrayBuffer} data
   * @param {number} [dataOffset]
   * @param {number} [size]
   * @returns {{ bytes: Uint8Array, originalByteLength: number, alignedByteLength: number, padded: boolean }}
   */
  function padBufferUploadData(data, dataOffset, size) {
    const byteView = normalizeBufferUploadView(data, dataOffset, size);

    const originalByteLength = byteView.byteLength;
    if (originalByteLength === 0) {
      return {
        bytes: EMPTY_UINT8_ARRAY,
        originalByteLength: 0,
        alignedByteLength: 0,
        padded: false,
      };
    }

    const remainder = originalByteLength % BUFFER_ALIGNMENT_BYTES;
    if (remainder !== 0) {
      const alignedByteLength = originalByteLength + (BUFFER_ALIGNMENT_BYTES - remainder);
      const paddedCopy = new Uint8Array(alignedByteLength);
      paddedCopy.set(byteView, 0);
      return {
        bytes: paddedCopy,
        originalByteLength,
        alignedByteLength,
        padded: true,
      };
    }

    const isShared =
      typeof SharedArrayBuffer !== 'undefined' && byteView.buffer instanceof SharedArrayBuffer;
    if (isShared) {
      const copy = new Uint8Array(originalByteLength);
      copy.set(byteView, 0);
      return {
        bytes: copy,
        originalByteLength,
        alignedByteLength: originalByteLength,
        padded: false,
      };
    }

    return {
      bytes: byteView,
      originalByteLength,
      alignedByteLength: originalByteLength,
      padded: false,
    };
  }

  function createCreateTexture2DecodeScratch() {
    return {
      id: 0,
      error: undefined,
      descriptor: {
        size: { width: 0, height: 0, depthOrArrayLayers: 1 },
        mipLevelCount: 1,
        sampleCount: 1,
        dimension: '2d',
        format: BC_FALLBACK_FORMAT,
        usage: 0,
        viewFormats: undefined,
      },
      _viewFormatsScratch: [],
    };
  }

  /**
   * Decode a binary ABI v2 `CreateTexture2` payload (opcode 35, 40 bytes) into a
   * pre-allocated scratch object (zero heap allocations when `viewFormatCount === 0`)
   * with strict bounds checks on `offset` and `payloadBytes`.
   *
   * @param {object} out
   * @param {DataView} view
   * @param {number} [offset=0]
   * @param {number} [payloadBytes]
   * @returns {object}
   */
  function decodeCreateTexture2Into(out, view, offset = 0, payloadBytes) {
    if (!(view instanceof DataView)) {
      throw new TypeError('decodeCreateTexture2 expects a DataView');
    }
    if (typeof offset !== 'number' || !Number.isInteger(offset) || offset < 0 || offset > view.byteLength) {
      out.id = 0;
      out.error = `CreateTexture2: offset ${String(offset)} out of range [0, ${view.byteLength}]`;
      return out;
    }
    const remaining = view.byteLength - offset;
    let available = remaining;
    if (payloadBytes !== undefined) {
      if (
        typeof payloadBytes !== 'number' ||
        !Number.isFinite(payloadBytes) ||
        payloadBytes < 0
      ) {
        out.id = 0;
        out.error = `CreateTexture2: invalid payloadBytes ${String(payloadBytes)}`;
        return out;
      }
      const flooredPayload = Math.floor(payloadBytes);
      if (flooredPayload > remaining) {
        out.id = 0;
        out.error = `CreateTexture2: payload ${flooredPayload} exceeds remaining ${remaining} bytes`;
        return out;
      }
      available = flooredPayload;
    }
    if (available < CREATE_TEXTURE2_PAYLOAD_BYTES) {
      out.id = 0;
      out.error = `CreateTexture2: payload ${available} < ${CREATE_TEXTURE2_PAYLOAD_BYTES} bytes`;
      return out;
    }

    const id = view.getUint32(offset, true);
    const width = view.getUint32(offset + 4, true);
    const height = view.getUint32(offset + 8, true);
    const depthOrArrayLayers = Math.max(1, view.getUint32(offset + 12, true));
    const mipLevelCount = view.getUint32(offset + 16, true);
    const sampleCount = view.getUint32(offset + 20, true);
    const usage = view.getUint32(offset + 24, true);
    const dimensionCode = view.getUint8(offset + 28);
    const formatCode = view.getUint8(offset + 29);
    const viewFormatCount = view.getUint8(offset + 30);

    const format = TEXTURE_FORMAT_NAMES[formatCode];
    if (formatCode === 0 || format === undefined) {
      out.id = id;
      out.error = `CreateTexture2 ${id}: invalid texture format code ${formatCode}`;
      return out;
    }

    const dimension = TEXTURE_DIMENSION_NAMES[dimensionCode];
    if (dimension === undefined) {
      out.id = id;
      out.error = `CreateTexture2 ${id}: invalid dimension ${dimensionCode}`;
      return out;
    }

    if (viewFormatCount > MAX_TEXTURE_VIEW_FORMATS) {
      out.id = id;
      out.error = `CreateTexture2 ${id}: view_format_count ${viewFormatCount} > ${MAX_TEXTURE_VIEW_FORMATS}`;
      return out;
    }

    const vfArr = out._viewFormatsScratch;
    vfArr.length = 0;
    if (viewFormatCount > 0) {
      for (let i = 0; i < viewFormatCount; i += 1) {
        const code = view.getUint8(offset + 32 + i);
        const name = TEXTURE_FORMAT_NAMES[code];
        if (code === 0 || name === undefined) {
          vfArr.length = 0;
          out.id = id;
          out.error = `CreateTexture2 ${id}: invalid view format code ${code}`;
          return out;
        }
        vfArr.push(name);
      }
    }

    const desc = out.descriptor;
    desc.size.width = width;
    desc.size.height = height;
    desc.size.depthOrArrayLayers = depthOrArrayLayers;
    desc.mipLevelCount = mipLevelCount;
    desc.sampleCount = sampleCount;
    desc.dimension = dimension;
    desc.format = format;
    desc.usage = usage;
    desc.viewFormats = viewFormatCount > 0 ? vfArr : undefined;
    out.id = id;
    out.error = undefined;
    return out;
  }

  /**
   * Decode a binary ABI v2 `CreateTexture2` payload (opcode 35, 40 bytes,
   * `GpuCreateTexture2Payload` in `runtime/abi/playgta6_abi.h`).
   *
   * Preserves raw `mipLevelCount` and `sampleCount` so `sanitizeTextureDescriptor`
   * can clamp them accurately and update telemetry counters.
   *
   * @param {DataView} view
   * @param {number} [offset=0]
   * @param {number} [payloadBytes]
   * @returns {{ id: number, descriptor?: object, error?: string }}
   */
  function decodeCreateTexture2(view, offset = 0, payloadBytes) {
    if (!(view instanceof DataView)) {
      throw new TypeError('decodeCreateTexture2 expects a DataView');
    }
    if (typeof offset !== 'number' || !Number.isInteger(offset) || offset < 0 || offset > view.byteLength) {
      return {
        id: 0,
        error: `CreateTexture2: offset ${String(offset)} out of range [0, ${view.byteLength}]`,
      };
    }
    const remaining = view.byteLength - offset;
    let available = remaining;
    if (payloadBytes !== undefined) {
      if (
        typeof payloadBytes !== 'number' ||
        !Number.isFinite(payloadBytes) ||
        payloadBytes < 0
      ) {
        return {
          id: 0,
          error: `CreateTexture2: invalid payloadBytes ${String(payloadBytes)}`,
        };
      }
      const flooredPayload = Math.floor(payloadBytes);
      if (flooredPayload > remaining) {
        return {
          id: 0,
          error: `CreateTexture2: payload ${flooredPayload} exceeds remaining ${remaining} bytes`,
        };
      }
      available = flooredPayload;
    }
    if (available < CREATE_TEXTURE2_PAYLOAD_BYTES) {
      return {
        id: 0,
        error: `CreateTexture2: payload ${available} < ${CREATE_TEXTURE2_PAYLOAD_BYTES} bytes`,
      };
    }

    const id = view.getUint32(offset, true);
    const width = view.getUint32(offset + 4, true);
    const height = view.getUint32(offset + 8, true);
    const depthOrArrayLayers = Math.max(1, view.getUint32(offset + 12, true));
    const mipLevelCount = view.getUint32(offset + 16, true);
    const sampleCount = view.getUint32(offset + 20, true);
    const usage = view.getUint32(offset + 24, true);
    const dimensionCode = view.getUint8(offset + 28);
    const formatCode = view.getUint8(offset + 29);
    const viewFormatCount = view.getUint8(offset + 30);

    const format = TEXTURE_FORMAT_NAMES[formatCode];
    if (formatCode === 0 || format === undefined) {
      return {
        id,
        error: `CreateTexture2 ${id}: invalid texture format code ${formatCode}`,
      };
    }

    const dimension = TEXTURE_DIMENSION_NAMES[dimensionCode];
    if (dimension === undefined) {
      return {
        id,
        error: `CreateTexture2 ${id}: invalid dimension ${dimensionCode}`,
      };
    }

    if (viewFormatCount > MAX_TEXTURE_VIEW_FORMATS) {
      return {
        id,
        error: `CreateTexture2 ${id}: view_format_count ${viewFormatCount} > ${MAX_TEXTURE_VIEW_FORMATS}`,
      };
    }

    let viewFormats = null;
    if (viewFormatCount > 0) {
      viewFormats = new Array(viewFormatCount);
      for (let i = 0; i < viewFormatCount; i += 1) {
        const code = view.getUint8(offset + 32 + i);
        const name = TEXTURE_FORMAT_NAMES[code];
        if (code === 0 || name === undefined) {
          return {
            id,
            error: `CreateTexture2 ${id}: invalid view format code ${code}`,
          };
        }
        viewFormats[i] = name;
      }
    }

    const descriptor = {
      size: { width, height, depthOrArrayLayers },
      mipLevelCount,
      sampleCount,
      dimension,
      format,
      usage,
    };
    if (viewFormats !== null) {
      descriptor.viewFormats = viewFormats;
    }

    return { id, descriptor };
  }

  function extractTextureSize(descriptor, dimension) {
    let rawWidth = 1;
    let rawHeight = 1;
    let rawDepth = 1;

    if (descriptor.size !== undefined && descriptor.size !== null) {
      if (Array.isArray(descriptor.size)) {
        rawWidth = descriptor.size[0] !== undefined ? descriptor.size[0] : 1;
        rawHeight = descriptor.size[1] !== undefined ? descriptor.size[1] : 1;
        rawDepth = descriptor.size[2] !== undefined ? descriptor.size[2] : 1;
      } else if (typeof descriptor.size === 'object') {
        rawWidth = descriptor.size.width !== undefined ? descriptor.size.width : 1;
        rawHeight = descriptor.size.height !== undefined ? descriptor.size.height : 1;
        rawDepth =
          descriptor.size.depthOrArrayLayers !== undefined
            ? descriptor.size.depthOrArrayLayers
            : descriptor.size.depth !== undefined
              ? descriptor.size.depth
              : 1;
      }
    } else {
      rawWidth = descriptor.width !== undefined ? descriptor.width : 1;
      rawHeight = descriptor.height !== undefined ? descriptor.height : 1;
      rawDepth =
        descriptor.depthOrArrayLayers !== undefined
          ? descriptor.depthOrArrayLayers
          : descriptor.depth !== undefined
            ? descriptor.depth
            : descriptor.arrayLayers !== undefined
              ? descriptor.arrayLayers
              : 1;
    }

    const width = Math.max(1, Math.floor(Number(rawWidth) || 1));
    const height = dimension === '1d' ? 1 : Math.max(1, Math.floor(Number(rawHeight) || 1));
    const depthOrArrayLayers =
      dimension === '1d' ? 1 : Math.max(1, Math.floor(Number(rawDepth) || 1));

    return { width, height, depthOrArrayLayers };
  }

  /**
   * Sanitize a WebGPU texture descriptor (including `CreateTexture2` metadata):
   * - Falls back `BC1..BC7` formats to `'rgba8unorm'` when `device.features`
   *   exists and lacks `'texture-compression-bc'`.
   * - Aligns `BC1..BC7` width/height up to multiples of 4 when BC is supported.
   * - Clamps `mipLevelCount` into `[1, floor(log2(max(width, height))) + 1]`
   *   (or including `depth` for `'3d'`).
   * - Clamps `sampleCount` to `{1, 4}` (falling back to `1` if `mipLevelCount > 1`
   *   or multisampling is unsupported).
   * - Normalizes `viewFormats` (remapping BC view formats on BC fallback).
   *
   * @param {object} rawDescriptor
   * @param {object | null | undefined} [device]
   * @param {{ useV1FormatTable?: boolean, promote1DTo2D?: boolean }} [options]
   * @returns {{
   *   descriptor: object,
   *   originalFormat: string,
   *   effectiveFormat: string,
   *   bcFormatFallback: boolean,
   *   bcDimensionAligned: boolean,
   *   mipClamped: boolean,
   *   sampleClamped: boolean,
   *   promoted1DTo2D: boolean,
   * }}
   */
  function sanitizeTextureDescriptor(rawDescriptor, device, options = {}) {
    if (!rawDescriptor || typeof rawDescriptor !== 'object') {
      throw new TypeError('sanitizeTextureDescriptor expects a descriptor object');
    }

    const rawDimension = resolveTextureDimension(rawDescriptor.dimension);
    const promoted1DTo2D = rawDimension === '1d' && Boolean(options && options.promote1DTo2D);
    const dimension = promoted1DTo2D ? '2d' : rawDimension;
    const originalFormat = resolveTextureFormat(
      rawDescriptor.format,
      Boolean(options && options.useV1FormatTable)
    );
    const usage =
      rawDescriptor.usage !== undefined
        ? Number(rawDescriptor.usage) >>> 0
        : rawDescriptor.usageFlags !== undefined
          ? Number(rawDescriptor.usageFlags) >>> 0
          : GPU_TEXTURE_USAGE.TEXTURE_BINDING | GPU_TEXTURE_USAGE.COPY_DST;

    let { width, height, depthOrArrayLayers } = extractTextureSize(rawDescriptor, rawDimension);

    let effectiveFormat = originalFormat;
    let bcFormatFallback = false;
    let bcDimensionAligned = false;

    if (isBcFormat(originalFormat)) {
      if (!deviceSupportsBc(device)) {
        effectiveFormat = BC_FALLBACK_FORMAT;
        bcFormatFallback = true;
      } else {
        const alignedWidth = alignBcDimension(width);
        const alignedHeight = dimension === '1d' ? height : alignBcDimension(height);
        if (alignedWidth !== width || alignedHeight !== height) {
          width = alignedWidth;
          height = alignedHeight;
          bcDimensionAligned = true;
        }
      }
    }

    const requestedMipLevels =
      rawDescriptor.mipLevelCount !== undefined
        ? rawDescriptor.mipLevelCount
        : rawDescriptor.mipLevels;
    const mipResult = clampMipLevelCount(
      requestedMipLevels,
      width,
      height,
      depthOrArrayLayers,
      dimension
    );

    const requestedSampleCount =
      rawDescriptor.sampleCount !== undefined
        ? rawDescriptor.sampleCount
        : rawDescriptor.samples;
    const sampleResult = clampSampleCount(requestedSampleCount, {
      mipLevelCount: mipResult.mipLevelCount,
      format: effectiveFormat,
      dimension,
      depthOrArrayLayers,
      usage,
    });

    const sanitizedDesc = {
      size: { width, height, depthOrArrayLayers },
      mipLevelCount: mipResult.mipLevelCount,
      sampleCount: sampleResult.sampleCount,
      dimension,
      format: effectiveFormat,
      usage,
    };

    if (typeof rawDescriptor.label === 'string' && rawDescriptor.label.length > 0) {
      sanitizedDesc.label = rawDescriptor.label;
    }

    if (Array.isArray(rawDescriptor.viewFormats) && rawDescriptor.viewFormats.length > 0) {
      const rawLen = rawDescriptor.viewFormats.length;
      const normalizedViews = [];
      const seen = rawLen > 1 ? new Set() : null;
      for (let i = 0; i < rawLen; i += 1) {
        const rawVf = rawDescriptor.viewFormats[i];
        let vf =
          typeof rawVf === 'string'
            ? TEXTURE_FORMAT_LOOKUP[rawVf] || rawVf.toLowerCase()
            : typeof rawVf === 'number' && rawVf > 0
              ? TEXTURE_FORMAT_NAMES[rawVf]
              : undefined;
        if (!vf || vf === 'undefined') {
          continue;
        }
        if (bcFormatFallback && isBcFormat(vf)) {
          vf = vf.endsWith('-srgb') ? BC_FALLBACK_SRGB_FORMAT : BC_FALLBACK_FORMAT;
        }
        if (seen === null) {
          normalizedViews.push(vf);
        } else if (!seen.has(vf)) {
          seen.add(vf);
          normalizedViews.push(vf);
        }
      }
      if (normalizedViews.length > 0) {
        sanitizedDesc.viewFormats = normalizedViews;
      }
    }

    return {
      descriptor: sanitizedDesc,
      originalFormat,
      effectiveFormat,
      bcFormatFallback,
      bcDimensionAligned,
      mipClamped: mipResult.clamped,
      sampleClamped: sampleResult.clamped,
      promoted1DTo2D,
    };
  }

  /**
   * Normalize `createBuffer(id, descOrSize, usageArg)` arguments and compute
   * 4-byte / uniform-16-byte alignment.
   *
   * @param {number} id
   * @param {object | number | bigint} descOrSize
   * @param {number} [usageArg]
   * @returns {{ usageFlags: number, mappedAtCreation: boolean, label: string, aligned: object, createDesc: object }}
   */
  function normalizeBufferCreateArgs(id, descOrSize, usageArg) {
    let rawSize;
    let usage;
    let mappedAtCreation = false;
    let label = `buffer:${id}`;

    if (descOrSize !== null && typeof descOrSize === 'object') {
      rawSize = descOrSize.size !== undefined ? descOrSize.size : descOrSize.byteSize;
      usage = descOrSize.usage !== undefined ? descOrSize.usage : descOrSize.usageFlags;
      mappedAtCreation = Boolean(descOrSize.mappedAtCreation);
      if (typeof descOrSize.label === 'string' && descOrSize.label.length > 0) {
        label = descOrSize.label;
      }
    } else {
      rawSize = descOrSize;
      usage = usageArg;
    }

    const usageFlags =
      usage !== undefined
        ? Number(usage) >>> 0
        : GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.VERTEX;

    const aligned = alignBufferSize(rawSize, usageFlags);
    const createDesc = {
      size: aligned.alignedSize,
      usage: usageFlags,
    };
    if (mappedAtCreation) {
      createDesc.mappedAtCreation = true;
    }
    if (label) {
      createDesc.label = label;
    }

    return { usageFlags, mappedAtCreation, label, aligned, createDesc };
  }

  /**
   * Normalize metadata and VRAM byte estimate for an externally created
   * `GPUTexture` registered via `ResourceTable.setTexture()`.
   *
   * @param {number} id
   * @param {object} texture
   * @param {object} opts
   * @returns {{ dimension: string, estimatedBytes: number, meta: object }}
   */
  function normalizeExternalTextureMeta(id, texture, opts) {
    const rawDesc = texture.desc && typeof texture.desc === 'object' ? texture.desc : null;
    const dimension = resolveTextureDimension(
      opts.dimension !== undefined
        ? opts.dimension
        : texture.dimension !== undefined
          ? texture.dimension
          : rawDesc && rawDesc.dimension !== undefined
            ? rawDesc.dimension
            : '2d'
    );

    const rawSize = rawDesc && rawDesc.size && typeof rawDesc.size === 'object' ? rawDesc.size : null;
    const width = Math.max(
      1,
      Math.floor(
        Number(
          opts.width !== undefined
            ? opts.width
            : texture.width !== undefined
              ? texture.width
              : rawSize && rawSize.width !== undefined
                ? rawSize.width
                : 1
        ) || 1
      )
    );
    const height =
      dimension === '1d'
        ? 1
        : Math.max(
            1,
            Math.floor(
              Number(
                opts.height !== undefined
                  ? opts.height
                  : texture.height !== undefined
                    ? texture.height
                    : rawSize && rawSize.height !== undefined
                      ? rawSize.height
                      : 1
              ) || 1
            )
          );
    const depthOrArrayLayers =
      dimension === '1d'
        ? 1
        : Math.max(
            1,
            Math.floor(
              Number(
                opts.depthOrArrayLayers !== undefined
                  ? opts.depthOrArrayLayers
                  : texture.depthOrArrayLayers !== undefined
                    ? texture.depthOrArrayLayers
                    : rawSize && rawSize.depthOrArrayLayers !== undefined
                      ? rawSize.depthOrArrayLayers
                      : 1
              ) || 1
            )
          );
    const format = resolveTextureFormat(
      opts.format !== undefined
        ? opts.format
        : texture.format !== undefined
          ? texture.format
          : rawDesc && rawDesc.format !== undefined
            ? rawDesc.format
            : BC_FALLBACK_FORMAT
    );
    const usage =
      opts.usage !== undefined
        ? Number(opts.usage) >>> 0
        : texture.usage !== undefined
          ? Number(texture.usage) >>> 0
          : rawDesc && rawDesc.usage !== undefined
            ? Number(rawDesc.usage) >>> 0
            : 0;

    const resolvedMips = Math.max(
      1,
      Math.floor(
        Number(
          opts.mipLevelCount !== undefined
            ? opts.mipLevelCount
            : texture.mipLevelCount !== undefined
              ? texture.mipLevelCount
              : rawDesc && rawDesc.mipLevelCount !== undefined
                ? rawDesc.mipLevelCount
                : 1
        ) || 1
      )
    );
    const resolvedSamples = Math.max(
      1,
      Math.floor(
        Number(
          opts.sampleCount !== undefined
            ? opts.sampleCount
            : texture.sampleCount !== undefined
              ? texture.sampleCount
              : rawDesc && rawDesc.sampleCount !== undefined
                ? rawDesc.sampleCount
                : 1
        ) || 1
      )
    );
    const estimatedBytes = estimateTextureByteSize(
      width,
      height,
      depthOrArrayLayers,
      resolvedMips,
      format,
      dimension,
      resolvedSamples
    );
    const meta = {
      id,
      width,
      height,
      depthOrArrayLayers,
      mipLevelCount: resolvedMips,
      sampleCount: resolvedSamples,
      dimension,
      format,
      originalFormat: format,
      usage,
      byteSize: estimatedBytes,
      viewFormats: EMPTY_VIEW_FORMATS,
      bcFormatFallback: false,
      bcDimensionAligned: false,
      mipClamped: false,
      sampleClamped: false,
      promoted1DTo2D: false,
    };
    return { dimension, estimatedBytes, meta };
  }

  /**
   * Resolve the actual WebGPU texture dimension (`'1d' | '2d' | '3d'`) from
   * a `GPUTexture` object or metadata map.
   *
   * @param {object | null | undefined} texture
   * @param {Map<number, object> | null | undefined} textureMetaMap
   * @param {number | null | undefined} textureId
   * @returns {string}
   */
  function resolveActualTextureDimension(texture, textureMetaMap, textureId) {
    if (texture && typeof texture.dimension === 'string') {
      const raw = texture.dimension;
      if (raw === '2d' || raw === '1d' || raw === '3d') {
        return raw;
      }
      const d = raw.toLowerCase();
      if (d === '1d' || d === '2d' || d === '3d') {
        return d;
      }
    }
    if (texture && texture.desc && typeof texture.desc.dimension === 'string') {
      const raw = texture.desc.dimension;
      if (raw === '2d' || raw === '1d' || raw === '3d') {
        return raw;
      }
      const d = raw.toLowerCase();
      if (d === '1d' || d === '2d' || d === '3d') {
        return d;
      }
    }
    if (textureId !== undefined && textureId !== null && textureMetaMap) {
      const meta = textureMetaMap.get(textureId);
      if (meta && typeof meta.dimension === 'string') {
        return meta.dimension;
      }
    }
    return '2d';
  }

  /**
   * Validate and guard a `GPUTextureViewDescriptor` against its parent texture's
   * actual dimension, writing the result into the pre-allocated `out` scratch
   * object (zero allocations on the compatible fast path).
   *
   * @param {{ viewDesc: any, adjusted: boolean, textureDimension: string, requestedDim?: any }} out
   * @param {object | null | undefined} texture
   * @param {object | null | undefined} viewDesc
   * @param {Map<number, object> | null | undefined} textureMetaMap
   * @param {number | null | undefined} textureId
   * @returns {object}
   */
  function sanitizeViewDescriptorForTextureInto(out, texture, viewDesc, textureMetaMap, textureId) {
    const textureDimension = resolveActualTextureDimension(texture, textureMetaMap, textureId);
    out.textureDimension = textureDimension;
    out.requestedDim = undefined;
    if (viewDesc === undefined || viewDesc === null || typeof viewDesc !== 'object') {
      out.viewDesc = viewDesc;
      out.adjusted = false;
      return out;
    }
    const requestedDim = viewDesc.dimension;
    if (requestedDim === undefined || requestedDim === null) {
      out.viewDesc = viewDesc;
      out.adjusted = false;
      return out;
    }
    if (isViewDimensionCompatible(textureDimension, requestedDim)) {
      out.viewDesc = viewDesc;
      out.adjusted = false;
      return out;
    }
    const safeDesc = cloneViewDescWithDimension(viewDesc, textureDimension);
    if (textureDimension === '1d') {
      if (safeDesc.baseArrayLayer !== undefined && safeDesc.baseArrayLayer > 0) {
        safeDesc.baseArrayLayer = 0;
      }
      if (safeDesc.arrayLayerCount !== undefined && safeDesc.arrayLayerCount > 1) {
        safeDesc.arrayLayerCount = 1;
      }
    }
    out.viewDesc = safeDesc;
    out.adjusted = true;
    out.requestedDim = requestedDim;
    return out;
  }

  function createSlotDescriptorScratch() {
    return {
      kind: 'generic',
      handle: null,
      directResource: null,
      offset: 0,
      size: undefined,
      format: undefined,
      dimension: undefined,
      aspect: undefined,
      baseMipLevel: 0,
      mipLevelCount: undefined,
      baseArrayLayer: 0,
      arrayLayerCount: undefined,
      usage: undefined,
      extraViewParams: null,
      extraViewKey: '',
    };
  }

  /**
   * Parse and normalize `ResourceTable.setSlot(slotIndex, descriptorOrHandle, viewParamsArg)`
   * into a pre-allocated scratch object without allocating intermediate containers on
   * standard descriptors.
   *
   * @param {object} out
   * @param {object | number} descriptorOrHandle
   * @param {object} [viewParamsArg]
   * @returns {object}
   */
  function parseSlotDescriptorInto(out, descriptorOrHandle, viewParamsArg) {
    let rawKind;
    let rawHandle = null;
    let directResource = null;
    let primaryParams = null;
    let nestedViewParams = null;

    if (typeof descriptorOrHandle === 'number') {
      rawHandle = descriptorOrHandle;
      if (viewParamsArg && typeof viewParamsArg === 'object') {
        primaryParams = viewParamsArg;
        rawKind = viewParamsArg.kind;
        nestedViewParams = viewParamsArg.view || viewParamsArg.viewParams || null;
      }
    } else if (typeof descriptorOrHandle === 'object') {
      if (isDirectGpuResource(descriptorOrHandle)) {
        directResource = descriptorOrHandle;
        if (viewParamsArg && typeof viewParamsArg === 'object') {
          primaryParams = viewParamsArg;
          rawKind = viewParamsArg.kind;
          nestedViewParams = viewParamsArg.view || viewParamsArg.viewParams || null;
        }
      } else {
        primaryParams = descriptorOrHandle;
        rawKind = descriptorOrHandle.kind;
        if (descriptorOrHandle.resource && typeof descriptorOrHandle.resource === 'object') {
          directResource = descriptorOrHandle.resource;
        }
        const candidateHandle =
          descriptorOrHandle.handle !== undefined
            ? descriptorOrHandle.handle
            : descriptorOrHandle.id !== undefined
              ? descriptorOrHandle.id
              : descriptorOrHandle.resourceId;
        if (typeof candidateHandle === 'number') {
          rawHandle = candidateHandle;
        } else if (candidateHandle && typeof candidateHandle === 'object') {
          directResource = candidateHandle;
        }
        nestedViewParams =
          (viewParamsArg && typeof viewParamsArg === 'object' ? viewParamsArg : null) ||
          descriptorOrHandle.view ||
          descriptorOrHandle.viewParams ||
          null;
      }
    } else {
      throw new TypeError(
        'ResourceTable setSlot expects a descriptor object, numeric handle, GPU resource, or null'
      );
    }

    const srcA = primaryParams;
    const srcB = nestedViewParams;

    const rawOffset =
      srcB && srcB.offset !== undefined
        ? srcB.offset
        : srcA && srcA.offset !== undefined
          ? srcA.offset
          : undefined;
    const rawSize =
      srcB && srcB.size !== undefined
        ? srcB.size
        : srcA && srcA.size !== undefined
          ? srcA.size
          : undefined;
    const rawFormat =
      srcB && srcB.format !== undefined
        ? srcB.format
        : srcA && srcA.format !== undefined
          ? srcA.format
          : undefined;
    const rawDimension =
      srcB && srcB.dimension !== undefined
        ? srcB.dimension
        : srcA && srcA.dimension !== undefined
          ? srcA.dimension
          : undefined;
    const rawAspect =
      srcB && srcB.aspect !== undefined
        ? srcB.aspect
        : srcA && srcA.aspect !== undefined
          ? srcA.aspect
          : undefined;
    const rawBaseMip =
      srcB && srcB.baseMipLevel !== undefined
        ? srcB.baseMipLevel
        : srcA && srcA.baseMipLevel !== undefined
          ? srcA.baseMipLevel
          : undefined;
    const rawMipCnt =
      srcB && srcB.mipLevelCount !== undefined
        ? srcB.mipLevelCount
        : srcA && srcA.mipLevelCount !== undefined
          ? srcA.mipLevelCount
          : undefined;
    const rawBaseLayer =
      srcB && srcB.baseArrayLayer !== undefined
        ? srcB.baseArrayLayer
        : srcA && srcA.baseArrayLayer !== undefined
          ? srcA.baseArrayLayer
          : undefined;
    const rawLayerCnt =
      srcB && srcB.arrayLayerCount !== undefined
        ? srcB.arrayLayerCount
        : srcA && srcA.arrayLayerCount !== undefined
          ? srcA.arrayLayerCount
          : undefined;
    const rawUsage =
      srcB && srcB.usage !== undefined
        ? srcB.usage
        : srcA && srcA.usage !== undefined
          ? srcA.usage
          : undefined;

    const kind = normalizeSlotKind(rawKind, directResource);
    const extraRes =
      kind === 'buffer' || kind === 'sampler'
        ? EMPTY_EXTRA_VIEW_RESULT
        : extractExtraViewParams(srcA, srcB);

    out.kind = kind;
    out.handle = rawHandle !== null && Number.isFinite(rawHandle) ? Math.floor(rawHandle) : null;
    out.directResource = directResource;
    out.offset =
      rawOffset !== undefined && rawOffset !== null && Number.isFinite(Number(rawOffset))
        ? Math.max(0, Math.floor(Number(rawOffset)))
        : 0;
    out.size =
      rawSize !== undefined && rawSize !== null && Number.isFinite(Number(rawSize))
        ? Math.max(0, Math.floor(Number(rawSize)))
        : undefined;
    out.format =
      typeof rawFormat === 'string' && rawFormat.length > 0
        ? TEXTURE_FORMAT_LOOKUP[rawFormat] || rawFormat.toLowerCase()
        : undefined;
    out.dimension =
      typeof rawDimension === 'string' && rawDimension.length > 0
        ? LOWERCASE_VIEW_DIM_LOOKUP[rawDimension] || rawDimension.toLowerCase()
        : undefined;
    out.aspect =
      typeof rawAspect === 'string' && rawAspect.length > 0
        ? LOWERCASE_ASPECT_LOOKUP[rawAspect] || rawAspect.toLowerCase()
        : undefined;
    out.baseMipLevel =
      rawBaseMip !== undefined && rawBaseMip !== null && Number.isFinite(Number(rawBaseMip))
        ? Math.max(0, Math.floor(Number(rawBaseMip)))
        : 0;
    out.mipLevelCount =
      rawMipCnt !== undefined && rawMipCnt !== null && Number.isFinite(Number(rawMipCnt))
        ? Math.max(0, Math.floor(Number(rawMipCnt)))
        : undefined;
    out.baseArrayLayer =
      rawBaseLayer !== undefined &&
      rawBaseLayer !== null &&
      Number.isFinite(Number(rawBaseLayer))
        ? Math.max(0, Math.floor(Number(rawBaseLayer)))
        : 0;
    out.arrayLayerCount =
      rawLayerCnt !== undefined &&
      rawLayerCnt !== null &&
      Number.isFinite(Number(rawLayerCnt))
        ? Math.max(0, Math.floor(Number(rawLayerCnt)))
        : undefined;
    out.usage =
      rawUsage !== undefined && rawUsage !== null && Number.isFinite(Number(rawUsage))
        ? Number(rawUsage) >>> 0
        : undefined;
    out.extraViewParams = extraRes.extraViewParams;
    out.extraViewKey = extraRes.extraViewKey;
    return out;
  }

  function buildSlotSnapshot(entry) {
    let frozenExtra = null;
    if (entry.extraViewParams !== null) {
      const copy = {};
      const src = entry.extraViewParams;
      for (const k in src) {
        copy[k] = src[k];
      }
      frozenExtra = Object.freeze(copy);
    }
    return Object.freeze({
      slot: entry.slot,
      version: entry.version,
      kind: entry.kind,
      handle: entry.handle,
      resource: entry.resource,
      resourceVersion: entry.resourceVersion,
      offset: entry.offset,
      size: entry.size,
      format: entry.format,
      dimension: entry.dimension,
      aspect: entry.aspect,
      baseMipLevel: entry.baseMipLevel,
      mipLevelCount: entry.mipLevelCount,
      baseArrayLayer: entry.baseArrayLayer,
      arrayLayerCount: entry.arrayLayerCount,
      usage: entry.usage,
      viewParams: frozenExtra,
    });
  }

  function buildCustomSlotViewDescriptor(entry) {
    const viewDesc = {};
    if (entry.format !== undefined) viewDesc.format = entry.format;
    if (entry.dimension !== undefined) viewDesc.dimension = entry.dimension;
    if (entry.aspect !== undefined) viewDesc.aspect = entry.aspect;
    if (entry.baseMipLevel !== 0 || entry.mipLevelCount !== undefined) {
      viewDesc.baseMipLevel = entry.baseMipLevel;
    }
    if (entry.mipLevelCount !== undefined) {
      viewDesc.mipLevelCount = entry.mipLevelCount;
    }
    if (entry.baseArrayLayer !== 0 || entry.arrayLayerCount !== undefined) {
      viewDesc.baseArrayLayer = entry.baseArrayLayer;
    }
    if (entry.arrayLayerCount !== undefined) {
      viewDesc.arrayLayerCount = entry.arrayLayerCount;
    }
    if (entry.usage !== undefined) viewDesc.usage = entry.usage;
    return viewDesc;
  }

  function createBindGroupArgsScratch() {
    return {
      explicitKey: null,
      layout: null,
      entries: null,
      slots: null,
      label: undefined,
      factory: null,
      explicitResourceRefs: null,
    };
  }

  /**
   * Parse all 5 overloads of `ResourceTable.getOrCreateBindGroup(...)` into a
   * pre-allocated scratch object (zero allocations on steady-state fast probes).
   *
   * @param {object} out
   * @param {any} arg0
   * @param {any} arg1
   * @param {any} arg2
   * @param {any} arg3
   * @returns {object}
   */
  function parseGetOrCreateBindGroupArgsInto(out, arg0, arg1, arg2, arg3) {
    let explicitKey = null;
    let layout = null;
    let entries = null;
    let slots = null;
    let label;
    let factory = null;
    let explicitResourceRefs = null;

    if (typeof arg0 === 'string' || typeof arg0 === 'number') {
      explicitKey = String(arg0);
      if (typeof arg1 === 'function') {
        factory = arg1;
        explicitResourceRefs = Array.isArray(arg2)
          ? arg2
          : arg2 && Array.isArray(arg2.resources)
            ? arg2.resources
            : EMPTY_VIEW_FORMATS;
      } else if (arg1 && typeof arg1 === 'object' && Array.isArray(arg2)) {
        layout = arg1;
        entries = arg2;
        if (arg3 && typeof arg3 === 'object') {
          label = arg3.label;
          explicitResourceRefs = arg3.resources || null;
          if (typeof arg3.factory === 'function') factory = arg3.factory;
        }
      } else if (arg1 && typeof arg1 === 'object') {
        layout = arg1.layout || null;
        entries = arg1.entries || null;
        slots = arg1.slots || null;
        label = arg1.label;
        explicitResourceRefs = arg1.resources || null;
        factory =
          typeof arg1.factory === 'function'
            ? arg1.factory
            : typeof arg1.create === 'function'
              ? arg1.create
              : null;
      }
    } else if (arg0 && typeof arg0 === 'object') {
      if (Array.isArray(arg1)) {
        layout = arg0;
        entries = arg1;
        const opts = arg2 && typeof arg2 === 'object' ? arg2 : null;
        if (opts) {
          if (opts.key !== undefined && opts.key !== null) {
            explicitKey = String(opts.key);
          }
          label = opts.label;
          explicitResourceRefs = opts.resources || null;
          if (typeof opts.factory === 'function') factory = opts.factory;
        }
      } else {
        if (arg0.key !== undefined && arg0.key !== null) {
          explicitKey = String(arg0.key);
        }
        layout = arg0.layout || null;
        entries = arg0.entries || null;
        slots = arg0.slots || null;
        label = arg0.label;
        explicitResourceRefs = arg0.resources || null;
        factory =
          typeof arg0.factory === 'function'
            ? arg0.factory
            : typeof arg0.create === 'function'
              ? arg0.create
              : null;
      }
    } else {
      throw new TypeError('ResourceTable getOrCreateBindGroup requires a key, layout, or descriptor');
    }

    out.explicitKey = explicitKey;
    out.layout = layout;
    out.entries = entries;
    out.slots = slots;
    out.label = label;
    out.factory = factory;
    out.explicitResourceRefs = explicitResourceRefs;
    return out;
  }

  let exportsObj;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      CREATE_TEXTURE2_OPCODE,
      CREATE_TEXTURE2_PAYLOAD_BYTES,
      MAX_TEXTURE_VIEW_FORMATS,
      TEXTURE_COMPRESSION_BC_FEATURE,
      BC_FALLBACK_FORMAT,
      BC_FALLBACK_SRGB_FORMAT,
      BUFFER_ALIGNMENT_BYTES,
      UNIFORM_BUFFER_MIN_BYTES,
      DEFAULT_MAX_WRITE_CHUNK_BYTES,
      DEFAULT_FAST_SLOT_CAPACITY,
      MAX_SLOT_INDEX,
      DEFAULT_MAX_SLOTS,
      DEFAULT_MAX_OVERFLOW_SLOT_TOMBSTONES,
      MAX_PRIMITIVE_LAYOUT_IDS,
      DEFAULT_MAX_BIND_GROUPS,
      DEFAULT_FAST_BIND_GROUP_BUCKETS,
      FAST_BIND_GROUP_PROBE_WINDOW,
      MAX_FAST_BIND_GROUP_ENTRIES,
      MAX_GENERATION_TOMBSTONES,
      EMPTY_UINT8_ARRAY,
      FNV1A_32_OFFSET,
      FNV1A_32_PRIME,
      FNV1A_HI_OFFSET,
      SPLITMIX_C1,
      SPLITMIX_C2,
      TWO_POW_32,
      BG_KIND_BUFFER,
      BG_KIND_TEXTURE,
      BG_KIND_TEXTURE_VIEW,
      BG_KIND_SAMPLER,
      BG_KIND_SLOT,
      BG_KIND_EXT_BUFFER,
      BG_KIND_EXT_OBJECT,
      GPU_BUFFER_USAGE,
      GPU_TEXTURE_USAGE,
      V1_TEXTURE_FORMAT_NAMES,
      TEXTURE_FORMAT_NAMES,
      TEXTURE_DIMENSION_NAMES,
      VALID_VIEW_DIMENSIONS_BY_TEXTURE_DIMENSION,
      BC_TEXTURE_FORMATS,
      BC_FORMAT_SET,
      SLOT_KIND_MAP,
      KNOWN_SLOT_DESCRIPTOR_KEYS,
      KNOWN_SLOT_DESCRIPTOR_LOOKUP,
      KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP,
      EMPTY_EXTRA_VIEW_RESULT,
      EMPTY_VIEW_FORMATS,
      splitmix32,
      nextPowerOfTwo,
      computeBindGroupHashFast,
      isValidSlotIndex,
      isDirectGpuResource,
      normalizeSlotKind,
      normalizeGenerationBucket,
      normalizeGenerationBucketFast,
      sortStringKeysInPlace,
      canonicalizeExtraValue,
      extractExtraViewParams,
      extractExtraViewKeyOnly,
      encodeCanonicalOptionalString,
      encodeCanonicalOptionalUint,
      canonicalizeTextureViewDescriptorKey,
      canonicalizeSlotDescriptorKey,
      cloneViewDescWithDimension,
      isViewDimensionCompatible,
      isBcFormat,
      estimateTextureByteSize,
      deviceSupportsBc,
      resolveTextureFormat,
      resolveTextureDimension,
      computeMaxMipLevels,
      clampMipLevelCount,
      clampSampleCount,
      alignBcDimension,
      alignBufferSize,
      normalizeBufferUploadView,
      padBufferUploadData,
      createCreateTexture2DecodeScratch,
      decodeCreateTexture2Into,
      decodeCreateTexture2,
      extractTextureSize,
      sanitizeTextureDescriptor,
      normalizeBufferCreateArgs,
      normalizeExternalTextureMeta,
      resolveActualTextureDimension,
      sanitizeViewDescriptorForTextureInto,
      createSlotDescriptorScratch,
      parseSlotDescriptorInto,
      buildSlotSnapshot,
      buildCustomSlotViewDescriptor,
      createBindGroupArgsScratch,
      parseGetOrCreateBindGroupArgsInto,
    };
    exportsObj = Object.freeze(module.exports);
  } else {
    exportsObj = Object.freeze({
      CREATE_TEXTURE2_OPCODE,
      CREATE_TEXTURE2_PAYLOAD_BYTES,
      MAX_TEXTURE_VIEW_FORMATS,
      TEXTURE_COMPRESSION_BC_FEATURE,
      BC_FALLBACK_FORMAT,
      BC_FALLBACK_SRGB_FORMAT,
      BUFFER_ALIGNMENT_BYTES,
      UNIFORM_BUFFER_MIN_BYTES,
      DEFAULT_MAX_WRITE_CHUNK_BYTES,
      DEFAULT_FAST_SLOT_CAPACITY,
      MAX_SLOT_INDEX,
      DEFAULT_MAX_SLOTS,
      DEFAULT_MAX_OVERFLOW_SLOT_TOMBSTONES,
      MAX_PRIMITIVE_LAYOUT_IDS,
      DEFAULT_MAX_BIND_GROUPS,
      DEFAULT_FAST_BIND_GROUP_BUCKETS,
      FAST_BIND_GROUP_PROBE_WINDOW,
      MAX_FAST_BIND_GROUP_ENTRIES,
      MAX_GENERATION_TOMBSTONES,
      EMPTY_UINT8_ARRAY,
      FNV1A_32_OFFSET,
      FNV1A_32_PRIME,
      FNV1A_HI_OFFSET,
      SPLITMIX_C1,
      SPLITMIX_C2,
      TWO_POW_32,
      BG_KIND_BUFFER,
      BG_KIND_TEXTURE,
      BG_KIND_TEXTURE_VIEW,
      BG_KIND_SAMPLER,
      BG_KIND_SLOT,
      BG_KIND_EXT_BUFFER,
      BG_KIND_EXT_OBJECT,
      GPU_BUFFER_USAGE,
      GPU_TEXTURE_USAGE,
      V1_TEXTURE_FORMAT_NAMES,
      TEXTURE_FORMAT_NAMES,
      TEXTURE_DIMENSION_NAMES,
      VALID_VIEW_DIMENSIONS_BY_TEXTURE_DIMENSION,
      BC_TEXTURE_FORMATS,
      BC_FORMAT_SET,
      SLOT_KIND_MAP,
      KNOWN_SLOT_DESCRIPTOR_KEYS,
      KNOWN_SLOT_DESCRIPTOR_LOOKUP,
      KNOWN_TEXTURE_VIEW_DESCRIPTOR_LOOKUP,
      EMPTY_EXTRA_VIEW_RESULT,
      EMPTY_VIEW_FORMATS,
      splitmix32,
      nextPowerOfTwo,
      computeBindGroupHashFast,
      isValidSlotIndex,
      isDirectGpuResource,
      normalizeSlotKind,
      normalizeGenerationBucket,
      normalizeGenerationBucketFast,
      sortStringKeysInPlace,
      canonicalizeExtraValue,
      extractExtraViewParams,
      extractExtraViewKeyOnly,
      encodeCanonicalOptionalString,
      encodeCanonicalOptionalUint,
      canonicalizeTextureViewDescriptorKey,
      canonicalizeSlotDescriptorKey,
      cloneViewDescWithDimension,
      isViewDimensionCompatible,
      isBcFormat,
      estimateTextureByteSize,
      deviceSupportsBc,
      resolveTextureFormat,
      resolveTextureDimension,
      computeMaxMipLevels,
      clampMipLevelCount,
      clampSampleCount,
      alignBcDimension,
      alignBufferSize,
      normalizeBufferUploadView,
      padBufferUploadData,
      createCreateTexture2DecodeScratch,
      decodeCreateTexture2Into,
      decodeCreateTexture2,
      extractTextureSize,
      sanitizeTextureDescriptor,
      normalizeBufferCreateArgs,
      normalizeExternalTextureMeta,
      resolveActualTextureDimension,
      sanitizeViewDescriptorForTextureInto,
      createSlotDescriptorScratch,
      parseSlotDescriptorInto,
      buildSlotSnapshot,
      buildCustomSlotViewDescriptor,
      createBindGroupArgsScratch,
      parseGetOrCreateBindGroupArgsInto,
    });
  }

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6ResourceTableCodec = exportsObj;
  } else if (globalScope) {
    globalScope.PlayGta6ResourceTableCodec = exportsObj;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
