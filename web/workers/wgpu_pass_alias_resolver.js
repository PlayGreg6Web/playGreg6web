// Lossless pass-scope buffer & texture aliasing resolver for the browser WebGPU worker.
// Ports Native Dawn's storage/uniform/texture aliasing resolution from:
//   - runtime/gpu/native_exec/native_executor.cpp (resolve_buffer_aliases, alias_post_dispatch,
//     alias_texture_twin, ak.merge)
//   - runtime/gpu/native_exec/alias_scratch_model.h (1/4-step sub-bucket pool, 2x upsized reuse,
//     soft VRAM budget & LRU idle trim)
//   - runtime/gpu/native_exec/view_alias_model.h & usage_scope_model.h
//
// Solves all three WebGPU synchronization-scope validation errors without dropping quality:
//   1. Read-Only + Writable Buffer Aliasing (Storage(read-write)|Storage(read-only) and
//      Uniform|Storage(read-write) on the same GPUBuffer): copies read-only range(s) into a
//      pooled scratch GPUBuffer before the pass, sharing one copy across identical or
//      touching/overlapping aligned read-only bindings.
//   2. Writable + Writable Overlapping Storage Buffer Aliasing: binds conflicting writable
//      slot(s) to a pooled `cur` scratch buffer initialized alongside a `base` snapshot before
//      the pass, then dispatches a cached WGSL u32 diff-merge compute kernel after `pass.end()`
//      (`if (cur[i] != base[i]) { dst[i] = cur[i]; }`), preserving every write 100% bit-exact.
//   3. Texture Read + Write Aliasing (TextureBinding|StorageTexture on overlapping subresources):
//      copies sampled subresources into a pooled scratch GPUTexture before the pass and
//      substitutes a matching view for the sampled binding.
//
// Zero external dependencies; dual classic Web Worker (importScripts +
// globalThis.PlayGta6WgpuPassAliasResolver, idempotent double-load safe) and Node.js CommonJS
// (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuPassAliasResolver) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuPassAliasResolver;
    }
    return;
  }

  let _aliasSummaryMod = null;
  function getBgAliasSummaryMod() { return _aliasSummaryMod || (_aliasSummaryMod = (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuBindGroupAliasSummary) || (globalScope && globalScope.PlayGta6WgpuBindGroupAliasSummary) || (typeof require === 'function' ? (() => { try { return require('./wgpu_bindgroup_alias_summary.js'); } catch (_) { return null; } })() : null)); }
  // WebGPU GPUBufferUsage flags (spec §5.2).
  const GPU_BUFFER_USAGE_COPY_SRC = 0x0004;
  const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
  const GPU_BUFFER_USAGE_UNIFORM = 0x0040;
  const GPU_BUFFER_USAGE_STORAGE = 0x0080;
  const SCRATCH_BUFFER_USAGE =
    GPU_BUFFER_USAGE_COPY_SRC |
    GPU_BUFFER_USAGE_COPY_DST |
    GPU_BUFFER_USAGE_UNIFORM |
    GPU_BUFFER_USAGE_STORAGE;

  // WebGPU GPUTextureUsage flags (spec §6.3).
  const GPU_TEXTURE_USAGE_COPY_SRC = 0x01;
  const GPU_TEXTURE_USAGE_COPY_DST = 0x02;
  const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x04;
  const GPU_TEXTURE_USAGE_STORAGE_BINDING = 0x08;
  const SCRATCH_TEXTURE_USAGE = GPU_TEXTURE_USAGE_TEXTURE_BINDING | GPU_TEXTURE_USAGE_COPY_DST;
  const SCRATCH_STORAGE_TEXTURE_USAGE =
    GPU_TEXTURE_USAGE_STORAGE_BINDING |
    GPU_TEXTURE_USAGE_COPY_SRC |
    GPU_TEXTURE_USAGE_COPY_DST |
    GPU_TEXTURE_USAGE_TEXTURE_BINDING;

  // WebGPU GPUShaderStage.COMPUTE = 0x4.
  const GPU_SHADER_STAGE_COMPUTE = 0x4;

  // Scratch buffer size-class constants matching alias_scratch_model.h.
  const SCRATCH_MIN_BYTES = 256;
  const SCRATCH_ALIGNMENT = 256;
  const SCRATCH_SUB_BUCKET_BASE = 1024;
  const SCRATCH_UPSIZE_FACTOR = 2;
  // Largest 1/4-step size class safely representable in IEEE-754 integer space (7 * 2^49 = ~3.9 PiB).
  const SCRATCH_MAX_BYTES = 7 * 562949953421312;
  const SCRATCH_NUM_CLASSES = 171; // 4 linear [256..1024] + 41 bands * 4 + 3 top classes

  // Default pool budgets & lifecycle knobs.
  const DEFAULT_BUFFER_SOFT_BUDGET_BYTES = 256 * 1024 * 1024; // 256 MiB
  const DEFAULT_TEXTURE_SOFT_BUDGET_BYTES = 128 * 1024 * 1024; // 128 MiB
  const DEFAULT_IDLE_FRAMES = 16;
  const DEFAULT_PRESSURE_MIN_IDLE_FRAMES = 0;
  const DEFAULT_MAX_WORKGROUPS_PER_DIM = 65535;
  const DEFAULT_MIN_STORAGE_OFFSET_ALIGN = 256;
  const DEFAULT_MIN_UNIFORM_OFFSET_ALIGN = 256;
  const MERGE_WORKGROUP_SIZE = 64;
  const MAX_MERGE_BIND_GROUP_CACHE = 512;

  function resolveAliasSibling(globalKey, relPath) {
    if (globalScope && globalScope[globalKey]) return globalScope[globalKey];
    if (typeof importScripts === 'function') {
      try { importScripts(relPath); if (globalScope && globalScope[globalKey]) return globalScope[globalKey]; } catch (_) {}
    }
    if (typeof require === 'function') {
      try { return require(relPath); } catch (_) {}
    }
    return null;
  }
  const passAliasBgCacheMod = resolveAliasSibling('PlayGta6PassAliasBgCache', './pass_alias_bg_cache.js');
  const bgCreateCountersMod = resolveAliasSibling('PlayGta6BindGroupCreateCounters', './bind_group_create_counters.js');

  // Exact WGSL u32 diff-merge kernel matching native_executor.cpp's `ak.merge`.
  // 2D workgroup grid `(w.y * n.x + w.x) * 64 + l` keeps every dimension <= 65535.
  const MERGE_KERNEL_WGSL =
    'fn gi(w: vec3<u32>, n: vec3<u32>, l: u32) -> u32 { return (w.y * n.x + w.x) * 64u + l; }\n' +
    '@group(0) @binding(0) var<storage, read_write> dst: array<u32>;\n' +
    '@group(0) @binding(1) var<storage, read> cur: array<u32>;\n' +
    '@group(0) @binding(2) var<storage, read> base: array<u32>;\n' +
    '@compute @workgroup_size(64) fn main(\n' +
    '  @builtin(workgroup_id) w: vec3<u32>,\n' +
    '  @builtin(num_workgroups) n: vec3<u32>,\n' +
    '  @builtin(local_invocation_index) l: u32\n' +
    ') {\n' +
    '  let i = gi(w, n, l);\n' +
    '  if (i < arrayLength(&dst) && i < arrayLength(&cur) && i < arrayLength(&base)) {\n' +
    '    let c = cur[i];\n' +
    '    if (c != base[i]) { dst[i] = c; }\n' +
    '  }\n' +
    '}\n';

  const DEPTH_STENCIL_FORMATS = Object.freeze(
    new Set([
      'stencil8',
      'depth16unorm',
      'depth24plus',
      'depth24plus-stencil8',
      'depth32float',
      'depth32float-stencil8',
    ])
  );

  const PURE_DEPTH_FORMATS = Object.freeze(
    new Set(['depth16unorm', 'depth24plus', 'depth32float'])
  );

  const COPYABLE_DEPTH_FORMATS = Object.freeze(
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

  // Format -> bytes-per-pixel table for scratch texture VRAM budget accounting.
  const FORMAT_BPP = Object.freeze({
    r8unorm: 1,
    r8snorm: 1,
    r8uint: 1,
    r8sint: 1,
    stencil8: 1,
    r16unorm: 2,
    r16snorm: 2,
    r16uint: 2,
    r16sint: 2,
    r16float: 2,
    depth16unorm: 2,
    rg8unorm: 2,
    rg8snorm: 2,
    rg8uint: 2,
    rg8sint: 2,
    r32uint: 4,
    r32sint: 4,
    r32float: 4,
    depth24plus: 4,
    'depth24plus-stencil8': 4,
    depth32float: 4,
    'depth32float-stencil8': 8,
    rg16unorm: 4,
    rg16snorm: 4,
    rg16uint: 4,
    rg16sint: 4,
    rg16float: 4,
    rgba8unorm: 4,
    'rgba8unorm-srgb': 4,
    rgba8snorm: 4,
    rgba8uint: 4,
    rgba8sint: 4,
    bgra8unorm: 4,
    'bgra8unorm-srgb': 4,
    rgb9e5ufloat: 4,
    rgb10a2uint: 4,
    rgb10a2unorm: 4,
    rg11b10ufloat: 4,
    rg32uint: 8,
    rg32sint: 8,
    rg32float: 8,
    rgba16unorm: 8,
    rgba16snorm: 8,
    rgba16uint: 8,
    rgba16sint: 8,
    rgba16float: 8,
    rgba32uint: 16,
    rgba32sint: 16,
    rgba32float: 16,
  });

  // ---- Pure Helpers ----

  /**
   * Exact integer floor(log2(n)) for positive safe integers (n >= 1), avoiding 32-bit
   * bitwise truncation and Math.log2 rounding pitfalls near powers of 2.
   */
  function floorLog2SafeInt(n) {
    const hi = Math.floor(n / 4294967296);
    if (hi > 0) {
      return 32 + (31 - Math.clz32(hi >>> 0));
    }
    return 31 - Math.clz32(n >>> 0);
  }

  /**
   * Maps a requested byte size to its 256 B-aligned 1/4-step sub-bucket class
   * (1:1 port of `alias_scratch_classify` in `alias_scratch_model.h`):
   *   - 0..1024 -> 256, 512, 768, 1024 (index 0..3)
   *   - > 1024  -> 4 linear subdivisions per power of 2 (<= 25% internal waste;
   *                e.g. 64M, 80M, 96M, 112M, 128M, 160M, 192M, 224M, 256M)
   *   - overflow -> { index: 0, bytes: 0 }
   */
  function classifyScratchSize(size, out = null) {
    const res = out || { index: 0, bytes: 0 };
    if (typeof size !== 'number' || !Number.isFinite(size) || size < 0 || size > SCRATCH_MAX_BYTES) {
      res.index = 0;
      res.bytes = 0;
      return res;
    }
    const sz = Math.ceil(size);
    if (sz <= SCRATCH_SUB_BUCKET_BASE) {
      const clamped = sz <= 0 ? 1 : sz;
      const units = (clamped - 1) >>> 8; // 0..3
      res.index = units;
      res.bytes = (units + 1) * SCRATCH_ALIGNMENT;
      return res;
    }
    const bit = floorLog2SafeInt(sz - 1); // >= 10
    const base = bit < 31 ? 1 << bit : Math.pow(2, bit);
    const step = base / 4; // >= 256, exact power of 2
    const offset = sz - base; // 1..base
    const sub = Math.floor((offset - 1) / step); // 0..3
    res.index = 4 + (bit - 10) * 4 + sub;
    res.bytes = base + (sub + 1) * step;
    return res;
  }

  // #2419 read-only alias census: which runtime buffer class carries a read-only + writable conflict,
  // keyed by the host buffer's usage (guest resources get vertex/index/indirect usage, storage
  // relocation homes Storage|Uniform|CopyDst, 4 MiB when they are a shared chunk).
  const RO_ALIAS_KINDS = ['guest', 'homeChunk', 'homeDedicated', 'other'];
  const RO_ALIAS_RELATIONS = ['disjoint', 'overlap', 'exact'];
  function roAliasKind(usage, size) {
    if (typeof usage !== 'number') return 3;
    if ((usage & 0x0120) !== 0) return 0;
    if (usage === 0x00c8) return size === 4 * 1024 * 1024 ? 1 : 2;
    return 3;
  }

  function rangesOverlap(offA, sizeA, offB, sizeB) {
    if (sizeA <= 0 || sizeB <= 0) return false;
    return offA < offB + sizeB && offB < offA + sizeA;
  }

  function texRangesOverlap(a, b) {
    return (
      a.baseMip < b.baseMip + b.mipCount &&
      b.baseMip < a.baseMip + a.mipCount &&
      a.baseLayer < b.baseLayer + b.layerCount &&
      b.baseLayer < a.baseLayer + a.layerCount
    );
  }

  function computeMergeDispatchDims(wordCount, maxWorkgroupsPerDim = DEFAULT_MAX_WORKGROUPS_PER_DIM) {
    const words = Math.max(0, Math.floor(wordCount));
    if (words === 0) {
      return { gx: 0, gy: 0, gz: 1, groups: 0 };
    }
    const maxDim =
      typeof maxWorkgroupsPerDim === 'number' && Number.isFinite(maxWorkgroupsPerDim) && maxWorkgroupsPerDim >= 1
        ? Math.floor(maxWorkgroupsPerDim)
        : DEFAULT_MAX_WORKGROUPS_PER_DIM;
    const groups = Math.ceil(words / MERGE_WORKGROUP_SIZE);
    const gx = groups <= maxDim ? groups : maxDim;
    const gy = Math.max(1, Math.ceil(groups / gx));
    return { gx, gy, gz: 1, groups };
  }

  function normalizeFormat(fmt) {
    if (typeof fmt !== 'string' || fmt.length === 0) return '';
    return fmt.trim().toLowerCase();
  }

  function isDepthOrStencilFormat(format) {
    const f = normalizeFormat(format);
    if (!f) return false;
    return DEPTH_STENCIL_FORMATS.has(f);
  }

  function isCompressedFormat(format) {
    const f = normalizeFormat(format);
    if (!f) return false;
    return f.startsWith('bc') || f.startsWith('etc2') || f.startsWith('eac') || f.startsWith('astc');
  }

  function estimateTextureBytes(width, height, depthOrArrayLayers, mipLevelCount, format, dimension) {
    const bpp = FORMAT_BPP[normalizeFormat(format)] || 4;
    const w0 = Math.max(1, Math.floor(width || 1));
    const h0 = dimension === '1d' ? 1 : Math.max(1, Math.floor(height || 1));
    const d0 = dimension === '1d' ? 1 : Math.max(1, Math.floor(depthOrArrayLayers || 1));
    const mips = Math.max(1, Math.floor(mipLevelCount || 1));
    const is3d = dimension === '3d';
    let total = 0;
    for (let m = 0; m < mips; m += 1) {
      const mw = Math.max(1, w0 >>> m);
      const mh = dimension === '1d' ? 1 : Math.max(1, h0 >>> m);
      const md = is3d ? Math.max(1, d0 >>> m) : d0;
      total += mw * mh * md * bpp;
    }
    return total;
  }

  function positiveIntOr(a, b, c, fallback) {
    if (typeof a === 'number' && Number.isFinite(a) && a >= 1) return Math.floor(a);
    if (typeof b === 'number' && Number.isFinite(b) && b >= 1) return Math.floor(b);
    if (typeof c === 'number' && Number.isFinite(c) && c >= 1) return Math.floor(c);
    return fallback;
  }

  function nonNegativeIntOr(val, fallback) {
    if (typeof val === 'number' && Number.isFinite(val) && val >= 0) return Math.floor(val);
    return fallback;
  }

  function safeDestroyResource(res, retireFn, byteHint) {
    if (!res || typeof res !== 'object' || res.destroyed === true) return;
    if (typeof retireFn === 'function') {
      try {
        retireFn(res, byteHint || 0);
        return;
      } catch (_) {
        // Fall back to direct destroy below.
      }
    }
    if (typeof res.destroy === 'function') {
      try {
        res.destroy();
      } catch (_) {
        // Ignore teardown errors on lost/already-destroyed GPU objects.
      }
    }
  }

  function resolveDeviceLimit(device, name, fallback) {
    if (!device || !device.limits) return fallback;
    const val = device.limits[name];
    if (typeof val === 'number' && Number.isFinite(val) && val > 0) {
      return Math.floor(val);
    }
    return fallback;
  }

  // ---- Entry Classification Helpers (zero-alloc on hot scan path) ----

  function isEntryWritableBuffer(e) {
    if (typeof e.isWritableBuffer === 'boolean') return e.isWritableBuffer;
    const t = e.type;
    if (t === 'storage') return true;
    if (e.bufferType === 'storage' || e.access === 'read-write') return true;
    return false;
  }

  function isEntryReadOnlyBuffer(e) {
    if (typeof e.isReadOnlyBuffer === 'boolean') return e.isReadOnlyBuffer;
    const t = e.type;
    if (t === 'read-only-storage' || t === 'uniform') return true;
    if (e.bufferType === 'read-only-storage' || e.bufferType === 'uniform' || e.access === 'read-only') {
      return true;
    }
    return false;
  }

  function isEntryUniformBuffer(e) {
    return e.type === 'uniform' || e.bufferType === 'uniform' || e.isUniformBuffer === true;
  }

  function isEntryWritableTexture(e) {
    if (typeof e.isWritableTexture === 'boolean') return e.isWritableTexture;
    const t = e.type;
    if (t === 'storage-texture' || t === 'write-only' || t === 'read-write') return true;
    if (e.storageTextureAccess === 'write-only' || e.storageTextureAccess === 'read-write') return true;
    return false;
  }

  function isEntrySampledTexture(e) {
    if (typeof e.isSampledTexture === 'boolean') return e.isSampledTexture;
    const t = e.type;
    if (t === 'texture' || t === 'sampled-texture' || t === 'read-only-storage-texture') return true;
    if (e.storageTextureAccess === 'read-only') return true;
    return false;
  }

  function isEntryAliasDetached(e) {
    return e.entryUsedDummy === true || e.isDummy === true || e.isTwinView === true;
  }

  function normalizeAliasResourceId(id) {
    if (typeof id === 'number') {
      return Number.isFinite(id) && id > 0 ? id : null;
    }
    return id !== undefined && id !== null ? id : null;
  }

  function extractBufferObject(e) {
    if (e.buffer && typeof e.buffer === 'object') return e.buffer;
    const res = e.boundResource !== undefined ? e.boundResource : e.resource;
    if (res && typeof res === 'object' && res.buffer && typeof res.buffer === 'object') {
      return res.buffer;
    }
    return null;
  }

  function extractTextureObject(e) {
    if (e.texture && typeof e.texture === 'object') return e.texture;
    if (e.textureObj && typeof e.textureObj === 'object') return e.textureObj;
    const br = e.boundResource;
    if (br && typeof br === 'object') {
      if (br.texture && typeof br.texture === 'object') return br.texture;
      if (br._wgpuOwnerTexture && typeof br._wgpuOwnerTexture === 'object') return br._wgpuOwnerTexture;
    }
    const res = e.resource;
    if (res && typeof res === 'object') {
      if (res.texture && typeof res.texture === 'object') return res.texture;
      if (res._wgpuOwnerTexture && typeof res._wgpuOwnerTexture === 'object') return res._wgpuOwnerTexture;
    }
    return null;
  }

  function resolveBufferSize(buf, entry) {
    if (buf && typeof buf.size === 'number' && Number.isFinite(buf.size) && buf.size >= 0) {
      return Math.floor(buf.size);
    }
    if (buf && buf.desc && typeof buf.desc.size === 'number' && Number.isFinite(buf.desc.size) && buf.desc.size >= 0) {
      return Math.floor(buf.desc.size);
    }
    if (entry && typeof entry.bufferSize === 'number' && Number.isFinite(entry.bufferSize) && entry.bufferSize >= 0) {
      return Math.floor(entry.bufferSize);
    }
    return null;
  }

  function resolveBufferUsage(buf, entry) {
    if (buf && typeof buf.usage === 'number') return buf.usage;
    if (buf && buf.desc && typeof buf.desc.usage === 'number') return buf.desc.usage;
    if (entry && typeof entry.bufferUsage === 'number') return entry.bufferUsage;
    return null;
  }

  function isWritableRenderAttachment(att) {
    return Boolean(
      att && (att.isColor === true || att.writableDepth === true || att.writableStencil === true)
    );
  }

  function resolveRenderAttachmentRange(att) {
    return {
      baseMip: nonNegativeIntOr(att.baseMipLevel, 0),
      mipCount: positiveIntOr(att.mipLevelCount, null, null, 1),
      baseLayer: nonNegativeIntOr(att.baseArrayLayer, 0),
      layerCount: positiveIntOr(att.arrayLayerCount, null, null, 1),
    };
  }

  /**
   * Lightweight zero-allocation fast-check for render pass attachment vs bound texture conflicts.
   * Returns true iff any non-dummy texture binding in `groupDescriptors` references the same
   * texture (by object identity or positive `textureId`) with overlapping mip/layer range as a
   * writable render pass attachment (`isColor || writableDepth || writableStencil`).
   */
  function hasRenderAttachmentTextureConflict(groupDescriptors, renderPassAttachments) {
    if (
      !Array.isArray(groupDescriptors) ||
      groupDescriptors.length === 0 ||
      !Array.isArray(renderPassAttachments) ||
      renderPassAttachments.length === 0
    ) {
      return false;
    }

    const attLen = renderPassAttachments.length;
    const groupLen = groupDescriptors.length;

    let anyWritableAtt = false;
    for (let a = 0; a < attLen; a += 1) {
      const att = renderPassAttachments[a];
      if (!isWritableRenderAttachment(att)) continue;
      const attTex = att.texture && typeof att.texture === 'object' ? att.texture : null;
      const attTid = normalizeAliasResourceId(att.textureId);
      if (attTex !== null || attTid !== null) {
        anyWritableAtt = true;
        break;
      }
    }
    if (!anyWritableAtt) return false;

    for (let g = 0; g < groupLen; g += 1) {
      const gd = groupDescriptors[g];
      if (!gd) continue;
      const entries = Array.isArray(gd.entries) ? gd.entries : Array.isArray(gd.resources) ? gd.resources : null;
      if (!entries) continue;
      const summaryMod = getBgAliasSummaryMod();
      const summary = summaryMod ? summaryMod.getBindGroupAliasSummary(gd) : null;
      const texIdxs = summary ? summary.texEntryIndices : null;
      if (texIdxs && texIdxs.length === 0) continue;
      for (let i = 0, len = texIdxs ? texIdxs.length : entries.length; i < len; i += 1) {
        const e = entries[texIdxs ? texIdxs[i] : i];
        if (!e || isEntryAliasDetached(e)) continue;
        if (e.isWritableTexture === false && e.isSampledTexture === false) continue;
        const wTex = isEntryWritableTexture(e);
        const sTex = isEntrySampledTexture(e);
        const tex = extractTextureObject(e);
        const tid = normalizeAliasResourceId(e.textureId);
        if (!wTex && !sTex && tex === null && tid === null) continue;
        if (tex === null && tid === null) continue;

        for (let a = 0; a < attLen; a += 1) {
          const att = renderPassAttachments[a];
          if (!isWritableRenderAttachment(att)) continue;
          const attTex = att.texture && typeof att.texture === 'object' ? att.texture : null;
          const attTid = normalizeAliasResourceId(att.textureId);
          if (
            !(
              (attTex !== null && tex === attTex) ||
              (attTid !== null && tid === attTid)
            )
          ) {
            continue;
          }

          const boundRes = e.boundResource !== undefined ? e.boundResource : e.resource;
          const vd =
            e.viewDesc ||
            (boundRes && (boundRes.viewDesc || boundRes._wgpuViewDesc || boundRes.desc)) ||
            null;
          const texObj = tex || attTex;
          const texMeta = e.textureMeta || null;
          const descSize = texObj && texObj.desc && texObj.desc.size ? texObj.desc.size : null;

          const rawDim =
            (texMeta && typeof texMeta.dimension === 'string' && texMeta.dimension) ||
            (texObj && typeof texObj.dimension === 'string' && texObj.dimension) ||
            (texObj &&
              texObj.desc &&
              typeof texObj.desc.dimension === 'string' &&
              texObj.desc.dimension) ||
            '2d';
          const is3d = rawDim === '3d' || rawDim === '3D';
          const is1d = rawDim === '1d' || rawDim === '1D';

          const totalMips = positiveIntOr(
            texMeta && texMeta.mipLevelCount,
            texObj && texObj.mipLevelCount,
            texObj && texObj.desc && texObj.desc.mipLevelCount,
            0
          );
          const attBaseMip = nonNegativeIntOr(att.baseMipLevel, 0);
          const attMipCount = positiveIntOr(att.mipLevelCount, null, null, 1);

          const rawBaseMip = nonNegativeIntOr(
            vd ? vd.baseMipLevel : boundRes ? boundRes.baseMipLevel : 0,
            0
          );
          const effTotalMips =
            totalMips > 0 ? totalMips : Math.max(rawBaseMip + 1, attBaseMip + attMipCount);
          const eBaseMip = rawBaseMip < effTotalMips ? rawBaseMip : effTotalMips - 1;
          const rawMipCount = nonNegativeIntOr(
            vd ? vd.mipLevelCount : boundRes ? boundRes.mipLevelCount : 0,
            0
          );
          const availMips = effTotalMips - eBaseMip;
          const eMipCount = rawMipCount > 0 ? Math.min(rawMipCount, availMips) : availMips;

          if (!(eBaseMip < attBaseMip + attMipCount && attBaseMip < eBaseMip + eMipCount)) {
            continue;
          }

          const attBaseLayer = nonNegativeIntOr(att.baseArrayLayer, 0);
          const attLayerCount = positiveIntOr(att.arrayLayerCount, null, null, 1);
          let eBaseLayer = 0;
          let eLayerCount = 1;
          if (!is3d && !is1d) {
            const rawLayers = positiveIntOr(
              texMeta && texMeta.depthOrArrayLayers,
              texObj && texObj.depthOrArrayLayers,
              descSize && descSize.depthOrArrayLayers,
              0
            );
            const maxLayers =
              rawLayers > 0
                ? rawLayers
                : positiveIntOr(
                    att.depthOrArrayLayers,
                    null,
                    null,
                    Math.max(1, attBaseLayer + attLayerCount)
                  );
            const rawBaseLayer = nonNegativeIntOr(
              vd ? vd.baseArrayLayer : boundRes ? boundRes.baseArrayLayer : 0,
              0
            );
            eBaseLayer = rawBaseLayer < maxLayers ? rawBaseLayer : maxLayers - 1;
            const availLayers = maxLayers - eBaseLayer;
            const rawLayerCount = nonNegativeIntOr(
              vd ? vd.arrayLayerCount : boundRes ? boundRes.arrayLayerCount : 0,
              0
            );
            const rawViewDim =
              (vd &&
                typeof vd.dimension === 'string' &&
                VALID_VIEW_DIMENSIONS.has(vd.dimension) &&
                vd.dimension) ||
              (boundRes &&
                typeof boundRes.dimension === 'string' &&
                VALID_VIEW_DIMENSIONS.has(boundRes.dimension) &&
                boundRes.dimension) ||
              null;
            const viewDim = rawViewDim || (maxLayers > 1 ? '2d-array' : '2d');
            if (rawLayerCount > 0) {
              eLayerCount = Math.min(rawLayerCount, availLayers);
            } else if (viewDim === '2d-array' || viewDim === 'cube-array') {
              eLayerCount = availLayers;
            } else if (viewDim === 'cube') {
              eLayerCount = Math.min(6, availLayers);
            } else {
              eLayerCount = 1;
            }
          }

          if (eBaseLayer < attBaseLayer + attLayerCount && attBaseLayer < eBaseLayer + eLayerCount) {
            return true;
          }
        }
      }
    }
    return false;
  }

  function resolveTextureMeta(texObj, texMeta, viewDesc, resource, fallbackMeta = null) {
    const descSize = texObj && texObj.desc && texObj.desc.size ? texObj.desc.size : null;
    const rawW = positiveIntOr(
      texMeta && texMeta.width,
      texObj && texObj.width,
      descSize && descSize.width,
      0
    );
    const fallbackW = positiveIntOr(fallbackMeta && fallbackMeta.width, null, null, 0);
    const width = rawW > 0 ? rawW : fallbackW > 0 ? fallbackW : 1;
    const rawH = positiveIntOr(
      texMeta && texMeta.height,
      texObj && texObj.height,
      descSize && descSize.height,
      0
    );
    const fallbackH = positiveIntOr(fallbackMeta && fallbackMeta.height, null, null, 0);
    const height = rawH > 0 ? rawH : fallbackH > 0 ? fallbackH : 1;
    const hasKnownDims = (rawW > 0 || fallbackW > 0) && (rawH > 0 || fallbackH > 0);
    const rawDepth = positiveIntOr(
      texMeta && texMeta.depthOrArrayLayers,
      texObj && texObj.depthOrArrayLayers,
      descSize && descSize.depthOrArrayLayers,
      0
    );
    const depthOrArrayLayers =
      rawDepth > 0
        ? rawDepth
        : positiveIntOr(fallbackMeta && fallbackMeta.depthOrArrayLayers, null, null, 1);
    const rawMips = positiveIntOr(
      texMeta && texMeta.mipLevelCount,
      texObj && texObj.mipLevelCount,
      texObj && texObj.desc && texObj.desc.mipLevelCount,
      0
    );
    const mipLevelCount =
      rawMips > 0
        ? rawMips
        : fallbackMeta
          ? Math.max(
              1,
              nonNegativeIntOr(fallbackMeta.baseMipLevel, 0) +
                positiveIntOr(fallbackMeta.mipLevelCount, null, null, 1)
            )
          : 1;
    const rawSamples = positiveIntOr(
      texMeta && texMeta.sampleCount,
      texObj && texObj.sampleCount,
      texObj && texObj.desc && texObj.desc.sampleCount,
      0
    );
    const sampleCount =
      rawSamples > 0
        ? rawSamples
        : positiveIntOr(fallbackMeta && fallbackMeta.sampleCount, null, null, 1);
    const rawDim =
      (texMeta && typeof texMeta.dimension === 'string' && texMeta.dimension) ||
      (texObj && typeof texObj.dimension === 'string' && texObj.dimension) ||
      (texObj && texObj.desc && typeof texObj.desc.dimension === 'string' && texObj.desc.dimension) ||
      '2d';
    const dimension = rawDim === '3d' || rawDim === '3D' ? '3d' : rawDim === '1d' || rawDim === '1D' ? '1d' : '2d';
    const explicitFormat =
      (texMeta && typeof texMeta.format === 'string' && texMeta.format) ||
      (texObj && typeof texObj.format === 'string' && texObj.format) ||
      (texObj && texObj.desc && typeof texObj.desc.format === 'string' && texObj.desc.format) ||
      (fallbackMeta && typeof fallbackMeta.format === 'string' && fallbackMeta.format) ||
      (viewDesc && typeof viewDesc.format === 'string' && viewDesc.format) ||
      (resource && typeof resource.format === 'string' && resource.format) ||
      '';
    const format = explicitFormat || 'rgba8unorm';
    const hasKnownFormat = explicitFormat.length > 0;
    const usage =
      texMeta && typeof texMeta.usage === 'number'
        ? texMeta.usage
        : texObj && typeof texObj.usage === 'number'
          ? texObj.usage
          : texObj && texObj.desc && typeof texObj.desc.usage === 'number'
            ? texObj.desc.usage
            : null;

    // Resolve view subresource range (matching usage_scope_model.h::resolve_view_range).
    const vd =
      viewDesc ||
      (resource && (resource.viewDesc || resource._wgpuViewDesc || resource.desc)) ||
      null;
    const is3d = dimension === '3d';
    const is1d = dimension === '1d';
    const maxLayers = is3d || is1d ? 1 : depthOrArrayLayers;

    const rawViewDim =
      (vd && typeof vd.dimension === 'string' && VALID_VIEW_DIMENSIONS.has(vd.dimension) && vd.dimension) ||
      (resource && typeof resource.dimension === 'string' && VALID_VIEW_DIMENSIONS.has(resource.dimension) && resource.dimension) ||
      null;
    const viewDim = rawViewDim || (is3d ? '3d' : is1d ? '1d' : maxLayers > 1 ? '2d-array' : '2d');

    const rawBaseMip = nonNegativeIntOr(
      vd ? vd.baseMipLevel : resource ? resource.baseMipLevel : 0,
      0
    );
    const baseMip = rawBaseMip < mipLevelCount ? rawBaseMip : mipLevelCount - 1;
    const availMips = mipLevelCount - baseMip;
    const rawMipCount = nonNegativeIntOr(
      vd ? vd.mipLevelCount : resource ? resource.mipLevelCount : 0,
      0
    );
    const mipCount = rawMipCount > 0 ? Math.min(rawMipCount, availMips) : availMips;

    let baseLayer = 0;
    let layerCount = 1;
    if (!is3d && !is1d) {
      const rawBaseLayer = nonNegativeIntOr(
        vd ? vd.baseArrayLayer : resource ? resource.baseArrayLayer : 0,
        0
      );
      baseLayer = rawBaseLayer < maxLayers ? rawBaseLayer : maxLayers - 1;
      const availLayers = maxLayers - baseLayer;
      const rawLayerCount = nonNegativeIntOr(
        vd ? vd.arrayLayerCount : resource ? resource.arrayLayerCount : 0,
        0
      );
      if (rawLayerCount > 0) {
        layerCount = Math.min(rawLayerCount, availLayers);
      } else if (viewDim === '2d-array' || viewDim === 'cube-array') {
        layerCount = availLayers;
      } else if (viewDim === 'cube') {
        layerCount = Math.min(6, availLayers);
      } else {
        layerCount = 1;
      }
    }

    const viewFormat =
      (vd && typeof vd.format === 'string' && vd.format) ||
      (resource && typeof resource.format === 'string' && resource.format) ||
      format;
    const aspect =
      (vd && typeof vd.aspect === 'string' && vd.aspect) ||
      (resource && typeof resource.aspect === 'string' && resource.aspect) ||
      'all';

    return {
      width,
      height,
      depthOrArrayLayers,
      mipLevelCount,
      sampleCount,
      dimension,
      format,
      viewFormat,
      viewDim,
      aspect,
      usage,
      baseMip,
      mipCount,
      baseLayer,
      layerCount,
      hasKnownDims,
      hasKnownFormat,
    };
  }

  // ---- Bounded Buffer Scratch Pool (1:1 port of AliasScratchPool in alias_scratch_model.h) ----

  class AliasBufferScratchPool {
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      this.softBudgetBytes = nonNegativeIntOr(
        opts && (opts.bufferSoftBudgetBytes ?? opts.maxBufferPoolBytes),
        DEFAULT_BUFFER_SOFT_BUDGET_BYTES
      );
      this.idleFrames = positiveIntOr(opts && opts.idleFrames, null, null, DEFAULT_IDLE_FRAMES);
      this.pressureMinIdleFrames = nonNegativeIntOr(
        opts && opts.pressureMinIdleFrames,
        DEFAULT_PRESSURE_MIN_IDLE_FRAMES
      );
      this._buckets = new Array(SCRATCH_NUM_CLASSES);
      for (let i = 0; i < SCRATCH_NUM_CLASSES; i += 1) {
        this._buckets[i] = {
          entries: [],
          used: 0,
          classBytes: 0,
          populatedPos: -1,
          inBorrowedList: false,
        };
      }
      this._populatedBuckets = new Uint16Array(SCRATCH_NUM_CLASSES);
      this._populatedCount = 0;
      this._borrowedBuckets = new Uint16Array(SCRATCH_NUM_CLASSES);
      this._borrowedCount = 0;
      this._clsScratch = { index: 0, bytes: 0 };
      this._useSeq = 0;
      this._stats = {
        liveCount: 0,
        liveBytes: 0,
        peakBytes: 0,
        hits: 0,
        upsizedHits: 0,
        misses: 0,
        evictions: 0,
        evictedBytes: 0,
      };
    }

    beginPass() {
      for (let i = 0; i < this._borrowedCount; i += 1) {
        const b = this._buckets[this._borrowedBuckets[i]];
        b.used = 0;
        b.inBorrowedList = false;
      }
      this._borrowedCount = 0;
    }

    endPass() {
      this.beginPass();
    }

    _markBorrowed(bucketIdx, bucket) {
      if (!bucket.inBorrowedList) {
        bucket.inBorrowedList = true;
        this._borrowedBuckets[this._borrowedCount] = bucketIdx;
        this._borrowedCount += 1;
      }
    }

    _removePopulated(bucketIdx) {
      const b = this._buckets[bucketIdx];
      const pos = b.populatedPos;
      if (pos < 0) return;
      this._populatedCount -= 1;
      const lastIdx = this._populatedBuckets[this._populatedCount];
      if (pos < this._populatedCount) {
        this._populatedBuckets[pos] = lastIdx;
        this._buckets[lastIdx].populatedPos = pos;
      }
      b.populatedPos = -1;
    }

    _borrowLarger(clsIdx, clsBytes, requestedBytes, currentFrame) {
      const limit =
        clsBytes > SCRATCH_MAX_BYTES / SCRATCH_UPSIZE_FACTOR
          ? SCRATCH_MAX_BYTES
          : clsBytes * SCRATCH_UPSIZE_FACTOR;
      let best = SCRATCH_NUM_CLASSES;
      for (let p = 0; p < this._populatedCount; p += 1) {
        const idx = this._populatedBuckets[p];
        const b = this._buckets[idx];
        if (idx > clsIdx && idx < best && b.classBytes <= limit && b.used < b.entries.length) {
          const cand = b.entries[b.used];
          if (cand && cand.bytes >= requestedBytes && cand.buffer && cand.buffer.destroyed !== true) {
            best = idx;
          }
        }
      }
      if (best === SCRATCH_NUM_CLASSES) return null;
      const b = this._buckets[best];
      const entry = b.entries[b.used];
      b.used += 1;
      entry.lastUsedFrame = currentFrame;
      entry.lastUsedSeq = ++this._useSeq;
      this._markBorrowed(best, b);
      this._stats.hits += 1;
      this._stats.upsizedHits += 1;
      return entry.buffer;
    }

    acquire(requestedBytes, currentFrame, maxBufferSize, createFn) {
      if (requestedBytes > maxBufferSize) return null;
      const cls = classifyScratchSize(requestedBytes, this._clsScratch);
      if (cls.bytes === 0 || cls.index >= SCRATCH_NUM_CLASSES) return null;

      // Exact bucket hit (skip/prune any externally destroyed entries).
      const b = this._buckets[cls.index];
      for (let i = b.used; i < b.entries.length; ) {
        const entry = b.entries[i];
        if (!entry.buffer || entry.buffer.destroyed === true) {
          const last = b.entries.length - 1;
          if (i < last) b.entries[i] = b.entries[last];
          b.entries.pop();
          this._stats.liveCount -= 1;
          this._stats.liveBytes -= entry.bytes;
          if (b.entries.length === 0) {
            this._removePopulated(cls.index);
          }
          continue;
        }
        if (entry.bytes >= requestedBytes) {
          if (i !== b.used) {
            const tmp = b.entries[b.used];
            b.entries[b.used] = entry;
            b.entries[i] = tmp;
          }
          b.used += 1;
          entry.lastUsedFrame = currentFrame;
          entry.lastUsedSeq = ++this._useSeq;
          this._markBorrowed(cls.index, b);
          this._stats.hits += 1;
          return entry.buffer;
        }
        i += 1;
      }

      // 2x upsized reuse hit from an idle larger bucket.
      const upsized = this._borrowLarger(cls.index, cls.bytes, requestedBytes, currentFrame);
      if (upsized) {
        return upsized;
      }

      // Allocate a new scratch buffer, respecting device maxBufferSize.
      let allocBytes = cls.bytes;
      if (allocBytes > maxBufferSize) {
        allocBytes = Math.floor(maxBufferSize / 4) * 4;
        if (allocBytes < requestedBytes) return null;
      }
      const created = createFn(allocBytes);
      if (!created) return null;

      const wasEmpty = b.entries.length === 0;
      const newEntry = {
        buffer: created,
        bytes: allocBytes,
        lastUsedFrame: currentFrame,
        lastUsedSeq: ++this._useSeq,
      };
      b.entries.push(newEntry);
      if (b.used < b.entries.length - 1) {
        const lastIdx = b.entries.length - 1;
        b.entries[lastIdx] = b.entries[b.used];
        b.entries[b.used] = newEntry;
      }
      if (wasEmpty) {
        b.classBytes = allocBytes;
        b.populatedPos = this._populatedCount;
        this._populatedBuckets[this._populatedCount] = cls.index;
        this._populatedCount += 1;
      }
      b.used += 1;
      this._markBorrowed(cls.index, b);
      this._stats.misses += 1;
      this._stats.liveCount += 1;
      this._stats.liveBytes += allocBytes;
      if (this._stats.liveBytes > this._stats.peakBytes) {
        this._stats.peakBytes = this._stats.liveBytes;
      }
      return created;
    }

    _evictEntry(bucketIdx, entryIdx, onDestroy) {
      const b = this._buckets[bucketIdx];
      const entry = b.entries[entryIdx];
      const bytes = entry.bytes;
      const doomed = entry.buffer;
      const last = b.entries.length - 1;
      if (entryIdx < last) {
        b.entries[entryIdx] = b.entries[last];
      }
      b.entries.pop();
      this._stats.liveCount -= 1;
      this._stats.liveBytes -= bytes;
      this._stats.evictions += 1;
      this._stats.evictedBytes += bytes;
      if (b.entries.length === 0) {
        this._removePopulated(bucketIdx);
      }
      onDestroy(doomed, bytes);
    }

    trimIdle(currentFrame, onDestroy) {
      let evicted = 0;

      // Pass 1: age-based idle eviction (backwards iteration keeps swap-remove safe).
      for (let p = this._populatedCount; p > 0; p -= 1) {
        const bucketIdx = this._populatedBuckets[p - 1];
        const b = this._buckets[bucketIdx];
        for (let i = b.used; i < b.entries.length; ) {
          const last = b.entries[i].lastUsedFrame;
          const age = currentFrame >= last ? currentFrame - last : 0;
          if (age >= this.idleFrames) {
            this._evictEntry(bucketIdx, i, onDestroy);
            evicted += 1;
          } else {
            i += 1;
          }
        }
      }

      // Pass 2: soft-budget LRU pressure eviction (oldest frame -> lowest useSeq -> largest size).
      while (this._stats.liveBytes > this.softBudgetBytes) {
        let found = false;
        let bestBucket = 0;
        let bestEntry = 0;
        let bestFrame = 0;
        let bestSeq = 0;
        let bestBytes = 0;

        for (let p = 0; p < this._populatedCount; p += 1) {
          const bucketIdx = this._populatedBuckets[p];
          const b = this._buckets[bucketIdx];
          for (let i = b.used; i < b.entries.length; i += 1) {
            const e = b.entries[i];
            if (currentFrame < e.lastUsedFrame) continue;
            const age = currentFrame - e.lastUsedFrame;
            if (age < this.pressureMinIdleFrames) continue;
            const better =
              !found ||
              e.lastUsedFrame < bestFrame ||
              (e.lastUsedFrame === bestFrame && e.lastUsedSeq < bestSeq) ||
              (e.lastUsedFrame === bestFrame && e.lastUsedSeq === bestSeq && e.bytes > bestBytes);
            if (better) {
              found = true;
              bestBucket = bucketIdx;
              bestEntry = i;
              bestFrame = e.lastUsedFrame;
              bestSeq = e.lastUsedSeq;
              bestBytes = e.bytes;
            }
          }
        }
        if (!found) break;
        this._evictEntry(bestBucket, bestEntry, onDestroy);
        evicted += 1;
      }

      return evicted;
    }

    clear(onDestroy) {
      this.beginPass();
      for (let p = 0; p < this._populatedCount; p += 1) {
        const b = this._buckets[this._populatedBuckets[p]];
        b.used = 0;
        b.inBorrowedList = false;
        b.populatedPos = -1;
        while (b.entries.length > 0) {
          const entry = b.entries.pop();
          this._stats.liveCount -= 1;
          this._stats.liveBytes -= entry.bytes;
          onDestroy(entry.buffer, entry.bytes);
        }
      }
      this._populatedCount = 0;
      this._stats.liveCount = 0;
      this._stats.liveBytes = 0;
    }

    getStats() {
      return {
        liveCount: this._stats.liveCount,
        liveBytes: this._stats.liveBytes,
        peakBytes: this._stats.peakBytes,
        softBudgetBytes: this.softBudgetBytes,
        hits: this._stats.hits,
        upsizedHits: this._stats.upsizedHits,
        misses: this._stats.misses,
        evictions: this._stats.evictions,
        evictedBytes: this._stats.evictedBytes,
      };
    }
  }

  // ---- Bounded Texture Scratch Pool ----

  class AliasTextureScratchPool {
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      this.softBudgetBytes = nonNegativeIntOr(
        opts && (opts.textureSoftBudgetBytes ?? opts.maxTexturePoolBytes),
        DEFAULT_TEXTURE_SOFT_BUDGET_BYTES
      );
      this.idleFrames = positiveIntOr(opts && opts.idleFrames, null, null, DEFAULT_IDLE_FRAMES);
      this.pressureMinIdleFrames = nonNegativeIntOr(
        opts && opts.pressureMinIdleFrames,
        DEFAULT_PRESSURE_MIN_IDLE_FRAMES
      );
      this._pools = new Map(); // shapeKey -> { entries: [], used: 0 }
      this._useSeq = 0;
      this._stats = {
        liveCount: 0,
        liveBytes: 0,
        peakBytes: 0,
        hits: 0,
        misses: 0,
        evictions: 0,
        evictedBytes: 0,
      };
    }

    beginPass() {
      if (this._pools.size === 0) return;
      for (const bucket of this._pools.values()) {
        bucket.used = 0;
      }
    }

    endPass() {
      this.beginPass();
    }

    acquire(meta, currentFrame, createFn, usageKey = '') {
      const needsViewFmt =
        !isDepthOrStencilFormat(meta.format) &&
        meta.viewFormat &&
        meta.viewFormat !== meta.format
          ? meta.viewFormat
          : '';
      const key = `${meta.format}|${needsViewFmt}|${meta.dimension}|${meta.width}x${meta.height}x${meta.depthOrArrayLayers}|m${meta.mipLevelCount}${usageKey ? `|${usageKey}` : ''}`;
      let bucket = this._pools.get(key);
      if (!bucket) {
        bucket = { entries: [], used: 0 };
        this._pools.set(key, bucket);
      }
      while (bucket.used < bucket.entries.length) {
        const entry = bucket.entries[bucket.used];
        if (entry.texture && entry.texture.destroyed !== true) {
          bucket.used += 1;
          entry.lastUsedFrame = currentFrame;
          entry.lastUsedSeq = ++this._useSeq;
          this._stats.hits += 1;
          return entry.texture;
        }
        // Drop dead entry in-place.
        this._stats.liveCount -= 1;
        this._stats.liveBytes -= entry.bytes;
        bucket.entries.splice(bucket.used, 1);
      }

      const created = createFn(meta, needsViewFmt);
      if (!created) return null;

      const bytes = estimateTextureBytes(
        meta.width,
        meta.height,
        meta.depthOrArrayLayers,
        meta.mipLevelCount,
        meta.format,
        meta.dimension
      );
      bucket.entries.push({
        texture: created,
        bytes,
        lastUsedFrame: currentFrame,
        lastUsedSeq: ++this._useSeq,
      });
      bucket.used += 1;
      this._stats.misses += 1;
      this._stats.liveCount += 1;
      this._stats.liveBytes += bytes;
      if (this._stats.liveBytes > this._stats.peakBytes) {
        this._stats.peakBytes = this._stats.liveBytes;
      }
      return created;
    }

    trimIdle(currentFrame, onDestroy) {
      if (this._pools.size === 0) return 0;
      let evicted = 0;

      // Pass 1: age-based eviction.
      for (const [key, bucket] of this._pools.entries()) {
        for (let i = bucket.used; i < bucket.entries.length; ) {
          const e = bucket.entries[i];
          const age = currentFrame >= e.lastUsedFrame ? currentFrame - e.lastUsedFrame : 0;
          if (age >= this.idleFrames) {
            const doomed = e.texture;
            const bytes = e.bytes;
            const last = bucket.entries.length - 1;
            if (i < last) bucket.entries[i] = bucket.entries[last];
            bucket.entries.pop();
            this._stats.liveCount -= 1;
            this._stats.liveBytes -= bytes;
            this._stats.evictions += 1;
            this._stats.evictedBytes += bytes;
            evicted += 1;
            onDestroy(doomed, bytes);
          } else {
            i += 1;
          }
        }
        if (bucket.entries.length === 0) {
          this._pools.delete(key);
        }
      }

      // Pass 2: soft-budget LRU pressure eviction.
      while (this._stats.liveBytes > this.softBudgetBytes) {
        let found = false;
        let bestKey = '';
        let bestBucket = null;
        let bestIdx = 0;
        let bestFrame = 0;
        let bestSeq = 0;
        let bestBytes = 0;

        for (const [key, bucket] of this._pools.entries()) {
          for (let i = bucket.used; i < bucket.entries.length; i += 1) {
            const e = bucket.entries[i];
            if (currentFrame < e.lastUsedFrame) continue;
            const age = currentFrame - e.lastUsedFrame;
            if (age < this.pressureMinIdleFrames) continue;
            const better =
              !found ||
              e.lastUsedFrame < bestFrame ||
              (e.lastUsedFrame === bestFrame && e.lastUsedSeq < bestSeq) ||
              (e.lastUsedFrame === bestFrame && e.lastUsedSeq === bestSeq && e.bytes > bestBytes);
            if (better) {
              found = true;
              bestKey = key;
              bestBucket = bucket;
              bestIdx = i;
              bestFrame = e.lastUsedFrame;
              bestSeq = e.lastUsedSeq;
              bestBytes = e.bytes;
            }
          }
        }
        if (!found || !bestBucket) break;
        const entry = bestBucket.entries[bestIdx];
        const doomed = entry.texture;
        const bytes = entry.bytes;
        const last = bestBucket.entries.length - 1;
        if (bestIdx < last) bestBucket.entries[bestIdx] = bestBucket.entries[last];
        bestBucket.entries.pop();
        this._stats.liveCount -= 1;
        this._stats.liveBytes -= bytes;
        this._stats.evictions += 1;
        this._stats.evictedBytes += bytes;
        evicted += 1;
        if (bestBucket.entries.length === 0) {
          this._pools.delete(bestKey);
        }
        onDestroy(doomed, bytes);
      }

      return evicted;
    }

    clear(onDestroy) {
      for (const bucket of this._pools.values()) {
        bucket.used = 0;
        while (bucket.entries.length > 0) {
          const entry = bucket.entries.pop();
          this._stats.liveCount -= 1;
          this._stats.liveBytes -= entry.bytes;
          onDestroy(entry.texture, entry.bytes);
        }
      }
      this._pools.clear();
      this._stats.liveCount = 0;
      this._stats.liveBytes = 0;
    }

    getStats() {
      return {
        liveCount: this._stats.liveCount,
        liveBytes: this._stats.liveBytes,
        peakBytes: this._stats.peakBytes,
        softBudgetBytes: this.softBudgetBytes,
        hits: this._stats.hits,
        misses: this._stats.misses,
        evictions: this._stats.evictions,
        evictedBytes: this._stats.evictedBytes,
      };
    }
  }

  // ---- PassAliasResolver ----

  class PassAliasResolver {
    constructor(device, options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      this._device = device || null;
      this._destroyed = false;
      this._frameCount = 0;

      this._retireBuffer = opts && typeof opts.retireBuffer === 'function' ? opts.retireBuffer : null;
      this._retireTexture = opts && typeof opts.retireTexture === 'function' ? opts.retireTexture : null;
      this._maxMergeBgCache = positiveIntOr(
        opts && opts.maxMergeBindGroupCache,
        null,
        null,
        MAX_MERGE_BIND_GROUP_CACHE
      );

      this._bufferPool = new AliasBufferScratchPool(opts);
      this._texturePool = new AliasTextureScratchPool(opts);

      // Cached compute merge pipeline & bind groups.
      this._mergeShaderModule = null;
      this._mergeBgl = null;
      this._mergePipeline = null;
      this._mergeBgCache = new Map();
      this._remappedBgCache =
        passAliasBgCacheMod && typeof passAliasBgCacheMod.PassAliasBindGroupCache === 'function'
          ? new passAliasBgCacheMod.PassAliasBindGroupCache(opts && opts.maxRemappedBindGroupCache)
          : null;
      this._objIds = new WeakMap();
      this._nextObjId = 1;

      // Pre-allocated flat scan buffers for zero-alloc steady-state fast path (packed, no holes).
      this._scanBufs = new Array(64).fill(null);
      this._scanBufIds = new Array(64).fill(null);
      this._scanTexs = new Array(64).fill(null);
      this._scanTexIds = new Array(64).fill(null);

      this._destroyBufferBound = (buf, bytes) => {
        if (this._remappedBgCache) this._remappedBgCache.invalidateResource(buf);
        safeDestroyResource(buf, this._retireBuffer, bytes);
      };
      this._destroyTextureBound = (tex, bytes) => {
        if (this._remappedBgCache) this._remappedBgCache.invalidateResource(tex);
        safeDestroyResource(tex, this._retireTexture, bytes);
      };
      this._destroyBufferImmediate = (buf, bytes) => {
        safeDestroyResource(buf, null, bytes);
      };
      this._destroyTextureImmediate = (tex, bytes) => {
        safeDestroyResource(tex, null, bytes);
      };

      this._stats = {
        fastPathHits: 0,
        passesResolved: 0,
        roBufferAliases: 0,
        roBufferCopies: 0,
        roBufferSharedReuses: 0,
        roBufferCopyBytes: 0,
        rwBufferAliases: 0,
        rwBufferTwinBaseReuses: 0,
        rwBufferCopyBytes: 0,
        postPassMergeCalls: 0,
        postPassMergeDispatches: 0,
        postPassMergeChunks: 0,
        postPassMergeBytes: 0,
        texAliases: 0,
        rwTexAliases: 0,
        texCopies: 0,
        texSharedReuses: 0,
        remappedBindGroupsCreated: 0,
        unfixableBufRange: 0,
        unfixableBufCopySrc: 0,
        unfixableTexWriters: 0,
        unfixableTexMs: 0,
        unfixableTexDepth: 0,
        unfixableTexCompressed: 0,
        unfixableTexCopySrc: 0,
      };
      // [kind * 6 + uniform * 3 + relation] per read-only binding copied; then passes whose
      // read-only conflicts were all disjoint from every writer on their buffer.
      this._roCensus = new Float64Array(RO_ALIAS_KINDS.length * 6);
      this._roCensusAllDisjoint = 0;
      this._roCensusOther = new Map(); // bounded sample of 'other' conflicts by shape
    }

    setDevice(device) {
      if (device === this._device && !this._destroyed) return;
      this.onDeviceLost();
      this._device = device || null;
      this._destroyed = false;
    }

    _getObjId(obj) {
      let id = this._objIds.get(obj);
      if (id === undefined) {
        id = this._nextObjId++;
        this._objIds.set(obj, id);
      }
      return id;
    }

    _ensureMergePipeline() {
      if (this._mergePipeline && this._mergeBgl) {
        return true;
      }
      const device = this._device;
      if (
        !device ||
        typeof device.createShaderModule !== 'function' ||
        typeof device.createComputePipeline !== 'function'
      ) {
        return false;
      }
      try {
        if (!this._mergeShaderModule) {
          this._mergeShaderModule = device.createShaderModule({
            label: 'playgta6-pass-alias-merge',
            code: MERGE_KERNEL_WGSL,
          });
        }
        let bgl = null;
        let layout = 'auto';
        if (
          typeof device.createBindGroupLayout === 'function' &&
          typeof device.createPipelineLayout === 'function'
        ) {
          bgl = device.createBindGroupLayout({
            label: 'playgta6-pass-alias-merge-bgl',
            entries: [
              {
                binding: 0,
                visibility: GPU_SHADER_STAGE_COMPUTE,
                buffer: { type: 'storage' },
              },
              {
                binding: 1,
                visibility: GPU_SHADER_STAGE_COMPUTE,
                buffer: { type: 'read-only-storage' },
              },
              {
                binding: 2,
                visibility: GPU_SHADER_STAGE_COMPUTE,
                buffer: { type: 'read-only-storage' },
              },
            ],
          });
          layout = device.createPipelineLayout({
            label: 'playgta6-pass-alias-merge-pl',
            bindGroupLayouts: [bgl],
          });
        }
        const pipeline = device.createComputePipeline({
          label: 'playgta6-pass-alias-merge-pipeline',
          layout,
          compute: {
            module: this._mergeShaderModule,
            entryPoint: 'main',
          },
        });
        if (!pipeline) return false;
        if (!bgl && typeof pipeline.getBindGroupLayout === 'function') {
          bgl = pipeline.getBindGroupLayout(0);
        }
        if (!bgl) return false;
        this._mergePipeline = pipeline;
        this._mergeBgl = bgl;
        return true;
      } catch (_) {
        return false;
      }
    }

    _acquireScratchBuffer(requestedBytes) {
      const device = this._device;
      if (!device || typeof device.createBuffer !== 'function') return null;
      const maxBufferSize = resolveDeviceLimit(device, 'maxBufferSize', SCRATCH_MAX_BYTES);
      return this._bufferPool.acquire(requestedBytes, this._frameCount, maxBufferSize, (allocBytes) => {
        try {
          return device.createBuffer({
            label: 'playgta6-alias-scratch-buf',
            size: allocBytes,
            usage: SCRATCH_BUFFER_USAGE,
          });
        } catch (_) {
          return null;
        }
      });
    }

    _acquireScratchTexture(meta) {
      const device = this._device;
      if (!device || typeof device.createTexture !== 'function') return null;
      return this._texturePool.acquire(meta, this._frameCount, (m, needsViewFmt) => {
        try {
          const desc = {
            label: 'playgta6-alias-scratch-tex',
            dimension: m.dimension,
            size: {
              width: m.width,
              height: m.dimension === '1d' ? 1 : m.height,
              depthOrArrayLayers: m.dimension === '1d' ? 1 : m.depthOrArrayLayers,
            },
            mipLevelCount: m.mipLevelCount,
            sampleCount: 1,
            format: m.format,
            usage: SCRATCH_TEXTURE_USAGE,
          };
          if (needsViewFmt) {
            desc.viewFormats = [needsViewFmt];
          }
          return device.createTexture(desc);
        } catch (_) {
          return null;
        }
      });
    }

    _acquireScratchStorageTexture(meta) {
      const device = this._device;
      if (!device || typeof device.createTexture !== 'function') return null;
      return this._texturePool.acquire(
        meta,
        this._frameCount,
        (m, needsViewFmt) => {
          try {
            const desc = {
              label: 'playgta6-alias-scratch-rw-tex',
              dimension: m.dimension,
              size: {
                width: m.width,
                height: m.dimension === '1d' ? 1 : m.height,
                depthOrArrayLayers: m.dimension === '1d' ? 1 : m.depthOrArrayLayers,
              },
              mipLevelCount: 1,
              sampleCount: 1,
              format: m.format,
              usage: SCRATCH_STORAGE_TEXTURE_USAGE,
            };
            if (needsViewFmt) {
              desc.viewFormats = [needsViewFmt];
            }
            return device.createTexture(desc);
          } catch (_) {
            return null;
          }
        },
        'rw'
      );
    }

    /**
     * Inspects active bind group descriptors `activeGroupDescs` (array of length <= 4, each null
     * or `{ groupIndex, layout, entries: [...] }`) and optional `dynamicOffsetsByGroup`.
     *
     * Fast path: when no writable resource shares a GPUBuffer / GPUTexture with another binding,
     * returns `null` immediately with ZERO heap allocations!
     *
     * Slow path (aliasing detected): emits pre-pass `copyBufferToBuffer` / `copyTextureToTexture`
     * commands on `encoder`, rebuilds only affected bind groups, and returns:
     *   `{ remappedBindGroups, remappedDynamicOffsets, remappedGroupMask, postPassMerges }`
     * (or `null` if all detected duplicate usages turned out to be non-conflicting, e.g.,
     * disjoint writable buffer byte ranges or disjoint texture subresources).
     */
    resolvePassAliases(
      encoder,
      activeGroupDescs,
      dynamicOffsetsByGroup = null,
      renderPassAttachments = null
    ) {
      if (this._destroyed || !this._device || !encoder || !Array.isArray(activeGroupDescs)) {
        return null;
      }

      const groupLen = activeGroupDescs.length;
      if (groupLen === 0) {
        this._stats.fastPathHits += 1;
        return null;
      }

      const summaryMod = getBgAliasSummaryMod();
      if (summaryMod) {
        const sFlags = summaryMod.summarizeActiveGroupDescs(activeGroupDescs);
        if ((sFlags & 8) !== 0 && (sFlags & 3) === 0 && (!(Array.isArray(renderPassAttachments) && renderPassAttachments.length > 0) || (sFlags & 4) === 0 || !hasRenderAttachmentTextureConflict(activeGroupDescs, renderPassAttachments))) {
          this._stats.fastPathHits += 1;
          return null;
        }
      }
      // ---- Zero-alloc fast-path scan ----
      const scanBufs = this._scanBufs;
      const scanBufIds = this._scanBufIds;
      const scanTexs = this._scanTexs;
      const scanTexIds = this._scanTexIds;
      let bufCount = 0;
      let texCount = 0;
      let hasWritableBuf = false;
      let hasDuplicateBuf = false;
      let hasWritableTex = false;
      let hasDuplicateTex = false;
      let hasAttachmentTexConflict = false;

      for (let g = 0; g < groupLen; g += 1) {
        const gd = activeGroupDescs[g];
        if (!gd || !Array.isArray(gd.entries)) continue;
        const entries = gd.entries;
        for (let i = 0, len = entries.length; i < len; i += 1) {
          const e = entries[i];
          if (!e || isEntryAliasDetached(e)) continue;
          const explicitNonBuf = e.isWritableBuffer === false && e.isReadOnlyBuffer === false;
          const wBuf = !explicitNonBuf && isEntryWritableBuffer(e);
          const rBuf = !explicitNonBuf && isEntryReadOnlyBuffer(e);
          const buf = explicitNonBuf ? null : extractBufferObject(e);
          if (!explicitNonBuf && (wBuf || rBuf || buf !== null)) {
            const bid = normalizeAliasResourceId(e.bufferId);
            if (buf === null && bid === null) continue;
            if (wBuf) hasWritableBuf = true;
            if (!hasDuplicateBuf) {
              for (let k = 0; k < bufCount; k += 1) {
                if (
                  (buf !== null && scanBufs[k] === buf) ||
                  (bid !== null && scanBufIds[k] === bid)
                ) {
                  hasDuplicateBuf = true;
                  break;
                }
              }
            }
            scanBufs[bufCount] = buf;
            scanBufIds[bufCount] = bid;
            bufCount += 1;
            continue;
          }

          const explicitNonTex = e.isWritableTexture === false && e.isSampledTexture === false;
          if (explicitNonTex) continue;
          const wTex = isEntryWritableTexture(e);
          const sTex = isEntrySampledTexture(e);
          const tex = extractTextureObject(e);
          const tid = normalizeAliasResourceId(e.textureId);
          if (wTex || sTex || tex !== null || tid !== null) {
            if (tex === null && tid === null) continue;
            if (wTex) hasWritableTex = true;
            if (!hasDuplicateTex) {
              for (let k = 0; k < texCount; k += 1) {
                if (
                  (tex !== null && scanTexs[k] === tex) ||
                  (tid !== null && scanTexIds[k] === tid)
                ) {
                  hasDuplicateTex = true;
                  break;
                }
              }
            }
            scanTexs[texCount] = tex;
            scanTexIds[texCount] = tid;
            texCount += 1;
          }
        }
      }

      const attLen = Array.isArray(renderPassAttachments) ? renderPassAttachments.length : 0;
      if (attLen > 0 && texCount > 0) {
        for (let a = 0; a < attLen; a += 1) {
          const att = renderPassAttachments[a];
          if (!isWritableRenderAttachment(att)) continue;
          const attTex = att.texture && typeof att.texture === 'object' ? att.texture : null;
          const attTid = normalizeAliasResourceId(att.textureId);
          if (attTex === null && attTid === null) continue;
          for (let k = 0; k < texCount; k += 1) {
            if (
              (attTex !== null && scanTexs[k] === attTex) ||
              (attTid !== null && scanTexIds[k] === attTid)
            ) {
              hasAttachmentTexConflict = true;
              break;
            }
          }
          if (hasAttachmentTexConflict) break;
        }
      }

      // Clear references so GC can collect destroyed GPU objects between passes.
      for (let k = 0; k < bufCount; k += 1) {
        scanBufs[k] = null;
        scanBufIds[k] = null;
      }
      for (let k = 0; k < texCount; k += 1) {
        scanTexs[k] = null;
        scanTexIds[k] = null;
      }

      const checkBufs = hasWritableBuf && hasDuplicateBuf;
      const checkTexs = (hasWritableTex && hasDuplicateTex) || hasAttachmentTexConflict;
      if (!checkBufs && !checkTexs) {
        this._stats.fastPathHits += 1;
        return null;
      }

      // ---- Slow path: collect full binding descriptors & plan conflict resolution ----
      const bufBindings = [];
      const texBindings = [];

      for (let g = 0; g < groupLen; g += 1) {
        const gd = activeGroupDescs[g];
        if (!gd || !Array.isArray(gd.entries)) continue;
        const entries = gd.entries;
        const dynOffs =
          Array.isArray(dynamicOffsetsByGroup) && dynamicOffsetsByGroup[g]
            ? dynamicOffsetsByGroup[g]
            : null;

        // Track implicit sequential dynamic offset index if entries use `hasDynamicOffset: true`.
        let nextImplicitDyn = 0;

        for (let i = 0, len = entries.length; i < len; i += 1) {
          const e = entries[i];
          if (!e) continue;
          if (isEntryAliasDetached(e)) {
            if (
              e.hasDynamicOffset === true &&
              !(typeof e.dynamicOffsetIndex === 'number' && e.dynamicOffsetIndex >= 0) &&
              !(typeof e.dynRank === 'number' && e.dynRank >= 0)
            ) {
              nextImplicitDyn += 1;
            }
            continue;
          }

          const explicitNonBuf = e.isWritableBuffer === false && e.isReadOnlyBuffer === false;
          const wBuf = !explicitNonBuf && isEntryWritableBuffer(e);
          const rBuf = !explicitNonBuf && isEntryReadOnlyBuffer(e);
          const buf = explicitNonBuf ? null : extractBufferObject(e);
          if (!explicitNonBuf && (wBuf || rBuf || buf !== null)) {
            let dynIndex = -1;
            if (typeof e.dynamicOffsetIndex === 'number' && e.dynamicOffsetIndex >= 0) {
              dynIndex = Math.floor(e.dynamicOffsetIndex);
            } else if (typeof e.dynRank === 'number' && e.dynRank >= 0) {
              dynIndex = Math.floor(e.dynRank);
            } else if (e.hasDynamicOffset === true) {
              dynIndex = nextImplicitDyn++;
            }

            const bid = normalizeAliasResourceId(e.bufferId);
            if (!checkBufs || (buf === null && bid === null)) {
              continue;
            }
            const boundRes = e.boundResource !== undefined ? e.boundResource : e.resource;
            const baseOffset = nonNegativeIntOr(
              e.offset !== undefined ? e.offset : boundRes ? boundRes.offset : 0,
              0
            );
            const dynDelta =
              dynIndex >= 0 && dynOffs && dynIndex < dynOffs.length
                ? nonNegativeIntOr(dynOffs[dynIndex], 0)
                : 0;
            const effOffset = baseOffset + dynDelta;
            const totalBufSize = resolveBufferSize(buf, e);
            const rawSize = nonNegativeIntOr(
              e.size !== undefined ? e.size : boundRes ? boundRes.size : 0,
              0
            );
            let effSize;
            if (rawSize > 0) {
              effSize = totalBufSize !== null ? Math.min(rawSize, Math.max(0, totalBufSize - effOffset)) : rawSize;
            } else if (totalBufSize !== null) {
              effSize = Math.max(0, totalBufSize - effOffset);
            } else {
              effSize = 0;
            }

            bufBindings.push({
              group: g,
              entryIdx: i,
              binding: e.binding,
              entry: e,
              buffer: buf,
              bufferId: bid,
              totalBufSize,
              usage: resolveBufferUsage(buf, e),
              offset: effOffset,
              size: effSize,
              dynIndex,
              writable: wBuf,
              readOnly: !wBuf && (rBuf || !wBuf),
              isUniform: isEntryUniformBuffer(e),
            });
            continue;
          }

          if (!checkTexs) continue;
          const explicitNonTex = e.isWritableTexture === false && e.isSampledTexture === false;
          if (explicitNonTex) continue;
          const wTex = isEntryWritableTexture(e);
          const sTex = isEntrySampledTexture(e);
          const tex = extractTextureObject(e);
          const tid = normalizeAliasResourceId(e.textureId);
          if (!wTex && !sTex && tex === null && tid === null) continue;
          if (tex === null && tid === null) continue;

          const boundRes = e.boundResource !== undefined ? e.boundResource : e.resource;
          const meta = resolveTextureMeta(tex, e.textureMeta, e.viewDesc, boundRes);
          texBindings.push({
            group: g,
            entryIdx: i,
            binding: e.binding,
            entry: e,
            texture: tex,
            textureId: tid,
            meta,
            writable: wTex,
            sampled: !wTex && (sTex || !wTex),
          });
        }
      }

      const sameBuf = (a, b) =>
        (a.buffer !== null && a.buffer === b.buffer) ||
        (a.bufferId !== null && a.bufferId === b.bufferId);
      const sameTex = (a, b) =>
        (a.texture !== null && a.texture === b.texture) ||
        (a.textureId !== null && a.textureId === b.textureId);

      // ---- Plan buffer conflicts ----
      // Rule 1 (WebGPU Usage Scope): ANY read-only binding (uniform or read-only-storage) on
      // the SAME GPUBuffer as ANY writable binding conflicts (whole-buffer tracking!).
      // Rule 2 (Writable Storage Aliasing): two writable storage bindings on the SAME GPUBuffer
      // conflict iff their byte ranges [offset, offset + size) overlap.
      const roCopyIndices = [];
      const rwTwinIndices = [];

      if (bufBindings.length > 1) {
        const roMarked = new Uint8Array(bufBindings.length);
        for (let i = 0; i < bufBindings.length; i += 1) {
          const a = bufBindings[i];
          if (a.writable) continue;
          for (let j = 0; j < bufBindings.length; j += 1) {
            if (i === j) continue;
            const b = bufBindings[j];
            if (b.writable && sameBuf(a, b)) {
              if (!roMarked[i]) {
                roMarked[i] = 1;
                roCopyIndices.push(i);
              }
              break;
            }
          }
        }

          let allDisjoint = roCopyIndices.length > 0;
        for (let k = 0; k < roCopyIndices.length; k += 1) {
          const a = bufBindings[roCopyIndices[k]];
          let rel = 0;
          let wb = null;
          for (let j = 0; j < bufBindings.length && rel < 2; j += 1) {
            const w = bufBindings[j];
            if (!w.writable || !sameBuf(a, w)) continue;
            if (wb === null) wb = w;
            if (w.offset === a.offset && w.size === a.size) rel = 2;
            else if (rangesOverlap(a.offset, a.size, w.offset, w.size)) rel = 1;
          }
          if (rel !== 0) allDisjoint = false;
          const kind = roAliasKind(a.usage, a.totalBufSize);
          this._roCensus[kind * 6 + (a.isUniform ? 3 : 0) + rel] += 1;
          if (kind === 3 && wb !== null) {
            const label = a.buffer && typeof a.buffer.label === 'string' ? a.buffer.label : '';
            const shapeKey = `u${a.usage}:s${a.totalBufSize}:${label}:ro${a.group}.${a.binding}:rw${wb.group}.${wb.binding}:r${rel}:${a.entry.type || ''}`;
            const n = this._roCensusOther.get(shapeKey);
            if (n !== undefined) this._roCensusOther.set(shapeKey, n + 1);
            else if (this._roCensusOther.size < 24) this._roCensusOther.set(shapeKey, 1);
          }
        }
        if (allDisjoint) this._roCensusAllDisjoint += 1;

        // Keep first non-overlapping writable bindings directly on the buffer; twin any later
        // writable binding that overlaps an earlier direct writable binding.
        const directWriters = [];
        for (let i = 0; i < bufBindings.length; i += 1) {
          const b = bufBindings[i];
          if (!b.writable) continue;
          let overlapsDirect = false;
          for (let d = 0; d < directWriters.length; d += 1) {
            const w = bufBindings[directWriters[d]];
            if (sameBuf(w, b) && rangesOverlap(w.offset, w.size, b.offset, b.size)) {
              overlapsDirect = true;
              break;
            }
          }
          if (overlapsDirect) {
            rwTwinIndices.push(i);
          } else {
            directWriters.push(i);
          }
        }
      }

      // ---- Plan texture conflicts ----
      // WebGPU validates texture usage scopes per subresource (mip + layer).
      // 1) Read-only (sampled) + writable on overlapping subresource: copy sampled subresource to
      //    pooled scratch texture (`texCopyIndices`).
      // 2) Writable + writable storage-texture on overlapping subresource (within the same bind
      //    group or across groups): keep the first non-overlapping writable binding direct on the
      //    source texture and redirect subsequent overlapping writable bindings to distinct pooled
      //    writable storage scratch textures (`rwTexTwinIndices`).
      const texCopyIndices = [];
      const rwTexTwinIndices = [];
      const texMarked = texBindings.length > 0 ? new Uint8Array(texBindings.length) : null;
      const rwTexMarked = texBindings.length > 0 ? new Uint8Array(texBindings.length) : null;
      if (texBindings.length > 1) {
        const directTexWriters = [];
        for (let i = 0; i < texBindings.length; i += 1) {
          const a = texBindings[i];
          if (a.writable) {
            let overlapsDirect = false;
            for (let d = 0; d < directTexWriters.length; d += 1) {
              const w = texBindings[directTexWriters[d]];
              if (sameTex(w, a) && texRangesOverlap(w.meta, a.meta)) {
                if (!a.texture && w.texture) {
                  a.texture = w.texture;
                  if (!a.meta.hasKnownDims || !a.meta.hasKnownFormat) {
                    const boundRes =
                      a.entry.boundResource !== undefined ? a.entry.boundResource : a.entry.resource;
                    a.meta = resolveTextureMeta(a.texture, a.entry.textureMeta, a.entry.viewDesc, boundRes);
                  }
                }
                overlapsDirect = true;
                break;
              }
            }
            if (overlapsDirect) {
              if (!rwTexMarked[i]) {
                rwTexMarked[i] = 1;
                rwTexTwinIndices.push(i);
              }
            } else {
              directTexWriters.push(i);
            }
          }
          for (let j = i + 1; j < texBindings.length; j += 1) {
            const b = texBindings[j];
            if (!a.writable && !b.writable) continue;
            if (a.writable && b.writable) continue;
            if (!sameTex(a, b) || !texRangesOverlap(a.meta, b.meta)) continue;
            const roIdx = a.writable ? j : i;
            if (!texMarked[roIdx]) {
              texMarked[roIdx] = 1;
              texCopyIndices.push(roIdx);
            }
          }
        }
      }

      if (hasAttachmentTexConflict && texBindings.length > 0) {
        for (let a = 0; a < attLen; a += 1) {
          const att = renderPassAttachments[a];
          if (!isWritableRenderAttachment(att)) continue;
          const attTex = att.texture && typeof att.texture === 'object' ? att.texture : null;
          const attTid = normalizeAliasResourceId(att.textureId);
          if (attTex === null && attTid === null) continue;
          const attRange = resolveRenderAttachmentRange(att);
          for (let i = 0; i < texBindings.length; i += 1) {
            const tb = texBindings[i];
            const matches =
              (attTex !== null && tb.texture === attTex) ||
              (attTid !== null && tb.textureId === attTid);
            if (!matches) continue;
            if (!tb.texture && attTex) {
              tb.texture = attTex;
            }
            if (
              !tb.meta.hasKnownDims ||
              !tb.meta.hasKnownFormat ||
              (typeof att.sampleCount === 'number' && att.sampleCount > tb.meta.sampleCount)
            ) {
              const boundRes =
                tb.entry.boundResource !== undefined ? tb.entry.boundResource : tb.entry.resource;
              tb.meta = resolveTextureMeta(
                tb.texture,
                tb.entry.textureMeta,
                tb.entry.viewDesc,
                boundRes,
                att
              );
            }
            if (!texRangesOverlap(tb.meta, attRange)) continue;
            if (tb.writable) {
              if (!tb.attFallback) {
                tb.attFallback = att;
              }
              if (!rwTexMarked[i]) {
                rwTexMarked[i] = 1;
                rwTexTwinIndices.push(i);
              }
              continue;
            }
            if (att.writableDepth === true || att.writableStencil === true) {
              tb.aliasedByWritableDepthAttachment = true;
            }
            if (!tb.attFallback) {
              tb.attFallback = att;
            }
            if (!texMarked[i]) {
              texMarked[i] = 1;
              texCopyIndices.push(i);
            }
          }
        }
      }

      if (
        roCopyIndices.length === 0 &&
        rwTwinIndices.length === 0 &&
        texCopyIndices.length === 0 &&
        rwTexTwinIndices.length === 0
      ) {
        // E.g. non-overlapping writable buffer ranges or disjoint texture mips -> zero false positives!
        this._stats.fastPathHits += 1;
        return null;
      }

      // ---- Emit pre-pass copies & collect bind-group swaps ----
      this._bufferPool.beginPass();
      this._texturePool.beginPass();

      const maxBufferSize = resolveDeviceLimit(this._device, 'maxBufferSize', SCRATCH_MAX_BYTES);
      const maxStorageBindingSize = resolveDeviceLimit(
        this._device,
        'maxStorageBufferBindingSize',
        maxBufferSize
      );
      const maxUniformBindingSize = resolveDeviceLimit(
        this._device,
        'maxUniformBufferBindingSize',
        65536
      );
      const minStorageAlign = resolveDeviceLimit(
        this._device,
        'minStorageBufferOffsetAlignment',
        DEFAULT_MIN_STORAGE_OFFSET_ALIGN
      );
      const minUniformAlign = resolveDeviceLimit(
        this._device,
        'minUniformBufferOffsetAlignment',
        DEFAULT_MIN_UNIFORM_OFFSET_ALIGN
      );
      const sharedOffsetAlign = Math.max(minStorageAlign, minUniformAlign, 4);

      const swapsByGroup = new Array(Math.max(4, groupLen)).fill(null);
      const addSwap = (group, entryIdx, dynIndex, newResource) => {
        if (!swapsByGroup[group]) swapsByGroup[group] = [];
        swapsByGroup[group].push({ entryIdx, dynIndex, resource: newResource });
      };

      // Snapshots created for read-only copies, reusable as `base` for twin writers when aligned.
      const roSnapshots = [];
      const postPassMerges = [];

      // 1. Read-Only + Writable Buffer Aliasing (shared copies across identical/touching ranges).
      if (roCopyIndices.length > 0) {
        const copyable = [];
        for (let k = 0; k < roCopyIndices.length; k += 1) {
          const b = bufBindings[roCopyIndices[k]];
          if (!b.buffer || b.buffer.destroyed === true) {
            this._stats.unfixableBufRange += 1;
            continue;
          }
          if (b.usage !== null && b.usage !== 0 && (b.usage & GPU_BUFFER_USAGE_COPY_SRC) === 0) {
            this._stats.unfixableBufCopySrc += 1;
            continue;
          }
          const alignedOffset = b.offset - (b.offset % 4);
          const avail =
            b.totalBufSize !== null ? Math.max(0, b.totalBufSize - alignedOffset) : b.size;
          const availAligned = avail - (avail % 4);
          const bindingLimit = b.isUniform ? maxUniformBindingSize : maxStorageBindingSize;
          const maxCopyForSlot = Math.min(availAligned, maxBufferSize - (maxBufferSize % 4));
          const wantSize = b.size > 0 ? Math.min(b.size, bindingLimit) : Math.min(avail, bindingLimit);
          let copyBytes = Math.ceil(wantSize / 4) * 4;
          if (copyBytes > maxCopyForSlot) {
            copyBytes = maxCopyForSlot;
          }
          if (copyBytes <= 0) {
            this._stats.unfixableBufRange += 1;
            continue;
          }
          copyable.push({
            bindingRef: b,
            alignedOffset,
            copyBytes,
          });
        }

        // Group identical or touching/overlapping aligned read-only copies on the same buffer
        // (matching plan_shared_copies in view_alias_model.h).
        copyable.sort((a, b) => {
          const idA = this._getObjId(a.bindingRef.buffer);
          const idB = this._getObjId(b.bindingRef.buffer);
          if (idA !== idB) return idA - idB;
          if (a.alignedOffset !== b.alignedOffset) return a.alignedOffset - b.alignedOffset;
          return a.copyBytes - b.copyBytes;
        });

        const sharedRuns = [];
        for (let i = 0; i < copyable.length; i += 1) {
          const item = copyable[i];
          let hit = null;
          for (let s = 0; s < sharedRuns.length; s += 1) {
            const run = sharedRuns[s];
            if (run.buffer !== item.bindingRef.buffer) continue;
            if (
              item.alignedOffset >= run.offset &&
              item.alignedOffset <= run.offset + run.size
            ) {
              const relOff = item.alignedOffset - run.offset;
              const newEnd = Math.max(run.offset + run.size, item.alignedOffset + item.copyBytes);
              const newSize = newEnd - run.offset;
              if (relOff % sharedOffsetAlign === 0 && newSize <= maxBufferSize) {
                hit = run;
                break;
              }
            }
          }
          if (!hit) {
            hit = {
              buffer: item.bindingRef.buffer,
              offset: item.alignedOffset,
              size: item.copyBytes,
              members: [],
              relOffsets: [],
            };
            sharedRuns.push(hit);
          }
          hit.members.push(item);
          hit.relOffsets.push(item.alignedOffset - hit.offset);
          const spanEnd = item.alignedOffset + item.copyBytes - hit.offset;
          if (spanEnd > hit.size) hit.size = spanEnd;
        }

        // Acquire largest runs first so exact large-bucket hits are claimed before smaller
        // runs can 2x-upsize-borrow them, minimizing peak scratch VRAM.
        if (sharedRuns.length > 1) {
          sharedRuns.sort((a, b) => b.size - a.size);
        }

        for (let r = 0; r < sharedRuns.length; r += 1) {
          const run = sharedRuns[r];
          const scratchBuf = this._acquireScratchBuffer(run.size);
          if (!scratchBuf) {
            this._stats.unfixableBufRange += run.members.length;
            continue;
          }
          encoder.copyBufferToBuffer(run.buffer, run.offset, scratchBuf, 0, run.size);
          this._stats.roBufferCopies += 1;
          this._stats.roBufferCopyBytes += run.size;
          roSnapshots.push({
            buffer: run.buffer,
            offset: run.offset,
            size: run.size,
            scratch: scratchBuf,
          });
          for (let m = 0; m < run.members.length; m += 1) {
            const item = run.members[m];
            const b = item.bindingRef;
            addSwap(b.group, b.entryIdx, b.dynIndex, {
              buffer: scratchBuf,
              offset: run.relOffsets[m],
              size: item.copyBytes,
            });
            this._stats.roBufferAliases += 1;
            if (m > 0) {
              this._stats.roBufferSharedReuses += 1;
            }
          }
        }
      }

      // 2. Writable + Writable Overlapping Storage Buffer Aliasing (cur + base + post-pass merge).
      for (let k = 0; k < rwTwinIndices.length; k += 1) {
        const b = bufBindings[rwTwinIndices[k]];
        if (!b.buffer || b.buffer.destroyed === true) {
          this._stats.unfixableBufRange += 1;
          continue;
        }
        if (b.usage !== null && b.usage !== 0 && (b.usage & GPU_BUFFER_USAGE_COPY_SRC) === 0) {
          this._stats.unfixableBufCopySrc += 1;
          continue;
        }
        const alignedOffset = b.offset - (b.offset % 4);
        const avail =
          b.totalBufSize !== null ? Math.max(0, b.totalBufSize - alignedOffset) : b.size;
        const maxCopy = Math.min(avail, maxStorageBindingSize, maxBufferSize);
        const want = b.size > 0 ? Math.min(b.size, maxCopy) : maxCopy;
        const copyBytes = want - (want % 4); // exact u32 word multiple for merge kernel
        if (copyBytes < 4) {
          this._stats.unfixableBufRange += 1;
          continue;
        }

        const curBuf = this._acquireScratchBuffer(copyBytes);
        if (!curBuf) {
          this._stats.unfixableBufRange += 1;
          continue;
        }

        // Reuse an immutable pre-pass read-only snapshot as `base` if it covers this exact
        // aligned range, avoiding a duplicate scratch buffer allocation + copy!
        let baseBuf = null;
        let baseOffset = 0;
        for (let s = 0; s < roSnapshots.length; s += 1) {
          const snap = roSnapshots[s];
          if (
            snap.buffer === b.buffer &&
            alignedOffset >= snap.offset &&
            copyBytes <= snap.size &&
            alignedOffset - snap.offset <= snap.size - copyBytes &&
            (alignedOffset - snap.offset) % minStorageAlign === 0
          ) {
            baseBuf = snap.scratch;
            baseOffset = alignedOffset - snap.offset;
            break;
          }
        }

        if (baseBuf) {
          encoder.copyBufferToBuffer(b.buffer, alignedOffset, curBuf, 0, copyBytes);
          this._stats.rwBufferTwinBaseReuses += 1;
          this._stats.rwBufferCopyBytes += copyBytes;
        } else {
          baseBuf = this._acquireScratchBuffer(copyBytes);
          if (!baseBuf) {
            this._stats.unfixableBufRange += 1;
            continue;
          }
          encoder.copyBufferToBuffer(b.buffer, alignedOffset, curBuf, 0, copyBytes);
          encoder.copyBufferToBuffer(b.buffer, alignedOffset, baseBuf, 0, copyBytes);
          roSnapshots.push({
            buffer: b.buffer,
            offset: alignedOffset,
            size: copyBytes,
            scratch: baseBuf,
          });
          this._stats.rwBufferCopyBytes += copyBytes * 2;
        }

        addSwap(b.group, b.entryIdx, b.dynIndex, {
          buffer: curBuf,
          offset: 0,
          size: copyBytes,
        });
        postPassMerges.push({
          dst: b.buffer,
          dstOffset: alignedOffset,
          cur: curBuf,
          base: baseBuf,
          baseOffset,
          byteSize: copyBytes,
        });
        this._stats.rwBufferAliases += 1;
      }

      // 3. Texture Read + Write Aliasing (sampled copy to pooled scratch texture).
      if (texCopyIndices.length > 0) {
        const scratchBySrcTex = new Map();
        const copiedSubranges = new Set();

        for (let k = 0; k < texCopyIndices.length; k += 1) {
          const tb = texBindings[texCopyIndices[k]];
          const srcTex = tb.texture || (tb.attFallback && tb.attFallback.texture) || null;
          const m = tb.meta;
          if (!srcTex || srcTex.destroyed === true) continue;
          const effSampleCount = Math.max(
            m.sampleCount,
            positiveIntOr(tb.attFallback && tb.attFallback.sampleCount, null, null, 1)
          );
          if (effSampleCount > 1) {
            this._stats.unfixableTexMs += 1;
            continue;
          }
          const normFmt = normalizeFormat(m.format);
          const normViewFmt = normalizeFormat(m.viewFormat);
          const isCombinedDepthStencil =
            normFmt === 'depth24plus-stencil8' || normFmt === 'depth32float-stencil8';
          const isDepthOrStencil =
            isDepthOrStencilFormat(normFmt) ||
            isDepthOrStencilFormat(normViewFmt) ||
            m.aspect === 'depth-only' ||
            m.aspect === 'stencil-only';
          if (isDepthOrStencil) {
            const srcW = positiveIntOr(
              srcTex.width,
              srcTex.desc && srcTex.desc.size && srcTex.desc.size.width,
              null,
              0
            );
            const srcH = positiveIntOr(
              srcTex.height,
              srcTex.desc && srcTex.desc.size && srcTex.desc.size.height,
              null,
              0
            );
            const isWholeMipExtent =
              m.hasKnownDims &&
              (srcW === 0 || m.width === srcW) &&
              (srcH === 0 || m.height === srcH) &&
              !(
                tb.entry &&
                (tb.entry.partialMip === true ||
                  tb.entry.copyOriginX > 0 ||
                  tb.entry.copyOriginY > 0)
              );
            // WebGPU §19.2.3 allows whole-mip copyTextureToTexture (aspect:'all') for 1x 2D
            // depth/depth-stencil formats (including depth32float-stencil8), after which the
            // scratch texture can safely serve either depth-only or stencil-only sampled views.
            const canCopyDepth =
              tb.aliasedByWritableDepthAttachment === true &&
              effSampleCount === 1 &&
              m.dimension === '2d' &&
              COPYABLE_DEPTH_FORMATS.has(normFmt) &&
              isWholeMipExtent;
            if (!canCopyDepth) {
              this._stats.unfixableTexDepth += 1;
              continue;
            }
          }
          if (isCompressedFormat(m.format) || isCompressedFormat(m.viewFormat)) {
            this._stats.unfixableTexCompressed += 1;
            continue;
          }
          if (m.usage !== null && m.usage !== 0 && (m.usage & GPU_TEXTURE_USAGE_COPY_SRC) === 0) {
            this._stats.unfixableTexCopySrc += 1;
            continue;
          }

          let scratchTex = scratchBySrcTex.get(srcTex);
          if (!scratchTex) {
            scratchTex = this._acquireScratchTexture(m);
            if (!scratchTex) continue;
            scratchBySrcTex.set(srcTex, scratchTex);
          }

          const srcId = this._getObjId(srcTex);
          const is3d = m.dimension === '3d';
          const is1d = m.dimension === '1d';
          const endMip = Math.min(m.baseMip + m.mipCount, m.mipLevelCount);
          for (let mip = m.baseMip; mip < endMip; mip += 1) {
            const subKey = `${srcId}|${mip}|${is3d || is1d ? 0 : m.baseLayer}|${is3d || is1d ? 1 : m.layerCount}`;
            if (copiedSubranges.has(subKey)) {
              this._stats.texSharedReuses += 1;
              continue;
            }
            copiedSubranges.add(subKey);
            const originZ = is3d || is1d ? 0 : m.baseLayer;
            const copyExtent = {
              width: Math.max(1, m.width >>> mip),
              height: is1d ? 1 : Math.max(1, m.height >>> mip),
              depthOrArrayLayers: is1d
                ? 1
                : is3d
                  ? Math.max(1, m.depthOrArrayLayers >>> mip)
                  : m.layerCount,
            };
            encoder.copyTextureToTexture(
              { texture: srcTex, mipLevel: mip, origin: { x: 0, y: 0, z: originZ } },
              { texture: scratchTex, mipLevel: mip, origin: { x: 0, y: 0, z: originZ } },
              copyExtent
            );
            this._stats.texCopies += 1;
          }

          const wantsStencilSample =
            m.aspect === 'stencil-only' ||
            normViewFmt === 'stencil8' ||
            Boolean(tb.entry && tb.entry.sampleType === 'uint');
          const resolvedAspect =
            isCombinedDepthStencil && m.aspect === 'all'
              ? wantsStencilSample
                ? 'stencil-only'
                : 'depth-only'
              : m.aspect;
          const resolvedViewFormat =
            resolvedAspect === 'stencil-only' && isCombinedDepthStencil
              ? 'stencil8'
              : resolvedAspect === 'depth-only' && normFmt === 'depth24plus-stencil8'
                ? 'depth24plus'
                : resolvedAspect === 'depth-only' && normFmt === 'depth32float-stencil8'
                  ? 'depth32float'
                  : m.viewFormat;
          const viewDesc = {
            format: resolvedViewFormat,
            dimension: m.viewDim,
            aspect: resolvedAspect,
            baseMipLevel: m.baseMip,
            mipLevelCount: m.mipCount,
          };
          if (!is3d && !is1d) {
            viewDesc.baseArrayLayer = m.baseLayer;
            viewDesc.arrayLayerCount = m.layerCount;
          }
          let scratchView = null;
          try {
            scratchView = scratchTex.createView(viewDesc);
          } catch (_) {
            scratchView = null;
          }
          if (!scratchView) continue;

          addSwap(tb.group, tb.entryIdx, -1, scratchView);
          this._stats.texAliases += 1;
        }
      }

      // 4. Writable + Writable Storage Texture Subresource Aliasing (pooled storage scratch texture).
      if (rwTexTwinIndices.length > 0) {
        for (let k = 0; k < rwTexTwinIndices.length; k += 1) {
          const tb = texBindings[rwTexTwinIndices[k]];
          const srcTex = tb.texture || (tb.attFallback && tb.attFallback.texture) || null;
          const m = tb.meta;
          if (!srcTex || srcTex.destroyed === true) {
            this._stats.unfixableTexWriters += 1;
            continue;
          }
          const effSampleCount = Math.max(
            m.sampleCount,
            positiveIntOr(tb.attFallback && tb.attFallback.sampleCount, null, null, 1)
          );
          if (effSampleCount > 1) {
            this._stats.unfixableTexMs += 1;
            this._stats.unfixableTexWriters += 1;
            continue;
          }
          const storageFormat = m.viewFormat || m.format || 'rgba8unorm';
          const normFmt = normalizeFormat(m.format);
          const normStorageFmt = normalizeFormat(storageFormat);
          if (
            isDepthOrStencilFormat(normStorageFmt) ||
            m.aspect === 'depth-only' ||
            m.aspect === 'stencil-only'
          ) {
            this._stats.unfixableTexDepth += 1;
            this._stats.unfixableTexWriters += 1;
            continue;
          }
          if (isCompressedFormat(normStorageFmt) || isCompressedFormat(normFmt)) {
            this._stats.unfixableTexCompressed += 1;
            this._stats.unfixableTexWriters += 1;
            continue;
          }

          const is3d = m.dimension === '3d';
          const is1d = m.dimension === '1d';
          const mipWidth = Math.max(1, m.width >>> m.baseMip);
          const mipHeight = is1d ? 1 : Math.max(1, m.height >>> m.baseMip);
          const mipDepthOrLayers = is1d
            ? 1
            : is3d
              ? Math.max(1, m.depthOrArrayLayers >>> m.baseMip)
              : Math.max(1, m.layerCount);

          const scratchMeta = {
            width: mipWidth,
            height: mipHeight,
            depthOrArrayLayers: mipDepthOrLayers,
            mipLevelCount: 1,
            dimension: m.dimension,
            format: storageFormat,
            viewFormat: storageFormat,
          };
          const scratchTex = this._acquireScratchStorageTexture(scratchMeta);
          if (!scratchTex) {
            this._stats.unfixableTexWriters += 1;
            continue;
          }

          const srcHasCopySrc =
            m.usage === null || m.usage === 0 || (m.usage & GPU_TEXTURE_USAGE_COPY_SRC) !== 0;
          if (
            srcHasCopySrc &&
            normFmt === normStorageFmt &&
            typeof encoder.copyTextureToTexture === 'function'
          ) {
            const originZ = is3d || is1d ? 0 : m.baseLayer;
            const copyExtent = {
              width: mipWidth,
              height: mipHeight,
              depthOrArrayLayers: mipDepthOrLayers,
            };
            encoder.copyTextureToTexture(
              { texture: srcTex, mipLevel: m.baseMip, origin: { x: 0, y: 0, z: originZ } },
              { texture: scratchTex, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
              copyExtent
            );
            this._stats.texCopies += 1;
          }

          const scratchViewDim = is3d
            ? '3d'
            : is1d
              ? '1d'
              : m.viewDim === '2d-array'
                ? '2d-array'
                : '2d';
          const scratchViewDesc = {
            format: storageFormat,
            dimension: scratchViewDim,
            aspect: 'all',
            baseMipLevel: 0,
            mipLevelCount: 1,
          };
          if (!is3d && !is1d) {
            scratchViewDesc.baseArrayLayer = 0;
            scratchViewDesc.arrayLayerCount =
              scratchViewDim === '2d-array' ? mipDepthOrLayers : 1;
          }
          let scratchView = null;
          try {
            scratchView = scratchTex.createView(scratchViewDesc);
          } catch (_) {
            scratchView = null;
          }
          if (!scratchView) {
            this._stats.unfixableTexWriters += 1;
            continue;
          }

          addSwap(tb.group, tb.entryIdx, -1, scratchView);
          this._stats.rwTexAliases += 1;
          this._stats.texAliases += 1;
        }
      }

      // ---- Rebuild only bind groups that have at least one swapped slot ----
      const outLen = Math.max(4, groupLen);
      const remappedBindGroups = new Array(outLen).fill(null);
      const remappedDynamicOffsets = new Array(outLen).fill(null);
      let remappedGroupMask = 0;

      for (let g = 0; g < groupLen; g += 1) {
        const swaps = swapsByGroup[g];
        if (!swaps || swaps.length === 0) continue;
        const gd = activeGroupDescs[g];
        if (!gd || !gd.layout || !Array.isArray(gd.entries)) continue;

        const swapByIdx = new Map();
        let dynZeroed = false;
        let dynCopy = null;
        const srcDyn =
          Array.isArray(dynamicOffsetsByGroup) && dynamicOffsetsByGroup[g]
            ? dynamicOffsetsByGroup[g]
            : null;

        for (let s = 0; s < swaps.length; s += 1) {
          const sw = swaps[s];
          swapByIdx.set(sw.entryIdx, sw.resource);
          if (sw.dynIndex >= 0 && srcDyn && sw.dynIndex < srcDyn.length) {
            if (!dynCopy) dynCopy = Array.from(srcDyn);
            dynCopy[sw.dynIndex] = 0;
            dynZeroed = true;
          }
        }

        const newEntries = new Array(gd.entries.length);
        for (let i = 0; i < gd.entries.length; i += 1) {
          const orig = gd.entries[i];
          const replaced = swapByIdx.get(i);
          if (replaced !== undefined) {
            newEntries[i] = { binding: orig.binding, resource: replaced };
          } else if (orig.boundResource !== undefined) {
            newEntries[i] = { binding: orig.binding, resource: orig.boundResource };
          } else if (orig.resource !== undefined) {
            newEntries[i] = { binding: orig.binding, resource: orig.resource };
          } else if (orig.buffer) {
            const bufRes = { buffer: orig.buffer };
            if (orig.offset !== undefined) bufRes.offset = orig.offset;
            if (orig.size !== undefined) bufRes.size = orig.size;
            newEntries[i] = { binding: orig.binding, resource: bufRes };
          } else {
            newEntries[i] = { binding: orig.binding, resource: orig.resource };
          }
        }

        let remappedBg = this._remappedBgCache
          ? this._remappedBgCache.get(gd.layout, newEntries)
          : null;
        if (!remappedBg) {
          try {
            remappedBg = this._device.createBindGroup({
              label: `playgta6-pass-alias-bg-g${g}`,
              layout: gd.layout,
              entries: newEntries,
            });
            if (bgCreateCountersMod) bgCreateCountersMod.bump(this._device, bgCreateCountersMod.SITE.PASS_ALIAS_RESOLVE);
          } catch (_) {
            remappedBg = null;
          }
          if (remappedBg) {
            if (this._remappedBgCache) this._remappedBgCache.set(gd.layout, newEntries, remappedBg);
            this._stats.remappedBindGroupsCreated += 1;
          }
        }
        if (remappedBg) {
          remappedBindGroups[g] = remappedBg;
          if (dynZeroed) remappedDynamicOffsets[g] = dynCopy;
          remappedGroupMask |= 1 << g;
        }
      }

      if (remappedGroupMask === 0 && postPassMerges.length === 0) {
        return null;
      }

      this._stats.passesResolved += 1;
      return {
        remappedBindGroups,
        remappedDynamicOffsets,
        remappedGroupMask,
        postPassMerges,
      };
    }

    /**
     * Called immediately after `pass.end()` whenever `resolvePassAliases` returned non-empty
     * `postPassMerges`. Dispatches the cached u32 diff-merge compute kernel so every word
     * modified by any conflicting writable storage binding is folded back into `dst` 100%
     * bit-exact losslessly, chunking across both `maxStorageBufferBindingSize` and
     * `maxComputeWorkgroupsPerDimension` (65535).
     */
    runPostPassMerges(encoder, postPassMerges) {
      if (
        this._destroyed ||
        !this._device ||
        !encoder ||
        !Array.isArray(postPassMerges) ||
        postPassMerges.length === 0
      ) {
        return 0;
      }
      if (!this._ensureMergePipeline()) {
        return 0;
      }

      const maxWorkgroupsPerDim = resolveDeviceLimit(
        this._device,
        'maxComputeWorkgroupsPerDimension',
        DEFAULT_MAX_WORKGROUPS_PER_DIM
      );
      const maxStorageBindingSize = resolveDeviceLimit(
        this._device,
        'maxStorageBufferBindingSize',
        134217728
      );
      const minStorageAlign = resolveDeviceLimit(
        this._device,
        'minStorageBufferOffsetAlignment',
        DEFAULT_MIN_STORAGE_OFFSET_ALIGN
      );
      const alignedChunkMax = Math.max(
        4,
        Math.floor(maxStorageBindingSize / Math.max(minStorageAlign, 4)) *
          Math.max(minStorageAlign, 4)
      );

      let pass = null;
      let dispatches = 0;

      for (let i = 0; i < postPassMerges.length; i += 1) {
        const m = postPassMerges[i];
        if (
          !m ||
          !m.dst ||
          !m.cur ||
          !m.base ||
          m.dst.destroyed === true ||
          m.cur.destroyed === true ||
          m.base.destroyed === true
        ) {
          continue;
        }
        const totalBytes = Math.floor((m.byteSize || 0) / 4) * 4;
        if (totalBytes < 4) continue;
        const dstBaseOff = nonNegativeIntOr(m.dstOffset, 0);
        const baseBaseOff = nonNegativeIntOr(m.baseOffset, 0);

        const dstId = this._getObjId(m.dst);
        const curId = this._getObjId(m.cur);
        const baseId = this._getObjId(m.base);

        for (let chunkOff = 0; chunkOff < totalBytes; chunkOff += alignedChunkMax) {
          const remaining = totalBytes - chunkOff;
          const chunkBytes = remaining <= alignedChunkMax ? remaining : alignedChunkMax;
          const words = chunkBytes / 4;
          if (words <= 0) continue;

          const dstOff = dstBaseOff + chunkOff;
          const curOff = chunkOff;
          const baseOff = baseBaseOff + chunkOff;
          const cacheKey = `${dstId}:${dstOff}|${curId}:${curOff}|${baseId}:${baseOff}|${chunkBytes}`;
          let bg = this._mergeBgCache.get(cacheKey);
          if (!bg) {
            if (this._mergeBgCache.size >= this._maxMergeBgCache) {
              this._mergeBgCache.clear();
            }
            try {
              bg = this._device.createBindGroup({
                label: 'playgta6-pass-alias-merge-bg',
                layout: this._mergeBgl,
                entries: [
                  { binding: 0, resource: { buffer: m.dst, offset: dstOff, size: chunkBytes } },
                  { binding: 1, resource: { buffer: m.cur, offset: curOff, size: chunkBytes } },
                  { binding: 2, resource: { buffer: m.base, offset: baseOff, size: chunkBytes } },
                ],
              });
              if (bgCreateCountersMod) bgCreateCountersMod.bump(this._device, bgCreateCountersMod.SITE.PASS_ALIAS_MERGE);
            } catch (_) {
              bg = null;
            }
            if (!bg) continue;
            this._mergeBgCache.set(cacheKey, bg);
          }

          if (!pass) {
            pass = encoder.beginComputePass({ label: 'playgta6-pass-alias-merge' });
            pass.setPipeline(this._mergePipeline);
          }
          const dims = computeMergeDispatchDims(words, maxWorkgroupsPerDim);
          pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(dims.gx, dims.gy, dims.gz);
          dispatches += 1;
          this._stats.postPassMergeDispatches += 1;
          this._stats.postPassMergeChunks += 1;
          this._stats.postPassMergeBytes += chunkBytes;
        }
      }

      if (pass) {
        pass.end();
        this._stats.postPassMergeCalls += 1;
      }
      this._bufferPool.endPass();
      return dispatches;
    }

    /**
     * Marks all scratch buffers & textures idle and trims excess beyond the configured
     * soft VRAM budgets (LRU order) as well as entries idle for >= `idleFrames`.
     */
    endFrame() {
      if (this._destroyed) return;
      this._bufferPool.endPass();
      this._texturePool.endPass();
      this._frameCount += 1;
      const bufEvicted = this._bufferPool.trimIdle(this._frameCount, this._destroyBufferBound);
      if (bufEvicted > 0) {
        // Invalidate cached merge bind groups so none reference destroyed scratch buffers.
        this._mergeBgCache.clear();
      }
      this._texturePool.trimIdle(this._frameCount, this._destroyTextureBound);
    }

    onDeviceLost() {
      this._bufferPool.clear(this._destroyBufferImmediate);
      this._texturePool.clear(this._destroyTextureImmediate);
      this._mergeBgCache.clear();
      if (this._remappedBgCache) this._remappedBgCache.clear();
      this._mergePipeline = null;
      this._mergeBgl = null;
      this._mergeShaderModule = null;
      this._objIds = new WeakMap();
      this._nextObjId = 1;
    }

    destroy() {
      if (this._destroyed) return;
      this.onDeviceLost();
      this._destroyed = true;
      this._device = null;
    }

    /** Read-only alias census: {kind: {storage|uniform: {disjoint, overlap, exact}}, allDisjointPasses}. */
    getRoCensus() {
      const out = { allDisjointPasses: this._roCensusAllDisjoint, otherShapes: {} };
      for (const [k, n] of this._roCensusOther) out.otherShapes[k] = n;
      for (let k = 0; k < RO_ALIAS_KINDS.length; k += 1) {
        const kind = {};
        for (let u = 0; u < 2; u += 1) {
          const rel = {};
          for (let r = 0; r < 3; r += 1) rel[RO_ALIAS_RELATIONS[r]] = this._roCensus[k * 6 + u * 3 + r];
          kind[u ? 'uniform' : 'storage'] = rel;
        }
        out[RO_ALIAS_KINDS[k]] = kind;
      }
      return out;
    }

    getStats() {
      return {
        fastPathHits: this._stats.fastPathHits,
        passesResolved: this._stats.passesResolved,
        roBufferAliases: this._stats.roBufferAliases,
        roBufferCopies: this._stats.roBufferCopies,
        roBufferSharedReuses: this._stats.roBufferSharedReuses,
        roBufferCopyBytes: this._stats.roBufferCopyBytes,
        rwBufferAliases: this._stats.rwBufferAliases,
        rwBufferTwinBaseReuses: this._stats.rwBufferTwinBaseReuses,
        rwBufferCopyBytes: this._stats.rwBufferCopyBytes,
        postPassMergeCalls: this._stats.postPassMergeCalls,
        postPassMergeDispatches: this._stats.postPassMergeDispatches,
        postPassMergeChunks: this._stats.postPassMergeChunks,
        postPassMergeBytes: this._stats.postPassMergeBytes,
        texAliases: this._stats.texAliases,
        rwTexAliases: this._stats.rwTexAliases,
        texCopies: this._stats.texCopies,
        texSharedReuses: this._stats.texSharedReuses,
        remappedBindGroupsCreated: this._stats.remappedBindGroupsCreated,
        unfixableBufRange: this._stats.unfixableBufRange,
        unfixableBufCopySrc: this._stats.unfixableBufCopySrc,
        unfixableTexWriters: this._stats.unfixableTexWriters,
        unfixableTexMs: this._stats.unfixableTexMs,
        unfixableTexDepth: this._stats.unfixableTexDepth,
        unfixableTexCompressed: this._stats.unfixableTexCompressed,
        unfixableTexCopySrc: this._stats.unfixableTexCopySrc,
        roCensus: this.getRoCensus(),
        frameCount: this._frameCount,
        bufferPool: this._bufferPool.getStats(),
        texturePool: this._texturePool.getStats(),
      };
    }
  }

  const exportedApi = Object.freeze({
    PassAliasResolver,
    AliasBufferScratchPool,
    AliasTextureScratchPool,
    hasRenderAttachmentTextureConflict,
    classifyScratchSize,
    computeMergeDispatchDims,
    rangesOverlap,
    texRangesOverlap,
    estimateTextureBytes,
    isDepthOrStencilFormat,
    isCompressedFormat,
    MERGE_KERNEL_WGSL,
    SCRATCH_BUFFER_USAGE,
    SCRATCH_TEXTURE_USAGE,
    SCRATCH_STORAGE_TEXTURE_USAGE,
    DEFAULT_BUFFER_SOFT_BUDGET_BYTES,
    DEFAULT_TEXTURE_SOFT_BUDGET_BYTES,
    DEFAULT_IDLE_FRAMES,
    DEFAULT_MAX_WORKGROUPS_PER_DIM,
    MERGE_WORKGROUP_SIZE,
    SCRATCH_UPSIZE_FACTOR,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuPassAliasResolver = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
