// Post-fence descriptor-matched texture reuse pool for lossless Dawn GPU-process
// PooledResourceMemoryAllocator churn & commit reduction (#2419).
// Enforces: (1) 1:1 WebGPU descriptor key, (2) conservative clearable single-sample 2D/3D COPY_DST
// eligibility, (3) post-submit fence staging (zero intra-frame aliasing), (4) mandatory WebGPU §12.1
// zero-init via TextureClearTracker.scheduleClear on every hit, (5) cache purge + bounded LRU/idle/pressure.
// Dual Classic Web Worker (importScripts + globalThis.PlayGta6TextureReusePool) & Node CommonJS compatible.
(function (globalScope) {
  'use strict';
  if (globalScope && globalScope.PlayGta6TextureReusePool) {
    if (typeof module !== 'undefined' && module.exports) module.exports = globalScope.PlayGta6TextureReusePool;
    return;
  }

  const DEFAULT_MAX_POOL_BYTES = 64 * 1024 * 1024, DEFAULT_MAX_ENTRIES = 128;
  const DEFAULT_MAX_SINGLE_TEXTURE_BYTES = 16 * 1024 * 1024, DEFAULT_MAX_IDLE_FRAMES = 16;
  const LOW_RAM_MAX_POOL_BYTES = 16 * 1024 * 1024, LOW_RAM_MAX_ENTRIES = 48, LOW_RAM_MAX_IDLE_FRAMES = 8;
  const MAX_RECYCLED_ENTRY_SHELLS = 64;
  const TEXTURE_USAGE = Object.freeze({ COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 });
  const DEPTH_STENCIL_FORMATS = new Set(['stencil8', 'depth16unorm', 'depth24plus', 'depth24plus-stencil8', 'depth32float', 'depth32float-stencil8']);
  const COLOR_FORMAT_BPP = Object.freeze({
    r8unorm: 1, r8snorm: 1, r8uint: 1, r8sint: 1, r16unorm: 2, r16snorm: 2, r16uint: 2, r16sint: 2, r16float: 2,
    rg8unorm: 2, rg8snorm: 2, rg8uint: 2, rg8sint: 2, r32uint: 4, r32sint: 4, r32float: 4, rg16unorm: 4, rg16snorm: 4,
    rg16uint: 4, rg16sint: 4, rg16float: 4, rgba8unorm: 4, 'rgba8unorm-srgb': 4, rgba8snorm: 4, rgba8uint: 4, rgba8sint: 4,
    bgra8unorm: 4, 'bgra8unorm-srgb': 4, rgb9e5ufloat: 4, rgb10a2uint: 4, rgb10a2unorm: 4, rg11b10ufloat: 4,
    rg32uint: 8, rg32sint: 8, rg32float: 8, rgba16unorm: 8, rgba16snorm: 8, rgba16uint: 8, rgba16sint: 8, rgba16float: 8,
    rgba32uint: 16, rgba32sint: 16, rgba32float: 16,
  });
  const BC_FORMAT_BLOCK_BYTES = Object.freeze({
    'bc1-rgba-unorm': 8, 'bc1-rgba-unorm-srgb': 8, 'bc2-rgba-unorm': 16, 'bc2-rgba-unorm-srgb': 16,
    'bc3-rgba-unorm': 16, 'bc3-rgba-unorm-srgb': 16, 'bc4-r-unorm': 8, 'bc4-r-snorm': 8,
    'bc5-rg-unorm': 16, 'bc5-rg-snorm': 16, 'bc6h-rgb-ufloat': 16, 'bc6h-rgb-float': 16,
    'bc7-rgba-unorm': 16, 'bc7-rgba-unorm-srgb': 16,
  });
  const BLOCK_INFO_CACHE = Object.create(null);
  for (const fmt of Object.keys(COLOR_FORMAT_BPP)) BLOCK_INFO_CACHE[fmt] = Object.freeze({ blockW: 1, blockH: 1, blockBytes: COLOR_FORMAT_BPP[fmt], isCompressed: false });
  for (const fmt of Object.keys(BC_FORMAT_BLOCK_BYTES)) BLOCK_INFO_CACHE[fmt] = Object.freeze({ blockW: 4, blockH: 4, blockBytes: BC_FORMAT_BLOCK_BYTES[fmt], isCompressed: true });

  const nonNegInt = (v, fb = 0) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.floor(v) : fb);
  const posInt = (v, fb = 1) => (typeof v === 'number' && Number.isFinite(v) && v >= 1 ? Math.floor(v) : fb);
  const normalizeDimension = (dim) => (dim === '3d' || dim === '3D' || dim === 2 ? '3d' : dim === '1d' || dim === '1D' || dim === 0 ? '1d' : '2d');
  const isLowRamProfile = (p) => typeof p === 'string' && /^(low|low-ram|lowram|16gb)$/i.test(p.trim());
  const safeDestroyTexture = (tex) => { if (tex && tex.destroyed !== true && typeof tex.destroy === 'function') { try { tex.destroy(); } catch (_) {} } };
  const getFormatClearBlockInfo = (fmt) => {
    if (typeof fmt !== 'string' || fmt.length === 0) return null;
    const k = fmt.trim().toLowerCase();
    return DEPTH_STENCIL_FORMATS.has(k) ? null : (BLOCK_INFO_CACHE[k] || null);
  };

  function normalizeViewFormatsKey(vf) {
    if (!Array.isArray(vf) || vf.length === 0) return '';
    if (vf.length === 1) return typeof vf[0] === 'string' ? vf[0].trim().toLowerCase() : '';
    const list = [];
    for (let i = 0; i < vf.length; i += 1) if (typeof vf[i] === 'string' && vf[i].length > 0) list.push(vf[i].trim().toLowerCase());
    if (list.length === 0) return '';
    list.sort();
    let out = list[0];
    for (let i = 1; i < list.length; i += 1) if (list[i] !== list[i - 1]) out += `,${list[i]}`;
    return out;
  }

  function extractDescriptorInto(out, descOrMeta, textureFallback = null) {
    const src = descOrMeta && typeof descOrMeta === 'object' ? descOrMeta : null;
    const tex = textureFallback && typeof textureFallback === 'object' ? textureFallback : null;
    const td = tex && tex.desc && typeof tex.desc === 'object' ? tex.desc : null;
    const size = src && src.size !== undefined ? src.size : td ? td.size : null;
    let w = 0, h = 0, d = 0;
    if (Array.isArray(size)) {
      w = nonNegInt(size[0], 0); h = size.length > 1 ? nonNegInt(size[1], 1) : 1; d = size.length > 2 ? nonNegInt(size[2], 1) : 1;
    } else if (size && typeof size === 'object') {
      w = nonNegInt(size.width, 0); h = size.height !== undefined ? nonNegInt(size.height, 0) : 1; d = size.depthOrArrayLayers !== undefined ? nonNegInt(size.depthOrArrayLayers, 0) : 1;
    }
    if (w === 0) w = nonNegInt(src && src.width, nonNegInt(tex && tex.width, 0));
    if (h === 0) h = nonNegInt(src && src.height, nonNegInt(tex && tex.height, 0));
    if (d === 0) d = nonNegInt(src && src.depthOrArrayLayers, nonNegInt(tex && tex.depthOrArrayLayers, 1));
    const rawDim = (src && src.dimension != null ? src.dimension : null) ?? (tex && tex.dimension !== undefined ? tex.dimension : null) ?? (td && td.dimension !== undefined ? td.dimension : '2d');
    const rawFmt = (src && typeof src.format === 'string' && src.format) || (tex && typeof tex.format === 'string' && tex.format) || (td && typeof td.format === 'string' && td.format) || '';
    const rawUsage = src && typeof src.usage === 'number' ? src.usage : tex && typeof tex.usage === 'number' ? tex.usage : td && typeof td.usage === 'number' ? td.usage : 0;
    const vf = (src && Array.isArray(src.viewFormats) ? src.viewFormats : null) || (tex && Array.isArray(tex.viewFormats) ? tex.viewFormats : null) || (td && Array.isArray(td.viewFormats) ? td.viewFormats : null);
    out.dimension = normalizeDimension(rawDim);
    out.format = rawFmt ? rawFmt.trim().toLowerCase() : '';
    out.width = w; out.height = h; out.depthOrArrayLayers = d;
    out.mipLevelCount = posInt(src && src.mipLevelCount !== undefined ? src.mipLevelCount : tex ? tex.mipLevelCount : td ? td.mipLevelCount : 1, 1);
    out.sampleCount = posInt(src && src.sampleCount !== undefined ? src.sampleCount : tex ? tex.sampleCount : td ? td.sampleCount : 1, 1);
    out.usage = rawUsage >>> 0;
    out.viewFormatsKey = normalizeViewFormatsKey(vf);
    out.byteSize = src && typeof src.byteSize === 'number' && src.byteSize > 0 ? Math.floor(src.byteSize) : 0;
    return out;
  }

  function estimateBytesFromExtracted(f, blockInfo) {
    if (!blockInfo) return 0;
    const mips = Math.min(32, f.mipLevelCount), is3D = f.dimension === '3d';
    let total = 0;
    for (let m = 0; m < mips; m += 1) {
      const mw = Math.max(1, f.width >>> m), mh = Math.max(1, f.height >>> m);
      const md = is3D ? Math.max(1, f.depthOrArrayLayers >>> m) : f.depthOrArrayLayers;
      total += blockInfo.isCompressed ? Math.ceil(mw / 4) * Math.ceil(mh / 4) * blockInfo.blockBytes * md : mw * mh * md * blockInfo.blockBytes * f.sampleCount;
    }
    return total;
  }

  const _keyScratch = { dimension: '2d', format: '', width: 0, height: 0, depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1, usage: 0, viewFormatsKey: '', byteSize: 0 };
  const buildKeyFromExtracted = (f) => `${f.dimension}|${f.format}|${f.width}x${f.height}x${f.depthOrArrayLayers}|m${f.mipLevelCount}|s${f.sampleCount}|u${f.usage}|vf:${f.viewFormatsKey}`;

  function buildTextureDescriptorKey(descriptorOrMeta, textureFallback = null) {
    if (!descriptorOrMeta && !textureFallback) return null;
    extractDescriptorInto(_keyScratch, descriptorOrMeta, textureFallback);
    return !_keyScratch.format || _keyScratch.width < 1 || _keyScratch.height < 1 || _keyScratch.depthOrArrayLayers < 1 ? null : buildKeyFromExtracted(_keyScratch);
  }

  function evaluateEligibilityExtracted(f, maxSingleTextureBytes) {
    if ((f.dimension !== '2d' && f.dimension !== '3d') || f.sampleCount !== 1) return 0;
    if (f.width < 1 || f.height < 1 || f.depthOrArrayLayers < 1 || f.mipLevelCount < 1 || (f.usage & TEXTURE_USAGE.COPY_DST) === 0) return 0;
    const blockInfo = getFormatClearBlockInfo(f.format);
    if (!blockInfo || (blockInfo.isCompressed && f.dimension === '3d')) return 0;
    const bytes = f.byteSize > 0 ? f.byteSize : estimateBytesFromExtracted(f, blockInfo);
    return bytes > 0 && bytes <= maxSingleTextureBytes ? bytes : 0;
  }

  function isEligibleDescriptor(descriptorOrMeta, byteSize = 0, maxSingleTextureBytes = DEFAULT_MAX_SINGLE_TEXTURE_BYTES) {
    if (!descriptorOrMeta || typeof descriptorOrMeta !== 'object') return false;
    if (descriptorOrMeta.isSwapchain === true || descriptorOrMeta.external === true || descriptorOrMeta.bc3dFallback === true) return false;
    extractDescriptorInto(_keyScratch, descriptorOrMeta, null);
    if (byteSize > 0) _keyScratch.byteSize = Math.floor(byteSize);
    return evaluateEligibilityExtracted(_keyScratch, nonNegInt(maxSingleTextureBytes, DEFAULT_MAX_SINGLE_TEXTURE_BYTES)) > 0;
  }

  const deviceSupportsZeroClear = (device) => {
    const q = device && typeof device === 'object' ? device.queue : null;
    return Boolean(q && typeof q === 'object' && ((typeof device.createBuffer === 'function' && typeof device.createCommandEncoder === 'function' && typeof q.submit === 'function') || typeof q.writeTexture === 'function'));
  };

  function processorSupportsZeroClear(processor) {
    if (!processor || processor._destroyed || processor._deviceLost || processor._deviceRecovering) return false;
    const t = processor._textureClearTracker, h = processor._stagingHelper;
    return Boolean(t && !t._destroyed && typeof t.scheduleClear === 'function' && typeof t.markDirty === 'function' && h && !h._destroyed && typeof h.encodePendingTextureClearsOnEncoder === 'function' && deviceSupportsZeroClear(processor.device));
  }

  function isSwapchainOrExternalTexture(processor, texture, meta) {
    if (!texture || typeof texture !== 'object' || texture._isSwapchainTexture === true) return true;
    if (meta && (meta.isSwapchain === true || meta.external === true || meta.bc3dFallback === true)) return true;
    if (typeof texture.label === 'string' && texture.label.indexOf('swapchain') !== -1) return true;
    const ps = processor && processor._presentState;
    return Boolean(ps && (ps.swapchainTexture === texture || ps.canvasTexture === texture));
  }

  class TextureReusePool {
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : {};
      const lowRam = isLowRamProfile(opts.memoryProfile || opts.profile);
      this._hasExplicitBudget = typeof opts.maxPoolBytes === 'number' && Number.isFinite(opts.maxPoolBytes) && opts.maxPoolBytes >= 0;
      this._hasExplicitEntries = typeof opts.maxEntries === 'number' && Number.isFinite(opts.maxEntries) && opts.maxEntries >= 0;
      this._hasExplicitIdleFrames = typeof opts.maxIdleFrames === 'number' && Number.isFinite(opts.maxIdleFrames) && opts.maxIdleFrames >= 0;
      this._maxPoolBytes = this._hasExplicitBudget ? Math.floor(opts.maxPoolBytes) : (lowRam ? LOW_RAM_MAX_POOL_BYTES : DEFAULT_MAX_POOL_BYTES);
      this._maxEntries = this._hasExplicitEntries ? Math.floor(opts.maxEntries) : (lowRam ? LOW_RAM_MAX_ENTRIES : DEFAULT_MAX_ENTRIES);
      this._maxSingleTextureBytes = nonNegInt(opts.maxSingleTextureBytes, DEFAULT_MAX_SINGLE_TEXTURE_BYTES);
      this._maxIdleFrames = this._hasExplicitIdleFrames ? Math.floor(opts.maxIdleFrames) : (lowRam ? LOW_RAM_MAX_IDLE_FRAMES : DEFAULT_MAX_IDLE_FRAMES);
      this._pendingFence = []; this._readyByKey = new Map(); this._readyLru = new Set();
      this._pooledTextures = typeof WeakSet === 'function' ? new WeakSet() : new Set();
      this._pendingRecycledInit = typeof WeakMap === 'function' ? new WeakMap() : new Map();
      this._entryShellPool = [];
      this._extractScratch = { dimension: '2d', format: '', width: 0, height: 0, depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1, usage: 0, viewFormatsKey: '', byteSize: 0 };
      this._submitSeq = 0; this._currentFrame = 0; this._pendingBytes = 0; this._readyBytes = 0; this._readyCount = 0;
      this._hits = 0; this._misses = 0; this._releases = 0; this._rejectedIneligible = 0;
      this._evictions = 0; this._evictionsIdle = 0; this._evictionsBudget = 0; this._evictionsTrim = 0;
      this._peakPoolBytes = 0; this._peakEntries = 0; this._deviceLostResets = 0; this._destroyed = false;
    }

    get isDestroyed() { return this._destroyed; }
    get totalBytes() { return this._readyBytes + this._pendingBytes; }
    get readyBytes() { return this._readyBytes; }
    get pendingBytes() { return this._pendingBytes; }
    get readyCount() { return this._readyCount; }
    get pendingCount() { return this._pendingFence.length; }
    get pooledCount() { return this._readyCount + this._pendingFence.length; }

    _allocEntry(key, texture, byteSize, retireSubmitSeq, retireFrame) {
      if (this._entryShellPool.length > 0) {
        const e = this._entryShellPool.pop();
        e.key = key; e.texture = texture; e.byteSize = byteSize;
        e.retireSubmitSeq = retireSubmitSeq; e.retireFrame = retireFrame; e.idleSinceFrame = retireFrame;
        return e;
      }
      return { key, texture, byteSize, retireSubmitSeq, retireFrame, idleSinceFrame: retireFrame };
    }
    _freeEntryShell(e) {
      if (!e) return;
      e.key = ''; e.texture = null; e.byteSize = 0;
      if (this._entryShellPool.length < MAX_RECYCLED_ENTRY_SHELLS) this._entryShellPool.push(e);
    }
    _updatePeaks() {
      const tb = this._readyBytes + this._pendingBytes, tc = this._readyCount + this._pendingFence.length;
      if (tb > this._peakPoolBytes) this._peakPoolBytes = tb;
      if (tc > this._peakEntries) this._peakEntries = tc;
    }

    _removeReadyEntry(entry, destroyTex, reason) {
      this._readyLru.delete(entry);
      const bucket = this._readyByKey.get(entry.key);
      if (bucket) { const idx = bucket.indexOf(entry); if (idx >= 0) bucket.splice(idx, 1); if (bucket.length === 0) this._readyByKey.delete(entry.key); }
      const bytes = entry.byteSize, tex = entry.texture;
      this._readyBytes = Math.max(0, this._readyBytes - bytes); this._readyCount = Math.max(0, this._readyCount - 1);
      if (tex) this._pooledTextures.delete(tex);
      this._freeEntryShell(entry);
      if (destroyTex) {
        safeDestroyTexture(tex); this._evictions += 1;
        if (reason === 'idle') this._evictionsIdle += 1; else if (reason === 'budget') this._evictionsBudget += 1; else if (reason === 'trim') this._evictionsTrim += 1;
      }
      return bytes;
    }

    _enforceBudgetOnReady(targetBytes = this._maxPoolBytes, targetEntries = this._maxEntries, reason = 'budget') {
      let reclaimed = 0;
      while (this._readyLru.size > 0 && (this._readyBytes + this._pendingBytes > targetBytes || this._readyCount + this._pendingFence.length > targetEntries)) {
        const oldest = this._readyLru.values().next().value;
        if (!oldest) break;
        reclaimed += this._removeReadyEntry(oldest, true, reason);
      }
      return reclaimed;
    }

    applyProfile(profileName) {
      if (this._destroyed) return false;
      const lowRam = isLowRamProfile(profileName);
      if (!this._hasExplicitBudget) this._maxPoolBytes = lowRam ? LOW_RAM_MAX_POOL_BYTES : DEFAULT_MAX_POOL_BYTES;
      if (!this._hasExplicitEntries) this._maxEntries = lowRam ? LOW_RAM_MAX_ENTRIES : DEFAULT_MAX_ENTRIES;
      if (!this._hasExplicitIdleFrames) this._maxIdleFrames = lowRam ? LOW_RAM_MAX_IDLE_FRAMES : DEFAULT_MAX_IDLE_FRAMES;
      this._enforceBudgetOnReady(this._maxPoolBytes, this._maxEntries, 'budget');
      return lowRam;
    }

    acquire(descriptor) {
      if (this._destroyed || this._readyCount === 0 || !descriptor || typeof descriptor !== 'object') { this._misses += 1; return null; }
      const f = extractDescriptorInto(this._extractScratch, descriptor, null);
      if (evaluateEligibilityExtracted(f, this._maxSingleTextureBytes) <= 0) { this._misses += 1; return null; }
      const key = buildKeyFromExtracted(f), bucket = this._readyByKey.get(key);
      if (!bucket || bucket.length === 0) { this._misses += 1; return null; }
      while (bucket.length > 0) {
        const entry = bucket.pop(), tex = entry.texture;
        this._readyLru.delete(entry);
        this._readyBytes = Math.max(0, this._readyBytes - entry.byteSize);
        this._readyCount = Math.max(0, this._readyCount - 1);
        if (tex) this._pooledTextures.delete(tex);
        this._freeEntryShell(entry);
        if (bucket.length === 0) this._readyByKey.delete(key);
        if (tex && tex.destroyed !== true) { this._hits += 1; return tex; }
      }
      this._misses += 1; return null;
    }

    release(texture, descriptorOrMeta) {
      if (this._destroyed || !texture || typeof texture !== 'object' || texture.destroyed === true || typeof texture.destroy !== 'function' ||
          this._maxPoolBytes === 0 || this._maxEntries === 0 || this._pooledTextures.has(texture)) {
        this._rejectedIneligible += 1; return false;
      }
      const f = extractDescriptorInto(this._extractScratch, descriptorOrMeta, texture);
      const bytes = evaluateEligibilityExtracted(f, this._maxSingleTextureBytes);
      if (bytes <= 0 || bytes > this._maxPoolBytes) { this._rejectedIneligible += 1; return false; }
      if (this._readyBytes + this._pendingBytes + bytes > this._maxPoolBytes || this._readyCount + this._pendingFence.length + 1 > this._maxEntries) {
        this._enforceBudgetOnReady(Math.max(0, this._maxPoolBytes - bytes), Math.max(0, this._maxEntries - 1), 'budget');
      }
      if (this._readyBytes + this._pendingBytes + bytes > this._maxPoolBytes || this._readyCount + this._pendingFence.length + 1 > this._maxEntries) {
        this._rejectedIneligible += 1; return false;
      }
      this._pendingRecycledInit.delete(texture);
      this._pooledTextures.add(texture);
      this._pendingFence.push(this._allocEntry(buildKeyFromExtracted(f), texture, bytes, this._submitSeq, this._currentFrame));
      this._pendingBytes += bytes; this._releases += 1; this._updatePeaks();
      return true;
    }

    onFrameSubmitted(completedFrame = this._currentFrame) {
      if (this._destroyed) return 0;
      const frame = nonNegInt(completedFrame, this._currentFrame);
      if (frame > this._currentFrame) this._currentFrame = frame;
      this._submitSeq += 1;
      const pending = this._pendingFence;
      if (pending.length === 0) return 0;
      let promoted = 0, writeIdx = 0;
      for (let i = 0; i < pending.length; i += 1) {
        const entry = pending[i];
        if (entry.retireSubmitSeq >= this._submitSeq) { pending[writeIdx++] = entry; continue; }
        this._pendingBytes = Math.max(0, this._pendingBytes - entry.byteSize);
        const tex = entry.texture;
        if (!tex || tex.destroyed === true) { if (tex) this._pooledTextures.delete(tex); this._freeEntryShell(entry); continue; }
        entry.idleSinceFrame = frame;
        let bucket = this._readyByKey.get(entry.key);
        if (!bucket) { bucket = []; this._readyByKey.set(entry.key, bucket); }
        bucket.push(entry); this._readyLru.add(entry);
        this._readyBytes += entry.byteSize; this._readyCount += 1; promoted += 1;
      }
      pending.length = writeIdx;
      this._enforceBudgetOnReady(this._maxPoolBytes, this._maxEntries, 'budget');
      this._updatePeaks();
      return promoted;
    }

    endFrame(completedFrame = this._currentFrame + 1) {
      if (this._destroyed) return { promoted: 0, evicted: 0, reclaimedBytes: 0 };
      const frame = nonNegInt(completedFrame, this._currentFrame);
      const promoted = this.onFrameSubmitted(frame);
      let evicted = 0, reclaimedBytes = 0;
      while (this._readyLru.size > 0) {
        const oldest = this._readyLru.values().next().value;
        if (!oldest || frame - oldest.idleSinceFrame <= this._maxIdleFrames) break;
        reclaimedBytes += this._removeReadyEntry(oldest, true, 'idle'); evicted += 1;
      }
      const evBefore = this._evictions;
      reclaimedBytes += this._enforceBudgetOnReady(this._maxPoolBytes, this._maxEntries, 'budget');
      return { promoted, evicted: evicted + (this._evictions - evBefore), reclaimedBytes };
    }

    _destroyPendingEntries(countAsTrim) {
      let reclaimed = 0;
      for (let i = 0; i < this._pendingFence.length; i += 1) {
        const e = this._pendingFence[i];
        reclaimed += e.byteSize;
        if (e.texture) this._pooledTextures.delete(e.texture);
        safeDestroyTexture(e.texture); this._freeEntryShell(e);
        if (countAsTrim) { this._evictions += 1; this._evictionsTrim += 1; }
      }
      this._pendingFence.length = 0; this._pendingBytes = 0;
      return reclaimed;
    }
    trimToBytes(targetBytes = 0, options = null) {
      if (this._destroyed) return 0;
      const target = nonNegInt(targetBytes, 0); let reclaimed = 0;
      while (this._readyLru.size > 0 && this._readyBytes > target) {
        const oldest = this._readyLru.values().next().value;
        if (!oldest) break;
        reclaimed += this._removeReadyEntry(oldest, true, 'trim');
      }
      if (options && options.includePending === true && this._readyBytes + this._pendingBytes > target) reclaimed += this._destroyPendingEntries(true);
      return reclaimed;
    }
    _destroyAllEntries() {
      for (const e of this._readyLru) { if (e.texture) this._pooledTextures.delete(e.texture); safeDestroyTexture(e.texture); this._freeEntryShell(e); }
      this._readyLru.clear(); this._readyByKey.clear(); this._readyBytes = 0; this._readyCount = 0;
      this._destroyPendingEntries(false);
      this._pendingRecycledInit = typeof WeakMap === 'function' ? new WeakMap() : new Map();
    }
    onDeviceLost() { this._destroyAllEntries(); this._deviceLostResets += 1; }
    destroy() { if (this._destroyed) return; this._destroyed = true; this._destroyAllEntries(); this._entryShellPool.length = 0; }

    getStats() {
      const lookups = this._hits + this._misses;
      return {
        bytes: this._readyBytes + this._pendingBytes, readyBytes: this._readyBytes, pendingBytes: this._pendingBytes,
        pooledCount: this._readyCount + this._pendingFence.length, readyCount: this._readyCount, pendingCount: this._pendingFence.length,
        maxPoolBytes: this._maxPoolBytes, maxEntries: this._maxEntries, maxSingleTextureBytes: this._maxSingleTextureBytes, maxIdleFrames: this._maxIdleFrames,
        hits: this._hits, misses: this._misses, hitRate: lookups > 0 ? this._hits / lookups : 0,
        releases: this._releases, rejectedIneligible: this._rejectedIneligible,
        evictions: this._evictions, evictionsIdle: this._evictionsIdle, evictionsBudget: this._evictionsBudget, evictionsTrim: this._evictionsTrim,
        peakPoolBytes: this._peakPoolBytes, peakEntries: this._peakEntries,
        submitSeq: this._submitSeq, deviceLostResets: this._deviceLostResets, destroyed: this._destroyed,
      };
    }
  }

  function buildClearGeom(descriptorOrMeta, texture) {
    const f = extractDescriptorInto(_keyScratch, descriptorOrMeta, texture);
    const blockInfo = getFormatClearBlockInfo(f.format);
    if (!blockInfo) return null;
    const info = { texture, width: f.width, height: f.height, depthOrArrayLayers: f.depthOrArrayLayers, mipLevelCount: f.mipLevelCount, sampleCount: 1, format: f.format, dimension: f.dimension, usage: f.usage };
    return { width: f.width, height: f.height, depthOrArrayLayers: f.depthOrArrayLayers, mipLevelCount: f.mipLevelCount, dimension: f.dimension, usage: f.usage, blockW: blockInfo.blockW, blockH: blockInfo.blockH, blockBytes: blockInfo.blockBytes, info };
  }

  function getOrCreatePoolForProcessor(processor) {
    if (!processor || typeof processor !== 'object' || processor._destroyed || processor._disableTextureReusePool === true) return null;
    if (processor._textureReusePool && !processor._textureReusePool._destroyed) return processor._textureReusePool;
    const opts = processor._textureReusePoolOptions && typeof processor._textureReusePoolOptions === 'object' ? { ...processor._textureReusePoolOptions } : {};
    if (!opts.memoryProfile && !opts.profile) opts.memoryProfile = processor._memoryProfile || processor._perfProfileName || 'default';
    return (processor._textureReusePool = new TextureReusePool(opts));
  }

  function tryAcquireForProcessor(processor, id, descriptor) {
    const pool = processor && processor._textureReusePool;
    if (!pool || pool._destroyed || !processorSupportsZeroClear(processor)) return null;
    const tracker = processor._textureClearTracker;
    if (tracker.pendingCount >= tracker.maxPendingClears) {
      if (typeof processor._flushPendingTextureClearsForIds === 'function') processor._flushPendingTextureClearsForIds(undefined, undefined, false);
      if (tracker.pendingCount >= tracker.maxPendingClears) return null;
    }
    const texture = pool.acquire(descriptor);
    if (!texture) return null;
    if (processor._textureViewCache) processor._textureViewCache.delete(texture);
    const clearGeom = buildClearGeom(descriptor, texture);
    if (!clearGeom) { safeDestroyTexture(texture); return null; }
    pool._pendingRecycledInit.set(texture, { id, clearGeom });
    return texture;
  }

  function armRecycledTextureIfPending(processor, id, texture, keepMarker = false) {
    const pool = processor && processor._textureReusePool;
    if (!pool || !texture || !pool._pendingRecycledInit) return false;
    const rec = pool._pendingRecycledInit.get(texture);
    if (!rec || rec.id !== id) return false;
    if (!keepMarker) pool._pendingRecycledInit.delete(texture);
    const tracker = processor._textureClearTracker;
    if (!tracker || tracker._destroyed || typeof tracker.scheduleClear !== 'function') return false;
    if (typeof tracker.markDirty === 'function') tracker.markDirty(id, 1);
    tracker.scheduleClear(id, rec.clearGeom);
    return true;
  }

  function tryReleaseForProcessor(processor, id, texture, meta) {
    if (!processor || !texture || !processorSupportsZeroClear(processor) || isSwapchainOrExternalTexture(processor, texture, meta)) return false;
    if (typeof processor._isFrameOrBatchActive === 'function' && !processor._isFrameOrBatchActive()) return false;
    if (!(processor.frameCount > 0) && !processor._textureReusePool && !processor._textureReusePoolOptions) return false;
    if ((processor._deferredGpuDestroysSet && processor._deferredGpuDestroysSet.has(texture)) ||
        (processor._inFlightDeferredDestroys && processor._inFlightDeferredDestroys.has(texture))) return false;
    const reg = processor.resourceRegistry;
    if (reg && typeof reg.retire === 'function' && typeof reg.detach !== 'function') return false;
    const tpExt = typeof processor._getTexturePacketsExtension === 'function' ? processor._getTexturePacketsExtension() : null;
    if (tpExt && tpExt._bc3dFallbackTextures && tpExt._bc3dFallbackTextures.has(id)) return false;
    const pool = getOrCreatePoolForProcessor(processor);
    if (!pool) return false;
    if (typeof processor.frameCount === 'number' && processor.frameCount > pool._currentFrame) pool._currentFrame = Math.floor(processor.frameCount);
    if (!pool.release(texture, meta)) return false;
    if (reg && typeof reg.detach === 'function') { reg.detach('texture', id); if (typeof reg.retire === 'function') reg.retire('textureView', id); }
    if (processor._textureViewCache) processor._textureViewCache.delete(texture);
    if (processor._textureObjMeta) processor._textureObjMeta.delete(texture);
    if (processor._deferredResourceBytes) processor._deferredResourceBytes.delete(texture);
    if (tpExt) {
      if (tpExt._textureObjMeta) tpExt._textureObjMeta.delete(texture);
      if (tpExt._textureObjFormats) tpExt._textureObjFormats.delete(texture);
      if (tpExt._pendingStagedTextures) tpExt._pendingStagedTextures.delete(texture);
      if (tpExt._bc3dFallbackTextureObjs) tpExt._bc3dFallbackTextureObjs.delete(texture);
    }
    return true;
  }

  const onFrameSubmittedForProcessor = (p, f) => (p && p._textureReusePool && !p._textureReusePool._destroyed ? p._textureReusePool.endFrame(f).reclaimedBytes : 0);
  const onDeviceLostForProcessor = (p) => { if (p && p._textureReusePool && typeof p._textureReusePool.onDeviceLost === 'function') p._textureReusePool.onDeviceLost(); };
  const destroyForProcessor = (p) => { if (p && p._textureReusePool && typeof p._textureReusePool.destroy === 'function') p._textureReusePool.destroy(); if (p) p._textureReusePool = null; };

  const exportedApi = Object.freeze({
    DEFAULT_MAX_POOL_BYTES, DEFAULT_MAX_ENTRIES, DEFAULT_MAX_SINGLE_TEXTURE_BYTES, DEFAULT_MAX_IDLE_FRAMES,
    LOW_RAM_MAX_POOL_BYTES, LOW_RAM_MAX_ENTRIES, LOW_RAM_MAX_IDLE_FRAMES, TEXTURE_USAGE,
    isLowRamProfile, getFormatClearBlockInfo, buildTextureDescriptorKey, isEligibleDescriptor,
    deviceSupportsZeroClear, processorSupportsZeroClear, TextureReusePool,
    getOrCreatePoolForProcessor, tryAcquireForProcessor, armRecycledTextureIfPending,
    tryReleaseForProcessor, onFrameSubmittedForProcessor, onDeviceLostForProcessor, destroyForProcessor,
  });
  if (typeof globalThis !== 'undefined') globalThis.PlayGta6TextureReusePool = exportedApi;
  else if (globalScope && typeof globalScope === 'object') globalScope.PlayGta6TextureReusePool = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
