// Mismatched-size color/depth render-pass attachment proxying matching Native Dawn's
// `plan_attachment_proxies` / `attachment_proxy` (`runtime/gpu/native_exec/stream_model.h`,
// `native_executor.cpp`). When D3D12 binds a 2D single-sampled color target whose dimensions
// differ from the pass's depth/stencil attachment, renders into a pass-sized cached proxy
// texture instead of dropping either attachment, copying the shared intersection rect in
// on `loadOp === 'load'` and back out on `storeOp !== 'discard'`.
//
// Dual classic Web Worker (`importScripts` -> `globalThis.PlayGta6AttachmentProxyPlanner`)
// and Node.js CommonJS (`module.exports`) compatible, with zero leaked top-level bindings.

(function (globalScope) {
  'use strict';

  const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
  const GPU_TEXTURE_USAGE_COPY_SRC = 0x01;
  const GPU_TEXTURE_USAGE_COPY_DST = 0x02;
  const GPU_TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10;
  const PROXY_TEXTURE_USAGE =
    GPU_TEXTURE_USAGE_RENDER_ATTACHMENT | GPU_TEXTURE_USAGE_COPY_SRC | GPU_TEXTURE_USAGE_COPY_DST;
  const DEFAULT_MAX_PROXY_TEXTURES = 32;
  const MAX_COLOR_ATTACHMENTS = 8;

  function isKnownSize(sz) {
    return Boolean(
      sz &&
        typeof sz.width === 'number' &&
        typeof sz.height === 'number' &&
        Number.isFinite(sz.width) &&
        Number.isFinite(sz.height) &&
        sz.width >= 1 &&
        sz.height >= 1
    );
  }

  function isNonProxyableFormat(fmt) {
    if (typeof fmt !== 'string' || fmt.length === 0 || fmt === 'undefined') {
      return true;
    }
    return (
      fmt.startsWith('depth') ||
      fmt === 'stencil8' ||
      fmt.startsWith('bc') ||
      fmt.startsWith('etc2') ||
      fmt.startsWith('eac') ||
      fmt.startsWith('astc')
    );
  }

  function isSlotProxyable(slot) {
    if (!slot || slot.swapchain || slot.textureId === SWAPCHAIN_TEXTURE_ID) {
      return false;
    }
    if (!slot.texture || slot.texture.destroyed === true) {
      return false;
    }
    if (slot.dimension && slot.dimension !== '2d') {
      return false;
    }
    if (
      slot.sampleCount !== null &&
      slot.sampleCount !== undefined &&
      slot.sampleCount !== 1
    ) {
      return false;
    }
    const baseFormat = slot.textureFormat || slot.format || null;
    if (isNonProxyableFormat(baseFormat)) {
      return false;
    }
    const usage = typeof slot.usage === 'number' && Number.isFinite(slot.usage) ? slot.usage : null;
    const storeOp = slot.storeOp === 'discard' ? 'discard' : 'store';
    if (storeOp !== 'discard' && usage !== null && (usage & GPU_TEXTURE_USAGE_COPY_DST) === 0) {
      return false;
    }
    const loadOp = slot.loadOp === 'clear' ? 'clear' : 'load';
    if (loadOp !== 'clear' && usage !== null && (usage & GPU_TEXTURE_USAGE_COPY_SRC) === 0) {
      return false;
    }
    return true;
  }

  /**
   * Pure planner matching `plan_attachment_proxies` in `stream_model.h`:
   * Returns `null` when sizes already agree, no known-size depth attachment is present, depth is
   * multisampled, or any mismatched color slot cannot be proxied (so normal
   * `sanitizeRenderPassAttachments` applies).
   * Pass an optional pre-allocated `out` scratch container for zero-allocation planning.
   */
  function planAttachmentProxies(colorSlots, depthStencilSize, depthSampleCount = null, out = null) {
    if (!Array.isArray(colorSlots) || colorSlots.length === 0 || !isKnownSize(depthStencilSize)) {
      return null;
    }
    if (
      depthSampleCount !== null &&
      depthSampleCount !== undefined &&
      depthSampleCount !== 1
    ) {
      return null;
    }
    const passW = Math.floor(depthStencilSize.width);
    const passH = Math.floor(depthStencilSize.height);
    let areaW = passW;
    let areaH = passH;
    let proxiedMask = 0;
    const count = Math.min(colorSlots.length, MAX_COLOR_ATTACHMENTS);
    const useScratch = Boolean(out && typeof out === 'object' && Array.isArray(out._slotPool) && Array.isArray(out.slots));
    let slots = useScratch ? out.slots : null;
    if (useScratch) {
      slots.length = count;
      for (let i = 0; i < count; i += 1) {
        slots[i] = null;
      }
    }

    for (let i = 0; i < count; i += 1) {
      const c = colorSlots[i];
      if (!c || !isKnownSize(c)) continue;
      const cw = Math.floor(c.width);
      const ch = Math.floor(c.height);
      if (cw === passW && ch === passH) continue;
      if (!isSlotProxyable(c)) {
        if (useScratch) {
          for (let j = 0; j < count; j += 1) {
            const s = slots[j];
            if (s) s.texture = null;
            slots[j] = null;
          }
          slots.length = 0;
        }
        return null;
      }
      proxiedMask |= 1 << i;
      const copyW = cw < passW ? cw : passW;
      const copyH = ch < passH ? ch : passH;
      if (copyW < areaW) areaW = copyW;
      if (copyH < areaH) areaH = copyH;
      const rawMip =
        typeof c.mipLevel === 'number' && Number.isFinite(c.mipLevel) && c.mipLevel > 0
          ? Math.floor(c.mipLevel)
          : 0;
      const maxMip =
        typeof c.mipLevelCount === 'number' && Number.isFinite(c.mipLevelCount) && c.mipLevelCount >= 1
          ? Math.floor(c.mipLevelCount) - 1
          : null;
      const clampedMip = maxMip !== null ? Math.min(maxMip, rawMip) : rawMip;
      const rawLayer =
        typeof c.arrayLayer === 'number' && Number.isFinite(c.arrayLayer) && c.arrayLayer > 0
          ? Math.floor(c.arrayLayer)
          : 0;
      const maxLayer =
        typeof c.depthOrArrayLayers === 'number' &&
        Number.isFinite(c.depthOrArrayLayers) &&
        c.depthOrArrayLayers >= 1
          ? Math.floor(c.depthOrArrayLayers) - 1
          : null;
      const clampedLayer = maxLayer !== null ? Math.min(maxLayer, rawLayer) : rawLayer;
      const texFmt = c.textureFormat || c.format;
      const vFmt = c.viewFormat || texFmt;
      const loadOp = c.loadOp === 'clear' ? 'clear' : 'load';
      const storeOp = c.storeOp === 'discard' ? 'discard' : 'store';
      if (useScratch) {
        const entry = out._slotPool[i];
        entry.slotIndex = i;
        entry.copyWidth = copyW;
        entry.copyHeight = copyH;
        entry.textureFormat = texFmt;
        entry.viewFormat = vFmt;
        entry.texture = c.texture;
        entry.mipLevel = clampedMip;
        entry.arrayLayer = clampedLayer;
        entry.loadOp = loadOp;
        entry.storeOp = storeOp;
        slots[i] = entry;
      } else {
        if (!slots) slots = new Array(count).fill(null);
        slots[i] = {
          slotIndex: i,
          copyWidth: copyW,
          copyHeight: copyH,
          textureFormat: texFmt,
          viewFormat: vFmt,
          texture: c.texture,
          mipLevel: clampedMip,
          arrayLayer: clampedLayer,
          loadOp,
          storeOp,
        };
      }
    }

    if (proxiedMask === 0) {
      if (useScratch) {
        slots.length = 0;
      }
      return null;
    }

    if (useScratch) {
      out.proxiedMask = proxiedMask;
      out.passSize.width = passW;
      out.passSize.height = passH;
      out.renderArea.width = areaW;
      out.renderArea.height = areaH;
      return out;
    }

    return {
      proxiedMask,
      passSize: { width: passW, height: passH },
      renderArea: { width: areaW, height: areaH },
      slots,
    };
  }

  function destroyTextureQuietly(texture, retireTexture) {
    if (!texture || texture.destroyed === true) return;
    if (typeof retireTexture === 'function') {
      try {
        retireTexture(texture);
        return;
      } catch (_) {
        // Fall through to direct destroy on mock devices.
      }
    }
    if (typeof texture.destroy === 'function') {
      try {
        texture.destroy();
      } catch (_) {
        // Ignore teardown errors on lost/mock devices.
      }
    }
  }

  function createCopyScratchSlot() {
    return {
      src: { texture: null, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
      dst: { texture: null, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
      extent: { width: 0, height: 0, depthOrArrayLayers: 1 },
    };
  }

  function emitProxyCopy(
    encoder,
    srcTex,
    srcMip,
    srcLayer,
    dstTex,
    dstMip,
    dstLayer,
    width,
    height,
    copyScratch = null
  ) {
    if (
      !encoder ||
      typeof encoder.copyTextureToTexture !== 'function' ||
      !srcTex ||
      !dstTex ||
      srcTex.destroyed === true ||
      dstTex.destroyed === true ||
      width <= 0 ||
      height <= 0
    ) {
      return false;
    }
    if (copyScratch) {
      copyScratch.src.texture = srcTex;
      copyScratch.src.mipLevel = srcMip;
      copyScratch.src.origin.x = 0;
      copyScratch.src.origin.y = 0;
      copyScratch.src.origin.z = srcLayer;
      copyScratch.dst.texture = dstTex;
      copyScratch.dst.mipLevel = dstMip;
      copyScratch.dst.origin.x = 0;
      copyScratch.dst.origin.y = 0;
      copyScratch.dst.origin.z = dstLayer;
      copyScratch.extent.width = width;
      copyScratch.extent.height = height;
      copyScratch.extent.depthOrArrayLayers = 1;
      encoder.copyTextureToTexture(copyScratch.src, copyScratch.dst, copyScratch.extent);
      return true;
    }
    encoder.copyTextureToTexture(
      { texture: srcTex, mipLevel: srcMip, origin: { x: 0, y: 0, z: srcLayer } },
      { texture: dstTex, mipLevel: dstMip, origin: { x: 0, y: 0, z: dstLayer } },
      { width, height, depthOrArrayLayers: 1 }
    );
    return true;
  }

  class AttachmentProxyPlanner {
    constructor(options = {}) {
      const rawMax = options && options.maxEntries;
      this._maxEntries =
        typeof rawMax === 'number' && Number.isInteger(rawMax) && rawMax > 0
          ? rawMax
          : DEFAULT_MAX_PROXY_TEXTURES;
      this._retireTexture =
        options && typeof options.retireTexture === 'function' ? options.retireTexture : null;
      // Bounded MRU-first array (index 0 = most recently used) to avoid per-lookup string key
      // allocations and Map iterator allocations on eviction.
      this._cache = [];
      this._device = null;
      this._hookedDevice = null;
      this._deviceLostGeneration = 0;
      this._destroyed = false;
      this._stats = {
        proxiesCreated: 0,
        cacheHits: 0,
        evictions: 0,
        passesProxied: 0,
        preCopies: 0,
        postCopies: 0,
      };

      // Pre-allocated scratch containers for zero-alloc steady-state pass planning and copies.
      this._planSlotPool = new Array(MAX_COLOR_ATTACHMENTS);
      this._preparedScratch = new Array(MAX_COLOR_ATTACHMENTS);
      this._activeProxiesPool = new Array(MAX_COLOR_ATTACHMENTS);
      this._preCopyScratch = new Array(MAX_COLOR_ATTACHMENTS);
      this._postCopyScratch = new Array(MAX_COLOR_ATTACHMENTS);
      for (let i = 0; i < MAX_COLOR_ATTACHMENTS; i += 1) {
        this._planSlotPool[i] = {
          slotIndex: i,
          copyWidth: 0,
          copyHeight: 0,
          textureFormat: null,
          viewFormat: null,
          texture: null,
          mipLevel: 0,
          arrayLayer: 0,
          loadOp: 'load',
          storeOp: 'store',
        };
        this._preparedScratch[i] = {
          slotIndex: i,
          proxyTexture: null,
          proxyView: null,
          realTexture: null,
          mipLevel: 0,
          arrayLayer: 0,
          width: 0,
          height: 0,
          loadOp: 'load',
          store: true,
        };
        this._activeProxiesPool[i] = {
          slotIndex: i,
          proxyTexture: null,
          realTexture: null,
          mipLevel: 0,
          arrayLayer: 0,
          width: 0,
          height: 0,
          store: true,
        };
        this._preCopyScratch[i] = createCopyScratchSlot();
        this._postCopyScratch[i] = createCopyScratchSlot();
      }
      this._planScratch = {
        proxiedMask: 0,
        passSize: { width: 0, height: 0 },
        renderArea: { width: 0, height: 0 },
        slots: [],
        _slotPool: this._planSlotPool,
      };
      this._activeProxiesScratch = [];
      this._prepareResultScratch = {
        proxies: this._activeProxiesScratch,
        passSize: this._planScratch.passSize,
        renderArea: this._planScratch.renderArea,
        proxiedCount: 0,
      };
    }

    get cacheSize() {
      return this._cache.length;
    }

    get maxEntries() {
      return this._maxEntries;
    }

    get isDestroyed() {
      return this._destroyed;
    }

    getStats(out = null) {
      const target = out && typeof out === 'object' ? out : {};
      target.cacheSize = this._cache.length;
      target.maxEntries = this._maxEntries;
      target.proxiesCreated = this._stats.proxiesCreated;
      target.cacheHits = this._stats.cacheHits;
      target.evictions = this._stats.evictions;
      target.passesProxied = this._stats.passesProxied;
      target.preCopies = this._stats.preCopies;
      target.postCopies = this._stats.postCopies;
      return target;
    }

    _hookDeviceLost(device) {
      if (!device || device === this._hookedDevice) {
        return;
      }
      this._hookedDevice = device;
      if (!device.lost || typeof device.lost.then !== 'function') {
        return;
      }
      const generation = this._deviceLostGeneration;
      device.lost.then(
        () => {
          if (
            this._destroyed ||
            generation !== this._deviceLostGeneration ||
            this._device !== device
          ) {
            return;
          }
          this.onDeviceLost();
        },
        () => {
          // Ignore rejected device.lost promises cleanly.
        }
      );
    }

    _scrubTextureFromCopyScratch(texture) {
      if (!texture) return;
      for (let i = 0; i < MAX_COLOR_ATTACHMENTS; i += 1) {
        const pre = this._preCopyScratch[i];
        if (pre.src.texture === texture) pre.src.texture = null;
        if (pre.dst.texture === texture) pre.dst.texture = null;
        const post = this._postCopyScratch[i];
        if (post.src.texture === texture) post.src.texture = null;
        if (post.dst.texture === texture) post.dst.texture = null;
      }
    }

    _clearTemporaryPlanRefs() {
      this._planScratch.slots.length = 0;
      for (let i = 0; i < MAX_COLOR_ATTACHMENTS; i += 1) {
        this._planSlotPool[i].texture = null;
        const prep = this._preparedScratch[i];
        prep.proxyTexture = null;
        prep.proxyView = null;
        prep.realTexture = null;
      }
    }

    _clearScratchRefs() {
      this._clearTemporaryPlanRefs();
      this._activeProxiesScratch.length = 0;
      this._prepareResultScratch.proxiedCount = 0;
      for (let i = 0; i < MAX_COLOR_ATTACHMENTS; i += 1) {
        const ap = this._activeProxiesPool[i];
        ap.proxyTexture = null;
        ap.realTexture = null;
        const pre = this._preCopyScratch[i];
        pre.src.texture = null;
        pre.dst.texture = null;
        const post = this._postCopyScratch[i];
        post.src.texture = null;
        post.dst.texture = null;
      }
    }

    acquireProxy(device, textureFormat, viewFormat, slotIndex, width, height) {
      if (this._destroyed || !device || typeof device.createTexture !== 'function') {
        return null;
      }
      if (isNonProxyableFormat(textureFormat)) {
        return null;
      }
      if (
        typeof width !== 'number' ||
        typeof height !== 'number' ||
        !Number.isFinite(width) ||
        !Number.isFinite(height) ||
        width < 1 ||
        height < 1
      ) {
        return null;
      }
      const normW = Math.floor(width);
      const normH = Math.floor(height);
      const normSlot =
        typeof slotIndex === 'number' && Number.isFinite(slotIndex) && slotIndex >= 0
          ? Math.floor(slotIndex)
          : 0;
      const maxDim =
        device.limits &&
        typeof device.limits.maxTextureDimension2D === 'number' &&
        Number.isFinite(device.limits.maxTextureDimension2D) &&
        device.limits.maxTextureDimension2D >= 1
          ? Math.floor(device.limits.maxTextureDimension2D)
          : null;
      if (maxDim !== null && (normW > maxDim || normH > maxDim)) {
        return null;
      }

      if (this._device !== device) {
        if (this._device !== null) {
          this._deviceLostGeneration += 1;
          this.clear();
        }
        this._device = device;
        this._hookedDevice = null;
        this._hookDeviceLost(device);
      }

      const effViewFmt = viewFormat || textureFormat;
      const cache = this._cache;
      const len = cache.length;
      for (let i = 0; i < len; i += 1) {
        const existing = cache[i];
        if (
          existing.slotIndex === normSlot &&
          existing.width === normW &&
          existing.height === normH &&
          existing.format === textureFormat &&
          existing.viewFormat === effViewFmt
        ) {
          if (
            existing.texture &&
            existing.texture.destroyed !== true &&
            existing.view &&
            existing.view.destroyed !== true
          ) {
            if (i > 0) {
              for (let j = i; j > 0; j -= 1) {
                cache[j] = cache[j - 1];
              }
              cache[0] = existing;
            }
            this._stats.cacheHits += 1;
            return existing;
          }
          // Entry's GPU texture/view was destroyed externally: evict and recreate below.
          for (let j = i; j < len - 1; j += 1) {
            cache[j] = cache[j + 1];
          }
          cache.length = len - 1;
          this._scrubTextureFromCopyScratch(existing.texture);
          destroyTextureQuietly(existing.texture, this._retireTexture);
          break;
        }
      }

      while (cache.length >= this._maxEntries) {
        const oldest = cache.pop();
        if (oldest && oldest.texture) {
          this._scrubTextureFromCopyScratch(oldest.texture);
          destroyTextureQuietly(oldest.texture, this._retireTexture);
        }
        this._stats.evictions += 1;
      }

      const texDesc = {
        size: { width: normW, height: normH, depthOrArrayLayers: 1 },
        format: textureFormat,
        dimension: '2d',
        sampleCount: 1,
        mipLevelCount: 1,
        usage: PROXY_TEXTURE_USAGE,
      };
      if (effViewFmt && effViewFmt !== textureFormat) {
        texDesc.viewFormats = [effViewFmt];
      }

      let texture = null;
      let view = null;
      try {
        texture = device.createTexture(texDesc);
        if (!texture || typeof texture.createView !== 'function') {
          destroyTextureQuietly(texture, this._retireTexture);
          return null;
        }
        view = texture.createView({
          format: effViewFmt,
          dimension: '2d',
          baseMipLevel: 0,
          mipLevelCount: 1,
          baseArrayLayer: 0,
          arrayLayerCount: 1,
        });
      } catch (_) {
        destroyTextureQuietly(texture, this._retireTexture);
        return null;
      }
      if (!view) {
        destroyTextureQuietly(texture, this._retireTexture);
        return null;
      }

      const entry = {
        slotIndex: normSlot,
        texture,
        view,
        width: normW,
        height: normH,
        format: textureFormat,
        viewFormat: effViewFmt,
      };
      const curLen = cache.length;
      cache.push(entry);
      for (let j = curLen; j > 0; j -= 1) {
        cache[j] = cache[j - 1];
      }
      cache[0] = entry;
      this._stats.proxiesCreated += 1;
      return entry;
    }

    /**
     * Plans and prepares proxy attachments for `descriptor` before `encoder.beginRenderPass`.
     * Mutates `descriptor.colorAttachments` (and optional `colorSizesOut`) in place when a proxy
     * plan succeeds, emits pre-copies onto `encoder` for `loadOp === 'load'` slots, and returns
     * `{ proxies, passSize, renderArea, proxiedCount }` or `null`.
     */
    preparePassProxies(
      device,
      encoder,
      descriptor,
      colorSlots,
      depthStencilSize,
      colorSizesOut = null,
      depthSampleCount = null
    ) {
      if (
        this._destroyed ||
        !device ||
        !encoder ||
        !descriptor ||
        !Array.isArray(descriptor.colorAttachments)
      ) {
        return null;
      }
      if (typeof encoder.copyTextureToTexture !== 'function') {
        return null;
      }
      const plan = planAttachmentProxies(
        colorSlots,
        depthStencilSize,
        depthSampleCount,
        this._planScratch
      );
      if (!plan) {
        return null;
      }

      const passW = plan.passSize.width;
      const passH = plan.passSize.height;
      const slots = plan.slots;
      let preparedCount = 0;

      try {
        // Acquire all proxy textures first so a creation failure never leaves partial mutations.
        for (let i = 0; i < slots.length; i += 1) {
          const s = slots[i];
          if (!s) continue;
          const proxyEntry = this.acquireProxy(
            device,
            s.textureFormat,
            s.viewFormat,
            s.slotIndex,
            passW,
            passH
          );
          if (!proxyEntry) {
            return null;
          }
          const prep = this._preparedScratch[preparedCount];
          prep.slotIndex = s.slotIndex;
          prep.proxyTexture = proxyEntry.texture;
          prep.proxyView = proxyEntry.view;
          prep.realTexture = s.texture;
          prep.mipLevel = s.mipLevel;
          prep.arrayLayer = s.arrayLayer;
          prep.width = s.copyWidth;
          prep.height = s.copyHeight;
          prep.loadOp = s.loadOp;
          prep.store = s.storeOp !== 'discard';
          preparedCount += 1;
        }

        if (preparedCount === 0) {
          return null;
        }

        // Emit all pre-copies before mutating descriptor.colorAttachments / colorSizesOut so any
        // copy failure leaves the caller's descriptor completely unmodified.
        let preCopiesDone = 0;
        for (let i = 0; i < preparedCount; i += 1) {
          const p = this._preparedScratch[i];
          if (p.loadOp !== 'clear') {
            try {
              const ok = emitProxyCopy(
                encoder,
                p.realTexture,
                p.mipLevel,
                p.arrayLayer,
                p.proxyTexture,
                0,
                0,
                p.width,
                p.height,
                this._preCopyScratch[p.slotIndex]
              );
              if (!ok) {
                return null;
              }
              preCopiesDone += 1;
            } catch (_) {
              return null;
            }
          }
        }
        this._stats.preCopies += preCopiesDone;

        const activeProxies = this._activeProxiesScratch;
        activeProxies.length = preparedCount;
        for (let i = 0; i < preparedCount; i += 1) {
          const p = this._preparedScratch[i];
          const origAtt = descriptor.colorAttachments[p.slotIndex];
          const nextLoadOp = p.loadOp === 'clear' ? 'clear' : 'load';
          const nextStoreOp = p.store ? 'store' : 'discard';
          if (origAtt && typeof origAtt === 'object' && !Object.isFrozen(origAtt)) {
            origAtt.view = p.proxyView;
            origAtt.loadOp = nextLoadOp;
            origAtt.storeOp = nextStoreOp;
            if (nextLoadOp !== 'clear' && origAtt.clearValue !== undefined) {
              origAtt.clearValue = undefined;
            }
          } else {
            const nextAtt = {
              view: p.proxyView,
              loadOp: nextLoadOp,
              storeOp: nextStoreOp,
            };
            if (nextLoadOp === 'clear' && origAtt && origAtt.clearValue !== undefined) {
              nextAtt.clearValue = origAtt.clearValue;
            }
            descriptor.colorAttachments[p.slotIndex] = nextAtt;
          }
          if (Array.isArray(colorSizesOut) && p.slotIndex < colorSizesOut.length) {
            const szSlot = colorSizesOut[p.slotIndex];
            if (szSlot && typeof szSlot === 'object') {
              szSlot.width = passW;
              szSlot.height = passH;
            } else {
              colorSizesOut[p.slotIndex] = { width: passW, height: passH };
            }
          }
          const activeSlot = this._activeProxiesPool[i];
          activeSlot.slotIndex = p.slotIndex;
          activeSlot.proxyTexture = p.proxyTexture;
          activeSlot.realTexture = p.realTexture;
          activeSlot.mipLevel = p.mipLevel;
          activeSlot.arrayLayer = p.arrayLayer;
          activeSlot.width = p.width;
          activeSlot.height = p.height;
          activeSlot.store = p.store;
          activeProxies[i] = activeSlot;
        }

        this._stats.passesProxied += 1;
        const result = this._prepareResultScratch;
        result.proxies = activeProxies;
        result.passSize = plan.passSize;
        result.renderArea = plan.renderArea;
        result.proxiedCount = preparedCount;
        return result;
      } finally {
        this._clearTemporaryPlanRefs();
      }
    }

    /**
     * Copies every stored proxy attachment's intersection rect back into its original color
     * texture after the render pass ends (`EndRenderPass`).
     */
    flushPassProxies(encoder, activeProxies) {
      if (!encoder || !Array.isArray(activeProxies) || activeProxies.length === 0) {
        return 0;
      }
      const isOwnedScratch = activeProxies === this._activeProxiesScratch;
      let copied = 0;
      const len = activeProxies.length;
      for (let i = 0; i < len; i += 1) {
        const p = activeProxies[i];
        if (!p) continue;
        if (p.store) {
          const scratchIdx =
            typeof p.slotIndex === 'number' &&
            p.slotIndex >= 0 &&
            p.slotIndex < MAX_COLOR_ATTACHMENTS
              ? p.slotIndex
              : i < MAX_COLOR_ATTACHMENTS
                ? i
                : 0;
          try {
            if (
              emitProxyCopy(
                encoder,
                p.proxyTexture,
                0,
                0,
                p.realTexture,
                p.mipLevel,
                p.arrayLayer,
                p.width,
                p.height,
                this._postCopyScratch[scratchIdx]
              )
            ) {
              copied += 1;
              this._stats.postCopies += 1;
            }
          } catch (_) {
            // Non-fatal on lost/mock device; keep flushing remaining proxies.
          }
        }
        if (isOwnedScratch) {
          p.proxyTexture = null;
          p.realTexture = null;
        }
      }
      if (isOwnedScratch) {
        activeProxies.length = 0;
        this._prepareResultScratch.proxiedCount = 0;
      }
      return copied;
    }

    clear() {
      const cache = this._cache;
      for (let i = 0; i < cache.length; i += 1) {
        const entry = cache[i];
        cache[i] = null;
        if (entry && entry.texture) {
          destroyTextureQuietly(entry.texture, this._retireTexture);
        }
      }
      cache.length = 0;
      this._clearScratchRefs();
    }

    /**
     * Flush cached proxy textures on swapchain / output resolution change.
     */
    resize() {
      this.clear();
    }

    reset() {
      this.clear();
    }

    onDeviceLost() {
      this._deviceLostGeneration += 1;
      this._device = null;
      this._hookedDevice = null;
      this.clear();
    }

    destroy() {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      this._deviceLostGeneration += 1;
      this._device = null;
      this._hookedDevice = null;
      this.clear();
    }

    dispose() {
      this.destroy();
    }
  }

  const exportedApi = Object.freeze({
    DEFAULT_MAX_PROXY_TEXTURES,
    PROXY_TEXTURE_USAGE,
    planAttachmentProxies,
    AttachmentProxyPlanner,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6AttachmentProxyPlanner = exportedApi;
  } else if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6AttachmentProxyPlanner = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
