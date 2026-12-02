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
        sz.width > 0 &&
        sz.height > 0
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
   */
  function planAttachmentProxies(colorSlots, depthStencilSize, depthSampleCount = null) {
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
    let slots = null;

    for (let i = 0; i < count; i += 1) {
      const c = colorSlots[i];
      if (!c || !isKnownSize(c)) continue;
      const cw = Math.floor(c.width);
      const ch = Math.floor(c.height);
      if (cw === passW && ch === passH) continue;
      if (!isSlotProxyable(c)) {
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
      if (!slots) slots = new Array(count).fill(null);
      slots[i] = {
        slotIndex: i,
        copyWidth: copyW,
        copyHeight: copyH,
        textureFormat: c.textureFormat || c.format,
        viewFormat: c.viewFormat || c.textureFormat || c.format,
        texture: c.texture,
        mipLevel: clampedMip,
        arrayLayer: clampedLayer,
        loadOp: c.loadOp === 'clear' ? 'clear' : 'load',
        storeOp: c.storeOp === 'discard' ? 'discard' : 'store',
      };
    }

    if (proxiedMask === 0) {
      return null;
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

  function emitProxyCopy(encoder, srcTex, srcMip, srcLayer, dstTex, dstMip, dstLayer, width, height) {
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
      this._cache = new Map();
      this._stats = {
        proxiesCreated: 0,
        cacheHits: 0,
        evictions: 0,
        passesProxied: 0,
        preCopies: 0,
        postCopies: 0,
      };
    }

    get cacheSize() {
      return this._cache.size;
    }

    get maxEntries() {
      return this._maxEntries;
    }

    getStats() {
      return {
        cacheSize: this._cache.size,
        maxEntries: this._maxEntries,
        proxiesCreated: this._stats.proxiesCreated,
        cacheHits: this._stats.cacheHits,
        evictions: this._stats.evictions,
        passesProxied: this._stats.passesProxied,
        preCopies: this._stats.preCopies,
        postCopies: this._stats.postCopies,
      };
    }

    acquireProxy(device, textureFormat, viewFormat, slotIndex, width, height) {
      if (!device || typeof device.createTexture !== 'function') {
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
      const maxDim =
        device.limits &&
        typeof device.limits.maxTextureDimension2D === 'number' &&
        Number.isFinite(device.limits.maxTextureDimension2D) &&
        device.limits.maxTextureDimension2D >= 1
          ? Math.floor(device.limits.maxTextureDimension2D)
          : null;
      if (maxDim !== null && (width > maxDim || height > maxDim)) {
        return null;
      }
      const effViewFmt = viewFormat || textureFormat;
      const key = `${width}x${height}:${textureFormat}:${effViewFmt}:${slotIndex}`;
      const existing = this._cache.get(key);
      if (existing) {
        if (
          existing.texture &&
          existing.texture.destroyed !== true &&
          existing.view &&
          existing.view.destroyed !== true
        ) {
          if (this._cache.size > 1) {
            this._cache.delete(key);
            this._cache.set(key, existing);
          }
          this._stats.cacheHits += 1;
          return existing;
        }
        this._cache.delete(key);
        destroyTextureQuietly(existing.texture, this._retireTexture);
      }

      while (this._cache.size >= this._maxEntries) {
        const oldestKey = this._cache.keys().next().value;
        if (oldestKey === undefined) break;
        const oldest = this._cache.get(oldestKey);
        this._cache.delete(oldestKey);
        if (oldest && oldest.texture) {
          destroyTextureQuietly(oldest.texture, this._retireTexture);
        }
        this._stats.evictions += 1;
      }

      const texDesc = {
        size: { width, height, depthOrArrayLayers: 1 },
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

      const entry = { key, texture, view, width, height, format: textureFormat, viewFormat: effViewFmt };
      this._cache.set(key, entry);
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
      if (!device || !encoder || !descriptor || !Array.isArray(descriptor.colorAttachments)) {
        return null;
      }
      if (typeof encoder.copyTextureToTexture !== 'function') {
        return null;
      }
      const plan = planAttachmentProxies(colorSlots, depthStencilSize, depthSampleCount);
      if (!plan) {
        return null;
      }

      const passW = plan.passSize.width;
      const passH = plan.passSize.height;
      const prepared = [];
      const slots = plan.slots;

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
        prepared.push({
          slotIndex: s.slotIndex,
          proxyTexture: proxyEntry.texture,
          proxyView: proxyEntry.view,
          realTexture: s.texture,
          mipLevel: s.mipLevel,
          arrayLayer: s.arrayLayer,
          width: s.copyWidth,
          height: s.copyHeight,
          loadOp: s.loadOp,
          store: s.storeOp !== 'discard',
        });
      }

      if (prepared.length === 0) {
        return null;
      }

      // Emit all pre-copies before mutating descriptor.colorAttachments / colorSizesOut so any
      // copy failure leaves the caller's descriptor completely unmodified.
      let preCopiesDone = 0;
      for (let i = 0; i < prepared.length; i += 1) {
        const p = prepared[i];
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
              p.height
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

      const activeProxies = new Array(prepared.length);
      for (let i = 0; i < prepared.length; i += 1) {
        const p = prepared[i];
        const origAtt = descriptor.colorAttachments[p.slotIndex];
        const nextAtt = {
          view: p.proxyView,
          loadOp: p.loadOp === 'clear' ? 'clear' : 'load',
          storeOp: p.store ? 'store' : 'discard',
        };
        if (nextAtt.loadOp === 'clear' && origAtt && origAtt.clearValue !== undefined) {
          nextAtt.clearValue = origAtt.clearValue;
        }
        descriptor.colorAttachments[p.slotIndex] = nextAtt;
        if (Array.isArray(colorSizesOut) && p.slotIndex < colorSizesOut.length) {
          const szSlot = colorSizesOut[p.slotIndex];
          if (szSlot && typeof szSlot === 'object') {
            szSlot.width = passW;
            szSlot.height = passH;
          } else {
            colorSizesOut[p.slotIndex] = { width: passW, height: passH };
          }
        }
        activeProxies[i] = {
          proxyTexture: p.proxyTexture,
          realTexture: p.realTexture,
          mipLevel: p.mipLevel,
          arrayLayer: p.arrayLayer,
          width: p.width,
          height: p.height,
          store: p.store,
        };
      }

      this._stats.passesProxied += 1;
      return {
        proxies: activeProxies,
        passSize: plan.passSize,
        renderArea: plan.renderArea,
        proxiedCount: activeProxies.length,
      };
    }

    /**
     * Copies every stored proxy attachment's intersection rect back into its original color
     * texture after the render pass ends (`EndRenderPass`).
     */
    flushPassProxies(encoder, activeProxies) {
      if (!encoder || !Array.isArray(activeProxies) || activeProxies.length === 0) {
        return 0;
      }
      let copied = 0;
      for (let i = 0; i < activeProxies.length; i += 1) {
        const p = activeProxies[i];
        if (!p || !p.store) continue;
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
              p.height
            )
          ) {
            copied += 1;
            this._stats.postCopies += 1;
          }
        } catch (_) {
          // Non-fatal on lost/mock device; keep flushing remaining proxies.
        }
      }
      return copied;
    }

    clear() {
      if (this._cache.size === 0) return;
      for (const entry of this._cache.values()) {
        if (entry && entry.texture) {
          destroyTextureQuietly(entry.texture, this._retireTexture);
        }
      }
      this._cache.clear();
    }

    reset() {
      this.clear();
    }

    onDeviceLost() {
      this.clear();
    }

    destroy() {
      this.clear();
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
