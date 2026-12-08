'use strict';

// Lazy texture-twin refresh (#2419). On by default; `?twinLazy=0` (worker option `twinLazy: false`)
// keeps the eager refresh.
//
// A twin (wgpu_texture_twins.js) is a sampleable copy of a texture WebGPU cannot bind as the shader
// expects (depth / stencil / r32uint / norm16 sources). Writes mark the twin dirty; the eager mode
// refreshes every dirty twin with a fullscreen copy pass at the next render or compute pass begin,
// read or not. After world entry that is ~60% of all API render passes: a depth target written by
// a guest pass that is split ten times gets ten copies before anything samples it.
//
// Lazy mode refreshes a twin only when a draw or dispatch is about to read it:
// - pass begin: nothing is copied, except twins learned as hazards (below). Dirty twins are stamped
//   with the pass serial and their write generation instead.
// - draw / dispatch (wgpu_pass_alias_reopen_ops.js, the same choke points as the alias checks): when
//   a bound group holds a twin view that is stale since before this pass, the pass is ended, the
//   twins are copied and the pass is reopened with load ops. Writes in between coalesce into one copy;
//   a twin overwritten before anyone reads it is never copied.
// - hazard: the source is written in the same pass that samples the twin. The eager mode gives that
//   draw the source as of the pass begin. A twin that was clean at the begin still holds exactly
//   that, so it is left alone. A twin that was already stale cannot get it back: it is copied
//   mid-pass once, re-marked dirty, and from then on refreshed at every pass begin (eager mode).
// - 3D twins (volumes): writes mark single slices dirty (dirtyState in wgpu_texture_twins_refresh.js),
//   so a read copies only the slices written since the last copy. The eager copy draws one render pass
//   per slice; here a twin whose format can be a storage texture gets STORAGE_BINDING at creation and
//   its dirty slices (one dispatch per contiguous run) are copied in ONE compute pass. Other formats
//   keep the per-slice passes. Same hazard rules as 2D: they are decided per twin, not per slice.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6WgpuTwinLazyRefresh) and Node CommonJS.
(function initPlayGta6WgpuTwinLazyRefresh(root) {
  /** `twinLazy` option / query value -> on (true) or off. Unset is on; only an explicit 0 / false / off turns it off. */
  function resolveTwinLazy(value) {
    return !(value === false || value === 0 || value === '0' || value === 'false' || value === 'off');
  }

  function isDepthMapKind(kind) {
    return kind === 'depth' || kind === 'float-depth';
  }

  const GPU_TEXTURE_USAGE_STORAGE_BINDING = 0x08;
  const GPU_BUFFER_USAGE_UNIFORM = 0x40;
  const GPU_SHADER_STAGE_COMPUTE = 0x4;
  // Core WebGPU storage formats among the 3D twin formats (r16float / rg16float need an extra feature).
  const VOLUME_STORAGE_FORMATS = new Set(['r32float', 'rg32float', 'rgba32float', 'rgba16float']);

  function isVolumeCopyKind(kind) {
    return kind === 'norm16' || kind === 'uint32-float';
  }

  /** STORAGE_BINDING for 3D twins the single-dispatch copy can write (TextureTwinManager.extraTwinUsage). */
  function volumeTwinUsage(kind, geom, twinFormat) {
    return geom && geom.dimension === '3d' && isVolumeCopyKind(kind) && VOLUME_STORAGE_FORMATS.has(twinFormat)
      ? GPU_TEXTURE_USAGE_STORAGE_BINDING
      : 0;
  }

  /** Same per-texel conversion as the 3D copy fragment shaders in wgpu_texture_twins.js, as one dispatch. */
  function volumeCopyWgsl(isUint, twinFormat) {
    return (
      '@group(0) @binding(0) var src: texture_3d<' + (isUint ? 'u32' : 'f32') + '>;\n' +
      '@group(0) @binding(1) var dst: texture_storage_3d<' + twinFormat + ', write>;\n' +
      '@group(0) @binding(2) var<uniform> base: vec4u;\n' +
      '@compute @workgroup_size(8, 8, 1) fn cs(@builtin(global_invocation_id) g: vec3u) {\n' +
      '  let p = vec3u(g.xy, g.z + base.x);\n' +
      '  if (any(p >= textureDimensions(dst))) { return; }\n' +
      (isUint
        ? '  textureStore(dst, p, vec4f(bitcast<f32>(textureLoad(src, p, 0).x), 0.0, 0.0, 1.0));\n'
        : '  textureStore(dst, p, textureLoad(src, p, 0));\n') +
      '}\n'
    );
  }

  function refreshMod() {
    return root ? root.PlayGta6WgpuTextureTwinsRefresh || null : null;
  }

  function volumeMipSlices(entry, m) {
    return Math.max(1, entry.depthOrArrayLayers >>> m);
  }

  class LazyTwinRefresh {
    constructor(twins) {
      this.twins = twins;
      this.serial = 0;
      this._viewToEntry = new WeakMap();
      this._pending = [];
      this._checkedBgGen = -1;
      this._checkedSerial = -1;
      this._checkedGroups = 0;
      this._volumePipelines = new Map(); // `${kind}|${twinFormat}` -> { pipeline, bgl } (null: unusable)
      this._volumeBaseBuffers = new Map(); // first slice -> 16-byte uniform buffer
      this.betweenFn = (encoder) => {
        this.refreshPending(encoder);
        return true;
      };
      this.stats = {
        passBegins: 0,
        skippedRefreshes: 0,
        readRefreshes: 0,
        eagerRefreshes: 0,
        coalescedWrites: 0,
        readSplits: 0,
        hazardsKept: 0,
        hazardsLearned: 0,
        unservedReads: 0,
        // 3D twins
        volumeSlicesWritten: 0,
        volumeSlicesRefreshed: 0,
        volumeSlicesSkipped: 0,
        volumeCopies: 0,
        volumeSlicePasses: 0,
      };
    }

    /** Remembers which twin entry a view handed out by getOrCreateTwinView belongs to. */
    noteTwinView(texId, view) {
      if (!view || typeof view !== 'object') return;
      const tw = this.twins;
      const a = tw._depthTwinSources.get(texId);
      const b = tw._normTwinSources.get(texId);
      const entry = a && a.views.some((v) => v.view === view) ? a : b && b.views.some((v) => v.view === view) ? b : null;
      if (entry) this._viewToEntry.set(view, entry);
    }

    _dirtyIds(entry) {
      return isDepthMapKind(entry.kind) ? this.twins._dirtyDepthIds : this.twins._dirtyNormIds;
    }

    _clearDirty(entry) {
      const tw = this.twins;
      entry.dirty = false;
      if (this._dirtyIds(entry).delete(entry.texId)) tw._dirtyCount = Math.max(0, tw._dirtyCount - 1);
    }

    /** Slices of a 3D twin written since its last copy (`mipLevel` null: the whole volume). */
    noteVolumeWrite(entry, mipLevel, baseLayer, layerCount) {
      if (typeof mipLevel !== 'number' || !(mipLevel >= 0) || mipLevel >= entry.mipLevelCount) {
        this.stats.volumeSlicesWritten += entry.depthOrArrayLayers;
        return;
      }
      const slices = volumeMipSlices(entry, Math.floor(mipLevel));
      const base = typeof baseLayer === 'number' && baseLayer >= 0 ? Math.floor(baseLayer) : 0;
      const count = typeof layerCount === 'number' && layerCount >= 1 ? Math.floor(layerCount) : 1;
      this.stats.volumeSlicesWritten += Math.max(0, Math.min(slices, base + count) - base);
    }

    /** Dirty slices of a 3D twin as contiguous runs: `spans` = [mip, first, count, ...]. */
    _volumeSpans(entry) {
      const rm = refreshMod();
      const state = rm ? entry.dirtyState : null;
      const spans = [];
      let dirty = 0;
      let total = 0;
      for (let m = 0; m < entry.mipLevelCount; m += 1) {
        const slices = volumeMipSlices(entry, m);
        total += slices;
        if (state && !rm.isMipDirty(state, m)) continue;
        let run = -1;
        for (let l = 0; l <= slices; l += 1) {
          const isDirty = l < slices && (!state || rm.isSubresourceDirty(state, m, l));
          if (isDirty && run < 0) run = l;
          if (!isDirty && run >= 0) {
            spans.push(m, run, l - run);
            dirty += l - run;
            run = -1;
          }
        }
      }
      return { spans, dirty, total };
    }

    _volumePipeline(entry) {
      const key = `${entry.kind}|${entry.twinFormat}`;
      if (this._volumePipelines.has(key)) return this._volumePipelines.get(key);
      const dev = this.twins._device;
      const isUint = entry.kind === 'uint32-float';
      const stage = GPU_SHADER_STAGE_COMPUTE;
      let rec = null;
      try {
        const bgl = dev.createBindGroupLayout({
          label: `playgta6-twin-volume-bgl-${key}`,
          entries: [
            { binding: 0, visibility: stage, texture: { sampleType: isUint ? 'uint' : 'unfilterable-float', viewDimension: '3d' } },
            { binding: 1, visibility: stage, storageTexture: { access: 'write-only', format: entry.twinFormat, viewDimension: '3d' } },
            { binding: 2, visibility: stage, buffer: { type: 'uniform' } },
          ],
        });
        const module = dev.createShaderModule({ label: `playgta6-twin-volume-copy-${key}`, code: volumeCopyWgsl(isUint, entry.twinFormat) });
        const layout = dev.createPipelineLayout({ bindGroupLayouts: [bgl] });
        const pipeline = dev.createComputePipeline({ label: `playgta6-twin-volume-${key}`, layout, compute: { module, entryPoint: 'cs' } });
        if (bgl && pipeline) rec = { pipeline, bgl };
      } catch (_) {
        rec = null;
      }
      this._volumePipelines.set(key, rec);
      return rec;
    }

    _volumeBaseBuffer(lo) {
      let buf = this._volumeBaseBuffers.get(lo);
      if (!buf) {
        buf = this.twins._device.createBuffer({ label: `playgta6-twin-volume-base-${lo}`, size: 16, usage: GPU_BUFFER_USAGE_UNIFORM, mappedAtCreation: true });
        new Uint32Array(buf.getMappedRange()).set([lo, 0, 0, 0]);
        buf.unmap();
        this._volumeBaseBuffers.set(lo, buf);
      }
      return buf;
    }

    /** Bind group for (mip, first slice), cached on the entry (it owns fixed source / twin textures). */
    _volumeBindGroup(entry, rec, m, lo) {
      const slots = entry.volumeSlots || (entry.volumeSlots = new Map());
      const key = m * 65536 + lo;
      const hit = slots.get(key);
      if (hit && hit.bgl === rec.bgl) return hit.bg;
      const bg = this.twins._device.createBindGroup({
        layout: rec.bgl,
        entries: [
          { binding: 0, resource: entry.sourceTexture.createView({ dimension: '3d', baseMipLevel: m, mipLevelCount: 1 }) },
          { binding: 1, resource: entry.twinTexture.createView({ dimension: '3d', format: entry.twinFormat, baseMipLevel: m, mipLevelCount: 1 }) },
          { binding: 2, resource: { buffer: this._volumeBaseBuffer(lo) } },
        ],
      });
      slots.set(key, { bgl: rec.bgl, bg });
      return bg;
    }

    /**
     * All dirty slices of a 3D twin in one compute pass, one dispatch per run. False (nothing encoded)
     * when the twin cannot take that path; the caller then draws the per-slice passes.
     */
    _copyVolume(encoder, entry, vol) {
      const tw = this.twins;
      const dev = tw._device;
      const rm = refreshMod();
      if (!rm || !isVolumeCopyKind(entry.kind) || vol.spans.length === 0) return false;
      if (!entry.twinTexture || ((entry.twinTexture.usage >>> 0) & GPU_TEXTURE_USAGE_STORAGE_BINDING) === 0) return false;
      if (!entry.sourceTexture || entry.sourceTexture.destroyed === true || entry.twinTexture.destroyed === true) return false;
      if (typeof encoder.beginComputePass !== 'function' || typeof dev.createComputePipeline !== 'function') return false;
      const rec = this._volumePipeline(entry);
      if (!rec) return false;
      const spans = vol.spans;
      const groups = [];
      try {
        for (let i = 0; i < spans.length; i += 3) groups.push(this._volumeBindGroup(entry, rec, spans[i], spans[i + 1]));
      } catch (_) {
        return false;
      }
      const pass = encoder.beginComputePass({ label: 'playgta6-twin-volume-copy' });
      pass.setPipeline(rec.pipeline);
      for (let i = 0; i < spans.length; i += 3) {
        const m = spans[i];
        pass.setBindGroup(0, groups[i / 3]);
        pass.dispatchWorkgroups(
          Math.ceil(Math.max(1, entry.width >>> m) / 8),
          Math.ceil(Math.max(1, entry.height >>> m) / 8),
          spans[i + 2]
        );
      }
      pass.end();
      entry.twinGen = entry.writeGen;
      entry.dirty = false;
      rm.clearDirtySubresources(entry.dirtyState || null);
      tw._stats[entry.kind === 'uint32-float' ? 'uint32FloatTwinCopies' : 'norm16TwinCopies'] += 1;
      tw._stats.subresourcesRefreshed += vol.dirty;
      tw._stats.subresourcesSkipped += vol.total - vol.dirty;
      this.stats.volumeCopies += 1;
      return true;
    }

    /** One twin copy now (outside any pass). Same per-kind refresh as refreshPendingTwins. */
    _refresh(encoder, entry) {
      const tw = this.twins;
      const pending = entry.writeGen - entry.twinGen;
      const vol = entry.dimension === '3d' && entry.twinGen !== entry.writeGen ? this._volumeSpans(entry) : null;
      let copied = false;
      let oneDispatch = false;
      try {
        if (vol && this._copyVolume(encoder, entry, vol)) copied = oneDispatch = true;
        else if (entry.kind === 'float-depth') copied = tw._refreshFloatDepthEntry(encoder, entry);
        else if (entry.kind === 'depth') copied = tw._refreshDepthEntry(encoder, entry);
        else if (entry.kind === 'uint32-float') copied = tw._refreshUint32FloatEntry(encoder, entry);
        else if (entry.kind === 'stencil-float') copied = tw._refreshStencilFloatEntry(encoder, entry);
        else copied = tw._refreshNormEntry(encoder, entry);
      } catch (_) {
        copied = false;
      }
      if (vol && copied) {
        if (!oneDispatch) this.stats.volumeSlicePasses += vol.dirty;
        this.stats.volumeSlicesRefreshed += vol.dirty;
        this.stats.volumeSlicesSkipped += vol.total - vol.dirty;
      }
      this._clearDirty(entry);
      if (copied && pending > 1) this.stats.coalescedWrites += pending - 1;
      // The twin now holds what the eager mode would have copied at this pass begin.
      entry.lazyBeginSerial = -1;
      return copied;
    }

    _canEncode(encoder) {
      const tw = this.twins;
      return Boolean(
        !tw._destroyed &&
          tw._device &&
          typeof tw._device.createBindGroup === 'function' &&
          encoder &&
          typeof encoder.beginRenderPass === 'function'
      );
    }

    _beginSet(encoder, ids, map) {
      const tw = this.twins;
      let refreshed = 0;
      for (const texId of ids) {
        const entry = map.get(texId);
        if (!entry || entry.destroyed || !entry.dirty) {
          if (ids.delete(texId)) tw._dirtyCount = Math.max(0, tw._dirtyCount - 1);
          continue;
        }
        if (entry.sourceTexture && entry.sourceTexture.destroyed === true) {
          map.delete(texId);
          tw._destroyEntry(entry, false);
          continue;
        }
        if (entry.lazyEager === true) {
          if (this._refresh(encoder, entry)) {
            refreshed += 1;
            this.stats.eagerRefreshes += 1;
          }
          continue;
        }
        entry.lazyBeginSerial = this.serial;
        entry.lazyBeginGen = entry.writeGen;
        this.stats.skippedRefreshes += 1;
      }
      return refreshed;
    }

    /** Replaces refreshPendingTwins at every pass begin (before the pass marks its attachments). */
    onPassBegin(encoder) {
      const tw = this.twins;
      this.serial += 1;
      this.stats.passBegins += 1;
      if (tw._dirtyCount === 0 || !this._canEncode(encoder)) return 0;
      let refreshed = 0;
      if (tw._dirtyDepthIds.size > 0) refreshed += this._beginSet(encoder, tw._dirtyDepthIds, tw._depthTwinSources);
      if (tw._dirtyNormIds.size > 0) refreshed += this._beginSet(encoder, tw._dirtyNormIds, tw._normTwinSources);
      return refreshed;
    }

    _entryForResource(res) {
      if (!res || typeof res !== 'object') return null;
      const entry = this._viewToEntry.get(res);
      return entry && !entry.destroyed ? entry : null;
    }

    /**
     * Checks the twins read through the bound groups `descs[0..groupCount)` of the open pass.
     * Returns true when some need a copy before the next draw / dispatch; they are queued for
     * `betweenFn` (call it between ending and reopening the pass). Hazards are decided here.
     */
    needsReadRefresh(ps, descs, groupCount) {
      const pend = this._pending;
      pend.length = 0;
      if (this.twins._dirtyCount === 0 || !descs) return false;
      const bgGen = ps && typeof ps.bindGroupStateGen === 'number' ? ps.bindGroupStateGen : -1;
      const limit = Math.min(groupCount, descs.length);
      if (
        bgGen >= 0 &&
        bgGen === this._checkedBgGen &&
        this.serial === this._checkedSerial &&
        limit <= this._checkedGroups
      ) {
        return false;
      }
      for (let g = 0; g < limit; g += 1) {
        const d = descs[g];
        const list = d ? (Array.isArray(d.entries) ? d.entries : Array.isArray(d.resources) ? d.resources : null) : null;
        if (!list) continue;
        for (let i = 0; i < list.length; i += 1) {
          const e = list[i];
          if (!e || e.isDummy === true || e.entryUsedDummy === true) continue;
          const entry = this._entryForResource(e.boundResource) || this._entryForResource(e.resource);
          if (!entry || !entry.dirty || entry.twinGen === entry.writeGen || pend.includes(entry)) continue;
          if (entry.lazyBeginSerial !== this.serial && !(entry.lazyBeginSerial === undefined && entry.twinGen === 0)) {
            // Clean at this pass begin; only this pass wrote the source since. The twin holds the
            // pass-begin contents, exactly what the eager mode gives this draw.
            this.stats.hazardsKept += 1;
            continue;
          }
          pend.push(entry);
        }
      }
      if (pend.length === 0) {
        this._checkedBgGen = bgGen;
        this._checkedSerial = this.serial;
        this._checkedGroups = limit;
        return false;
      }
      this._checkedBgGen = -1;
      this._checkedGroups = 0;
      return true;
    }

    /** Copies the queued twins; the caller has ended the pass and reopens it afterwards. */
    refreshPending(encoder) {
      const pend = this._pending;
      if (pend.length === 0) return 0;
      let refreshed = 0;
      const canEncode = this._canEncode(encoder);
      for (let i = 0; i < pend.length; i += 1) {
        const entry = pend[i];
        if (!canEncode || entry.destroyed) continue;
        // Written in this pass on top of a stale twin: the pass-begin contents are gone (hazard).
        const writtenThisPass = entry.writeGen !== entry.lazyBeginGen;
        if (this._refresh(encoder, entry)) {
          refreshed += 1;
          this.stats.readRefreshes += 1;
        }
        if (writtenThisPass) {
          this.stats.hazardsLearned += 1;
          entry.lazyEager = true;
          // The rest of this pass still writes the source: keep the twin stale for later readers.
          entry.writeGen += 1;
          this.twins._markEntryDirty(entry);
        }
      }
      pend.length = 0;
      return refreshed;
    }

    /** The pass could not be reopened: the read goes ahead stale; refresh these eagerly from now on. */
    noteUnserved() {
      const pend = this._pending;
      for (let i = 0; i < pend.length; i += 1) pend[i].lazyEager = true;
      this.stats.unservedReads += pend.length;
      pend.length = 0;
    }

    getStats() {
      return { ...this.stats, serial: this.serial };
    }
  }

  /** Switches `processor._textureTwins` to lazy refresh; returns the LazyTwinRefresh, or null when off. */
  function installIfEnabled(processor, value) {
    if (!resolveTwinLazy(value) || !processor || typeof processor !== 'object') return null;
    const twins = processor._textureTwins;
    if (!twins || typeof twins.refreshPendingTwins !== 'function' || processor._twinLazyRefresh) return null;
    const lazy = new LazyTwinRefresh(twins);
    const getView = twins.getOrCreateTwinView;
    const getStats = twins.getStats;
    const markSub = twins._markEntrySubresourceDirty;
    const markAll = twins.markTextureWritten;
    twins.extraTwinUsage = volumeTwinUsage;
    twins._markEntrySubresourceDirty = function markEntrySubresourceDirtyLazy(entry, mipLevel, baseLayer, layerCount) {
      if (entry && !entry.destroyed && entry.dimension === '3d') lazy.noteVolumeWrite(entry, mipLevel, baseLayer, layerCount);
      return markSub.apply(this, arguments);
    };
    twins.markTextureWritten = function markTextureWrittenLazy(texId) {
      const entry = this._normTwinSources.get(texId);
      if (entry && !entry.destroyed && entry.dimension === '3d') lazy.noteVolumeWrite(entry, null);
      return markAll.apply(this, arguments);
    };
    twins.refreshPendingTwins = (encoder) => lazy.onPassBegin(encoder);
    twins.getOrCreateTwinView = function getOrCreateTwinViewLazy(texId) {
      const view = getView.apply(this, arguments);
      if (view) lazy.noteTwinView(texId, view);
      return view;
    };
    twins.getStats = function getStatsLazy() {
      const out = getStats.call(this);
      if (out) out.lazy = lazy.getStats();
      return out;
    };
    processor._twinLazyRefresh = lazy;
    return lazy;
  }

  const api = { resolveTwinLazy, LazyTwinRefresh, installIfEnabled, volumeTwinUsage, volumeCopyWgsl };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6WgpuTwinLazyRefresh = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
