'use strict';

// Lazy texture-twin refresh (#2419). Opt-in: `?twinLazy=1`, worker option `twinLazy`.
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
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6WgpuTwinLazyRefresh) and Node CommonJS.
(function initPlayGta6WgpuTwinLazyRefresh(root) {
  /** `twinLazy` option / query value -> on (true) or off. */
  function resolveTwinLazy(value) {
    return value === true || value === 1 || value === '1' || value === 'true' || value === 'on';
  }

  function isDepthMapKind(kind) {
    return kind === 'depth' || kind === 'float-depth';
  }

  class LazyTwinRefresh {
    constructor(twins) {
      this.twins = twins;
      this.serial = 0;
      this._viewToEntry = new WeakMap();
      this._pending = [];
      this._checkedBgGen = -1;
      this._checkedSerial = -1;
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

    /** One twin copy now (outside any pass). Same per-kind refresh as refreshPendingTwins. */
    _refresh(encoder, entry) {
      const tw = this.twins;
      const pending = entry.writeGen - entry.twinGen;
      let copied = false;
      try {
        if (entry.kind === 'float-depth') copied = tw._refreshFloatDepthEntry(encoder, entry);
        else if (entry.kind === 'depth') copied = tw._refreshDepthEntry(encoder, entry);
        else if (entry.kind === 'uint32-float') copied = tw._refreshUint32FloatEntry(encoder, entry);
        else if (entry.kind === 'stencil-float') copied = tw._refreshStencilFloatEntry(encoder, entry);
        else copied = tw._refreshNormEntry(encoder, entry);
      } catch (_) {
        copied = false;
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
      if (bgGen >= 0 && bgGen === this._checkedBgGen && this.serial === this._checkedSerial) return false;
      const limit = Math.min(groupCount, descs.length);
      for (let g = 0; g < limit; g += 1) {
        const d = descs[g];
        const list = d ? (Array.isArray(d.entries) ? d.entries : Array.isArray(d.resources) ? d.resources : null) : null;
        if (!list) continue;
        for (let i = 0; i < list.length; i += 1) {
          const e = list[i];
          if (!e || e.isDummy === true || e.entryUsedDummy === true) continue;
          const entry = this._entryForResource(e.boundResource) || this._entryForResource(e.resource);
          if (!entry || !entry.dirty || entry.twinGen === entry.writeGen || pend.includes(entry)) continue;
          if (entry.lazyBeginSerial !== this.serial) {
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
        return false;
      }
      this._checkedBgGen = -1;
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

  const api = { resolveTwinLazy, LazyTwinRefresh, installIfEnabled };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6WgpuTwinLazyRefresh = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
