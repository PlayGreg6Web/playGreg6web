'use strict';

// Texture clean/dirty state & deferred pending-clear coverage tracker (#2530 + clear_model.h parity).
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6TextureClearTracker) and Node.js CommonJS (module.exports).
//
// Tracks which textures may contain non-zero texels since creation or last zero-clear:
//   - Freshly created WebGPU textures are spec-guaranteed zero-initialized.
//   - Textures without RENDER_ATTACHMENT or STORAGE_BINDING usage that have not been written by
//     WriteTexture / detile (DIRTY_BY.CPU_WRITE) or CopyTexture (DIRTY_BY.COPY_DST) skip redundant
//     ClearTexture completely (`clearSkippedClean` / `clearBytesSkipped`).
//   - Textures with RENDER_ATTACHMENT or STORAGE_BINDING usage are GPU-writable and never provably
//     clean (`DIRTY_BY.GPU_WRITABLE`).
//   - Deferred pending clears track per-subresource written coverage (matching
//     runtime/gpu/native_exec/clear_model.h) so a full-subresource WriteTexture elides the pending
//     clear on that subresource (or the entire texture) with zero GPU clear work.

(function (root) {
  const ZERO_COPY_ROW_ALIGN = 256;
  const DEFAULT_ZERO_BUFFER_BYTES = 4 * 1024 * 1024;
  const DEFAULT_MAX_TRACKED_TEXTURES = 16384;
  const DEFAULT_MAX_PENDING_CLEARS = 4096;
  const MAX_MIP_LEVEL_COUNT = 32;
  const MAX_ARRAY_LAYERS = 16384;
  const MAX_STATE_POOL_SIZE = 64;
  const MAX_PENDING_POOL_SIZE = 64;
  const MAX_POOLED_COVERED_LEN = 256;

  // WebGPU GPUTextureUsage flags matching runtime/abi/playgta6_abi.h & WebGPU spec.
  const TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10;
  const TEXTURE_USAGE_STORAGE_BINDING = 0x08;

  const DIRTY_BY = Object.freeze({
    NONE: 0,
    CPU_WRITE: 1,
    COPY_DST: 2,
    GPU_WRITABLE: 4,
  });

  // Result codes returned by noteWrite / noteWriteArgs (zero-alloc numeric return path).
  const WRITE_CLEAR_ACTION = Object.freeze({
    NO_PENDING: 0,
    ELIDED_PARTIAL: 1,
    ELIDED_ALL: 2,
    NEEDS_FLUSH: 3,
  });

  function mipLevelDim(base, mip) {
    return mip >= 32 ? 1 : Math.max(1, base >>> mip);
  }

  function roundUp(value, align) {
    if (align <= 1) return value;
    return Math.ceil(value / align) * align;
  }

  function isGpuWritableUsage(usage) {
    if (typeof usage !== 'number' || !Number.isFinite(usage)) {
      return false;
    }
    return (usage & (TEXTURE_USAGE_RENDER_ATTACHMENT | TEXTURE_USAGE_STORAGE_BINDING)) !== 0;
  }

  function normalizeDimension(dimension) {
    if (dimension === 2 || dimension === '3d' || dimension === '3D') {
      return '3d';
    }
    if (dimension === 0 || dimension === '1d' || dimension === '1D') {
      return '1d';
    }
    return '2d';
  }

  function isCubeDimensionHint(dimension) {
    return dimension === 'cube' || dimension === 'CUBE';
  }

  function normalizePositiveCap(value, fallback, name) {
    if (value === undefined || value === null) {
      return fallback;
    }
    if (!Number.isInteger(value) || value < 1) {
      throw new RangeError(`${name} must be a positive integer, got ${value}`);
    }
    return value;
  }

  /**
   * Per-texture deferred clear coverage model mirroring `runtime/gpu/native_exec/clear_model.h`.
   */
  class PendingTextureClear {
    /**
     * @param {{
     *   width?: number,
     *   height?: number,
     *   depthOrArrayLayers?: number,
     *   mipLevelCount?: number,
     *   dimension?: string | number,
     *   blockW?: number,
     *   blockH?: number,
     *   blockBytes?: number,
     *   info?: object | null,
     * }} [geometry]
     */
    constructor(geometry = null) {
      this.width = 1;
      this.height = 1;
      this.depthOrArrayLayers = 1;
      this.mipLevelCount = 1;
      this.dimension = '2d';
      this.blockW = 1;
      this.blockH = 1;
      this.blockBytes = 4;
      this.info = null;
      this._covered = new Uint32Array(1);
      this._subresourceCount = 1;
      this._remainingSubresources = 1;
      if (geometry && typeof geometry === 'object') {
        this.reset(geometry);
      }
    }

    reset(geometry) {
      const g = geometry && typeof geometry === 'object' ? geometry : {};
      this.dimension = normalizeDimension(g.dimension);
      const is1D = this.dimension === '1d';
      const defaultDepth = isCubeDimensionHint(g.dimension) ? 6 : 1;
      const rawDepth = g.depthOrArrayLayers !== undefined ? Number(g.depthOrArrayLayers) : defaultDepth;
      this.width = Math.max(1, Math.floor(Number(g.width) || 1));
      this.height = is1D ? 1 : Math.max(1, Math.floor(Number(g.height) || 1));
      this.depthOrArrayLayers = is1D
        ? 1
        : Math.min(MAX_ARRAY_LAYERS, Math.max(1, Math.floor(rawDepth || defaultDepth)));
      this.mipLevelCount = is1D
        ? 1
        : Math.min(MAX_MIP_LEVEL_COUNT, Math.max(1, Math.floor(Number(g.mipLevelCount) || 1)));
      this.blockW = Math.max(1, Math.floor(Number(g.blockW) || 1));
      this.blockH = Math.max(1, Math.floor(Number(g.blockH) || 1));
      this.blockBytes = Math.max(1, Math.floor(Number(g.blockBytes) || 4));
      this.info = g.info || null;

      const count = this.subresourceCount();
      this._subresourceCount = count;
      this._remainingSubresources = count;
      if (
        this._covered.length < count ||
        (this._covered.length > MAX_POOLED_COVERED_LEN && count <= MAX_POOLED_COVERED_LEN)
      ) {
        this._covered = new Uint32Array(count);
      } else {
        this._covered.fill(0, 0, count);
      }
      return this;
    }

    is3D() {
      return this.dimension === '3d';
    }

    subresourceCount() {
      return this.is3D() ? this.mipLevelCount : this.mipLevelCount * this.depthOrArrayLayers;
    }

    mipWidth(mip) {
      return roundUp(mipLevelDim(this.width, mip), this.blockW);
    }

    mipHeight(mip) {
      return this.dimension === '1d' ? 1 : roundUp(mipLevelDim(this.height, mip), this.blockH);
    }

    mipDepth(mip) {
      return this.is3D() ? mipLevelDim(this.depthOrArrayLayers, mip) : this.depthOrArrayLayers;
    }

    _extentOf(idx) {
      if (this.is3D()) {
        return this.mipDepth(idx);
      }
      return this.mipHeight(Math.floor(idx / this.depthOrArrayLayers));
    }

    /**
     * True while at least one subresource still requires zeroing (O(1), zero-alloc).
     */
    isPending() {
      return this._remainingSubresources > 0;
    }

    pendingSubresources() {
      return this._remainingSubresources;
    }

    /**
     * Record a write about to land on this texture.
     * Mirrors `PendingClear::note_write` in `clear_model.h`:
     * - Returns `true` when the write extends covered prefixes (or sits inside an already-covered
     *   prefix) so the pending clear will NOT overwrite it.
     * - Returns `false` when the write overlaps a still-pending region it cannot cover, meaning the
     *   caller must flush pending clears BEFORE executing this write.
     *
     * When `fullSubresourceOnly` is `true`, only writes covering the complete subresource extent
     * (full width + full height for 2D/1D, or full width + full height + full depth for 3D) elide
     * the pending clear; partial writes return `false` so the clear flushes first.
     *
     * @param {number} mip
     * @param {number} ox
     * @param {number} oy
     * @param {number} oz
     * @param {number} w
     * @param {number} h
     * @param {number} d
     * @param {boolean} [fullSubresourceOnly=false]
     * @returns {boolean}
     */
    noteWrite(mip, ox, oy, oz, w, h, d, fullSubresourceOnly = false) {
      if (
        !(mip >= 0 && mip < this.mipLevelCount) ||
        (mip | 0) !== mip ||
        !(w > 0 && h > 0 && d > 0)
      ) {
        return true;
      }
      if (
        !Number.isFinite(ox) ||
        !Number.isFinite(oy) ||
        !Number.isFinite(oz) ||
        !Number.isFinite(w) ||
        !Number.isFinite(h) ||
        !Number.isFinite(d) ||
        ox < 0 ||
        oy < 0 ||
        oz < 0
      ) {
        return false;
      }
      const bw = this.blockW;
      const bh = this.blockH;
      if ((bw > 1 && ox % bw !== 0) || (bh > 1 && oy % bh !== 0)) {
        return false;
      }
      const effW = bw > 1 ? roundUp(w, bw) : w;
      const effH = bh > 1 ? roundUp(h, bh) : h;
      const startZ = Math.floor(oz);
      const mw = this.mipWidth(mip);
      const mh = this.mipHeight(mip);
      const md = this.mipDepth(mip);
      const fullWidth = ox === 0 && effW >= mw;

      if (this.is3D()) {
        const cov = this._covered[mip];
        if (cov >= md) {
          return true;
        }
        const end = startZ + d;
        const fullSlice = fullWidth && oy === 0 && effH >= mh;
        if (fullSubresourceOnly) {
          if (fullSlice && startZ === 0 && end >= md) {
            this._covered[mip] = md;
            this._remainingSubresources -= 1;
            return true;
          }
          return false;
        }
        if (fullSlice && startZ <= cov) {
          const nextCov = Math.min(md, Math.max(cov, end));
          this._covered[mip] = nextCov;
          if (nextCov >= md) {
            this._remainingSubresources -= 1;
          }
          return true;
        }
        return end <= cov;
      }

      const layers = this.depthOrArrayLayers;
      const last = Math.min(layers, startZ + Math.ceil(d));
      if (fullSubresourceOnly) {
        const full2D = fullWidth && oy === 0 && effH >= mh;
        if (!full2D) {
          // If every targeted layer is already completely covered, no flush needed.
          for (let layer = startZ; layer < last; layer += 1) {
            if (this._covered[mip * layers + layer] < mh) {
              return false;
            }
          }
          return true;
        }
        for (let layer = startZ; layer < last; layer += 1) {
          const idx = mip * layers + layer;
          if (this._covered[idx] < mh) {
            this._covered[idx] = mh;
            this._remainingSubresources -= 1;
          }
        }
        return true;
      }

      let ok = true;
      for (let layer = startZ; layer < last; layer += 1) {
        const idx = mip * layers + layer;
        const cov = this._covered[idx];
        if (cov >= mh) {
          continue;
        }
        const end = oy + effH;
        if (fullWidth && oy <= cov) {
          const nextCov = Math.min(mh, Math.max(cov, end));
          this._covered[idx] = nextCov;
          if (nextCov >= mh) {
            this._remainingSubresources -= 1;
          }
        } else if (end > cov) {
          ok = false;
        }
      }
      return ok;
    }

    _emitSlices(copies, mip, startRow, firstSlice, count, mw, rows, bpr, cap, maxRequiredBytes) {
      if (rows <= 0 || count <= 0) {
        return maxRequiredBytes;
      }
      const sliceBytes = rows * bpr;
      if (sliceBytes <= cap) {
        const per = Math.max(1, Math.min(count, Math.floor(cap / sliceBytes)));
        for (let s = 0; s < count; s += per) {
          const n = Math.min(per, count - s);
          const copyBytes = sliceBytes * n;
          copies.push({
            mip,
            y: startRow * this.blockH,
            z: firstSlice + s,
            width: mw,
            height: rows * this.blockH,
            depth: n,
            bytesPerRow: bpr,
            rowsPerImage: rows,
            copyBytes,
          });
          if (copyBytes > maxRequiredBytes) {
            maxRequiredBytes = copyBytes;
          }
        }
        return maxRequiredBytes;
      }
      const perRows = Math.max(1, Math.floor(cap / bpr));
      for (let s = 0; s < count; s += 1) {
        for (let r = 0; r < rows; r += perRows) {
          const n = Math.min(perRows, rows - r);
          const copyBytes = n * bpr;
          copies.push({
            mip,
            y: (startRow + r) * this.blockH,
            z: firstSlice + s,
            width: mw,
            height: n * this.blockH,
            depth: 1,
            bytesPerRow: bpr,
            rowsPerImage: n,
            copyBytes,
          });
          if (copyBytes > maxRequiredBytes) {
            maxRequiredBytes = copyBytes;
          }
        }
      }
      return maxRequiredBytes;
    }

    /**
     * Plan GPU buffer-to-texture zero copies covering ONLY the still-pending (uncovered) portions.
     * Matches `PendingClear::zero_copies` in `clear_model.h` and `planClearTextureCopies` output
     * field names in `wgpu_staging_pool.js`.
     *
     * @param {number} [maxZeroBytes=4194304]
     * @returns {{ copies: Array<object>, maxRequiredBytes: number, widestRow: number }}
     */
    planZeroCopies(maxZeroBytes = DEFAULT_ZERO_BUFFER_BYTES) {
      if (this._remainingSubresources <= 0) {
        return { copies: [], maxRequiredBytes: 0, widestRow: ZERO_COPY_ROW_ALIGN };
      }
      const cap = Math.max(ZERO_COPY_ROW_ALIGN, Math.floor(Number(maxZeroBytes) || DEFAULT_ZERO_BUFFER_BYTES));
      const copies = [];
      let maxRequiredBytes = 0;
      let widestRow = ZERO_COPY_ROW_ALIGN;

      for (let m = 0; m < this.mipLevelCount; m += 1) {
        const mw = this.mipWidth(m);
        const mh = this.mipHeight(m);
        const bx = Math.ceil(mw / this.blockW);
        const tightRow = bx * this.blockBytes;
        const bpr = roundUp(tightRow, ZERO_COPY_ROW_ALIGN);
        if (bpr > widestRow) {
          widestRow = bpr;
        }
        if (bpr <= 0) {
          continue;
        }
        const effCap = Math.max(cap, bpr);
        const rowsFull = Math.ceil(mh / this.blockH);

        if (this.is3D()) {
          const md = this.mipDepth(m);
          const start = this._covered[m];
          if (start >= md) {
            continue;
          }
          if (effCap !== cap) {
            // Single row exceeds nominal cap; emit row-by-row for each remaining slice.
            for (let s = start; s < md; s += 1) {
              for (let r = 0; r < rowsFull; r += 1) {
                copies.push({
                  mip: m,
                  y: r * this.blockH,
                  z: s,
                  width: mw,
                  height: this.blockH,
                  depth: 1,
                  bytesPerRow: bpr,
                  rowsPerImage: 1,
                  copyBytes: bpr,
                });
                if (bpr > maxRequiredBytes) {
                  maxRequiredBytes = bpr;
                }
              }
            }
          } else {
            maxRequiredBytes = this._emitSlices(
              copies,
              m,
              0,
              start,
              md - start,
              mw,
              rowsFull,
              bpr,
              cap,
              maxRequiredBytes
            );
          }
          continue;
        }

        const layers = this.depthOrArrayLayers;
        let layer = 0;
        while (layer < layers) {
          const cov = this._covered[m * layers + layer];
          if (cov >= mh) {
            layer += 1;
            continue;
          }
          if (cov === 0) {
            let run = 1;
            while (layer + run < layers && this._covered[m * layers + layer + run] === 0) {
              run += 1;
            }
            if (effCap !== cap) {
              for (let s = 0; s < run; s += 1) {
                for (let r = 0; r < rowsFull; r += 1) {
                  copies.push({
                    mip: m,
                    y: r * this.blockH,
                    z: layer + s,
                    width: mw,
                    height: this.blockH,
                    depth: 1,
                    bytesPerRow: bpr,
                    rowsPerImage: 1,
                    copyBytes: bpr,
                  });
                  if (bpr > maxRequiredBytes) {
                    maxRequiredBytes = bpr;
                  }
                }
              }
            } else {
              maxRequiredBytes = this._emitSlices(
                copies,
                m,
                0,
                layer,
                run,
                mw,
                rowsFull,
                bpr,
                cap,
                maxRequiredBytes
              );
            }
            layer += run;
            continue;
          }
          const startRow = Math.floor(cov / this.blockH);
          const remainingRows = Math.max(0, rowsFull - startRow);
          if (effCap !== cap) {
            for (let r = 0; r < remainingRows; r += 1) {
              copies.push({
                mip: m,
                y: (startRow + r) * this.blockH,
                z: layer,
                width: mw,
                height: this.blockH,
                depth: 1,
                bytesPerRow: bpr,
                rowsPerImage: 1,
                copyBytes: bpr,
              });
              if (bpr > maxRequiredBytes) {
                maxRequiredBytes = bpr;
              }
            }
          } else {
            maxRequiredBytes = this._emitSlices(
              copies,
              m,
              startRow,
              layer,
              1,
              mw,
              remainingRows,
              bpr,
              cap,
              maxRequiredBytes
            );
          }
          layer += 1;
        }
      }

      return { copies, maxRequiredBytes, widestRow };
    }

    totalBytes() {
      let total = 0;
      for (let m = 0; m < this.mipLevelCount; m += 1) {
        const bx = Math.ceil(this.mipWidth(m) / this.blockW);
        const by = Math.ceil(this.mipHeight(m) / this.blockH);
        const d = this.mipDepth(m);
        total += bx * by * this.blockBytes * d;
      }
      return total;
    }

    widestRow() {
      const bx = Math.ceil(this.mipWidth(0) / this.blockW);
      return roundUp(bx * this.blockBytes, ZERO_COPY_ROW_ALIGN);
    }
  }

  function computeTightTextureBytes(info) {
    if (!info || typeof info !== 'object') {
      return 0;
    }
    const dim = normalizeDimension(info.dimension);
    const is1D = dim === '1d';
    const is3D = dim === '3d';
    const defaultDepth = isCubeDimensionHint(info.dimension) ? 6 : 1;
    const rawDepth = info.depthOrArrayLayers !== undefined ? Number(info.depthOrArrayLayers) : defaultDepth;
    const width = Math.max(1, Math.floor(Number(info.width) || 1));
    const height = is1D ? 1 : Math.max(1, Math.floor(Number(info.height) || 1));
    const depthOrLayers = is1D
      ? 1
      : Math.min(MAX_ARRAY_LAYERS, Math.max(1, Math.floor(rawDepth || defaultDepth)));
    const mips = is1D
      ? 1
      : Math.min(MAX_MIP_LEVEL_COUNT, Math.max(1, Math.floor(Number(info.mipLevelCount) || 1)));
    const blockW = Math.max(1, Math.floor(Number(info.blockW) || 1));
    const blockH = Math.max(1, Math.floor(Number(info.blockH) || 1));
    const blockBytes = Math.max(1, Math.floor(Number(info.blockBytes) || 4));
    let total = 0;
    for (let m = 0; m < mips; m += 1) {
      const mw = roundUp(mipLevelDim(width, m), blockW);
      const mh = is1D ? 1 : roundUp(mipLevelDim(height, m), blockH);
      const md = is3D ? mipLevelDim(depthOrLayers, m) : depthOrLayers;
      total += Math.ceil(mw / blockW) * Math.ceil(mh / blockH) * blockBytes * md;
    }
    return total;
  }

  /**
   * Tracks clean/dirty texture state and deferred pending clears across a WebGPU command stream.
   */
  class TextureClearTracker {
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : {};
      this._skipCleanClears = opts.skipCleanClears !== false;
      this._fullSubresourceElisionOnly = opts.fullSubresourceElisionOnly === true;
      const rawMaxTracked =
        opts.maxTrackedTextures !== undefined ? opts.maxTrackedTextures : opts.maxEntries;
      this._maxTrackedTextures = normalizePositiveCap(
        rawMaxTracked,
        DEFAULT_MAX_TRACKED_TEXTURES,
        'maxTrackedTextures'
      );
      this._maxPendingClears = normalizePositiveCap(
        opts.maxPendingClears,
        DEFAULT_MAX_PENDING_CLEARS,
        'maxPendingClears'
      );
      if (
        opts.onEvictPendingClear !== undefined &&
        opts.onEvictPendingClear !== null &&
        typeof opts.onEvictPendingClear !== 'function'
      ) {
        throw new TypeError('onEvictPendingClear must be a function or null');
      }
      this._onEvictPendingClear = opts.onEvictPendingClear || null;

      // textureId -> { usage, gpuWritable, dirtyBy }
      this._states = new Map();
      // textureId -> PendingTextureClear
      this._pendingClears = new Map();
      // Bounded recycle pools to eliminate allocation churn across streaming delete+create / elision cycles.
      this._statePool = [];
      this._pendingPool = [];
      this._evalScratch = { skipped: false, bytesSkipped: 0, reason: '' };

      // Counters matching #2530 telemetry + bounded-cache/device-lost hardening.
      this._clearSkippedClean = 0;
      this._clearBytesSkipped = 0;
      this._clearsElidedByWrite = 0;
      this._clearsScheduled = 0;
      this._clearsFlushed = 0;
      this._dirtyWriteClears = 0;
      this._dirtyCopyClears = 0;
      this._gpuWritableClears = 0;
      this._trackedEvictions = 0;
      this._pendingClearEvictions = 0;
      this._deviceLostResets = 0;
      this._destroyed = false;
    }

    _acquireState(usage, gpuWritable, dirtyBy) {
      if (this._statePool.length > 0) {
        const recycled = this._statePool.pop();
        recycled.usage = usage;
        recycled.gpuWritable = gpuWritable;
        recycled.dirtyBy = dirtyBy;
        return recycled;
      }
      return { usage, gpuWritable, dirtyBy };
    }

    _releaseState(state) {
      if (state && this._statePool.length < MAX_STATE_POOL_SIZE) {
        state.usage = 0;
        state.gpuWritable = false;
        state.dirtyBy = DIRTY_BY.NONE;
        this._statePool.push(state);
      }
    }

    _acquirePendingClear(geometry) {
      if (this._pendingPool.length > 0) {
        const recycled = this._pendingPool.pop();
        return recycled.reset(geometry);
      }
      return new PendingTextureClear(geometry);
    }

    _releasePendingClear(pending) {
      if (!pending) {
        return;
      }
      pending.info = null;
      if (
        this._pendingPool.length < MAX_PENDING_POOL_SIZE &&
        pending._covered.length <= MAX_POOLED_COVERED_LEN
      ) {
        this._pendingPool.push(pending);
      }
    }

    _evictOldestTrackedState() {
      if (this._states.size < this._maxTrackedTextures) {
        return;
      }
      let victimKey;
      let foundNonPending = false;
      let firstKey;
      let hasFirst = false;
      for (const key of this._states.keys()) {
        if (!hasFirst) {
          firstKey = key;
          hasFirst = true;
        }
        if (this._pendingClears.size === 0 || !this._pendingClears.has(key)) {
          victimKey = key;
          foundNonPending = true;
          break;
        }
      }
      if (!hasFirst) {
        return;
      }
      const keyToDelete = foundNonPending ? victimKey : firstKey;
      const oldState = this._states.get(keyToDelete);
      this._states.delete(keyToDelete);
      this._releaseState(oldState);
      this._trackedEvictions += 1;
    }

    _evictOldestPendingClear() {
      if (this._pendingClears.size < this._maxPendingClears) {
        return;
      }
      const iter = this._pendingClears.entries().next();
      if (iter.done) {
        return;
      }
      const oldestId = iter.value[0];
      const oldestPending = iter.value[1];
      this._pendingClears.delete(oldestId);
      const state = this._states.get(oldestId);
      if (state !== undefined) {
        state.dirtyBy |= DIRTY_BY.CPU_WRITE;
      }
      this._pendingClearEvictions += 1;
      if (this._onEvictPendingClear) {
        try {
          this._onEvictPendingClear(oldestId, oldestPending);
        } catch (_) {
          // Callback errors must never disrupt bounded eviction.
        }
      }
      oldestPending.info = null;
    }

    _clearMaps() {
      for (const pending of this._pendingClears.values()) {
        pending.info = null;
      }
      this._pendingClears.clear();
      this._states.clear();
      this._statePool.length = 0;
      this._pendingPool.length = 0;
    }

    get isDestroyed() {
      return this._destroyed;
    }

    get skipCleanClears() {
      return this._skipCleanClears;
    }

    get maxTrackedTextures() {
      return this._maxTrackedTextures;
    }

    get maxPendingClears() {
      return this._maxPendingClears;
    }

    get pendingCount() {
      return this._pendingClears.size;
    }

    get clearSkippedClean() {
      return this._clearSkippedClean;
    }

    get clearBytesSkipped() {
      return this._clearBytesSkipped;
    }

    get clearsElidedByWrite() {
      return this._clearsElidedByWrite;
    }

    get trackedCount() {
      return this._states.size;
    }

    setSkipCleanClears(enabled) {
      this._skipCleanClears = enabled !== false;
      return this._skipCleanClears;
    }

    /**
     * Register a newly created (zero-initialized) texture.
     * Drops any stale pending clear for `textureId`.
     *
     * @param {number} textureId
     * @param {{ usage?: number }} [meta]
     */
    registerTexture(textureId, meta = null) {
      if (this._destroyed) {
        return;
      }
      const usage = meta && typeof meta.usage === 'number' ? meta.usage : 0;
      const gpuWritable = isGpuWritableUsage(usage);
      const stalePending = this._pendingClears.get(textureId);
      if (stalePending !== undefined) {
        this._pendingClears.delete(textureId);
        this._releasePendingClear(stalePending);
      }
      const existing = this._states.get(textureId);
      if (existing !== undefined) {
        existing.usage = usage;
        existing.gpuWritable = gpuWritable;
        existing.dirtyBy = gpuWritable ? DIRTY_BY.GPU_WRITABLE : DIRTY_BY.NONE;
      } else {
        this._evictOldestTrackedState();
        this._states.set(
          textureId,
          this._acquireState(usage, gpuWritable, gpuWritable ? DIRTY_BY.GPU_WRITABLE : DIRTY_BY.NONE)
        );
      }
    }

    /**
     * Forget all state for a destroyed texture.
     *
     * @param {number} textureId
     */
    deleteTexture(textureId) {
      const oldState = this._states.get(textureId);
      if (oldState !== undefined) {
        this._states.delete(textureId);
        this._releaseState(oldState);
      }
      const pending = this._pendingClears.get(textureId);
      if (pending !== undefined) {
        this._pendingClears.delete(textureId);
        this._releasePendingClear(pending);
      }
    }

    /**
     * Alias for `deleteTexture(textureId)` for symmetry with resource lifecycle hooks.
     *
     * @param {number} textureId
     */
    destroyTexture(textureId) {
      this.deleteTexture(textureId);
    }

    /**
     * Mark a texture dirty by a write or copy reason bit.
     *
     * @param {number} textureId
     * @param {number} reasonBit
     */
    markDirty(textureId, reasonBit = DIRTY_BY.CPU_WRITE) {
      if (this._destroyed) {
        return;
      }
      const state = this._states.get(textureId);
      if (state !== undefined) {
        state.dirtyBy |= reasonBit;
      } else {
        this._evictOldestTrackedState();
        this._states.set(textureId, this._acquireState(0, false, reasonBit));
      }
    }

    /**
     * Return dirty bitmask for `textureId` (`DIRTY_BY.*`), or `DIRTY_BY.NONE` if untracked.
     *
     * @param {number} textureId
     * @returns {number}
     */
    getDirtyMask(textureId) {
      const state = this._states.get(textureId);
      return state !== undefined ? state.dirtyBy : DIRTY_BY.NONE;
    }

    /**
     * True when `textureId` is provably zero-filled (freshly created or already zero-cleared,
     * not GPU-writable, and neither CPU-written nor CopyTexture-written since).
     *
     * @param {number} textureId
     * @param {number} [usageOverride]
     * @returns {boolean}
     */
    isClean(textureId, usageOverride) {
      if (usageOverride !== undefined && isGpuWritableUsage(usageOverride)) {
        return false;
      }
      const state = this._states.get(textureId);
      if (state === undefined) {
        return false;
      }
      if (state.gpuWritable) {
        return false;
      }
      return state.dirtyBy === DIRTY_BY.NONE;
    }

    hasPendingClear(textureId) {
      return this._pendingClears.size > 0 && this._pendingClears.has(textureId);
    }

    getPendingClear(textureId) {
      return this._pendingClears.get(textureId) || null;
    }

    _evaluateClearInto(out, textureId, info) {
      if (this._destroyed) {
        out.skipped = false;
        out.bytesSkipped = 0;
        out.reason = 'destroyed';
        return out;
      }
      const usage = info && typeof info.usage === 'number' ? info.usage : 0;
      const gpuWritable = isGpuWritableUsage(usage);
      const state = this._states.get(textureId);

      if (
        this._skipCleanClears &&
        !gpuWritable &&
        state !== undefined &&
        !state.gpuWritable &&
        state.dirtyBy === DIRTY_BY.NONE &&
        !this._pendingClears.has(textureId)
      ) {
        const bytesSkipped = computeTightTextureBytes(info);
        this._clearSkippedClean += 1;
        this._clearBytesSkipped += bytesSkipped;
        out.skipped = true;
        out.bytesSkipped = bytesSkipped;
        out.reason = 'clean';
        return out;
      }

      let reason = 'gpuWritable';
      if (gpuWritable || (state && state.gpuWritable)) {
        this._gpuWritableClears += 1;
        reason = 'gpuWritable';
      } else if (state && (state.dirtyBy & DIRTY_BY.CPU_WRITE) !== 0) {
        this._dirtyWriteClears += 1;
        reason = 'cpuWrite';
      } else if (state && (state.dirtyBy & DIRTY_BY.COPY_DST) !== 0) {
        this._dirtyCopyClears += 1;
        reason = 'copyDst';
      } else {
        // Untracked or skipCleanClears disabled: classify conservatively.
        this._dirtyWriteClears += 1;
        reason = 'forced';
      }

      if (state !== undefined) {
        state.usage = usage;
        state.gpuWritable = gpuWritable;
        state.dirtyBy = gpuWritable ? DIRTY_BY.GPU_WRITABLE : DIRTY_BY.NONE;
      } else {
        this._evictOldestTrackedState();
        this._states.set(
          textureId,
          this._acquireState(usage, gpuWritable, gpuWritable ? DIRTY_BY.GPU_WRITABLE : DIRTY_BY.NONE)
        );
      }
      out.skipped = false;
      out.bytesSkipped = 0;
      out.reason = reason;
      return out;
    }

    /**
     * Evaluate a `ClearTexture` request for `textureId`:
     * - If clean (and clean-skip enabled), increments `clearSkippedClean` + `clearBytesSkipped`
     *   and returns `{ skipped: true, bytesSkipped }`.
     * - Otherwise updates reason counters, marks clean (for non-GPU-writable textures), and returns
     *   `{ skipped: false, reason }`.
     *
     * @param {number} textureId
     * @param {object} info
     * @param {object | null} [out=null]
     * @returns {{ skipped: boolean, bytesSkipped: number, reason: string }}
     */
    evaluateClear(textureId, info, out = null) {
      if (out && typeof out === 'object') {
        return this._evaluateClearInto(out, textureId, info);
      }
      const res = this._evaluateClearInto(this._evalScratch, textureId, info);
      return {
        skipped: res.skipped,
        bytesSkipped: res.bytesSkipped,
        reason: res.reason,
      };
    }

    /**
     * Schedule a deferred pending clear for `textureId` (evaluating clean-skip first).
     *
     * @param {number} textureId
     * @param {object} geometry
     * @param {object | null} [out=null]
     * @returns {{ skipped: boolean, scheduled: boolean, pending: PendingTextureClear | null, bytesSkipped: number, reason: string }}
     */
    scheduleClear(textureId, geometry, out = null) {
      const targetOut = out && typeof out === 'object' ? out : null;
      if (this._destroyed) {
        if (targetOut) {
          targetOut.skipped = false;
          targetOut.scheduled = false;
          targetOut.pending = null;
          targetOut.bytesSkipped = 0;
          targetOut.reason = 'destroyed';
          return targetOut;
        }
        return {
          skipped: false,
          scheduled: false,
          pending: null,
          bytesSkipped: 0,
          reason: 'destroyed',
        };
      }
      const evalRes = this._evaluateClearInto(this._evalScratch, textureId, geometry);
      if (evalRes.skipped) {
        if (targetOut) {
          targetOut.skipped = true;
          targetOut.scheduled = false;
          targetOut.pending = null;
          targetOut.bytesSkipped = evalRes.bytesSkipped;
          targetOut.reason = evalRes.reason;
          return targetOut;
        }
        return {
          skipped: true,
          scheduled: false,
          pending: null,
          bytesSkipped: evalRes.bytesSkipped,
          reason: evalRes.reason,
        };
      }
      let pending = this._pendingClears.get(textureId);
      if (pending !== undefined) {
        pending.reset(geometry);
      } else {
        this._evictOldestPendingClear();
        pending = this._acquirePendingClear(geometry);
        this._pendingClears.set(textureId, pending);
      }
      this._clearsScheduled += 1;
      if (targetOut) {
        targetOut.skipped = false;
        targetOut.scheduled = true;
        targetOut.pending = pending;
        targetOut.bytesSkipped = 0;
        targetOut.reason = evalRes.reason;
        return targetOut;
      }
      return {
        skipped: false,
        scheduled: true,
        pending,
        bytesSkipped: 0,
        reason: evalRes.reason,
      };
    }

    /**
     * Zero-alloc hot-path notification that a `WriteTexture` (or detile write) is about to land
     * on `textureId`. Marks `textureId` dirty (`DIRTY_BY.CPU_WRITE`) and updates any pending clear.
     *
     * Returns one of `WRITE_CLEAR_ACTION`:
     * - `NO_PENDING` (0): no pending clear for `textureId`
     * - `ELIDED_PARTIAL` (1): write extended pending clear coverage; subresources still remain
     * - `ELIDED_ALL` (2): write completely covered the pending clear; clear removed & elided
     * - `NEEDS_FLUSH` (3): write overlaps uncovered pending region; caller must flush clear first
     *
     * @param {number} textureId
     * @param {number} mip
     * @param {number} ox
     * @param {number} oy
     * @param {number} oz
     * @param {number} w
     * @param {number} h
     * @param {number} d
     * @param {boolean} [fullSubresourceOnly]
     * @returns {number}
     */
    noteWriteArgs(
      textureId,
      mip,
      ox,
      oy,
      oz,
      w,
      h,
      d,
      fullSubresourceOnly = this._fullSubresourceElisionOnly
    ) {
      this.markDirty(textureId, DIRTY_BY.CPU_WRITE);
      if (this._pendingClears.size === 0) {
        return WRITE_CLEAR_ACTION.NO_PENDING;
      }
      const pending = this._pendingClears.get(textureId);
      if (pending === undefined) {
        return WRITE_CLEAR_ACTION.NO_PENDING;
      }
      const ok = pending.noteWrite(mip, ox, oy, oz, w, h, d, fullSubresourceOnly);
      if (!ok) {
        return WRITE_CLEAR_ACTION.NEEDS_FLUSH;
      }
      if (!pending.isPending()) {
        this._pendingClears.delete(textureId);
        this._releasePendingClear(pending);
        this._clearsElidedByWrite += 1;
        return WRITE_CLEAR_ACTION.ELIDED_ALL;
      }
      return WRITE_CLEAR_ACTION.ELIDED_PARTIAL;
    }

    /**
     * Object-argument convenience wrapper around `noteWriteArgs`.
     */
    noteWrite(textureId, region, opts = null) {
      const r = region && typeof region === 'object' ? region : {};
      const fullOnly =
        opts && typeof opts.fullSubresourceOnly === 'boolean'
          ? opts.fullSubresourceOnly
          : this._fullSubresourceElisionOnly;
      const action = this.noteWriteArgs(
        textureId,
        r.mipLevel !== undefined ? r.mipLevel : r.mip || 0,
        r.originX !== undefined ? r.originX : r.x || 0,
        r.originY !== undefined ? r.originY : r.y || 0,
        r.originZ !== undefined ? r.originZ : r.z || 0,
        r.width || 0,
        r.height || 0,
        r.depthOrArrayLayers !== undefined ? r.depthOrArrayLayers : r.depth || 1,
        fullOnly
      );
      return {
        action,
        needsFlush: action === WRITE_CLEAR_ACTION.NEEDS_FLUSH,
        elided:
          action === WRITE_CLEAR_ACTION.ELIDED_PARTIAL ||
          action === WRITE_CLEAR_ACTION.ELIDED_ALL,
        fullyElided: action === WRITE_CLEAR_ACTION.ELIDED_ALL,
      };
    }

    /**
     * Mark `dstTextureId` dirty by CopyTexture and report whether `srcTextureId` or `dstTextureId`
     * has a pending clear that must be flushed before the copy executes.
     *
     * @param {number} dstTextureId
     * @param {number} [srcTextureId]
     * @returns {boolean} True when either texture has a pending clear requiring flush first.
     */
    noteCopy(dstTextureId, srcTextureId = undefined) {
      this.markDirty(dstTextureId, DIRTY_BY.COPY_DST);
      if (this._pendingClears.size === 0) {
        return false;
      }
      if (this._pendingClears.has(dstTextureId)) {
        return true;
      }
      return srcTextureId !== undefined && this._pendingClears.has(srcTextureId);
    }

    /**
     * Pop and return the pending clear for `textureId` (or null if none).
     *
     * @param {number} textureId
     * @returns {PendingTextureClear | null}
     */
    takePendingClear(textureId) {
      if (this._pendingClears.size === 0) {
        return null;
      }
      const pending = this._pendingClears.get(textureId);
      if (pending === undefined) {
        return null;
      }
      this._pendingClears.delete(textureId);
      this._clearsFlushed += 1;
      return pending;
    }

    /**
     * Drain all pending clears by invoking `callback(textureId, pending)` for each pending entry.
     *
     * @param {(textureId: number, pending: PendingTextureClear) => void} callback
     * @returns {number} Number of pending clears drained.
     */
    drainPendingClears(callback) {
      if (this._pendingClears.size === 0) {
        return 0;
      }
      let count = 0;
      // Copy entries only when non-empty; callback may inspect tracker state safely.
      for (const [textureId, pending] of this._pendingClears) {
        this._pendingClears.delete(textureId);
        this._clearsFlushed += 1;
        count += 1;
        if (typeof callback === 'function') {
          callback(textureId, pending);
        }
      }
      return count;
    }

    getStats() {
      return {
        skipCleanClears: this._skipCleanClears,
        trackedTextures: this._states.size,
        maxTrackedTextures: this._maxTrackedTextures,
        pendingClears: this._pendingClears.size,
        maxPendingClears: this._maxPendingClears,
        clearSkippedClean: this._clearSkippedClean,
        clearBytesSkipped: this._clearBytesSkipped,
        clearsElidedByWrite: this._clearsElidedByWrite,
        clearsScheduled: this._clearsScheduled,
        clearsFlushed: this._clearsFlushed,
        dirtyWriteClears: this._dirtyWriteClears,
        dirtyCopyClears: this._dirtyCopyClears,
        gpuWritableClears: this._gpuWritableClears,
        trackedEvictions: this._trackedEvictions,
        pendingClearEvictions: this._pendingClearEvictions,
        deviceLostResets: this._deviceLostResets,
        statePoolSize: this._statePool.length,
        pendingPoolSize: this._pendingPool.length,
        destroyed: this._destroyed,
      };
    }

    reset(options = null) {
      this._clearMaps();
      if (options && typeof options === 'object' && options.resetCounters === true) {
        this._clearSkippedClean = 0;
        this._clearBytesSkipped = 0;
        this._clearsElidedByWrite = 0;
        this._clearsScheduled = 0;
        this._clearsFlushed = 0;
        this._dirtyWriteClears = 0;
        this._dirtyCopyClears = 0;
        this._gpuWritableClears = 0;
        this._trackedEvictions = 0;
        this._pendingClearEvictions = 0;
        this._deviceLostResets = 0;
      }
    }

    /**
     * Full reset of tracked texture states and deferred pending clears.
     *
     * @param {{ resetCounters?: boolean } | null} [options]
     */
    clear(options = null) {
      this.reset(options);
    }

    /**
     * Handle WebGPU `device.lost` recovery by discarding all pre-loss texture states
     * and deferred pending clears (breaking strong `GPUTexture` references) while
     * keeping the tracker alive for the replacement device.
     *
     * @param {{ resetCounters?: boolean } | null} [options]
     */
    onDeviceLost(options = null) {
      this._clearMaps();
      if (options && typeof options === 'object' && options.resetCounters === true) {
        this._clearSkippedClean = 0;
        this._clearBytesSkipped = 0;
        this._clearsElidedByWrite = 0;
        this._clearsScheduled = 0;
        this._clearsFlushed = 0;
        this._dirtyWriteClears = 0;
        this._dirtyCopyClears = 0;
        this._gpuWritableClears = 0;
        this._trackedEvictions = 0;
        this._pendingClearEvictions = 0;
      }
      this._deviceLostResets += 1;
    }

    destroy() {
      if (this._destroyed) {
        return;
      }
      this._destroyed = true;
      this._clearMaps();
    }
  }

  function createTextureClearTracker(options) {
    return new TextureClearTracker(options);
  }

  function noteTextureWriteForProcessor(
    processor,
    textureId,
    mipLevel,
    originX,
    originY,
    originZ,
    width,
    height,
    depthOrArrayLayers
  ) {
    const tracker = processor && processor._textureClearTracker;
    if (!tracker || typeof tracker.noteWriteArgs !== 'function') {
      return;
    }
    const action = tracker.noteWriteArgs(
      textureId,
      mipLevel,
      originX,
      originY,
      originZ,
      width,
      height,
      depthOrArrayLayers
    );
    if (action === WRITE_CLEAR_ACTION.NEEDS_FLUSH) {
      flushPendingTextureClearsForProcessor(processor, textureId, undefined, true);
    } else if (action === WRITE_CLEAR_ACTION.ELIDED_ALL && processor._clearTextureStats) {
      processor._clearTextureStats.elidedByWrite =
        (processor._clearTextureStats.elidedByWrite || 0) + 1;
    }
  }

  function noteTextureWritePacketForProcessor(processor, view, payloadOffset) {
    noteTextureWriteForProcessor(
      processor,
      view.getUint32(payloadOffset, true),
      view.getUint32(payloadOffset + 4, true),
      view.getUint32(payloadOffset + 8, true),
      view.getUint32(payloadOffset + 12, true),
      view.getUint32(payloadOffset + 16, true),
      view.getUint32(payloadOffset + 20, true),
      view.getUint32(payloadOffset + 24, true),
      Math.max(1, view.getUint32(payloadOffset + 28, true))
    );
  }

  function flushPendingTextureClearsForProcessor(
    processor,
    idA = undefined,
    idB = undefined,
    submitImmediately = false
  ) {
    const tracker = processor && processor._textureClearTracker;
    const helper = processor && processor._stagingHelper;
    if (
      !tracker ||
      tracker.pendingCount === 0 ||
      !helper ||
      typeof helper.encodePendingTextureClearsOnEncoder !== 'function'
    ) {
      return 0;
    }
    let encoded = 0;
    if (idA === undefined && idB === undefined) {
      encoded = helper.encodePendingTextureClearsOnEncoder(processor, null);
    } else {
      if (idA !== undefined && tracker.hasPendingClear(idA)) {
        encoded += helper.encodePendingTextureClearsOnEncoder(processor, null, idA);
      }
      if (idB !== undefined && idB !== idA && tracker.hasPendingClear(idB)) {
        encoded += helper.encodePendingTextureClearsOnEncoder(processor, null, idB);
      }
    }
    if (
      submitImmediately &&
      encoded > 0 &&
      processor._pendingEncoder &&
      processor._hasPendingUploadCommands
    ) {
      processor._flushPendingUploads(false);
    }
    return encoded;
  }

  const exportedApi = Object.freeze({
    ZERO_COPY_ROW_ALIGN,
    DEFAULT_ZERO_BUFFER_BYTES,
    DEFAULT_MAX_TRACKED_TEXTURES,
    DEFAULT_MAX_PENDING_CLEARS,
    TEXTURE_USAGE_RENDER_ATTACHMENT,
    TEXTURE_USAGE_STORAGE_BINDING,
    DIRTY_BY,
    WRITE_CLEAR_ACTION,
    isGpuWritableUsage,
    computeTightTextureBytes,
    PendingTextureClear,
    TextureClearTracker,
    createTextureClearTracker,
    noteTextureWriteForProcessor,
    noteTextureWritePacketForProcessor,
    flushPendingTextureClearsForProcessor,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6TextureClearTracker = exportedApi;
  } else if (root && typeof root === 'object') {
    root.PlayGta6TextureClearTracker = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
