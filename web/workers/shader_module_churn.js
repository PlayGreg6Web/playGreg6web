'use strict';

// Opt-in shader-module churn profiler for the browser executor (#2419). Off by default:
// `?shaderChurn=1`, worker option `shaderChurn`, `run_browser_boot.py --shader-churn`.
//
// Chrome runs every createShaderModule synchronously on the GPU process main thread (WGSL parse +
// validation, up to ~0.26 s each after world load), so each module the worker LRU evicts and later
// re-creates costs a full parse again. This counts, per 45 s window and in total:
// - every device.createShaderModule call (pack, patched interstage and helper modules), its WGSL
//   size, and whether the same source was created before (a re-creation);
// - the worker ShaderModuleLru use stream replayed against shadow LRUs: byte caps 24/48/96/192 MiB,
//   live-module caps 256/384/512/768/1024 under 96 MiB, and unbounded, so one run shows the miss count
//   each bound would have produced.
// Aggregates only: no labels, hashes or source text leave the worker. Each window prints one
// `[shader-churn]` console line; ShaderModuleLru.getStats() carries the totals as `churn`.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6ShaderModuleChurn) and Node CommonJS.
(function initPlayGta6ShaderModuleChurn(root) {
  const MIB = 1024 * 1024;
  const SHADOW_CAPS_MIB = [24, 48, 96, 192];
  const SHADOW_COUNT_CAPS = [256, 384, 512, 768, 1024]; // each under a 96 MiB byte cap
  const SHADOW_COUNT_CAP_MIB = 96;
  const WINDOW_MS = 45000;
  const MAX_WINDOWS = 64;
  const SIZE_BUCKETS = 8; // <4K, <16K, <64K, <256K, <1M, <4M, <16M, >=16M
  const KEY_SAMPLES = 4096;

  function sizeBucket(bytes) {
    let b = 0;
    let limit = 4096;
    while (b < SIZE_BUCKETS - 1 && bytes >= limit) {
      b += 1;
      limit *= 4;
    }
    return b;
  }

  /** Cheap content key: length + FNV-1a over at most KEY_SAMPLES evenly spaced chars. */
  function contentKey(code) {
    const len = code.length;
    const step = len > KEY_SAMPLES ? Math.floor(len / KEY_SAMPLES) : 1;
    let h = 0x811c9dc5;
    for (let i = 0; i < len; i += step) {
      h ^= code.charCodeAt(i);
      h = Math.imul(h, 0x01000193);
    }
    return `${len}:${h >>> 0}`;
  }

  /** Byte- and count-capped LRU over (id, bytes) uses; counts misses only (pins ignored). */
  class ShadowLru {
    constructor(capBytes, capCount = Infinity) {
      this.capBytes = capBytes;
      this.capCount = capCount;
      this.entries = new Map();
      this.bytes = 0;
      this.misses = 0;
      this.evictions = 0;
    }

    use(id, bytes) {
      const prev = this.entries.get(id);
      if (prev !== undefined) {
        this.entries.delete(id);
        this.entries.set(id, bytes);
        this.bytes += bytes - prev;
        return;
      }
      this.misses += 1;
      this.entries.set(id, bytes);
      this.bytes += bytes;
      while ((this.bytes > this.capBytes || this.entries.size > this.capCount) && this.entries.size > 1) {
        const oldest = this.entries.keys().next().value;
        this.bytes -= this.entries.get(oldest);
        this.entries.delete(oldest);
        this.evictions += 1;
      }
    }

    remove(id) {
      const prev = this.entries.get(id);
      if (prev !== undefined) {
        this.bytes -= prev;
        this.entries.delete(id);
      }
    }
  }

  function shadowName(s) {
    const mib = `${Math.round(s.capBytes / MIB)}MiB`;
    return s.capCount === Infinity ? mib : `${mib}/${s.capCount}`;
  }

  function emptyWindow() {
    return { creates: 0, createBytes: 0, recreates: 0, jsMs: 0, maxJsMs: 0, lruUses: 0, lruRemats: 0 };
  }

  class ShaderModuleChurn {
    constructor(options = {}) {
      this._now = typeof options.now === 'function' ? options.now : () => Date.now();
      this._log = typeof options.log === 'function' ? options.log : null;
      this._t0 = this._now();
      this._seen = new Map(); // content key -> create count
      this.creates = 0;
      this.createBytes = 0;
      this.recreates = 0;
      this.recreateBytes = 0;
      this.jsMs = 0;
      this.maxJsMs = 0;
      this.byCaller = { pack: 0, patch: 0, other: 0 };
      this.createSizes = new Array(SIZE_BUCKETS).fill(0);
      this.lruUses = 0;
      this.lruRemats = 0;
      this._moduleBytes = new Map(); // LRU id -> last WGSL bytes
      const caps = Array.isArray(options.capsMib) ? options.capsMib : SHADOW_CAPS_MIB;
      this.shadows = caps.map((mib) => new ShadowLru(mib * MIB));
      const counts = Array.isArray(options.countCaps) ? options.countCaps : SHADOW_COUNT_CAPS;
      for (const n of counts) this.shadows.push(new ShadowLru(SHADOW_COUNT_CAP_MIB * MIB, n));
      this.unbounded = new ShadowLru(Infinity);
      this.windows = [];
      this._win = emptyWindow();
      this._winIndex = 0;
    }

    _roll(now) {
      const idx = Math.floor((now - this._t0) / WINDOW_MS);
      while (this._winIndex < idx) {
        this._flushWindow();
        this._winIndex += 1;
      }
    }

    _flushWindow() {
      const w = this._win;
      if (this.windows.length < MAX_WINDOWS) this.windows.push(w);
      if (this._log && (w.creates > 0 || w.lruUses > 0)) {
        const t = (this._winIndex * WINDOW_MS) / 1000;
        this._log(
          `[shader-churn] t=${t}-${t + WINDOW_MS / 1000}s creates=${w.creates} recreates=${w.recreates} ` +
            `createMiB=${(w.createBytes / MIB).toFixed(1)} jsMs=${w.jsMs.toFixed(1)} maxJsMs=${w.maxJsMs.toFixed(1)} ` +
            `lruUses=${w.lruUses} lruRemats=${w.lruRemats} | ${this._shadowSummary()}`
        );
      }
      this._win = emptyWindow();
    }

    _shadowSummary() {
      const parts = this.shadows.map((s) => `${shadowName(s)}:${s.misses}`);
      parts.push(`inf:${this.unbounded.misses}`);
      return `shadowMisses ${parts.join(' ')}`;
    }

    /** One device.createShaderModule call of `bytes` WGSL chars that took `ms` on the worker. */
    noteCreate(code, label, ms) {
      const now = this._now();
      this._roll(now);
      const bytes = typeof code === 'string' ? code.length : 0;
      const w = this._win;
      this.creates += 1;
      w.creates += 1;
      this.createBytes += bytes;
      w.createBytes += bytes;
      this.createSizes[sizeBucket(bytes)] += 1;
      this.jsMs += ms;
      w.jsMs += ms;
      if (ms > this.maxJsMs) this.maxJsMs = ms;
      if (ms > w.maxJsMs) w.maxJsMs = ms;
      if (typeof label !== 'string' || label.length === 0) this.byCaller.pack += 1;
      else if (label.indexOf(':interstage') >= 0 || label.startsWith('synthetic:')) this.byCaller.patch += 1;
      else this.byCaller.other += 1;
      if (bytes > 0) {
        const key = contentKey(code);
        const n = this._seen.get(key) || 0;
        if (n > 0) {
          this.recreates += 1;
          this.recreateBytes += bytes;
          w.recreates += 1;
        }
        this._seen.set(key, n + 1);
      }
    }

    /** One worker-LRU use (hit or miss) of module `id` with `bytes` WGSL. */
    noteLruUse(id, bytes, rematerialized) {
      this._roll(this._now());
      const b = typeof bytes === 'number' && bytes > 0 ? bytes : this._moduleBytes.get(id) || 0;
      this._moduleBytes.set(id, b);
      this.lruUses += 1;
      this._win.lruUses += 1;
      if (rematerialized) {
        this.lruRemats += 1;
        this._win.lruRemats += 1;
      }
      for (let i = 0; i < this.shadows.length; i++) this.shadows[i].use(id, b);
      this.unbounded.use(id, b);
    }

    noteLruDelete(id) {
      this._moduleBytes.delete(id);
      for (let i = 0; i < this.shadows.length; i++) this.shadows[i].remove(id);
      this.unbounded.remove(id);
    }

    getStats() {
      this._roll(this._now());
      const moduleSizes = new Array(SIZE_BUCKETS).fill(0);
      let moduleBytes = 0;
      for (const b of this._moduleBytes.values()) {
        moduleSizes[sizeBucket(b)] += 1;
        moduleBytes += b;
      }
      return {
        windowSeconds: WINDOW_MS / 1000,
        creates: this.creates,
        createBytes: this.createBytes,
        distinctSources: this._seen.size,
        recreates: this.recreates,
        recreateBytes: this.recreateBytes,
        jsMs: Math.round(this.jsMs),
        maxJsMs: Math.round(this.maxJsMs * 10) / 10,
        byCaller: { ...this.byCaller },
        createSizeBuckets: this.createSizes.slice(),
        lruUses: this.lruUses,
        lruRemats: this.lruRemats,
        lruDistinctModules: this._moduleBytes.size,
        lruDistinctBytes: moduleBytes,
        lruModuleSizeBuckets: moduleSizes,
        shadowMisses: this.shadows.map((s) => ({
          cap: shadowName(s),
          misses: s.misses,
          evictions: s.evictions,
        })),
        compulsoryMisses: this.unbounded.misses,
        windows: this.windows.slice(),
      };
    }
  }

  function nowMs() {
    return typeof performance !== 'undefined' && performance && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  /** Wraps `device.createShaderModule` and the processor LRU's use stream; returns the profiler. */
  function install(device, processor, options = {}) {
    const churn = new ShaderModuleChurn({
      now: options.now || nowMs,
      log: options.log || (typeof console !== 'undefined' ? (line) => console.info(line) : null),
      capsMib: options.capsMib,
      countCaps: options.countCaps,
    });
    if (device && typeof device.createShaderModule === 'function') {
      const orig = device.createShaderModule;
      device.createShaderModule = function createShaderModuleWithChurn(desc) {
        const t = nowMs();
        const mod = orig.call(this, desc);
        churn.noteCreate(desc && desc.code, desc && desc.label, nowMs() - t);
        return mod;
      };
    }
    const lru = processor && processor._shaderModuleLru;
    if (lru && typeof lru.touch === 'function') {
      const touch = lru.touch;
      const remat = lru.recordRematerialization;
      const del = lru.delete;
      let inRemat = false;
      lru.touch = function touchWithChurn(id, byteSize) {
        churn.noteLruUse(id, byteSize, inRemat);
        return touch.call(this, id, byteSize);
      };
      lru.recordRematerialization = function rematWithChurn(id, byteSize) {
        inRemat = true;
        try {
          return remat.call(this, id, byteSize);
        } finally {
          inRemat = false;
        }
      };
      lru.delete = function deleteWithChurn(id) {
        churn.noteLruDelete(id);
        return del.call(this, id);
      };
      lru._churn = churn;
    }
    if (processor && typeof processor === 'object') processor._shaderModuleChurn = churn;
    return churn;
  }

  function installIfEnabled(device, processor, value) {
    if (!value) return null;
    return install(device, processor);
  }

  const api = { ShaderModuleChurn, ShadowLru, install, installIfEnabled, contentKey, sizeBucket, SHADOW_CAPS_MIB, SHADOW_COUNT_CAPS };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root && typeof root === 'object') root.PlayGta6ShaderModuleChurn = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
