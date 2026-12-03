'use strict';

// #2419 WGSL source cache: CPU-side WGSL text of ranged-pack shaders, kept apart from the
// GPUShaderModule LRU (shader_module_lru.js, 32 live modules).
//
// Evicting a module re-arms its ranged resolve. Without this cache the next pipeline that needs
// it waits for an HTTP 206 re-fetch (the pack's own hot-text LRU is small and drops text after
// compile) before it even gets a slot in the paced ranged-shader compile queue.
//
// The cache keeps the fetched text byte-capped (default 192 MiB) as UTF-8 Uint8Arrays, whose
// backing stores live outside the V8 heap. The ranged resolve reads cached text instead of
// fetching it; module creation still goes through the paced compile queue (no synchronous
// creation, no pins, no prefetch).
//
// UMD export: classic Web Workers (importScripts + globalThis.PlayGta6WgslSourceCache) and Node
// CommonJS (module.exports).

(function (root) {
  if (root && typeof root === 'object' && root.PlayGta6WgslSourceCache) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6WgslSourceCache;
    }
    return;
  }

  const DEFAULT_MAX_BYTES = 192 * 1024 * 1024;

  let sharedEncoder = null;
  let sharedDecoder = null;

  function encodeUtf8(text) {
    if (sharedEncoder === null) sharedEncoder = new TextEncoder();
    return sharedEncoder.encode(text);
  }

  function decodeUtf8(bytes) {
    if (sharedDecoder === null) sharedDecoder = new TextDecoder('utf-8');
    return sharedDecoder.decode(bytes);
  }

  function nonNegativeInt(value, fallback) {
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? Math.floor(value) : fallback;
  }

  class WgslSourceCache {
    /**
     * @param {{ maxBytes?: number, log?: (message: string) => void }} [options]
     */
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : {};
      this.maxBytes = nonNegativeInt(opts.maxBytes, DEFAULT_MAX_BYTES);
      this._log = typeof opts.log === 'function' ? opts.log : null;
      // hashHex -> Uint8Array; insertion order = LRU order (oldest first).
      this._entries = new Map();
      this._bytes = 0;
      this._peakBytes = 0;
      this.stats = { hits: 0, misses: 0, puts: 0, evictions: 0 };
    }

    get size() {
      return this._entries.size;
    }

    get bytes() {
      return this._bytes;
    }

    has(key) {
      return this._entries.has(key);
    }

    /** Cached WGSL text for `key` (pack hash hex), or null. */
    get(key) {
      const bytes = this._entries.get(key);
      if (bytes === undefined) {
        this.stats.misses += 1;
        return null;
      }
      this._entries.delete(key);
      this._entries.set(key, bytes);
      this.stats.hits += 1;
      this._maybeLog(this.stats.hits);
      return decodeUtf8(bytes);
    }

    /** Stores `text` under `key`, evicting the oldest entries past `maxBytes`. */
    put(key, text) {
      if (typeof key !== 'string' || key.length === 0 || typeof text !== 'string' || text.length === 0) {
        return false;
      }
      const existing = this._entries.get(key);
      if (existing !== undefined) {
        this._entries.delete(key);
        this._entries.set(key, existing);
        return true;
      }
      // UTF-8 is never shorter than the UTF-16 length of ASCII WGSL; skip encoding hopeless entries.
      if (text.length > this.maxBytes) return false;
      const bytes = encodeUtf8(text);
      if (bytes.byteLength > this.maxBytes) return false;
      while (this._bytes + bytes.byteLength > this.maxBytes && this._entries.size > 0) {
        const oldestKey = this._entries.keys().next().value;
        this._bytes -= this._entries.get(oldestKey).byteLength;
        this._entries.delete(oldestKey);
        this.stats.evictions += 1;
      }
      this._entries.set(key, bytes);
      this._bytes += bytes.byteLength;
      if (this._bytes > this._peakBytes) this._peakBytes = this._bytes;
      this.stats.puts += 1;
      return true;
    }

    delete(key) {
      const bytes = this._entries.get(key);
      if (bytes === undefined) return false;
      this._bytes -= bytes.byteLength;
      this._entries.delete(key);
      return true;
    }

    clear() {
      this._entries.clear();
      this._bytes = 0;
    }

    getStats() {
      return {
        entries: this._entries.size,
        bytes: this._bytes,
        peakBytes: this._peakBytes,
        maxBytes: this.maxBytes,
        ...this.stats,
      };
    }

    _maybeLog(count) {
      if (this._log === null || ((count & (count - 1)) !== 0 && count % 1024 !== 0)) return;
      const s = this.stats;
      this._log(
        `[wgsl_source_cache] hits=${s.hits} misses=${s.misses} puts=${s.puts} evictions=${s.evictions} ` +
          `entries=${this._entries.size} mb=${(this._bytes / 1048576).toFixed(1)}`
      );
    }
  }

  /**
   * Attaches a WgslSourceCache to `processor` (`processor._wgslSourceCache`). `maxMb` 0 disables it.
   */
  function install(processor, options = null) {
    if (!processor) return null;
    const opts = options && typeof options === 'object' ? options : {};
    const maxMb = nonNegativeInt(opts.maxMb, -1);
    if (maxMb === 0) {
      processor._wgslSourceCache = null;
      return null;
    }
    const cache = new WgslSourceCache({
      maxBytes: maxMb > 0 ? maxMb * 1024 * 1024 : opts.maxBytes,
      log: (message) => {
        if (typeof processor._logDiagnostic === 'function') {
          processor._logDiagnostic('info', `${message} frame=${processor.frameCount}`);
        }
      },
    });
    processor._wgslSourceCache = cache;
    return cache;
  }

  const api = {
    WgslSourceCache,
    install,
    DEFAULT_MAX_BYTES,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgslSourceCache = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
