'use strict';

// Bounded byte-budget LRU cache for decompressed RPF9 file payloads.
// Eliminates O(N^2) repeated read/decrypt/decompress cycles on sequential chunked
// reads of compressed archive entries while keeping RAM strictly capped.
//
// Compatible with classic Web Workers (importScripts + globalThis.PlayGta6Rpf9DecompressedCache)
// and Node CommonJS (module.exports). Zero external dependencies.

(function initPlayGta6Rpf9DecompressedCache(globalScope) {
  const DEFAULT_MAX_BYTES = 16 * 1024 * 1024;
  const DEFAULT_MAX_ENTRIES = 64;

  function normalizeNonNegativeInt(value, fallback) {
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      const floored = Math.floor(value);
      if (Number.isSafeInteger(floored)) return floored;
    }
    return fallback;
  }

  function isUint8ArrayLike(bytes) {
    return (
      bytes instanceof Uint8Array ||
      Object.prototype.toString.call(bytes) === '[object Uint8Array]'
    );
  }

  class Rpf9DecompressedCache {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._maxBytes = normalizeNonNegativeInt(opts.maxBytes, DEFAULT_MAX_BYTES);
      this._maxEntries = normalizeNonNegativeInt(opts.maxEntries, DEFAULT_MAX_ENTRIES);
      const defaultMaxSingle = Math.floor(this._maxBytes / 2);
      const rawMaxSingle = normalizeNonNegativeInt(opts.maxSingleEntryBytes, defaultMaxSingle);
      this._maxSingleEntryBytes = rawMaxSingle > this._maxBytes ? this._maxBytes : rawMaxSingle;
      this._entries = new Map();
      this._mruKey = undefined;
      this._currentBytes = 0;
      this._hits = 0;
      this._misses = 0;
      this._evictions = 0;
    }

    get hits() { return this._hits; }
    get misses() { return this._misses; }
    get evictions() { return this._evictions; }
    get currentBytes() { return this._currentBytes; }
    get entryCount() { return this._entries.size; }
    get maxBytes() { return this._maxBytes; }
    get maxEntries() { return this._maxEntries; }
    get maxSingleEntryBytes() { return this._maxSingleEntryBytes; }

    get(key) {
      if (this._maxBytes <= 0 || this._maxEntries <= 0) {
        this._misses += 1;
        return null;
      }
      const bytes = this._entries.get(key);
      if (bytes === undefined) {
        this._misses += 1;
        return null;
      }
      if (key !== this._mruKey) {
        this._entries.delete(key);
        this._entries.set(key, bytes);
        this._mruKey = key;
      }
      this._hits += 1;
      return bytes;
    }

    set(key, bytes) {
      if (
        !bytes ||
        !isUint8ArrayLike(bytes) ||
        bytes.byteLength === 0 ||
        this._maxBytes <= 0 ||
        this._maxEntries <= 0 ||
        bytes.byteLength > this._maxSingleEntryBytes
      ) {
        return false;
      }
      const existing = this._entries.get(key);
      if (existing !== undefined) {
        this._currentBytes -= existing.byteLength;
        this._entries.delete(key);
        if (this._mruKey === key) this._mruKey = undefined;
      }
      const byteLen = bytes.byteLength;
      while (
        this._entries.size > 0 &&
        (this._currentBytes + byteLen > this._maxBytes || this._entries.size >= this._maxEntries)
      ) {
        const oldestKey = this._entries.keys().next().value;
        const oldestBytes = this._entries.get(oldestKey);
        this._entries.delete(oldestKey);
        this._currentBytes -= oldestBytes.byteLength;
        if (this._mruKey === oldestKey) this._mruKey = undefined;
        this._evictions += 1;
      }
      if (this._currentBytes + byteLen > this._maxBytes || this._entries.size >= this._maxEntries) {
        return false;
      }
      const stored =
        bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
          ? bytes
          : bytes.slice();
      this._entries.set(key, stored);
      this._currentBytes += byteLen;
      this._mruKey = key;
      return true;
    }

    has(key) {
      return this._maxBytes > 0 && this._maxEntries > 0 && this._entries.has(key);
    }

    delete(key) {
      const existing = this._entries.get(key);
      if (existing === undefined) return false;
      this._entries.delete(key);
      this._currentBytes -= existing.byteLength;
      if (this._mruKey === key) this._mruKey = undefined;
      return true;
    }

    clear() {
      this._entries.clear();
      this._mruKey = undefined;
      this._currentBytes = 0;
    }

    resetStats() {
      this._hits = 0;
      this._misses = 0;
      this._evictions = 0;
    }

    getStats() {
      return {
        hits: this._hits,
        misses: this._misses,
        evictions: this._evictions,
        bytes: this._currentBytes,
        entries: this._entries.size,
        maxBytes: this._maxBytes,
      };
    }
  }

  function createDecompressedCache(options) {
    if (
      options &&
      options.decompressedCache &&
      typeof options.decompressedCache.get === 'function' &&
      typeof options.decompressedCache.set === 'function'
    ) {
      return options.decompressedCache;
    }
    const opts = options && typeof options === 'object' ? options : {};
    return new Rpf9DecompressedCache({
      maxBytes:
        opts.decompressedCacheMaxBytes !== undefined
          ? opts.decompressedCacheMaxBytes
          : DEFAULT_MAX_BYTES,
      maxEntries:
        opts.decompressedCacheMaxEntries !== undefined
          ? opts.decompressedCacheMaxEntries
          : DEFAULT_MAX_ENTRIES,
      maxSingleEntryBytes: opts.decompressedCacheMaxSingleEntryBytes,
    });
  }

  const exportedApi = {
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_ENTRIES,
    Rpf9DecompressedCache,
    createDecompressedCache,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6Rpf9DecompressedCache = exportedApi;
  } else if (globalScope) {
    globalScope.PlayGta6Rpf9DecompressedCache = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
