'use strict';

// Bounded, exact-URL-keyed, one-shot preloaded PGIM handoff store for io_worker.js.
// Accepts exclusively owned non-SAB ArrayBuffers validated against the PGIM v1 header
// (and versionVerified provenance for sealed boot handoff entries), serves them once to
// HTTPFS openHandle/statHandle without a duplicate network fetch, and releases memory on
// consume, expiry, clear, or memory-pressure reclaim.
// Dual compatibility: classic Web Worker (importScripts + globalThis.PlayGta6IoPgimHandoff)
// and Node CommonJS (module.exports).
(function initPlayGta6IoPgimHandoff(root) {
  const PGIM_HEADER_BYTES = 64;
  const PGIM_SECTION_ENTRY_BYTES = 64;
  const PGIM_PAGE_SIZE = 4096;
  const PGIM_PAGE_MASK_BIG = 4095n;
  const PGIM_VERSION = 1;
  const MAX_PGIM_SECTION_COUNT = 4096;
  const MAX_PGIM_URL_LENGTH = 4096;

  const DEFAULT_PGIM_HANDOFF_MAX_ENTRY_BYTES = 256 * 1024 * 1024; // 256 MiB
  const DEFAULT_PGIM_HANDOFF_MAX_TOTAL_BYTES = 256 * 1024 * 1024; // 256 MiB
  const DEFAULT_PGIM_HANDOFF_MAX_ENTRIES = 32;
  const DEFAULT_PGIM_HANDOFF_TTL_MS = 60 * 1000; // 60 s bounded lifetime
  const SENTINEL_ORIGIN = 'https://playgta6.invalid/';

  function defaultNow() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  function readClock(nowFn) {
    try {
      const v = typeof nowFn === 'function' ? nowFn() : defaultNow();
      return typeof v === 'number' && Number.isFinite(v) ? v : 0;
    } catch {
      return 0;
    }
  }

  function sanitizeNonNegativeInt(value, fallback) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      return fallback;
    }
    const floored = Math.floor(value);
    return Number.isSafeInteger(floored) ? floored : fallback;
  }

  function isSharedArrayBuffer(buf) {
    if (!buf || typeof buf !== 'object') return false;
    if (typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer) {
      return true;
    }
    return Object.prototype.toString.call(buf) === '[object SharedArrayBuffer]';
  }

  function isPlainArrayBuffer(buf) {
    if (!buf || typeof buf !== 'object' || isSharedArrayBuffer(buf)) return false;
    return (
      buf instanceof ArrayBuffer ||
      Object.prototype.toString.call(buf) === '[object ArrayBuffer]'
    );
  }

  function isPlainUint8Array(val) {
    if (!val || typeof val !== 'object') return false;
    return (
      val instanceof Uint8Array ||
      (ArrayBuffer.isView(val) && Object.prototype.toString.call(val) === '[object Uint8Array]')
    );
  }

  function isDetachedBuffer(buf) {
    if (!isPlainArrayBuffer(buf)) return true;
    if (typeof buf.detached === 'boolean') {
      return buf.detached === true;
    }
    if (buf.byteLength !== 0) {
      return false;
    }
    try {
      new DataView(buf);
      return false;
    } catch {
      return true;
    }
  }

  function isResizableBuffer(buf) {
    return Boolean(buf && typeof buf === 'object' && buf.resizable === true);
  }

  function isEntryBufferDetachedOrAltered(rec) {
    if (!rec || !rec.bytes) return true;
    const buf = rec.bytes.buffer;
    if (isDetachedBuffer(buf) || isResizableBuffer(buf)) return true;
    return rec.bytes.byteLength !== rec.size || buf.byteLength !== rec.size;
  }

  function resolveDefaultBaseHref(baseHrefOverride) {
    if (typeof baseHrefOverride === 'string' && /^https?:\/\//i.test(baseHrefOverride.trim())) {
      return baseHrefOverride.trim();
    }
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.location &&
      typeof globalThis.location.href === 'string' &&
      /^https?:\/\//i.test(globalThis.location.href)
    ) {
      return globalThis.location.href;
    }
    return SENTINEL_ORIGIN;
  }

  function hasRawTraversalSegment(urlStr) {
    if (urlStr.includes('\0') || urlStr.includes('\\') || /[\x00-\x1f\x7f]/.test(urlStr)) {
      return true;
    }
    const withoutQuery = urlStr.split(/[?#]/, 1)[0];
    const pathPart = withoutQuery.replace(/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^/]*/, '');
    const parts = pathPart.split('/');
    for (let i = 0; i < parts.length; i += 1) {
      const seg = parts[i];
      if (seg === '..') return true;
      if (seg.includes('%')) {
        try {
          const decoded = decodeURIComponent(seg);
          if (
            decoded === '..' ||
            decoded.includes('\0') ||
            decoded.includes('/') ||
            decoded.includes('\\')
          ) {
            return true;
          }
        } catch {
          return true;
        }
      }
    }
    return false;
  }

  /**
   * Canonicalize a PGIM URL for exact-identity matching between PgimPreloader and HTTPFS routes.
   * Rejects empty strings, control chars, traversal segments, non-http(s) schemes, and non-`.pgim`
   * paths. Preserves exact origin, pathname, and query string while stripping `#fragment`.
   *
   * @param {unknown} rawUrl
   * @param {string | null} [baseHref]
   * @returns {string | null}
   */
  function normalizePgimHandoffUrl(rawUrl, baseHref = null) {
    if (typeof rawUrl !== 'string') return null;
    const trimmed = rawUrl.trim();
    if (!trimmed || trimmed.length > MAX_PGIM_URL_LENGTH || hasRawTraversalSegment(trimmed)) {
      return null;
    }

    // Reject explicit non-http(s) schemes (e.g. data:, blob:, javascript:, rpf:, file:).
    const schemeMatch = /^([a-zA-Z][a-zA-Z0-9+.-]*):/.exec(trimmed);
    if (schemeMatch) {
      const scheme = schemeMatch[1].toLowerCase();
      if (scheme !== 'http' && scheme !== 'https') {
        return null;
      }
    }

    const base = resolveDefaultBaseHref(baseHref);
    let parsed;
    try {
      parsed = new URL(trimmed, base);
    } catch {
      return null;
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null;
    }
    if (parsed.username || parsed.password) {
      return null;
    }
    if (!/\.pgim$/i.test(parsed.pathname)) {
      return null;
    }
    // Preserve exact origin + pathname + search; drop fragment.
    return `${parsed.origin}${parsed.pathname}${parsed.search}`;
  }

  /**
   * O(sections) validation of a PGIM v1 container header, table bounds, and 4 KiB section
   * payload alignment against its exact non-SAB, non-detached buffer length.
   *
   * @param {Uint8Array} bytes
   * @returns {boolean}
   */
  function isValidPgimHeaderPrefix(bytes) {
    if (!isPlainUint8Array(bytes)) return false;
    const buf = bytes.buffer;
    if (!isPlainArrayBuffer(buf) || isDetachedBuffer(buf) || isResizableBuffer(buf)) {
      return false;
    }
    const len = bytes.byteLength;
    if (len < PGIM_HEADER_BYTES || !Number.isSafeInteger(len)) return false;
    if (
      bytes[0] !== 0x50 || // 'P'
      bytes[1] !== 0x47 || // 'G'
      bytes[2] !== 0x49 || // 'I'
      bytes[3] !== 0x4d // 'M'
    ) {
      return false;
    }
    try {
      const view = new DataView(buf, bytes.byteOffset, PGIM_HEADER_BYTES);
      if (view.getUint32(4, true) !== PGIM_VERSION) return false;
      if (view.getUint32(8, true) !== PGIM_HEADER_BYTES) return false;
      if (view.getUint32(12, true) !== PGIM_SECTION_ENTRY_BYTES) return false;
      if (view.getUint32(20, true) !== PGIM_PAGE_SIZE) return false;
      const sectionAlignment = view.getUint32(36, true);
      if (
        sectionAlignment !== 0 &&
        (sectionAlignment < PGIM_PAGE_SIZE || (sectionAlignment & (sectionAlignment - 1)) !== 0)
      ) {
        return false;
      }
      const sectionCount = view.getUint32(44, true);
      if (sectionCount > MAX_PGIM_SECTION_COUNT) return false;
      const dir64Count = view.getUint32(48, true);
      const highlowCount = view.getUint32(52, true);
      const fileSizeBig = view.getBigUint64(56, true);
      const lenBig = BigInt(len);
      if (fileSizeBig !== lenBig) return false;
      const tablesEndBig =
        BigInt(PGIM_HEADER_BYTES) +
        BigInt(sectionCount) * BigInt(PGIM_SECTION_ENTRY_BYTES) +
        BigInt(dir64Count + highlowCount) * 4n;
      if (tablesEndBig > lenBig) return false;
      if (sectionCount > 0) {
        const secTableEnd = PGIM_HEADER_BYTES + sectionCount * PGIM_SECTION_ENTRY_BYTES;
        const secView = new DataView(buf, bytes.byteOffset, secTableEnd);
        for (let i = 0; i < sectionCount; i += 1) {
          const at = PGIM_HEADER_BYTES + i * PGIM_SECTION_ENTRY_BYTES;
          const payloadOffset = secView.getBigUint64(at + 32, true);
          const payloadLength = secView.getBigUint64(at + 40, true);
          if (payloadLength > 0n) {
            if (payloadOffset < tablesEndBig) return false;
            if ((payloadOffset & PGIM_PAGE_MASK_BIG) !== 0n) return false;
            if (payloadOffset > lenBig || payloadLength > lenBig - payloadOffset) return false;
          } else if (payloadOffset > lenBig) {
            return false;
          }
        }
      }
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Extract an owned, non-SAB, non-resizable, non-detached Uint8Array from an ArrayBuffer or Uint8Array.
   * Rejects SharedArrayBuffer, resizable ArrayBuffer, detached buffers, empty buffers, and subviews
   * that do not exclusively own their backing ArrayBuffer.
   */
  function extractExclusiveBytes(rawBuffer) {
    if (!rawBuffer || typeof rawBuffer !== 'object') return null;
    if (isPlainArrayBuffer(rawBuffer)) {
      if (
        isDetachedBuffer(rawBuffer) ||
        isResizableBuffer(rawBuffer) ||
        rawBuffer.byteLength <= 0 ||
        !Number.isSafeInteger(rawBuffer.byteLength)
      ) {
        return null;
      }
      try {
        const view = new Uint8Array(rawBuffer);
        return view.byteLength > 0 ? view : null;
      } catch {
        return null;
      }
    }
    if (isPlainUint8Array(rawBuffer)) {
      const buf = rawBuffer.buffer;
      if (
        !isPlainArrayBuffer(buf) ||
        isDetachedBuffer(buf) ||
        isResizableBuffer(buf) ||
        rawBuffer.byteLength <= 0 ||
        !Number.isSafeInteger(rawBuffer.byteLength) ||
        rawBuffer.byteOffset !== 0 ||
        rawBuffer.byteLength !== buf.byteLength
      ) {
        return null;
      }
      return rawBuffer;
    }
    return null;
  }

  class PreloadedPgimHandoffStore {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._maxEntryBytes = sanitizeNonNegativeInt(
        opts.maxEntryBytes,
        DEFAULT_PGIM_HANDOFF_MAX_ENTRY_BYTES,
      );
      this._maxTotalBytes = sanitizeNonNegativeInt(
        opts.maxTotalBytes,
        Math.max(this._maxEntryBytes, DEFAULT_PGIM_HANDOFF_MAX_TOTAL_BYTES),
      );
      this._maxEntries = Math.max(
        1,
        sanitizeNonNegativeInt(opts.maxEntries, DEFAULT_PGIM_HANDOFF_MAX_ENTRIES),
      );
      this._ttlMs = sanitizeNonNegativeInt(opts.ttlMs, DEFAULT_PGIM_HANDOFF_TTL_MS);
      this._nowFn = typeof opts.nowFn === 'function' ? opts.nowFn : defaultNow;
      this._entries = new Map(); // canonicalUrl -> { url, rawUrl, bytes, size, etag, lastModified, seededAtMs }
      this._activeBytes = 0;
      this._destroyed = false;
      this._expiryTimer = null;
      this._expiryDeadlineMs = 0;
      this._expiryRetryMs = 0;
      this._stats = {
        seeded: 0,
        hits: 0,
        misses: 0,
        rejected: 0,
        expired: 0,
        cleared: 0,
        bytesSeeded: 0,
        bytesServed: 0,
      };
    }

    configure(options = {}) {
      if (this._destroyed) return;
      const opts = options && typeof options === 'object' ? options : {};
      if (opts.maxEntryBytes !== undefined) {
        this._maxEntryBytes = sanitizeNonNegativeInt(
          opts.maxEntryBytes,
          this._maxEntryBytes,
        );
      }
      if (opts.maxTotalBytes !== undefined) {
        this._maxTotalBytes = sanitizeNonNegativeInt(
          opts.maxTotalBytes,
          this._maxTotalBytes,
        );
      }
      if (opts.maxEntries !== undefined) {
        const parsed = sanitizeNonNegativeInt(opts.maxEntries, this._maxEntries);
        if (parsed >= 1) this._maxEntries = parsed;
      }
      if (opts.ttlMs !== undefined) {
        this._ttlMs = sanitizeNonNegativeInt(opts.ttlMs, this._ttlMs);
      }
      if (typeof opts.nowFn === 'function') {
        this._nowFn = opts.nowFn;
      }
      this._cancelExpiry();
      this._expiryRetryMs = 0;
      this._pruneExpired(readClock(this._nowFn));
      this._enforceBounds();
      this._scheduleExpiry();
    }

    _enforceBounds() {
      if (this._entries.size === 0) return 0;
      if (this._maxEntryBytes <= 0 || this._maxTotalBytes <= 0) {
        let removed = 0;
        for (const rec of this._entries.values()) {
          if (rec) rec.bytes = null;
          removed += 1;
        }
        this._entries.clear();
        this._activeBytes = 0;
        if (removed > 0) this._stats.cleared += removed;
        return removed;
      }
      let removed = 0;
      for (const [key, rec] of this._entries.entries()) {
        if (!rec || rec.size > this._maxEntryBytes) {
          this._entries.delete(key);
          if (rec && rec.size > 0) {
            this._activeBytes = Math.max(0, this._activeBytes - rec.size);
          }
          if (rec) rec.bytes = null;
          removed += 1;
        }
      }
      while (this._entries.size > this._maxEntries || this._activeBytes > this._maxTotalBytes) {
        const oldest = this._entries.entries().next();
        if (oldest.done) break;
        const [key, rec] = oldest.value;
        this._entries.delete(key);
        if (rec && rec.size > 0) {
          this._activeBytes = Math.max(0, this._activeBytes - rec.size);
        }
        if (rec) rec.bytes = null;
        removed += 1;
      }
      if (removed > 0) {
        this._stats.cleared += removed;
      }
      return removed;
    }

    _cancelExpiry() {
      if (this._expiryTimer !== null && typeof clearTimeout === 'function') {
        try {
          clearTimeout(this._expiryTimer);
        } catch {
          // Ignore timer cancellation errors.
        }
      }
      this._expiryTimer = null;
      this._expiryDeadlineMs = 0;
    }

    // A handoff may never be requested, so lazy expiration on lookup alone can
    // retain its full backing buffer for the lifetime of the IO worker.
    _scheduleExpiry() {
      if (this._ttlMs <= 0 || this._entries.size === 0 || typeof setTimeout !== 'function') {
        this._cancelExpiry();
        this._expiryRetryMs = 0;
        return;
      }
      const nowMs = readClock(this._nowFn);
      let deadlineMs = Infinity;
      for (const rec of this._entries.values()) {
        deadlineMs = Math.min(deadlineMs, rec.seededAtMs + this._ttlMs);
      }
      if (!Number.isFinite(deadlineMs)) {
        this._cancelExpiry();
        this._expiryRetryMs = 0;
        return;
      }
      // An earlier timer is harmless after a consume/replacement; let it fire
      // and reschedule rather than allocate a new timer for each seed.
      if (this._expiryTimer !== null && this._expiryDeadlineMs <= deadlineMs) return;
      if (this._expiryTimer !== null) this._expiryRetryMs = 0;
      this._cancelExpiry();
      const delayMs = Math.min(0x7fffffff, Math.max(1, this._expiryRetryMs, Math.floor(deadlineMs - nowMs) + 1));
      this._expiryDeadlineMs = deadlineMs;
      try {
        this._expiryTimer = setTimeout(() => {
          this._expiryTimer = null;
          this._expiryDeadlineMs = 0;
          const firedNowMs = readClock(this._nowFn);
          // A frozen or coarse injected clock must not turn the strict > TTL
          // boundary into a 1 ms polling loop. Cleanup can be delayed by at most
          // this bounded backoff once the clock resumes (plus timer throttling).
          this._expiryRetryMs = firedNowMs <= nowMs
            ? Math.min(1000, this._expiryRetryMs ? this._expiryRetryMs * 2 : 16)
            : 0;
          this._pruneExpired(firedNowMs);
          this._scheduleExpiry();
        }, delayMs);
        // Do not keep Node-based tooling alive solely for optional handoff data.
        if (this._expiryTimer && typeof this._expiryTimer.unref === 'function') this._expiryTimer.unref();
      } catch {
        this._expiryTimer = null;
        this._expiryDeadlineMs = 0;
      }
    }

    _isExpired(rec, nowMs) {
      if (!rec) return true;
      if (this._ttlMs <= 0) return false;
      const elapsed = nowMs - rec.seededAtMs;
      return !Number.isFinite(elapsed) || elapsed < 0 || elapsed > this._ttlMs;
    }

    _pruneExpired(nowMs) {
      if (this._entries.size === 0) return 0;
      let removed = 0;
      for (const [key, rec] of this._entries.entries()) {
        const detached = isEntryBufferDetachedOrAltered(rec);
        if (detached || this._isExpired(rec, nowMs)) {
          this._entries.delete(key);
          if (rec && rec.size > 0) {
            this._activeBytes = Math.max(0, this._activeBytes - rec.size);
          }
          if (rec) rec.bytes = null;
          this._stats.expired += 1;
          removed += 1;
        }
      }
      return removed;
    }

    _seedOne(entry, { baseHref = null, requireVersionVerified = true, signal = null } = {}) {
      if (this._destroyed || (signal && signal.aborted)) {
        this._stats.rejected += 1;
        return false;
      }
      if (!entry || typeof entry !== 'object') {
        this._stats.rejected += 1;
        return false;
      }
      if (this._maxEntryBytes <= 0 || this._maxTotalBytes <= 0) {
        this._stats.rejected += 1;
        return false;
      }
      if (requireVersionVerified && entry.versionVerified !== true) {
        this._stats.rejected += 1;
        return false;
      }
      const canonicalUrl = normalizePgimHandoffUrl(entry.url, baseHref);
      if (!canonicalUrl) {
        this._stats.rejected += 1;
        return false;
      }
      const bytes = extractExclusiveBytes(entry.buffer !== undefined ? entry.buffer : entry.bytes);
      if (!bytes) {
        this._stats.rejected += 1;
        return false;
      }
      const size = bytes.byteLength;
      if (
        entry.size !== undefined &&
        entry.size !== null &&
        (!Number.isSafeInteger(entry.size) || entry.size !== size)
      ) {
        this._stats.rejected += 1;
        return false;
      }
      if (!isValidPgimHeaderPrefix(bytes)) {
        this._stats.rejected += 1;
        return false;
      }

      const nowMs = readClock(this._nowFn);
      this._pruneExpired(nowMs);

      const existing = this._entries.get(canonicalUrl);
      const existingSize = existing ? existing.size : 0;
      if (!existing && this._entries.size >= this._maxEntries) {
        this._stats.rejected += 1;
        return false;
      }
      if (size > this._maxEntryBytes || this._activeBytes - existingSize + size > this._maxTotalBytes) {
        this._stats.rejected += 1;
        return false;
      }

      if (existing) {
        existing.bytes = null;
        this._activeBytes = Math.max(0, this._activeBytes - existingSize);
      }

      this._entries.set(canonicalUrl, {
        url: canonicalUrl,
        rawUrl: String(entry.url),
        bytes,
        size,
        etag: typeof entry.etag === 'string' && entry.etag.length > 0 ? entry.etag : null,
        lastModified:
          typeof entry.lastModified === 'string' && entry.lastModified.length > 0
            ? entry.lastModified
            : null,
        seededAtMs: nowMs,
      });
      this._activeBytes += size;
      this._stats.seeded += 1;
      this._stats.bytesSeeded += size;
      this._scheduleExpiry();
      return true;
    }

    seedEntries(entries, options = {}) {
      if (!Array.isArray(entries) || entries.length === 0) {
        return 0;
      }
      const opts = options && typeof options === 'object' ? options : {};
      const signal = opts.signal || null;
      if (this._destroyed || (signal && signal.aborted)) {
        this._stats.rejected += entries.length;
        return 0;
      }
      let seededCount = 0;
      for (let i = 0; i < entries.length; i += 1) {
        if (
          this._seedOne(entries[i], {
            baseHref: opts.baseHref || null,
            requireVersionVerified: opts.requireVersionVerified !== false,
            signal,
          })
        ) {
          seededCount += 1;
        }
      }
      return seededCount;
    }

    seedExplicitBuffer(descriptor, options = {}) {
      if (!descriptor || typeof descriptor !== 'object') {
        this._stats.rejected += 1;
        return false;
      }
      const opts = options && typeof options === 'object' ? options : {};
      return this._seedOne(descriptor, {
        baseHref: opts.baseHref || null,
        requireVersionVerified: false,
        signal: opts.signal || null,
      });
    }

    cancel(rawUrl, options = {}) {
      if (this._entries.size === 0) return 0;
      const opts = options && typeof options === 'object' ? options : {};
      const canonicalUrl = normalizePgimHandoffUrl(rawUrl, opts.baseHref || null);
      if (!canonicalUrl) return 0;
      const rec = this._entries.get(canonicalUrl);
      if (!rec) return 0;
      this._entries.delete(canonicalUrl);
      const freed = rec.size > 0 ? rec.size : 0;
      this._activeBytes = Math.max(0, this._activeBytes - freed);
      rec.bytes = null;
      this._stats.cleared += 1;
      this._scheduleExpiry();
      return freed;
    }

    peekSize(rawUrl, options = {}) {
      if (this._entries.size === 0) return null;
      const opts = options && typeof options === 'object' ? options : {};
      const canonicalUrl = normalizePgimHandoffUrl(rawUrl, opts.baseHref || null);
      if (!canonicalUrl) return null;
      const rec = this._entries.get(canonicalUrl);
      if (!rec) return null;
      const nowMs = readClock(this._nowFn);
      if (isEntryBufferDetachedOrAltered(rec) || this._isExpired(rec, nowMs)) {
        this._entries.delete(canonicalUrl);
        this._activeBytes = Math.max(0, this._activeBytes - rec.size);
        rec.bytes = null;
        this._stats.expired += 1;
        this._scheduleExpiry();
        return null;
      }
      return rec.size;
    }

    consume(rawUrl, options = {}) {
      if (this._entries.size === 0) return null;
      const opts = options && typeof options === 'object' ? options : {};
      if (opts.signal && opts.signal.aborted) {
        return null;
      }
      const canonicalUrl = normalizePgimHandoffUrl(rawUrl, opts.baseHref || null);
      if (!canonicalUrl) {
        this._stats.misses += 1;
        return null;
      }
      const rec = this._entries.get(canonicalUrl);
      if (!rec) {
        this._stats.misses += 1;
        return null;
      }
      this._entries.delete(canonicalUrl);
      this._activeBytes = Math.max(0, this._activeBytes - rec.size);
      this._scheduleExpiry();
      const nowMs = readClock(this._nowFn);
      if (
        isEntryBufferDetachedOrAltered(rec) ||
        this._isExpired(rec, nowMs) ||
        !isValidPgimHeaderPrefix(rec.bytes)
      ) {
        rec.bytes = null;
        this._stats.expired += 1;
        return null;
      }
      const bytes = rec.bytes;
      rec.bytes = null;
      this._stats.hits += 1;
      this._stats.bytesServed += rec.size;
      return {
        url: rec.url,
        rawUrl: rec.rawUrl,
        bytes,
        size: rec.size,
        etag: rec.etag,
        lastModified: rec.lastModified,
      };
    }

    clear() {
      let bytesFreed = 0;
      const hadEntries = this._entries.size;
      for (const rec of this._entries.values()) {
        if (rec) {
          if (rec.size > 0) bytesFreed += rec.size;
          rec.bytes = null;
        }
      }
      this._entries.clear();
      this._activeBytes = 0;
      this._scheduleExpiry();
      if (hadEntries > 0) {
        this._stats.cleared += hadEntries;
      }
      return bytesFreed;
    }

    reset() {
      this._destroyed = false;
      const bytesFreed = this.clear();
      this._cancelExpiry();
      this._expiryRetryMs = 0;
      this.resetStats();
      return bytesFreed;
    }

    destroy() {
      this._destroyed = true;
      const bytesFreed = this.clear();
      this._cancelExpiry();
      this._expiryRetryMs = 0;
      return bytesFreed;
    }

    resetStats() {
      this._stats = {
        seeded: 0,
        hits: 0,
        misses: 0,
        rejected: 0,
        expired: 0,
        cleared: 0,
        bytesSeeded: 0,
        bytesServed: 0,
      };
    }

    getStats() {
      return {
        seeded: this._stats.seeded,
        hits: this._stats.hits,
        misses: this._stats.misses,
        rejected: this._stats.rejected,
        expired: this._stats.expired,
        cleared: this._stats.cleared,
        activeEntries: this._entries.size,
        activeBytes: this._activeBytes,
        bytesSeeded: this._stats.bytesSeeded,
        bytesServed: this._stats.bytesServed,
        maxEntryBytes: this._maxEntryBytes,
        maxTotalBytes: this._maxTotalBytes,
        ttlMs: this._ttlMs,
      };
    }
  }

  const exportedApi = {
    DEFAULT_PGIM_HANDOFF_MAX_ENTRY_BYTES,
    DEFAULT_PGIM_HANDOFF_MAX_TOTAL_BYTES,
    DEFAULT_PGIM_HANDOFF_MAX_ENTRIES,
    DEFAULT_PGIM_HANDOFF_TTL_MS,
    normalizePgimHandoffUrl,
    isValidPgimHeaderPrefix,
    PreloadedPgimHandoffStore,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
  if (root && typeof root === 'object') {
    root.PlayGta6IoPgimHandoff = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
