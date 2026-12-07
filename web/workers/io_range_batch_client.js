'use strict';

// Micro-batching binary HTTP Range client for `POST /__pg6_range_batch` (PG6B framing)
// with transparent per-origin fallback to standard `GET` with `Range:` header.
// Dual classic Web Worker (`globalThis.PlayGta6IoRangeBatchClient`) + Node CommonJS (`module.exports`).
(function initPlayGta6IoRangeBatchClient(globalScope) {
  const RANGE_BATCH_MAGIC = 0x42364750; // LE u32 'PG6B' (0x50, 0x47, 0x36, 0x42)
  const RANGE_BATCH_HEADER_BYTES = 8; // u32 magic + u32 count
  const RANGE_BATCH_ENTRY_HEADER_BYTES = 8; // u16 status + u16 flags + u32 payload_len
  const RANGE_BATCH_FLAG_EOF = 1;
  const DEFAULT_RANGE_BATCH_ENDPOINT = '/__pg6_range_batch';
  const MAX_RANGE_BATCH_SIZE = 32;
  const DEFAULT_RANGE_BATCH_MIN_SIZE = 2;
  const MAX_UNAVAILABLE_ORIGINS = 64;
  const EMPTY_BYTES = new Uint8Array(0);

  function scheduleMicrotask(fn) {
    if (typeof queueMicrotask === 'function') queueMicrotask(fn);
    else Promise.resolve().then(fn);
  }

  function makeAbortError() {
    const err = new Error('The operation was aborted');
    err.name = 'AbortError';
    err.code = 'ABORT_ERR';
    err.errno = -4;
    return err;
  }

  function makeRangeResult(status, ok, bytes, actualStart, actualEnd, knownTotal, etag, reachedEof, flags, fromBatch) {
    return { status, ok, bytes, actualStart, actualEnd, knownTotal, etag, reachedEof, flags, fromBatch };
  }

  function getHeaderCaseInsensitive(headers, name) {
    if (!headers) return null;
    const lower = name.toLowerCase();
    if (typeof headers.get === 'function') return headers.get(name) || headers.get(lower) || null;
    if (typeof headers === 'object') {
      if (typeof headers[name] === 'string') return headers[name];
      if (typeof headers[lower] === 'string') return headers[lower];
    }
    return null;
  }

  function parseContentRangeHeader(header) {
    if (typeof header !== 'string') return null;
    const trimmed = header.trim();
    const unsat = /^bytes\s+\*\/(\d+)$/i.exec(trimmed);
    if (unsat) {
      const total = Number(unsat[1]);
      return Number.isSafeInteger(total) && total >= 0 ? { start: null, end: null, total, unsatisfied: true } : null;
    }
    const m = /^bytes\s+(\d+)-(\d+)\/(\d+|\*)$/i.exec(trimmed);
    if (!m) return null;
    const start = Number(m[1]);
    const end = Number(m[2]);
    const total = m[3] === '*' ? null : Number(m[3]);
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) return null;
    if (total !== null && (!Number.isSafeInteger(total) || total < 0)) return null;
    return { start, end, total, unsatisfied: false };
  }

  function extractOriginAndPath(url) {
    if (typeof url !== 'string' || url.length === 0) return { originKey: '', path: '' };
    const trimmed = url.trim();
    const hashIdx = trimmed.indexOf('#');
    const clean = hashIdx >= 0 ? trimmed.slice(0, hashIdx) : trimmed;
    const abs = /^(https?:\/\/(?:\[[^\]]+\]|[^/?#]+))(\/[^#]*)?$/i.exec(clean);
    if (abs) return { originKey: abs[1].toLowerCase(), path: abs[2] || '/' };
    return { originKey: '', path: clean.startsWith('/') ? clean : `/${clean}` };
  }

  function normalizeEndpoint(endpoint) {
    if (typeof endpoint !== 'string') return DEFAULT_RANGE_BATCH_ENDPOINT;
    const trimmed = endpoint.trim();
    return trimmed ? (trimmed.startsWith('/') ? trimmed : `/${trimmed}`) : DEFAULT_RANGE_BATCH_ENDPOINT;
  }

  function encodeRangeBatchResponseFrame(entries) {
    if (!Array.isArray(entries)) throw new TypeError('encodeRangeBatchResponseFrame requires an entries array');
    let totalBytes = RANGE_BATCH_HEADER_BYTES;
    const normalized = new Array(entries.length);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i] || {};
      const status = Number.isInteger(e.status) && e.status >= 0 && e.status <= 0xffff ? e.status : 206;
      const flags =
        Number.isInteger(e.flags) && e.flags >= 0 && e.flags <= 0xffff
          ? e.flags
          : e.eof
            ? RANGE_BATCH_FLAG_EOF
            : 0;
      let bytes = EMPTY_BYTES;
      if (e.bytes instanceof Uint8Array) bytes = e.bytes;
      else if (e.bytes instanceof ArrayBuffer) bytes = new Uint8Array(e.bytes);
      else if (ArrayBuffer.isView(e.bytes)) bytes = new Uint8Array(e.bytes.buffer, e.bytes.byteOffset, e.bytes.byteLength);
      normalized[i] = { status, flags, bytes };
      totalBytes += RANGE_BATCH_ENTRY_HEADER_BYTES + bytes.byteLength;
    }
    const out = new Uint8Array(totalBytes);
    const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
    view.setUint32(0, RANGE_BATCH_MAGIC, true);
    view.setUint32(4, normalized.length >>> 0, true);
    let pos = RANGE_BATCH_HEADER_BYTES;
    for (let i = 0; i < normalized.length; i += 1) {
      const item = normalized[i];
      view.setUint16(pos, item.status, true);
      view.setUint16(pos + 2, item.flags, true);
      view.setUint32(pos + 4, item.bytes.byteLength >>> 0, true);
      pos += RANGE_BATCH_ENTRY_HEADER_BYTES;
      if (item.bytes.byteLength > 0) {
        out.set(item.bytes, pos);
        pos += item.bytes.byteLength;
      }
    }
    return out;
  }

  function decodeRangeBatchResponseFrame(input, expectedCount = null, options = {}) {
    let buffer;
    let byteOffset = 0;
    let byteLength = 0;
    if (input instanceof ArrayBuffer) {
      buffer = input;
      byteLength = input.byteLength;
    } else if (ArrayBuffer.isView(input)) {
      buffer = input.buffer;
      byteOffset = input.byteOffset;
      byteLength = input.byteLength;
    } else {
      throw new RangeError('Invalid PG6B range batch frame input');
    }
    if (byteLength < RANGE_BATCH_HEADER_BYTES) {
      throw new RangeError(`Truncated PG6B range batch header: ${byteLength} bytes`);
    }
    const view = new DataView(buffer, byteOffset, byteLength);
    const magic = view.getUint32(0, true);
    if (magic !== RANGE_BATCH_MAGIC) throw new RangeError(`Invalid PG6B magic: 0x${magic.toString(16)}`);
    const count = view.getUint32(4, true);
    if (expectedCount !== null && expectedCount !== undefined && count !== expectedCount) {
      throw new RangeError(`PG6B entry count mismatch: expected ${expectedCount}, got ${count}`);
    }
    if (count > MAX_RANGE_BATCH_SIZE && (expectedCount === null || count !== expectedCount)) {
      throw new RangeError(`PG6B entry count exceeds max batch size: ${count}`);
    }
    const copySlices = !(options && options.copy === false);
    const entries = new Array(count);
    let pos = RANGE_BATCH_HEADER_BYTES;
    for (let i = 0; i < count; i += 1) {
      if (pos + RANGE_BATCH_ENTRY_HEADER_BYTES > byteLength) {
        throw new RangeError(`Truncated PG6B entry header at index ${i}`);
      }
      const status = view.getUint16(pos, true);
      const flags = view.getUint16(pos + 2, true);
      const payloadLen = view.getUint32(pos + 4, true);
      pos += RANGE_BATCH_ENTRY_HEADER_BYTES;
      if (payloadLen > byteLength - pos) {
        throw new RangeError(`Truncated PG6B entry payload at index ${i}: need ${payloadLen}`);
      }
      const bytes =
        payloadLen === 0
          ? new Uint8Array(0)
          : copySlices
            ? new Uint8Array(buffer, byteOffset + pos, payloadLen).slice()
            : new Uint8Array(buffer, byteOffset + pos, payloadLen);
      pos += payloadLen;
      entries[i] = { status, flags, payloadLen, bytes, eof: (flags & RANGE_BATCH_FLAG_EOF) !== 0 };
    }
    return { magic, count, entries };
  }

  async function fetchSingleRangeViaGet(fetchFn, url, reqStart, reqEnd, signal = null) {
    if (signal && signal.aborted) throw makeAbortError();
    const init = { cache: 'no-store', headers: { Range: `bytes=${reqStart}-${reqEnd}` } };
    if (signal) init.signal = signal;
    const res = await fetchFn(url, init);
    const status = res && typeof res.status === 'number' ? res.status : 0;
    const etag = res ? getHeaderCaseInsensitive(res.headers, 'ETag') : null;
    if (status === 416) {
      const cr = parseContentRangeHeader(getHeaderCaseInsensitive(res.headers, 'Content-Range'));
      const knownTotal = cr && Number.isSafeInteger(cr.total) ? cr.total : null;
      return makeRangeResult(416, false, new Uint8Array(0), reqStart, reqStart - 1, knownTotal, etag, true, RANGE_BATCH_FLAG_EOF, false);
    }
    if (!res || (!res.ok && status !== 206)) {
      return makeRangeResult(status || 500, false, null, reqStart, reqStart - 1, null, etag, false, 0, false);
    }
    const raw = new Uint8Array(await res.arrayBuffer());
    if (status === 206) {
      const cr = parseContentRangeHeader(getHeaderCaseInsensitive(res.headers, 'Content-Range'));
      if (cr && !cr.unsatisfied) {
        const availLen = Math.min(raw.byteLength, cr.end - cr.start + 1);
        const actualEnd = cr.start + availLen - 1;
        const eof = (cr.total !== null && actualEnd + 1 >= cr.total) || availLen === 0;
        const slice = availLen === raw.byteLength ? raw : raw.subarray(0, availLen);
        return makeRangeResult(206, true, slice, cr.start, actualEnd, cr.total, etag, eof, eof ? RANGE_BATCH_FLAG_EOF : 0, false);
      }
      const eof = raw.byteLength < reqEnd - reqStart + 1;
      const knownTotal = eof ? reqStart + raw.byteLength : null;
      return makeRangeResult(206, true, raw, reqStart, reqStart + raw.byteLength - 1, knownTotal, etag, eof, eof ? RANGE_BATCH_FLAG_EOF : 0, false);
    }
    return makeRangeResult(status || 200, true, raw, 0, raw.byteLength - 1, raw.byteLength, etag, true, RANGE_BATCH_FLAG_EOF, false);
  }

  class IoRangeBatchClient {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this.enabled = opts.enabled !== false;
      this.endpoint = normalizeEndpoint(opts.endpoint);
      const rawMax = Number.isInteger(opts.maxBatchSize) ? opts.maxBatchSize : MAX_RANGE_BATCH_SIZE;
      this.maxBatchSize = Math.max(1, Math.min(rawMax, MAX_RANGE_BATCH_SIZE));
      const rawMin = Number.isInteger(opts.minBatchSize) ? opts.minBatchSize : DEFAULT_RANGE_BATCH_MIN_SIZE;
      this.minBatchSize = Math.max(1, Math.min(rawMin, this.maxBatchSize));
      this._getFetchImpl =
        typeof opts.getFetchImpl === 'function'
          ? opts.getFetchImpl
          : typeof opts.fetchImpl === 'function'
            ? () => opts.fetchImpl
            : () => (typeof fetch === 'function' ? fetch.bind(globalThis) : null);
      this._unavailableOrigins = opts.unavailableOrigins instanceof Map ? opts.unavailableOrigins : new Map();
      this._pendingByOrigin = new Map();
      this._flushScheduled = false;
      this._destroyed = false;
      this._stats = {
        batchesSent: 0, batchedRangesSent: 0, batchedBytesReceived: 0,
        batchFallbacks: 0, singleGetFetches: 0, endpointUnavailableCount: 0, frameDecodeErrors: 0,
      };
    }

    _resolveFetch() {
      const fn = this._getFetchImpl();
      if (typeof fn !== 'function') {
        const err = new Error('IoRangeBatchClient has no fetch implementation available');
        err.errno = -19;
        throw err;
      }
      return fn;
    }

    isOriginUnavailable(urlOrOrigin) {
      if (typeof urlOrOrigin !== 'string') return false;
      const trimmed = urlOrOrigin.trim();
      const key =
        trimmed.length === 0 || trimmed.startsWith('/') || /^https?:\/\//i.test(trimmed)
          ? extractOriginAndPath(trimmed).originKey
          : trimmed.toLowerCase();
      return this._unavailableOrigins.has(key);
    }

    markOriginUnavailable(originKey) {
      const key = typeof originKey === 'string' ? originKey.toLowerCase() : '';
      if (this._unavailableOrigins.has(key)) this._unavailableOrigins.delete(key);
      else if (this._unavailableOrigins.size >= MAX_UNAVAILABLE_ORIGINS) {
        const oldest = this._unavailableOrigins.keys().next().value;
        if (oldest !== undefined) this._unavailableOrigins.delete(oldest);
      }
      this._unavailableOrigins.set(key, true);
    }

    resetUnavailableOrigins() {
      this._unavailableOrigins.clear();
    }

    isAvailableForUrl(url) {
      if (this._destroyed || !this.enabled || typeof url !== 'string' || url.length === 0) return false;
      return !this._unavailableOrigins.has(extractOriginAndPath(url).originKey);
    }

    async _fetchSingle(url, reqStart, reqEnd, signal = null) {
      const fetchFn = this._resolveFetch();
      this._stats.singleGetFetches += 1;
      return fetchSingleRangeViaGet(fetchFn, url, reqStart, reqEnd, signal);
    }

    _fallbackItemsToGet(items) {
      return Promise.all(
        items.map((item) =>
          this._fetchSingle(item.url, item.start, item.end, item.signal || null).then(
            (value) => ({ ok: true, value }),
            (error) => ({ ok: false, error }),
          ),
        ),
      );
    }

    async _executeOriginBatch(originKey, items) {
      if (items.length === 0) return [];
      if (this._destroyed || !this.enabled || items.length < this.minBatchSize || this._unavailableOrigins.has(originKey)) {
        return this._fallbackItemsToGet(items);
      }
      const fetchFn = this._resolveFetch();
      const endpointUrl = originKey ? `${originKey}${this.endpoint}` : this.endpoint;
      const ranges = new Array(items.length);
      for (let i = 0; i < items.length; i += 1) {
        ranges[i] = { path: items[i].path, start: items[i].start, length: items[i].end - items[i].start + 1 };
      }

      let res;
      try {
        this._stats.batchesSent += 1;
        this._stats.batchedRangesSent += items.length;
        res = await fetchFn(endpointUrl, {
          method: 'POST',
          cache: 'no-store',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ranges }),
        });
      } catch {
        this._stats.batchFallbacks += 1;
        return this._fallbackItemsToGet(items);
      }

      const status = res && typeof res.status === 'number' ? res.status : 0;
      if (status === 404 || status === 405 || status === 501) {
        this.markOriginUnavailable(originKey);
        this._stats.endpointUnavailableCount += 1;
        this._stats.batchFallbacks += 1;
        return this._fallbackItemsToGet(items);
      }
      if (!res || !res.ok || typeof res.arrayBuffer !== 'function') {
        this._stats.batchFallbacks += 1;
        return this._fallbackItemsToGet(items);
      }

      let decoded;
      try {
        decoded = decodeRangeBatchResponseFrame(await res.arrayBuffer(), items.length);
      } catch {
        this._stats.frameDecodeErrors += 1;
        this._stats.batchFallbacks += 1;
        return this._fallbackItemsToGet(items);
      }

      const outcomes = new Array(items.length);
      for (let i = 0; i < items.length; i += 1) {
        const item = items[i];
        const entry = decoded.entries[i];
        if (item.signal && item.signal.aborted) {
          outcomes[i] = { ok: false, error: makeAbortError() };
          continue;
        }
        const st = entry.status;
        if (st === 206) {
          const len = entry.bytes.byteLength;
          const eof = entry.eof || len < item.end - item.start + 1;
          this._stats.batchedBytesReceived += len;
          outcomes[i] = {
            ok: true,
            value: makeRangeResult(206, true, entry.bytes, item.start, item.start + len - 1, eof ? item.start + len : null, null, eof, entry.flags, true),
          };
        } else if (st === 200) {
          const len = entry.bytes.byteLength;
          this._stats.batchedBytesReceived += len;
          outcomes[i] = {
            ok: true,
            value: makeRangeResult(200, true, entry.bytes, 0, len - 1, len, null, true, entry.flags, true),
          };
        } else if (st === 416) {
          outcomes[i] = {
            ok: true,
            value: makeRangeResult(416, false, new Uint8Array(0), item.start, item.start - 1, null, null, true, entry.flags, true),
          };
        } else if (st >= 400) {
          outcomes[i] = {
            ok: true,
            value: makeRangeResult(st, false, null, item.start, item.start - 1, null, null, false, entry.flags, true),
          };
        } else {
          this._stats.batchFallbacks += 1;
          outcomes[i] = await this._fetchSingle(item.url, item.start, item.end, item.signal || null).then(
            (value) => ({ ok: true, value }),
            (error) => ({ ok: false, error }),
          );
        }
      }
      return outcomes;
    }

    _dispatchPendingChunk(originKey, chunk) {
      this._executeOriginBatch(originKey, chunk).then(
        (outcomes) => {
          for (let i = 0; i < chunk.length; i += 1) {
            const out = outcomes[i];
            if (out && out.ok) chunk[i].resolve(out.value);
            else chunk[i].reject((out && out.error) || new Error('Range batch entry failed'));
          }
        },
        (err) => {
          for (let i = 0; i < chunk.length; i += 1) chunk[i].reject(err);
        },
      );
    }

    _flushAllPending() {
      this._flushScheduled = false;
      if (this._pendingByOrigin.size === 0) return;
      const snapshot = Array.from(this._pendingByOrigin.entries());
      this._pendingByOrigin.clear();
      for (let i = 0; i < snapshot.length; i += 1) {
        const originKey = snapshot[i][0];
        const queue = snapshot[i][1];
        for (let off = 0; off < queue.length; off += this.maxBatchSize) {
          this._dispatchPendingChunk(originKey, queue.slice(off, off + this.maxBatchSize));
        }
      }
    }

    enqueueRange(url, reqStart, reqEnd, options = {}) {
      const signal = options && options.signal ? options.signal : null;
      if (signal && signal.aborted) return Promise.reject(makeAbortError());
      if (!this.isAvailableForUrl(url)) return this._fetchSingle(url, reqStart, reqEnd, signal);
      const { originKey, path } = extractOriginAndPath(url);
      return new Promise((resolve, reject) => {
        let queue = this._pendingByOrigin.get(originKey);
        if (!queue) {
          queue = [];
          this._pendingByOrigin.set(originKey, queue);
        }
        queue.push({ url, path, originKey, start: reqStart, end: reqEnd, signal, resolve, reject });
        if (queue.length >= this.maxBatchSize) {
          const fullChunk = queue.splice(0, this.maxBatchSize);
          if (queue.length === 0) this._pendingByOrigin.delete(originKey);
          this._dispatchPendingChunk(originKey, fullChunk);
        } else if (!this._flushScheduled) {
          this._flushScheduled = true;
          scheduleMicrotask(() => this._flushAllPending());
        }
      });
    }

    async fetchRangeNormalized(url, reqStart, reqEnd, hooks) {
      const r = await this.enqueueRange(url, reqStart, reqEnd);
      if (r.status === 416) {
        if (Number.isSafeInteger(r.knownTotal) || r.etag) hooks.onMeta(url, r.knownTotal, r.etag);
        return {
          bytes: new Uint8Array(0), actualStart: reqStart, actualEnd: reqStart - 1,
          knownTotal: r.knownTotal !== null ? r.knownTotal : hooks.getFileSize(url),
          etag: r.etag, reachedEof: true,
        };
      }
      if (r.status === 404 || r.status === 403) {
        hooks.onNegative(url, r.status === 403 ? -13 : -2, r.status);
        throw hooks.makeHttpError(r.status, url, `${reqStart}..${reqEnd}`);
      }
      if (!r.ok || !(r.bytes instanceof Uint8Array)) {
        throw hooks.makeHttpError(r.status || 500, url, `${reqStart}..${reqEnd}`);
      }
      hooks.onBytes(r.bytes.byteLength);
      if (r.knownTotal !== null || r.etag !== null) hooks.onMeta(url, r.knownTotal, r.etag);
      return {
        bytes: r.bytes, actualStart: r.actualStart, actualEnd: r.actualEnd,
        knownTotal: r.knownTotal !== null ? r.knownTotal : hooks.getFileSize(url),
        etag: r.etag, reachedEof: r.reachedEof,
      };
    }

    async fetchRangesBatch(requests, options = {}) {
      if (!Array.isArray(requests) || requests.length === 0) return [];
      const defaultSignal = options && options.signal ? options.signal : null;
      const byOrigin = new Map();
      for (let i = 0; i < requests.length; i += 1) {
        const req = requests[i];
        const { originKey, path } = extractOriginAndPath(req.url);
        let group = byOrigin.get(originKey);
        if (!group) {
          group = [];
          byOrigin.set(originKey, group);
        }
        group.push({
          index: i, url: req.url, path, originKey,
          start: req.start, end: req.end, signal: req.signal || defaultSignal,
        });
      }
      const results = new Array(requests.length);
      const tasks = [];
      for (const [originKey, items] of byOrigin.entries()) {
        for (let off = 0; off < items.length; off += this.maxBatchSize) {
          const chunk = items.slice(off, off + this.maxBatchSize);
          tasks.push(
            this._executeOriginBatch(originKey, chunk).then((outcomes) => {
              for (let j = 0; j < chunk.length; j += 1) {
                const out = outcomes[j];
                results[chunk[j].index] =
                  out && out.ok
                    ? out.value
                    : { status: 500, ok: false, bytes: null, error: (out && out.error) || new Error('Range fetch failed'), fromBatch: false };
              }
            }),
          );
        }
      }
      await Promise.all(tasks);
      return results;
    }

    getStats() {
      return Object.assign(
        {
          enabled: this.enabled,
          endpoint: this.endpoint,
          maxBatchSize: this.maxBatchSize,
          minBatchSize: this.minBatchSize,
          unavailableOrigins: this._unavailableOrigins.size,
        },
        this._stats,
      );
    }

    destroy() {
      this._destroyed = true;
      this._flushScheduled = false;
      if (this._pendingByOrigin.size > 0) {
        const abortErr = makeAbortError();
        for (const queue of this._pendingByOrigin.values()) {
          for (let i = 0; i < queue.length; i += 1) queue[i].reject(abortErr);
        }
        this._pendingByOrigin.clear();
      }
    }
  }

  function createAutoRangeBatchClient(options, scope, getFetchImpl) {
    const opts = options && typeof options === 'object' ? options : {};
    if (opts.rangeBatchClient) return { client: opts.rangeBatchClient, owned: false };
    const hasHttpLocation = Boolean(
      scope && scope.location && typeof scope.location.origin === 'string' && /^https?:/i.test(scope.location.origin),
    );
    const enabled =
      opts.rangeBatchEnabled !== undefined
        ? Boolean(opts.rangeBatchEnabled)
        : typeof opts.fetchImpl !== 'function' && hasHttpLocation;
    if (!enabled) return { client: null, owned: false };
    return {
      client: new IoRangeBatchClient({
        getFetchImpl,
        endpoint: opts.rangeBatchEndpoint,
        maxBatchSize: opts.rangeBatchMaxSize,
        minBatchSize: opts.rangeBatchMinSize,
      }),
      owned: true,
    };
  }

  const exportedApi = Object.freeze({
    RANGE_BATCH_MAGIC, RANGE_BATCH_HEADER_BYTES, RANGE_BATCH_ENTRY_HEADER_BYTES,
    RANGE_BATCH_FLAG_EOF, DEFAULT_RANGE_BATCH_ENDPOINT, MAX_RANGE_BATCH_SIZE,
    DEFAULT_RANGE_BATCH_MIN_SIZE, extractOriginAndPath, encodeRangeBatchResponseFrame,
    decodeRangeBatchResponseFrame, fetchSingleRangeViaGet, createAutoRangeBatchClient,
    IoRangeBatchClient,
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6IoRangeBatchClient = exportedApi;
  else if (globalScope) globalScope.PlayGta6IoRangeBatchClient = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
