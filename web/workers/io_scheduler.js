(function (globalScope) {
  'use strict';

  // Priority HTTPFS streaming scheduler with bounded concurrency, AbortSignal
  // cancellation, priority aging (starvation prevention), in-flight range
  // deduplication, latency telemetry, and exponential retry backoff sitting
  // in front of RangeCache.
  // Compatible with classic Web Workers (importScripts) and Node CommonJS/ESM tests.

  const IO_PRIORITY = Object.freeze({
    CRITICAL: 0,
    HIGH: 1,
    NORMAL: 2,
    PREFETCH: 3,
  });

  const PRIORITY_LEVELS = Object.freeze([
    IO_PRIORITY.CRITICAL,
    IO_PRIORITY.HIGH,
    IO_PRIORITY.NORMAL,
    IO_PRIORITY.PREFETCH,
  ]);

  const PRIORITY_NAMES = Object.freeze({
    [IO_PRIORITY.CRITICAL]: 'CRITICAL',
    [IO_PRIORITY.HIGH]: 'HIGH',
    [IO_PRIORITY.NORMAL]: 'NORMAL',
    [IO_PRIORITY.PREFETCH]: 'PREFETCH',
  });

  const DEFAULT_MAX_CONCURRENCY = 6;
  const DEFAULT_MAX_RETRIES = 2;
  const DEFAULT_BASE_RETRY_DELAY_MS = 50;
  const DEFAULT_MAX_RETRY_DELAY_MS = 30000;
  const DEFAULT_READ_TIMEOUT_MS = 0;
  const DEFAULT_AGING_THRESHOLD_MS = 0;
  const DEFAULT_AGING_INTERVAL_MS = 0;
  const DEFAULT_AGING_WINDOW_MS = 2000;
  const DEFAULT_DEDUPE_IN_FLIGHT = true;
  const MAX_PATH_INFO_CACHE = 2048;

  function isUint8ArrayView(val) {
    if (!val || typeof val !== 'object') {
      return false;
    }
    return (
      val instanceof Uint8Array ||
      (ArrayBuffer.isView(val) && Object.prototype.toString.call(val) === '[object Uint8Array]')
    );
  }

  function isDetachedArrayBuffer(buf) {
    if (!buf || typeof buf !== 'object') {
      return true;
    }
    if (typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer) {
      return false;
    }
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

  function isDetachedDst(dst) {
    return Boolean(!dst || isDetachedArrayBuffer(dst.buffer));
  }

  function copyBytesIntoDst(src, srcOffset, copyLen, dst, dstOffset) {
    if (copyLen <= 0) {
      return;
    }
    if (copyLen <= 64) {
      for (let i = 0; i < copyLen; i += 1) {
        dst[dstOffset + i] = src[srcOffset + i];
      }
    } else if (srcOffset === 0 && copyLen === src.byteLength) {
      dst.set(src, dstOffset);
    } else {
      dst.set(src.subarray(srcOffset, srcOffset + copyLen), dstOffset);
    }
  }

  function createTimeoutError(timeoutMs) {
    const err = new Error(`I/O read timed out after ${timeoutMs}ms`);
    err.name = 'TimeoutError';
    err.code = 'ETIMEDOUT';
    err.retryable = true;
    return err;
  }

  // Intrusive O(1) doubly-linked queue for scheduled I/O tasks.
  // Eliminates O(N) Array.shift()/indexOf()/splice() churn under 100k+ queued reads
  // while exposing `.length` for O(1) contention checks (e.g. io_worker.js).
  class TaskQueue {
    constructor() {
      this.head = null;
      this.tail = null;
      this.length = 0;
      this.hasOutOfOrderSeq = false;
    }

    peek() {
      return this.head;
    }

    push(task) {
      if (task._queue !== null) {
        task._queue.remove(task);
      }
      const prevTail = this.tail;
      if (prevTail !== null && task.seq < prevTail.seq) {
        this.hasOutOfOrderSeq = true;
      }
      task._prev = prevTail;
      task._next = null;
      task._queue = this;
      if (prevTail !== null) {
        prevTail._next = task;
      } else {
        this.head = task;
      }
      this.tail = task;
      this.length += 1;
    }

    shift() {
      const node = this.head;
      if (node === null) {
        return undefined;
      }
      const next = node._next;
      this.head = next;
      if (next !== null) {
        next._prev = null;
      } else {
        this.tail = null;
      }
      node._prev = null;
      node._next = null;
      node._queue = null;
      this.length -= 1;
      if (this.length <= 1) {
        this.hasOutOfOrderSeq = false;
      }
      return node;
    }

    remove(task) {
      if (!task || task._queue !== this) {
        return false;
      }
      const prev = task._prev;
      const next = task._next;
      if (prev !== null) {
        prev._next = next;
      } else {
        this.head = next;
      }
      if (next !== null) {
        next._prev = prev;
      } else {
        this.tail = prev;
      }
      task._prev = null;
      task._next = null;
      task._queue = null;
      this.length -= 1;
      if (this.length <= 1) {
        this.hasOutOfOrderSeq = false;
      }
      return true;
    }

    // Insert preserving (enqueuedAtMs, seq) ascending order so head stays the oldest task.
    insertOrdered(task) {
      if (task._queue !== null) {
        task._queue.remove(task);
      }
      if (this.tail === null) {
        this.push(task);
        return;
      }
      const enq = task.enqueuedAtMs;
      const seq = task.seq;
      const tail = this.tail;
      if (tail.enqueuedAtMs < enq || (tail.enqueuedAtMs === enq && tail.seq < seq)) {
        this.push(task);
        return;
      }
      const head = this.head;
      if (enq < head.enqueuedAtMs || (enq === head.enqueuedAtMs && seq < head.seq)) {
        if (seq > head.seq) {
          this.hasOutOfOrderSeq = true;
        }
        task._prev = null;
        task._next = head;
        task._queue = this;
        head._prev = task;
        this.head = task;
        this.length += 1;
        return;
      }
      let cursor = tail._prev;
      while (cursor !== null) {
        if (cursor.enqueuedAtMs < enq || (cursor.enqueuedAtMs === enq && cursor.seq < seq)) {
          break;
        }
        cursor = cursor._prev;
      }
      const next = cursor !== null ? cursor._next : this.head;
      if ((cursor !== null && seq < cursor.seq) || (next !== null && seq > next.seq)) {
        this.hasOutOfOrderSeq = true;
      }
      task._prev = cursor;
      task._next = next;
      task._queue = this;
      if (cursor !== null) {
        cursor._next = task;
      } else {
        this.head = task;
      }
      if (next !== null) {
        next._prev = task;
      } else {
        this.tail = task;
      }
      this.length += 1;
    }

    hasEarlierSeq(seq) {
      const head = this.head;
      if (head === null) {
        return false;
      }
      if (head.state === 'queued' && head.seq < seq) {
        return true;
      }
      if (!this.hasOutOfOrderSeq) {
        return false;
      }
      let node = head._next;
      while (node !== null) {
        if (node.state === 'queued' && node.seq < seq) {
          return true;
        }
        node = node._next;
      }
      return false;
    }

    drainAll(visitor) {
      let node = this.head;
      this.head = null;
      this.tail = null;
      this.length = 0;
      this.hasOutOfOrderSeq = false;
      while (node !== null) {
        const next = node._next;
        node._prev = null;
        node._next = null;
        node._queue = null;
        visitor(node);
        node = next;
      }
    }
  }

  const RETRYABLE_ERROR_CODES = new Set([
    'ECONNRESET',
    'ECONNREFUSED',
    'ETIMEDOUT',
    'EAI_AGAIN',
    'ENOTFOUND',
    'ENETUNREACH',
    'EHOSTUNREACH',
    'EPIPE',
    'ESOCKETTIMEDOUT',
    'UND_ERR_CONNECT_TIMEOUT',
    'UND_ERR_HEADERS_TIMEOUT',
    'UND_ERR_BODY_TIMEOUT',
    'UND_ERR_SOCKET',
    'ERR_NETWORK',
    'NETWORK_ERR',
  ]);

  function defaultSleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function defaultNow() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  function isValidPriority(priority) {
    return (
      priority === IO_PRIORITY.CRITICAL ||
      priority === IO_PRIORITY.HIGH ||
      priority === IO_PRIORITY.NORMAL ||
      priority === IO_PRIORITY.PREFETCH
    );
  }

  const SPECULATIVE_PREFETCH_RE = /(?:^|\/)(?:prefetch|speculative)(?:\/|$)|\.prefetch$/i;
  const UI_FONT_PATH_RE =
    /(?:^|[/._-])(?:ui|hud|fonts?|scaleform|frontend|menu|splash)(?:[/._-]|$)/i;
  const WORLD_STRUCTURE_EXT_RE = /\.(?:ymap|ytyp|ybn)$/i;
  const WORLD_STREAMING_EXT_RE = /\.(?:ydr|ytd|ydd|yft|ymap|ytyp|ybn|awc)$/i;
  const BOOT_CRITICAL_RPF_NAMES = new Set([
    'movies.rpf',
    'shaders.rpf',
    'textures.rpf',
    'levels.rpf',
    'core_bvh4.rpf',
  ]);

  function normalizePathForClassification(pathOrRelPath) {
    if (typeof pathOrRelPath !== 'string') {
      return '';
    }
    let s = pathOrRelPath.trim();
    if (!s) {
      return '';
    }
    s = s.replace(/\\/g, '/');
    // Strip Win32 extended-length / device prefixes (e.g. `\\?\G:\...`, `\\.\G:\...`)
    // before stripping URL query strings so the `?` in `\\?\` is not mistaken for a query.
    if (/^\/\/[?.]\//.test(s)) {
      s = s.slice(4);
    }
    const qIdx = s.indexOf('?');
    if (qIdx !== -1) {
      s = s.slice(0, qIdx);
    }
    const hIdx = s.indexOf('#');
    if (hIdx !== -1) {
      s = s.slice(0, hIdx);
    }
    s = s.toLowerCase();
    if (/^rpf:\/\//.test(s)) {
      s = s.slice(6);
    } else if (/^[a-z][a-z0-9+.-]*:\/\//.test(s)) {
      const afterScheme = s.indexOf('://') + 3;
      const pathStart = s.indexOf('/', afterScheme);
      s = pathStart === -1 ? '' : s.slice(pathStart);
    }
    return s;
  }

  function isBootCriticalRpfPathNormalized(norm) {
    if (!norm) {
      return false;
    }
    const hasNestedRpf = norm.includes('.rpf/');
    let end = norm.length;
    let isLastPart = true;
    while (end >= 0) {
      const slash = end > 0 ? norm.lastIndexOf('/', end - 1) : -1;
      const start = slash + 1;
      if (end > start) {
        const seg = start === 0 && end === norm.length ? norm : norm.slice(start, end);
        if (BOOT_CRITICAL_RPF_NAMES.has(seg)) {
          return true;
        }
        if (isLastPart && !hasNestedRpf) {
          return false;
        }
      }
      isLastPart = false;
      if (slash === -1) {
        break;
      }
      end = slash;
    }
    return false;
  }

  function isBootCriticalRpfPath(pathOrUrl) {
    return isBootCriticalRpfPathNormalized(normalizePathForClassification(pathOrUrl));
  }

  function classifyBootArchivePriority(pathOrUrl) {
    const norm = normalizePathForClassification(pathOrUrl);
    if (!norm) {
      return IO_PRIORITY.NORMAL;
    }
    if (SPECULATIVE_PREFETCH_RE.test(norm)) {
      return IO_PRIORITY.PREFETCH;
    }
    if (
      isBootCriticalRpfPathNormalized(norm) ||
      norm.endsWith('.wgsl.pack') ||
      norm.endsWith('.pgim')
    ) {
      return IO_PRIORITY.HIGH;
    }
    return IO_PRIORITY.NORMAL;
  }

  function isBinkVideoPathNormalized(norm) {
    return norm.endsWith('.bk2') || norm.endsWith('.bik');
  }

  function isBinkVideoPath(pathOrRelPath) {
    return isBinkVideoPathNormalized(normalizePathForClassification(pathOrRelPath));
  }

  function isShaderPackPathNormalized(norm) {
    return norm.endsWith('.wgsl.pack');
  }

  function isShaderPackPath(pathOrRelPath) {
    return isShaderPackPathNormalized(normalizePathForClassification(pathOrRelPath));
  }

  function isUiFontRpfPathNormalized(norm) {
    if (!norm) {
      return false;
    }
    if (norm.endsWith('.rpf') || norm.endsWith('.ttpf') || norm.includes('.rpf/')) {
      return UI_FONT_PATH_RE.test(norm);
    }
    return false;
  }

  function isUiFontRpfPath(pathOrRelPath) {
    return isUiFontRpfPathNormalized(normalizePathForClassification(pathOrRelPath));
  }

  function isDirectFontOrUiAssetPath(norm) {
    return (
      norm.endsWith('.ttf') ||
      norm.endsWith('.otf') ||
      norm.endsWith('.woff') ||
      norm.endsWith('.woff2') ||
      norm.endsWith('.gfx')
    );
  }

  function isWorldStructureAssetPath(pathOrRelPath) {
    const norm = normalizePathForClassification(pathOrRelPath);
    if (!norm) {
      return false;
    }
    return WORLD_STRUCTURE_EXT_RE.test(norm);
  }

  function isWorldStreamingAssetPathNormalized(norm) {
    if (!norm) {
      return false;
    }
    return WORLD_STREAMING_EXT_RE.test(norm);
  }

  function isWorldStreamingAssetPath(pathOrRelPath) {
    return isWorldStreamingAssetPathNormalized(normalizePathForClassification(pathOrRelPath));
  }

  function classifyIoPriorityNormalized(norm) {
    if (!norm) {
      return IO_PRIORITY.NORMAL;
    }

    if (SPECULATIVE_PREFETCH_RE.test(norm)) {
      return IO_PRIORITY.PREFETCH;
    }

    const lastSlash = norm.lastIndexOf('/');
    const basename = lastSlash === -1 ? norm : norm.slice(lastSlash + 1);

    if (
      norm.endsWith('.wgsl.pack') ||
      norm.endsWith('.reflect.json') ||
      norm.endsWith('.reflect.bin') ||
      basename === 'boot-options.json' ||
      norm.endsWith('.pgim')
    ) {
      return IO_PRIORITY.CRITICAL;
    }

    if (
      isBinkVideoPathNormalized(norm) ||
      isBootCriticalRpfPathNormalized(norm) ||
      isUiFontRpfPathNormalized(norm) ||
      isDirectFontOrUiAssetPath(norm) ||
      WORLD_STRUCTURE_EXT_RE.test(norm)
    ) {
      return IO_PRIORITY.HIGH;
    }

    return IO_PRIORITY.NORMAL;
  }

  function classifyIoPriority(pathOrRelPath, explicitPriority) {
    if (isValidPriority(explicitPriority)) {
      return explicitPriority;
    }
    return classifyIoPriorityNormalized(normalizePathForClassification(pathOrRelPath));
  }

  function isAbortError(err) {
    return Boolean(
      err &&
      typeof err === 'object' &&
      (err.name === 'AbortError' || err.code === 'ABORT_ERR')
    );
  }

  function createAbortError(reason) {
    if (reason instanceof Error && reason.name === 'AbortError') {
      return reason;
    }
    const message =
      typeof reason === 'string' && reason.length > 0
        ? reason
        : reason instanceof Error && reason.message
          ? reason.message
          : 'The operation was aborted';
    const err = new Error(message);
    err.name = 'AbortError';
    err.code = 'ABORT_ERR';
    if (reason !== undefined && reason !== message) {
      err.cause = reason;
    }
    return err;
  }

  function extractHttpStatus(err) {
    if (!err || typeof err !== 'object') {
      return null;
    }
    const direct =
      typeof err.status === 'number'
        ? err.status
        : typeof err.statusCode === 'number'
          ? err.statusCode
          : null;
    if (direct !== null && Number.isInteger(direct) && direct >= 100 && direct <= 599) {
      return direct;
    }
    const message = typeof err.message === 'string' ? err.message : '';
    if (!message) {
      return null;
    }
    const match = /\b(?:HTTP|status(?:\s+code)?[:\s]+)\s*(\d{3})\b/i.exec(message);
    if (match) {
      const parsed = Number(match[1]);
      if (Number.isInteger(parsed) && parsed >= 100 && parsed <= 599) {
        return parsed;
      }
    }
    return null;
  }

  function isRetryableError(err) {
    if (!err || typeof err !== 'object') {
      return false;
    }
    if (isAbortError(err)) {
      return false;
    }
    if (typeof err.retryable === 'boolean') {
      return err.retryable;
    }

    const status = extractHttpStatus(err);
    if (status !== null) {
      return status === 429 || status === 408 || (status >= 500 && status <= 599);
    }

    if (
      err instanceof RangeError ||
      err instanceof SyntaxError ||
      err instanceof ReferenceError ||
      err instanceof URIError
    ) {
      return false;
    }

    const code = typeof err.code === 'string' ? err.code.toUpperCase() : '';
    if (code && RETRYABLE_ERROR_CODES.has(code)) {
      return true;
    }

    if (err.name === 'NetworkError' || err.name === 'TimeoutError') {
      return true;
    }

    const message = typeof err.message === 'string' ? err.message : '';
    if (
      /\binvalid\b/i.test(message) ||
      /must be a non-empty string/i.test(message) ||
      /no fetch implementation/i.test(message) ||
      /\bnot found\b/i.test(message) ||
      /\bENOENT\b/.test(message)
    ) {
      return false;
    }

    if (err instanceof TypeError) {
      return /fetch|network|load failed|connection|timeout|socket|reset|offline|dns/i.test(
        message
      );
    }

    return /network|fetch|timeout|timed out|econn|socket|temporar|transient|rate limit|too many requests|service unavailable|bad gateway|gateway timeout|overloaded|connection|reset|offline/i.test(
      message
    );
  }

  function validateAndStripPath(path) {
    if (typeof path !== 'string' || path.length === 0) {
      throw new TypeError('IoPriorityScheduler path must be a non-empty string');
    }
    const len = path.length;
    let start = 0;
    while (start < len && path.charCodeAt(start) === 0x2f) {
      start += 1;
    }
    if (start >= len) {
      throw new RangeError(`Invalid IoPriorityScheduler path: ${path}`);
    }
    let segStart = start;
    for (let i = start; i < len; i += 1) {
      const c = path.charCodeAt(i);
      if (c === 0x5c || c === 0) {
        throw new RangeError(`Invalid IoPriorityScheduler path: ${path}`);
      }
      if (c === 0x2f) {
        const segLen = i - segStart;
        if (
          segLen === 0 ||
          (segLen === 1 && path.charCodeAt(segStart) === 0x2e) ||
          (segLen === 2 &&
            path.charCodeAt(segStart) === 0x2e &&
            path.charCodeAt(segStart + 1) === 0x2e)
        ) {
          throw new RangeError(`Invalid IoPriorityScheduler path segment in: ${path}`);
        }
        segStart = i + 1;
      }
    }
    const tailLen = len - segStart;
    if (
      tailLen === 0 ||
      (tailLen === 1 && path.charCodeAt(segStart) === 0x2e) ||
      (tailLen === 2 &&
        path.charCodeAt(segStart) === 0x2e &&
        path.charCodeAt(segStart + 1) === 0x2e)
    ) {
      throw new RangeError(`Invalid IoPriorityScheduler path segment in: ${path}`);
    }
    return start === 0 ? path : path.slice(start);
  }

  function validateOffsetLength(offset, length) {
    if (!Number.isSafeInteger(offset) || offset < 0) {
      throw new RangeError(`Invalid read offset: ${offset}`);
    }
    if (!Number.isSafeInteger(length) || length < 0) {
      throw new RangeError(`Invalid read length: ${length}`);
    }
    if (offset > Number.MAX_SAFE_INTEGER - length) {
      throw new RangeError(`Read range overflows safe integer bounds: ${offset} + ${length}`);
    }
  }

  function validateReadArgs(path, offset, length) {
    validateAndStripPath(path);
    validateOffsetLength(offset, length);
  }

  function stripLeadingSlashes(path) {
    let start = 0;
    const len = path.length;
    while (start < len && path.charCodeAt(start) === 0x2f) {
      start += 1;
    }
    return start === 0 ? path : path.slice(start);
  }

  function makeReadKey(path, offset, length) {
    return `${stripLeadingSlashes(path)}\0${offset}\0${length}`;
  }

  class IoPriorityScheduler {
    constructor(options = {}) {
      if (!options || !options.rangeCache || typeof options.rangeCache.read !== 'function') {
        throw new TypeError(
          'IoPriorityScheduler requires options.rangeCache with a read(path, offset, length) method'
        );
      }

      this.rangeCache = options.rangeCache;
      this.maxConcurrency =
        Number.isInteger(options.maxConcurrency) && options.maxConcurrency > 0
          ? options.maxConcurrency
          : DEFAULT_MAX_CONCURRENCY;
      const rawPrefetchCap =
        options.maxPrefetchConcurrency !== undefined
          ? options.maxPrefetchConcurrency
          : options.prefetchConcurrencyCap;
      const defaultReservedForeground =
        this.maxConcurrency >= 4 ? 2 : this.maxConcurrency >= 2 ? 1 : 0;

      if (
        Number.isInteger(options.reservedForegroundSlots) &&
        options.reservedForegroundSlots >= 0
      ) {
        this.reservedForegroundSlots = Math.min(
          options.reservedForegroundSlots,
          Math.max(0, this.maxConcurrency - 1)
        );
      } else if (rawPrefetchCap === Infinity) {
        this.reservedForegroundSlots = 0;
      } else if (Number.isInteger(rawPrefetchCap) && rawPrefetchCap >= 0) {
        this.reservedForegroundSlots = Math.max(
          0,
          Math.min(defaultReservedForeground, this.maxConcurrency - rawPrefetchCap)
        );
      } else {
        this.reservedForegroundSlots = defaultReservedForeground;
      }

      if (rawPrefetchCap === Infinity) {
        this.maxPrefetchConcurrency = Infinity;
      } else if (Number.isInteger(rawPrefetchCap) && rawPrefetchCap >= 0) {
        this.maxPrefetchConcurrency = rawPrefetchCap;
      } else {
        this.maxPrefetchConcurrency =
          this.maxConcurrency === 1
            ? 1
            : Math.max(1, this.maxConcurrency - this.reservedForegroundSlots);
      }

      this.maxRetries =
        Number.isInteger(options.maxRetries) && options.maxRetries >= 0
          ? options.maxRetries
          : DEFAULT_MAX_RETRIES;
      this.baseRetryDelayMs =
        Number.isFinite(options.baseRetryDelayMs) && options.baseRetryDelayMs >= 0
          ? options.baseRetryDelayMs
          : DEFAULT_BASE_RETRY_DELAY_MS;
      this.maxRetryDelayMs =
        Number.isFinite(options.maxRetryDelayMs) && options.maxRetryDelayMs >= 0
          ? Math.min(0x7fffffff, Math.floor(options.maxRetryDelayMs))
          : DEFAULT_MAX_RETRY_DELAY_MS;
      this.readTimeoutMs =
        Number.isFinite(options.readTimeoutMs) && options.readTimeoutMs > 0
          ? Math.min(0x7fffffff, Math.floor(options.readTimeoutMs))
          : DEFAULT_READ_TIMEOUT_MS;
      this.agingThresholdMs =
        Number.isFinite(options.agingThresholdMs) && options.agingThresholdMs > 0
          ? options.agingThresholdMs
          : DEFAULT_AGING_THRESHOLD_MS;
      this.agingIntervalMs =
        Number.isFinite(options.agingIntervalMs) && options.agingIntervalMs > 0
          ? options.agingIntervalMs
          : DEFAULT_AGING_INTERVAL_MS;
      if (
        options.agingWindowMs === false ||
        options.agingWindowMs === null ||
        options.agingWindowMs === 0 ||
        options.agingWindowMs === Infinity ||
        (typeof options.agingWindowMs === 'number' && options.agingWindowMs <= 0)
      ) {
        this.agingWindowMs = 0;
      } else if (Number.isFinite(options.agingWindowMs) && options.agingWindowMs > 0) {
        this.agingWindowMs = options.agingWindowMs;
      } else {
        this.agingWindowMs = DEFAULT_AGING_WINDOW_MS;
      }
      this.dedupeInFlight =
        options.dedupeInFlight !== undefined
          ? Boolean(options.dedupeInFlight)
          : options.dedupe !== undefined
            ? Boolean(options.dedupe)
            : DEFAULT_DEDUPE_IN_FLIGHT;
      this.sleep = typeof options.sleep === 'function' ? options.sleep : defaultSleep;
      this.nowFn =
        typeof options.now === 'function'
          ? options.now
          : typeof options.nowFn === 'function'
            ? options.nowFn
            : defaultNow;

      this._queues = PRIORITY_LEVELS.map(() => new TaskQueue());
      this._activeByKey = new Map();
      this._pathInfoCache = new Map();
      this._slotFallbackTimers = new Set();
      this._lastDequeuedPromoted = false;
      this._draining = false;
      this._inFlight = 0;
      this._nextSeq = 1;

      this._stats = {
        enqueued: 0,
        dispatched: 0,
        completed: 0,
        failed: 0,
        cancelled: 0,
        retries: 0,
        readTimeouts: 0,
        deduped: 0,
        agedPromotions: 0,
        totalQueueWaitMs: 0,
        maxQueueWaitMs: 0,
        peakQueueDepth: 0,
        highPriorityCount: 0,
        preemptedCount: 0,
        foregroundPreemptions: 0,
        prefetchDeferredByCap: 0,
        binkVideoReads: 0,
        shaderPackReads: 0,
        uiFontReads: 0,
        worldAssetReads: 0,
      };

      this._byPriority = PRIORITY_LEVELS.map(() => ({
        scheduled: 0,
        enqueued: 0,
        inFlight: 0,
        completed: 0,
        failed: 0,
        cancelled: 0,
        retries: 0,
        deduped: 0,
        dispatched: 0,
        totalQueueWaitMs: 0,
        maxQueueWaitMs: 0,
        agedPromotions: 0,
      }));
    }

    _getPathInfo(path) {
      let info = this._pathInfoCache.get(path);
      if (info !== undefined) {
        return info;
      }
      const stripped = validateAndStripPath(path);
      const norm = normalizePathForClassification(path);
      const defaultPriority = classifyIoPriorityNormalized(norm);
      let telemetryKind = 0;
      if (isBinkVideoPathNormalized(norm)) {
        telemetryKind = 1;
      } else if (isShaderPackPathNormalized(norm)) {
        telemetryKind = 2;
      } else if (isUiFontRpfPathNormalized(norm)) {
        telemetryKind = 3;
      }
      const isWorldStreaming = isWorldStreamingAssetPathNormalized(norm);
      info = { stripped, defaultPriority, telemetryKind, isWorldStreaming };
      if (this._pathInfoCache.size >= MAX_PATH_INFO_CACHE) {
        const oldest = this._pathInfoCache.keys().next().value;
        if (oldest !== undefined) {
          this._pathInfoCache.delete(oldest);
        }
      }
      this._pathInfoCache.set(path, info);
      return info;
    }

    _recordScheduledTelemetry(pathInfo, priority) {
      this._byPriority[priority].scheduled += 1;
      if (priority <= IO_PRIORITY.HIGH) {
        this._stats.highPriorityCount += 1;
      }
      if (pathInfo.telemetryKind === 1) {
        this._stats.binkVideoReads += 1;
      } else if (pathInfo.telemetryKind === 2) {
        this._stats.shaderPackReads += 1;
      } else if (pathInfo.telemetryKind === 3) {
        this._stats.uiFontReads += 1;
      }
      if (pathInfo.isWorldStreaming) {
        this._stats.worldAssetReads += 1;
      }
    }

    _attachJoinedWaiter(existingTask, waiter, priority, signal) {
      this._stats.deduped += 1;
      this._byPriority[priority].deduped += 1;
      this._attachWaiterAbortListener(existingTask, waiter);
      if (signal !== null) {
        existingTask.hasSignal = true;
      }
      existingTask.waiters.push(waiter);
      // Prevent priority inversion when a higher-priority caller joins a queued read.
      if (existingTask.state === 'queued' && priority < existingTask.priority) {
        this._moveQueuedTask(existingTask, priority);
      }
      this._drain();
    }

    _enqueueNewTask(task, waiter) {
      this._attachWaiterAbortListener(task, waiter);
      task.waiters.push(waiter);
      if (task.key !== null) {
        this._activeByKey.set(task.key, task);
      }
      this._queues[task.priority].push(task);
      this._drain();
      this._updatePeakQueueDepth();
    }

    scheduleRead(path, offset, length, options = {}) {
      const opts = options && typeof options === 'object' ? options : null;
      const hasExplicitPriority = opts !== null && opts.priority !== undefined;
      const signal = opts !== null && opts.signal ? opts.signal : null;

      if (hasExplicitPriority && !isValidPriority(opts.priority)) {
        this._stats.failed += 1;
        return Promise.reject(new RangeError(`Invalid IO priority: ${opts.priority}`));
      }

      let pathInfo;
      let priority;
      try {
        pathInfo = this._getPathInfo(path);
        priority = hasExplicitPriority
          ? opts.priority
          : opts !== null && opts.prefetch === true
            ? IO_PRIORITY.PREFETCH
            : pathInfo.defaultPriority;
        validateOffsetLength(offset, length);
      } catch (err) {
        if (priority === undefined) {
          priority = hasExplicitPriority
            ? opts.priority
            : opts !== null && opts.prefetch === true
              ? IO_PRIORITY.PREFETCH
              : classifyIoPriority(path);
        }
        this._stats.failed += 1;
        this._byPriority[priority].failed += 1;
        return Promise.reject(err);
      }

      if (signal && signal.aborted) {
        this._stats.cancelled += 1;
        this._byPriority[priority].cancelled += 1;
        return Promise.reject(createAbortError(signal.reason));
      }

      this._recordScheduledTelemetry(pathInfo, priority);
      const key = this.dedupeInFlight ? `${pathInfo.stripped}\0${offset}\0${length}` : null;

      if (key !== null) {
        const existingTask = this._activeByKey.get(key);
        if (existingTask && existingTask.state !== 'settled' && !existingTask.allWaitersCancelled) {
          return new Promise((resolve, reject) => {
            const waiter = {
              priority,
              signal,
              resolve: existingTask.isReadInto
                ? (writtenOrBytes) => {
                    try {
                      if (isUint8ArrayView(writtenOrBytes)) {
                        resolve(writtenOrBytes);
                        return;
                      }
                      const written =
                        typeof writtenOrBytes === 'number' && writtenOrBytes > 0
                          ? writtenOrBytes
                          : 0;
                      if (written === 0) {
                        resolve(new Uint8Array(0));
                        return;
                      }
                      if (isDetachedDst(existingTask.dst)) {
                        reject(
                          new TypeError(
                            'IoPriorityScheduler.scheduleReadInto dst buffer is detached'
                          )
                        );
                        return;
                      }
                      const end = Math.min(
                        existingTask.dst.byteLength,
                        existingTask.dstOffset + written
                      );
                      resolve(existingTask.dst.slice(existingTask.dstOffset, end));
                    } catch (sliceErr) {
                      reject(sliceErr);
                    }
                  }
                : resolve,
              reject,
              settled: false,
              deduped: true,
              onAbort: null,
            };
            this._attachJoinedWaiter(existingTask, waiter, priority, signal);
          });
        }
      }

      this._stats.enqueued += 1;
      this._byPriority[priority].enqueued += 1;

      return new Promise((resolve, reject) => {
        const task = {
          seq: this._nextSeq++,
          key,
          path,
          offset,
          length,
          priority,
          enqueuedAtMs: this._now(),
          state: 'queued',
          waiters: [],
          hasSignal: signal !== null,
          allWaitersCancelled: false,
          cancelError: null,
          onAllCancelled: null,
          _countedCapDeferral: false,
          _prev: null,
          _next: null,
          _queue: null,
        };
        const waiter = {
          priority,
          signal,
          resolve,
          reject,
          settled: false,
          deduped: false,
          onAbort: null,
        };
        this._enqueueNewTask(task, waiter);
      });
    }

    /**
     * Priority-scheduled zero-copy read directly into caller-provided `dst` at `dstOffset`.
     * Uses `rangeCache.readInto()` when available (eliminating intermediate Uint8Array copies),
     * deduplicates onto matching in-flight `scheduleRead` / `scheduleReadInto` tasks, and enforces
     * full priority ordering, concurrency caps, retries, and AbortSignal cancellation.
     */
    scheduleReadInto(path, offset, length, dst, dstOffset = 0, options = {}) {
      const opts = options && typeof options === 'object' ? options : null;
      const hasExplicitPriority = opts !== null && opts.priority !== undefined;
      const signal = opts !== null && opts.signal ? opts.signal : null;

      if (hasExplicitPriority && !isValidPriority(opts.priority)) {
        this._stats.failed += 1;
        return Promise.reject(new RangeError(`Invalid IO priority: ${opts.priority}`));
      }

      let pathInfo;
      let priority;
      try {
        pathInfo = this._getPathInfo(path);
        priority = hasExplicitPriority
          ? opts.priority
          : opts !== null && opts.prefetch === true
            ? IO_PRIORITY.PREFETCH
            : pathInfo.defaultPriority;
        validateOffsetLength(offset, length);
        if (!isUint8ArrayView(dst)) {
          throw new TypeError('IoPriorityScheduler.scheduleReadInto requires a Uint8Array dst');
        }
        if (isDetachedDst(dst)) {
          throw new TypeError('IoPriorityScheduler.scheduleReadInto dst buffer is detached');
        }
        if (!Number.isSafeInteger(dstOffset) || dstOffset < 0 || dstOffset > dst.byteLength) {
          throw new RangeError(`Invalid dstOffset: ${dstOffset}`);
        }
      } catch (err) {
        if (priority === undefined) {
          priority = hasExplicitPriority
            ? opts.priority
            : opts !== null && opts.prefetch === true
              ? IO_PRIORITY.PREFETCH
              : classifyIoPriority(path);
        }
        this._stats.failed += 1;
        this._byPriority[priority].failed += 1;
        return Promise.reject(err);
      }

      if (signal && signal.aborted) {
        this._stats.cancelled += 1;
        this._byPriority[priority].cancelled += 1;
        return Promise.reject(createAbortError(signal.reason));
      }

      const effectiveLen = Math.min(length, dst.byteLength - dstOffset);
      if (effectiveLen === 0) {
        this._byPriority[priority].scheduled += 1;
        this._stats.completed += 1;
        this._byPriority[priority].completed += 1;
        return Promise.resolve(0);
      }

      this._recordScheduledTelemetry(pathInfo, priority);
      const key = this.dedupeInFlight ? `${pathInfo.stripped}\0${offset}\0${effectiveLen}` : null;

      if (key !== null) {
        const existingTask = this._activeByKey.get(key);
        if (existingTask && existingTask.state !== 'settled' && !existingTask.allWaitersCancelled) {
          return new Promise((resolve, reject) => {
            const waiter = {
              priority,
              signal,
              dst,
              dstOffset,
              effectiveLen,
              isReadIntoPrimary: false,
              resolve: (writtenOrBytes) => {
                try {
                  if (waiter.isReadIntoPrimary && typeof writtenOrBytes === 'number') {
                    resolve(writtenOrBytes > 0 ? writtenOrBytes : 0);
                    return;
                  }
                  if (isDetachedDst(dst)) {
                    reject(
                      new TypeError('IoPriorityScheduler.scheduleReadInto dst buffer is detached')
                    );
                    return;
                  }
                  if (isUint8ArrayView(writtenOrBytes)) {
                    const copyLen = Math.min(
                      writtenOrBytes.byteLength,
                      effectiveLen,
                      dst.byteLength - dstOffset
                    );
                    copyBytesIntoDst(writtenOrBytes, 0, copyLen, dst, dstOffset);
                    resolve(copyLen > 0 ? copyLen : 0);
                  } else if (typeof writtenOrBytes === 'number' && writtenOrBytes > 0) {
                    if (isDetachedDst(existingTask.dst)) {
                      reject(
                        new TypeError('IoPriorityScheduler.scheduleReadInto dst buffer is detached')
                      );
                      return;
                    }
                    const copyLen = Math.min(
                      writtenOrBytes,
                      effectiveLen,
                      dst.byteLength - dstOffset,
                      existingTask.dst.byteLength - existingTask.dstOffset
                    );
                    copyBytesIntoDst(
                      existingTask.dst,
                      existingTask.dstOffset,
                      copyLen,
                      dst,
                      dstOffset
                    );
                    resolve(copyLen > 0 ? copyLen : 0);
                  } else {
                    resolve(0);
                  }
                } catch (copyErr) {
                  reject(copyErr);
                }
              },
              reject,
              settled: false,
              deduped: true,
              onAbort: null,
            };
            this._attachJoinedWaiter(existingTask, waiter, priority, signal);
          });
        }
      }

      this._stats.enqueued += 1;
      this._byPriority[priority].enqueued += 1;

      return new Promise((resolve, reject) => {
        const task = {
          seq: this._nextSeq++,
          key,
          path,
          offset,
          length: effectiveLen,
          dst,
          dstOffset,
          isReadInto: true,
          priority,
          enqueuedAtMs: this._now(),
          state: 'queued',
          waiters: [],
          hasSignal: signal !== null,
          allWaitersCancelled: false,
          cancelError: null,
          onAllCancelled: null,
          _countedCapDeferral: false,
          _prev: null,
          _next: null,
          _queue: null,
        };
        const waiter = {
          priority,
          signal,
          dst,
          dstOffset,
          effectiveLen,
          isReadIntoPrimary: true,
          resolve,
          reject,
          settled: false,
          deduped: false,
          onAbort: null,
        };
        this._enqueueNewTask(task, waiter);
      });
    }

    schedulePrefetchList(entries, options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      const signal = opts.signal || null;

      const rawList = Array.isArray(entries)
        ? entries
        : entries && Array.isArray(entries.entries)
          ? entries.entries
          : [];

      const promises = [];
      for (let i = 0; i < rawList.length; i += 1) {
        const entry = rawList[i];
        if (!entry || typeof entry.path !== 'string' || entry.path.length === 0) {
          continue;
        }
        let offset = 0;
        if (entry.offset !== undefined) {
          if (!Number.isSafeInteger(entry.offset) || entry.offset < 0) {
            continue;
          }
          offset = entry.offset;
        }
        const length =
          Number.isSafeInteger(entry.length) && entry.length >= 0 ? entry.length : 0;
        if (length === 0 || offset > Number.MAX_SAFE_INTEGER - length) {
          continue;
        }
        promises.push(
          this.scheduleRead(entry.path, offset, length, {
            priority: IO_PRIORITY.PREFETCH,
            signal,
          })
        );
      }

      return Promise.allSettled(promises).then((outcomes) => {
        let completed = 0;
        let cancelled = 0;
        let failed = 0;
        for (let i = 0; i < outcomes.length; i += 1) {
          const outcome = outcomes[i];
          if (outcome.status === 'fulfilled') {
            completed += 1;
          } else if (isAbortError(outcome.reason)) {
            cancelled += 1;
          } else {
            failed += 1;
          }
        }
        return {
          requested: rawList.length,
          scheduled: promises.length,
          completed,
          cancelled,
          failed,
        };
      });
    }

    cancelPrefetch() {
      const queue = this._queues[IO_PRIORITY.PREFETCH];
      if (queue.length === 0) {
        return 0;
      }
      let count = 0;
      const err = createAbortError('Prefetch cancelled');
      queue.drainAll((task) => {
        if (task.state === 'settled') {
          return;
        }
        count += this._cancelAllWaiters(task, err);
      });
      return count;
    }

    clear(reason = 'Scheduler cleared') {
      let cancelledCount = 0;
      let clearErr = null;
      for (let i = 0; i < PRIORITY_LEVELS.length; i += 1) {
        const queue = this._queues[PRIORITY_LEVELS[i]];
        if (queue.length === 0) {
          continue;
        }
        queue.drainAll((task) => {
          this._deleteActiveKey(task);
          if (task.state === 'settled') {
            return;
          }
          task.state = 'settled';
          const waiters = task.waiters;
          const waiterCount = waiters.length;
          for (let k = 0; k < waiterCount; k += 1) {
            const waiter = waiters[k];
            this._detachWaiterAbortListener(waiter);
            if (!waiter.settled) {
              waiter.settled = true;
              if (clearErr === null) {
                clearErr = createAbortError(reason);
              }
              waiter.reject(clearErr);
              cancelledCount += 1;
            }
          }
          waiters.length = 0;
        });
      }
      this._activeByKey.clear();
      this._resetCounters();
      if (this._inFlight === 0) {
        this._nextSeq = 1;
      }
      return cancelledCount;
    }

    reset() {
      return this.clear('Scheduler reset');
    }

    destroy(reason = 'Scheduler destroyed') {
      const cancelled = this.clear(reason);
      this._pathInfoCache.clear();
      if (this._slotFallbackTimers.size > 0 && typeof clearTimeout === 'function') {
        for (const timer of this._slotFallbackTimers) {
          clearTimeout(timer);
        }
        this._slotFallbackTimers.clear();
      }
      return cancelled;
    }

    resetStats() {
      this._resetCounters();
    }

    getStats() {
      const byPriority = {};
      const avgQueueWaitMsByPriority = {};
      const tierWaitMs = {};
      const priorityCounts = {};
      const activeByPriority = {};
      let queued = 0;

      for (let i = 0; i < PRIORITY_LEVELS.length; i += 1) {
        const level = PRIORITY_LEVELS[i];
        const name = PRIORITY_NAMES[level];
        const levelQueued = this._queues[level].length;
        const counters = this._byPriority[level];
        const avgQueueWaitMs =
          counters.dispatched > 0 ? counters.totalQueueWaitMs / counters.dispatched : 0;
        queued += levelQueued;
        avgQueueWaitMsByPriority[name] = avgQueueWaitMs;
        tierWaitMs[name] = {
          avg: avgQueueWaitMs,
          max: counters.maxQueueWaitMs,
          total: counters.totalQueueWaitMs,
        };
        priorityCounts[name] = counters.scheduled;
        activeByPriority[name] = counters.inFlight;
        byPriority[name] = {
          priority: level,
          scheduled: counters.scheduled,
          enqueued: counters.enqueued,
          queued: levelQueued,
          inFlight: counters.inFlight,
          completed: counters.completed,
          failed: counters.failed,
          cancelled: counters.cancelled,
          retries: counters.retries,
          deduped: counters.deduped,
          dispatched: counters.dispatched,
          avgQueueWaitMs,
          maxQueueWaitMs: counters.maxQueueWaitMs,
          agedPromotions: counters.agedPromotions,
          promotions: counters.agedPromotions,
          promotedByAgingCount: counters.agedPromotions,
          starvationPromotions: counters.agedPromotions,
        };
      }

      const avgQueueWaitMs =
        this._stats.dispatched > 0 ? this._stats.totalQueueWaitMs / this._stats.dispatched : 0;

      return {
        queued,
        inFlight: this._inFlight,
        enqueued: this._stats.enqueued,
        dispatched: this._stats.dispatched,
        completed: this._stats.completed,
        failed: this._stats.failed,
        cancelled: this._stats.cancelled,
        retries: this._stats.retries,
        readTimeouts: this._stats.readTimeouts,
        deduped: this._stats.deduped,
        agedPromotions: this._stats.agedPromotions,
        promotions: this._stats.agedPromotions,
        promotedByAgingCount: this._stats.agedPromotions,
        starvationPromotions: this._stats.agedPromotions,
        avgQueueWaitMs,
        maxQueueWaitMs: this._stats.maxQueueWaitMs,
        peakQueueDepth: this._stats.peakQueueDepth,
        avgWaitMs: avgQueueWaitMs,
        maxWaitMs: this._stats.maxQueueWaitMs,
        highPriorityCount: this._stats.highPriorityCount,
        preemptedCount: this._stats.preemptedCount,
        foregroundPreemptions: this._stats.foregroundPreemptions,
        prefetchDeferredByCap: this._stats.prefetchDeferredByCap,
        reservedForegroundSlots: this.reservedForegroundSlots,
        maxPrefetchConcurrency: this.maxPrefetchConcurrency,
        binkVideoReads: this._stats.binkVideoReads,
        shaderPackReads: this._stats.shaderPackReads,
        uiFontReads: this._stats.uiFontReads,
        worldAssetReads: this._stats.worldAssetReads,
        activeByPriority,
        priorityCounts,
        avgQueueWaitMsByPriority,
        tierWaitMs,
        byPriority,
      };
    }

    _now() {
      const value = this.nowFn();
      return Number.isFinite(value) ? value : 0;
    }

    _getQueuedCount() {
      let total = 0;
      for (let i = 0; i < PRIORITY_LEVELS.length; i += 1) {
        total += this._queues[PRIORITY_LEVELS[i]].length;
      }
      return total;
    }

    _updatePeakQueueDepth() {
      const queued = this._getQueuedCount();
      if (queued > this._stats.peakQueueDepth) {
        this._stats.peakQueueDepth = queued;
      }
    }

    _hasEarlierLowerPriorityQueued(task) {
      const seq = task.seq;
      const taskPrio = task.priority;
      for (let i = 0; i < PRIORITY_LEVELS.length; i += 1) {
        const level = PRIORITY_LEVELS[i];
        if (level <= taskPrio) {
          continue;
        }
        if (this._queues[level].hasEarlierSeq(seq)) {
          return true;
        }
      }
      return false;
    }

    _resetCounters() {
      this._stats.enqueued = 0;
      this._stats.dispatched = 0;
      this._stats.completed = 0;
      this._stats.failed = 0;
      this._stats.cancelled = 0;
      this._stats.retries = 0;
      this._stats.readTimeouts = 0;
      this._stats.deduped = 0;
      this._stats.agedPromotions = 0;
      this._stats.totalQueueWaitMs = 0;
      this._stats.maxQueueWaitMs = 0;
      this._stats.peakQueueDepth = 0;
      this._stats.highPriorityCount = 0;
      this._stats.preemptedCount = 0;
      this._stats.foregroundPreemptions = 0;
      this._stats.prefetchDeferredByCap = 0;
      this._stats.binkVideoReads = 0;
      this._stats.shaderPackReads = 0;
      this._stats.uiFontReads = 0;
      this._stats.worldAssetReads = 0;

      for (let i = 0; i < PRIORITY_LEVELS.length; i += 1) {
        const counters = this._byPriority[PRIORITY_LEVELS[i]];
        counters.scheduled = 0;
        counters.enqueued = 0;
        counters.completed = 0;
        counters.failed = 0;
        counters.cancelled = 0;
        counters.retries = 0;
        counters.deduped = 0;
        counters.dispatched = 0;
        counters.totalQueueWaitMs = 0;
        counters.maxQueueWaitMs = 0;
        counters.agedPromotions = 0;
      }
    }

    _deleteActiveKey(task) {
      if (task && task.key && this._activeByKey.get(task.key) === task) {
        this._activeByKey.delete(task.key);
      }
    }

    _detachWaiterAbortListener(waiter) {
      if (
        waiter.signal &&
        waiter.onAbort &&
        typeof waiter.signal.removeEventListener === 'function'
      ) {
        waiter.signal.removeEventListener('abort', waiter.onAbort);
      }
      waiter.onAbort = null;
    }

    _attachWaiterAbortListener(task, waiter) {
      if (!waiter.signal || typeof waiter.signal.addEventListener !== 'function') {
        return;
      }
      const onAbort = () => {
        this._abortWaiter(task, waiter, createAbortError(waiter.signal.reason));
      };
      waiter.onAbort = onAbort;
      waiter.signal.addEventListener('abort', onAbort, { once: true });
    }

    _removeQueuedTask(task) {
      this._queues[task.priority].remove(task);
    }

    _moveQueuedTask(task, newPriority) {
      if (task.state !== 'queued' || task.priority === newPriority) {
        return;
      }
      this._queues[task.priority].remove(task);
      task.priority = newPriority;
      // Preserve (enqueuedAtMs, seq) order so targetQueue.head stays the oldest task
      // for accurate priority-aging checks.
      this._queues[newPriority].insertOrdered(task);
    }

    _promoteNextReadIntoPrimary(task) {
      for (let i = 0; i < task.waiters.length; i += 1) {
        const w = task.waiters[i];
        if (!w.settled && w.dst && !isDetachedDst(w.dst)) {
          w.isReadIntoPrimary = true;
          task.dst = w.dst;
          task.dstOffset = w.dstOffset;
          return true;
        }
      }
      task.isReadInto = false;
      task.dst = null;
      task.dstOffset = 0;
      return false;
    }

    _handleDetachedPrimaryDst(task) {
      if (task.waiters.length <= 1) {
        return false;
      }
      for (let i = task.waiters.length - 1; i >= 0; i -= 1) {
        const w = task.waiters[i];
        if (w.isReadIntoPrimary) {
          task.waiters.splice(i, 1);
          this._detachWaiterAbortListener(w);
          if (!w.settled) {
            w.settled = true;
            this._stats.failed += 1;
            this._byPriority[w.priority].failed += 1;
            try {
              w.reject(
                new TypeError('IoPriorityScheduler.scheduleReadInto dst buffer is detached')
              );
            } catch {
              // Isolate waiter rejection errors.
            }
          }
          break;
        }
      }
      this._promoteNextReadIntoPrimary(task);
      return true;
    }

    _copyReadBytesToTaskDst(bytes, length, dst, dstOffset) {
      if (isDetachedDst(dst)) {
        throw new TypeError('IoPriorityScheduler.scheduleReadInto dst buffer is detached');
      }
      if (!isUint8ArrayView(bytes)) {
        return 0;
      }
      const copyLen = Math.min(bytes.byteLength, length, dst.byteLength - dstOffset);
      copyBytesIntoDst(bytes, 0, copyLen, dst, dstOffset);
      return copyLen > 0 ? copyLen : 0;
    }

    _abortWaiter(task, waiter, abortErr) {
      if (waiter.settled) {
        return;
      }
      waiter.settled = true;
      this._detachWaiterAbortListener(waiter);
      const idx = task.waiters.indexOf(waiter);
      if (idx !== -1) {
        task.waiters.splice(idx, 1);
      }
      this._stats.cancelled += 1;
      this._byPriority[waiter.priority].cancelled += 1;
      waiter.reject(abortErr);

      if (task.state === 'settled') {
        return;
      }

      if (task.waiters.length === 0) {
        if (task.state === 'queued') {
          this._removeQueuedTask(task);
          this._deleteActiveKey(task);
          task.state = 'settled';
        } else if (task.state === 'in_flight') {
          task.allWaitersCancelled = true;
          task.cancelError = abortErr;
          this._deleteActiveKey(task);
          if (task.onAllCancelled) {
            const onCancel = task.onAllCancelled;
            task.onAllCancelled = null;
            onCancel(abortErr);
          }
        }
        return;
      }

      if (task.state === 'queued') {
        if (task.isReadInto && waiter.isReadIntoPrimary) {
          this._promoteNextReadIntoPrimary(task);
        }
        let bestPriority = IO_PRIORITY.PREFETCH;
        for (let i = 0; i < task.waiters.length; i += 1) {
          if (task.waiters[i].priority < bestPriority) {
            bestPriority = task.waiters[i].priority;
          }
        }
        if (bestPriority !== task.priority) {
          this._moveQueuedTask(task, bestPriority);
        }
      }
    }

    _completeTask(task, value) {
      if (task.state === 'settled') return;
      task.state = 'settled';
      this._deleteActiveKey(task);
      const waiterList = task.waiters;
      const waiterCount = waiterList.length;
      if (waiterCount === 0) {
        return;
      }
      if (waiterCount === 1) {
        const waiter = waiterList[0];
        waiterList.length = 0;
        this._detachWaiterAbortListener(waiter);
        if (waiter.settled) return;
        if (waiter.signal && waiter.signal.aborted) {
          waiter.settled = true;
          this._stats.cancelled += 1;
          this._byPriority[waiter.priority].cancelled += 1;
          try {
            waiter.reject(createAbortError(waiter.signal.reason));
          } catch {
            // Isolate waiter rejection errors.
          }
          return;
        }
        waiter.settled = true;
        this._stats.completed += 1;
        this._byPriority[task.priority].completed += 1;
        try {
          waiter.resolve(value);
        } catch {
          // Isolate waiter callback errors.
        }
        return;
      }
      const waiters = waiterList;
      task.waiters = [];
      let resolvedAny = false;
      for (let i = 0; i < waiterCount; i += 1) {
        const waiter = waiters[i];
        this._detachWaiterAbortListener(waiter);
        if (waiter.settled) continue;
        if (waiter.signal && waiter.signal.aborted) {
          waiter.settled = true;
          this._stats.cancelled += 1;
          this._byPriority[waiter.priority].cancelled += 1;
          try {
            waiter.reject(createAbortError(waiter.signal.reason));
          } catch {
            // Isolate waiter rejection errors.
          }
          continue;
        }
        waiter.settled = true;
        resolvedAny = true;
        try {
          waiter.resolve(value);
        } catch {
          // Isolate a single throwing waiter so remaining coalesced callers never hang.
        }
      }
      if (resolvedAny) {
        this._stats.completed += 1;
        this._byPriority[task.priority].completed += 1;
      }
    }

    _failTask(task, err) {
      if (task.state === 'settled') return;
      task.state = 'settled';
      this._deleteActiveKey(task);
      const waiterList = task.waiters;
      const waiterCount = waiterList.length;
      if (waiterCount === 0) {
        return;
      }
      if (waiterCount === 1) {
        const waiter = waiterList[0];
        waiterList.length = 0;
        this._detachWaiterAbortListener(waiter);
        if (waiter.settled) return;
        waiter.settled = true;
        this._stats.failed += 1;
        this._byPriority[task.priority].failed += 1;
        try {
          waiter.reject(err);
        } catch {
          // Isolate waiter rejection errors.
        }
        return;
      }
      const waiters = waiterList;
      task.waiters = [];
      let failedAny = false;
      for (let i = 0; i < waiterCount; i += 1) {
        const waiter = waiters[i];
        this._detachWaiterAbortListener(waiter);
        if (waiter.settled) continue;
        waiter.settled = true;
        failedAny = true;
        try {
          waiter.reject(err);
        } catch {
          // Isolate a single throwing waiter so remaining coalesced callers never hang.
        }
      }
      if (failedAny) {
        this._stats.failed += 1;
        this._byPriority[task.priority].failed += 1;
      }
    }

    _cancelAllWaiters(task, err) {
      if (task.state === 'settled') return 0;
      task.state = 'settled';
      this._deleteActiveKey(task);
      const waiterList = task.waiters;
      const waiterCount = waiterList.length;
      if (waiterCount === 0) {
        return 0;
      }
      if (waiterCount === 1) {
        const waiter = waiterList[0];
        waiterList.length = 0;
        this._detachWaiterAbortListener(waiter);
        if (waiter.settled) return 0;
        waiter.settled = true;
        this._stats.cancelled += 1;
        this._byPriority[waiter.priority].cancelled += 1;
        try {
          waiter.reject(err);
        } catch {
          // Isolate waiter rejection errors.
        }
        return 1;
      }
      const waiters = waiterList;
      task.waiters = [];
      let count = 0;
      for (let i = 0; i < waiterCount; i += 1) {
        const waiter = waiters[i];
        this._detachWaiterAbortListener(waiter);
        if (waiter.settled) continue;
        waiter.settled = true;
        this._stats.cancelled += 1;
        this._byPriority[waiter.priority].cancelled += 1;
        try {
          waiter.reject(err);
        } catch {
          // Isolate a single throwing waiter so remaining coalesced callers never hang.
        }
        count += 1;
      }
      return count;
    }

    _canDispatchPrefetch(isPromoted) {
      if (isPromoted) {
        return true;
      }
      const activePrefetch = this._byPriority[IO_PRIORITY.PREFETCH].inFlight;
      if (activePrefetch >= this.maxPrefetchConcurrency) {
        return false;
      }
      if (this.reservedForegroundSlots > 0) {
        const foregroundInFlight =
          this._byPriority[IO_PRIORITY.CRITICAL].inFlight +
          this._byPriority[IO_PRIORITY.HIGH].inFlight;
        const remainingReserved = Math.max(0, this.reservedForegroundSlots - foregroundInFlight);
        const freeSlotsAfter = this.maxConcurrency - (this._inFlight + 1);
        if (freeSlotsAfter < remainingReserved) {
          return false;
        }
      }
      return true;
    }

    _recordPrefetchCapDeferral() {
      const head = this._queues[IO_PRIORITY.PREFETCH].head;
      if (head !== null && !head._countedCapDeferral) {
        head._countedCapDeferral = true;
        this._stats.prefetchDeferredByCap += 1;
      }
    }

    _dequeueNext(nowMs) {
      this._lastDequeuedPromoted = false;
      const queues = this._queues;
      const thresholdMs = this.agingThresholdMs;
      const intervalMs = this.agingIntervalMs;
      const windowMs = this.agingWindowMs;

      // Zero-loop fast path for CRITICAL or strict non-aging priority dispatch.
      if (thresholdMs === 0 && intervalMs === 0) {
        if (queues[0].head !== null) {
          return queues[0].shift();
        }
        if (windowMs === 0) {
          if (queues[1].head !== null) return queues[1].shift();
          if (queues[2].head !== null) return queues[2].shift();
          if (queues[3].head !== null) {
            if (this._canDispatchPrefetch(false)) return queues[3].shift();
            this._recordPrefetchCapDeferral();
          }
          return null;
        }
      }

      // Unified single-pass scan across priority tiers for agingThresholdMs / agingIntervalMs / agingWindowMs.
      const prefetchHardCapped =
        this._byPriority[IO_PRIORITY.PREFETCH].inFlight >= this.maxPrefetchConcurrency;
      const prefetchAllowed = !prefetchHardCapped && this._canDispatchPrefetch(false);
      const useInterval = intervalMs > 0;
      const ageUnitMs = useInterval ? intervalMs : windowMs;
      const ageMinLevel = useInterval ? IO_PRIORITY.CRITICAL : IO_PRIORITY.HIGH;
      const startLevel = thresholdMs === 0 && intervalMs === 0 ? 1 : 0;

      let rawStrictLevel = -1;
      let eligibleStrictLevel = -1;
      let bestStarvedLevel = -1;
      let bestStarvedEnq = Infinity;
      let bestStarvedSeq = Infinity;
      let bestAgedLevel = -1;
      let bestAgedEff = Infinity;
      let bestAgedEnq = Infinity;
      let bestAgedSeq = Infinity;

      for (let level = startLevel; level <= 3; level += 1) {
        const head = queues[level].head;
        if (head === null) continue;
        if (rawStrictLevel === -1) rawStrictLevel = level;
        if (eligibleStrictLevel === -1 && (level !== IO_PRIORITY.PREFETCH || prefetchAllowed)) {
          eligibleStrictLevel = level;
        }
        if (level === IO_PRIORITY.PREFETCH && prefetchHardCapped) continue;
        const rawWaitMs = nowMs - head.enqueuedAtMs;
        if (thresholdMs > 0 && rawWaitMs >= thresholdMs) {
          if (
            bestStarvedLevel === -1 ||
            head.enqueuedAtMs < bestStarvedEnq ||
            (head.enqueuedAtMs === bestStarvedEnq &&
              (level < bestStarvedLevel ||
                (level === bestStarvedLevel && head.seq < bestStarvedSeq)))
          ) {
            bestStarvedLevel = level;
            bestStarvedEnq = head.enqueuedAtMs;
            bestStarvedSeq = head.seq;
          }
        }
        if (ageUnitMs > 0 && (useInterval || level !== IO_PRIORITY.CRITICAL)) {
          const waitMs = rawWaitMs > 0 ? rawWaitMs : 0;
          const eff =
            waitMs >= ageUnitMs
              ? Math.max(ageMinLevel, level - Math.floor(waitMs / ageUnitMs))
              : level;
          if (level === IO_PRIORITY.PREFETCH && !prefetchAllowed && eff >= IO_PRIORITY.PREFETCH) {
            continue;
          }
          if (
            bestAgedLevel === -1 ||
            eff < bestAgedEff ||
            (eff === bestAgedEff &&
              (head.enqueuedAtMs < bestAgedEnq ||
                (head.enqueuedAtMs === bestAgedEnq &&
                  (level < bestAgedLevel || (level === bestAgedLevel && head.seq < bestAgedSeq)))))
          ) {
            bestAgedLevel = level;
            bestAgedEff = eff;
            bestAgedEnq = head.enqueuedAtMs;
            bestAgedSeq = head.seq;
          }
        }
      }

      if (rawStrictLevel === -1) return null;
      if (bestStarvedLevel !== -1) {
        this._lastDequeuedPromoted = bestStarvedLevel > rawStrictLevel;
        return queues[bestStarvedLevel].shift();
      }
      if (ageUnitMs > 0) {
        if (!useInterval && rawStrictLevel === IO_PRIORITY.CRITICAL) {
          return queues[IO_PRIORITY.CRITICAL].shift();
        }
        if (bestAgedLevel !== -1) {
          this._lastDequeuedPromoted = bestAgedLevel > rawStrictLevel;
          return queues[bestAgedLevel].shift();
        }
        if (!prefetchAllowed && queues[IO_PRIORITY.PREFETCH].head !== null) {
          this._recordPrefetchCapDeferral();
          return null;
        }
      }
      if (eligibleStrictLevel === -1) {
        if (!prefetchAllowed && queues[IO_PRIORITY.PREFETCH].head !== null) {
          this._recordPrefetchCapDeferral();
        }
        return null;
      }
      return queues[eligibleStrictLevel].shift();
    }

    _drain() {
      if (this._draining || this._inFlight >= this.maxConcurrency) {
        return;
      }
      const queues = this._queues;
      if (
        queues[0].length === 0 &&
        queues[1].length === 0 &&
        queues[2].length === 0 &&
        queues[3].length === 0
      ) {
        return;
      }
      const nowMs = this._now();
      this._draining = true;
      try {
        while (this._inFlight < this.maxConcurrency) {
          const task = this._dequeueNext(nowMs);
          if (!task) {
            return;
          }
          const promoted = this._lastDequeuedPromoted;
          if (task.state === 'settled') {
            continue;
          }

          // Guard against signals marked aborted without firing an event.
          if (task.hasSignal) {
            let primaryAborted = false;
            for (let i = task.waiters.length - 1; i >= 0; i -= 1) {
              const waiter = task.waiters[i];
              if (waiter.signal && waiter.signal.aborted) {
                if (waiter.isReadIntoPrimary) {
                  primaryAborted = true;
                }
                task.waiters.splice(i, 1);
                this._detachWaiterAbortListener(waiter);
                if (!waiter.settled) {
                  waiter.settled = true;
                  this._stats.cancelled += 1;
                  this._byPriority[waiter.priority].cancelled += 1;
                  waiter.reject(createAbortError(waiter.signal.reason));
                }
              }
            }
            if (task.waiters.length === 0) {
              this._deleteActiveKey(task);
              task.state = 'settled';
              continue;
            }
            if (primaryAborted && task.isReadInto) {
              this._promoteNextReadIntoPrimary(task);
            }
          }

          task.state = 'in_flight';

          const waitMs = Math.max(0, nowMs - task.enqueuedAtMs);
          const prioStats = this._byPriority[task.priority];
          this._stats.dispatched += 1;
          this._stats.totalQueueWaitMs += waitMs;
          prioStats.dispatched += 1;
          prioStats.totalQueueWaitMs += waitMs;
          if (waitMs > prioStats.maxQueueWaitMs) {
            prioStats.maxQueueWaitMs = waitMs;
          }
          if (waitMs > this._stats.maxQueueWaitMs) {
            this._stats.maxQueueWaitMs = waitMs;
          }
          if (promoted) {
            this._stats.agedPromotions += 1;
            prioStats.agedPromotions += 1;
          } else if (this._hasEarlierLowerPriorityQueued(task)) {
            this._stats.preemptedCount += 1;
            if (task.priority <= IO_PRIORITY.HIGH) {
              this._stats.foregroundPreemptions += 1;
            }
          }

          this._inFlight += 1;
          prioStats.inFlight += 1;
          this._runTask(task);
        }
      } finally {
        this._draining = false;
      }
    }

    _awaitTaskOrAbort(promise, task, timeoutMs = 0, onCleanup = null) {
      if (task.allWaitersCancelled) {
        promise.catch(() => {});
        if (typeof onCleanup === 'function') {
          onCleanup();
        }
        return Promise.reject(task.cancelError || createAbortError('The operation was aborted'));
      }
      return new Promise((resolve, reject) => {
        let done = false;
        let timeoutTimer = null;
        const finish = (cb, arg) => {
          if (done) return;
          done = true;
          if (timeoutTimer !== null && typeof clearTimeout === 'function') {
            clearTimeout(timeoutTimer);
            timeoutTimer = null;
          }
          if (task.onAllCancelled === onTaskCancel) {
            task.onAllCancelled = null;
          }
          if (typeof onCleanup === 'function') {
            onCleanup();
          }
          cb(arg);
        };
        const onTaskCancel = (err) => {
          if (done) return;
          promise.catch(() => {});
          finish(reject, err);
        };
        task.onAllCancelled = onTaskCancel;
        if (timeoutMs > 0 && typeof setTimeout === 'function') {
          timeoutTimer = setTimeout(() => {
            timeoutTimer = null;
            if (done) return;
            promise.catch(() => {});
            finish(reject, createTimeoutError(timeoutMs));
          }, timeoutMs);
        }
        promise.then(
          (val) => finish(resolve, val),
          (err) => finish(reject, err)
        );
      });
    }

    _runTask(task) {
      const { path, offset, length, priority } = task;
      const prioStats = this._byPriority[priority];
      let attempt = 0;
      let pendingReadPromise = null;
      let slotReleased = false;
      let slotFallbackTimer = null;

      const releaseSlot = () => {
        if (slotReleased) {
          return;
        }
        slotReleased = true;
        if (slotFallbackTimer !== null) {
          this._slotFallbackTimers.delete(slotFallbackTimer);
          if (typeof clearTimeout === 'function') {
            clearTimeout(slotFallbackTimer);
          }
          slotFallbackTimer = null;
        }
        if (this._inFlight > 0) {
          this._inFlight -= 1;
        }
        if (prioStats.inFlight > 0) {
          prioStats.inFlight -= 1;
        }
        this._drain();
      };

      const finishTask = () => {
        task.onAllCancelled = null;
        this._deleteActiveKey(task);
        if (pendingReadPromise) {
          if (this.readTimeoutMs > 0 && typeof setTimeout === 'function') {
            slotFallbackTimer = setTimeout(releaseSlot, this.readTimeoutMs);
            this._slotFallbackTimers.add(slotFallbackTimer);
          }
          pendingReadPromise.then(releaseSlot, releaseSlot);
        } else {
          releaseSlot();
        }
      };

      const settleIfCancelled = () => {
        if (task.allWaitersCancelled || task.waiters.length === 0) {
          this._deleteActiveKey(task);
          task.state = 'settled';
          finishTask();
          return true;
        }
        return false;
      };

      const onSuccess = (bytes) => {
        pendingReadPromise = null;
        if (settleIfCancelled()) return;
        this._completeTask(task, bytes);
        finishTask();
      };

      const onFailure = (err, readSettled) => {
        const timedOut = Boolean(err && err.name === 'TimeoutError' && !readSettled);
        if (timedOut) {
          this._stats.readTimeouts += 1;
          pendingReadPromise = null;
        } else if (task.hasSignal && !readSettled) {
          this._deleteActiveKey(task);
          task.state = 'settled';
          finishTask();
          return;
        } else {
          pendingReadPromise = null;
        }
        if (settleIfCancelled()) return;
        if (isAbortError(err)) {
          this._cancelAllWaiters(task, err);
          finishTask();
          return;
        }
        if (attempt >= this.maxRetries || !isRetryableError(err)) {
          this._failTask(task, err);
          finishTask();
          return;
        }

        const rawDelayMs = this.baseRetryDelayMs * Math.pow(2, Math.min(attempt, 30));
        const delayMs =
          this.maxRetryDelayMs >= 0
            ? Math.min(this.maxRetryDelayMs, rawDelayMs)
            : Math.min(0x7fffffff, rawDelayMs);
        attempt += 1;

        let sleepPromise;
        let cancelSleepTimer = null;
        try {
          if (this.sleep === defaultSleep && typeof setTimeout === 'function') {
            sleepPromise = new Promise((resolve) => {
              let timer = setTimeout(() => {
                timer = null;
                resolve();
              }, delayMs);
              cancelSleepTimer = () => {
                if (timer !== null && typeof clearTimeout === 'function') {
                  clearTimeout(timer);
                  timer = null;
                }
              };
            });
          } else {
            sleepPromise = Promise.resolve(this.sleep(delayMs));
          }
        } catch (syncSleepErr) {
          sleepPromise = Promise.reject(syncSleepErr);
        }

        const waitSleep = task.hasSignal
          ? this._awaitTaskOrAbort(sleepPromise, task, 0, cancelSleepTimer)
          : sleepPromise;
        waitSleep.then(
          () => {
            if (!settleIfCancelled()) runAttempt();
          },
          (sleepErr) => {
            if (cancelSleepTimer !== null) cancelSleepTimer();
            if (settleIfCancelled()) return;
            if (isAbortError(sleepErr)) {
              this._cancelAllWaiters(task, sleepErr);
            } else {
              this._failTask(task, sleepErr);
            }
            finishTask();
          }
        );
      };

      const runAttempt = () => {
        if (settleIfCancelled()) return;
        if (attempt > 0) {
          this._stats.retries += 1;
          prioStats.retries += 1;
        }
        if (task.isReadInto && isDetachedDst(task.dst)) {
          if (!this._handleDetachedPrimaryDst(task)) {
            onFailure(
              new TypeError('IoPriorityScheduler.scheduleReadInto dst buffer is detached'),
              true
            );
            return;
          }
          if (settleIfCancelled()) return;
        }

        let rawResult;
        try {
          if (task.isReadInto) {
            if (typeof this.rangeCache.readInto === 'function') {
              rawResult = this.rangeCache.readInto(path, offset, length, task.dst, task.dstOffset);
            } else {
              rawResult = this.rangeCache.read(path, offset, length);
              if (
                rawResult !== null &&
                (typeof rawResult === 'object' || typeof rawResult === 'function') &&
                typeof rawResult.then === 'function'
              ) {
                const dst = task.dst;
                const dstOffset = task.dstOffset;
                rawResult = rawResult.then((bytes) =>
                  this._copyReadBytesToTaskDst(bytes, length, dst, dstOffset)
                );
              } else {
                rawResult = this._copyReadBytesToTaskDst(
                  rawResult,
                  length,
                  task.dst,
                  task.dstOffset
                );
              }
            }
          } else {
            rawResult = this.rangeCache.read(path, offset, length);
          }
        } catch (syncErr) {
          onFailure(syncErr, true);
          return;
        }

        const isThenable =
          rawResult !== null &&
          (typeof rawResult === 'object' || typeof rawResult === 'function') &&
          typeof rawResult.then === 'function';

        if (!isThenable) {
          // Hot synchronous cache hit: complete without allocating an async/Promise wrapper.
          onSuccess(rawResult);
          return;
        }

        if (task.hasSignal || this.readTimeoutMs > 0) {
          let readSettled = false;
          const trackedRead = rawResult.then(
            (val) => {
              readSettled = true;
              return val;
            },
            (err) => {
              readSettled = true;
              throw err;
            }
          );
          pendingReadPromise = trackedRead;
          this._awaitTaskOrAbort(trackedRead, task, this.readTimeoutMs).then(onSuccess, (err) =>
            onFailure(err, readSettled)
          );
        } else {
          rawResult.then(onSuccess, (err) => onFailure(err, true));
        }
      };

      runAttempt();
    }
  }

  const exportedApi = {
    IO_PRIORITY,
    IoPriorityScheduler,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_RETRIES,
    DEFAULT_BASE_RETRY_DELAY_MS,
    DEFAULT_MAX_RETRY_DELAY_MS,
    DEFAULT_READ_TIMEOUT_MS,
    DEFAULT_AGING_THRESHOLD_MS,
    DEFAULT_AGING_INTERVAL_MS,
    DEFAULT_AGING_WINDOW_MS,
    DEFAULT_DEDUPE_IN_FLIGHT,
    makeReadKey,
    classifyIoPriority,
    classifyBootArchivePriority,
    isBootCriticalRpfPath,
    isBinkVideoPath,
    isShaderPackPath,
    isUiFontRpfPath,
    isWorldStructureAssetPath,
    isWorldStreamingAssetPath,
    isRetryableError,
    isAbortError,
    createAbortError,
  };

  if (globalScope) {
    globalScope.PlayGta6IoScheduler = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
