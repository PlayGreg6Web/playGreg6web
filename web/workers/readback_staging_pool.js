'use strict';

// Power-of-two bucketed pool of MAP_READ | COPY_DST staging GPUBuffers for GPU->CPU readbacks
// (R6 #3, Wave 2 / #2419). Eliminates per-readback createBuffer/destroy IPC churn across
// continuous 3D readback streams while bounding retained memory with LRU eviction and
// device-generation invalidation on device loss / worker reset.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6ReadbackStagingPool) and Node CommonJS (module.exports).

(function (root) {
  const MIN_BUCKET_BYTES = 256;
  const MAX_POOLED_BUFFER_BYTES = 4 * 1024 * 1024; // 4 MiB
  const DEFAULT_MAX_TOTAL_BYTES = 16 * 1024 * 1024; // 16 MiB
  const DEFAULT_MAX_BUFFERS_PER_BUCKET = 8;
  const DEFAULT_SLAB_MIN_BYTES = 256 * 1024; // 256 KiB
  const DEFAULT_SLAB_MAX_BYTES = 4 * 1024 * 1024; // 4 MiB
  const DEFAULT_SLAB_MAX_TOTAL_BYTES = 32 * 1024 * 1024; // 32 MiB
  const DEFAULT_SLAB_MAX_BUFFERS_PER_BUCKET = 16;

  const BUFFER_USAGE_FALLBACK = Object.freeze({
    MAP_READ: 0x0001,
    COPY_DST: 0x0008,
  });

  function defaultSafeDestroy(obj) {
    if (obj && typeof obj.destroy === 'function') {
      try {
        obj.destroy();
      } catch (_) {
        // Ignore teardown errors on lost/already-destroyed GPUBuffers.
      }
    }
  }

  function resolveReadbackUsage() {
    if (typeof GPUBufferUsage !== 'undefined') {
      return GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    }
    return BUFFER_USAGE_FALLBACK.MAP_READ | BUFFER_USAGE_FALLBACK.COPY_DST;
  }

  function isPowerOfTwo(n) {
    return typeof n === 'number' && Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
  }

  function alignUp4(byteLength) {
    const n = Math.max(4, Math.ceil(byteLength));
    const rem = n % 4;
    return rem === 0 ? n : n + (4 - rem);
  }

  function normalizePowerOfTwo(value, fallback, minVal) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < minVal) {
      return fallback;
    }
    const clamped = Math.floor(value);
    if (isPowerOfTwo(clamped)) {
      return clamped;
    }
    let pow = minVal;
    while (pow < clamped) {
      pow *= 2;
    }
    return pow;
  }

  function normalizeNonNegativeInt(value, fallback) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      return fallback;
    }
    return Math.floor(value);
  }

  /**
   * Compute the power-of-two bucket size for a readback staging allocation, or `0` if
   * `byteLength` exceeds `maxBufferBytes` (and should bypass the pool).
   *
   * @param {number} byteLength
   * @param {number} [minBucketBytes=256]
   * @param {number} [maxBufferBytes=4194304]
   * @returns {number}
   */
  function computeReadbackBucketSize(
    byteLength,
    minBucketBytes = MIN_BUCKET_BYTES,
    maxBufferBytes = MAX_POOLED_BUFFER_BYTES
  ) {
    if (typeof byteLength !== 'number' || !Number.isFinite(byteLength) || byteLength <= 0) {
      return 0;
    }
    const reqBytes = Math.ceil(byteLength);
    if (reqBytes > maxBufferBytes) {
      return 0;
    }
    let bucket = minBucketBytes;
    while (bucket < reqBytes) {
      bucket *= 2;
    }
    return bucket <= maxBufferBytes ? bucket : 0;
  }

  class ReadbackStagingPool {
    /**
     * @param {object} [options]
     * @param {number} [options.minBucketBytes=256]
     * @param {number} [options.maxBufferBytes=4194304]
     * @param {number} [options.maxTotalBytes=16777216]
     * @param {number} [options.maxBuffersPerBucket=8]
     */
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      this._minBucketBytes = normalizePowerOfTwo(
        opts ? opts.minBucketBytes : undefined,
        MIN_BUCKET_BYTES,
        4
      );
      const maxBuf = normalizePowerOfTwo(
        opts ? opts.maxBufferBytes : undefined,
        MAX_POOLED_BUFFER_BYTES,
        this._minBucketBytes
      );
      this._maxBufferBytes = Math.max(this._minBucketBytes, maxBuf);
      this._maxTotalBytes = normalizeNonNegativeInt(
        opts ? opts.maxTotalBytes : undefined,
        DEFAULT_MAX_TOTAL_BYTES
      );
      this._maxBuffersPerBucket = normalizeNonNegativeInt(
        opts ? opts.maxBuffersPerBucket : undefined,
        DEFAULT_MAX_BUFFERS_PER_BUCKET
      );

      /** @type {Map<number, Array<object>>} */
      this._buckets = new Map();
      /** @type {Map<object, number>} Insertion-ordered global LRU (oldest first). */
      this._lru = new Map();
      /** @type {WeakMap<object, { generation: number, bucketSize: number, device: object }>} */
      this._bufferMeta = new WeakMap();

      this._device = null;
      this._generation = 1;
      this._hits = 0;
      this._misses = 0;
      this._pooledCount = 0;
      this._pooledBytes = 0;
      this._evictions = 0;
    }

    /**
     * Acquire an unmapped `MAP_READ | COPY_DST` staging buffer with `size >= byteLength`.
     * Returns a pooled buffer when available or creates a fresh one on miss.
     *
     * @param {object} device
     * @param {number} byteLength
     * @returns {object | null}
     */
    acquire(device, byteLength) {
      if (
        !device ||
        typeof device.createBuffer !== 'function' ||
        typeof byteLength !== 'number' ||
        !Number.isFinite(byteLength) ||
        byteLength <= 0
      ) {
        return null;
      }

      if (this._device !== null && this._device !== device) {
        this.destroyAll();
      }
      this._device = device;

      const bucketSize = computeReadbackBucketSize(
        byteLength,
        this._minBucketBytes,
        this._maxBufferBytes
      );

      if (bucketSize > 0) {
        const bucket = this._buckets.get(bucketSize);
        while (bucket && bucket.length > 0) {
          const pooled = bucket.pop();
          if (this._lru.delete(pooled)) {
            this._pooledCount = Math.max(0, this._pooledCount - 1);
            this._pooledBytes = Math.max(0, this._pooledBytes - bucketSize);
          }
          if (
            pooled &&
            pooled.destroyed !== true &&
            (!pooled.mapState || pooled.mapState === 'unmapped')
          ) {
            this._hits += 1;
            return pooled;
          }
          defaultSafeDestroy(pooled);
        }
      }

      this._misses += 1;
      const allocSize = bucketSize > 0 ? bucketSize : alignUp4(byteLength);
      const buffer = device.createBuffer({
        size: allocSize,
        usage: resolveReadbackUsage(),
      });
      if (buffer && typeof buffer === 'object') {
        this._bufferMeta.set(buffer, {
          generation: this._generation,
          bucketSize,
          device,
        });
      }
      return buffer || null;
    }

    /**
     * Return an unmapped staging buffer back to its power-of-two bucket.
     * Destroys the buffer if it is oversize, over budget, mapped, or from a stale device generation.
     *
     * @param {object} buffer
     * @param {number} [bucketSize]
     * @returns {boolean} true if returned to pool, false if destroyed or ignored
     */
    release(buffer, bucketSize) {
      if (!buffer || typeof buffer !== 'object') {
        return false;
      }
      if (this._lru.has(buffer)) {
        return false;
      }
      if (buffer.destroyed === true) {
        return false;
      }
      if (buffer.mapState && buffer.mapState !== 'unmapped') {
        defaultSafeDestroy(buffer);
        return false;
      }

      const meta = this._bufferMeta.get(buffer);
      if (meta) {
        if (meta.generation !== this._generation) {
          defaultSafeDestroy(buffer);
          return false;
        }
        if (this._device !== null && meta.device !== this._device) {
          defaultSafeDestroy(buffer);
          return false;
        }
        if (meta.bucketSize === 0) {
          defaultSafeDestroy(buffer);
          return false;
        }
      }

      const explicitSize =
        typeof bucketSize === 'number' && Number.isFinite(bucketSize) && bucketSize > 0
          ? Math.floor(bucketSize)
          : 0;
      const effectiveSize =
        explicitSize > 0
          ? explicitSize
          : meta && meta.bucketSize > 0
            ? meta.bucketSize
            : typeof buffer.size === 'number' && Number.isFinite(buffer.size) && buffer.size > 0
              ? Math.floor(buffer.size)
              : 0;

      if (
        !isPowerOfTwo(effectiveSize) ||
        effectiveSize < this._minBucketBytes ||
        effectiveSize > this._maxBufferBytes ||
        (typeof buffer.size === 'number' && buffer.size < effectiveSize)
      ) {
        defaultSafeDestroy(buffer);
        return false;
      }

      if (this._maxBuffersPerBucket <= 0 || effectiveSize > this._maxTotalBytes) {
        defaultSafeDestroy(buffer);
        this._evictions += 1;
        return false;
      }

      let bucket = this._buckets.get(effectiveSize);
      if (!bucket) {
        bucket = [];
        this._buckets.set(effectiveSize, bucket);
      }

      while (bucket.length >= this._maxBuffersPerBucket) {
        const victim = bucket.shift();
        if (this._lru.delete(victim)) {
          this._pooledCount = Math.max(0, this._pooledCount - 1);
          this._pooledBytes = Math.max(0, this._pooledBytes - effectiveSize);
        }
        this._evictions += 1;
        defaultSafeDestroy(victim);
      }

      while (this._pooledBytes + effectiveSize > this._maxTotalBytes && this._lru.size > 0) {
        const oldest = this._lru.entries().next();
        if (oldest.done) {
          break;
        }
        const victim = oldest.value[0];
        const victimSize = oldest.value[1];
        this._lru.delete(victim);
        const victimBucket = this._buckets.get(victimSize);
        if (victimBucket && victimBucket.length > 0) {
          const idx = victimBucket.indexOf(victim);
          if (idx >= 0) {
            victimBucket.splice(idx, 1);
          }
        }
        this._pooledCount = Math.max(0, this._pooledCount - 1);
        this._pooledBytes = Math.max(0, this._pooledBytes - victimSize);
        this._evictions += 1;
        defaultSafeDestroy(victim);
      }

      if (this._pooledBytes + effectiveSize > this._maxTotalBytes) {
        defaultSafeDestroy(buffer);
        this._evictions += 1;
        return false;
      }

      bucket.push(buffer);
      this._lru.set(buffer, effectiveSize);
      this._pooledCount += 1;
      this._pooledBytes += effectiveSize;
      return true;
    }

    /**
     * Destroy all pooled staging buffers and bump the device generation so any still-in-flight
     * buffers from prior device generations are destroyed instead of re-pooled on completion.
     *
     * @param {function(object): void} [safeDestroy]
     */
    destroyAll(safeDestroy = defaultSafeDestroy) {
      const destroyFn = typeof safeDestroy === 'function' ? safeDestroy : defaultSafeDestroy;
      for (const buffer of this._lru.keys()) {
        destroyFn(buffer);
      }
      this._lru.clear();
      this._buckets.clear();
      this._pooledCount = 0;
      this._pooledBytes = 0;
      this._device = null;
      this._generation += 1;
    }

    /**
     * Alias for `destroyAll()` on device loss / worker reset.
     *
     * @param {function(object): void} [safeDestroy]
     */
    reset(safeDestroy = defaultSafeDestroy) {
      this.destroyAll(safeDestroy);
    }

    /**
     * Current device-invalidation generation counter.
     *
     * @returns {number}
     */
    getGeneration() {
      return this._generation;
    }

    /**
     * Return pool telemetry counters.
     */
    getStats() {
      return {
        hits: this._hits,
        misses: this._misses,
        pooledCount: this._pooledCount,
        pooledBytes: this._pooledBytes,
        evictions: this._evictions,
        generation: this._generation,
        maxTotalBytes: this._maxTotalBytes,
        maxBufferBytes: this._maxBufferBytes,
        maxBuffersPerBucket: this._maxBuffersPerBucket,
      };
    }
  }

  function createReadbackStagingPool(options) {
    return new ReadbackStagingPool(options);
  }

  function createReadbackSlabPool(options = null) {
    const opts = options && typeof options === 'object' ? options : null;
    return new ReadbackStagingPool({
      minBucketBytes:
        opts && opts.minBucketBytes !== undefined ? opts.minBucketBytes : DEFAULT_SLAB_MIN_BYTES,
      maxBufferBytes:
        opts && opts.maxBufferBytes !== undefined ? opts.maxBufferBytes : DEFAULT_SLAB_MAX_BYTES,
      maxTotalBytes:
        opts && opts.maxTotalBytes !== undefined ? opts.maxTotalBytes : DEFAULT_SLAB_MAX_TOTAL_BYTES,
      maxBuffersPerBucket:
        opts && opts.maxBuffersPerBucket !== undefined
          ? opts.maxBuffersPerBucket
          : DEFAULT_SLAB_MAX_BUFFERS_PER_BUCKET,
    });
  }

  const exportedApi = Object.freeze({
    ReadbackStagingPool,
    createReadbackStagingPool,
    createReadbackSlabPool,
    computeReadbackBucketSize,
    MIN_BUCKET_BYTES,
    MAX_POOLED_BUFFER_BYTES,
    DEFAULT_MAX_TOTAL_BYTES,
    DEFAULT_MAX_BUFFERS_PER_BUCKET,
    DEFAULT_SLAB_MIN_BYTES,
    DEFAULT_SLAB_MAX_BYTES,
    DEFAULT_SLAB_MAX_TOTAL_BYTES,
    DEFAULT_SLAB_MAX_BUFFERS_PER_BUCKET,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6ReadbackStagingPool = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
