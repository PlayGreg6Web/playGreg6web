'use strict';

// Per-GPUQueue AllowSharedBufferSource capability probe for WebGPU queue.writeBuffer
// and queue.writeTexture (Issue #2153).
//
// WebGPU (§19.2) accepts SharedArrayBuffer-backed BufferSource views directly and copies
// synchronously on the content timeline before returning. Legacy/strict runtimes throw
// TypeError synchronously when passed a SharedArrayBuffer view.
//
// This module caches probe outcomes per GPUQueue in WeakMaps (bounded, GC-safe, zero
// leaks across device-lost / queue recreation) and re-throws any non-TypeError error.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6SharedUploadProbe) and Node.js CommonJS (module.exports).

(function (root) {
  const writeBufferSupport = typeof WeakMap === 'function' ? new WeakMap() : null;
  const writeTextureSupport = typeof WeakMap === 'function' ? new WeakMap() : null;

  /**
   * Cross-realm-safe TypeError detector (handles vm / iframe TypeError instances).
   * @param {unknown} err
   * @returns {boolean}
   */
  function isTypeError(err) {
    return (
      err instanceof TypeError ||
      (err !== null && typeof err === 'object' && err.name === 'TypeError')
    );
  }

  /**
   * Returns true if `buf` is a SharedArrayBuffer (safe when SharedArrayBuffer is unavailable
   * and across realms).
   * @param {unknown} buf
   * @returns {boolean}
   */
  function isSharedBuffer(buf) {
    if (!buf || typeof buf !== 'object') {
      return false;
    }
    if (typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer) {
      return true;
    }
    return Object.prototype.toString.call(buf) === '[object SharedArrayBuffer]';
  }

  /**
   * Returns true if `view` is a SharedArrayBuffer or an ArrayBufferView backed by one.
   * Safe when `typeof SharedArrayBuffer === 'undefined'`.
   * @param {unknown} view
   * @returns {boolean}
   */
  function isSharedBufferSource(view) {
    if (!view || typeof view !== 'object') {
      return false;
    }
    if (ArrayBuffer.isView(view)) {
      return isSharedBuffer(view.buffer);
    }
    return isSharedBuffer(view);
  }

  /**
   * Query cached writeBuffer AllowSharedBufferSource capability for `queue`.
   * Returns `true`, `false`, or `null` (not yet probed).
   * @param {GPUQueue | object | null | undefined} queue
   * @returns {boolean | null}
   */
  function getWriteBufferSharedSupport(queue) {
    if (!queue || typeof queue !== 'object' || writeBufferSupport === null) {
      return null;
    }
    const cached = writeBufferSupport.get(queue);
    return typeof cached === 'boolean' ? cached : null;
  }

  /**
   * Query cached writeTexture AllowSharedBufferSource capability for `queue`.
   * Returns `true`, `false`, or `null` (not yet probed).
   * @param {GPUQueue | object | null | undefined} queue
   * @returns {boolean | null}
   */
  function getWriteTextureSharedSupport(queue) {
    if (!queue || typeof queue !== 'object' || writeTextureSupport === null) {
      return null;
    }
    const cached = writeTextureSupport.get(queue);
    return typeof cached === 'boolean' ? cached : null;
  }

  /**
   * Clear cached capability entries for `queue` (useful in tests or manual resets).
   * @param {GPUQueue | object | null | undefined} queue
   */
  function resetQueueSharedSupport(queue) {
    if (!queue || typeof queue !== 'object') {
      return;
    }
    if (writeBufferSupport !== null) {
      writeBufferSupport.delete(queue);
    }
    if (writeTextureSupport !== null) {
      writeTextureSupport.delete(queue);
    }
  }

  /**
   * Attempt a direct SharedArrayBuffer-backed `queue.writeBuffer(...)` call.
   * - If `queue` was previously probed as rejecting SharedArrayBuffer, returns `false`
   *   immediately without invoking `queue.writeBuffer`.
   * - On `TypeError`, caches `false` for `queue` and returns `false` so callers fall back
   *   to a non-shared scratch copy.
   * - Any non-`TypeError` error is re-thrown untouched.
   * - On success, caches `true` for `queue` and returns `true`.
   *
   * @param {GPUQueue} queue
   * @param {GPUBuffer} dstBuf
   * @param {number} dstOffset
   * @param {ArrayBufferView | SharedArrayBuffer | ArrayBuffer} srcView
   * @param {number} [byteOffset]
   * @param {number} [byteLen]
   * @returns {boolean}
   */
  function tryWriteBufferShared(queue, dstBuf, dstOffset, srcView, byteOffset, byteLen) {
    if (!queue || typeof queue.writeBuffer !== 'function') {
      return false;
    }
    const cached = writeBufferSupport !== null ? writeBufferSupport.get(queue) : undefined;
    if (cached === false) {
      return false;
    }
    try {
      if (byteOffset === undefined && byteLen === undefined) {
        queue.writeBuffer(dstBuf, dstOffset, srcView);
      } else if (byteLen === undefined) {
        queue.writeBuffer(dstBuf, dstOffset, srcView, byteOffset);
      } else {
        queue.writeBuffer(dstBuf, dstOffset, srcView, byteOffset, byteLen);
      }
      if (writeBufferSupport !== null && cached !== true) {
        writeBufferSupport.set(queue, true);
      }
      return true;
    } catch (err) {
      if (isTypeError(err)) {
        if (writeBufferSupport !== null) {
          writeBufferSupport.set(queue, false);
        }
        return false;
      }
      throw err;
    }
  }

  /**
   * Attempt a direct SharedArrayBuffer-backed `queue.writeTexture(...)` call.
   * - If `queue` was previously probed as rejecting SharedArrayBuffer, returns `false`
   *   immediately without invoking `queue.writeTexture`.
   * - On `TypeError`, caches `false` for `queue` and returns `false` so callers fall back
   *   to a non-shared scratch copy.
   * - Any non-`TypeError` error is re-thrown untouched.
   * - On success, caches `true` for `queue` and returns `true`.
   *
   * @param {GPUQueue} queue
   * @param {GPUImageCopyTexture} dst
   * @param {ArrayBufferView | SharedArrayBuffer | ArrayBuffer} srcView
   * @param {GPUImageDataLayout} layout
   * @param {GPUExtent3D} copySize
   * @returns {boolean}
   */
  function tryWriteTextureShared(queue, dst, srcView, layout, copySize) {
    if (!queue || typeof queue.writeTexture !== 'function') {
      return false;
    }
    const cached = writeTextureSupport !== null ? writeTextureSupport.get(queue) : undefined;
    if (cached === false) {
      return false;
    }
    try {
      queue.writeTexture(dst, srcView, layout, copySize);
      if (writeTextureSupport !== null && cached !== true) {
        writeTextureSupport.set(queue, true);
      }
      return true;
    } catch (err) {
      if (isTypeError(err)) {
        if (writeTextureSupport !== null) {
          writeTextureSupport.set(queue, false);
        }
        return false;
      }
      throw err;
    }
  }

  const exported = {
    isSharedBuffer,
    isSharedBufferSource,
    tryWriteBufferShared,
    tryWriteTextureShared,
    getWriteBufferSharedSupport,
    getWriteTextureSharedSupport,
    resetQueueSharedSupport,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exported;
  }
  if (root && typeof root === 'object') {
    root.PlayGta6SharedUploadProbe = exported;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
