'use strict';

// Gzip for pipeline warm-list saves in a helper worker (#2419). CompressionStream runs on the thread
// that reads the stream, so pipeline_warm_list.js compressing on the GPU worker stalled it ~0.8 s per
// save in game (one save a minute). Here the GPU worker transfers the encoded list to a helper
// worker (this file, started with name HELPER_NAME) and gets the gzip bytes back, transferred too.
//
// The same file is both sides: started as the helper it answers {id, bytes} messages; imported
// (importScripts -> globalThis.PlayGta6WarmGzip, or Node CommonJS) it exports createWorkerGzip().
(function initPlayGta6WarmGzip(root) {
  const HELPER_NAME = 'pg6-warm-gzip';

  async function gzipBytes(bytes) {
    const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  const isHelper =
    typeof module === 'undefined' &&
    root &&
    root.name === HELPER_NAME &&
    typeof root.postMessage === 'function' &&
    typeof root.importScripts === 'function';
  if (isHelper) {
    root.onmessage = (ev) => {
      const { id, bytes } = ev.data || {};
      gzipBytes(bytes).then(
        (out) => root.postMessage({ id, bytes: out }, [out.buffer]),
        (err) => root.postMessage({ id, error: String((err && err.message) || err) })
      );
    };
    return;
  }

  function defaultMakeWorker() {
    if (typeof Worker !== 'function' || !root || !root.location) return null;
    return new Worker(new URL('./pipeline_warm_gzip.js', root.location.href), { name: HELPER_NAME });
  }

  /**
   * Returns gzip(bytes) -> Promise<Uint8Array> running in a lazily started helper worker, or null when
   * this context cannot start workers. `bytes.buffer` is transferred (detached on return). After a
   * helper error every call rejects, so the caller falls back to compressing in its own thread.
   */
  function createWorkerGzip(opts = {}) {
    const makeWorker = typeof opts.makeWorker === 'function' ? opts.makeWorker : defaultMakeWorker;
    if (makeWorker === defaultMakeWorker && (typeof Worker !== 'function' || !root || !root.location)) return null;
    let worker = null;
    let failed = false;
    let nextId = 1;
    const pending = new Map();
    const fail = (why) => {
      failed = true;
      for (const p of pending.values()) p.reject(new Error(why));
      pending.clear();
      if (worker && typeof worker.terminate === 'function') worker.terminate();
      worker = null;
    };
    return (bytes) => {
      if (!failed && !worker) {
        try {
          worker = makeWorker();
        } catch (_) {
          worker = null;
        }
        if (!worker) {
          failed = true;
        } else {
          worker.onmessage = (ev) => {
            const d = ev.data || {};
            const p = pending.get(d.id);
            if (!p) return;
            pending.delete(d.id);
            if (d.bytes instanceof Uint8Array) p.resolve(d.bytes);
            else p.reject(new Error(d.error || 'gzip helper failed'));
          };
          worker.onerror = (ev) => {
            if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();
            fail('gzip helper worker error');
          };
        }
      }
      if (failed) return Promise.reject(new Error('gzip helper unavailable'));
      const id = nextId;
      nextId += 1;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, bytes }, [bytes.buffer]);
      });
    };
  }

  const api = { HELPER_NAME, createWorkerGzip, gzipBytes };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6WarmGzip = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
