'use strict';

// PG6W browser warm-list codec for pipeline_warm_list.js (#2419): the container of
// runtime/gpu/pipeline_prewarm.h (16-byte header {"PG6W", u32 version, u32 count, u32 0}, then per entry
// {u8 kind, u8 age, u8 reserved[2], u32 detail_len, u64 key0, u64 key1} + detail) under its own version, so the
// native loader rejects a browser list instead of misreading it. key0 is the content hash; key1 is the pack
// shader key of a module entry (0 when unknown).
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6PipelineWarmCodec) and Node CommonJS.
(function initPlayGta6PipelineWarmCodec(root) {
  const WARM_MAGIC = [0x50, 0x47, 0x36, 0x57]; // "PG6W"
  const WARM_VERSION = 0x102; // browser descriptor list (native lists are 1 / 2)
  const HEADER_BYTES = 16;
  const ENTRY_BYTES = 24;
  const KIND_RENDER = 0;
  const KIND_COMPUTE = 1;
  const KIND_MODULE = 2;
  const KIND_BGL = 3;
  const KIND_LAYOUT = 4;
  const MAX_DETAIL_BYTES = 8 * 1024 * 1024;
  const MAX_FILE_ENTRIES = 1 << 16;
  const ENCODE_SLICE_MS = 4;
  const ENCODE_SLICE_BYTES = 512 * 1024;

  function defaultNow() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  function hexToU64(hex) {
    return BigInt('0x' + hex);
  }

  function u64ToHex(v) {
    return v.toString(16).padStart(16, '0');
  }

  const textEncoder = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;
  const textDecoder = typeof TextDecoder !== 'undefined' ? new TextDecoder() : null;

  function writeHeader(bytes, view, count) {
    bytes.set(WARM_MAGIC, 0);
    view.setUint32(4, WARM_VERSION, true);
    view.setUint32(8, count, true);
  }

  function writeEntryHeader(view, off, entry, detailLen) {
    view.setUint8(off, entry.kind);
    view.setUint8(off + 1, Math.min(255, entry.age | 0));
    view.setUint32(off + 4, detailLen, true);
    view.setBigUint64(off + 8, hexToU64(entry.key), true);
    if (entry.pack) view.setBigUint64(off + 16, hexToU64(entry.pack), true);
  }

  /**
   * Encode warm-list entries ({kind, key (16 hex), detail (string), age, pack? (module: pack shader key, key1)}).
   */
  function encodeWarmList(entries) {
    const details = new Array(entries.length);
    let total = HEADER_BYTES;
    for (let i = 0; i < entries.length; i += 1) {
      details[i] = textEncoder.encode(entries[i].detail);
      total += ENTRY_BYTES + details[i].byteLength;
    }
    const bytes = new Uint8Array(total);
    const view = new DataView(bytes.buffer);
    writeHeader(bytes, view, entries.length);
    let off = HEADER_BYTES;
    for (let i = 0; i < entries.length; i += 1) {
      writeEntryHeader(view, off, entries[i], details[i].byteLength);
      off += ENTRY_BYTES;
      bytes.set(details[i], off);
      off += details[i].byteLength;
    }
    return bytes;
  }

  /**
   * Time-sliced / byte-chunked async PG6W encoder: yields between slices so multi-megabyte shader
   * lists never stall the GPU worker thread for 50-300 ms during periodic OPFS persistence.
   * Returns null if cancelled mid-encode; otherwise returns exact PG6W bytes (gzipped if enabled).
   */
  async function encodeWarmListAsync(entries, opts = {}) {
    const sliceMs =
      typeof opts.sliceMs === 'number' && Number.isFinite(opts.sliceMs) && opts.sliceMs >= 0
        ? opts.sliceMs
        : ENCODE_SLICE_MS;
    const sliceBytes =
      typeof opts.sliceBytes === 'number' && Number.isFinite(opts.sliceBytes) && opts.sliceBytes > 0
        ? Math.floor(opts.sliceBytes)
        : ENCODE_SLICE_BYTES;
    const now = typeof opts.now === 'function' ? opts.now : defaultNow;
    const yieldFn = typeof opts.yieldFn === 'function' ? opts.yieldFn : null;
    const isCancelled = typeof opts.isCancelled === 'function' ? opts.isCancelled : null;
    const gzip = opts.compress === true && typeof opts.gzip === 'function' ? opts.gzip : null; // off-thread
    const canStreamGzip =
      !gzip &&
      opts.compress === true &&
      typeof CompressionStream !== 'undefined' &&
      typeof Response !== 'undefined' &&
      typeof Blob !== 'undefined';

    const hdr = new Uint8Array(HEADER_BYTES);
    writeHeader(hdr, new DataView(hdr.buffer), entries.length);
    const chunks = [hdr];
    let total = HEADER_BYTES;
    let sliceStart = now();
    let bytesInSlice = 0;
    for (let i = 0; i < entries.length; i += 1) {
      if (isCancelled && isCancelled()) return null;
      const e = entries[i];
      const detailBytes = textEncoder.encode(e.detail);
      const entryHdr = new Uint8Array(ENTRY_BYTES);
      writeEntryHeader(new DataView(entryHdr.buffer), 0, e, detailBytes.byteLength);
      chunks.push(entryHdr, detailBytes);
      const added = ENTRY_BYTES + detailBytes.byteLength;
      total += added;
      bytesInSlice += added;
      if (yieldFn && i + 1 < entries.length && (bytesInSlice >= sliceBytes || (sliceMs > 0 && now() - sliceStart >= sliceMs))) {
        await yieldFn();
        if (isCancelled && isCancelled()) return null;
        sliceStart = now();
        bytesInSlice = 0;
      }
    }
    if (canStreamGzip) {
      // Stream chunks directly into Blob -> CompressionStream without allocating a 96 MiB contiguous buffer.
      const stream = new Blob(chunks).stream().pipeThrough(new CompressionStream('gzip'));
      return new Uint8Array(await new Response(stream).arrayBuffer());
    }
    const bytes = new Uint8Array(total);
    let off = 0;
    sliceStart = now();
    bytesInSlice = 0;
    for (let i = 0; i < chunks.length; i += 1) {
      if (isCancelled && isCancelled()) return null;
      const chunk = chunks[i];
      chunks[i] = null;
      bytes.set(chunk, off);
      off += chunk.byteLength;
      bytesInSlice += chunk.byteLength;
      if (yieldFn && i + 1 < chunks.length && (bytesInSlice >= sliceBytes || (sliceMs > 0 && now() - sliceStart >= sliceMs))) {
        await yieldFn();
        if (isCancelled && isCancelled()) return null;
        sliceStart = now();
        bytesInSlice = 0;
      }
    }
    return gzip ? gzip(bytes).catch(() => encodeWarmListAsync(entries, { ...opts, gzip: null })) : bytes;
  }

  /**
   * Parse a PG6W browser list. Returns {ok, entries, error}; entries as for encodeWarmList.
   */
  function decodeWarmList(input) {
    const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
    if (bytes.byteLength < HEADER_BYTES) return { ok: false, entries: [], error: 'truncated header' };
    for (let i = 0; i < 4; i += 1) {
      if (bytes[i] !== WARM_MAGIC[i]) return { ok: false, entries: [], error: 'bad magic' };
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const version = view.getUint32(4, true);
    if (version !== WARM_VERSION) {
      return { ok: false, entries: [], error: `unsupported version ${version}` };
    }
    const count = view.getUint32(8, true);
    if (count > MAX_FILE_ENTRIES) return { ok: false, entries: [], error: 'too many entries' };
    const entries = [];
    let off = HEADER_BYTES;
    for (let i = 0; i < count; i += 1) {
      if (off + ENTRY_BYTES > bytes.byteLength) return { ok: false, entries: [], error: 'truncated entry' };
      const kind = view.getUint8(off);
      const age = view.getUint8(off + 1);
      const len = view.getUint32(off + 4, true);
      const key = u64ToHex(view.getBigUint64(off + 8, true));
      const key1 = view.getBigUint64(off + 16, true);
      off += ENTRY_BYTES;
      if (kind > KIND_LAYOUT || len > MAX_DETAIL_BYTES || off + len > bytes.byteLength) {
        return { ok: false, entries: [], error: 'bad entry' };
      }
      const detail = textDecoder.decode(bytes.subarray(off, off + len));
      off += len;
      entries.push(kind === KIND_MODULE && key1 !== 0n ? { kind, key, detail, age, pack: u64ToHex(key1) } : { kind, key, detail, age });
    }
    return { ok: true, entries, error: null };
  }

  async function maybeGunzip(bytes) {
    if (bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
      if (typeof DecompressionStream === 'undefined') throw new Error('gzip list without DecompressionStream');
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Uint8Array(await new Response(stream).arrayBuffer());
    }
    return bytes;
  }
  const api = {
    WARM_VERSION, KIND_RENDER, KIND_COMPUTE, KIND_MODULE, KIND_BGL, KIND_LAYOUT,
    encodeWarmList, encodeWarmListAsync, decodeWarmList, maybeGunzip,
  };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6PipelineWarmCodec = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
