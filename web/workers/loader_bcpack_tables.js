'use strict';

// BCPack decoder tables for the coordinator loader (web/loader.js): `?bcpackTables=` config parsing,
// the io-worker init field, the bounded fetch and the copy into the runtime's Wasm memory.
//
// Dual UMD export compatible with classic Web Workers
// (`importScripts('./workers/loader_bcpack_tables.js')` -> `globalThis.PlayGta6LoaderBcpackTables`) and Node.js CommonJS.

(function initPlayGta6LoaderBcpackTables(root) {
function ptrToNumber(value, label = 'pointer') {
  if (typeof value === 'bigint') {
    if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new RangeError(`${label} out of addressable range: ${value}`);
    }
    return Number(value);
  }
  if (typeof value === 'number' && Number.isInteger(value) && value >= 0) {
    return value;
  }
  throw new TypeError(`${label} must be a BigInt or Number`);
}

function resolveBuffer(memoryOrBuffer) {
  if (!memoryOrBuffer) return null;
  if (memoryOrBuffer.buffer) return memoryOrBuffer.buffer;
  if (memoryOrBuffer instanceof ArrayBuffer) return memoryOrBuffer;
  if (typeof SharedArrayBuffer !== 'undefined' && memoryOrBuffer instanceof SharedArrayBuffer) {
    return memoryOrBuffer;
  }
  return null;
}

const MAX_BCPACK_TABLES_BYTES = 4 * 1024 * 1024; // 4 MiB hard cap (real v1 files are ~78 KiB)
const BCPACK_TABLES_CONTROL_RE = /[\x00-\x1f\x7f]/;
const BCPACK_TABLES_SCHEME_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:/;

function parseBcpackTablesConfig(rawValue) {
  if (rawValue === undefined || rawValue === null || rawValue === true) {
    return null;
  }
  if (rawValue === false || rawValue === 0) {
    return false;
  }
  if (typeof rawValue !== 'string') {
    return null;
  }
  const trimmed = rawValue.trim();
  const lower = trimmed.toLowerCase();
  if (
    trimmed.length === 0 ||
    lower === '0' ||
    lower === 'false' ||
    lower === 'off' ||
    lower === 'no' ||
    lower === 'none'
  ) {
    return false;
  }
  if (
    BCPACK_TABLES_CONTROL_RE.test(trimmed) ||
    trimmed.includes('\\') ||
    trimmed.includes('?') ||
    trimmed.includes('#') ||
    trimmed.startsWith('//') ||
    BCPACK_TABLES_SCHEME_RE.test(trimmed)
  ) {
    return null;
  }
  let s = trimmed;
  while (s.startsWith('/') || s.startsWith('./')) {
    s = s.startsWith('/') ? s.slice(1) : s.slice(2);
  }
  if (!s) {
    return null;
  }
  const rawSegments = s.split('/');
  const cleanSegments = [];
  for (let i = 0; i < rawSegments.length; i += 1) {
    const seg = rawSegments[i];
    if (!seg || seg === '.' || seg === '..') {
      return null;
    }
    if (seg.includes('%')) {
      try {
        const decoded = decodeURIComponent(seg);
        if (
          decoded === '..' ||
          decoded === '.' ||
          decoded.includes('\0') ||
          decoded.includes('/') ||
          decoded.includes('\\')
        ) {
          return null;
        }
      } catch {
        return null;
      }
    }
    cleanSegments.push(seg);
  }
  if (cleanSegments.length === 0) {
    return null;
  }
  const firstLower = cleanSegments[0].toLowerCase();
  if (firstLower === 'data' || firstLower === 'boot') {
    if (cleanSegments.length < 2) {
      return null;
    }
    return `/${firstLower}/${cleanSegments.slice(1).join('/')}`;
  }
  return `/data/${cleanSegments.join('/')}`;
}

function applyBcpackTablesToIoInit(ioInit, msg = {}) {
  if (!ioInit || typeof ioInit !== 'object' || !msg || typeof msg !== 'object') {
    return ioInit;
  }
  if (msg.bcpackTables !== undefined) {
    const parsed = parseBcpackTablesConfig(msg.bcpackTables);
    if (parsed !== null) {
      ioInit.bcpackTables = parsed;
    }
  }
  return ioInit;
}

function coerceBcpackBytes(bytesOrBuf) {
  if (!bytesOrBuf) {
    return null;
  }
  if (bytesOrBuf instanceof Uint8Array) {
    return bytesOrBuf;
  }
  if (bytesOrBuf instanceof ArrayBuffer) {
    return new Uint8Array(bytesOrBuf);
  }
  if (ArrayBuffer.isView(bytesOrBuf)) {
    return new Uint8Array(bytesOrBuf.buffer, bytesOrBuf.byteOffset, bytesOrBuf.byteLength);
  }
  return null;
}

function resolveWasmExportFn(mod, baseName) {
  if (!mod || typeof mod !== 'object') {
    return null;
  }
  const underscored = `_${baseName}`;
  if (typeof mod[underscored] === 'function') return mod[underscored];
  if (typeof mod[baseName] === 'function') return mod[baseName];
  if (mod.wasmExports && typeof mod.wasmExports[baseName] === 'function') {
    return mod.wasmExports[baseName];
  }
  if (mod.wasmExports && typeof mod.wasmExports[underscored] === 'function') {
    return mod.wasmExports[underscored];
  }
  if (mod.asm && typeof mod.asm[baseName] === 'function') {
    return mod.asm[baseName];
  }
  if (mod.asm && typeof mod.asm[underscored] === 'function') {
    return mod.asm[underscored];
  }
  return null;
}

function callWasmPtrSizeFn(fn, ptr, size) {
  const isBigPtr = typeof ptr === 'bigint';
  try {
    return fn(ptr, size);
  } catch (err) {
    if (err instanceof TypeError) {
      const altPtr = isBigPtr ? Number(ptr) : BigInt(ptr);
      return fn(altPtr, size);
    }
    throw err;
  }
}

function loadBcpackTablesIntoWasmModule(runtimeMod, bytesOrBuf, options = {}) {
  const loadFn = resolveWasmExportFn(runtimeMod, 'pg6_wasm_load_bcpack_tables');
  if (!loadFn) {
    return { ok: false, supported: false, reason: 'no_export', byteLength: 0 };
  }
  if (bytesOrBuf === null) {
    try {
      const rc = callWasmPtrSizeFn(loadFn, 0n, 0);
      return { ok: true, supported: true, unloaded: true, result: Number(rc), byteLength: 0 };
    } catch (err) {
      return { ok: false, supported: true, reason: String(err), byteLength: 0 };
    }
  }
  const bytes = coerceBcpackBytes(bytesOrBuf);
  const maxBytes =
    options && Number.isInteger(options.maxBytes) && options.maxBytes > 0
      ? options.maxBytes
      : MAX_BCPACK_TABLES_BYTES;
  if (!bytes || bytes.byteLength === 0 || bytes.byteLength > maxBytes) {
    return {
      ok: false,
      supported: true,
      reason: !bytes || bytes.byteLength === 0 ? 'empty' : 'too_large',
      byteLength: bytes ? bytes.byteLength : 0,
    };
  }

  const mallocFn = resolveWasmExportFn(runtimeMod, 'malloc');
  const freeFn = resolveWasmExportFn(runtimeMod, 'free');
  const stackSaveFn = resolveWasmExportFn(runtimeMod, 'stackSave');
  const stackAllocFn = resolveWasmExportFn(runtimeMod, 'stackAlloc');
  const stackRestoreFn = resolveWasmExportFn(runtimeMod, 'stackRestore');

  let ptrRaw = 0;
  let usedStack = false;
  let savedStack = 0;
  try {
    if (mallocFn) {
      try {
        ptrRaw = mallocFn(BigInt(bytes.byteLength));
      } catch (err) {
        if (err instanceof TypeError) {
          ptrRaw = mallocFn(bytes.byteLength);
        } else {
          throw err;
        }
      }
    } else if (stackSaveFn && stackAllocFn && stackRestoreFn) {
      usedStack = true;
      savedStack = stackSaveFn();
      try {
        ptrRaw = stackAllocFn(BigInt(bytes.byteLength));
      } catch (err) {
        if (err instanceof TypeError) {
          ptrRaw = stackAllocFn(bytes.byteLength);
        } else {
          throw err;
        }
      }
    } else {
      return { ok: false, supported: true, reason: 'no_allocator', byteLength: bytes.byteLength };
    }

    const offset = ptrToNumber(ptrRaw, 'bcpackPtr');
    if (offset <= 0) {
      return { ok: false, supported: true, reason: 'alloc_failed', byteLength: bytes.byteLength };
    }

    const memBuf = resolveBuffer(
      (runtimeMod && runtimeMod.HEAPU8 && runtimeMod.HEAPU8.buffer) ||
        (runtimeMod && runtimeMod.wasmMemory) ||
        (runtimeMod && runtimeMod.memory) ||
        (runtimeMod && runtimeMod.wasmExports && runtimeMod.wasmExports.memory) ||
        (runtimeMod && runtimeMod.asm && runtimeMod.asm.memory),
    );
    if (!memBuf || offset + bytes.byteLength > memBuf.byteLength) {
      return { ok: false, supported: true, reason: 'no_memory', byteLength: bytes.byteLength };
    }

    new Uint8Array(memBuf, offset, bytes.byteLength).set(bytes);
    const rc = callWasmPtrSizeFn(loadFn, ptrRaw, bytes.byteLength);
    return {
      ok: Number(rc) === 1,
      supported: true,
      result: Number(rc),
      byteLength: bytes.byteLength,
    };
  } catch (err) {
    return { ok: false, supported: true, reason: String(err), byteLength: bytes.byteLength };
  } finally {
    try {
      if (usedStack && stackRestoreFn) {
        stackRestoreFn(savedStack);
      } else if (!usedStack && freeFn && ptrRaw) {
        freeFn(ptrRaw);
      }
    } catch {
      // Ignore allocator cleanup errors.
    }
  }
}

async function fetchBcpackTablesBuffer(url, options = {}) {
  const fetchFn =
    options && typeof options.fetchFn === 'function'
      ? options.fetchFn
      : typeof fetch === 'function'
        ? fetch
        : null;
  const maxBytes =
    options && Number.isInteger(options.maxBytes) && options.maxBytes > 0
      ? options.maxBytes
      : MAX_BCPACK_TABLES_BYTES;
  if (!fetchFn || typeof url !== 'string' || url.length === 0) {
    return { ok: false, status: 0, reason: 'unavailable', bytes: null };
  }
  try {
    const res = await fetchFn(url);
    const status = res && typeof res.status === 'number' ? res.status : 0;
    if (!res || !res.ok) {
      return {
        ok: false,
        status,
        reason: status === 404 ? 'not_found' : `http_${status || 'error'}`,
        bytes: null,
      };
    }
    const clRaw =
      res.headers && typeof res.headers.get === 'function'
        ? res.headers.get('content-length')
        : null;
    if (clRaw !== null && clRaw !== undefined) {
      const cl = Number(clRaw);
      if (Number.isFinite(cl) && cl > maxBytes) {
        return { ok: false, status, reason: 'too_large', bytes: null };
      }
    }
    const buf = await res.arrayBuffer();
    if (!buf || buf.byteLength === 0 || buf.byteLength > maxBytes) {
      return {
        ok: false,
        status,
        reason: !buf || buf.byteLength === 0 ? 'empty' : 'too_large',
        bytes: null,
      };
    }
    return { ok: true, status, reason: 'ok', bytes: new Uint8Array(buf) };
  } catch (err) {
    return { ok: false, status: 0, reason: String(err), bytes: null };
  }
}

const api = {
  MAX_BCPACK_TABLES_BYTES,
  parseBcpackTablesConfig,
  applyBcpackTablesToIoInit,
  coerceBcpackBytes,
  loadBcpackTablesIntoWasmModule,
  fetchBcpackTablesBuffer,
};
if (root) root.PlayGta6LoaderBcpackTables = api;
if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
