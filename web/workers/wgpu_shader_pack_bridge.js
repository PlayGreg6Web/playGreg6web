// WGPK shader pack cache, streaming threshold helpers, and reflection/shader-pack
// loader bridge for WgpuCommandProcessor.
// Dual Browser classic Web Worker (importScripts + globalThis.PlayGta6WgpuShaderPackBridge)
// and Node.js CommonJS (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuShaderPackBridge) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuShaderPackBridge;
    }
    return;
  }

  function resolveSiblingModule(globalKey, scriptRelPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(scriptRelPath);
        if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
          return globalThis[globalKey];
        }
      } catch (_) {
        // Optional sibling module unavailable in isolated worker mock.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(scriptRelPath);
        if (mod) return mod;
      } catch (_) {
        // Optional sibling module unavailable in Node context.
      }
    }
    return null;
  }

  const resolversMod = resolveSiblingModule('PlayGta6WgpuWorkerResolvers', './wgpu_worker_resolvers.js') || {};
  const fallbackShadersMod = resolveSiblingModule('PlayGta6WgpuFallbackShaders', './wgpu_fallback_shaders.js') || {};
  const deviceRecoveryMod = resolveSiblingModule('PlayGta6WgpuDeviceRecovery', './wgpu_device_recovery.js') || {};

  const { resolveSubsystemCtor, resolvePipelineCacheHelper } = resolversMod;
  const {
    U64_MASK = 0xffffffffffffffffn,
    DEFAULT_MISSING_SUMMARY_LIMIT = 64,
    stageCodeToName,
    sanitizeMissingShaderSummary,
  } = fallbackShadersMod;
  const { sanitizeGpuErrorDetail } = deviceRecoveryMod;

  const WGPK_MAGIC_BYTES = Object.freeze([0x57, 0x47, 0x50, 0x4b]);
  const WGPK_VERSION = 1;
  const WGPK_HEADER_BYTES = 16;
  const WGPK_ENTRY_BYTES = 20;
  const WGPK_STAGE_NAMES = Object.freeze({ 1: 'vertex', 2: 'fragment', 3: 'compute' });

  function normalizeShaderHashBigInt(hash) {
    if (typeof hash === 'bigint') {
      return hash >= 0n && hash <= U64_MASK ? hash : null;
    }
    if (typeof hash === 'number') {
      return Number.isInteger(hash) && Number.isSafeInteger(hash) && hash >= 0 ? BigInt(hash) : null;
    }
    if (typeof hash === 'string') {
      const trimmed = hash.trim();
      const rawHex =
        trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.slice(2) : trimmed;
      if (/^[0-9a-fA-F]{1,16}$/.test(rawHex)) {
        return BigInt(`0x${rawHex}`);
      }
    }
    return null;
  }

  function formatShaderHashHex(hashBigInt) {
    return `0x${hashBigInt.toString(16).padStart(16, '0')}`;
  }

  function parseHashOnlyShaderPayload(trimmed) {
    if (typeof trimmed !== 'string' || trimmed.length === 0) {
      return null;
    }
    const prefixed = /^(?:hash|wgpk)\s*:\s*(?:0[xX])?([0-9a-fA-F]{1,16})$/i.exec(trimmed);
    if (prefixed) {
      return formatShaderHashHex(BigInt(`0x${prefixed[1]}`));
    }
    const hex0x = /^0[xX]([0-9a-fA-F]{1,16})$/.exec(trimmed);
    if (hex0x) {
      return formatShaderHashHex(BigInt(`0x${hex0x[1]}`));
    }
    const bare64 = /^([0-9a-fA-F]{16})$/.exec(trimmed);
    if (bare64) {
      return formatShaderHashHex(BigInt(`0x${bare64[1]}`));
    }
    return null;
  }

  function unwrapPackLookupResult(raw) {
    if (raw === undefined || raw === null) {
      return null;
    }
    if (typeof raw === 'string') {
      return { wgsl: raw, entryPoint: null };
    }
    if (typeof raw === 'object') {
      if (typeof raw.wgsl === 'string') {
        return {
          wgsl: raw.wgsl,
          entryPoint:
            typeof raw.entryPoint === 'string'
              ? raw.entryPoint
              : typeof raw.entry_point === 'string'
                ? raw.entry_point
                : null,
        };
      }
      if (typeof raw.source === 'string') {
        return { wgsl: raw.source, entryPoint: null };
      }
      if (typeof raw.code === 'string') {
        return { wgsl: raw.code, entryPoint: null };
      }
    }
    return null;
  }

  function lookupFromPackCache(packCache, hash) {
    if (!packCache) {
      return null;
    }
    const big = normalizeShaderHashBigInt(hash);
    if (big === null) {
      return null;
    }
    const hex = formatShaderHashHex(big);
    const keys = [big, hex];
    const tryCall = (fn, key) => {
      if (typeof fn !== 'function') {
        return null;
      }
      try {
        return unwrapPackLookupResult(fn.call(packCache, key));
      } catch (_) {
        return null;
      }
    };
    for (let i = 0; i < keys.length; i += 1) {
      const key = keys[i];
      const hit =
        tryCall(packCache.getWgsl, key) ||
        tryCall(packCache.getSource, key) ||
        tryCall(packCache.getShaderSource, key) ||
        tryCall(packCache.lookup, key) ||
        tryCall(packCache.get, key);
      if (hit) {
        return hit;
      }
    }
    return null;
  }

  function resolvePackCacheHasKey(packCache, hash) {
    if (!packCache || typeof packCache !== 'object') {
      return { matched: false, key: null };
    }
    const hasFn =
      typeof packCache.has === 'function'
        ? packCache.has
        : typeof packCache.hasShader === 'function'
          ? packCache.hasShader
          : null;
    if (!hasFn) {
      return { matched: false, key: null };
    }
    const big = normalizeShaderHashBigInt(hash);
    if (big === null) {
      return { matched: false, key: null };
    }
    const hex = formatShaderHashHex(big);
    try {
      if (hasFn.call(packCache, hex)) {
        return { matched: true, key: hex };
      }
    } catch (_) {
      // Fall through to BigInt lookup for caches that only accept BigInt keys.
    }
    try {
      if (hasFn.call(packCache, big)) {
        return { matched: true, key: big };
      }
    } catch (_) {
      // Ignore lookup errors on custom pack caches.
    }
    return { matched: false, key: null };
  }

  const DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES = 64 * 1024 * 1024;
  const DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES = DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES;

  function readFetchResponseHeader(response, headerName) {
    if (!response || !response.headers) {
      return null;
    }
    const headers = response.headers;
    if (typeof headers.get === 'function') {
      const val = headers.get(headerName);
      return val === undefined ? null : val;
    }
    const target = headerName.toLowerCase();
    for (const [k, v] of Object.entries(headers)) {
      if (k.toLowerCase() === target) {
        return v === undefined || v === null ? null : String(v);
      }
    }
    return null;
  }

  function parseNonNegativeHeaderInt(raw) {
    if (raw === null || raw === undefined) {
      return null;
    }
    const trimmed = String(raw).trim();
    if (!/^\d+$/.test(trimmed)) {
      return null;
    }
    const val = Number(trimmed);
    return Number.isSafeInteger(val) && val >= 0 ? val : null;
  }

  function buildHeadFetchInit(baseInit) {
    return baseInit && typeof baseInit === 'object'
      ? { ...baseInit, method: 'HEAD' }
      : { method: 'HEAD' };
  }

  function resolveStreamThresholdOption(src) {
    if (!src || typeof src !== 'object') {
      return undefined;
    }
    if (
      typeof src.streamThresholdBytes === 'number' &&
      Number.isInteger(src.streamThresholdBytes) &&
      src.streamThresholdBytes >= 0
    ) {
      return src.streamThresholdBytes;
    }
    return undefined;
  }

  function resolveShaderPackStreamThresholdBytes(primary, fallback, tertiary) {
    const fromPrimary = resolveStreamThresholdOption(primary);
    if (fromPrimary !== undefined) {
      return fromPrimary;
    }
    const fromFallback = resolveStreamThresholdOption(fallback);
    if (fromFallback !== undefined) {
      return fromFallback;
    }
    const fromTertiary = resolveStreamThresholdOption(tertiary);
    if (fromTertiary !== undefined) {
      return fromTertiary;
    }
    return DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES;
  }

  function loadWgslPackIntoCache(packCache, buffer, packName) {
    if (!packCache) {
      return null;
    }
    if (typeof packCache.loadFromBuffer === 'function') {
      return packCache.loadFromBuffer(buffer, packName);
    }
    if (typeof packCache.loadPackBuffer === 'function') {
      return packCache.loadPackBuffer(buffer, packName);
    }
    if (typeof packCache.parse === 'function') {
      return packCache.parse(buffer, packName);
    }
    return null;
  }

  /**
   * Classic-worker-compatible WGPK v1 (.wgsl.pack) parser & in-memory cache.
   * Binary layout matches shaders/src/pack.rs and web/workers/wgsl_pack_loader.js byte-for-byte.
   */
  const INLINE_WGSL_PACK_MAX_DECODED_BYTES = 16 * 1024 * 1024;

  class InlineWgslPackCache {
    constructor() {
      this._packs = new Map();
      this._entries = new Map();
      this._decodedCache = new Map();
      this._decodedBytes = 0;
      this._maxDecodedBytes = INLINE_WGSL_PACK_MAX_DECODED_BYTES;
      this._nextPackId = 0;
      this._strictDecoder = new TextDecoder('utf-8', { fatal: true });
    }

    _toBytes(buffer) {
      if (buffer instanceof Uint8Array) {
        return buffer;
      }
      if (ArrayBuffer.isView(buffer)) {
        return new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
      }
      if (
        buffer instanceof ArrayBuffer ||
        (typeof SharedArrayBuffer !== 'undefined' && buffer instanceof SharedArrayBuffer)
      ) {
        return new Uint8Array(buffer);
      }
      throw new TypeError('WGPK buffer must be an ArrayBuffer, SharedArrayBuffer, or ArrayBufferView');
    }

    _decodeEntryWgsl(hash, packBytes, offset, length) {
      const cached = this._decodedCache.get(hash);
      if (cached !== undefined) {
        this._decodedCache.delete(hash);
        this._decodedCache.set(hash, cached);
        return cached;
      }
      const slice = packBytes.subarray(offset, offset + length);
      const isShared =
        typeof SharedArrayBuffer !== 'undefined' && packBytes.buffer instanceof SharedArrayBuffer;
      const wgsl = this._strictDecoder.decode(isShared ? slice.slice() : slice);
      const bytes = wgsl.length * 2;
      if (bytes > 0 && bytes <= this._maxDecodedBytes) {
        while (this._decodedBytes + bytes > this._maxDecodedBytes && this._decodedCache.size > 0) {
          const oldestKey = this._decodedCache.keys().next().value;
          const oldestVal = this._decodedCache.get(oldestKey);
          this._decodedCache.delete(oldestKey);
          if (typeof oldestVal === 'string') {
            this._decodedBytes = Math.max(0, this._decodedBytes - oldestVal.length * 2);
          }
        }
        this._decodedCache.set(hash, wgsl);
        this._decodedBytes += bytes;
      }
      return wgsl;
    }

    loadPackBuffer(buffer, packName) {
      const bytes = this._toBytes(buffer);
      if (bytes.byteLength < WGPK_HEADER_BYTES) {
        throw new Error(
          `WGPK pack truncated: ${bytes.byteLength} bytes (minimum header: ${WGPK_HEADER_BYTES})`
        );
      }
      if (
        bytes[0] !== WGPK_MAGIC_BYTES[0] ||
        bytes[1] !== WGPK_MAGIC_BYTES[1] ||
        bytes[2] !== WGPK_MAGIC_BYTES[2] ||
        bytes[3] !== WGPK_MAGIC_BYTES[3]
      ) {
        throw new Error('Invalid WGPK pack magic (expected "WGPK")');
      }

      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const version = view.getUint32(4, true);
      if (version !== WGPK_VERSION) {
        throw new Error(`Unsupported WGPK pack version ${version} (expected ${WGPK_VERSION})`);
      }
      const entryCount = view.getUint32(8, true);
      const flags = view.getUint32(12, true);
      const dataStart = WGPK_HEADER_BYTES + entryCount * WGPK_ENTRY_BYTES;
      if (bytes.byteLength < dataStart) {
        throw new Error(
          `WGPK pack truncated: ${bytes.byteLength} bytes (entry table requires ${dataStart})`
        );
      }

      const parsedEntries = new Array(entryCount);
      const ranges = [];
      const isShared =
        typeof SharedArrayBuffer !== 'undefined' && bytes.buffer instanceof SharedArrayBuffer;
      const selfCache = this;

      for (let idx = 0; idx < entryCount; idx += 1) {
        const base = WGPK_HEADER_BYTES + idx * WGPK_ENTRY_BYTES;
        const hash = view.getBigUint64(base, true);
        const stageCode = bytes[base + 8];
        const stage = WGPK_STAGE_NAMES[stageCode];
        if (!stage) {
          throw new Error(`Invalid WGPK shader stage value ${stageCode} at entry ${idx}`);
        }
        if (bytes[base + 9] || bytes[base + 10] || bytes[base + 11]) {
          throw new Error(`Non-zero WGPK reserved bytes at entry ${idx}`);
        }
        const offset = view.getUint32(base + 12, true);
        const length = view.getUint32(base + 16, true);
        const end = offset + length;
        if (offset < dataStart || end > bytes.byteLength) {
          throw new Error(`WGPK entry ${idx} payload [${offset}..+${length}] is out of bounds`);
        }
        if (length > 0) {
          ranges.push({ start: offset, end, index: idx });
        }
        const slice = bytes.subarray(offset, end);
        // Validate strict UTF-8 eagerly without pinning decoded UTF-16 strings for every shader (#1077).
        this._strictDecoder.decode(isShared ? slice.slice() : slice);
        const entryObj = {
          hash,
          hashHex: formatShaderHashHex(hash),
          stage,
          stageCode,
          offset,
          length,
        };
        Object.defineProperty(entryObj, 'wgsl', {
          enumerable: true,
          configurable: true,
          get() {
            return selfCache._decodeEntryWgsl(hash, bytes, offset, length);
          },
        });
        parsedEntries[idx] = entryObj;
      }

      if (ranges.length > 1) {
        ranges.sort((a, b) => a.start - b.start || a.end - b.end);
        for (let i = 1; i < ranges.length; i += 1) {
          if (ranges[i].start < ranges[i - 1].end) {
            throw new Error('WGPK overlapping payload ranges detected');
          }
        }
      }

      const name =
        typeof packName === 'string' && packName.length > 0
          ? packName
          : `pack-${this._nextPackId++}`;

      if (this._packs.has(name)) {
        for (const [key, rec] of this._entries.entries()) {
          if (rec.packName === name) {
            this._entries.delete(key);
            const prevDecoded = this._decodedCache.get(key);
            if (prevDecoded !== undefined) {
              this._decodedCache.delete(key);
              this._decodedBytes = Math.max(0, this._decodedBytes - prevDecoded.length * 2);
            }
          }
        }
      }

      const packInfo = {
        name,
        version,
        flags,
        entryCount,
        byteLength: bytes.byteLength,
        entries: parsedEntries,
      };
      this._packs.set(name, packInfo);
      for (let i = 0; i < parsedEntries.length; i += 1) {
        const entry = parsedEntries[i];
        this._entries.set(entry.hash, { entry, packName: name, packBytes: bytes });
      }
      return packInfo;
    }

    loadFromBuffer(buffer, packName) {
      return this.loadPackBuffer(buffer, packName);
    }

    parse(buffer, packName) {
      return this.loadPackBuffer(buffer, packName);
    }

    hasShader(hash) {
      const key = normalizeShaderHashBigInt(hash);
      return key !== null && this._entries.has(key);
    }

    has(hash) {
      return this.hasShader(hash);
    }

    getByHash(hash) {
      const key = normalizeShaderHashBigInt(hash);
      if (key === null) return undefined;
      const rec = this._entries.get(key);
      return rec ? rec.entry : undefined;
    }

    getShaderSource(hash) {
      const key = normalizeShaderHashBigInt(hash);
      if (key === null) return undefined;
      const rec = this._entries.get(key);
      if (!rec) return undefined;
      return this._decodeEntryWgsl(rec.entry.hash, rec.packBytes, rec.entry.offset, rec.entry.length);
    }

    getSource(hash) {
      return this.getShaderSource(hash);
    }

    getWgsl(hash) {
      return this.getShaderSource(hash);
    }

    get(hash) {
      return this.getShaderSource(hash);
    }

    clear() {
      this._packs.clear();
      this._entries.clear();
      this._decodedCache.clear();
      this._decodedBytes = 0;
    }

    getStats() {
      let totalPackBytes = 0;
      for (const pack of this._packs.values()) {
        totalPackBytes += pack.byteLength;
      }
      return {
        packCount: this._packs.size,
        shaderCount: this._entries.size,
        totalPackBytes,
      };
    }
  }

  function registerShaderModuleWithPipelineCache(proc, id, entry, wgslCode = null) {
    if (!entry || !entry.module) {
      return;
    }
    const mod = entry.module;
    const stageName = stageCodeToName(entry.stage);
    const refl = proc._resolveShaderReflection(id, entry, stageName);
    const explicitKey = proc._shaderReflectionKeys.get(id);
    const hashOrId =
      (typeof explicitKey === 'string' && explicitKey.length > 0 ? explicitKey : null) ||
      (typeof explicitKey === 'bigint' ? formatShaderHashHex(explicitKey) : null) ||
      (typeof entry.resolvedHash === 'string' && entry.resolvedHash.length > 0
        ? entry.resolvedHash
        : null) ||
      (typeof entry.requestedHash === 'string' && entry.requestedHash.length > 0
        ? entry.requestedHash
        : null) ||
      (typeof entry.hashHex === 'string' && entry.hashHex.length > 0 ? entry.hashHex : null) ||
      `shader:${id}`;
    const sourceCode =
      typeof wgslCode === 'string' && wgslCode.length > 0
        ? wgslCode
        : null;

    let handledReflViaCache = false;
    if (proc.pipelineCache && typeof proc.pipelineCache === 'object') {
      if (typeof proc.pipelineCache.registerShaderModule === 'function') {
        try {
          proc.pipelineCache.registerShaderModule(
            mod,
            hashOrId,
            sourceCode || undefined,
            refl || undefined
          );
          handledReflViaCache = Boolean(refl);
        } catch (_) {
          // Non-fatal: ignore custom mock registration errors.
        }
      } else {
        if (sourceCode && typeof proc.pipelineCache.registerShaderModuleSource === 'function') {
          try {
            proc.pipelineCache.registerShaderModuleSource(mod, sourceCode);
          } catch (_) {
            // Non-fatal: ignore custom mock errors.
          }
        }
        if (refl && typeof proc.pipelineCache.registerShaderModuleReflection === 'function') {
          try {
            proc.pipelineCache.registerShaderModuleReflection(mod, refl);
            handledReflViaCache = true;
          } catch (_) {
            // Non-fatal: ignore custom mock errors.
          }
        }
      }
    }

    if (refl && !handledReflViaCache) {
      const registerReflFn = resolvePipelineCacheHelper('registerShaderModuleReflection');
      if (typeof registerReflFn === 'function') {
        try {
          registerReflFn(mod, refl);
        } catch (_) {
          // Non-fatal: ignore helper registration errors.
        }
      }
    }
  }

  function ensureReflectionRegistry(proc) {
    if (!proc.reflectionRegistry) {
      const ReflectionCtor = resolveSubsystemCtor(
        proc._ReflectionRegistryCtor,
        'PlayGta6ReflectionLoader',
        'ReflectionRegistry',
        './reflection_loader.js'
      );
      if (!ReflectionCtor) {
        throw new Error(
          'ReflectionRegistry unavailable; load ./reflection_loader.js or inject reflectionRegistry'
        );
      }
      proc.reflectionRegistry = new ReflectionCtor(proc._reflectionRegistryOptions || {});
      proc._ownsReflectionRegistry = true;
    }
    return proc.reflectionRegistry;
  }

  function loadReflectionManifest(proc, jsonOrObj) {
    if (proc._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    const registry = proc._ensureReflectionRegistry();
    const parsed = registry.loadManifest(jsonOrObj);
    proc._syncPipelineCacheReflectionRegistry();
    for (const [shaderId, entry] of proc.shaderModules.entries()) {
      if (entry && entry.module) {
        proc._registerShaderModuleWithPipelineCache(shaderId, entry, null);
      }
    }
    return parsed;
  }

  function loadStageReflection(proc, jsonOrObj) {
    if (proc._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    const registry = proc._ensureReflectionRegistry();
    const parsed =
      typeof registry.loadStageReflection === 'function'
        ? registry.loadStageReflection(jsonOrObj)
        : registry.loadManifest(jsonOrObj);
    proc._syncPipelineCacheReflectionRegistry();
    for (const [shaderId, entry] of proc.shaderModules.entries()) {
      if (entry && entry.module) {
        proc._registerShaderModuleWithPipelineCache(shaderId, entry, null);
      }
    }
    return parsed;
  }

  function registerShaderReflectionKey(proc, shaderId, hashOrName) {
    proc._shaderReflectionKeys.set(shaderId, hashOrName);
    const entry = proc.shaderModules.get(shaderId);
    if (entry && entry.module) {
      proc._registerShaderModuleWithPipelineCache(shaderId, entry, null);
    }
  }

  function loadWgslPack(proc, buffer, packName) {
    if (proc._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    if (!proc.wgslPackCache) {
      proc.wgslPackCache = new InlineWgslPackCache();
      proc._ownsWgslPackCache = true;
    }
    const result = loadWgslPackIntoCache(proc.wgslPackCache, buffer, packName);
    if (
      proc.shaderFallbackRouter &&
      proc.shaderFallbackRouter._packLoader == null &&
      typeof proc.shaderFallbackRouter.setPackLoader === 'function'
    ) {
      proc.shaderFallbackRouter.setPackLoader(proc.wgslPackCache);
    }
    return result;
  }

  async function loadShaderPackUrl(proc, url, opts = {}) {
    const result = await loadShaderPackUrlImpl(proc, url, opts);
    // #2419: precomputed WGSL metadata next to the pack (wgsl_pack_meta.js); best-effort, not awaited.
    if (!proc._destroyed && proc._wgslPackMetaMode && proc._wgslPackMetaMode !== 'off') {
      const metaMod = resolveSiblingModule('PlayGta6WgslPackMeta', './wgsl_pack_meta.js');
      const fetchFn =
        opts && typeof opts.fetch === 'function'
          ? opts.fetch
          : typeof globalThis !== 'undefined' && typeof globalThis.fetch === 'function'
            ? globalThis.fetch
            : null;
      const subgroupsUrl =
        (opts && (opts.subgroupsPackUrl || opts.wgslSubgroupsPackUrl || opts.subgroupsShaderPackUrl)) ||
        (proc.wgslPackCache && proc.wgslPackCache._subgroupsPackUrl) ||
        null;
      const loadedUrl =
        (result && typeof result.url === 'string' && result.url.length > 0 ? result.url : null) ||
        (proc.wgslPackCache &&
        proc.wgslPackCache.activePackVariant === 'subgroups' &&
        typeof subgroupsUrl === 'string' &&
        subgroupsUrl.length > 0
          ? subgroupsUrl
          : null) ||
        url;
      if (metaMod && fetchFn) metaMod.loadForPack(proc, loadedUrl, fetchFn, opts ? opts.fetchInit : undefined);
    }
    return result;
  }

  async function loadShaderPackUrlImpl(proc, url, opts = {}) {
    if (proc._destroyed) {
      throw new Error('WgpuCommandProcessor has been destroyed');
    }
    if (typeof url !== 'string' || url.trim().length === 0) {
      throw new TypeError('loadShaderPackUrl requires a non-empty URL string');
    }
    const options = opts && typeof opts === 'object' ? opts : {};
    const activeFetch =
      typeof options.fetch === 'function'
        ? options.fetch
        : typeof globalThis !== 'undefined' && typeof globalThis.fetch === 'function'
          ? globalThis.fetch
          : null;
    if (!activeFetch) {
      throw new Error('No fetch implementation available for loadShaderPackUrl');
    }
    const resolvedUrl = url.trim();
    const packName =
      typeof options.packName === 'string' && options.packName.length > 0
        ? options.packName
        : resolvedUrl;
    const streamThresholdBytes = resolveShaderPackStreamThresholdBytes(options, {
      streamThresholdBytes: proc._shaderPackStreamThresholdBytes,
    });
    proc._activeShaderPackStreamThresholdBytes = streamThresholdBytes;

    const buildPackLoadOpts = (includeThreshold) => {
      const loadOpts = {
        fetch: activeFetch,
        packName,
      };
      if (includeThreshold) {
        loadOpts.streamThresholdBytes = streamThresholdBytes;
      }
      if (
        Number.isInteger(options.initialRangeBytes) &&
        options.initialRangeBytes >= WGPK_HEADER_BYTES
      ) {
        loadOpts.initialRangeBytes = options.initialRangeBytes;
      }
      if (Number.isInteger(options.maxCachedWgslBytes) && options.maxCachedWgslBytes >= 0) {
        loadOpts.maxCachedWgslBytes = options.maxCachedWgslBytes;
      }
      if (options.fetchInit !== undefined) {
        loadOpts.fetchInit = options.fetchInit;
      }
      if (options.lazyDecode !== undefined) {
        loadOpts.lazyDecode = Boolean(options.lazyDecode);
      }
      if (Number.isInteger(options.maxConcurrentRangeFetches) && options.maxConcurrentRangeFetches >= 0) {
        loadOpts.maxConcurrentRangeFetches = options.maxConcurrentRangeFetches;
      } else {
        loadOpts.maxConcurrentRangeFetches = 5;
      }
      return loadOpts;
    };

    const syncRouterPackLoader = (prevCache) => {
      if (
        proc.shaderFallbackRouter &&
        typeof proc.shaderFallbackRouter.setPackLoader === 'function' &&
        (proc.shaderFallbackRouter._packLoader == null ||
          (prevCache && proc.shaderFallbackRouter._packLoader === prevCache))
      ) {
        proc.shaderFallbackRouter.setPackLoader(proc.wgslPackCache);
      }
    };

    if (proc.wgslPackCache && typeof proc.wgslPackCache.loadPackUrl === 'function') {
      const result = await proc.wgslPackCache.loadPackUrl(resolvedUrl, buildPackLoadOpts(true));
      syncRouterPackLoader(null);
      return result;
    }

    if (streamThresholdBytes > 0 && proc._ownsWgslPackCache) {
      let confirmedOverThreshold = false;
      let confirmedContentLength = null;
      let probeNeedsRangedLoader = false;
      let preloadedBuffer = null;

      const headResp = await activeFetch(resolvedUrl, buildHeadFetchInit(options.fetchInit));
      if (!headResp) {
        throw new Error(`Failed to fetch WGSL pack from "${resolvedUrl}": HTTP unknown`);
      }
      if (headResp.ok) {
        const acceptRanges = readFetchResponseHeader(headResp, 'accept-ranges');
        const contentLength = parseNonNegativeHeaderInt(
          readFetchResponseHeader(headResp, 'content-length')
        );
        confirmedContentLength = contentLength;
        const rangeDisabled = Boolean(acceptRanges && acceptRanges.trim().toLowerCase() === 'none');
        const maxFullBufferBytes =
          typeof options.maxFullFallbackBytes === 'number' &&
          Number.isInteger(options.maxFullFallbackBytes) &&
          options.maxFullFallbackBytes >= 0
            ? options.maxFullFallbackBytes
            : 256 * 1024 * 1024;
        if (contentLength !== null && contentLength > streamThresholdBytes) {
          if (rangeDisabled) {
            if (maxFullBufferBytes > 0 && contentLength > maxFullBufferBytes) {
              throw new Error(
                `WGSL pack "${resolvedUrl}" is ${contentLength} bytes (> ${maxFullBufferBytes} byte full-buffer cap) and server returned Accept-Ranges: none; refusing full-buffer download`
              );
            }
            probeNeedsRangedLoader = false;
          } else {
            confirmedOverThreshold = true;
            probeNeedsRangedLoader = true;
          }
        } else if (rangeDisabled) {
          probeNeedsRangedLoader = false;
        } else if (contentLength !== null) {
          probeNeedsRangedLoader = false;
        } else if (typeof headResp.arrayBuffer === 'function') {
          // Simple non-HEAD-aware mock or endpoint already returned the pack body directly.
          const maybeBuf = await headResp.arrayBuffer();
          if (maybeBuf && maybeBuf.byteLength > 0) {
            preloadedBuffer = maybeBuf;
          } else {
            probeNeedsRangedLoader = true;
          }
        } else {
          probeNeedsRangedLoader = true;
        }
      } else if (headResp.status === 405 || headResp.status === 501) {
        probeNeedsRangedLoader = true;
      } else {
        throw new Error(`Failed to fetch WGSL pack from "${resolvedUrl}": HTTP ${headResp.status}`);
      }

      if (preloadedBuffer !== null) {
        return proc.loadWgslPack(preloadedBuffer, packName);
      }

      if (probeNeedsRangedLoader) {
        let rangedImportError = null;
        let nextCache = null;
        let prevCache = null;
        try {
          const mod = await import('./wgsl_pack_loader.js');
          if (mod && typeof mod.WgslPackCache === 'function') {
            prevCache = proc.wgslPackCache;
            nextCache = new mod.WgslPackCache({
              fetch: activeFetch,
              streamThresholdBytes,
              maxConcurrentRangeFetches:
                Number.isInteger(options.maxConcurrentRangeFetches) && options.maxConcurrentRangeFetches >= 0
                  ? options.maxConcurrentRangeFetches
                  : 5,
            });
          }
        } catch (importErr) {
          rangedImportError = importErr;
        }
        if (nextCache) {
          proc.wgslPackCache = nextCache;
          syncRouterPackLoader(prevCache);
          proc._syncPipelineCacheWgslSourceProvider(true);
          if (confirmedOverThreshold && typeof nextCache.loadIndexFromUrl === 'function') {
            return await nextCache.loadIndexFromUrl(resolvedUrl, buildPackLoadOpts(false));
          }
          return await nextCache.loadPackUrl(resolvedUrl, buildPackLoadOpts(true));
        }
        if (confirmedOverThreshold) {
          throw new Error(
            `WGSL pack "${resolvedUrl}" is ${confirmedContentLength} bytes (> ${streamThresholdBytes} byte streaming threshold) and ranged wgsl_pack_loader.js is unavailable${rangedImportError ? `: ${sanitizeGpuErrorDetail(rangedImportError)}` : ''}`
          );
        }
      }
    }

    const resp = await activeFetch(resolvedUrl, options.fetchInit);
    if (!resp || !resp.ok || typeof resp.arrayBuffer !== 'function') {
      const status = resp ? resp.status : 'unknown';
      throw new Error(`Failed to fetch WGSL pack from "${resolvedUrl}": HTTP ${status}`);
    }
    const buffer = await resp.arrayBuffer();
    return proc.loadWgslPack(buffer, packName);
  }

  function getMissingShaders(proc, opts) {
    if (
      proc.shaderFallbackRouter &&
      typeof proc.shaderFallbackRouter.getMissingReport === 'function'
    ) {
      return proc.shaderFallbackRouter.getMissingReport(opts);
    }
    return [];
  }

  /**
   * Return aggregate lookup / fallback telemetry from `ShaderFallbackRouter`, or null if disabled.
   */
  function getShaderFallbackStats(proc) {
    if (
      proc.shaderFallbackRouter &&
      typeof proc.shaderFallbackRouter.getStats === 'function'
    ) {
      return proc.shaderFallbackRouter.getStats();
    }
    return null;
  }

  /**
   * W179: Return a bounded, sanitized categorized missing-shader summary from
   * `ShaderFallbackRouter.getMissingShaderSummary()`, or null when unavailable.
   *
   * @param {number | { limit?: number | null, reason?: string | null, stage?: number | string | null } | null} [opts]
   */
  function getMissingShaderSummary(proc, opts) {
    if (
      !proc.shaderFallbackRouter ||
      typeof proc.shaderFallbackRouter.getMissingShaderSummary !== 'function'
    ) {
      return null;
    }
    let requestedLimit = DEFAULT_MISSING_SUMMARY_LIMIT;
    if (typeof opts === 'number' && Number.isInteger(opts) && opts >= 0) {
      requestedLimit = opts;
    } else if (
      opts &&
      typeof opts === 'object' &&
      Number.isInteger(opts.limit) &&
      opts.limit >= 0
    ) {
      requestedLimit = opts.limit;
    }
    try {
      const raw =
        opts !== undefined
          ? proc.shaderFallbackRouter.getMissingShaderSummary(opts)
          : proc.shaderFallbackRouter.getMissingShaderSummary({ limit: requestedLimit });
      return sanitizeMissingShaderSummary(raw, requestedLimit);
    } catch (_) {
      return null;
    }
  }

  const exportedApi = Object.freeze({
    WGPK_MAGIC_BYTES,
    WGPK_VERSION,
    WGPK_HEADER_BYTES,
    WGPK_ENTRY_BYTES,
    WGPK_STAGE_NAMES,
    DEFAULT_STREAM_SHADERS_THRESHOLD_BYTES,
    DEFAULT_AUTO_STREAM_SHADER_THRESHOLD_BYTES,
    INLINE_WGSL_PACK_MAX_DECODED_BYTES,
    normalizeShaderHashBigInt,
    formatShaderHashHex,
    parseHashOnlyShaderPayload,
    unwrapPackLookupResult,
    lookupFromPackCache,
    resolvePackCacheHasKey,
    readFetchResponseHeader,
    parseNonNegativeHeaderInt,
    buildHeadFetchInit,
    resolveStreamThresholdOption,
    resolveShaderPackStreamThresholdBytes,
    loadWgslPackIntoCache,
    InlineWgslPackCache,
    registerShaderModuleWithPipelineCache,
    ensureReflectionRegistry,
    loadReflectionManifest,
    loadStageReflection,
    registerShaderReflectionKey,
    loadWgslPack,
    loadShaderPackUrl,
    getMissingShaders,
    getShaderFallbackStats,
    getMissingShaderSummary,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuShaderPackBridge = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
