'use strict';

// WGPK v1/v2 (>4 GiB) binary header/TOC/entry codec, streaming range slice parsers,
// FNV-1a 64-bit hashing, stage/hash normalization, UTF-8 & mid-shader corruption validators,
// and shader-index.json metadata parser extracted from web/workers/wgsl_pack_loader.js
// (Wave-14 Track 5 / Issue #2356).
//
// Binary layout matches shaders/src/pack.rs and shaders/src/convert.rs byte-for-byte.
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpkBinaryFormat), Browser/Node ESM side-effect import,
// and Node.js CommonJS (module.exports).

(function initPlayGta6WgpkBinaryFormat(root) {
  if (
    root &&
    typeof root === 'object' &&
    root.PlayGta6WgpkBinaryFormat &&
    root.PlayGta6WgpkBinaryFormat.WGPK_MAGIC === 'WGPK'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6WgpkBinaryFormat;
    }
    return;
  }

  /** Binary pack file magic ("WGPK"). */
  const WGPK_MAGIC = 'WGPK';

  /** Binary pack magic as raw ASCII bytes. */
  const WGPK_MAGIC_BYTES = Object.freeze([0x57, 0x47, 0x50, 0x4b]);

  /** Default WGPK format version (matches PACK_VERSION in shaders/src/pack.rs). */
  const WGPK_VERSION = 1;

  /** WGPK v1 format version (20-byte TOC records, 32-bit byte offsets). */
  const WGPK_VERSION_V1 = 1;

  /** WGPK v2 format version (24-byte TOC records, 64-bit byte offsets for >4 GiB packs). */
  const WGPK_VERSION_V2 = 2;

  /** Fixed header size in bytes: magic(4) + version(4) + entry_count(4) + flags(4). */
  const WGPK_HEADER_BYTES = 16;

  /** Fixed WGPK v1 entry table record size in bytes: hash(8) + stage(1) + reserved(3) + offset(4) + length(4). */
  const WGPK_ENTRY_BYTES = 20;

  /** Fixed WGPK v1 entry table record size in bytes (explicit alias). */
  const WGPK_ENTRY_BYTES_V1 = 20;

  /** Fixed WGPK v2 entry table record size in bytes: hash(8) + stage(1) + reserved(3) + length(4) + offset(8). */
  const WGPK_ENTRY_BYTES_V2 = 24;

  /** Shader index ABI version matching shaders/src/pack.rs and docs/gpu_commands.md. */
  const SHADER_INDEX_ABI_VERSION = 1;

  /** Dual-mode WGSL shader pack variants (`WorkgroupLds` default vs hardware `subgroups`). */
  const WGSL_PACK_VARIANT = Object.freeze({
    WORKGROUP_LDS: 'workgroup-lds',
    SUBGROUPS: 'subgroups',
  });

  /**
   * WebGPU shader stage enum matching `ShaderStage` in `shaders/src/convert.rs`.
   * Note: `.wgsl.pack` encodes Vertex=1, Fragment=2, Compute=3.
   */
  const SHADER_STAGE = Object.freeze({
    VERTEX: 1,
    FRAGMENT: 2,
    COMPUTE: 3,
  });

  /** Reverse lookup from WGPK numeric stage code to canonical stage name. */
  const STAGE_NAMES = Object.freeze({
    [SHADER_STAGE.VERTEX]: 'vertex',
    [SHADER_STAGE.FRAGMENT]: 'fragment',
    [SHADER_STAGE.COMPUTE]: 'compute',
  });

  const STAGE_NAME_TO_CODE = Object.freeze({
    vertex: SHADER_STAGE.VERTEX,
    fragment: SHADER_STAGE.FRAGMENT,
    compute: SHADER_STAGE.COMPUTE,
  });

  const FNV1A_64_OFFSET_BASIS = 0xcbf29ce484222325n;
  const FNV1A_64_PRIME = 0x00000100000001b3n;
  const U64_MAX = 0xffffffffffffffffn;
  const U32_MAX = 0xffffffff;
  const U32_RANGE_LIMIT = 0x100000000;
  const MAX_SAFE_INTEGER_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);

  const textEncoder = new TextEncoder();
  const textDecoderStrict = new TextDecoder('utf-8', { fatal: true });

  /**
   * Return the TOC entry record byte size for a supported WGPK version (`20` for v1, `24` for v2),
   * or `null` for unsupported versions (matches `pack_entry_bytes` in `shaders/src/pack.rs`).
   *
   * @param {number} version
   * @returns {number | null}
   */
  function wgpkEntryBytes(version) {
    if (version === WGPK_VERSION_V1) {
      return WGPK_ENTRY_BYTES_V1;
    }
    if (version === WGPK_VERSION_V2) {
      return WGPK_ENTRY_BYTES_V2;
    }
    return null;
  }

  function pickNonEmptyPackUrl(...candidates) {
    for (let i = 0; i < candidates.length; i += 1) {
      const candidate = candidates[i];
      if (typeof candidate === 'string') {
        const trimmed = candidate.trim();
        if (trimmed.length > 0) {
          return trimmed;
        }
      }
    }
    return null;
  }

  /**
   * Resolve dual-mode WGSL shader pack selection between the default `WorkgroupLds` pack
   * and an optional hardware-`subgroups`-compiled pack.
   *
   * Accepts either an options object `{ defaultPackUrl, subgroupsPackUrl, hasSubgroups, preferSubgroups }`
   * or positional `(defaultPackUrl, subgroupsPackUrl, hasSubgroups)`.
   *
   * @param {object | string | null | undefined} optionsOrDefaultUrl
   * @param {string | null} [maybeSubgroupsUrl]
   * @param {boolean} [maybeHasSubgroups]
   * @returns {Readonly<{
   *   url: string | null,
   *   fallbackUrl: string | null,
   *   mode: 'subgroups' | 'workgroup-lds',
   *   usesSubgroupsPack: boolean,
   *   hasSubgroups: boolean,
   * }>}
   */
  function resolveWgslPackSelection(
    optionsOrDefaultUrl,
    maybeSubgroupsUrl = null,
    maybeHasSubgroups = false
  ) {
    let defaultPackUrl = null;
    let subgroupsPackUrl = null;
    let hasSubgroups = false;
    let preferSubgroups = true;

    if (
      optionsOrDefaultUrl &&
      typeof optionsOrDefaultUrl === 'object' &&
      !Array.isArray(optionsOrDefaultUrl)
    ) {
      defaultPackUrl = pickNonEmptyPackUrl(
        optionsOrDefaultUrl.defaultPackUrl,
        optionsOrDefaultUrl.packUrl,
        optionsOrDefaultUrl.fallbackPackUrl,
        optionsOrDefaultUrl.shaderPackUrl
      );
      subgroupsPackUrl = pickNonEmptyPackUrl(
        optionsOrDefaultUrl.subgroupsPackUrl,
        optionsOrDefaultUrl.wgslSubgroupsPackUrl,
        optionsOrDefaultUrl.subgroupsShaderPackUrl
      );
      hasSubgroups = optionsOrDefaultUrl.hasSubgroups === true;
      preferSubgroups = optionsOrDefaultUrl.preferSubgroups !== false;
    } else {
      defaultPackUrl = pickNonEmptyPackUrl(optionsOrDefaultUrl);
      subgroupsPackUrl = pickNonEmptyPackUrl(maybeSubgroupsUrl);
      hasSubgroups = maybeHasSubgroups === true;
    }

    if (hasSubgroups && preferSubgroups && subgroupsPackUrl) {
      return Object.freeze({
        url: subgroupsPackUrl,
        fallbackUrl:
          defaultPackUrl && defaultPackUrl !== subgroupsPackUrl ? defaultPackUrl : null,
        mode: WGSL_PACK_VARIANT.SUBGROUPS,
        usesSubgroupsPack: true,
        hasSubgroups: true,
      });
    }

    return Object.freeze({
      url: defaultPackUrl,
      fallbackUrl: null,
      mode: WGSL_PACK_VARIANT.WORKGROUP_LDS,
      usesSubgroupsPack: false,
      hasSubgroups,
    });
  }

  /**
   * Select the preferred `.wgsl.pack` URL given adapter `subgroups` support.
   * Returns `subgroupsPackUrl` when `hasSubgroups === true` and `preferSubgroups !== false`
   * and a valid subgroups pack URL is provided; otherwise falls back cleanly to `defaultPackUrl`.
   *
   * @param {object | string | null | undefined} optionsOrDefaultUrl
   * @param {string | null} [maybeSubgroupsUrl]
   * @param {boolean} [maybeHasSubgroups]
   * @returns {string | null}
   */
  function selectWgslPackUrl(
    optionsOrDefaultUrl,
    maybeSubgroupsUrl = null,
    maybeHasSubgroups = false
  ) {
    return resolveWgslPackSelection(optionsOrDefaultUrl, maybeSubgroupsUrl, maybeHasSubgroups).url;
  }

  function normalizeSafeOffset(value, label = 'offset') {
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
      throw new RangeError(`Invalid WGPK ${label}: ${value}`);
    }
    return value;
  }

  function normalizeU64Offset(value, label = 'offset') {
    if (typeof value === 'bigint') {
      if (value < 0n || value > U64_MAX) {
        throw new RangeError(`WGPK ${label} out of u64 range: ${value.toString()}`);
      }
      return value;
    }
    if (typeof value === 'number') {
      if (!Number.isSafeInteger(value) || value < 0) {
        throw new RangeError(
          `WGPK ${label} must be a non-negative safe integer or BigInt, got: ${value}`
        );
      }
      return BigInt(value);
    }
    throw new TypeError(`WGPK ${label} must be a number or BigInt`);
  }

  function resolvePackVersionOption(versionOption, defaultVersion = WGPK_VERSION_V1) {
    if (versionOption === undefined || versionOption === null) {
      return defaultVersion;
    }
    if (versionOption === WGPK_VERSION_V1 || versionOption === '1') {
      return WGPK_VERSION_V1;
    }
    if (versionOption === WGPK_VERSION_V2 || versionOption === '2') {
      return WGPK_VERSION_V2;
    }
    if (typeof versionOption === 'string') {
      const normalized = versionOption.trim().toLowerCase();
      if (normalized === 'v1' || normalized === '1') {
        return WGPK_VERSION_V1;
      }
      if (normalized === 'v2' || normalized === '2') {
        return WGPK_VERSION_V2;
      }
      if (normalized === 'auto') {
        return 'auto';
      }
    }
    throw new RangeError(
      `Unsupported WGPK version option: ${JSON.stringify(versionOption)} (expected 1, 2, 'v1', 'v2', or 'auto')`
    );
  }

  function sanitizeNonNegativeInt(value, fallback = 0) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      return fallback;
    }
    const floored = Math.floor(value);
    return Number.isSafeInteger(floored) ? floored : Number.MAX_SAFE_INTEGER;
  }

  function isSharedArrayBuffer(buf) {
    return typeof SharedArrayBuffer !== 'undefined' && buf instanceof SharedArrayBuffer;
  }

  function toUint8Array(input, label = 'buffer') {
    if (typeof input === 'string') {
      return textEncoder.encode(input);
    }
    if (input instanceof Uint8Array) {
      return input;
    }
    if (ArrayBuffer.isView(input)) {
      return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    }
    if (input instanceof ArrayBuffer || isSharedArrayBuffer(input)) {
      return new Uint8Array(input);
    }
    throw new TypeError(`Expected ${label} to be an ArrayBuffer, TypedArray, DataView, or string`);
  }

  function toBinaryView(buffer) {
    if (buffer instanceof Uint8Array) {
      return buffer;
    }
    if (ArrayBuffer.isView(buffer)) {
      return new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    }
    if (buffer instanceof ArrayBuffer || isSharedArrayBuffer(buffer)) {
      return new Uint8Array(buffer);
    }
    throw new TypeError('Expected WGPK buffer to be an ArrayBuffer, SharedArrayBuffer, or ArrayBufferView');
  }

  function decodeUtf8Strict(slice, entryIndex) {
    const safeSlice = isSharedArrayBuffer(slice.buffer) ? slice.slice() : slice;
    try {
      return textDecoderStrict.decode(safeSlice);
    } catch (err) {
      throw new Error(
        `WGPK entry ${entryIndex} payload is not valid UTF-8: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  /**
   * Detect mid-shader offset corruption (e.g. from a stale WGPK TOC after file replacement):
   * rejects embedded NUL bytes, leading closing delimiters/operators, or function-body-only
   * keywords at module scope after skipping leading whitespace and WGSL comments.
   *
   * @param {string} wgsl
   * @returns {boolean}
   */
  function looksLikeMidShaderCorruption(wgsl) {
    if (typeof wgsl !== 'string' || wgsl.length === 0) {
      return false;
    }
    if (wgsl.indexOf('\0') !== -1) {
      return true;
    }
    // Skip leading whitespace and WGSL line/block comments to inspect the first module-scope token.
    let i = 0;
    const len = wgsl.length;
    while (i < len) {
      const ch = wgsl.charCodeAt(i);
      if (ch === 0x20 || ch === 0x09 || ch === 0x0a || ch === 0x0d) {
        i += 1;
        continue;
      }
      if (ch === 0x2f && i + 1 < len) {
        const next = wgsl.charCodeAt(i + 1);
        if (next === 0x2f) {
          i += 2;
          while (i < len && wgsl.charCodeAt(i) !== 0x0a) {
            i += 1;
          }
          continue;
        }
        if (next === 0x2a) {
          i += 2;
          let depth = 1;
          while (i < len && depth > 0) {
            if (wgsl.charCodeAt(i) === 0x2f && i + 1 < len && wgsl.charCodeAt(i + 1) === 0x2a) {
              depth += 1;
              i += 2;
            } else if (wgsl.charCodeAt(i) === 0x2a && i + 1 < len && wgsl.charCodeAt(i + 1) === 0x2f) {
              depth -= 1;
              i += 2;
            } else {
              i += 1;
            }
          }
          continue;
        }
      }
      break;
    }
    if (i >= len) {
      return false;
    }
    const tail = wgsl.slice(i);
    // Closing delimiters or binary operators cannot begin a valid WGSL module.
    if (/^[}\]),.:?+\-*\/%&|^!=<>]/.test(tail)) {
      return true;
    }
    // Function-body-only statements at module scope (e.g. `let` causing WebGPU's
    // `CreateShaderModule: module-scope 'let' is invalid, use 'const'`).
    if (/^(?:let|return|if|else|for|while|loop|switch|case|default|break|continue|discard)\b/.test(tail)) {
      return true;
    }
    return false;
  }

  /**
   * Compute deterministic 64-bit FNV-1a hash matching `fnv1a_64` in `shaders/src/convert.rs`.
   *
   * @param {Uint8Array | ArrayBuffer | ArrayBufferView | string} input
   * @returns {bigint} Unsigned 64-bit hash as BigInt
   */
  function fnv1a64(input) {
    const bytes = toUint8Array(input, 'input');
    let hash = FNV1A_64_OFFSET_BASIS;
    for (let i = 0; i < bytes.length; i += 1) {
      hash ^= BigInt(bytes[i]);
      hash = (hash * FNV1A_64_PRIME) & U64_MAX;
    }
    return hash;
  }

  /**
   * Normalize a shader hash (`BigInt`, hex `string`, or safe non-negative integer `number`)
   * into an unsigned 64-bit `BigInt`.
   *
   * @param {bigint | string | number} hash
   * @returns {bigint}
   */
  function normalizeHash(hash) {
    if (typeof hash === 'bigint') {
      if (hash < 0n || hash > U64_MAX) {
        throw new RangeError(`Shader hash out of u64 range: ${hash.toString()}`);
      }
      return hash;
    }

    if (typeof hash === 'number') {
      if (!Number.isInteger(hash) || !Number.isSafeInteger(hash) || hash < 0) {
        throw new RangeError(`Numeric shader hash must be a non-negative safe integer, got: ${hash}`);
      }
      return BigInt(hash);
    }

    if (typeof hash === 'string') {
      const trimmed = hash.trim();
      const rawHex = trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.slice(2) : trimmed;
      if (!/^[0-9a-fA-F]{1,16}$/.test(rawHex)) {
        throw new RangeError(`Invalid hex shader hash: ${JSON.stringify(hash)}`);
      }
      return BigInt(`0x${rawHex}`);
    }

    throw new TypeError(`Shader hash must be a BigInt, hex string, or non-negative safe integer`);
  }

  /**
   * Format a 64-bit shader hash as canonical `0x` + 16 lowercase hex digits,
   * matching `format_shader_hash` in `shaders/src/convert.rs`.
   *
   * @param {bigint | string | number} hash
   * @returns {string}
   */
  function formatHashHex(hash) {
    const value = normalizeHash(hash);
    return `0x${value.toString(16).padStart(16, '0')}`;
  }

  function normalizeHashIterable(hashes) {
    if (hashes === undefined || hashes === null) {
      return [];
    }
    if (typeof hashes === 'string' || typeof hashes[Symbol.iterator] !== 'function') {
      throw new TypeError('hashes must be an iterable of shader hashes');
    }
    const seen = new Set();
    const keys = [];
    for (const rawHash of hashes) {
      const key = normalizeHash(rawHash);
      if (!seen.has(key)) {
        seen.add(key);
        keys.push(key);
      }
    }
    return keys;
  }

  function resolveStageCode(stage) {
    if (typeof stage === 'number') {
      if (Object.prototype.hasOwnProperty.call(STAGE_NAMES, stage)) {
        return stage;
      }
      throw new RangeError(`Invalid shader stage code: ${stage}`);
    }
    if (typeof stage === 'string') {
      const code = STAGE_NAME_TO_CODE[stage.toLowerCase()];
      if (code !== undefined) {
        return code;
      }
      throw new RangeError(`Invalid shader stage name: ${JSON.stringify(stage)}`);
    }
    throw new TypeError(`Shader stage must be a stage code (1..3) or stage name`);
  }

  function createDynamicShaderEntry(hash, stage, wgslSource, meta, prevEntry) {
    const key = normalizeHash(hash);
    const hashHex = formatHashHex(key);
    const stageCode = resolveStageCode(stage);
    const stageName = STAGE_NAMES[stageCode];

    if (typeof wgslSource !== 'string') {
      throw new TypeError('wgslSource must be a non-empty string');
    }
    if (wgslSource.trim().length === 0) {
      throw new RangeError('wgslSource must be a non-empty WGSL string');
    }

    let opts = {};
    if (meta !== undefined && meta !== null) {
      if (typeof meta !== 'object' || Array.isArray(meta)) {
        throw new TypeError('meta must be an object');
      }
      opts = meta;
    }

    let label = null;
    if (opts.label !== undefined && opts.label !== null) {
      if (typeof opts.label !== 'string') {
        throw new TypeError('meta.label must be a string');
      }
      label = opts.label;
    }

    let entryPoint = null;
    if (opts.entryPoint !== undefined && opts.entryPoint !== null) {
      if (typeof opts.entryPoint !== 'string') {
        throw new TypeError('meta.entryPoint must be a string');
      }
      entryPoint = opts.entryPoint;
    }

    let source = 'dynamic';
    if (opts.source !== undefined && opts.source !== null) {
      if (typeof opts.source !== 'string' || opts.source.trim().length === 0) {
        throw new TypeError('meta.source must be a non-empty string');
      }
      source = opts.source;
    }

    let tags = [];
    if (opts.tags !== undefined && opts.tags !== null) {
      if (!Array.isArray(opts.tags) || opts.tags.some((t) => typeof t !== 'string')) {
        throw new TypeError('meta.tags must be an array of strings');
      }
      tags = opts.tags.slice();
    }

    const byteLength = textEncoder.encode(wgslSource).byteLength;
    const revision = prevEntry ? prevEntry.revision + 1 : 1;

    return {
      hash: key,
      hashHex,
      stage: stageName,
      stageCode,
      wgsl: wgslSource,
      length: byteLength,
      dynamic: true,
      override: Boolean(opts.override),
      source,
      label,
      entryPoint,
      tags,
      revision,
      registeredAt: Date.now(),
    };
  }

  function formatDynamicLookupRecord(entry, overridesStatic) {
    return {
      hash: entry.hash,
      hashHex: entry.hashHex,
      stage: entry.stage,
      stageCode: entry.stageCode,
      wgsl: entry.wgsl,
      length: entry.length,
      dynamic: true,
      overridesStatic,
      packName: null,
      source: entry.source,
      label: entry.label,
      entryPoint: entry.entryPoint,
      tags: entry.tags.slice(),
      revision: entry.revision,
      registeredAt: entry.registeredAt,
    };
  }

  /**
   * Parse and validate the 16-byte WGPK v1/v2 binary header.
   *
   * @param {Uint8Array | ArrayBuffer | SharedArrayBuffer | ArrayBufferView} bufferOrBytes
   * @returns {{
   *   version: number,
   *   entryBytes: number,
   *   entryCount: number,
   *   flags: number,
   *   tableBytes: number,
   *   dataStart: number,
   * }}
   */
  function parseWgpkHeader(bufferOrBytes) {
    const bytes = bufferOrBytes instanceof Uint8Array ? bufferOrBytes : toBinaryView(bufferOrBytes);
    if (bytes.byteLength < WGPK_HEADER_BYTES) {
      throw new Error(
        `WGPK pack truncated: ${bytes.byteLength} bytes (minimum required for header: ${WGPK_HEADER_BYTES})`
      );
    }

    if (
      bytes[0] !== WGPK_MAGIC_BYTES[0] ||
      bytes[1] !== WGPK_MAGIC_BYTES[1] ||
      bytes[2] !== WGPK_MAGIC_BYTES[2] ||
      bytes[3] !== WGPK_MAGIC_BYTES[3]
    ) {
      const actualHex = Array.from(bytes.subarray(0, 4))
        .map((b) => `0x${b.toString(16).padStart(2, '0')}`)
        .join(' ');
      throw new Error(`Invalid WGPK pack magic [${actualHex}] (expected "${WGPK_MAGIC}")`);
    }

    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const version = view.getUint32(4, true) >>> 0;
    const entryBytes = wgpkEntryBytes(version);
    if (entryBytes === null) {
      throw new Error(
        `Unsupported WGPK pack version ${version} (expected ${WGPK_VERSION_V1} or ${WGPK_VERSION_V2})`
      );
    }

    const entryCount = view.getUint32(8, true) >>> 0;
    const flags = view.getUint32(12, true) >>> 0;
    const tableBytes = entryCount * entryBytes;
    const dataStart = WGPK_HEADER_BYTES + tableBytes;
    if (!Number.isSafeInteger(tableBytes) || !Number.isSafeInteger(dataStart)) {
      throw new Error(
        `WGPK entry table size overflows safe integer bounds for ${entryCount} entries`
      );
    }

    return { version, entryBytes, entryCount, flags, tableBytes, dataStart };
  }

  /**
   * Parse and validate the WGPK v1 (20-byte) or v2 (24-byte, 64-bit offsets for >4 GiB packs)
   * TOC entry table, verifying stage codes, bounds, u64/safe-integer overflow, and non-overlapping
   * payload ranges.
   *
   * @param {Uint8Array | ArrayBuffer | SharedArrayBuffer | ArrayBufferView} bufferOrBytes
   * @param {{ version: number, entryBytes?: number, entryCount: number, dataStart: number }} header
   * @param {number | null | undefined} totalFileBytes
   */
  function parseWgpkEntryTable(bufferOrBytes, header, totalFileBytes) {
    const bytes = bufferOrBytes instanceof Uint8Array ? bufferOrBytes : toBinaryView(bufferOrBytes);
    const { version, entryCount, dataStart } = header;
    const entryBytes = header.entryBytes ?? wgpkEntryBytes(version);
    if (entryBytes === null) {
      throw new Error(
        `Unsupported WGPK pack version ${version} (expected ${WGPK_VERSION_V1} or ${WGPK_VERSION_V2})`
      );
    }
    if (bytes.byteLength < dataStart) {
      throw new Error(
        `WGPK pack truncated: ${bytes.byteLength} bytes (header + ${entryCount} entry table records require at least ${dataStart} bytes)`
      );
    }
    if (totalFileBytes !== null && totalFileBytes !== undefined && totalFileBytes < dataStart) {
      throw new Error(
        `WGPK pack truncated: ${totalFileBytes} total bytes (header + ${entryCount} entry table records require at least ${dataStart} bytes)`
      );
    }

    const isV2 = version === WGPK_VERSION_V2;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const rawEntries = new Array(entryCount);
    let ranges = null;
    let prevNonEmptyEnd = dataStart;
    let prevNonEmptyStart = -1;
    let prevNonEmptyIndex = -1;
    const stageCounts = { vertex: 0, fragment: 0, compute: 0 };
    let totalPayloadBytes = 0;
    let maxEnd = dataStart;

    // When totalFileBytes is unknown (e.g. Content-Range: bytes 0-N/*):
    // - WGPK v1 allows unsigned 32-bit byte indices [0..0xFFFFFFFF] up to exact 4 GiB (0x100000000).
    // - WGPK v2 allows 64-bit byte offsets up to Number.MAX_SAFE_INTEGER (~8 PiB).
    const upperBound =
      totalFileBytes !== null && totalFileBytes !== undefined
        ? isV2
          ? totalFileBytes
          : Math.min(totalFileBytes, U32_RANGE_LIMIT)
        : isV2
          ? Number.MAX_SAFE_INTEGER
          : U32_RANGE_LIMIT;

    for (let idx = 0; idx < entryCount; idx += 1) {
      const base = WGPK_HEADER_BYTES + idx * entryBytes;
      const hash = view.getBigUint64(base, true);
      const stageCode = bytes[base + 8];
      const stage = STAGE_NAMES[stageCode];
      if (stage === undefined) {
        throw new Error(`Invalid WGPK shader stage value ${stageCode} at entry ${idx}`);
      }
      // bytes[base + 9 .. base + 12] are reserved for forward compatibility.
      let offset;
      let length;
      let end;
      if (isV2) {
        length = view.getUint32(base + 12, true) >>> 0;
        const offsetBig = view.getBigUint64(base + 16, true);
        const endBig = offsetBig + BigInt(length);
        if (endBig > U64_MAX) {
          throw new Error(
            `WGPK v2 entry ${idx} payload [${offsetBig}..+${length}] overflows u64 bounds`
          );
        }
        if (endBig > MAX_SAFE_INTEGER_BIGINT) {
          throw new Error(
            `WGPK v2 entry ${idx} payload [${offsetBig}..+${length}] exceeds safe integer offset limit (${Number.MAX_SAFE_INTEGER})`
          );
        }
        offset = Number(offsetBig);
        end = Number(endBig);
      } else {
        offset = view.getUint32(base + 12, true) >>> 0;
        length = view.getUint32(base + 16, true) >>> 0;
        end = offset + length;
      }

      if (!Number.isSafeInteger(end) || offset < dataStart || end > upperBound) {
        throw new Error(
          `WGPK entry ${idx} payload [${offset}..+${length}] is out of bounds (valid payload range: [${dataStart}..${upperBound}])`
        );
      }

      if (length > 0) {
        if (ranges !== null) {
          ranges.push({ start: offset, end, index: idx });
        } else if (offset < prevNonEmptyEnd) {
          if (offset >= prevNonEmptyStart) {
            throw new Error(
              `WGPK overlapping payload ranges detected between entry ${prevNonEmptyIndex} [${prevNonEmptyStart}..${prevNonEmptyEnd}) and entry ${idx} [${offset}..${end})`
            );
          }
          // Out-of-order TOC entries: materialize ranges array and fall back to O(N log N) sort check.
          ranges = [];
          for (let k = 0; k < idx; k += 1) {
            const e = rawEntries[k];
            if (e.length > 0) {
              ranges.push({ start: e.offset, end: e.end, index: e.index });
            }
          }
          ranges.push({ start: offset, end, index: idx });
        } else {
          prevNonEmptyStart = offset;
          prevNonEmptyEnd = end;
          prevNonEmptyIndex = idx;
        }
      }

      if (end > maxEnd) {
        maxEnd = end;
      }

      totalPayloadBytes += length;
      stageCounts[stage] += 1;

      rawEntries[idx] = {
        index: idx,
        hash,
        hashHex: formatHashHex(hash),
        stage,
        stageCode,
        offset,
        length,
        end,
      };
    }

    // Reject overlapping non-empty payload ranges across out-of-order entries.
    if (ranges !== null && ranges.length > 1) {
      ranges.sort((a, b) =>
        a.start < b.start ? -1 : a.start > b.start ? 1 : a.end < b.end ? -1 : a.end > b.end ? 1 : 0
      );
      for (let i = 1; i < ranges.length; i += 1) {
        const prev = ranges[i - 1];
        const curr = ranges[i];
        if (curr.start < prev.end) {
          throw new Error(
            `WGPK overlapping payload ranges detected between entry ${prev.index} [${prev.start}..${prev.end}) and entry ${curr.index} [${curr.start}..${curr.end})`
          );
        }
      }
    }

    return { rawEntries, stageCounts, totalPayloadBytes, maxEnd };
  }

  /**
   * Encode the 16-byte WGPK header and version-appropriate TOC records (`20` bytes per entry for
   * v1, `24` bytes per entry for v2) directly from `{ hash, stage, offset, length }` descriptors
   * without materializing payload buffers (matches `encode_pack_toc` in `shaders/src/pack.rs`).
   *
   * @param {Array<{
   *   hash: bigint | string | number,
   *   stage: number | string,
   *   offset: number | bigint,
   *   length: number | bigint,
   * }>} entries
   * @param {{
   *   version?: 1 | 2 | '1' | '2' | 'v1' | 'v2' | 'auto',
   *   flags?: number,
   * }} [options]
   * @returns {ArrayBuffer}
   */
  function buildWgpkTocBuffer(entries, options = {}) {
    if (!Array.isArray(entries)) {
      throw new TypeError('entries must be an array');
    }
    const opts = options && typeof options === 'object' ? options : {};
    const flags = opts.flags === undefined ? 0 : opts.flags;
    if (!Number.isInteger(flags) || flags < 0 || flags > U32_MAX) {
      throw new RangeError(`flags must be a uint32 integer, got: ${flags}`);
    }
    if (entries.length > U32_MAX) {
      throw new RangeError('entry count exceeds u32::MAX');
    }

    const requestedVersion = resolvePackVersionOption(opts.version, 'auto');
    const normalizedEntries = new Array(entries.length);
    const u32MaxBig = BigInt(U32_MAX);
    let requiresV2 = false;

    const v1DataStart = WGPK_HEADER_BYTES + entries.length * WGPK_ENTRY_BYTES_V1;
    if (v1DataStart > U32_MAX) {
      requiresV2 = true;
    }

    for (let i = 0; i < entries.length; i += 1) {
      const item = entries[i];
      if (!item || typeof item !== 'object') {
        throw new TypeError(`Entry ${i} must be an object`);
      }
      const hash = normalizeHash(item.hash);
      const stageCode = resolveStageCode(item.stage);
      const offsetBig = normalizeU64Offset(item.offset, `entry ${i} offset`);

      let length;
      if (typeof item.length === 'bigint') {
        if (item.length < 0n || item.length > u32MaxBig) {
          throw new RangeError(`Entry ${i} length out of u32 range: ${item.length.toString()}`);
        }
        length = Number(item.length);
      } else if (
        typeof item.length === 'number' &&
        Number.isInteger(item.length) &&
        item.length >= 0 &&
        item.length <= U32_MAX
      ) {
        length = item.length;
      } else {
        throw new RangeError(`Entry ${i} length must be a uint32 integer, got: ${item.length}`);
      }

      const endBig = offsetBig + BigInt(length);
      if (endBig > U64_MAX) {
        throw new RangeError(`Entry ${i} payload range [${offsetBig}..+${length}] overflows u64`);
      }
      if (offsetBig > u32MaxBig || endBig > u32MaxBig) {
        requiresV2 = true;
      }
      normalizedEntries[i] = { hash, stageCode, offsetBig, length, endBig };
    }

    const version =
      requestedVersion === 'auto'
        ? requiresV2
          ? WGPK_VERSION_V2
          : WGPK_VERSION_V1
        : requestedVersion;

    if (version === WGPK_VERSION_V1) {
      if (v1DataStart > U32_MAX) {
        throw new RangeError('WGPK v1 header + entry table size exceeds u32::MAX');
      }
      for (let i = 0; i < normalizedEntries.length; i += 1) {
        const e = normalizedEntries[i];
        if (e.offsetBig > u32MaxBig || e.endBig > u32MaxBig) {
          throw new RangeError(
            `Entry ${i} payload range [${e.offsetBig}..+${e.length}] overflows WGPK v1 u32 byte offsets`
          );
        }
      }
    }

    const entryBytes = wgpkEntryBytes(version);
    const tocBytes = WGPK_HEADER_BYTES + normalizedEntries.length * entryBytes;
    if (!Number.isSafeInteger(tocBytes)) {
      throw new RangeError('WGPK TOC byte size exceeds safe integer bounds');
    }

    const buffer = new ArrayBuffer(tocBytes);
    const out = new Uint8Array(buffer);
    const view = new DataView(buffer);

    // Header (16 bytes)
    out[0] = WGPK_MAGIC_BYTES[0];
    out[1] = WGPK_MAGIC_BYTES[1];
    out[2] = WGPK_MAGIC_BYTES[2];
    out[3] = WGPK_MAGIC_BYTES[3];
    view.setUint32(4, version >>> 0, true);
    view.setUint32(8, normalizedEntries.length >>> 0, true);
    view.setUint32(12, flags >>> 0, true);

    // Entry table (20 bytes per record for v1, 24 bytes per record for v2)
    for (let i = 0; i < normalizedEntries.length; i += 1) {
      const { hash, stageCode, offsetBig, length } = normalizedEntries[i];
      const base = WGPK_HEADER_BYTES + i * entryBytes;

      view.setBigUint64(base, hash, true);
      out[base + 8] = stageCode;
      out[base + 9] = 0;
      out[base + 10] = 0;
      out[base + 11] = 0;
      if (version === WGPK_VERSION_V2) {
        view.setUint32(base + 12, length >>> 0, true);
        view.setBigUint64(base + 16, offsetBig, true);
      } else {
        view.setUint32(base + 12, Number(offsetBig) >>> 0, true);
        view.setUint32(base + 16, length >>> 0, true);
      }
    }

    return buffer;
  }

  /**
   * Serialize shader entries into a binary `.wgsl.pack` `ArrayBuffer` matching
   * `write_pack` / `write_pack_with_layout` in `shaders/src/pack.rs` byte-for-byte.
   *
   * @param {Array<{ hash: bigint | string | number, stage: number | string, wgsl: string | Uint8Array }>} entries
   * @param {{
   *   flags?: number,
   *   version?: 1 | 2 | '1' | '2' | 'v1' | 'v2' | 'auto',
   * }} [options]
   * @returns {ArrayBuffer}
   */
  function buildWgslPackBuffer(entries, options = {}) {
    if (!Array.isArray(entries)) {
      throw new TypeError('entries must be an array');
    }
    const opts = options && typeof options === 'object' ? options : {};
    const flags = opts.flags === undefined ? 0 : opts.flags;
    if (!Number.isInteger(flags) || flags < 0 || flags > U32_MAX) {
      throw new RangeError(`flags must be a uint32 integer, got: ${flags}`);
    }
    if (entries.length > U32_MAX) {
      throw new RangeError('entry count exceeds u32::MAX');
    }

    // Default to WGPK v1 so all existing callers remain 100% byte-identical.
    const requestedVersion = resolvePackVersionOption(opts.version, WGPK_VERSION_V1);

    const encodedEntries = new Array(entries.length);
    let totalPayloadBytes = 0;

    for (let i = 0; i < entries.length; i += 1) {
      const item = entries[i];
      if (!item || typeof item !== 'object') {
        throw new TypeError(`Entry ${i} must be an object`);
      }
      const hash = normalizeHash(item.hash);
      const stageCode = resolveStageCode(item.stage);
      const payload =
        typeof item.wgsl === 'string'
          ? textEncoder.encode(item.wgsl)
          : toBinaryView(item.wgsl);

      if (payload.byteLength > U32_MAX) {
        throw new RangeError(`Entry ${i} payload exceeds u32::MAX bytes`);
      }
      totalPayloadBytes += payload.byteLength;
      encodedEntries[i] = { hash, stageCode, payload };
    }

    const v1DataStart = WGPK_HEADER_BYTES + encodedEntries.length * WGPK_ENTRY_BYTES_V1;
    const v1TotalSize = v1DataStart + totalPayloadBytes;
    const version =
      requestedVersion === 'auto'
        ? v1TotalSize <= U32_MAX
          ? WGPK_VERSION_V1
          : WGPK_VERSION_V2
        : requestedVersion;

    const entryBytes = wgpkEntryBytes(version);
    const dataStart = WGPK_HEADER_BYTES + encodedEntries.length * entryBytes;
    const totalSize = dataStart + totalPayloadBytes;
    if (version === WGPK_VERSION_V1 && totalSize > U32_MAX) {
      throw new RangeError('Total WGPK pack size exceeds u32::MAX byte offsets');
    }
    if (!Number.isSafeInteger(totalSize)) {
      throw new RangeError('Total WGPK pack size exceeds safe integer bounds');
    }

    const buffer = new ArrayBuffer(totalSize);
    const out = new Uint8Array(buffer);
    const view = new DataView(buffer);

    // Header (16 bytes)
    out[0] = WGPK_MAGIC_BYTES[0];
    out[1] = WGPK_MAGIC_BYTES[1];
    out[2] = WGPK_MAGIC_BYTES[2];
    out[3] = WGPK_MAGIC_BYTES[3];
    view.setUint32(4, version >>> 0, true);
    view.setUint32(8, encodedEntries.length >>> 0, true);
    view.setUint32(12, flags >>> 0, true);

    // Entry table (20 bytes each for v1, 24 bytes each for v2) + payloads
    let cursor = dataStart;
    for (let i = 0; i < encodedEntries.length; i += 1) {
      const { hash, stageCode, payload } = encodedEntries[i];
      const base = WGPK_HEADER_BYTES + i * entryBytes;

      view.setBigUint64(base, hash, true);
      out[base + 8] = stageCode;
      out[base + 9] = 0;
      out[base + 10] = 0;
      out[base + 11] = 0;
      if (version === WGPK_VERSION_V2) {
        view.setUint32(base + 12, payload.byteLength >>> 0, true);
        view.setBigUint64(base + 16, BigInt(cursor), true);
      } else {
        view.setUint32(base + 12, cursor >>> 0, true);
        view.setUint32(base + 16, payload.byteLength >>> 0, true);
      }

      out.set(payload, cursor);
      cursor += payload.byteLength;
    }

    return buffer;
  }

  /**
   * Parse and materialize a full in-memory WGPK buffer into compact entry records,
   * hash/hex lookup maps, and a zero-copy `bufferTextState` supporting post-compile
   * WGSL string eviction and lazy UTF-8 re-decoding (#2162).
   *
   * @param {ArrayBuffer | SharedArrayBuffer | ArrayBufferView} buffer
   * @param {{ lazyDecode?: boolean }} [options]
   */
  function parseWgpkBufferPayload(buffer, options = {}) {
    const bytes = toBinaryView(buffer);
    const lazyDecode = Boolean(options && options.lazyDecode);

    const header = parseWgpkHeader(bytes);
    const { rawEntries, stageCounts, totalPayloadBytes } = parseWgpkEntryTable(
      bytes,
      header,
      bytes.byteLength
    );

    const entryList = new Array(header.entryCount);
    const byHash = new Map();
    const byHex = new Map();
    let decodedCount = 0;

    // Compact buffer-mode decoded text tracker: retains zero-copy Uint8Array slices per entry
    // so decoded JS UTF-16 WGSL strings can be released post-compile and lazily re-decoded on demand (#2162).
    const releasers = new Map();
    const cachedCheckers = new Map();
    const bufferTextState = {
      retainedBytes: 0,
      retainedEntries: 0,
      bytesReleased: 0,
      releases: 0,
      lazyRedecodes: 0,
      onMutate: null,
      isCached(hashKey) {
        const check = cachedCheckers.get(hashKey);
        return check ? check() : false;
      },
      release(hashKey) {
        const fn = releasers.get(hashKey);
        return fn ? fn() : -1;
      },
      releaseAll() {
        let releasedCount = 0;
        let bytesReleased = 0;
        for (const fn of releasers.values()) {
          const bytesFreed = fn();
          if (bytesFreed >= 0) {
            releasedCount += 1;
            bytesReleased += bytesFreed;
          }
        }
        return { releasedCount, bytesReleased };
      },
    };

    for (let idx = 0; idx < rawEntries.length; idx += 1) {
      const raw = rawEntries[idx];
      const slice = bytes.subarray(raw.offset, raw.end);
      const entryByteLength = raw.length;

      let cachedWgsl = lazyDecode ? null : decodeUtf8Strict(slice, idx);
      let hasDecoded = !lazyDecode;
      let wasReleased = false;
      if (!lazyDecode) {
        decodedCount += 1;
        bufferTextState.retainedBytes += entryByteLength;
        bufferTextState.retainedEntries += 1;
      }

      const entry = {
        hash: raw.hash,
        hashHex: raw.hashHex,
        stage: raw.stage,
        stageCode: raw.stageCode,
        offset: raw.offset,
        length: entryByteLength,
      };
      Object.defineProperty(entry, 'wgsl', {
        enumerable: true,
        configurable: true,
        get() {
          if (cachedWgsl === null) {
            cachedWgsl = decodeUtf8Strict(slice, idx);
            bufferTextState.retainedBytes += entryByteLength;
            bufferTextState.retainedEntries += 1;
            if (!hasDecoded) {
              hasDecoded = true;
              decodedCount += 1;
            } else if (wasReleased) {
              wasReleased = false;
              bufferTextState.lazyRedecodes += 1;
            }
            if (typeof bufferTextState.onMutate === 'function') {
              bufferTextState.onMutate();
            }
          }
          return cachedWgsl;
        },
      });

      cachedCheckers.set(raw.hash, () => cachedWgsl !== null);
      releasers.set(raw.hash, () => {
        if (cachedWgsl === null) {
          return -1;
        }
        cachedWgsl = null;
        wasReleased = true;
        bufferTextState.retainedBytes = Math.max(0, bufferTextState.retainedBytes - entryByteLength);
        bufferTextState.retainedEntries = Math.max(0, bufferTextState.retainedEntries - 1);
        bufferTextState.bytesReleased += entryByteLength;
        bufferTextState.releases += 1;
        return entryByteLength;
      });

      entryList[idx] = entry;
      byHash.set(raw.hash, entry);
      byHex.set(raw.hashHex, entry);
    }

    return {
      version: header.version,
      entryBytes: header.entryBytes,
      flags: header.flags,
      byteLength: bytes.byteLength,
      dataStart: header.dataStart,
      payloadBytes: totalPayloadBytes,
      lazyDecode,
      entryList,
      byHash,
      byHex,
      stageCounts,
      getDecodedCount: () => decodedCount,
      mode: 'buffer',
      bufferTextState,
    };
  }

  /**
   * Populate ranged-mode entry descriptor objects whose `.wgsl` getter resolves directly
   * from `pinnedWgslCache` / `wgslCache` without holding raw pack payload buffers in memory.
   *
   * @param {Array<object>} rawEntries
   * @param {Map<bigint, { wgsl: string, byteLength: number }>} wgslCache
   * @param {Map<bigint, { wgsl: string, byteLength: number }>} pinnedWgslCache
   * @param {Map<bigint, object>} byHash
   * @param {Map<string, object>} byHex
   * @returns {Array<object>}
   */
  function populateRangedIndexEntries(rawEntries, wgslCache, pinnedWgslCache, byHash, byHex) {
    const entryList = new Array(rawEntries.length);
    byHash.clear();
    byHex.clear();

    for (let idx = 0; idx < rawEntries.length; idx += 1) {
      const raw = rawEntries[idx];
      const entry = {
        hash: raw.hash,
        hashHex: raw.hashHex,
        stage: raw.stage,
        stageCode: raw.stageCode,
        offset: raw.offset,
        length: raw.length,
      };
      Object.defineProperty(entry, '_index', {
        value: idx,
        enumerable: false,
        configurable: true,
      });
      Object.defineProperty(entry, 'wgsl', {
        enumerable: true,
        configurable: true,
        get() {
          const cached = pinnedWgslCache.get(raw.hash) ?? wgslCache.get(raw.hash);
          if (cached !== undefined) {
            return cached.wgsl;
          }
          if (raw.length === 0) {
            return '';
          }
          throw new Error(
            `WGPK shader ${raw.hashHex} is not loaded locally in ranged mode; call getWgslAsync(hash) first`
          );
        },
      });

      entryList[idx] = entry;
      byHash.set(raw.hash, entry);
      byHex.set(raw.hashHex, entry);
    }

    return entryList;
  }

  /**
   * Parse only the WGPK v1/v2 header + TOC entry table slice into ranged index metadata
   * without holding payload bytes in memory.
   *
   * @param {ArrayBuffer | SharedArrayBuffer | ArrayBufferView} indexBuffer
   * @param {{ totalBytes?: number | null, totalSize?: number | null }} [options]
   */
  function parseWgpkIndexSlice(indexBuffer, options = {}) {
    const bytes = toBinaryView(indexBuffer);
    const rawTotal =
      options && options.totalSize !== undefined && options.totalSize !== null
        ? options.totalSize
        : options && options.totalBytes !== undefined && options.totalBytes !== null
          ? options.totalBytes
          : null;
    if (rawTotal !== null && (!Number.isSafeInteger(rawTotal) || rawTotal < 0)) {
      throw new RangeError(`totalBytes must be a non-negative safe integer, got: ${rawTotal}`);
    }
    const totalBytes = rawTotal;

    const header = parseWgpkHeader(bytes);
    const { rawEntries, stageCounts, totalPayloadBytes, maxEnd } = parseWgpkEntryTable(
      bytes,
      header,
      totalBytes
    );

    const wgslCache = new Map();
    const pinnedWgslCache = new Map();
    const rangedDecodeCounter = { count: 0 };
    const byHash = new Map();
    const byHex = new Map();
    const entryList = populateRangedIndexEntries(
      rawEntries,
      wgslCache,
      pinnedWgslCache,
      byHash,
      byHex
    );

    return {
      header,
      rawEntries,
      stageCounts,
      totalPayloadBytes,
      maxEnd,
      totalBytes,
      wgslCache,
      pinnedWgslCache,
      rangedDecodeCounter,
      byHash,
      byHex,
      entryList,
    };
  }

  /**
   * Slice and strictly decode a single entry payload from an HTTP 206 Range (or 200 OK full)
   * response buffer without copying bytes. Validates bounds, UTF-8 integrity, and mid-shader
   * offset corruption.
   *
   * @param {Uint8Array | ArrayBuffer | ArrayBufferView} chunkBytes
   * @param {{
   *   status?: number,
   *   spanStart?: number,
   *   entryStart: number,
   *   entryLength: number,
   *   entryIndex?: number | string,
   *   checkCorruption?: boolean,
   * }} sliceSpec
   * @returns {{ wgsl: string, corrupted: boolean, slice: Uint8Array }}
   */
  function decodeWgpkRangeEntrySlice(chunkBytes, sliceSpec) {
    const bytes = chunkBytes instanceof Uint8Array ? chunkBytes : toBinaryView(chunkBytes);
    const status = sliceSpec && sliceSpec.status !== undefined ? sliceSpec.status : 206;
    const entryStart = normalizeSafeOffset(sliceSpec.entryStart, 'entryStart');
    const entryLength = normalizeSafeOffset(sliceSpec.entryLength, 'entryLength');
    const spanStart =
      sliceSpec && sliceSpec.spanStart !== undefined
        ? normalizeSafeOffset(sliceSpec.spanStart, 'spanStart')
        : entryStart;
    const relStart = status === 206 ? entryStart - spanStart : entryStart;
    const relEnd = relStart + entryLength;
    if (relStart < 0 || relEnd > bytes.byteLength) {
      throw new RangeError(
        `WGPK range slice [${relStart}..${relEnd}) exceeds chunk byteLength ${bytes.byteLength}`
      );
    }
    const slice = bytes.subarray(relStart, relEnd);
    const entryIndex =
      sliceSpec && sliceSpec.entryIndex !== undefined ? sliceSpec.entryIndex : 0;
    const wgsl = decodeUtf8Strict(slice, entryIndex);
    const corrupted =
      Boolean(sliceSpec && sliceSpec.checkCorruption) && looksLikeMidShaderCorruption(wgsl);
    return { wgsl, corrupted, slice };
  }

  /**
   * Parse and validate `shader-index.json` metadata generated by `playgta6-shaders`.
   *
   * @param {object | string} indexData
   * @returns {{
   *   abiVersion: number,
   *   pack: string | null,
   *   entries: Array<object>,
   * }}
   */
  function parseShaderIndexJson(indexData) {
    const parsed = typeof indexData === 'string' ? JSON.parse(indexData) : indexData;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new TypeError('shader-index.json payload must be a JSON object');
    }

    const abiVersion = parsed.abi_version;
    if (abiVersion !== SHADER_INDEX_ABI_VERSION) {
      throw new Error(
        `Unsupported shader-index.json abi_version ${abiVersion} (expected ${SHADER_INDEX_ABI_VERSION})`
      );
    }

    if (!parsed.shaders || typeof parsed.shaders !== 'object' || Array.isArray(parsed.shaders)) {
      throw new TypeError('shader-index.json must contain a "shaders" object');
    }

    const pack = typeof parsed.pack === 'string' ? parsed.pack : null;
    const entries = [];
    for (const [hashKey, raw] of Object.entries(parsed.shaders)) {
      if (!raw || typeof raw !== 'object') {
        throw new TypeError(`Invalid shader-index.json entry for "${hashKey}"`);
      }
      const hash = normalizeHash(hashKey);
      const hashHex = formatHashHex(hash);
      entries.push({
        hash,
        hashHex,
        stage: typeof raw.stage === 'string' ? raw.stage : null,
        wgslPath: typeof raw.wgsl === 'string' ? raw.wgsl : null,
        entryPoint:
          typeof raw.entry_point === 'string'
            ? raw.entry_point
            : typeof raw.entryPoint === 'string'
              ? raw.entryPoint
              : null,
        packOffset:
          typeof raw.pack_offset === 'number'
            ? raw.pack_offset
            : typeof raw.packOffset === 'number'
              ? raw.packOffset
              : null,
        packLength:
          typeof raw.pack_length === 'number'
            ? raw.pack_length
            : typeof raw.packLength === 'number'
              ? raw.packLength
              : null,
      });
    }

    return { abiVersion, pack, entries };
  }

  const api = Object.freeze({
    WGPK_MAGIC,
    WGPK_MAGIC_BYTES,
    WGPK_VERSION,
    WGPK_VERSION_V1,
    WGPK_VERSION_V2,
    WGPK_HEADER_BYTES,
    WGPK_ENTRY_BYTES,
    WGPK_ENTRY_BYTES_V1,
    WGPK_ENTRY_BYTES_V2,
    SHADER_INDEX_ABI_VERSION,
    WGSL_PACK_VARIANT,
    SHADER_STAGE,
    STAGE_NAMES,
    STAGE_NAME_TO_CODE,
    FNV1A_64_OFFSET_BASIS,
    FNV1A_64_PRIME,
    U64_MAX,
    U32_MAX,
    U32_RANGE_LIMIT,
    MAX_SAFE_INTEGER_BIGINT,
    wgpkEntryBytes,
    pickNonEmptyPackUrl,
    resolveWgslPackSelection,
    selectWgslPackUrl,
    normalizeSafeOffset,
    normalizeU64Offset,
    resolvePackVersionOption,
    sanitizeNonNegativeInt,
    isSharedArrayBuffer,
    toUint8Array,
    toBinaryView,
    decodeUtf8Strict,
    looksLikeMidShaderCorruption,
    fnv1a64,
    normalizeHash,
    formatHashHex,
    normalizeHashIterable,
    resolveStageCode,
    createDynamicShaderEntry,
    formatDynamicLookupRecord,
    parseWgpkHeader,
    parseWgpkEntryTable,
    buildWgpkTocBuffer,
    buildWgslPackBuffer,
    parseWgpkBufferPayload,
    populateRangedIndexEntries,
    parseWgpkIndexSlice,
    decodeWgpkRangeEntrySlice,
    parseShaderIndexJson,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpkBinaryFormat = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
