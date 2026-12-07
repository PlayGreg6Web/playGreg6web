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
  const FNV1A_64_INIT_HI = 0xcbf29ce4;
  const FNV1A_64_INIT_LO = 0x84222325;
  const FNV1A_64_PRIME_LO = 0x000001b3;
  const TWO_POW_32 = 4294967296;
  const MAX_SAFE_OFFSET_HI = 0x001fffff;
  const U64_MAX = 0xffffffffffffffffn;
  const U32_MAX = 0xffffffff;
  const U32_RANGE_LIMIT = 0x100000000;
  const MAX_SAFE_INTEGER_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);

  const textEncoder = new TextEncoder();
  const textDecoderStrict = new TextDecoder('utf-8', { fatal: true });
  // V3 codec must preserve a leading UTF-8 BOM as a U+FEFF character,
  // matching the Rust and native inspection readers.
  const v3TextDecoderStrict = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

  const hasOwn = Object.prototype.hasOwnProperty;

  // Precomputed 128-entry ASCII hex lookup table (-1 for non-hex) for zero-regex hash parsing.
  const HEX_CHAR_VALUES = new Int32Array(128);
  HEX_CHAR_VALUES.fill(-1);
  for (let i = 0; i < 10; i += 1) {
    HEX_CHAR_VALUES[48 + i] = i;
  }
  for (let i = 0; i < 6; i += 1) {
    HEX_CHAR_VALUES[97 + i] = 10 + i;
    HEX_CHAR_VALUES[65 + i] = 10 + i;
  }

  // Precomputed 256-entry lowercase hex byte table ('00'..'ff') for fast u64 hash formatting.
  const HEX_BYTES = new Array(256);
  for (let i = 0; i < 256; i += 1) {
    HEX_BYTES[i] = i < 16 ? `0${i.toString(16)}` : i.toString(16);
  }
  Object.freeze(HEX_BYTES);

  // Lookup table for module-scope invalid leading characters in looksLikeMidShaderCorruption:
  // } ] ) , . : ? + - * / % & | ^ ! = < >
  const MID_SHADER_BAD_FIRST_CHARS = new Uint8Array(128);
  (function initBadFirstChars() {
    const chars = '}]),.:?+-*/%&|^!=<>';
    for (let i = 0; i < chars.length; i += 1) {
      MID_SHADER_BAD_FIRST_CHARS[chars.charCodeAt(i)] = 1;
    }
  })();

  const MID_SHADER_FORBIDDEN_KEYWORDS = Object.freeze([
    'let',
    'return',
    'if',
    'else',
    'for',
    'while',
    'loop',
    'switch',
    'case',
    'default',
    'break',
    'continue',
    'discard',
  ]);

  function readU32LE(bytes, offset) {
    return (
      (bytes[offset] |
        (bytes[offset + 1] << 8) |
        (bytes[offset + 2] << 16) |
        (bytes[offset + 3] << 24)) >>>
      0
    );
  }

  function formatHashPartsHex(hi, lo) {
    return (
      '0x' +
      HEX_BYTES[(hi >>> 24) & 0xff] +
      HEX_BYTES[(hi >>> 16) & 0xff] +
      HEX_BYTES[(hi >>> 8) & 0xff] +
      HEX_BYTES[hi & 0xff] +
      HEX_BYTES[(lo >>> 24) & 0xff] +
      HEX_BYTES[(lo >>> 16) & 0xff] +
      HEX_BYTES[(lo >>> 8) & 0xff] +
      HEX_BYTES[lo & 0xff]
    );
  }

  function isWordCharCode(c) {
    return (
      (c >= 48 && c <= 57) ||
      (c >= 65 && c <= 90) ||
      (c >= 97 && c <= 122) ||
      c === 95
    );
  }

  function isCanonicalLowerHex18(str) {
    if (typeof str !== 'string' || str.length !== 18) return false;
    if (str.charCodeAt(0) !== 48 || str.charCodeAt(1) !== 120) return false;
    for (let i = 2; i < 18; i += 1) {
      const c = str.charCodeAt(i);
      if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false;
    }
    return true;
  }

  // Single-threaded scratch pair [hi, lo] for zero-alloc hex -> (u32, u32) hash parsing.
  const HASH_PARTS_SCRATCH = new Uint32Array(2);

  function parseHexSliceToParts(str, start, end) {
    const len = end - start;
    if (len < 1 || len > 16) return false;
    let hi = 0;
    let lo = 0;
    if (len <= 8) {
      for (let i = start; i < end; i += 1) {
        const c = str.charCodeAt(i);
        const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
        if (d < 0) return false;
        lo = (lo << 4) | d;
      }
      HASH_PARTS_SCRATCH[0] = 0;
      HASH_PARTS_SCRATCH[1] = lo >>> 0;
      return true;
    }
    const split = end - 8;
    for (let i = start; i < split; i += 1) {
      const c = str.charCodeAt(i);
      const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
      if (d < 0) return false;
      hi = (hi << 4) | d;
    }
    for (let i = split; i < end; i += 1) {
      const c = str.charCodeAt(i);
      const d = c < 128 ? HEX_CHAR_VALUES[c] : -1;
      if (d < 0) return false;
      lo = (lo << 4) | d;
    }
    HASH_PARTS_SCRATCH[0] = hi >>> 0;
    HASH_PARTS_SCRATCH[1] = lo >>> 0;
    return true;
  }

  function parseHexSliceToBigInt(str, start, end) {
    if (!parseHexSliceToParts(str, start, end)) {
      return null;
    }
    const hi = HASH_PARTS_SCRATCH[0];
    const lo = HASH_PARTS_SCRATCH[1];
    return hi === 0 ? BigInt(lo) : (BigInt(hi) << 32n) | BigInt(lo);
  }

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
    if (typeof value === 'bigint') {
      if (value < 0n || value > MAX_SAFE_INTEGER_BIGINT) {
        throw new RangeError(`Invalid WGPK ${label}: ${value.toString()}`);
      }
      const num = Number(value);
      if (!Number.isSafeInteger(num) || num < 0) {
        throw new RangeError(`Invalid WGPK ${label}: ${value.toString()}`);
      }
      return num;
    }
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
      throw new RangeError(`Invalid WGPK ${label}: ${value}`);
    }
    return value;
  }

  function measureUtf8ByteLength(str) {
    if (typeof str !== 'string') {
      return 0;
    }
    const len = str.length;
    let bytes = len;
    for (let i = 0; i < len; i += 1) {
      const code = str.charCodeAt(i);
      if (code < 0x80) {
        continue;
      }
      if (code < 0x800) {
        bytes += 1;
      } else if (code >= 0xd800 && code <= 0xdbff && i + 1 < len) {
        const next = str.charCodeAt(i + 1);
        if (next >= 0xdc00 && next <= 0xdfff) {
          // Surrogate pair: 2 UTF-16 code units -> 4 UTF-8 bytes (+2 over `len`).
          bytes += 2;
          i += 1;
        } else {
          // Unpaired high surrogate -> U+FFFD (3 UTF-8 bytes, +2 over 1 code unit).
          bytes += 2;
        }
      } else {
        bytes += 2;
      }
    }
    return bytes;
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
    // Zero-slice, zero-regex check: closing delimiters or binary operators cannot begin a WGSL module.
    const firstCode = wgsl.charCodeAt(i);
    if (firstCode < 128 && MID_SHADER_BAD_FIRST_CHARS[firstCode] === 1) {
      return true;
    }
    // Function-body-only statements at module scope (e.g. `let` causing WebGPU's
    // `CreateShaderModule: module-scope 'let' is invalid, use 'const'`).
    // Quick ASCII lowercase letter filter before keyword prefix checks.
    if (firstCode >= 98 && firstCode <= 119) {
      for (let k = 0; k < MID_SHADER_FORBIDDEN_KEYWORDS.length; k += 1) {
        const kw = MID_SHADER_FORBIDDEN_KEYWORDS[k];
        if (kw.charCodeAt(0) === firstCode && wgsl.startsWith(kw, i)) {
          const endPos = i + kw.length;
          if (endPos >= len || !isWordCharCode(wgsl.charCodeAt(endPos))) {
            return true;
          }
        }
      }
    }
    return false;
  }

  function fnv1a64UpdateBytes(bytes, hi, lo) {
    for (let i = 0; i < bytes.length; i += 1) {
      lo = (lo ^ bytes[i]) >>> 0;
      const pLo = lo * FNV1A_64_PRIME_LO;
      const carry = Math.floor(pLo / TWO_POW_32);
      hi = (hi * FNV1A_64_PRIME_LO + lo * 0x100 + carry) >>> 0;
      lo = pLo >>> 0;
    }
    return hi === 0 ? BigInt(lo) : (BigInt(hi) << 32n) | BigInt(lo);
  }

  /**
   * Compute deterministic 64-bit FNV-1a hash matching `fnv1a_64` in `shaders/src/convert.rs`.
   * Uses exact dual-u32 arithmetic (zero per-byte BigInt allocations) and hashes ASCII strings
   * directly without TextEncoder allocation.
   *
   * @param {Uint8Array | ArrayBuffer | ArrayBufferView | string} input
   * @returns {bigint} Unsigned 64-bit hash as BigInt
   */
  function fnv1a64(input) {
    if (typeof input === 'string') {
      let hi = FNV1A_64_INIT_HI;
      let lo = FNV1A_64_INIT_LO;
      const len = input.length;
      for (let i = 0; i < len; i += 1) {
        const code = input.charCodeAt(i);
        if (code >= 0x80) {
          return fnv1a64UpdateBytes(textEncoder.encode(input.slice(i)), hi, lo);
        }
        lo = (lo ^ code) >>> 0;
        const pLo = lo * FNV1A_64_PRIME_LO;
        const carry = Math.floor(pLo / TWO_POW_32);
        hi = (hi * FNV1A_64_PRIME_LO + lo * 0x100 + carry) >>> 0;
        lo = pLo >>> 0;
      }
      return hi === 0 ? BigInt(lo) : (BigInt(hi) << 32n) | BigInt(lo);
    }
    const bytes = toUint8Array(input, 'input');
    return fnv1a64UpdateBytes(bytes, FNV1A_64_INIT_HI, FNV1A_64_INIT_LO);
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
      const len = hash.length;
      if (
        len === 18 &&
        hash.charCodeAt(0) === 48 &&
        (hash.charCodeAt(1) === 120 || hash.charCodeAt(1) === 88)
      ) {
        const fast = parseHexSliceToBigInt(hash, 2, 18);
        if (fast !== null) {
          return fast;
        }
      } else if (len === 16) {
        const fast = parseHexSliceToBigInt(hash, 0, 16);
        if (fast !== null) {
          return fast;
        }
      }
      const trimmed = hash.trim();
      const tLen = trimmed.length;
      const start =
        tLen >= 2 &&
        trimmed.charCodeAt(0) === 48 &&
        (trimmed.charCodeAt(1) === 120 || trimmed.charCodeAt(1) === 88)
          ? 2
          : 0;
      const parsed = parseHexSliceToBigInt(trimmed, start, tLen);
      if (parsed === null) {
        throw new RangeError(`Invalid hex shader hash: ${JSON.stringify(hash)}`);
      }
      return parsed;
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
    if (isCanonicalLowerHex18(hash)) {
      return hash;
    }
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
      if (hasOwn.call(STAGE_NAMES, stage)) {
        return stage;
      }
      throw new RangeError(`Invalid shader stage code: ${stage}`);
    }
    if (typeof stage === 'string') {
      let code = hasOwn.call(STAGE_NAME_TO_CODE, stage) ? STAGE_NAME_TO_CODE[stage] : undefined;
      if (code === undefined) {
        const lower = stage.toLowerCase();
        code = hasOwn.call(STAGE_NAME_TO_CODE, lower) ? STAGE_NAME_TO_CODE[lower] : undefined;
      }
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

    const byteLength = measureUtf8ByteLength(wgslSource);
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

    const version = readU32LE(bytes, 4);
    const entryBytes = wgpkEntryBytes(version);
    if (entryBytes === null) {
      throw new Error(
        `Unsupported WGPK pack version ${version} (expected ${WGPK_VERSION_V1} or ${WGPK_VERSION_V2})`
      );
    }

    const entryCount = readU32LE(bytes, 8);
    const flags = readU32LE(bytes, 12);
    const tableBytes = entryCount * entryBytes;
    const dataStart = WGPK_HEADER_BYTES + tableBytes;
    if (!Number.isSafeInteger(tableBytes) || !Number.isSafeInteger(dataStart)) {
      throw new Error(
        `WGPK entry table size overflows safe integer bounds for ${entryCount} entries`
      );
    }

    return { version, entryBytes, entryCount, flags, tableBytes, dataStart };
  }

  /** Inspect a complete experimental WGPK v3 buffer. This is not a loadable pack. */
  function inspectWgpkV3(buffer) {
    const bytes = toBinaryView(buffer);
    if (isSharedArrayBuffer(bytes.buffer)) {
      throw new TypeError('WGPK v3 inspection does not accept shared memory');
    }
    if (bytes.length < WGPK_HEADER_BYTES || bytes[0] !== 87 || bytes[1] !== 71 ||
        bytes[2] !== 80 || bytes[3] !== 75 || readU32LE(bytes, 4) !== 3) {
      throw new Error('Expected a complete WGPK v3 buffer');
    }
    const count = readU32LE(bytes, 8);
    if (readU32LE(bytes, 12) !== 0) throw new Error('Invalid WGPK v3 header flags');
    const dataStart = WGPK_HEADER_BYTES + count * 24;
    if (dataStart > bytes.length) throw new Error('Truncated WGPK v3 table');
    const records = [];
    const hashes = new Set();
    const ranges = [];
    for (let idx = 0; idx < count; idx += 1) {
      const base = WGPK_HEADER_BYTES + idx * 24;
      const hash = (BigInt(readU32LE(bytes, base + 4)) << 32n) | BigInt(readU32LE(bytes, base));
      const stageCode = bytes[base + 8];
      const stage = STAGE_NAMES[stageCode];
      const status = bytes[base + 9];
      const reason = bytes[base + 10] | (bytes[base + 11] << 8);
      const length = readU32LE(bytes, base + 12);
      const offset = (BigInt(readU32LE(bytes, base + 20)) << 32n) | BigInt(readU32LE(bytes, base + 16));
      if (stage === undefined || hashes.has(hash)) throw new Error(`Invalid or duplicate WGPK v3 entry ${idx}`);
      hashes.add(hash);
      if (!((status === 0 && reason === 0) || (status === 1 && reason === 1))) {
        throw new Error(`Invalid WGPK v3 status or reason at entry ${idx}`);
      }
      if (status === 1 && (length === 0 || length > 4096)) {
        throw new Error(`Invalid WGPK v3 diagnostic length at entry ${idx}`);
      }
      const end = offset + BigInt(length);
      if (offset < BigInt(dataStart) || end > BigInt(bytes.length)) {
        throw new Error(`WGPK v3 entry ${idx} payload out of bounds`);
      }
      const startNumber = Number(offset);
      const endNumber = Number(end);
      ranges.push({ start: startNumber, end: endNumber });
      let payload;
      try {
        payload = v3TextDecoderStrict.decode(bytes.subarray(startNumber, endNumber));
      } catch {
        throw new Error(`WGPK v3 entry ${idx} payload is not valid UTF-8`);
      }
      records.push(Object.freeze(status === 0
        ? { hash, stage, stageCode, status: 'shader', source: payload }
        : { hash, stage, stageCode, status: 'rejected', reason, diagnostic: payload }));
    }
    ranges.sort((a, b) => a.start - b.start || a.end - b.end);
    let previousNonempty = null;
    for (const range of ranges) {
      if (previousNonempty && range.start < previousNonempty.end &&
          (range.end > range.start || range.start > previousNonempty.start)) {
        throw new Error('Overlapping WGPK v3 payloads');
      }
      if (range.end > range.start) previousNonempty = range;
    }
    return Object.freeze(records);
  }

  /**
   * Parse and validate the WGPK v1 (20-byte) or v2 (24-byte, 64-bit offsets for >4 GiB packs)
   * TOC entry table using direct little-endian byte reads (zero DataView, zero per-entry
   * BigInt offset arithmetic on safe-integer v2 offsets up to 8 PiB, and table-driven hex
   * formatting), verifying stage codes, bounds, overflow, and non-overlapping payload ranges.
   *
   * @param {Uint8Array | ArrayBuffer | SharedArrayBuffer | ArrayBufferView} bufferOrBytes
   * @param {{ version: number, entryBytes?: number, entryCount: number, dataStart: number }} header
   * @param {number | null | undefined} totalFileBytes
   */
  function scanWgpkEntryTable(bufferOrBytes, header, totalFileBytes, rangedTarget) {
    const bytes = bufferOrBytes instanceof Uint8Array ? bufferOrBytes : toBinaryView(bufferOrBytes);
    if (!header || typeof header !== 'object') {
      throw new TypeError('Invalid WGPK header object');
    }
    const { version, entryCount, dataStart } = header;
    const expectedEntryBytes = wgpkEntryBytes(version);
    const entryBytes = header.entryBytes ?? expectedEntryBytes;
    if (expectedEntryBytes === null || entryBytes !== expectedEntryBytes) {
      throw new Error(
        `Unsupported WGPK pack version or entry size ${version} (expected ${WGPK_VERSION_V1} or ${WGPK_VERSION_V2})`
      );
    }
    if (!Number.isSafeInteger(entryCount) || entryCount < 0 || entryCount > U32_MAX) {
      throw new RangeError(`Invalid WGPK entryCount: ${entryCount}`);
    }
    const expectedDataStart = WGPK_HEADER_BYTES + entryCount * entryBytes;
    if (
      !Number.isSafeInteger(expectedDataStart) ||
      !Number.isSafeInteger(dataStart) ||
      dataStart < expectedDataStart
    ) {
      throw new RangeError(
        `Invalid WGPK header dataStart ${dataStart} for ${entryCount} entries (minimum ${expectedDataStart})`
      );
    }
    if (bytes.byteLength < dataStart) {
      throw new Error(
        `WGPK pack truncated: ${bytes.byteLength} bytes (header + ${entryCount} entry table records require at least ${dataStart} bytes)`
      );
    }
    const normalizedTotalFileBytes =
      totalFileBytes !== null && totalFileBytes !== undefined
        ? normalizeSafeOffset(totalFileBytes, 'totalFileBytes')
        : null;
    if (normalizedTotalFileBytes !== null && normalizedTotalFileBytes < dataStart) {
      throw new Error(
        `WGPK pack truncated: ${normalizedTotalFileBytes} total bytes (header + ${entryCount} entry table records require at least ${dataStart} bytes)`
      );
    }

    const isV2 = version === WGPK_VERSION_V2;
    const entries = new Array(entryCount);
    const cacheRef = rangedTarget !== null ? rangedTarget.cacheRef : null;
    const byHash = rangedTarget !== null ? rangedTarget.byHash : null;
    const byHex = rangedTarget !== null ? rangedTarget.byHex : null;
    let outOfOrder = false;
    let nonEmptyCount = 0;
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
      normalizedTotalFileBytes !== null
        ? isV2
          ? normalizedTotalFileBytes
          : Math.min(normalizedTotalFileBytes, U32_RANGE_LIMIT)
        : isV2
          ? Number.MAX_SAFE_INTEGER
          : U32_RANGE_LIMIT;

    for (let idx = 0; idx < entryCount; idx += 1) {
      const base = WGPK_HEADER_BYTES + idx * entryBytes;
      const hashLo = readU32LE(bytes, base);
      const hashHi = readU32LE(bytes, base + 4);
      const hash = hashHi === 0 ? BigInt(hashLo) : (BigInt(hashHi) << 32n) | BigInt(hashLo);
      const stageCode = bytes[base + 8];
      const stage = STAGE_NAMES[stageCode];
      if (stage === undefined) {
        throw new Error(`Invalid WGPK shader stage value ${stageCode} at entry ${idx}`);
      }
      if (bytes[base + 9] || bytes[base + 10] || bytes[base + 11]) {
        throw new Error(`Non-zero WGPK reserved bytes at entry ${idx}`);
      }
      let offset;
      let length;
      let end;
      if (isV2) {
        length = readU32LE(bytes, base + 12);
        const offLo = readU32LE(bytes, base + 16);
        const offHi = readU32LE(bytes, base + 20);
        if (offHi <= MAX_SAFE_OFFSET_HI) {
          offset = offHi * TWO_POW_32 + offLo;
          end = offset + length;
          if (end > Number.MAX_SAFE_INTEGER) {
            const offsetBig = (BigInt(offHi) << 32n) | BigInt(offLo);
            throw new Error(
              `WGPK v2 entry ${idx} payload [${offsetBig}..+${length}] exceeds safe integer offset limit (${Number.MAX_SAFE_INTEGER})`
            );
          }
        } else {
          const offsetBig = (BigInt(offHi) << 32n) | BigInt(offLo);
          const endBig = offsetBig + BigInt(length);
          if (endBig > U64_MAX) {
            throw new Error(
              `WGPK v2 entry ${idx} payload [${offsetBig}..+${length}] overflows u64 bounds`
            );
          }
          throw new Error(
            `WGPK v2 entry ${idx} payload [${offsetBig}..+${length}] exceeds safe integer offset limit (${Number.MAX_SAFE_INTEGER})`
          );
        }
      } else {
        offset = readU32LE(bytes, base + 12);
        length = readU32LE(bytes, base + 16);
        end = offset + length;
      }

      if (!Number.isSafeInteger(end) || offset < dataStart || end > upperBound) {
        throw new Error(
          `WGPK entry ${idx} payload [${offset}..+${length}] is out of bounds (valid payload range: [${dataStart}..${upperBound}])`
        );
      }

      if (length > 0) {
        nonEmptyCount += 1;
        if (!outOfOrder) {
          if (offset < prevNonEmptyEnd) {
            if (offset >= prevNonEmptyStart) {
              throw new Error(
                `WGPK overlapping payload ranges detected between entry ${prevNonEmptyIndex} [${prevNonEmptyStart}..${prevNonEmptyEnd}) and entry ${idx} [${offset}..${end})`
              );
            }
            outOfOrder = true;
          } else {
            prevNonEmptyStart = offset;
            prevNonEmptyEnd = end;
            prevNonEmptyIndex = idx;
          }
        }
      }

      if (end > maxEnd) {
        maxEnd = end;
      }

      totalPayloadBytes += length;
      stageCounts[stage] += 1;

      const hashHex = formatHashPartsHex(hashHi, hashLo);
      if (cacheRef !== null) {
        const entry = new RangedPackEntry(
          hash,
          hashHex,
          stage,
          stageCode,
          offset,
          length,
          idx,
          cacheRef
        );
        entries[idx] = entry;
        byHash.set(hash, entry);
        byHex.set(hashHex, entry);
      } else {
        entries[idx] = {
          index: idx,
          hash,
          hashHex,
          stage,
          stageCode,
          offset,
          length,
          end,
        };
      }
    }

    // Reject overlapping non-empty payload ranges across out-of-order entries without
    // allocating N temporary { start, end, index } wrapper objects.
    if (outOfOrder && nonEmptyCount > 1) {
      const sortedIndices = new Int32Array(nonEmptyCount);
      let writeIdx = 0;
      for (let k = 0; k < entryCount; k += 1) {
        if (entries[k].length > 0) {
          sortedIndices[writeIdx] = k;
          writeIdx += 1;
        }
      }
      sortedIndices.sort((aIdx, bIdx) => {
        const a = entries[aIdx];
        const b = entries[bIdx];
        if (a.offset !== b.offset) return a.offset < b.offset ? -1 : 1;
        const aEnd = a.offset + a.length;
        const bEnd = b.offset + b.length;
        return aEnd < bEnd ? -1 : aEnd > bEnd ? 1 : 0;
      });
      for (let i = 1; i < nonEmptyCount; i += 1) {
        const pIdx = sortedIndices[i - 1];
        const cIdx = sortedIndices[i];
        const prev = entries[pIdx];
        const curr = entries[cIdx];
        const prevEnd = prev.offset + prev.length;
        if (curr.offset < prevEnd) {
          throw new Error(
            `WGPK overlapping payload ranges detected between entry ${pIdx} [${prev.offset}..${prevEnd}) and entry ${cIdx} [${curr.offset}..${curr.offset + curr.length})`
          );
        }
      }
    }

    return cacheRef !== null
      ? { entryList: entries, stageCounts, totalPayloadBytes, maxEnd }
      : { rawEntries: entries, stageCounts, totalPayloadBytes, maxEnd };
  }

  function parseWgpkEntryTable(bufferOrBytes, header, totalFileBytes) {
    return scanWgpkEntryTable(bufferOrBytes, header, totalFileBytes, null);
  }

  /**
   * Parse a WGPK v1/v2 header + TOC into compact flat typed arrays (`Uint32Array` hashHi/hashLo,
   * `Uint8Array` stages, `Float64Array` offsets, `Uint32Array` lengths) with O(log N) binary
   * search when hashes are sorted ascending (or lazy Map index fallback when unsorted).
   * Minimizes heap footprint on 5.2 GB WGPK v2 packs with 15,000+ entries.
   *
   * @param {Uint8Array | ArrayBuffer | SharedArrayBuffer | ArrayBufferView} bufferOrBytes
   * @param {{ totalBytes?: number | null, totalSize?: number | null }} [options]
   */
  function parseWgpkTocCompact(bufferOrBytes, options = {}) {
    const bytes = bufferOrBytes instanceof Uint8Array ? bufferOrBytes : toBinaryView(bufferOrBytes);
    const rawTotal =
      options && options.totalSize !== undefined && options.totalSize !== null
        ? options.totalSize
        : options && options.totalBytes !== undefined && options.totalBytes !== null
          ? options.totalBytes
          : null;
    const totalBytes = rawTotal !== null ? normalizeSafeOffset(rawTotal, 'totalBytes') : null;

    const header = parseWgpkHeader(bytes);
    const { version, entryBytes, entryCount, dataStart } = header;
    if (bytes.byteLength < dataStart) {
      throw new Error(
        `WGPK pack truncated: ${bytes.byteLength} bytes (header + ${entryCount} entry table records require at least ${dataStart} bytes)`
      );
    }
    if (totalBytes !== null && totalBytes < dataStart) {
      throw new Error(
        `WGPK pack truncated: ${totalBytes} total bytes (header + ${entryCount} entry table records require at least ${dataStart} bytes)`
      );
    }

    const isV2 = version === WGPK_VERSION_V2;
    const upperBound =
      totalBytes !== null
        ? isV2
          ? totalBytes
          : Math.min(totalBytes, U32_RANGE_LIMIT)
        : isV2
          ? Number.MAX_SAFE_INTEGER
          : U32_RANGE_LIMIT;

    const hashHi = new Uint32Array(entryCount);
    const hashLo = new Uint32Array(entryCount);
    const stages = new Uint8Array(entryCount);
    const offsets = new Float64Array(entryCount);
    const lengths = new Uint32Array(entryCount);

    let sortedByHash = true;
    let prevHashHi = 0;
    let prevHashLo = 0;
    let outOfOrder = false;
    let nonEmptyCount = 0;
    let prevNonEmptyStart = -1;
    let prevNonEmptyEnd = dataStart;
    let prevNonEmptyIndex = -1;
    const stageCounts = { vertex: 0, fragment: 0, compute: 0 };
    let totalPayloadBytes = 0;
    let maxEnd = dataStart;

    for (let idx = 0; idx < entryCount; idx += 1) {
      const base = WGPK_HEADER_BYTES + idx * entryBytes;
      const hLo = readU32LE(bytes, base);
      const hHi = readU32LE(bytes, base + 4);
      const stageCode = bytes[base + 8];
      const stage = STAGE_NAMES[stageCode];
      if (stage === undefined) {
        throw new Error(`Invalid WGPK shader stage value ${stageCode} at entry ${idx}`);
      }

      if (bytes[base + 9] || bytes[base + 10] || bytes[base + 11]) {
        throw new Error(`Non-zero WGPK reserved bytes at entry ${idx}`);
      }

      if (idx > 0 && sortedByHash) {
        if (hHi < prevHashHi || (hHi === prevHashHi && hLo <= prevHashLo)) {
          sortedByHash = false;
        }
      }
      prevHashHi = hHi;
      prevHashLo = hLo;

      let offset;
      let length;
      let end;
      if (isV2) {
        length = readU32LE(bytes, base + 12);
        const offLo = readU32LE(bytes, base + 16);
        const offHi = readU32LE(bytes, base + 20);
        if (offHi <= MAX_SAFE_OFFSET_HI) {
          offset = offHi * TWO_POW_32 + offLo;
          end = offset + length;
          if (end > Number.MAX_SAFE_INTEGER) {
            const offsetBig = (BigInt(offHi) << 32n) | BigInt(offLo);
            throw new Error(
              `WGPK v2 entry ${idx} payload [${offsetBig}..+${length}] exceeds safe integer offset limit (${Number.MAX_SAFE_INTEGER})`
            );
          }
        } else {
          const offsetBig = (BigInt(offHi) << 32n) | BigInt(offLo);
          const endBig = offsetBig + BigInt(length);
          if (endBig > U64_MAX) {
            throw new Error(
              `WGPK v2 entry ${idx} payload [${offsetBig}..+${length}] overflows u64 bounds`
            );
          }
          throw new Error(
            `WGPK v2 entry ${idx} payload [${offsetBig}..+${length}] exceeds safe integer offset limit (${Number.MAX_SAFE_INTEGER})`
          );
        }
      } else {
        offset = readU32LE(bytes, base + 12);
        length = readU32LE(bytes, base + 16);
        end = offset + length;
      }

      if (!Number.isSafeInteger(end) || offset < dataStart || end > upperBound) {
        throw new Error(
          `WGPK entry ${idx} payload [${offset}..+${length}] is out of bounds (valid payload range: [${dataStart}..${upperBound}])`
        );
      }

      if (length > 0) {
        nonEmptyCount += 1;
        if (!outOfOrder) {
          if (offset < prevNonEmptyEnd) {
            if (offset >= prevNonEmptyStart) {
              throw new Error(
                `WGPK overlapping payload ranges detected between entry ${prevNonEmptyIndex} [${prevNonEmptyStart}..${prevNonEmptyEnd}) and entry ${idx} [${offset}..${end})`
              );
            }
            outOfOrder = true;
          } else {
            prevNonEmptyStart = offset;
            prevNonEmptyEnd = end;
            prevNonEmptyIndex = idx;
          }
        }
      }

      if (end > maxEnd) {
        maxEnd = end;
      }
      totalPayloadBytes += length;
      stageCounts[stage] += 1;

      hashHi[idx] = hHi;
      hashLo[idx] = hLo;
      stages[idx] = stageCode;
      offsets[idx] = offset;
      lengths[idx] = length;
    }

    if (outOfOrder && nonEmptyCount > 1) {
      const sortedIndices = new Int32Array(nonEmptyCount);
      let writeIdx = 0;
      for (let k = 0; k < entryCount; k += 1) {
        if (lengths[k] > 0) {
          sortedIndices[writeIdx] = k;
          writeIdx += 1;
        }
      }
      sortedIndices.sort((aIdx, bIdx) => {
        const ao = offsets[aIdx];
        const bo = offsets[bIdx];
        if (ao !== bo) return ao < bo ? -1 : 1;
        const ae = ao + lengths[aIdx];
        const be = bo + lengths[bIdx];
        return ae < be ? -1 : ae > be ? 1 : 0;
      });
      for (let i = 1; i < nonEmptyCount; i += 1) {
        const pIdx = sortedIndices[i - 1];
        const cIdx = sortedIndices[i];
        const pEnd = offsets[pIdx] + lengths[pIdx];
        if (offsets[cIdx] < pEnd) {
          throw new Error(
            `WGPK overlapping payload ranges detected between entry ${pIdx} [${offsets[pIdx]}..${pEnd}) and entry ${cIdx} [${offsets[cIdx]}..${offsets[cIdx] + lengths[cIdx]})`
          );
        }
      }
    }

    let unsortedIndexMap = null;

    function findIndexByHashParts(targetHi, targetLo) {
      if (sortedByHash) {
        let lo = 0;
        let hi = entryCount - 1;
        while (lo <= hi) {
          const mid = (lo + hi) >>> 1;
          const mHi = hashHi[mid];
          if (mHi < targetHi) {
            lo = mid + 1;
          } else if (mHi > targetHi) {
            hi = mid - 1;
          } else {
            const mLo = hashLo[mid];
            if (mLo < targetLo) {
              lo = mid + 1;
            } else if (mLo > targetLo) {
              hi = mid - 1;
            } else {
              return mid;
            }
          }
        }
        return -1;
      }
      if (unsortedIndexMap === null) {
        unsortedIndexMap = new Map();
        for (let i = 0; i < entryCount; i += 1) {
          const h = hashHi[i] === 0 ? BigInt(hashLo[i]) : (BigInt(hashHi[i]) << 32n) | BigInt(hashLo[i]);
          unsortedIndexMap.set(h, i);
        }
      }
      const key = targetHi === 0 ? BigInt(targetLo) : (BigInt(targetHi) << 32n) | BigInt(targetLo);
      const idx = unsortedIndexMap.get(key);
      return idx !== undefined ? idx : -1;
    }

    function getEntryAt(idx) {
      if (idx < 0 || idx >= entryCount) {
        return null;
      }
      const hHi = hashHi[idx];
      const hLo = hashLo[idx];
      const stageCode = stages[idx];
      const offset = offsets[idx];
      const length = lengths[idx];
      return {
        index: idx,
        hash: hHi === 0 ? BigInt(hLo) : (BigInt(hHi) << 32n) | BigInt(hLo),
        hashHex: formatHashPartsHex(hHi, hLo),
        stage: STAGE_NAMES[stageCode],
        stageCode,
        offset,
        length,
        end: offset + length,
      };
    }

    function findIndexByHash(rawHash) {
      if (typeof rawHash === 'string') {
        const len = rawHash.length;
        if (
          len === 18 &&
          rawHash.charCodeAt(0) === 48 &&
          (rawHash.charCodeAt(1) === 120 || rawHash.charCodeAt(1) === 88) &&
          parseHexSliceToParts(rawHash, 2, 18)
        ) {
          return findIndexByHashParts(HASH_PARTS_SCRATCH[0], HASH_PARTS_SCRATCH[1]);
        }
        if (len === 16 && parseHexSliceToParts(rawHash, 0, 16)) {
          return findIndexByHashParts(HASH_PARTS_SCRATCH[0], HASH_PARTS_SCRATCH[1]);
        }
        const trimmed = rawHash.trim();
        const tLen = trimmed.length;
        const start =
          tLen >= 2 &&
          trimmed.charCodeAt(0) === 48 &&
          (trimmed.charCodeAt(1) === 120 || trimmed.charCodeAt(1) === 88)
            ? 2
            : 0;
        if (!parseHexSliceToParts(trimmed, start, tLen)) {
          throw new RangeError(`Invalid hex shader hash: ${JSON.stringify(rawHash)}`);
        }
        return findIndexByHashParts(HASH_PARTS_SCRATCH[0], HASH_PARTS_SCRATCH[1]);
      }
      if (typeof rawHash === 'number') {
        if (!Number.isInteger(rawHash) || !Number.isSafeInteger(rawHash) || rawHash < 0) {
          throw new RangeError(
            `Numeric shader hash must be a non-negative safe integer, got: ${rawHash}`
          );
        }
        const targetHi = Math.floor(rawHash / TWO_POW_32) >>> 0;
        const targetLo = rawHash >>> 0;
        return findIndexByHashParts(targetHi, targetLo);
      }
      const h = normalizeHash(rawHash);
      const targetLo = Number(h & 0xffffffffn) >>> 0;
      const targetHi = Number((h >> 32n) & 0xffffffffn) >>> 0;
      return findIndexByHashParts(targetHi, targetLo);
    }

    return {
      header,
      entryCount,
      hashHi,
      hashLo,
      stages,
      offsets,
      lengths,
      stageCounts,
      totalPayloadBytes,
      maxEnd,
      sortedByHash,
      findIndexByHashParts,
      findIndexByHash,
      getEntryAt,
      lookupByHash(rawHash) {
        const idx = findIndexByHash(rawHash);
        return idx >= 0 ? getEntryAt(idx) : null;
      },
    };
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

  // Decode/read helper shared by BufferPackEntry.prototype.wgsl and buffer-pack entries.
  function readBufferEntryWgsl(st, idx, entry) {
    if (st.bytes === null) {
      throw new Error(`WGPK buffer pack has been destroyed; shader ${entry.hashHex} is unavailable`);
    }
    let cached = st.cachedWgsls[idx];
    if (cached === null) {
      const slice = st.bytes.subarray(entry.offset, entry.offset + entry.length);
      cached = decodeUtf8Strict(slice, idx);
      st.cachedWgsls[idx] = cached;
      st.bufferTextState.retainedBytes += entry.length;
      st.bufferTextState.retainedEntries += 1;
      const flag = st.flags[idx];
      if ((flag & 1) === 0) {
        st.flags[idx] = flag | 1;
        st.decodedCount += 1;
      } else if ((flag & 2) !== 0) {
        st.flags[idx] = flag & ~2;
        st.bufferTextState.lazyRedecodes += 1;
      }
      if (typeof st.bufferTextState.onMutate === 'function') {
        st.bufferTextState.onMutate();
      }
    }
    return cached;
  }

  // Shared zero-closure getter for buffer-mode WGPK entries.
  function bufferEntryWgslGetter() {
    return readBufferEntryWgsl(this._bufState, this._index, this);
  }

  // Shared zero-closure getter for ranged-mode WGPK entries.
  function rangedEntryWgslGetter() {
    const ref = this._cacheRef;
    const cached = ref.pinnedWgslCache.get(this.hash) ?? ref.wgslCache.get(this.hash);
    if (cached !== undefined) {
      return cached.wgsl;
    }
    if (this.length === 0) {
      return '';
    }
    throw new Error(
      `WGPK shader ${this.hashHex} is not loaded locally in ranged mode; call getWgslAsync(hash) first`
    );
  }

  class BufferPackEntry {
    #index;
    #bufState;
    constructor(hash, hashHex, stage, stageCode, offset, length, index, bufState) {
      this.hash = hash;
      this.hashHex = hashHex;
      this.stage = stage;
      this.stageCode = stageCode;
      this.offset = offset;
      this.length = length;
      this.#index = index;
      this.#bufState = bufState;
    }
    get _index() {
      return this.#index;
    }
    get _bufState() {
      return this.#bufState;
    }
  }
  Object.defineProperty(BufferPackEntry.prototype, 'wgsl', {
    enumerable: true,
    configurable: true,
    get: bufferEntryWgslGetter,
  });

  class RangedPackEntry {
    #index;
    #cacheRef;
    #wasTextReleased = false;
    constructor(hash, hashHex, stage, stageCode, offset, length, index, cacheRef) {
      this.hash = hash;
      this.hashHex = hashHex;
      this.stage = stage;
      this.stageCode = stageCode;
      this.offset = offset;
      this.length = length;
      this.#index = index;
      this.#cacheRef = cacheRef;
    }
    get _index() {
      return this.#index;
    }
    get _cacheRef() {
      return this.#cacheRef;
    }
    get _wasTextReleased() {
      return this.#wasTextReleased;
    }
    set _wasTextReleased(val) {
      this.#wasTextReleased = Boolean(val);
    }
  }
  Object.defineProperty(RangedPackEntry.prototype, 'wgsl', {
    enumerable: true,
    configurable: true,
    get: rangedEntryWgslGetter,
  });

  /**
   * Parse and materialize a full in-memory WGPK buffer into compact entry records,
   * hash/hex lookup maps, and a zero-copy `bufferTextState` supporting post-compile
   * WGSL string eviction and lazy UTF-8 re-decoding (#2162) with zero per-entry closures.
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

    const entryCount = header.entryCount;
    const entryList = new Array(entryCount);
    const byHash = new Map();
    const byHex = new Map();
    const hashToIndex = new Map();
    const cachedWgsls = new Array(entryCount);
    const flags = new Uint8Array(entryCount); // bit 0 = hasDecoded, bit 1 = wasReleased
    const lengths = new Uint32Array(entryCount);

    const bufState = {
      bytes,
      cachedWgsls,
      flags,
      decodedCount: 0,
      bufferTextState: null,
    };

    const bufferTextState = {
      retainedBytes: 0,
      retainedEntries: 0,
      bytesReleased: 0,
      releases: 0,
      lazyRedecodes: 0,
      onMutate: null,
      isCached(hashKey) {
        const idx = hashToIndex.get(hashKey);
        return idx !== undefined && cachedWgsls[idx] !== null;
      },
      release(hashKey) {
        const idx = hashToIndex.get(hashKey);
        if (idx === undefined || cachedWgsls[idx] === null) {
          return -1;
        }
        const entryByteLength = lengths[idx];
        cachedWgsls[idx] = null;
        flags[idx] |= 2;
        bufferTextState.retainedBytes = Math.max(0, bufferTextState.retainedBytes - entryByteLength);
        bufferTextState.retainedEntries = Math.max(0, bufferTextState.retainedEntries - 1);
        bufferTextState.bytesReleased += entryByteLength;
        bufferTextState.releases += 1;
        return entryByteLength;
      },
      releaseAll() {
        let releasedCount = 0;
        let bytesReleased = 0;
        for (let idx = 0; idx < entryCount; idx += 1) {
          if (cachedWgsls[idx] !== null) {
            const entryByteLength = lengths[idx];
            cachedWgsls[idx] = null;
            flags[idx] |= 2;
            bufferTextState.retainedBytes = Math.max(
              0,
              bufferTextState.retainedBytes - entryByteLength
            );
            bufferTextState.retainedEntries = Math.max(0, bufferTextState.retainedEntries - 1);
            bufferTextState.bytesReleased += entryByteLength;
            bufferTextState.releases += 1;
            releasedCount += 1;
            bytesReleased += entryByteLength;
          }
        }
        return { releasedCount, bytesReleased };
      },
      dispose() {
        const res = bufferTextState.releaseAll();
        bufState.bytes = null;
        bufferTextState.onMutate = null;
        hashToIndex.clear();
        return res;
      },
    };
    bufState.bufferTextState = bufferTextState;

    const packWgslDesc = {
      enumerable: true,
      configurable: true,
      get() {
        if (bufState.bytes === null) {
          throw new Error(`WGPK buffer pack has been destroyed; shader ${this.hashHex} is unavailable`);
        }
        return readBufferEntryWgsl(bufState, hashToIndex.get(this.hash), this);
      },
    };

    for (let idx = 0; idx < entryCount; idx += 1) {
      const raw = rawEntries[idx];
      const entryByteLength = raw.length;
      lengths[idx] = entryByteLength;

      if (lazyDecode) {
        cachedWgsls[idx] = null;
      } else {
        cachedWgsls[idx] = decodeUtf8Strict(bytes.subarray(raw.offset, raw.end), idx);
        flags[idx] = 1;
        bufState.decodedCount += 1;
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
      Object.defineProperty(entry, 'wgsl', packWgslDesc);

      hashToIndex.set(raw.hash, idx);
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
      getDecodedCount: () => bufState.decodedCount,
      mode: 'buffer',
      bufferTextState,
    };
  }

  /**
   * Populate ranged-mode entry descriptor objects whose shared `.wgsl` getter resolves directly
   * from `pinnedWgslCache` / `wgslCache` with zero per-entry closures and without holding raw
   * pack payload buffers in memory.
   *
   * @param {Array<object>} rawEntries
   * @param {Map<bigint, { wgsl: string, byteLength: number }>} wgslCache
   * @param {Map<bigint, { wgsl: string, byteLength: number }>} pinnedWgslCache
   * @param {Map<bigint, object>} byHash
   * @param {Map<string, object>} byHex
   * @returns {Array<object>}
   */
  function populateRangedIndexEntries(rawEntries, wgslCache, pinnedWgslCache, byHash, byHex) {
    const len = rawEntries.length;
    const entryList = new Array(len);
    byHash.clear();
    byHex.clear();
    const cacheRef = { wgslCache, pinnedWgslCache };

    for (let idx = 0; idx < len; idx += 1) {
      const raw = rawEntries[idx];
      const entry = new RangedPackEntry(
        raw.hash,
        raw.hashHex,
        raw.stage,
        raw.stageCode,
        raw.offset,
        raw.length,
        idx,
        cacheRef
      );

      entryList[idx] = entry;
      byHash.set(raw.hash, entry);
      byHex.set(raw.hashHex, entry);
    }

    return entryList;
  }

  /**
   * Parse only the WGPK v1/v2 header + TOC entry table slice into ranged index metadata
   * in a single pass without holding payload bytes or allocating a throwaway rawEntries array.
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
    const totalBytes = rawTotal !== null ? normalizeSafeOffset(rawTotal, 'totalBytes') : null;

    const header = parseWgpkHeader(bytes);
    const wgslCache = new Map();
    const pinnedWgslCache = new Map();
    const rangedDecodeCounter = { count: 0 };
    const byHash = new Map();
    const byHex = new Map();
    const cacheRef = { wgslCache, pinnedWgslCache };

    const { entryList, stageCounts, totalPayloadBytes, maxEnd } = scanWgpkEntryTable(
      bytes,
      header,
      totalBytes,
      { cacheRef, byHash, byHex }
    );

    return {
      header,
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
    if (!sliceSpec || typeof sliceSpec !== 'object') {
      throw new TypeError('sliceSpec must be an object');
    }
    const status = sliceSpec.status !== undefined ? sliceSpec.status : 206;
    if (status !== 206 && status !== 200) {
      throw new RangeError(`Unsupported WGPK range slice HTTP status: ${status}`);
    }
    const entryStart = normalizeSafeOffset(sliceSpec.entryStart, 'entryStart');
    const entryLength = normalizeSafeOffset(sliceSpec.entryLength, 'entryLength');
    const spanStart =
      sliceSpec.spanStart !== undefined
        ? normalizeSafeOffset(sliceSpec.spanStart, 'spanStart')
        : entryStart;
    const relStart = status === 206 ? entryStart - spanStart : entryStart;
    const relEnd = relStart + entryLength;
    if (
      !Number.isSafeInteger(relStart) ||
      !Number.isSafeInteger(relEnd) ||
      relStart < 0 ||
      relEnd > bytes.byteLength
    ) {
      throw new RangeError(
        `WGPK range slice [${relStart}..${relEnd}) exceeds chunk byteLength ${bytes.byteLength}`
      );
    }
    const slice = bytes.subarray(relStart, relEnd);
    const entryIndex = sliceSpec.entryIndex !== undefined ? sliceSpec.entryIndex : 0;
    const wgsl = decodeUtf8Strict(slice, entryIndex);
    const corrupted =
      Boolean(sliceSpec.checkCorruption) && looksLikeMidShaderCorruption(wgsl);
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
    const rawShaders = parsed.shaders;
    const entries = [];
    for (const hashKey in rawShaders) {
      if (!hasOwn.call(rawShaders, hashKey)) continue;
      const raw = rawShaders[hashKey];
      if (!raw || typeof raw !== 'object') {
        throw new TypeError(`Invalid shader-index.json entry for "${hashKey}"`);
      }
      const hash = normalizeHash(hashKey);
      const hashHex = isCanonicalLowerHex18(hashKey) ? hashKey : formatHashHex(hash);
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
          typeof raw.pack_offset === 'number' &&
          Number.isSafeInteger(raw.pack_offset) &&
          raw.pack_offset >= 0
            ? raw.pack_offset
            : typeof raw.packOffset === 'number' &&
                Number.isSafeInteger(raw.packOffset) &&
                raw.packOffset >= 0
              ? raw.packOffset
              : null,
        packLength:
          typeof raw.pack_length === 'number' &&
          Number.isSafeInteger(raw.pack_length) &&
          raw.pack_length >= 0
            ? raw.pack_length
            : typeof raw.packLength === 'number' &&
                Number.isSafeInteger(raw.packLength) &&
                raw.packLength >= 0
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
    measureUtf8ByteLength,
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
    formatHashPartsHex,
    normalizeHashIterable,
    resolveStageCode,
    createDynamicShaderEntry,
    formatDynamicLookupRecord,
    parseWgpkHeader,
    inspectWgpkV3,
    parseWgpkEntryTable,
    parseWgpkTocCompact,
    buildWgpkTocBuffer,
    buildWgslPackBuffer,
    RangedPackEntry,
    BufferPackEntry,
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
