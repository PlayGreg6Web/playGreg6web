'use strict';

// Fault-record normalization, sanitization, cloning, and diagnostic/telemetry formatting
// helpers extracted from web/loader.js (Issue #2294).
//
// Zero external dependencies; dual UMD export compatible with classic Web Workers
// (`importScripts('./workers/loader_fault_diagnostics.js')` -> `globalThis.PlayGta6LoaderFaultDiagnostics`)
// and Node.js CommonJS (`module.exports`).

(function initPlayGta6LoaderFaultDiagnostics(root) {
  const FAULT_RECORD_MESSAGE_TYPE = 'fault-record';
  const FAULT_RECORD_PREFIX = '[fault-record]';
  const FAULT_RECORD_LINE_RE = /\[fault-record\][ \t]*([^\r\n]*)/i;
  const FAULT_RECORD_FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
  const FAULT_RECORD_NUMERIC_KEYS = new Set([
    'thread',
    'elapsed_ms',
    'slot',
    'com_slot',
    'unimplemented_com_slot',
  ]);

  // Bounded sanitization limits so malformed/adversarial payloads cannot cause
  // unbounded memory growth, stack overflow, or host path leakage.
  const FAULT_RECORD_MAX_LINE_CHARS = 65536;
  const FAULT_RECORD_MAX_STRING_CHARS = 2048;
  const FAULT_RECORD_MAX_CONSOLE_LINE_CHARS = 8192;
  const FAULT_RECORD_MAX_DEPTH = 8;
  const FAULT_RECORD_MAX_KEYS = 128;
  const FAULT_RECORD_MAX_ARRAY_ITEMS = 256;
  const HOST_PATH_REDACTION_TOKEN = '<host-path>';
  const TRUNCATION_SUFFIX = '...[truncated]';

  // Host path patterns redacted from fault records and console diagnostics.
  // Preserves guest virtual paths (/data/..., /userdata/..., /pg6_dump/...),
  // http(s) URLs, hex addresses (0x...), and instruction/interface identifiers.
  const FILE_URL_RE = /\bfile:\/\/[^\s"'`<>)\]}]+/gi;
  const FILE_URL_TEST_RE = /\bfile:\/\//i;
  const WIN_DEVICE_PATH_RE = /(?:\\{2,}|\/\/)[?.](?:\\+|\/+)[^\s"'`<>|)\]},;]+/g;
  const WIN_DRIVE_PATH_RE = /(?<![A-Za-z0-9_])([A-Za-z]:(?:\\{1,2}|\/(?!\/))[^\s"'`<>|*?)\]},;]+)/g;
  const WIN_UNC_PATH_RE = /(?<![A-Za-z0-9_:\\])\\{2,}[^\s\\"'`<>|*?)\]},;]+\\+[^\s"'`<>|*?)\]},;]+/g;
  const POSIX_HOST_ROOTS =
    'Users|users|home|Home|root|tmp|var|etc|opt|usr|mnt|media|Volumes|volumes|private|srv|proc|sys|dev|run|Library|library|Applications|applications|cygdrive|wsl\\.localhost|wsl\\$';
  const POSIX_HOST_PATH_RE = new RegExp(
    `(?<![A-Za-z0-9_:.\\/])\\/(?:${POSIX_HOST_ROOTS})(?:\\/[^\\s"'\`<>\\)\\]},;]+)?`,
    'g',
  );
  const TILDE_HOME_PATH_RE = /(?<![A-Za-z0-9_./])~[A-Za-z0-9._-]*\/[^\s"'`<>)\]},;]+/g;
  const CONTROL_CHARS_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g;
  const EMPTY_OBJ = Object.freeze({});
  const EMPTY_MISSING_SHADERS = Object.freeze([]);
  const ZERO_PAD_16 = '0000000000000000';
  const GPU_ADAPTER_TELEMETRY_KEYS = Object.freeze([
    'vendor',
    'architecture',
    'device',
    'description',
    'label',
  ]);
  const TELEMETRY_NOT_FOUND = Object.freeze({ found: false, value: undefined });
  const TELEMETRY_FOUND_TRUE = Object.freeze({ found: true, value: true });
  const TELEMETRY_FOUND_FALSE = Object.freeze({ found: true, value: false });
  const TELEMETRY_FOUND_NULL = Object.freeze({ found: true, value: null });
  const SWAPCHAIN_PROBE_COUNT_KEYS = Object.freeze(['swapchainProbeCount', 'swapchain_probe_count']);
  const SWAPCHAIN_PROBE_IN_FLIGHT_KEYS = Object.freeze([
    'swapchainProbeInFlight',
    'swapchain_probe_in_flight',
  ]);
  const SWAPCHAIN_PROBE_SUPPORTED_KEYS = Object.freeze([
    'swapchainProbeSupported',
    'swapchain_probe_supported',
  ]);
  const SWAPCHAIN_PROBE_ERROR_COUNT_KEYS = Object.freeze([
    'swapchainProbeErrorCount',
    'swapchain_probe_error_count',
  ]);
  const SWAPCHAIN_PROBE_TIMEOUT_COUNT_KEYS = Object.freeze([
    'swapchainProbeTimeoutCount',
    'swapchain_probe_timeout_count',
  ]);

  const RENDER_STATE_STATS_CORE_KEYS = Object.freeze([
    'computeDispatchCount',
    'computePipelineCount',
    'autoLayoutFallbacks',
    'bindGroupKindMismatches',
  ]);
  const RENDER_STATE_STATS_OPTIONAL_KEYS = Object.freeze([
    'skippedComputeDispatchCount',
    'clampedComputeDispatchCount',
    'rootSigGroup0Layouts',
    'dynamicOffsetRemaps',
    'dynamicOffsetClamps',
    'remappedBindGroupEvictions',
  ]);
  const MAX_NON_INTEGER_SLOTS = 16384;
  const ZERO_HASH_HEX = '0x0000000000000000';
  const NON_INTEGER_SLOT_WGPK_PREFIX_RE = /^wgpk:(?:(?:vertex|fragment|compute):)?/i;
  const NON_INTEGER_SLOT_FORMAT_RE = /^[a-z0-9][a-z0-9_-]{0,47}$/;
  const NON_INTEGER_SLOT_STAGE_MAP = Object.freeze({
    vertex: 'vertex',
    vs: 'vertex',
    fragment: 'fragment',
    fs: 'fragment',
    ps: 'fragment',
    compute: 'compute',
    cs: 'compute',
  });
  const GPU_TELEMETRY_MESSAGE_TYPES = new Set([
    'gpu-stats',
    'gpu-telemetry',
    'missing-shaders',
    'frame-presented',
  ]);
  const GPU_MEMORY_CANONICAL_KEYS = Object.freeze([
    'liveBufferBytes',
    'liveTextureBytes',
    'peakBufferBytes',
    'peakTextureBytes',
    'stagingPoolBytes',
    'totalLiveGpuBytes',
    'pendingDeferredDestroys',
    'pendingDeferredDestroyBytes',
    'deferredHighWaterFlushes',
    'vramBytes',
  ]);
  const GPU_SHADER_STAGE_NAMES = Object.freeze({
    1: 'vertex',
    2: 'fragment',
    3: 'compute',
  });
  const GPU_SHADER_STAGE_ALIASES = Object.freeze({
    vertex: 'vertex',
    vs: 'vertex',
    vert: 'vertex',
    1: 'vertex',
    fragment: 'fragment',
    fs: 'fragment',
    frag: 'fragment',
    pixel: 'fragment',
    ps: 'fragment',
    2: 'fragment',
    compute: 'compute',
    cs: 'compute',
    comp: 'compute',
    3: 'compute',
  });
  const U64_MAX = 0xffffffffffffffffn;
  const RUNTIME_DIAGNOSTICS_MAX_BYTES = 512 * 1024;
  const utf8Decoder =
    typeof TextDecoder === 'function' ? new TextDecoder('utf-8', { fatal: false }) : null;

  function boundStringLength(str, maxChars) {
    if (typeof str !== 'string') {
      return '';
    }
    const cap =
      typeof maxChars === 'number' && Number.isFinite(maxChars) && maxChars > 0
        ? Math.floor(maxChars)
        : FAULT_RECORD_MAX_STRING_CHARS;
    if (str.length <= cap) {
      return str;
    }
    if (cap <= TRUNCATION_SUFFIX.length) {
      return str.slice(0, cap);
    }
    return `${str.slice(0, cap - TRUNCATION_SUFFIX.length)}${TRUNCATION_SUFFIX}`;
  }

  /**
   * Redact local host filesystem paths (`C:\Users\...`, `\\server\share\...`,
   * `/Users/...`, `/home/...`, `~/...`, `file://...`) and strip NUL/control
   * characters while bounding output length. Preserves guest virtual paths
   * (`/data/...`, `/userdata/...`, `/pg6_dump/...`), hex VAs, and JSON syntax.
   */
  function sanitizeFaultText(text, maxChars = FAULT_RECORD_MAX_STRING_CHARS) {
    if (text === null || text === undefined) {
      return '';
    }
    let out = typeof text === 'string' ? text : String(text);
    const len = out.length;
    if (len === 0) {
      return '';
    }
    // Single-pass char-code pre-scan skips all 6 redaction RegExps on clean strings.
    let hasCtrl = false;
    let hasColon = false;
    let hasSlash = false;
    let hasBackslash = false;
    let hasTilde = false;
    for (let i = 0; i < len; i += 1) {
      const c = out.charCodeAt(i);
      if (c < 32) {
        if (c !== 9 && c !== 10 && c !== 13) {
          hasCtrl = true;
        }
      } else if (c === 47) {
        hasSlash = true;
      } else if (c === 58) {
        hasColon = true;
      } else if (c === 92) {
        hasBackslash = true;
      } else if (c === 126) {
        hasTilde = true;
      } else if (c === 127) {
        hasCtrl = true;
      }
    }
    if (!hasCtrl && !hasSlash && !hasBackslash) {
      return boundStringLength(out, maxChars);
    }
    // Strip NUL and non-whitespace control characters first.
    if (hasCtrl) {
      CONTROL_CHARS_RE.lastIndex = 0;
      out = out.replace(CONTROL_CHARS_RE, '');
    }
    // Redact file:// URLs, Windows device/UNC/drive paths, POSIX host roots, and ~ home paths.
    if (hasColon && hasSlash && out.indexOf('://') !== -1 && FILE_URL_TEST_RE.test(out)) {
      FILE_URL_RE.lastIndex = 0;
      out = out.replace(FILE_URL_RE, HOST_PATH_REDACTION_TOKEN);
    }
    if (hasBackslash) {
      WIN_DEVICE_PATH_RE.lastIndex = 0;
      out = out.replace(WIN_DEVICE_PATH_RE, HOST_PATH_REDACTION_TOKEN);
      WIN_UNC_PATH_RE.lastIndex = 0;
      out = out.replace(WIN_UNC_PATH_RE, HOST_PATH_REDACTION_TOKEN);
    } else if (hasSlash && out.indexOf('//') !== -1) {
      WIN_DEVICE_PATH_RE.lastIndex = 0;
      out = out.replace(WIN_DEVICE_PATH_RE, HOST_PATH_REDACTION_TOKEN);
    }
    if (hasColon && (hasBackslash || hasSlash)) {
      WIN_DRIVE_PATH_RE.lastIndex = 0;
      out = out.replace(WIN_DRIVE_PATH_RE, HOST_PATH_REDACTION_TOKEN);
    }
    if (hasSlash) {
      POSIX_HOST_PATH_RE.lastIndex = 0;
      out = out.replace(POSIX_HOST_PATH_RE, HOST_PATH_REDACTION_TOKEN);
      if (hasTilde) {
        TILDE_HOME_PATH_RE.lastIndex = 0;
        out = out.replace(TILDE_HOME_PATH_RE, HOST_PATH_REDACTION_TOKEN);
      }
    }
    return boundStringLength(out, maxChars);
  }

  function isFaultRecordLine(line) {
    if (typeof line !== 'string' || line.length < 14 || line.indexOf('[') === -1) {
      return false;
    }
    if (line.indexOf(FAULT_RECORD_PREFIX) !== -1) {
      return true;
    }
    if (line.indexOf('-r') === -1 && line.indexOf('-R') === -1) {
      return false;
    }
    return FAULT_RECORD_LINE_RE.test(line);
  }

  function normalizeFaultRecordHex(value) {
    try {
      if (typeof value === 'bigint') {
        return value >= 0n ? `0x${value.toString(16)}` : null;
      }
      if (typeof value === 'number') {
        return Number.isSafeInteger(value) && value >= 0 ? `0x${value.toString(16)}` : null;
      }
      if (typeof value === 'string') {
        const m = /^\s*0x([0-9a-f]{1,16})\s*$/i.exec(value);
        return m ? `0x${BigInt(`0x${m[1]}`).toString(16)}` : null;
      }
    } catch {
      return null;
    }
    return null;
  }

  function parseFaultRecordKvValue(key, rawValue) {
    if (rawValue === 'null') {
      return null;
    }
    if (rawValue === 'true') {
      return true;
    }
    if (rawValue === 'false') {
      return false;
    }
    if (
      (rawValue.startsWith('{') && rawValue.endsWith('}')) ||
      (rawValue.startsWith('[') && rawValue.endsWith(']'))
    ) {
      try {
        return JSON.parse(rawValue);
      } catch {
        return rawValue;
      }
    }
    if (FAULT_RECORD_NUMERIC_KEYS.has(key) && /^-?\d+$/.test(rawValue)) {
      const parsedInt = Number.parseInt(rawValue, 10);
      if (Number.isSafeInteger(parsedInt)) {
        return parsedInt;
      }
    }
    return rawValue;
  }

  function isKvWhitespaceCode(c) {
    return c === 32 || c === 9 || c === 10 || c === 13 || c === 11 || c === 12 || c === 160;
  }

  function isKvKeyCharCode(c) {
    return (
      (c >= 97 && c <= 122) ||
      (c >= 65 && c <= 90) ||
      (c >= 48 && c <= 57) ||
      c === 95 ||
      c === 46 ||
      c === 45
    );
  }

  function parseFaultRecordKv(rawPayload) {
    if (typeof rawPayload !== 'string' || rawPayload.length === 0) {
      return null;
    }
    const payload =
      rawPayload.length > FAULT_RECORD_MAX_LINE_CHARS
        ? rawPayload.slice(0, FAULT_RECORD_MAX_LINE_CHARS)
        : rawPayload;
    const out = {};
    let matchedAny = false;
    let keyCount = 0;
    let i = 0;
    const len = payload.length;

    while (i < len && keyCount < FAULT_RECORD_MAX_KEYS) {
      while (i < len && isKvWhitespaceCode(payload.charCodeAt(i))) {
        i += 1;
      }
      if (i >= len) {
        break;
      }
      const keyStart = i;
      while (i < len && isKvKeyCharCode(payload.charCodeAt(i))) {
        i += 1;
      }
      const key = payload.slice(keyStart, i);
      if (!key || i >= len || payload.charCodeAt(i) !== 61 /* '=' */) {
        while (i < len && !isKvWhitespaceCode(payload.charCodeAt(i))) {
          i += 1;
        }
        continue;
      }
      const allowedKey = !FAULT_RECORD_FORBIDDEN_KEYS.has(key);
      i += 1;
      if (i >= len) {
        if (allowedKey) {
          out[key] = '';
          matchedAny = true;
          keyCount += 1;
        }
        break;
      }

      const ch = payload[i];
      if (ch === '"' || ch === "'") {
        const quote = ch;
        const quotedStart = i;
        i += 1;
        let buf = '';
        while (i < len && payload[i] !== quote) {
          if (payload[i] === '\\' && i + 1 < len) {
            i += 1;
          }
          buf += payload[i];
          i += 1;
        }
        const hasClosingQuote = i < len && payload[i] === quote;
        if (hasClosingQuote) {
          i += 1;
        }
        let decoded = buf;
        if (quote === '"' && hasClosingQuote) {
          try {
            decoded = JSON.parse(payload.slice(quotedStart, i));
          } catch {
            decoded = buf;
          }
        }
        if (allowedKey) {
          out[key] = decoded;
          matchedAny = true;
          keyCount += 1;
        }
        continue;
      }

      if (ch === '{' || ch === '[') {
        const openCh = ch;
        const closeCh = ch === '{' ? '}' : ']';
        let depth = 0;
        let inStr = false;
        let escaped = false;
        const valStart = i;
        while (i < len) {
          const c = payload[i];
          if (inStr) {
            if (escaped) {
              escaped = false;
            } else if (c === '\\') {
              escaped = true;
            } else if (c === '"') {
              inStr = false;
            }
          } else if (c === '"') {
            inStr = true;
          } else if (c === openCh) {
            depth += 1;
          } else if (c === closeCh) {
            depth -= 1;
            if (depth === 0) {
              i += 1;
              break;
            }
          }
          i += 1;
        }
        if (allowedKey) {
          out[key] = parseFaultRecordKvValue(key, payload.slice(valStart, i));
          matchedAny = true;
          keyCount += 1;
        }
        continue;
      }

      const valStart = i;
      while (i < len && !isKvWhitespaceCode(payload.charCodeAt(i))) {
        i += 1;
      }
      if (allowedKey) {
        out[key] = parseFaultRecordKvValue(key, payload.slice(valStart, i));
        matchedAny = true;
        keyCount += 1;
      }
    }

    return matchedAny ? out : null;
  }

  function sanitizeFaultValue(value, depth = 0, seen = null) {
    if (value === null || value === undefined) {
      return value === undefined ? undefined : null;
    }
    const t = typeof value;
    if (t === 'boolean') {
      return value;
    }
    if (t === 'number') {
      return Number.isFinite(value) ? value : null;
    }
    if (t === 'bigint') {
      return value >= 0n ? `0x${value.toString(16)}` : value.toString(10);
    }
    if (t === 'string') {
      return sanitizeFaultText(value, FAULT_RECORD_MAX_STRING_CHARS);
    }
    if (t !== 'object') {
      return undefined;
    }
    if (depth >= FAULT_RECORD_MAX_DEPTH) {
      return '[max-depth]';
    }
    const activeSeen = seen || new Set();
    if (activeSeen.has(value)) {
      return '[circular]';
    }
    activeSeen.add(value);
    try {
      if (Array.isArray(value)) {
        const count = Math.min(value.length, FAULT_RECORD_MAX_ARRAY_ITEMS);
        const outArr = new Array(count);
        for (let i = 0; i < count; i += 1) {
          const item = sanitizeFaultValue(value[i], depth + 1, activeSeen);
          outArr[i] = item === undefined ? null : item;
        }
        return outArr;
      }
      const outObj = {};
      const keys = Object.keys(value);
      let written = 0;
      for (let i = 0; i < keys.length && written < FAULT_RECORD_MAX_KEYS; i += 1) {
        const key = keys[i];
        if (FAULT_RECORD_FORBIDDEN_KEYS.has(key)) {
          continue;
        }
        const safeVal = sanitizeFaultValue(value[key], depth + 1, activeSeen);
        if (safeVal !== undefined) {
          outObj[key] = safeVal;
          written += 1;
        }
      }
      return outObj;
    } finally {
      activeSeen.delete(value);
    }
  }

  function cloneFaultRecord(record) {
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
      return null;
    }
    try {
      const sanitized = sanitizeFaultValue(record, 0, new Set());
      return sanitized && typeof sanitized === 'object' && !Array.isArray(sanitized)
        ? sanitized
        : null;
    } catch {
      return null;
    }
  }

  function normalizeFaultRecordPayload(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return null;
    }
    const kind =
      typeof raw.kind === 'string'
        ? sanitizeFaultText(raw.kind.trim(), FAULT_RECORD_MAX_STRING_CHARS).trim()
        : '';
    if (!kind) {
      return null;
    }
    const cloned = cloneFaultRecord(raw);
    if (!cloned) {
      return null;
    }
    cloned.kind = kind;
    const normVa = normalizeFaultRecordHex(raw.va);
    if (normVa !== null) {
      cloned.va = normVa;
    }
    const normRip = normalizeFaultRecordHex(raw.rip);
    if (normRip !== null) {
      cloned.rip = normRip;
    }
    const normTarget = normalizeFaultRecordHex(raw.target);
    if (normTarget !== null) {
      cloned.target = normTarget;
    } else if (cloned.target === undefined && typeof cloned.va === 'string' && cloned.va.length > 0) {
      cloned.target = cloned.va;
    }
    return cloned;
  }

  function parseFaultRecordLine(line) {
    if (typeof line !== 'string' || line.length === 0) {
      return null;
    }
    const boundedLine =
      line.length > FAULT_RECORD_MAX_LINE_CHARS
        ? line.slice(0, FAULT_RECORD_MAX_LINE_CHARS)
        : line;
    const match = FAULT_RECORD_LINE_RE.exec(boundedLine);
    if (!match) {
      return null;
    }
    const payload = match[1].trim();
    if (!payload) {
      return null;
    }
    let parsed = null;
    if (payload.startsWith('{')) {
      try {
        parsed = JSON.parse(payload);
      } catch {
        return null;
      }
    } else {
      parsed = parseFaultRecordKv(payload);
    }
    return normalizeFaultRecordPayload(parsed);
  }

  function formatFaultRecordConsoleLine(rawLine, faultRecord) {
    if (typeof rawLine === 'string' && isFaultRecordLine(rawLine)) {
      return sanitizeFaultText(rawLine, FAULT_RECORD_MAX_CONSOLE_LINE_CHARS);
    }
    if (faultRecord && typeof faultRecord === 'object' && !Array.isArray(faultRecord)) {
      try {
        const sanitized = cloneFaultRecord(faultRecord);
        const serialized = JSON.stringify(sanitized || { kind: 'unknown' });
        return boundStringLength(
          `[wasm] ${FAULT_RECORD_PREFIX} ${serialized}`,
          FAULT_RECORD_MAX_CONSOLE_LINE_CHARS,
        );
      } catch {
        return `[wasm] ${FAULT_RECORD_PREFIX} {"kind":"unknown"}`;
      }
    }
    return `[wasm] ${FAULT_RECORD_PREFIX}`;
  }

  function emitFaultRecordConsoleError(line, consoleObj) {
    const targetConsole =
      consoleObj && typeof consoleObj.error === 'function'
        ? consoleObj
        : typeof console !== 'undefined' && console && typeof console.error === 'function'
          ? console
          : null;
    if (!targetConsole) {
      return false;
    }
    try {
      const safeLine =
        typeof line === 'string'
          ? sanitizeFaultText(line, FAULT_RECORD_MAX_CONSOLE_LINE_CHARS)
          : formatFaultRecordConsoleLine(null, line);
      targetConsole.error(safeLine);
      return true;
    } catch {
      return false;
    }
  }

  function toNonNegativeInt(value, fallback = 0) {
    if (value === undefined || value === null || value === '') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return fallback;
    }
    return Math.floor(n);
  }

  function toNonNegativeFinite(value) {
    if (value === undefined || value === null || value === '') {
      return null;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return null;
    }
    return n;
  }

  function clampPct(value) {
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n <= 0) return 0;
    if (n >= 100) return 100;
    return n;
  }

  function normalizeShaderHashHex(raw) {
    if (typeof raw === 'string') {
      const rawLen = raw.length;
      // Zero-alloc fast path for already-canonical `0x` + 16 lowercase hex digits.
      if (rawLen === 18 && raw.charCodeAt(0) === 48 && raw.charCodeAt(1) === 120) {
        let canonical = true;
        for (let i = 2; i < 18; i += 1) {
          const c = raw.charCodeAt(i);
          if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) {
            canonical = false;
            break;
          }
        }
        if (canonical) {
          return raw;
        }
      }
      const trimmed = raw.trim();
      const tLen = trimmed.length;
      let start = 0;
      if (
        tLen >= 2 &&
        trimmed.charCodeAt(0) === 48 &&
        (trimmed.charCodeAt(1) === 120 || trimmed.charCodeAt(1) === 88)
      ) {
        start = 2;
      }
      const hexLen = tLen - start;
      if (hexLen < 1 || hexLen > 16) {
        return null;
      }
      let hasUpper = false;
      for (let i = start; i < tLen; i += 1) {
        const c = trimmed.charCodeAt(i);
        if ((c >= 48 && c <= 57) || (c >= 97 && c <= 102)) {
          continue;
        }
        if (c >= 65 && c <= 70) {
          hasUpper = true;
          continue;
        }
        return null;
      }
      let hex = start === 0 ? trimmed : trimmed.slice(start);
      if (hasUpper) {
        hex = hex.toLowerCase();
      }
      return hexLen === 16 ? `0x${hex}` : `0x${ZERO_PAD_16.slice(hexLen)}${hex}`;
    }
    if (typeof raw === 'number') {
      if (!Number.isSafeInteger(raw) || raw < 0) return null;
      const hex = raw.toString(16);
      return hex.length === 16 ? `0x${hex}` : `0x${ZERO_PAD_16.slice(hex.length)}${hex}`;
    }
    if (typeof raw === 'bigint') {
      if (raw < 0n || raw > U64_MAX) return null;
      const hex = raw.toString(16);
      return hex.length === 16 ? `0x${hex}` : `0x${ZERO_PAD_16.slice(hex.length)}${hex}`;
    }
    return null;
  }

  function normalizeShaderStageName(stage) {
    if (typeof stage === 'number') {
      return GPU_SHADER_STAGE_NAMES[stage] || 'unknown';
    }
    if (typeof stage === 'string') {
      if (Object.prototype.hasOwnProperty.call(GPU_SHADER_STAGE_ALIASES, stage)) {
        return GPU_SHADER_STAGE_ALIASES[stage];
      }
      const key = stage.trim().toLowerCase();
      if (Object.prototype.hasOwnProperty.call(GPU_SHADER_STAGE_ALIASES, key)) {
        return GPU_SHADER_STAGE_ALIASES[key];
      }
    }
    return 'unknown';
  }

  function sanitizeMissingShaderEntry(entry) {
    if (!entry || typeof entry !== 'object') {
      return null;
    }
    const rawHash =
      entry.hash !== undefined
        ? entry.hash
        : entry.shaderHash !== undefined
          ? entry.shaderHash
          : entry.hashHex;
    const hash = normalizeShaderHashHex(rawHash);
    if (hash === null) {
      return null;
    }
    const stage = normalizeShaderStageName(entry.stage);
    const rawHits =
      entry.hits !== undefined
        ? entry.hits
        : entry.hitCount !== undefined
          ? entry.hitCount
          : entry.drawCount !== undefined
            ? entry.drawCount
            : entry.count;
    const hits = rawHits === undefined || rawHits === null ? 1 : toNonNegativeInt(rawHits, 0);
    const sanitized = { hash, stage, hits };
    const firstSeenMs = toNonNegativeFinite(entry.firstSeenMs);
    const lastSeenMs = toNonNegativeFinite(entry.lastSeenMs);
    if (firstSeenMs !== null) {
      sanitized.firstSeenMs = firstSeenMs;
    }
    if (lastSeenMs !== null) {
      sanitized.lastSeenMs = lastSeenMs;
    }
    return sanitized;
  }

  function sanitizeMissingShadersList(rawList) {
    if (!rawList || typeof rawList === 'string') {
      return EMPTY_MISSING_SHADERS;
    }
    if (Array.isArray(rawList)) {
      const len = rawList.length;
      if (len === 0) {
        return EMPTY_MISSING_SHADERS;
      }
      let out = null;
      for (let i = 0; i < len; i += 1) {
        const sanitized = sanitizeMissingShaderEntry(rawList[i]);
        if (sanitized !== null) {
          if (out === null) {
            out = [];
          }
          out.push(sanitized);
        }
      }
      return out === null ? EMPTY_MISSING_SHADERS : out;
    }
    if (typeof rawList[Symbol.iterator] === 'function') {
      let out = null;
      try {
        for (const entry of rawList) {
          const sanitized = sanitizeMissingShaderEntry(entry);
          if (sanitized !== null) {
            if (out === null) {
              out = [];
            }
            out.push(sanitized);
          }
        }
      } catch {
        return EMPTY_MISSING_SHADERS;
      }
      return out === null ? EMPTY_MISSING_SHADERS : out;
    }
    return EMPTY_MISSING_SHADERS;
  }

  function sanitizeFallbackStats(raw) {
    if (!raw || typeof raw !== 'object') {
      return null;
    }
    const packHits = toNonNegativeInt(raw.packHits, 0);
    const fallbackHits = toNonNegativeInt(raw.fallbackHits, 0);
    const builtinHits = toNonNegativeInt(raw.builtinHits, 0);
    const sumHits = packHits + fallbackHits + builtinHits;
    const totalLookups =
      raw.totalLookups !== undefined && raw.totalLookups !== null
        ? toNonNegativeInt(raw.totalLookups, sumHits)
        : sumHits;
    const overflowMissingCount = toNonNegativeInt(raw.overflowMissingCount, 0);
    let hitRatePct;
    if (
      raw.hitRatePct !== undefined &&
      raw.hitRatePct !== null &&
      Number.isFinite(Number(raw.hitRatePct))
    ) {
      hitRatePct = Math.round(clampPct(Number(raw.hitRatePct)) * 100) / 100;
    } else {
      hitRatePct = totalLookups > 0 ? Math.round((packHits / totalLookups) * 10000) / 100 : 0;
    }
    return {
      totalLookups,
      packHits,
      fallbackHits,
      builtinHits,
      hitRatePct,
      overflowMissingCount,
    };
  }

  function sanitizeSampleTypeHintsConflictSummary(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    return {
      nonIntegerCount: toNonNegativeInt(raw.nonIntegerCount, 0),
      demotedCount: toNonNegativeInt(raw.demotedCount, 0),
      blockedCount: toNonNegativeInt(raw.blockedCount, 0),
      maxNonIntegerSlots: toNonNegativeInt(raw.maxNonIntegerSlots, 0),
      truncated: Boolean(raw.truncated),
    };
  }

  function sanitizeNonIntegerSlots(rawSlots) {
    if (!Array.isArray(rawSlots) || rawSlots.length === 0) return null;
    const out = [];
    for (let i = 0; i < rawSlots.length && out.length < MAX_NON_INTEGER_SLOTS; i += 1) {
      const entry = rawSlots[i];
      if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
      const rawHash =
        typeof entry.hash === 'string'
          ? entry.hash.trim().replace(NON_INTEGER_SLOT_WGPK_PREFIX_RE, '')
          : entry.hash;
      const hash = normalizeShaderHashHex(rawHash);
      if (hash === null || hash === ZERO_HASH_HEX) continue;
      let stage = '';
      if (entry.stage === 0) {
        stage = 'vertex';
      } else if (entry.stage === 1) {
        stage = 'fragment';
      } else if (entry.stage === 2) {
        stage = 'compute';
      } else if (entry.stage !== undefined && entry.stage !== null && entry.stage !== '') {
        if (typeof entry.stage !== 'string') continue;
        const normStage = entry.stage.trim().toLowerCase();
        if (normStage.length > 0) {
          if (!Object.prototype.hasOwnProperty.call(NON_INTEGER_SLOT_STAGE_MAP, normStage)) {
            continue;
          }
          stage = NON_INTEGER_SLOT_STAGE_MAP[normStage];
        }
      }
      const group = entry.group;
      const binding = entry.binding;
      if (
        typeof group !== 'number' ||
        !Number.isInteger(group) ||
        group < 0 ||
        group > 0xffffffff ||
        typeof binding !== 'number' ||
        !Number.isInteger(binding) ||
        binding < 0 ||
        binding > 0xffffffff
      ) {
        continue;
      }
      let format = '';
      if (typeof entry.format === 'string') {
        const normFmt = entry.format.trim().toLowerCase();
        if (normFmt.length > 0 && normFmt !== 'undefined' && NON_INTEGER_SLOT_FORMAT_RE.test(normFmt)) {
          format = normFmt;
        }
      }
      out.push({ hash, stage, group, binding, format });
    }
    return out.length > 0 ? out : null;
  }

  // Returns a sanitized copy of a renderStateStats object, or null when absent/invalid.
  function sanitizeRenderStateStats(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return null;
    }
    const out = {
      computeDispatchCount: toNonNegativeInt(raw.computeDispatchCount, 0),
      computePipelineCount: toNonNegativeInt(raw.computePipelineCount, 0),
      autoLayoutFallbacks: toNonNegativeInt(raw.autoLayoutFallbacks, 0),
      bindGroupKindMismatches: toNonNegativeInt(raw.bindGroupKindMismatches, 0),
    };
    for (let i = 0; i < RENDER_STATE_STATS_OPTIONAL_KEYS.length; i += 1) {
      const key = RENDER_STATE_STATS_OPTIONAL_KEYS[i];
      if (raw[key] !== undefined && raw[key] !== null) {
        out[key] = toNonNegativeInt(raw[key], 0);
      }
    }
    const conflictSummary = sanitizeSampleTypeHintsConflictSummary(raw.sampleTypeHintsConflictSummary);
    if (conflictSummary !== null) {
      out.sampleTypeHintsConflictSummary = conflictSummary;
    }
    const nonIntegerSlots = sanitizeNonIntegerSlots(raw.nonIntegerSlots);
    if (nonIntegerSlots !== null) {
      out.nonIntegerSlots = nonIntegerSlots;
    }
    return out;
  }

  function copyGpuMemoryNumericFields(out, src, allowAllOwnKeys) {
    if (!src || typeof src !== 'object' || Array.isArray(src)) {
      return 0;
    }
    let written = 0;
    if (allowAllOwnKeys) {
      for (const key in src) {
        if (!Object.prototype.hasOwnProperty.call(src, key) || out[key] !== undefined) {
          continue;
        }
        const val = src[key];
        if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
          out[key] = val;
          written += 1;
        }
      }
    } else {
      for (let i = 0; i < GPU_MEMORY_CANONICAL_KEYS.length; i += 1) {
        const key = GPU_MEMORY_CANONICAL_KEYS[i];
        if (out[key] !== undefined) {
          continue;
        }
        const val = src[key];
        if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
          out[key] = val;
          written += 1;
        }
      }
    }
    return written;
  }

  function hasFlatGpuMemoryFields(src) {
    if (!src || typeof src !== 'object') {
      return false;
    }
    return (
      typeof src.liveBufferBytes === 'number' ||
      typeof src.liveTextureBytes === 'number' ||
      typeof src.peakBufferBytes === 'number' ||
      typeof src.peakTextureBytes === 'number' ||
      typeof src.stagingPoolBytes === 'number' ||
      typeof src.totalLiveGpuBytes === 'number'
    );
  }

  function finalizeGpuMemoryStats(out, written) {
    if (written === 0) {
      return null;
    }
    if (
      out.totalLiveGpuBytes === undefined &&
      (out.liveBufferBytes !== undefined ||
        out.liveTextureBytes !== undefined ||
        out.stagingPoolBytes !== undefined)
    ) {
      out.totalLiveGpuBytes =
        (out.liveBufferBytes || 0) + (out.liveTextureBytes || 0) + (out.stagingPoolBytes || 0);
    }
    return out;
  }

  function sanitizeGpuMemoryStats(rawObj, fallbackSources = null) {
    const out = {};
    let written = 0;
    if (rawObj && typeof rawObj === 'object' && !Array.isArray(rawObj)) {
      written += copyGpuMemoryNumericFields(out, rawObj, true);
    }
    if (Array.isArray(fallbackSources)) {
      for (let i = 0; i < fallbackSources.length; i += 1) {
        const src = fallbackSources[i];
        if (!src || typeof src !== 'object' || Array.isArray(src)) {
          continue;
        }
        if (src.gpuMemory && typeof src.gpuMemory === 'object' && !Array.isArray(src.gpuMemory)) {
          written += copyGpuMemoryNumericFields(out, src.gpuMemory, true);
        }
        written += copyGpuMemoryNumericFields(out, src, false);
      }
    }
    return finalizeGpuMemoryStats(out, written);
  }

  function sanitizeGpuMemoryFromFrameSources(rawGpuMemory, src0, src1, src2) {
    const out = {};
    let written = 0;
    if (rawGpuMemory && typeof rawGpuMemory === 'object' && !Array.isArray(rawGpuMemory)) {
      written += copyGpuMemoryNumericFields(out, rawGpuMemory, true);
    }
    if (src0 && !Array.isArray(src0)) {
      if (src0.gpuMemory && typeof src0.gpuMemory === 'object' && !Array.isArray(src0.gpuMemory)) {
        written += copyGpuMemoryNumericFields(out, src0.gpuMemory, true);
      }
      written += copyGpuMemoryNumericFields(out, src0, false);
    }
    if (src1 && !Array.isArray(src1)) {
      if (src1.gpuMemory && typeof src1.gpuMemory === 'object' && !Array.isArray(src1.gpuMemory)) {
        written += copyGpuMemoryNumericFields(out, src1.gpuMemory, true);
      }
      written += copyGpuMemoryNumericFields(out, src1, false);
    }
    if (src2 && !Array.isArray(src2)) {
      if (src2.gpuMemory && typeof src2.gpuMemory === 'object' && !Array.isArray(src2.gpuMemory)) {
        written += copyGpuMemoryNumericFields(out, src2.gpuMemory, true);
      }
      written += copyGpuMemoryNumericFields(out, src2, false);
    }
    return finalizeGpuMemoryStats(out, written);
  }

  function sanitizeFrameStats(eventData) {
    if (!eventData || typeof eventData !== 'object') {
      return null;
    }
    const rawFrameStats =
      eventData.frameStats && typeof eventData.frameStats === 'object' ? eventData.frameStats : null;
    const rawStats =
      eventData.stats && typeof eventData.stats === 'object' ? eventData.stats : null;
    const rawGpuMemory =
      (rawFrameStats && rawFrameStats.gpuMemory && typeof rawFrameStats.gpuMemory === 'object'
        ? rawFrameStats.gpuMemory
        : null) ||
      (rawStats && rawStats.gpuMemory && typeof rawStats.gpuMemory === 'object'
        ? rawStats.gpuMemory
        : null) ||
      (eventData.gpuMemory && typeof eventData.gpuMemory === 'object' ? eventData.gpuMemory : null);

    const hasFrameField =
      Boolean(rawFrameStats) ||
      Boolean(rawStats) ||
      Boolean(rawGpuMemory) ||
      typeof eventData.framesPresented === 'number' ||
      typeof eventData.droppedFrames === 'number' ||
      typeof eventData.frame === 'number' ||
      typeof eventData.frameCount === 'number' ||
      eventData.type === 'frame-presented' ||
      eventData.type === 'gpu-stats';

    if (!hasFrameField) {
      return null;
    }

    const rawPresented =
      rawFrameStats && rawFrameStats.framesPresented !== undefined
        ? rawFrameStats.framesPresented
        : rawFrameStats && rawFrameStats.frameCount !== undefined
          ? rawFrameStats.frameCount
          : eventData.framesPresented !== undefined
            ? eventData.framesPresented
            : rawStats && rawStats.framesPresented !== undefined
              ? rawStats.framesPresented
              : rawStats && rawStats.frameCount !== undefined
                ? rawStats.frameCount
                : eventData.frameCount !== undefined
                  ? eventData.frameCount
                  : eventData.frame;

    const rawDropped =
      rawFrameStats && rawFrameStats.droppedFrames !== undefined
        ? rawFrameStats.droppedFrames
        : eventData.droppedFrames !== undefined
          ? eventData.droppedFrames
          : rawStats && rawStats.droppedFrames !== undefined
            ? rawStats.droppedFrames
            : 0;

    const frameStats = {
      framesPresented: toNonNegativeInt(rawPresented, 0),
      droppedFrames: toNonNegativeInt(rawDropped, 0),
    };

    const drawCallsSrc =
      rawFrameStats && rawFrameStats.drawCalls !== undefined
        ? rawFrameStats.drawCalls
        : rawStats && rawStats.drawCalls !== undefined
          ? rawStats.drawCalls
          : eventData.drawCalls;
    if (drawCallsSrc !== undefined && drawCallsSrc !== null) {
      frameStats.drawCalls = toNonNegativeInt(drawCallsSrc, 0);
    }

    const realPackDrawCountSrc =
      rawFrameStats &&
      rawFrameStats.realPackDrawCount !== undefined &&
      rawFrameStats.realPackDrawCount !== null
        ? rawFrameStats.realPackDrawCount
        : rawStats &&
            rawStats.realPackDrawCount !== undefined &&
            rawStats.realPackDrawCount !== null
          ? rawStats.realPackDrawCount
          : eventData.realPackDrawCount;
    if (realPackDrawCountSrc !== undefined && realPackDrawCountSrc !== null) {
      frameStats.realPackDrawCount = toNonNegativeInt(realPackDrawCountSrc, 0);
    }

    const fallbackDrawCountSrc =
      rawFrameStats &&
      rawFrameStats.fallbackDrawCount !== undefined &&
      rawFrameStats.fallbackDrawCount !== null
        ? rawFrameStats.fallbackDrawCount
        : rawStats &&
            rawStats.fallbackDrawCount !== undefined &&
            rawStats.fallbackDrawCount !== null
          ? rawStats.fallbackDrawCount
          : eventData.fallbackDrawCount;
    if (fallbackDrawCountSrc !== undefined && fallbackDrawCountSrc !== null) {
      frameStats.fallbackDrawCount = toNonNegativeInt(fallbackDrawCountSrc, 0);
    }

    const computeSrc =
      rawFrameStats && rawFrameStats.computeDispatches !== undefined
        ? rawFrameStats.computeDispatches
        : rawStats && rawStats.computeDispatches !== undefined
          ? rawStats.computeDispatches
          : eventData.computeDispatches;
    if (computeSrc !== undefined && computeSrc !== null) {
      frameStats.computeDispatches = toNonNegativeInt(computeSrc, 0);
    }

    const packetCountSrc =
      rawFrameStats && rawFrameStats.packetCount !== undefined && rawFrameStats.packetCount !== null
        ? rawFrameStats.packetCount
        : rawStats && rawStats.packetCount !== undefined && rawStats.packetCount !== null
          ? rawStats.packetCount
          : eventData.packetCount !== undefined && eventData.packetCount !== null
            ? eventData.packetCount
            : undefined;
    const packetsProcessedSrc =
      rawFrameStats &&
      rawFrameStats.packetsProcessed !== undefined &&
      rawFrameStats.packetsProcessed !== null
        ? rawFrameStats.packetsProcessed
        : rawStats && rawStats.packetsProcessed !== undefined && rawStats.packetsProcessed !== null
          ? rawStats.packetsProcessed
          : eventData.packetsProcessed !== undefined && eventData.packetsProcessed !== null
            ? eventData.packetsProcessed
            : undefined;
    const packetSrc = packetCountSrc !== undefined ? packetCountSrc : packetsProcessedSrc;
    if (packetSrc !== undefined && packetSrc !== null) {
      frameStats.packetCount = toNonNegativeInt(packetSrc, 0);
    }
    if (packetsProcessedSrc !== undefined) {
      frameStats.packetsProcessed = toNonNegativeInt(packetsProcessedSrc, 0);
    }

    const vramSrc =
      rawFrameStats && rawFrameStats.vramBytes !== undefined
        ? rawFrameStats.vramBytes
        : rawStats && rawStats.vramBytes !== undefined
          ? rawStats.vramBytes
          : eventData.vramBytes;
    if (vramSrc !== undefined && vramSrc !== null) {
      frameStats.vramBytes = toNonNegativeInt(vramSrc, 0);
    }

    if (
      rawGpuMemory ||
      hasFlatGpuMemoryFields(rawFrameStats) ||
      hasFlatGpuMemoryFields(rawStats) ||
      hasFlatGpuMemoryFields(eventData)
    ) {
      const sanitizedGpuMem = sanitizeGpuMemoryFromFrameSources(
        rawGpuMemory,
        rawFrameStats,
        rawStats,
        eventData,
      );
      if (sanitizedGpuMem) {
        frameStats.gpuMemory = sanitizedGpuMem;
        if (frameStats.vramBytes === undefined && sanitizedGpuMem.totalLiveGpuBytes !== undefined) {
          frameStats.vramBytes = toNonNegativeInt(sanitizedGpuMem.totalLiveGpuBytes, 0);
        }
      }
    }

    return frameStats;
  }

  function isGpuTelemetryMessage(eventData) {
    if (!eventData || typeof eventData !== 'object' || Array.isArray(eventData)) {
      return false;
    }
    if (typeof eventData.type === 'string' && GPU_TELEMETRY_MESSAGE_TYPES.has(eventData.type)) {
      return true;
    }
    if (Array.isArray(eventData.missingShaders)) {
      return true;
    }
    if (
      (eventData.shaderFallback && typeof eventData.shaderFallback === 'object') ||
      (eventData.shaderFallbackStats && typeof eventData.shaderFallbackStats === 'object') ||
      (eventData.fallbackStats && typeof eventData.fallbackStats === 'object') ||
      (eventData.frameStats && typeof eventData.frameStats === 'object') ||
      (eventData.stats && typeof eventData.stats === 'object') ||
      (eventData.gpuMemory &&
        typeof eventData.gpuMemory === 'object' &&
        !Array.isArray(eventData.gpuMemory))
    ) {
      return true;
    }
    if (
      (typeof eventData.framesPresented === 'number' &&
        Number.isFinite(eventData.framesPresented)) ||
      (typeof eventData.frame === 'number' && Number.isFinite(eventData.frame))
    ) {
      return true;
    }
    return false;
  }

  function formatGpuWorkerError(err) {
    if (err && typeof err === 'object') {
      const prefix = typeof err.type === 'string' && err.type.length > 0 ? `[${err.type}] ` : '';
      if (typeof err.message === 'string' && err.message.length > 0) {
        return sanitizeFaultText(`${prefix}${err.message}`, FAULT_RECORD_MAX_STRING_CHARS);
      }
      try {
        return sanitizeFaultText(`${prefix}${JSON.stringify(err)}`, FAULT_RECORD_MAX_STRING_CHARS);
      } catch {
        return sanitizeFaultText(`${prefix}${String(err)}`, FAULT_RECORD_MAX_STRING_CHARS);
      }
    }
    return sanitizeFaultText(String(err), FAULT_RECORD_MAX_STRING_CHARS);
  }

  function sanitizeGpuAdapterForTelemetry(raw) {
    if (raw === undefined) {
      return undefined;
    }
    if (raw === null) {
      return null;
    }
    if (typeof raw === 'string') {
      const trimmed = raw.trim();
      return trimmed.length > 0 ? trimmed : null;
    }
    if (typeof raw === 'object' && !Array.isArray(raw)) {
      const out = {};
      let hasField = false;
      for (let i = 0; i < GPU_ADAPTER_TELEMETRY_KEYS.length; i += 1) {
        const key = GPU_ADAPTER_TELEMETRY_KEYS[i];
        if (typeof raw[key] === 'string') {
          out[key] = raw[key];
          hasField = true;
        }
      }
      if (typeof raw.isFallbackAdapter === 'boolean') {
        out.isFallbackAdapter = raw.isFallbackAdapter;
        hasField = true;
      }
      return hasField ? out : null;
    }
    return undefined;
  }

  function pickTelemetryBoolean(sources, keys) {
    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src || typeof src !== 'object') continue;
      for (let j = 0; j < keys.length; j += 1) {
        const val = src[keys[j]];
        if (typeof val === 'boolean') {
          return val ? TELEMETRY_FOUND_TRUE : TELEMETRY_FOUND_FALSE;
        }
      }
    }
    return TELEMETRY_NOT_FOUND;
  }

  function pickTelemetryBooleanOrNull(sources, keys) {
    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src || typeof src !== 'object') continue;
      for (let j = 0; j < keys.length; j += 1) {
        const val = src[keys[j]];
        if (val === null) {
          return TELEMETRY_FOUND_NULL;
        }
        if (typeof val === 'boolean') {
          return val ? TELEMETRY_FOUND_TRUE : TELEMETRY_FOUND_FALSE;
        }
      }
    }
    return TELEMETRY_NOT_FOUND;
  }

  function pickTelemetryNumberOrNull(sources, keys) {
    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src || typeof src !== 'object') continue;
      for (let j = 0; j < keys.length; j += 1) {
        const val = src[keys[j]];
        if (val === null) {
          return TELEMETRY_FOUND_NULL;
        }
        if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
          return { found: true, value: val };
        }
      }
    }
    return TELEMETRY_NOT_FOUND;
  }

  function pickTelemetryFiniteNumber(sources, keys) {
    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src || typeof src !== 'object') continue;
      for (let j = 0; j < keys.length; j += 1) {
        const val = src[keys[j]];
        if (typeof val === 'number' && Number.isFinite(val)) {
          return { found: true, value: val };
        }
      }
    }
    return TELEMETRY_NOT_FOUND;
  }

  function findTelemetryFiniteNumberValue(sources, keys) {
    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src || typeof src !== 'object') continue;
      for (let j = 0; j < keys.length; j += 1) {
        const val = src[keys[j]];
        if (typeof val === 'number' && Number.isFinite(val)) {
          return val;
        }
      }
    }
    return undefined;
  }

  // W358: forward swapchain luminance probe counters and capability flags across
  // first-visible-frame and gpu-telemetry payloads (camelCase, snake_case, nested stats/frameStats).
  function applySwapchainProbeTelemetryFields(target, sources) {
    const probeCount = findTelemetryFiniteNumberValue(sources, SWAPCHAIN_PROBE_COUNT_KEYS);
    if (probeCount !== undefined) {
      target.swapchainProbeCount = toNonNegativeInt(probeCount, 0);
    }
    const probeInFlightField = pickTelemetryBoolean(sources, SWAPCHAIN_PROBE_IN_FLIGHT_KEYS);
    if (probeInFlightField.found) {
      target.swapchainProbeInFlight = probeInFlightField.value;
    }
    const probeSupportedField = pickTelemetryBooleanOrNull(sources, SWAPCHAIN_PROBE_SUPPORTED_KEYS);
    if (probeSupportedField.found) {
      target.swapchainProbeSupported = probeSupportedField.value;
    }
    const probeErrorCount = findTelemetryFiniteNumberValue(sources, SWAPCHAIN_PROBE_ERROR_COUNT_KEYS);
    if (probeErrorCount !== undefined) {
      target.swapchainProbeErrorCount = toNonNegativeInt(probeErrorCount, 0);
    }
    const probeTimeoutCount = findTelemetryFiniteNumberValue(
      sources,
      SWAPCHAIN_PROBE_TIMEOUT_COUNT_KEYS,
    );
    if (probeTimeoutCount !== undefined) {
      target.swapchainProbeTimeoutCount = toNonNegativeInt(probeTimeoutCount, 0);
    }
  }

  function toSafeIoNonNegInt(val, fallback = 0) {
    const n = typeof val === 'bigint' ? Number(val) : Number(val);
    if (!Number.isFinite(n) || n < 0) return fallback;
    return Math.floor(n);
  }

  function toSafeIoNonNegNum(val, fallback = 0) {
    const n = typeof val === 'bigint' ? Number(val) : Number(val);
    if (!Number.isFinite(n) || n < 0) return fallback;
    return n;
  }

  function sanitizeIoWorkerStats(rawStats, mailboxState = null) {
    const src = rawStats && typeof rawStats === 'object' ? rawStats : EMPTY_OBJ;
    const mailbox = src.mailbox && typeof src.mailbox === 'object' ? src.mailbox : EMPTY_OBJ;
    const streaming = src.streaming && typeof src.streaming === 'object' ? src.streaming : EMPTY_OBJ;
    const imm =
      src.immutableCache && typeof src.immutableCache === 'object' ? src.immutableCache : EMPTY_OBJ;
    const mState = mailboxState && typeof mailboxState === 'object' ? mailboxState : null;

    const attached =
      typeof src.mailboxAttached === 'boolean'
        ? src.mailboxAttached
        : mState && typeof mState.mailboxAttached === 'boolean'
          ? mState.mailboxAttached
          : false;
    const rawLanes =
      src.mailboxLanes !== undefined
        ? src.mailboxLanes
        : mState && mState.mailboxLanes !== undefined
          ? mState.mailboxLanes
          : 0;
    const inFlightRequests = toSafeIoNonNegInt(
      src.inFlightRequests !== undefined
        ? src.inFlightRequests
        : mailbox.activeLanes !== undefined
          ? mailbox.activeLanes
          : imm.inFlightRequests !== undefined
            ? imm.inFlightRequests
            : mailbox.activePendingSlots,
      0,
    );

    return {
      mailboxAttached: Boolean(attached),
      mailboxLanes: toSafeIoNonNegInt(rawLanes, 0),
      openHandles: toSafeIoNonNegInt(src.openHandles, 0),
      readsCompleted: toSafeIoNonNegInt(
        src.readsCompleted !== undefined ? src.readsCompleted : streaming.readsCompleted,
        0,
      ),
      bytesTransferred: toSafeIoNonNegInt(
        src.bytesTransferred !== undefined ? src.bytesTransferred : streaming.bytesTransferred,
        0,
      ),
      inFlightRequests,
      activeLanes: toSafeIoNonNegInt(
        mailbox.activeLanes !== undefined ? mailbox.activeLanes : src.activeLanes,
        0,
      ),
      peakActiveLanes: toSafeIoNonNegInt(
        mailbox.peakActiveLanes !== undefined ? mailbox.peakActiveLanes : src.peakActiveLanes,
        0,
      ),
      requests: toSafeIoNonNegInt(
        mailbox.totalRequests !== undefined
          ? mailbox.totalRequests
          : mailbox.requests !== undefined
            ? mailbox.requests
            : src.requests,
        0,
      ),
      syncFastPathHits: toSafeIoNonNegInt(
        src.syncFastPathHits !== undefined ? src.syncFastPathHits : mailbox.syncFastPathHits,
        0,
      ),
      asyncPathHits: toSafeIoNonNegInt(
        mailbox.asyncPathHits !== undefined ? mailbox.asyncPathHits : src.asyncPathHits,
        0,
      ),
      errorCount: toSafeIoNonNegInt(
        src.errorCount !== undefined ? src.errorCount : streaming.errorCount,
        0,
      ),
      cacheHits: toSafeIoNonNegInt(
        src.cacheHits !== undefined ? src.cacheHits : streaming.cacheHits,
        0,
      ),
      cacheMisses: toSafeIoNonNegInt(src.cacheMisses, 0),
      bytesServedFromCache: toSafeIoNonNegInt(src.bytesServedFromCache, 0),
      bytesFetched: toSafeIoNonNegInt(src.bytesFetched, 0),
      slabCacheHits: toSafeIoNonNegInt(
        src.slabCacheHits !== undefined ? src.slabCacheHits : imm.slabCacheHits,
        0,
      ),
      slabCacheMisses: toSafeIoNonNegInt(
        src.slabCacheMisses !== undefined ? src.slabCacheMisses : imm.slabCacheMisses,
        0,
      ),
      opfsHits: toSafeIoNonNegInt(src.opfsHits, 0),
      opfsMisses: toSafeIoNonNegInt(src.opfsMisses, 0),
      avgReadMs: toSafeIoNonNegNum(
        src.avgReadMs !== undefined ? src.avgReadMs : streaming.avgReadMs,
        0,
      ),
      statHits: toSafeIoNonNegInt(src.statHits, 0),
      statMisses: toSafeIoNonNegInt(src.statMisses, 0),
    };
  }

  function localPtrToNumber(value) {
    if (typeof value === 'bigint') {
      if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) {
        return -1;
      }
      return Number(value);
    }
    if (typeof value === 'number') {
      if (!Number.isFinite(value) || value < 0 || !Number.isInteger(value)) {
        return -1;
      }
      return value;
    }
    return -1;
  }

  // Preserve all Native-parity GPU sections (`texture_budget`, `binding_fallbacks`,
  // `gpu_drop_table`, `bridge_stats`) verbatim while aliasing `bridge_stats.{ro_pack,st_spill,
  // rect_list_expanded}` to top-level `{ro_pack,st_spill,rect_list}` when absent so
  // `tools/browser_boot_diagnostics.py` (`summarize_runtime_diagnostics`) reads them seamlessly.
  function normalizeRuntimeDiagnosticsBridgeAliases(parsed) {
    const bridge =
      parsed.bridge_stats &&
      typeof parsed.bridge_stats === 'object' &&
      !Array.isArray(parsed.bridge_stats)
        ? parsed.bridge_stats
        : null;
    if (!bridge) {
      return parsed;
    }
    if (
      parsed.ro_pack === undefined &&
      parsed.roPack === undefined &&
      bridge.ro_pack &&
      typeof bridge.ro_pack === 'object' &&
      !Array.isArray(bridge.ro_pack)
    ) {
      parsed.ro_pack = bridge.ro_pack;
    }
    if (
      parsed.st_spill === undefined &&
      parsed.stSpill === undefined &&
      bridge.st_spill &&
      typeof bridge.st_spill === 'object' &&
      !Array.isArray(bridge.st_spill)
    ) {
      parsed.st_spill = bridge.st_spill;
    }
    if (
      parsed.rect_list === undefined &&
      parsed.rectList === undefined &&
      bridge.rect_list_expanded &&
      typeof bridge.rect_list_expanded === 'object' &&
      !Array.isArray(bridge.rect_list_expanded)
    ) {
      const rl = bridge.rect_list_expanded;
      const mapped = Object.assign({}, rl);
      if (
        mapped.pipelines === undefined &&
        typeof rl.pipeline_states === 'number' &&
        Number.isFinite(rl.pipeline_states)
      ) {
        mapped.pipelines = rl.pipeline_states;
      }
      parsed.rect_list = mapped;
    }
    return parsed;
  }

  function readRuntimeDiagnostics(moduleOrExports) {
    if (!moduleOrExports || typeof moduleOrExports !== 'object') {
      return null;
    }
    const fn =
      typeof moduleOrExports._playgta6_runtime_diagnostics_json === 'function'
        ? moduleOrExports._playgta6_runtime_diagnostics_json
        : typeof moduleOrExports.playgta6_runtime_diagnostics_json === 'function'
          ? moduleOrExports.playgta6_runtime_diagnostics_json
          : moduleOrExports.asm &&
              typeof moduleOrExports.asm.playgta6_runtime_diagnostics_json === 'function'
            ? moduleOrExports.asm.playgta6_runtime_diagnostics_json
            : null;
    if (!fn) {
      return null;
    }
    try {
      const rawPtr = fn();
      const ptr = localPtrToNumber(rawPtr);
      if (!Number.isSafeInteger(ptr) || ptr <= 0) {
        return null;
      }
      let heapU8 = null;
      if (moduleOrExports.HEAPU8 instanceof Uint8Array) {
        heapU8 = moduleOrExports.HEAPU8;
      } else if (moduleOrExports.wasmMemory && moduleOrExports.wasmMemory.buffer) {
        heapU8 = new Uint8Array(moduleOrExports.wasmMemory.buffer);
      } else if (moduleOrExports.memory && moduleOrExports.memory.buffer) {
        heapU8 = new Uint8Array(moduleOrExports.memory.buffer);
      }
      if (!heapU8 || ptr >= heapU8.byteLength) {
        return null;
      }
      const maxLen = Math.min(heapU8.byteLength - ptr, RUNTIME_DIAGNOSTICS_MAX_BYTES);
      let end = ptr;
      const limit = ptr + maxLen;
      while (end < limit && heapU8[end] !== 0) {
        end += 1;
      }
      if (end <= ptr) {
        return null;
      }
      const copy = new Uint8Array(end - ptr);
      copy.set(heapU8.subarray(ptr, end));
      const text = utf8Decoder
        ? utf8Decoder.decode(copy)
        : String.fromCharCode.apply(null, Array.from(copy));
      const parsed = JSON.parse(text);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        return null;
      }
      return normalizeRuntimeDiagnosticsBridgeAliases(parsed);
    } catch {
      return null;
    }
  }

  const api = {
    FAULT_RECORD_MESSAGE_TYPE,
    FAULT_RECORD_PREFIX,
    FAULT_RECORD_LINE_RE,
    FAULT_RECORD_FORBIDDEN_KEYS,
    FAULT_RECORD_NUMERIC_KEYS,
    FAULT_RECORD_MAX_LINE_CHARS,
    FAULT_RECORD_MAX_STRING_CHARS,
    FAULT_RECORD_MAX_CONSOLE_LINE_CHARS,
    FAULT_RECORD_MAX_DEPTH,
    FAULT_RECORD_MAX_KEYS,
    FAULT_RECORD_MAX_ARRAY_ITEMS,
    HOST_PATH_REDACTION_TOKEN,
    RENDER_STATE_STATS_CORE_KEYS,
    RENDER_STATE_STATS_OPTIONAL_KEYS,
    GPU_TELEMETRY_MESSAGE_TYPES,
    GPU_MEMORY_CANONICAL_KEYS,
    GPU_SHADER_STAGE_NAMES,
    GPU_SHADER_STAGE_ALIASES,
    sanitizeFaultText,
    sanitizeFaultValue,
    isFaultRecordLine,
    normalizeFaultRecordHex,
    parseFaultRecordKvValue,
    parseFaultRecordKv,
    cloneFaultRecord,
    normalizeFaultRecordPayload,
    parseFaultRecordLine,
    formatFaultRecordConsoleLine,
    emitFaultRecordConsoleError,
    toNonNegativeInt,
    toNonNegativeFinite,
    clampPct,
    normalizeShaderHashHex,
    normalizeShaderStageName,
    sanitizeMissingShadersList,
    sanitizeFallbackStats,
    sanitizeRenderStateStats,
    sanitizeGpuMemoryStats,
    sanitizeFrameStats,
    isGpuTelemetryMessage,
    formatGpuWorkerError,
    sanitizeGpuAdapterForTelemetry,
    pickTelemetryBoolean,
    pickTelemetryBooleanOrNull,
    pickTelemetryNumberOrNull,
    pickTelemetryFiniteNumber,
    applySwapchainProbeTelemetryFields,
    toSafeIoNonNegInt,
    toSafeIoNonNegNum,
    sanitizeIoWorkerStats,
    readRuntimeDiagnostics,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6LoaderFaultDiagnostics = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(
  typeof globalThis !== 'undefined'
    ? globalThis
    : typeof self !== 'undefined'
      ? self
      : this,
);
