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
  const RUNTIME_DIAGNOSTICS_MAX_BYTES = 256 * 1024;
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
    if (out.length === 0) {
      return '';
    }
    // Strip NUL and non-whitespace control characters first.
    if (CONTROL_CHARS_RE.test(out)) {
      CONTROL_CHARS_RE.lastIndex = 0;
      out = out.replace(CONTROL_CHARS_RE, '');
    }
    // Redact file:// URLs, Windows device/UNC/drive paths, POSIX host roots, and ~ home paths.
    if (out.indexOf('file:') !== -1 || out.indexOf('FILE:') !== -1) {
      out = out.replace(FILE_URL_RE, HOST_PATH_REDACTION_TOKEN);
    }
    if (out.indexOf('\\') !== -1 || out.indexOf('//') !== -1) {
      out = out.replace(WIN_DEVICE_PATH_RE, HOST_PATH_REDACTION_TOKEN);
      out = out.replace(WIN_UNC_PATH_RE, HOST_PATH_REDACTION_TOKEN);
    }
    if (out.indexOf(':') !== -1) {
      out = out.replace(WIN_DRIVE_PATH_RE, HOST_PATH_REDACTION_TOKEN);
    }
    if (out.indexOf('/') !== -1) {
      out = out.replace(POSIX_HOST_PATH_RE, HOST_PATH_REDACTION_TOKEN);
      if (out.indexOf('~') !== -1) {
        out = out.replace(TILDE_HOME_PATH_RE, HOST_PATH_REDACTION_TOKEN);
      }
    }
    return boundStringLength(out, maxChars);
  }

  function isFaultRecordLine(line) {
    return typeof line === 'string' && FAULT_RECORD_LINE_RE.test(line);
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
      while (i < len && /\s/.test(payload[i])) {
        i += 1;
      }
      if (i >= len) {
        break;
      }
      const keyStart = i;
      while (i < len && /[A-Za-z0-9_.-]/.test(payload[i])) {
        i += 1;
      }
      const key = payload.slice(keyStart, i);
      if (!key || i >= len || payload[i] !== '=') {
        while (i < len && !/\s/.test(payload[i])) {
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
      while (i < len && !/\s/.test(payload[i])) {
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
    if (typeof raw === 'bigint') {
      if (raw < 0n || raw > U64_MAX) return null;
      return `0x${raw.toString(16).padStart(16, '0')}`;
    }
    if (typeof raw === 'number') {
      if (!Number.isSafeInteger(raw) || raw < 0) return null;
      return `0x${BigInt(raw).toString(16).padStart(16, '0')}`;
    }
    if (typeof raw === 'string') {
      const trimmed = raw.trim();
      const hex =
        trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.slice(2) : trimmed;
      if (!/^[0-9a-fA-F]{1,16}$/.test(hex)) {
        return null;
      }
      return `0x${BigInt(`0x${hex}`).toString(16).padStart(16, '0')}`;
    }
    return null;
  }

  function normalizeShaderStageName(stage) {
    if (typeof stage === 'number') {
      return GPU_SHADER_STAGE_NAMES[stage] || 'unknown';
    }
    if (typeof stage === 'string') {
      const key = stage.trim().toLowerCase();
      if (Object.prototype.hasOwnProperty.call(GPU_SHADER_STAGE_ALIASES, key)) {
        return GPU_SHADER_STAGE_ALIASES[key];
      }
    }
    return 'unknown';
  }

  function sanitizeMissingShadersList(rawList) {
    if (!rawList || typeof rawList === 'string') {
      return [];
    }
    let items;
    if (Array.isArray(rawList)) {
      items = rawList;
    } else if (typeof rawList[Symbol.iterator] === 'function') {
      try {
        items = Array.from(rawList);
      } catch {
        return [];
      }
    } else {
      return [];
    }

    const out = [];
    for (let i = 0; i < items.length; i += 1) {
      const entry = items[i];
      if (!entry || typeof entry !== 'object') {
        continue;
      }
      const rawHash =
        entry.hash !== undefined
          ? entry.hash
          : entry.shaderHash !== undefined
            ? entry.shaderHash
            : entry.hashHex;
      const hash = normalizeShaderHashHex(rawHash);
      if (hash === null) {
        continue;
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
      out.push(sanitized);
    }
    return out;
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

  // Returns a numeric-only copy of a renderStateStats object, or null when absent/invalid.
  function sanitizeRenderStateStats(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return null;
    }
    const out = {};
    for (let i = 0; i < RENDER_STATE_STATS_CORE_KEYS.length; i += 1) {
      const key = RENDER_STATE_STATS_CORE_KEYS[i];
      out[key] = toNonNegativeInt(raw[key], 0);
    }
    for (let i = 0; i < RENDER_STATE_STATS_OPTIONAL_KEYS.length; i += 1) {
      const key = RENDER_STATE_STATS_OPTIONAL_KEYS[i];
      if (raw[key] !== undefined && raw[key] !== null) {
        out[key] = toNonNegativeInt(raw[key], 0);
      }
    }
    return out;
  }

  function sanitizeGpuMemoryStats(rawObj, fallbackSources = null) {
    const out = {};
    const copyNumericFields = (src, allowAllOwnKeys) => {
      if (!src || typeof src !== 'object' || Array.isArray(src)) {
        return;
      }
      const keys = allowAllOwnKeys ? Object.keys(src) : GPU_MEMORY_CANONICAL_KEYS;
      for (let i = 0; i < keys.length; i += 1) {
        const key = keys[i];
        if (out[key] !== undefined) {
          continue;
        }
        const val = src[key];
        if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
          out[key] = val;
        }
      }
    };

    if (rawObj && typeof rawObj === 'object' && !Array.isArray(rawObj)) {
      copyNumericFields(rawObj, true);
    }
    if (Array.isArray(fallbackSources)) {
      for (let i = 0; i < fallbackSources.length; i += 1) {
        const src = fallbackSources[i];
        if (!src || typeof src !== 'object' || Array.isArray(src)) {
          continue;
        }
        if (src.gpuMemory && typeof src.gpuMemory === 'object' && !Array.isArray(src.gpuMemory)) {
          copyNumericFields(src.gpuMemory, true);
        }
        copyNumericFields(src, false);
      }
    }

    const keys = Object.keys(out);
    if (keys.length === 0) {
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

    const gpuMemoryFallbackSources = [rawFrameStats, rawStats, eventData].filter(Boolean);
    const hasFlatGpuMemField = gpuMemoryFallbackSources.some(
      (src) =>
        typeof src.liveBufferBytes === 'number' ||
        typeof src.liveTextureBytes === 'number' ||
        typeof src.peakBufferBytes === 'number' ||
        typeof src.peakTextureBytes === 'number' ||
        typeof src.stagingPoolBytes === 'number' ||
        typeof src.totalLiveGpuBytes === 'number',
    );
    if (rawGpuMemory || hasFlatGpuMemField) {
      const sanitizedGpuMem = sanitizeGpuMemoryStats(rawGpuMemory, gpuMemoryFallbackSources);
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
      const adapterKeys = ['vendor', 'architecture', 'device', 'description', 'label'];
      for (let i = 0; i < adapterKeys.length; i += 1) {
        const key = adapterKeys[i];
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
          return { found: true, value: val };
        }
      }
    }
    return { found: false, value: undefined };
  }

  function pickTelemetryBooleanOrNull(sources, keys) {
    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src || typeof src !== 'object') continue;
      for (let j = 0; j < keys.length; j += 1) {
        const val = src[keys[j]];
        if (val === null || typeof val === 'boolean') {
          return { found: true, value: val };
        }
      }
    }
    return { found: false, value: undefined };
  }

  function pickTelemetryNumberOrNull(sources, keys) {
    for (let i = 0; i < sources.length; i += 1) {
      const src = sources[i];
      if (!src || typeof src !== 'object') continue;
      for (let j = 0; j < keys.length; j += 1) {
        const val = src[keys[j]];
        if (val === null) {
          return { found: true, value: null };
        }
        if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
          return { found: true, value: val };
        }
      }
    }
    return { found: false, value: undefined };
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
    return { found: false, value: undefined };
  }

  // W358: forward swapchain luminance probe counters and capability flags across
  // first-visible-frame and gpu-telemetry payloads (camelCase, snake_case, nested stats/frameStats).
  function applySwapchainProbeTelemetryFields(target, sources) {
    const probeCountField = pickTelemetryFiniteNumber(sources, [
      'swapchainProbeCount',
      'swapchain_probe_count',
    ]);
    if (probeCountField.found) {
      target.swapchainProbeCount = toNonNegativeInt(probeCountField.value, 0);
    }
    const probeInFlightField = pickTelemetryBoolean(sources, [
      'swapchainProbeInFlight',
      'swapchain_probe_in_flight',
    ]);
    if (probeInFlightField.found) {
      target.swapchainProbeInFlight = probeInFlightField.value;
    }
    const probeSupportedField = pickTelemetryBooleanOrNull(sources, [
      'swapchainProbeSupported',
      'swapchain_probe_supported',
    ]);
    if (probeSupportedField.found) {
      target.swapchainProbeSupported = probeSupportedField.value;
    }
    const probeErrorCountField = pickTelemetryFiniteNumber(sources, [
      'swapchainProbeErrorCount',
      'swapchain_probe_error_count',
    ]);
    if (probeErrorCountField.found) {
      target.swapchainProbeErrorCount = toNonNegativeInt(probeErrorCountField.value, 0);
    }
    const probeTimeoutCountField = pickTelemetryFiniteNumber(sources, [
      'swapchainProbeTimeoutCount',
      'swapchain_probe_timeout_count',
    ]);
    if (probeTimeoutCountField.found) {
      target.swapchainProbeTimeoutCount = toNonNegativeInt(probeTimeoutCountField.value, 0);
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
    const src = rawStats && typeof rawStats === 'object' ? rawStats : {};
    const mailbox = src.mailbox && typeof src.mailbox === 'object' ? src.mailbox : {};
    const streaming = src.streaming && typeof src.streaming === 'object' ? src.streaming : {};
    const imm =
      src.immutableCache && typeof src.immutableCache === 'object' ? src.immutableCache : {};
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
      return parsed && typeof parsed === 'object' ? parsed : null;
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
