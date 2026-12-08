'use strict';

// Adaptive browser GPU texture residency budget (gpu_memory_budget_mb) & SAB GPU command ring
// capacity policy (#2419). Zero dependencies; dual classic Web Worker / ES side-effect import /
// browser <script> / Node CommonJS UMD module.

(function initPlayGta6GpuBudgetPolicy(root) {
  const MiB = 1024 * 1024;
  const GiB = 1024 * 1024 * 1024;
  const MIN_GPU_BUDGET_MB = 256, MAX_GPU_BUDGET_MB = 8192;
  const LOW_GPU_BUDGET_MB = 768, RAM_16GB_GPU_BUDGET_MB = 1024, BALANCED_GPU_BUDGET_MB = 1536;
  const DESKTOP_GPU_BUDGET_MB = 2048, HIGH_DESKTOP_GPU_BUDGET_MB = 3072;
  const MIN_GPU_RING_MB = 1, MAX_GPU_RING_MB = 64;
  const DEFAULT_GPU_RING_BYTES = 4 * MiB, BALANCED_GPU_RING_BYTES = 8 * MiB, HIGH_GPU_RING_BYTES = 16 * MiB;
  const RING_FALLBACK_LADDER_BYTES = Object.freeze([16 * MiB, 8 * MiB, 4 * MiB, 2 * MiB, 1 * MiB]);

  const SOFTWARE_ADAPTER_RE =
    /\b(?:swiftshader|llvmpipe|lavapipe|softpipe|software|basic\s+render|warp|cpu|emulated|fallback)\b/i;
  const LOW_POWER_ADAPTER_RE =
    /\b(?:integrated|igpu|low[\s_-]?power|mobile|shared[\s_-]?memory)\b/i;
  const ADAPTER_TEXT_FIELDS = Object.freeze(['description', 'architecture', 'device', 'vendor', 'adapter', 'name']);

  function isPowerOfTwoInt(n) {
    return typeof n === 'number' && Number.isSafeInteger(n) && n > 0 && (n & (n - 1)) === 0;
  }

  function toSearchParams(input) {
    if (!input) return null;
    if (typeof URLSearchParams !== 'undefined' && input instanceof URLSearchParams) return input;
    if (typeof input !== 'string') return null;
    let s = input.trim();
    if (!s) return null;
    const q = s.indexOf('?');
    if (q >= 0) s = s.slice(q + 1);
    else if (!s.includes('=')) return null;
    const hash = s.indexOf('#');
    if (hash >= 0) s = s.slice(0, hash);
    if (!s) return null;
    try { return new URLSearchParams(s); } catch { return null; }
  }

  function getParamInsensitive(params, keys) {
    if (!params) return null;
    for (const [k, v] of params.entries()) {
      if (keys.includes(String(k).toLowerCase())) return v;
    }
    return null;
  }

  function sanitizeGpuBudgetMb(raw) {
    if (raw === null || raw === undefined || raw === '') return null;
    let n = NaN;
    if (typeof raw === 'number') n = raw;
    else if (typeof raw === 'string' && /^\d{1,6}$/.test(raw.trim())) n = Number(raw.trim());
    if (!Number.isFinite(n) || n <= 0) return null;
    return Math.max(MIN_GPU_BUDGET_MB, Math.min(MAX_GPU_BUDGET_MB, Math.floor(n)));
  }

  function sanitizeGpuRingMb(raw) {
    if (raw === null || raw === undefined || raw === '') return null;
    let n = NaN;
    if (typeof raw === 'number') n = raw;
    else if (typeof raw === 'string' && /^\d{1,3}$/.test(raw.trim())) n = Number(raw.trim());
    return isPowerOfTwoInt(n) && n >= MIN_GPU_RING_MB && n <= MAX_GPU_RING_MB ? n : null;
  }

  function parseGpuBudgetMbQuery(searchInput) {
    return sanitizeGpuBudgetMb(getParamInsensitive(toSearchParams(searchInput), ['gpubudgetmb', 'gpu_budget_mb']));
  }

  function parseGpuRingMbQuery(searchInput) {
    return sanitizeGpuRingMb(getParamInsensitive(toSearchParams(searchInput), ['gpuringmb', 'gpu_ring_mb']));
  }

  function normalizeProfileName(val) {
    if (typeof val === 'string') return val.trim().toLowerCase();
    return val && typeof val === 'object' && typeof val.name === 'string' ? val.name.trim().toLowerCase() : '';
  }

  function toNonNegNumber(val) {
    const n = typeof val === 'number' ? val : Number(val);
    return Number.isFinite(n) && n > 0 ? n : 0;
  }

  function isSoftwareOrIntegratedAdapter(adapterInfo) {
    if (!adapterInfo) return false;
    const obj = typeof adapterInfo === 'object' ? adapterInfo : null;
    if (obj) {
      const t = typeof obj.type === 'string' ? obj.type.toLowerCase() : '';
      if (
        obj.isFallbackAdapter === true || obj.isSoftware === true || obj.software === true ||
        obj.isIntegrated === true || obj.integrated === true || obj.lowPower === true ||
        obj.powerPreference === 'low-power' ||
        t === 'cpu' || t === 'software' || t === 'integrated' || t === 'integrated-gpu' || t === 'low-power'
      ) {
        return true;
      }
    }
    let text = typeof adapterInfo === 'string' ? adapterInfo : '';
    if (obj) {
      for (let i = 0; i < ADAPTER_TEXT_FIELDS.length; i += 1) {
        const v = obj[ADAPTER_TEXT_FIELDS[i]];
        if (typeof v === 'string' && v.trim().length > 0) text = text ? `${text} ${v.trim()}` : v.trim();
      }
    }
    return text.length > 0 && (SOFTWARE_ADAPTER_RE.test(text) || LOW_POWER_ADAPTER_RE.test(text));
  }

  function resolveGpuBudgetMb(opts = {}) {
    const o = opts && typeof opts === 'object' ? opts : {};
    const explicit = sanitizeGpuBudgetMb(o.queryGpuBudgetMb);
    if (explicit !== null) return { budgetMb: explicit, forced: true };

    const perf = normalizeProfileName(o.perfProfile);
    const ram = normalizeProfileName(o.ramProfile !== undefined ? o.ramProfile : o.memoryProfile);
    const devMem = toNonNegNumber(o.deviceMemoryGb !== undefined ? o.deviceMemoryGb : o.deviceMemory);
    const lim = o.adapterLimits && typeof o.adapterLimits === 'object' ? o.adapterLimits : null;
    const maxBuf = lim ? toNonNegNumber(lim.maxBufferSize) : 0;
    const softOrIgpu = typeof o.isSoftwareOrIntegrated === 'boolean'
      ? o.isSoftwareOrIntegrated
      : isSoftwareOrIntegratedAdapter(o.gpuAdapter || o.adapter);

    if (
      perf === 'low' || ram === 'low' || ram === 'low-ram' || softOrIgpu ||
      (maxBuf > 0 && maxBuf <= 256 * MiB) || (devMem > 0 && devMem <= 4)
    ) {
      return { budgetMb: LOW_GPU_BUDGET_MB, forced: false };
    }
    if (ram === '16gb') return { budgetMb: RAM_16GB_GPU_BUDGET_MB, forced: false };
    if (perf === 'balanced' || ram === 'balanced' || (maxBuf > 0 && maxBuf <= 1 * GiB)) {
      return { budgetMb: BALANCED_GPU_BUDGET_MB, forced: false };
    }
    if (maxBuf >= 2 * GiB && (perf === 'high' || devMem >= 8)) {
      return { budgetMb: HIGH_DESKTOP_GPU_BUDGET_MB, forced: false };
    }
    if (maxBuf >= 1 * GiB || perf === 'high' || ram === 'high' || devMem >= 8) {
      return { budgetMb: DESKTOP_GPU_BUDGET_MB, forced: false };
    }
    return { budgetMb: LOW_GPU_BUDGET_MB, forced: false };
  }

  function resolveGpuRingCapacityBytes(opts = {}) {
    const o = opts && typeof opts === 'object' ? opts : {};
    const explicitMb = sanitizeGpuRingMb(o.queryGpuRingMb);
    if (explicitMb !== null) return explicitMb * MiB;

    const perf = normalizeProfileName(o.perfProfile);
    const ram = normalizeProfileName(o.ramProfile !== undefined ? o.ramProfile : o.memoryProfile);
    const devMem = toNonNegNumber(o.deviceMemoryGb !== undefined ? o.deviceMemoryGb : o.deviceMemory);

    if (perf === 'low' || ram === 'low' || ram === 'low-ram' || (devMem > 0 && devMem <= 4)) {
      return DEFAULT_GPU_RING_BYTES;
    }
    if (ram === '16gb' || perf === 'balanced' || ram === 'balanced') return BALANCED_GPU_RING_BYTES;
    if (perf === 'high' || ram === 'high' || devMem >= 8) return HIGH_GPU_RING_BYTES;
    return DEFAULT_GPU_RING_BYTES;
  }

  function buildGpuRingFallbackCandidates(requestedBytes) {
    const cap = isPowerOfTwoInt(requestedBytes) ? requestedBytes : DEFAULT_GPU_RING_BYTES;
    const cands = [cap];
    for (let i = 0; i < RING_FALLBACK_LADDER_BYTES.length; i += 1) {
      const step = RING_FALLBACK_LADDER_BYTES[i];
      if (step < cap && !cands.includes(step)) cands.push(step);
    }
    return cands;
  }

  function allocateGpuRingSab(initFn, requestedBytes) {
    if (typeof initFn !== 'function') return null;
    const cands = buildGpuRingFallbackCandidates(requestedBytes);
    for (let i = 0; i < cands.length; i += 1) {
      const alloc = initFn(cands[i]);
      if (alloc) return alloc;
    }
    return null;
  }

  function buildGpuBudgetRuntimeArg(resolution) {
    if (!resolution || typeof resolution !== 'object') return null;
    const mb = sanitizeGpuBudgetMb(resolution.budgetMb);
    return mb === null ? null : resolution.forced ? `--gpu-budget-mb-force=${mb}` : `--gpu-budget-mb=${mb}`;
  }

  function applyGpuBudgetQueryFields(fields, rawUrlSearch, options) {
    if (!fields || typeof fields !== 'object') return fields;
    const opts = options && typeof options === 'object' ? options : null;
    const budgetMb = sanitizeGpuBudgetMb(
      opts && opts.gpuBudgetMb !== undefined ? opts.gpuBudgetMb : parseGpuBudgetMbQuery(rawUrlSearch)
    );
    if (budgetMb !== null) fields.gpuBudgetMb = budgetMb;
    if (opts && isPowerOfTwoInt(opts.gpuRingCapacityBytes)) {
      fields.gpuRingCapacityBytes = opts.gpuRingCapacityBytes;
    } else {
      const ringMb = sanitizeGpuRingMb(
        opts && opts.gpuRingMb !== undefined ? opts.gpuRingMb : parseGpuRingMbQuery(rawUrlSearch)
      );
      if (ringMb !== null) fields.gpuRingCapacityBytes = ringMb * MiB;
    }
    return fields;
  }

  const exportedApi = Object.freeze({
    MiB, GiB, MIN_GPU_BUDGET_MB, MAX_GPU_BUDGET_MB,
    LOW_GPU_BUDGET_MB, RAM_16GB_GPU_BUDGET_MB, BALANCED_GPU_BUDGET_MB,
    DESKTOP_GPU_BUDGET_MB, HIGH_DESKTOP_GPU_BUDGET_MB,
    MIN_GPU_RING_MB, MAX_GPU_RING_MB, DEFAULT_GPU_RING_BYTES,
    BALANCED_GPU_RING_BYTES, HIGH_GPU_RING_BYTES, RING_FALLBACK_LADDER_BYTES,
    parseGpuBudgetMbQuery, parseGpuRingMbQuery, isSoftwareOrIntegratedAdapter,
    resolveGpuBudgetMb, resolveGpuRingCapacityBytes, buildGpuRingFallbackCandidates,
    allocateGpuRingSab, buildGpuBudgetRuntimeArg, applyGpuBudgetQueryFields,
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6GpuBudgetPolicy = exportedApi;
  else if (root) root.PlayGta6GpuBudgetPolicy = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
