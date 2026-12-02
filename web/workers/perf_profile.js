'use strict';

// Hardware-adaptive Low / Balanced / High / Auto RAM & VRAM performance profiles.
// Zero external dependencies; UMD/CommonJS/worker-safe module exposing
// globalThis.PlayGta6PerfProfile (importScripts / browsers) and module.exports (Node.js).
// Designed to protect 8-16 GB RAM / 4-6 GB VRAM PCs, integrated GPUs, and laptops
// from VRAM paging and browser tab OOM crashes.

(function initPlayGta6PerfProfile(root) {
  const MiB = 1024 * 1024;
  const GiB = 1024 * 1024 * 1024;

  const PERF_PROFILE_NAMES = Object.freeze(['low', 'balanced', 'high']);
  const VALID_PRESET_INPUTS = Object.freeze(['low', 'balanced', 'high', 'auto']);

  const AUTO_THRESHOLDS = Object.freeze({
    lowMaxDeviceMemoryGb: 4,
    deviceMemoryPrivacyCapGb: 8,
    lowMaxHardwareConcurrency: 4,
    lowMaxBufferSizeBytes: 256 * MiB,
    lowMaxTextureDimension2D: 4096,
    balancedMaxDeviceMemoryGb: 16,
    balancedMaxHardwareConcurrency: 12,
    balancedMaxBufferSizeBytes: 1 * GiB,
  });

  const PERF_PROFILES = Object.freeze({
    low: Object.freeze({
      name: 'low',
      rtPoolMaxBytes: 128 * MiB,
      rtPoolMaxIdleFrames: 8,
      vramBudgetBytes: 1536 * MiB,
      vramReclaimTriggerRatio: 0.72,
      vramReclaimTargetRatio: 0.58,
      gcDeferFrames: 2,
      ioSlabCacheBytes: 64 * MiB,
      ioMaxConcurrentLanes: 4,
      textureMipCap: 0,
      dprCap: null,
      preserveFullQuality: true,
      clampToDisplayResolution: true,
      clampToDisplayNative: true,
      prewarmMaxInFlight: 1,
      shaderCompileConcurrency: 1,
    }),
    balanced: Object.freeze({
      name: 'balanced',
      rtPoolMaxBytes: 256 * MiB,
      rtPoolMaxIdleFrames: 16,
      vramBudgetBytes: 3072 * MiB,
      vramReclaimTriggerRatio: 0.78,
      vramReclaimTargetRatio: 0.65,
      gcDeferFrames: 2,
      ioSlabCacheBytes: 128 * MiB,
      ioMaxConcurrentLanes: 6,
      textureMipCap: 0,
      dprCap: null,
      preserveFullQuality: true,
      clampToDisplayResolution: true,
      clampToDisplayNative: true,
      prewarmMaxInFlight: 2,
      shaderCompileConcurrency: 2,
    }),
    high: Object.freeze({
      name: 'high',
      rtPoolMaxBytes: 512 * MiB,
      rtPoolMaxIdleFrames: 30,
      vramBudgetBytes: 6144 * MiB,
      vramReclaimTriggerRatio: 0.85,
      vramReclaimTargetRatio: 0.72,
      gcDeferFrames: 3,
      ioSlabCacheBytes: 192 * MiB,
      ioMaxConcurrentLanes: 8,
      textureMipCap: 0,
      dprCap: null,
      preserveFullQuality: true,
      clampToDisplayResolution: true,
      clampToDisplayNative: true,
      prewarmMaxInFlight: 4,
      shaderCompileConcurrency: 4,
    }),
  });

  // Generic software/CPU renderer hints (no proprietary vendor strings).
  const SOFTWARE_ADAPTER_RE =
    /\b(?:swiftshader|llvmpipe|lavapipe|softpipe|software|basic\s+render|warp|cpu|emulated|fallback)\b/i;

  // Generic low-power/integrated GPU hints (no proprietary vendor strings).
  const LOW_POWER_ADAPTER_RE =
    /\b(?:integrated|igpu|low[\s_-]?power|mobile|shared[\s_-]?memory)\b/i;

  const QUERY_PARAM_KEYS = Object.freeze(['quality', 'perfProfile', 'perf_profile', 'profile']);
  const ADAPTER_TEXT_FIELDS = Object.freeze([
    'description',
    'architecture',
    'device',
    'vendor',
    'name',
    'type',
  ]);
  const EMPTY_OPTS = Object.freeze({});
  const EMPTY_ARRAY = Object.freeze([]);
  const DEFAULT_ADAPTER_CLASS = Object.freeze({
    isSoftwareAdapter: false,
    isLowPowerAdapter: false,
  });
  const EXPLICIT_REASONS = Object.freeze({
    low: Object.freeze(['explicit:low']),
    balanced: Object.freeze(['explicit:balanced']),
    high: Object.freeze(['explicit:high']),
  });
  const QUERY_REASONS = Object.freeze({
    low: Object.freeze(['query:low']),
    balanced: Object.freeze(['query:balanced']),
    high: Object.freeze(['query:high']),
  });
  const NO_HW_REASONS = Object.freeze(['noHardwareSignals:safeDefault']);
  const HIGH_SPEC_REASONS = Object.freeze(['highSpecHardware']);
  const RESOLVED_PROFILES = typeof WeakSet === 'function' ? new WeakSet() : null;

  const OVERRIDE_FIELD_ALIASES = Object.freeze([
    Object.freeze({
      field: 'rtPoolMaxBytes',
      keys: Object.freeze(['rtPoolMaxBytes', 'maxPoolBytes']),
      type: 'positiveInt',
    }),
    Object.freeze({
      field: 'rtPoolMaxIdleFrames',
      keys: Object.freeze(['rtPoolMaxIdleFrames', 'idleFrameTtl', 'maxIdleFrames']),
      type: 'nonNegativeInt',
    }),
    Object.freeze({
      field: 'vramBudgetBytes',
      keys: Object.freeze(['vramBudgetBytes', 'softBudgetBytes']),
      type: 'positiveInt',
    }),
    Object.freeze({
      field: 'vramReclaimTriggerRatio',
      keys: Object.freeze(['vramReclaimTriggerRatio']),
      type: 'unitRatio',
    }),
    Object.freeze({
      field: 'vramReclaimTargetRatio',
      keys: Object.freeze(['vramReclaimTargetRatio']),
      type: 'unitRatio',
    }),
    Object.freeze({
      field: 'gcDeferFrames',
      keys: Object.freeze(['gcDeferFrames', 'framesInFlight']),
      type: 'positiveInt',
      max: 16,
    }),
    Object.freeze({
      field: 'ioSlabCacheBytes',
      keys: Object.freeze(['ioSlabCacheBytes', 'slabCacheBytes', 'slabMaxBytes']),
      type: 'positiveInt',
    }),
    Object.freeze({
      field: 'ioMaxConcurrentLanes',
      keys: Object.freeze(['ioMaxConcurrentLanes', 'maxConcurrentLanes', 'maxConcurrentSlabFetches']),
      type: 'positiveInt',
      max: 32,
    }),
    Object.freeze({
      field: 'textureMipCap',
      keys: Object.freeze(['textureMipCap']),
      type: 'nonNegativeInt',
    }),
    Object.freeze({
      field: 'dprCap',
      keys: Object.freeze(['dprCap']),
      type: 'positiveFloat',
    }),
    Object.freeze({
      field: 'preserveFullQuality',
      keys: Object.freeze(['preserveFullQuality']),
      type: 'boolean',
    }),
    Object.freeze({
      field: 'clampToDisplayResolution',
      keys: Object.freeze(['clampToDisplayResolution']),
      type: 'boolean',
    }),
    Object.freeze({
      field: 'clampToDisplayNative',
      keys: Object.freeze(['clampToDisplayNative']),
      type: 'boolean',
    }),
    Object.freeze({
      field: 'prewarmMaxInFlight',
      keys: Object.freeze(['prewarmMaxInFlight']),
      type: 'positiveInt',
      max: 4,
    }),
    Object.freeze({
      field: 'shaderCompileConcurrency',
      keys: Object.freeze(['shaderCompileConcurrency']),
      type: 'positiveInt',
      max: 16,
    }),
  ]);

  function normalizePresetName(raw) {
    if (typeof raw !== 'string') {
      return null;
    }
    if (raw === 'low' || raw === 'balanced' || raw === 'high' || raw === 'auto') {
      return raw;
    }
    const lower = raw.trim().toLowerCase();
    if (lower === 'low' || lower === 'balanced' || lower === 'high' || lower === 'auto') {
      return lower;
    }
    return null;
  }

  function isConcretePreset(name) {
    return name === 'low' || name === 'balanced' || name === 'high';
  }

  /**
   * Parse a performance preset (`'low' | 'balanced' | 'high' | 'auto'`) from a URL,
   * query string (`'?quality=low'`), or `URLSearchParams`. Returns `null` when absent
   * or unrecognized so invalid inputs fall back safely.
   *
   * @param {string | URLSearchParams | null | undefined} queryInput
   * @returns {'low' | 'balanced' | 'high' | 'auto' | null}
   */
  function parsePerfProfileFromQuery(queryInput) {
    if (queryInput === null || queryInput === undefined) {
      return null;
    }

    let params = null;
    if (typeof URLSearchParams !== 'undefined' && queryInput instanceof URLSearchParams) {
      params = queryInput;
    } else if (typeof queryInput === 'string') {
      const trimmed = queryInput.trim();
      if (!trimmed) {
        return null;
      }
      let search = trimmed;
      const qIdx = search.indexOf('?');
      if (qIdx >= 0) {
        search = search.slice(qIdx + 1);
      } else if (!search.includes('=')) {
        return null;
      }
      const hashIdx = search.indexOf('#');
      if (hashIdx >= 0) {
        search = search.slice(0, hashIdx);
      }
      if (!search) {
        return null;
      }
      if (
        search.indexOf('quality') < 0 &&
        search.indexOf('perfProfile') < 0 &&
        search.indexOf('perf_profile') < 0 &&
        search.indexOf('profile') < 0 &&
        search.indexOf('%') < 0
      ) {
        return null;
      }
      try {
        params = new URLSearchParams(search);
      } catch {
        return null;
      }
    } else {
      return null;
    }

    for (let i = 0; i < QUERY_PARAM_KEYS.length; i += 1) {
      const val = params.get(QUERY_PARAM_KEYS[i]);
      if (val !== null) {
        const normalized = normalizePresetName(val);
        if (normalized !== null) {
          return normalized;
        }
      }
    }
    return null;
  }

  function collectAdapterText(adapterInfo) {
    if (!adapterInfo) {
      return '';
    }
    if (typeof adapterInfo === 'string') {
      return adapterInfo;
    }
    if (typeof adapterInfo !== 'object') {
      return '';
    }
    let out = '';
    for (let i = 0; i < ADAPTER_TEXT_FIELDS.length; i += 1) {
      const val = adapterInfo[ADAPTER_TEXT_FIELDS[i]];
      if (typeof val === 'string') {
        const trimmed = val.trim();
        if (trimmed.length > 0) {
          out = out.length === 0 ? trimmed : `${out} ${trimmed}`;
        }
      }
    }
    return out;
  }

  /**
   * Inspect optional WebGPU `adapterInfo` safely for software/fallback or
   * low-power/integrated renderer hints without hardcoding proprietary names.
   *
   * @param {object | string | null | undefined} adapterInfo
   * @returns {{ isSoftwareAdapter: boolean, isLowPowerAdapter: boolean }}
   */
  function classifyAdapterInfo(adapterInfo) {
    if (!adapterInfo) {
      return DEFAULT_ADAPTER_CLASS;
    }

    const text = collectAdapterText(adapterInfo);
    const obj = typeof adapterInfo === 'object' ? adapterInfo : null;
    const lowerType = obj && typeof obj.type === 'string' ? obj.type.toLowerCase() : '';

    const isSoftwareAdapter = Boolean(
      (obj &&
        (obj.isFallbackAdapter === true ||
          obj.isSoftware === true ||
          obj.software === true ||
          lowerType === 'cpu' ||
          lowerType === 'software')) ||
        (text.length > 0 && SOFTWARE_ADAPTER_RE.test(text))
    );

    const isLowPowerAdapter = Boolean(
      !isSoftwareAdapter &&
        ((obj &&
          (obj.isIntegrated === true ||
            obj.integrated === true ||
            obj.lowPower === true ||
            obj.powerPreference === 'low-power' ||
            lowerType === 'integrated' ||
            lowerType === 'integrated-gpu' ||
            lowerType === 'low-power')) ||
          (text.length > 0 && LOW_POWER_ADAPTER_RE.test(text)))
    );

    return { isSoftwareAdapter, isLowPowerAdapter };
  }

  function parseFiniteNumeric(raw) {
    if (typeof raw === 'number') {
      return Number.isFinite(raw) ? raw : null;
    }
    if (typeof raw === 'string') {
      const trimmed = raw.trim();
      if (trimmed.length === 0) {
        return null;
      }
      const num = Number(trimmed);
      return Number.isFinite(num) ? num : null;
    }
    return null;
  }

  function sanitizePositiveNumber(value) {
    const num = parseFiniteNumeric(value);
    if (num === null || num <= 0) {
      return null;
    }
    return num;
  }

  /**
   * Compute the exact physical pixel dimensions of the user's display
   * (`screenWidth * devicePixelRatio` by `screenHeight * devicePixelRatio`),
   * optionally clamped to WebGPU `maxTextureDimension2D`.
   *
   * Returns `null` when valid positive display dimensions are not provided.
   *
   * @param {{
   *   screenWidth?: number,
   *   screenHeight?: number,
   *   devicePixelRatio?: number,
   *   dpr?: number,
   *   maxTextureDimension2D?: number | null,
   *   screen?: { width?: number, height?: number } | null,
   * }} [options]
   * @returns {Readonly<{
   *   width: number,
   *   height: number,
   *   maxDisplayWidth: number,
   *   maxDisplayHeight: number,
   *   screenWidth: number,
   *   screenHeight: number,
   *   devicePixelRatio: number,
   *   maxTextureDimension2D: number | null,
   *   clampedToMaxTextureDimension: boolean,
   * }> | null}
   */
  function computeDisplayNativeBounds(options = {}) {
    if (!options || typeof options !== 'object') {
      return null;
    }

    const screenObj = options.screen && typeof options.screen === 'object' ? options.screen : null;
    const rawWidth =
      options.screenWidth !== undefined
        ? options.screenWidth
        : screenObj && screenObj.width !== undefined
          ? screenObj.width
          : null;
    const rawHeight =
      options.screenHeight !== undefined
        ? options.screenHeight
        : screenObj && screenObj.height !== undefined
          ? screenObj.height
          : null;

    const screenWidth = sanitizePositiveNumber(rawWidth);
    const screenHeight = sanitizePositiveNumber(rawHeight);
    if (screenWidth === null || screenHeight === null) {
      return null;
    }

    const rawDpr =
      options.devicePixelRatio !== undefined
        ? options.devicePixelRatio
        : options.dpr !== undefined
          ? options.dpr
          : 1;
    const parsedDpr = sanitizePositiveNumber(rawDpr);
    const devicePixelRatio = parsedDpr !== null ? parsedDpr : 1;

    const rawMaxDim =
      options.maxTextureDimension2D !== undefined
        ? options.maxTextureDimension2D
        : options.maxDimension;
    const parsedMaxDim = sanitizePositiveNumber(rawMaxDim);
    const flooredMaxDim = parsedMaxDim !== null ? Math.floor(parsedMaxDim) : null;
    const maxTextureDimension2D =
      flooredMaxDim !== null && Number.isSafeInteger(flooredMaxDim) && flooredMaxDim >= 1
        ? flooredMaxDim
        : null;

    const rawPhysicalWidth = screenWidth * devicePixelRatio;
    const rawPhysicalHeight = screenHeight * devicePixelRatio;
    if (!Number.isFinite(rawPhysicalWidth) || !Number.isFinite(rawPhysicalHeight)) {
      return null;
    }
    const physicalWidth = Math.max(1, Math.round(rawPhysicalWidth));
    const physicalHeight = Math.max(1, Math.round(rawPhysicalHeight));
    if (!Number.isSafeInteger(physicalWidth) || !Number.isSafeInteger(physicalHeight)) {
      return null;
    }

    let width = physicalWidth;
    let height = physicalHeight;
    let clampedToMaxTextureDimension = false;

    if (maxTextureDimension2D !== null) {
      if (width > maxTextureDimension2D) {
        width = maxTextureDimension2D;
        clampedToMaxTextureDimension = true;
      }
      if (height > maxTextureDimension2D) {
        height = maxTextureDimension2D;
        clampedToMaxTextureDimension = true;
      }
    }

    return Object.freeze({
      width,
      height,
      maxDisplayWidth: width,
      maxDisplayHeight: height,
      screenWidth,
      screenHeight,
      devicePixelRatio,
      maxTextureDimension2D,
      clampedToMaxTextureDimension,
    });
  }

  function sanitizeOverrideValue(raw, type, max = undefined) {
    if (raw === undefined || raw === null) {
      return null;
    }
    if (type === 'boolean') {
      return typeof raw === 'boolean' ? raw : null;
    }
    const num = parseFiniteNumeric(raw);
    if (num === null) {
      return null;
    }
    if (type === 'positiveInt') {
      const floored = Math.floor(num);
      if (!Number.isSafeInteger(floored) || floored < 1) {
        return null;
      }
      return max !== undefined && floored > max ? max : floored;
    }
    if (type === 'nonNegativeInt') {
      const floored = Math.floor(num);
      if (!Number.isSafeInteger(floored) || floored < 0) {
        return null;
      }
      return max !== undefined && floored > max ? max : floored;
    }
    if (type === 'unitRatio') {
      if (num <= 0 || num > 1) {
        return null;
      }
      return num;
    }
    if (type === 'positiveFloat') {
      return num > 0 ? num : null;
    }
    return null;
  }

  function resolveHardwareSignals(opts) {
    const isNodeRuntime =
      typeof process !== 'undefined' &&
      Boolean(process.versions && process.versions.node) &&
      typeof window === 'undefined';
    const hasExplicitNavigator = opts.navigator !== undefined;
    const nav = hasExplicitNavigator
      ? opts.navigator
      : typeof navigator !== 'undefined' && navigator !== null
        ? navigator
        : null;

    const hasExplicitDeviceMemory = opts.deviceMemoryGb !== undefined;
    const hasExplicitConcurrency = opts.hardwareConcurrency !== undefined;
    const hasExplicitLimits = opts.adapterLimits !== undefined && opts.adapterLimits !== null;
    const hasExplicitAdapterInfo = opts.adapterInfo !== undefined && opts.adapterInfo !== null;
    const hasAnyExplicitHardware =
      hasExplicitDeviceMemory ||
      hasExplicitConcurrency ||
      hasExplicitLimits ||
      hasExplicitAdapterInfo;

    const allowNavigatorRead =
      nav !== null &&
      opts.useNavigator !== false &&
      (hasExplicitNavigator || !isNodeRuntime || !hasAnyExplicitHardware);

    const rawDeviceMemory = hasExplicitDeviceMemory
      ? opts.deviceMemoryGb
      : allowNavigatorRead
        ? nav.deviceMemory
        : null;

    const rawConcurrency = hasExplicitConcurrency
      ? opts.hardwareConcurrency
      : allowNavigatorRead
        ? nav.hardwareConcurrency
        : null;

    const deviceMemoryGb = sanitizePositiveNumber(rawDeviceMemory);
    const hardwareConcurrency = sanitizePositiveNumber(rawConcurrency);

    const limits =
      opts.adapterLimits && typeof opts.adapterLimits === 'object' ? opts.adapterLimits : null;
    const maxBufferSize = limits ? sanitizePositiveNumber(limits.maxBufferSize) : null;
    const maxStorageBufferBindingSize = limits
      ? sanitizePositiveNumber(limits.maxStorageBufferBindingSize)
      : null;
    const maxTextureDimension2D = limits
      ? sanitizePositiveNumber(limits.maxTextureDimension2D)
      : null;

    const adapterClass = classifyAdapterInfo(opts.adapterInfo);

    return Object.freeze({
      deviceMemoryGb,
      hardwareConcurrency,
      maxBufferSize,
      maxStorageBufferBindingSize,
      maxTextureDimension2D,
      isSoftwareAdapter: adapterClass.isSoftwareAdapter,
      isLowPowerAdapter: adapterClass.isLowPowerAdapter,
    });
  }

  function detectAutoPreset(hw) {
    let lowReasons = null;
    if (hw.deviceMemoryGb !== null && hw.deviceMemoryGb <= AUTO_THRESHOLDS.lowMaxDeviceMemoryGb) {
      lowReasons = [`deviceMemoryGb<=${AUTO_THRESHOLDS.lowMaxDeviceMemoryGb}`];
    }
    if (
      hw.hardwareConcurrency !== null &&
      hw.hardwareConcurrency <= AUTO_THRESHOLDS.lowMaxHardwareConcurrency
    ) {
      const reason = `hardwareConcurrency<=${AUTO_THRESHOLDS.lowMaxHardwareConcurrency}`;
      if (lowReasons === null) lowReasons = [reason];
      else lowReasons.push(reason);
    }
    if (hw.isSoftwareAdapter) {
      if (lowReasons === null) lowReasons = ['softwareAdapter'];
      else lowReasons.push('softwareAdapter');
    }
    if (hw.maxBufferSize !== null && hw.maxBufferSize <= AUTO_THRESHOLDS.lowMaxBufferSizeBytes) {
      if (lowReasons === null) lowReasons = ['maxBufferSize<=256MiB'];
      else lowReasons.push('maxBufferSize<=256MiB');
    }
    if (
      hw.maxTextureDimension2D !== null &&
      hw.maxTextureDimension2D <= AUTO_THRESHOLDS.lowMaxTextureDimension2D
    ) {
      const reason = `maxTextureDimension2D<=${AUTO_THRESHOLDS.lowMaxTextureDimension2D}`;
      if (lowReasons === null) lowReasons = [reason];
      else lowReasons.push(reason);
    }
    if (lowReasons !== null) {
      return { preset: 'low', reasons: Object.freeze(lowReasons) };
    }

    // Chromium caps navigator.deviceMemory at 8 GiB on all 8/16/32/64/128 GB desktops
    // for fingerprinting privacy. When deviceMemoryGb === 8 and other hardware signals
    // (CPU cores, WebGPU limits, adapter class) are available, let those signals decide
    // between 'balanced' and 'high' rather than penalizing high-spec Chrome desktops.
    const isPrivacyCappedDeviceMemory =
      hw.deviceMemoryGb === AUTO_THRESHOLDS.deviceMemoryPrivacyCapGb;
    const hasNonMemorySignal =
      hw.hardwareConcurrency !== null ||
      hw.maxBufferSize !== null ||
      hw.maxStorageBufferBindingSize !== null ||
      hw.maxTextureDimension2D !== null;

    let balancedReasons = null;
    if (
      hw.deviceMemoryGb !== null &&
      hw.deviceMemoryGb <= AUTO_THRESHOLDS.balancedMaxDeviceMemoryGb &&
      !(isPrivacyCappedDeviceMemory && hasNonMemorySignal)
    ) {
      balancedReasons = [
        isPrivacyCappedDeviceMemory
          ? 'deviceMemoryGb==8:privacyCapFallback'
          : `deviceMemoryGb<=${AUTO_THRESHOLDS.balancedMaxDeviceMemoryGb}`,
      ];
    }
    if (
      hw.hardwareConcurrency !== null &&
      hw.hardwareConcurrency <= AUTO_THRESHOLDS.balancedMaxHardwareConcurrency
    ) {
      const reason = `hardwareConcurrency<=${AUTO_THRESHOLDS.balancedMaxHardwareConcurrency}`;
      if (balancedReasons === null) balancedReasons = [reason];
      else balancedReasons.push(reason);
    }
    if (
      hw.maxBufferSize !== null &&
      hw.maxBufferSize <= AUTO_THRESHOLDS.balancedMaxBufferSizeBytes
    ) {
      if (balancedReasons === null) balancedReasons = ['maxBufferSize<=1GiB'];
      else balancedReasons.push('maxBufferSize<=1GiB');
    }
    if (hw.isLowPowerAdapter) {
      if (balancedReasons === null) balancedReasons = ['lowPowerAdapter'];
      else balancedReasons.push('lowPowerAdapter');
    }
    if (balancedReasons !== null) {
      return { preset: 'balanced', reasons: Object.freeze(balancedReasons) };
    }

    const hasAnySignal = hw.deviceMemoryGb !== null || hasNonMemorySignal;

    if (!hasAnySignal) {
      return { preset: 'balanced', reasons: NO_HW_REASONS };
    }

    return { preset: 'high', reasons: HIGH_SPEC_REASONS };
  }

  /**
   * Resolve a hardware-adaptive performance profile (`low`, `balanced`, or `high`)
   * from an explicit preset, URL query string, hardware/WebGPU adapter signals,
   * and optional per-field numeric overrides.
   *
   * @param {string | object | null | undefined} [options]
   * @returns {Readonly<object>}
   */
  function resolvePerfProfile(options = EMPTY_OPTS) {
    let opts = EMPTY_OPTS;
    let rawPreset;
    let queryInput;
    let hasObjectOpts = false;

    if (typeof options === 'string') {
      const trimmed = options.trim();
      if (trimmed.indexOf('=') >= 0 || trimmed.startsWith('?')) {
        queryInput = trimmed;
      } else {
        rawPreset = trimmed;
      }
    } else if (options && typeof options === 'object') {
      opts = options;
      hasObjectOpts = opts !== EMPTY_OPTS;
      rawPreset =
        opts.preset !== undefined
          ? opts.preset
          : opts.profile !== undefined
            ? opts.profile
            : opts.name !== undefined
              ? opts.name
              : undefined;
      queryInput =
        opts.queryString !== undefined
          ? opts.queryString
          : opts.query !== undefined
            ? opts.query
            : opts.search;
    }

    const normalizedExplicitPreset = normalizePresetName(rawPreset);
    const queryPreset = queryInput !== undefined ? parsePerfProfileFromQuery(queryInput) : null;
    const hardware = resolveHardwareSignals(opts);

    let resolvedPreset;
    let source;
    let reasons;
    let requestedPreset = normalizedExplicitPreset || queryPreset || 'auto';

    if (isConcretePreset(normalizedExplicitPreset)) {
      resolvedPreset = normalizedExplicitPreset;
      source = 'explicit';
      reasons = EXPLICIT_REASONS[resolvedPreset];
      requestedPreset = resolvedPreset;
    } else if (isConcretePreset(queryPreset)) {
      resolvedPreset = queryPreset;
      source = 'query';
      reasons = QUERY_REASONS[resolvedPreset];
      requestedPreset = queryPreset;
    } else {
      const detected = detectAutoPreset(hardware);
      resolvedPreset = detected.preset;
      source = 'auto';
      reasons = detected.reasons;
      requestedPreset = 'auto';
    }

    const base = PERF_PROFILES[resolvedPreset];
    const resolved = {
      name: resolvedPreset,
      preset: resolvedPreset,
      requestedPreset,
      source,
      rtPoolMaxBytes: base.rtPoolMaxBytes,
      rtPoolMaxIdleFrames: base.rtPoolMaxIdleFrames,
      vramBudgetBytes: base.vramBudgetBytes,
      vramReclaimTriggerRatio: base.vramReclaimTriggerRatio,
      vramReclaimTargetRatio: base.vramReclaimTargetRatio,
      gcDeferFrames: base.gcDeferFrames,
      ioSlabCacheBytes: base.ioSlabCacheBytes,
      ioMaxConcurrentLanes: base.ioMaxConcurrentLanes,
      textureMipCap: base.textureMipCap,
      dprCap: base.dprCap,
      preserveFullQuality: base.preserveFullQuality,
      clampToDisplayResolution: base.clampToDisplayResolution,
      clampToDisplayNative: base.clampToDisplayNative,
      prewarmMaxInFlight: base.prewarmMaxInFlight,
      shaderCompileConcurrency: base.shaderCompileConcurrency,
    };

    let overridesApplied = null;
    if (hasObjectOpts) {
      const nestedOverrides =
        opts.overrides && typeof opts.overrides === 'object' ? opts.overrides : null;

      for (let i = 0; i < OVERRIDE_FIELD_ALIASES.length; i += 1) {
        const spec = OVERRIDE_FIELD_ALIASES[i];
        const keys = spec.keys;
        let foundRaw = undefined;
        for (let j = 0; j < keys.length; j += 1) {
          const key = keys[j];
          if (nestedOverrides !== null && nestedOverrides[key] !== undefined) {
            foundRaw = nestedOverrides[key];
            break;
          }
          if (opts[key] !== undefined) {
            foundRaw = opts[key];
            break;
          }
        }
        if (foundRaw !== undefined) {
          const sanitized = sanitizeOverrideValue(foundRaw, spec.type, spec.max);
          if (sanitized !== null && sanitized !== resolved[spec.field]) {
            resolved[spec.field] = sanitized;
            if (overridesApplied === null) {
              overridesApplied = [spec.field];
            } else {
              overridesApplied.push(spec.field);
            }
          }
        }
      }

      // Keep reclaim target ratio <= trigger ratio so hysteresis stays well-ordered.
      if (resolved.vramReclaimTargetRatio > resolved.vramReclaimTriggerRatio) {
        resolved.vramReclaimTargetRatio = resolved.vramReclaimTriggerRatio;
      }
    }

    const displayNativeBounds =
      hasObjectOpts &&
      (opts.screenWidth !== undefined || opts.screenHeight !== undefined || opts.screen !== undefined)
        ? computeDisplayNativeBounds({
            screenWidth: opts.screenWidth,
            screenHeight: opts.screenHeight,
            devicePixelRatio:
              opts.devicePixelRatio !== undefined ? opts.devicePixelRatio : opts.dpr,
            screen: opts.screen,
            maxTextureDimension2D:
              opts.maxTextureDimension2D !== undefined
                ? opts.maxTextureDimension2D
                : hardware.maxTextureDimension2D,
          })
        : null;

    resolved.displayNativeBounds = displayNativeBounds;
    resolved.reasons = reasons;
    resolved.hardware = hardware;
    resolved.overridesApplied =
      overridesApplied !== null ? Object.freeze(overridesApplied) : EMPTY_ARRAY;

    const frozen = Object.freeze(resolved);
    if (RESOLVED_PROFILES !== null) {
      RESOLVED_PROFILES.add(frozen);
    }
    return frozen;
  }

  /**
   * Resolve a preset name (`'low' | 'balanced' | 'high' | 'auto'`), query string,
   * options object, or already-resolved profile object for worker `applyPerfProfile()`.
   * Throws `TypeError` for null/undefined or non-string/non-object inputs.
   *
   * @param {string | object} profileOrName
   * @returns {Readonly<object>}
   */
  function coercePerfProfile(profileOrName) {
    if (typeof profileOrName === 'string') {
      const normalized = normalizePresetName(profileOrName);
      if (normalized !== null) {
        return resolvePerfProfile(normalized);
      }
      const fromQuery = parsePerfProfileFromQuery(profileOrName);
      if (fromQuery !== null) {
        return resolvePerfProfile(fromQuery);
      }
      throw new RangeError(
        `Unknown performance profile "${profileOrName}" (expected one of ${VALID_PRESET_INPUTS.join(', ')})`
      );
    }
    if (profileOrName && typeof profileOrName === 'object') {
      if (RESOLVED_PROFILES !== null && RESOLVED_PROFILES.has(profileOrName)) {
        return profileOrName;
      }
      return resolvePerfProfile(profileOrName);
    }
    throw new TypeError(
      'Performance profile must be a preset name ("low" | "balanced" | "high" | "auto") or profile object'
    );
  }

  const exportedApi = Object.freeze({
    MiB,
    GiB,
    PERF_PROFILE_NAMES,
    VALID_PRESET_INPUTS,
    AUTO_THRESHOLDS,
    PERF_PROFILES,
    normalizePresetName,
    parsePerfProfileFromQuery,
    classifyAdapterInfo,
    computeDisplayNativeBounds,
    resolvePerfProfile,
    coercePerfProfile,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6PerfProfile = exportedApi;
  } else if (root) {
    root.PlayGta6PerfProfile = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
