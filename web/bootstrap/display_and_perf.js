// Display-native bounds, viewport metrics, hardware-adaptive perf profile
// resolution, worker init payload builders, and live resize/display-bounds
// controller extracted from web/app_bootstrap.js.
// Pure ES module compatible with Browser and Node.js.

import '../workers/perf_profile.js';
import {
  DEFAULT_VIEWPORT_HEIGHT,
  DEFAULT_VIEWPORT_WIDTH,
  isEventTargetLike,
  isPositiveFinite,
  pickBootUrl,
} from './config_and_urls.js';

export const DEFAULT_MAX_DEVICE_PIXEL_RATIO = 2;

export function resolveViewportMetrics(canvas, windowObj, overrides = {}) {
  const maxDpr = isPositiveFinite(overrides.maxDevicePixelRatio)
    ? overrides.maxDevicePixelRatio
    : DEFAULT_MAX_DEVICE_PIXEL_RATIO;
  const dpr = isPositiveFinite(overrides.devicePixelRatio)
    ? overrides.devicePixelRatio
    : isPositiveFinite(windowObj && windowObj.devicePixelRatio)
      ? Math.min(windowObj.devicePixelRatio, maxDpr)
      : 1;

  const isHtmlDefaultCanvasSize = Boolean(
    canvas &&
      !isPositiveFinite(canvas.clientWidth) &&
      !isPositiveFinite(canvas.clientHeight) &&
      canvas.width === 300 &&
      canvas.height === 150
  );

  const width = isPositiveFinite(overrides.width)
    ? overrides.width
    : isPositiveFinite(canvas && canvas.clientWidth)
      ? canvas.clientWidth
      : !isHtmlDefaultCanvasSize && isPositiveFinite(canvas && canvas.width)
        ? canvas.width
        : isPositiveFinite(windowObj && windowObj.innerWidth)
          ? windowObj.innerWidth
          : isPositiveFinite(canvas && canvas.width)
            ? canvas.width
            : DEFAULT_VIEWPORT_WIDTH;

  const height = isPositiveFinite(overrides.height)
    ? overrides.height
    : isPositiveFinite(canvas && canvas.clientHeight)
      ? canvas.clientHeight
      : !isHtmlDefaultCanvasSize && isPositiveFinite(canvas && canvas.height)
        ? canvas.height
        : isPositiveFinite(windowObj && windowObj.innerHeight)
          ? windowObj.innerHeight
          : isPositiveFinite(canvas && canvas.height)
            ? canvas.height
            : DEFAULT_VIEWPORT_HEIGHT;

  return { width, height, dpr };
}

export function resolvePerfProfileApi(options = null, windowObj = null) {
  if (
    options &&
    typeof options === 'object' &&
    options.perfProfileApi &&
    typeof options.perfProfileApi.resolvePerfProfile === 'function'
  ) {
    return options.perfProfileApi;
  }
  if (
    windowObj &&
    typeof windowObj === 'object' &&
    windowObj.PlayGta6PerfProfile &&
    typeof windowObj.PlayGta6PerfProfile.resolvePerfProfile === 'function'
  ) {
    return windowObj.PlayGta6PerfProfile;
  }
  if (
    typeof globalThis !== 'undefined' &&
    globalThis.PlayGta6PerfProfile &&
    typeof globalThis.PlayGta6PerfProfile.resolvePerfProfile === 'function'
  ) {
    return globalThis.PlayGta6PerfProfile;
  }
  return null;
}

export function cloneDisplayBounds(bounds) {
  if (!bounds || typeof bounds !== 'object') {
    return null;
  }
  return Object.freeze({
    width: bounds.width,
    height: bounds.height,
    maxDisplayWidth: bounds.maxDisplayWidth,
    maxDisplayHeight: bounds.maxDisplayHeight,
    screenWidth: bounds.screenWidth,
    screenHeight: bounds.screenHeight,
    devicePixelRatio: bounds.devicePixelRatio,
    maxTextureDimension2D:
      bounds.maxTextureDimension2D !== undefined ? bounds.maxTextureDimension2D : null,
    clampedToMaxTextureDimension: Boolean(bounds.clampedToMaxTextureDimension),
  });
}

export function displayBoundsKey(bounds) {
  if (!bounds || typeof bounds !== 'object') {
    return '';
  }
  return `${bounds.maxDisplayWidth}x${bounds.maxDisplayHeight}@${bounds.devicePixelRatio}:${bounds.screenWidth}x${bounds.screenHeight}`;
}

/**
 * Safely resolves display-native physical pixel bounds from `window.screen` and
 * `window.devicePixelRatio` (with safe guards when `window`/`screen` are absent in Node/worker tests).
 *
 * @param {object} [params]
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
export function resolveDisplayBounds(params = {}) {
  if (!params || typeof params !== 'object') {
    return null;
  }
  const windowObj =
    params.windowObj && typeof params.windowObj === 'object' ? params.windowObj : null;
  const screenObj =
    params.screenObj && typeof params.screenObj === 'object'
      ? params.screenObj
      : windowObj && windowObj.screen && typeof windowObj.screen === 'object'
        ? windowObj.screen
        : null;
  const api = resolvePerfProfileApi(params, windowObj);

  const explicit = params.displayBounds;
  if (explicit === null) {
    return null;
  }

  let screenWidth = null;
  let screenHeight = null;
  let dpr = null;
  let maxTextureDimension2D = isPositiveFinite(params.maxTextureDimension2D)
    ? Math.floor(params.maxTextureDimension2D)
    : null;

  if (explicit && typeof explicit === 'object') {
    if (isPositiveFinite(explicit.maxTextureDimension2D)) {
      maxTextureDimension2D = Math.floor(explicit.maxTextureDimension2D);
    }
    if (isPositiveFinite(explicit.maxDisplayWidth) && isPositiveFinite(explicit.maxDisplayHeight)) {
      const explicitDpr = isPositiveFinite(explicit.devicePixelRatio)
        ? explicit.devicePixelRatio
        : isPositiveFinite(explicit.dpr)
          ? explicit.dpr
          : 1;
      const maxW = Math.max(1, Math.round(explicit.maxDisplayWidth));
      const maxH = Math.max(1, Math.round(explicit.maxDisplayHeight));
      const sw = isPositiveFinite(explicit.screenWidth)
        ? explicit.screenWidth
        : Math.max(1, Math.round(maxW / explicitDpr));
      const sh = isPositiveFinite(explicit.screenHeight)
        ? explicit.screenHeight
        : Math.max(1, Math.round(maxH / explicitDpr));
      let width = maxW;
      let height = maxH;
      let clampedToMaxTextureDimension = Boolean(explicit.clampedToMaxTextureDimension);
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
        screenWidth: sw,
        screenHeight: sh,
        devicePixelRatio: explicitDpr,
        maxTextureDimension2D,
        clampedToMaxTextureDimension,
      });
    }
    if (isPositiveFinite(explicit.screenWidth) && isPositiveFinite(explicit.screenHeight)) {
      screenWidth = explicit.screenWidth;
      screenHeight = explicit.screenHeight;
      dpr = isPositiveFinite(explicit.devicePixelRatio)
        ? explicit.devicePixelRatio
        : isPositiveFinite(explicit.dpr)
          ? explicit.dpr
          : null;
    } else if (isPositiveFinite(explicit.width) && isPositiveFinite(explicit.height)) {
      screenWidth = explicit.width;
      screenHeight = explicit.height;
      dpr = isPositiveFinite(explicit.devicePixelRatio)
        ? explicit.devicePixelRatio
        : isPositiveFinite(explicit.dpr)
          ? explicit.dpr
          : 1;
    }
  }

  if (screenWidth === null || screenHeight === null) {
    const rawW =
      params.screenWidth !== undefined
        ? params.screenWidth
        : screenObj && screenObj.width !== undefined
          ? screenObj.width
          : null;
    const rawH =
      params.screenHeight !== undefined
        ? params.screenHeight
        : screenObj && screenObj.height !== undefined
          ? screenObj.height
          : null;
    if (isPositiveFinite(rawW) && isPositiveFinite(rawH)) {
      screenWidth = rawW;
      screenHeight = rawH;
    }
  }

  if (screenWidth === null || screenHeight === null) {
    return null;
  }

  if (dpr === null) {
    const rawDpr =
      params.devicePixelRatio !== undefined
        ? params.devicePixelRatio
        : windowObj && isPositiveFinite(windowObj.devicePixelRatio)
          ? windowObj.devicePixelRatio
          : 1;
    dpr = isPositiveFinite(rawDpr) ? rawDpr : 1;
  }

  if (api && typeof api.computeDisplayNativeBounds === 'function') {
    const computed = api.computeDisplayNativeBounds({
      screenWidth,
      screenHeight,
      devicePixelRatio: dpr,
      maxTextureDimension2D,
    });
    return cloneDisplayBounds(computed);
  }

  let width = Math.max(1, Math.round(screenWidth * dpr));
  let height = Math.max(1, Math.round(screenHeight * dpr));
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
    devicePixelRatio: dpr,
    maxTextureDimension2D,
    clampedToMaxTextureDimension,
  });
}

export function toCloneablePerfProfile(profile, displayBounds = null) {
  if (!profile || typeof profile !== 'object') {
    return null;
  }
  const cleanDisplayBounds = cloneDisplayBounds(
    displayBounds !== undefined ? displayBounds : profile.displayNativeBounds || null
  );
  const cleanHardware =
    profile.hardware && typeof profile.hardware === 'object'
      ? Object.freeze({
          deviceMemoryGb: profile.hardware.deviceMemoryGb ?? null,
          hardwareConcurrency: profile.hardware.hardwareConcurrency ?? null,
          maxBufferSize: profile.hardware.maxBufferSize ?? null,
          maxStorageBufferBindingSize: profile.hardware.maxStorageBufferBindingSize ?? null,
          maxTextureDimension2D: profile.hardware.maxTextureDimension2D ?? null,
          isSoftwareAdapter: Boolean(profile.hardware.isSoftwareAdapter),
          isLowPowerAdapter: Boolean(profile.hardware.isLowPowerAdapter),
        })
      : null;

  return Object.freeze({
    name: typeof profile.name === 'string' ? profile.name : 'balanced',
    preset: typeof profile.preset === 'string' ? profile.preset : profile.name || 'balanced',
    requestedPreset:
      typeof profile.requestedPreset === 'string' ? profile.requestedPreset : 'auto',
    source: typeof profile.source === 'string' ? profile.source : 'auto',
    rtPoolMaxBytes: profile.rtPoolMaxBytes,
    rtPoolMaxIdleFrames: profile.rtPoolMaxIdleFrames,
    vramBudgetBytes: profile.vramBudgetBytes,
    vramReclaimTriggerRatio: profile.vramReclaimTriggerRatio,
    vramReclaimTargetRatio: profile.vramReclaimTargetRatio,
    gcDeferFrames: profile.gcDeferFrames,
    ioSlabCacheBytes: profile.ioSlabCacheBytes,
    ioMaxConcurrentLanes: profile.ioMaxConcurrentLanes,
    // Always preserve full visual quality (lossless textureMipCap: 0).
    textureMipCap: 0,
    dprCap: profile.dprCap ?? null,
    preserveFullQuality: true,
    clampToDisplayResolution: profile.clampToDisplayResolution !== false,
    clampToDisplayNative: profile.clampToDisplayNative !== false,
    prewarmMaxInFlight: profile.prewarmMaxInFlight,
    shaderCompileConcurrency: profile.shaderCompileConcurrency,
    displayNativeBounds: cleanDisplayBounds,
    reasons: Object.freeze(Array.isArray(profile.reasons) ? profile.reasons.slice() : []),
    hardware: cleanHardware,
    overridesApplied: Object.freeze(
      Array.isArray(profile.overridesApplied) ? profile.overridesApplied.slice() : []
    ),
  });
}

/**
 * Resolves the hardware-adaptive, full-visual-quality (`textureMipCap: 0`) performance profile
 * and display-native physical pixel bounds safely across browsers and headless Node environments.
 *
 * @param {object} [params]
 * @returns {Readonly<{ perfProfile: Readonly<object>, displayBounds: Readonly<object> | null }>}
 */
export function resolveBootstrapPerfProfile(params = {}) {
  const opts = params && typeof params === 'object' ? params : {};
  const bootstrapOpts =
    opts.options && typeof opts.options === 'object' ? opts.options : opts;
  const windowObj =
    opts.windowObj !== undefined
      ? opts.windowObj
      : typeof window !== 'undefined'
        ? window
        : null;
  const navigatorObj =
    opts.navigatorObj !== undefined
      ? opts.navigatorObj
      : windowObj && windowObj.navigator
        ? windowObj.navigator
        : null;
  const urlSearch =
    opts.urlSearch !== undefined
      ? opts.urlSearch
      : windowObj && windowObj.location
        ? typeof windowObj.location.search === 'string'
          ? windowObj.location.search
          : typeof windowObj.location.href === 'string'
            ? windowObj.location.href
            : ''
        : '';

  const api = resolvePerfProfileApi(opts.perfProfileApi ? opts : bootstrapOpts, windowObj);
  const displayBounds = resolveDisplayBounds({
    windowObj,
    screenObj: opts.screenObj ?? bootstrapOpts.screenObj,
    screenWidth: opts.screenWidth ?? bootstrapOpts.screenWidth,
    screenHeight: opts.screenHeight ?? bootstrapOpts.screenHeight,
    devicePixelRatio: opts.devicePixelRatio ?? bootstrapOpts.devicePixelRatio,
    maxTextureDimension2D: opts.maxTextureDimension2D ?? bootstrapOpts.maxTextureDimension2D,
    displayBounds:
      opts.displayBounds !== undefined ? opts.displayBounds : bootstrapOpts.displayBounds,
    perfProfileApi: api,
  });

  const explicitProfile =
    opts.perfProfile !== undefined ? opts.perfProfile : bootstrapOpts.perfProfile;
  const resolveInput = {
    queryString: urlSearch,
    useNavigator: Boolean(navigatorObj && typeof navigatorObj === 'object'),
    navigator: navigatorObj && typeof navigatorObj === 'object' ? navigatorObj : null,
  };

  if (navigatorObj && typeof navigatorObj === 'object') {
    if (isPositiveFinite(navigatorObj.deviceMemory)) {
      resolveInput.deviceMemoryGb = navigatorObj.deviceMemory;
    }
    if (isPositiveFinite(navigatorObj.hardwareConcurrency)) {
      resolveInput.hardwareConcurrency = navigatorObj.hardwareConcurrency;
    }
  }
  if (isPositiveFinite(bootstrapOpts.deviceMemoryGb)) {
    resolveInput.deviceMemoryGb = bootstrapOpts.deviceMemoryGb;
  }
  if (isPositiveFinite(bootstrapOpts.hardwareConcurrency)) {
    resolveInput.hardwareConcurrency = bootstrapOpts.hardwareConcurrency;
  }
  if (bootstrapOpts.adapterInfo !== undefined) {
    resolveInput.adapterInfo = bootstrapOpts.adapterInfo;
  }
  if (bootstrapOpts.adapterLimits !== undefined) {
    resolveInput.adapterLimits = bootstrapOpts.adapterLimits;
  }
  if (displayBounds) {
    resolveInput.screenWidth = displayBounds.screenWidth;
    resolveInput.screenHeight = displayBounds.screenHeight;
    resolveInput.devicePixelRatio = displayBounds.devicePixelRatio;
    if (displayBounds.maxTextureDimension2D !== null) {
      resolveInput.maxTextureDimension2D = displayBounds.maxTextureDimension2D;
    }
  }

  if (typeof explicitProfile === 'string') {
    resolveInput.preset = explicitProfile;
  } else if (explicitProfile && typeof explicitProfile === 'object') {
    if (typeof explicitProfile.preset === 'string') {
      resolveInput.preset = explicitProfile.preset;
    } else if (typeof explicitProfile.name === 'string') {
      resolveInput.preset = explicitProfile.name;
    }
    resolveInput.overrides = {
      ...explicitProfile,
      textureMipCap: 0,
      preserveFullQuality: true,
    };
  } else if (typeof bootstrapOpts.quality === 'string') {
    resolveInput.preset = bootstrapOpts.quality;
  }

  let resolvedRaw = null;
  if (api && typeof api.resolvePerfProfile === 'function') {
    resolvedRaw = api.resolvePerfProfile(resolveInput);
  } else {
    const MiB = 1024 * 1024;
    resolvedRaw = {
      name: 'balanced',
      preset: 'balanced',
      requestedPreset: 'auto',
      source: 'auto',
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
      displayNativeBounds: displayBounds,
      reasons: ['fallback:balanced'],
      hardware: null,
      overridesApplied: [],
    };
  }

  const finalBounds = displayBounds || cloneDisplayBounds(resolvedRaw.displayNativeBounds || null);
  const perfProfile = toCloneablePerfProfile(resolvedRaw, finalBounds);
  return Object.freeze({ perfProfile, displayBounds: finalBounds });
}

/**
 * Builds structured-clone-safe worker init fields for `ioWorker` and `gpuWorker` from a
 * resolved `perfProfile` and optional `displayBounds`.
 */
export function buildWorkerPerfInitPayloads(
  perfProfile,
  displayBounds = null,
  extraOptions = null
) {
  const cleanBounds = cloneDisplayBounds(
    displayBounds !== undefined && displayBounds !== null
      ? displayBounds
      : perfProfile && perfProfile.displayNativeBounds
        ? perfProfile.displayNativeBounds
        : null
  );
  const cleanProfile = toCloneablePerfProfile(perfProfile, cleanBounds);
  const opts = extraOptions && typeof extraOptions === 'object' ? extraOptions : null;
  const wgslSubgroupsPackUrl = pickBootUrl(
    opts && opts.wgslSubgroupsPackUrl,
    opts && opts.subgroupsShaderPackUrl,
    opts && opts.subgroupsPackUrl,
    opts && opts.wgslSubgroupsPack,
    perfProfile && perfProfile.wgslSubgroupsPackUrl
  );
  const hasPreferSubgroups = Boolean(opts && typeof opts.preferSubgroups === 'boolean');
  return Object.freeze({
    ioWorker: Object.freeze({
      ...(cleanProfile ? { perfProfile: cleanProfile } : {}),
    }),
    gpuWorker: Object.freeze({
      ...(cleanProfile ? { perfProfile: cleanProfile } : {}),
      ...(cleanBounds ? { displayBounds: cleanBounds } : {}),
      ...(wgslSubgroupsPackUrl ? { wgslSubgroupsPackUrl } : {}),
      ...(hasPreferSubgroups ? { preferSubgroups: opts.preferSubgroups } : {}),
    }),
  });
}

/**
 * Creates the live display-bounds, perf-profile, and viewport resize controller
 * for a `bootstrapPlayGta6App` instance.
 */
export function createDisplayAndPerfController({
  options,
  windowObj,
  navigatorObj,
  externalIoWorker,
  externalGpuWorker,
  maxDevicePixelRatio,
  state,
}) {
  function notifyWorkersDisplayBounds(nextBounds) {
    const key = displayBoundsKey(nextBounds);
    if (key === state.lastSentDisplayBoundsKey) {
      return false;
    }
    state.lastSentDisplayBoundsKey = key;
    const msg = {
      type: 'set-display-bounds',
      displayBounds: nextBounds,
    };
    let posted = false;
    const loaderWorker =
      state.activeWasmHandle &&
      state.activeWasmHandle.worker &&
      typeof state.activeWasmHandle.worker.postMessage === 'function'
        ? state.activeWasmHandle.worker
        : null;
    if (loaderWorker) {
      try {
        loaderWorker.postMessage(msg);
        posted = true;
      } catch {
        // Non-fatal display bounds forwarding error.
      }
    }
    if (externalGpuWorker && typeof externalGpuWorker.postMessage === 'function') {
      try {
        externalGpuWorker.postMessage(msg);
        posted = true;
      } catch {
        // Non-fatal external gpuWorker display bounds forwarding error.
      }
    }
    return posted;
  }

  function syncDisplayBoundsFromWindow(explicitDpr) {
    if (state.destroyed) {
      return false;
    }
    const nextBounds = resolveDisplayBounds({
      windowObj,
      screenObj: options.screenObj,
      devicePixelRatio: isPositiveFinite(windowObj && windowObj.devicePixelRatio)
        ? windowObj.devicePixelRatio
        : isPositiveFinite(explicitDpr)
          ? explicitDpr
          : undefined,
      maxTextureDimension2D: options.maxTextureDimension2D,
      displayBounds: options.displayBounds,
      perfProfileApi: options.perfProfileApi,
    });
    if (!nextBounds) {
      return false;
    }
    const prevKey = displayBoundsKey(state.activeDisplayBounds);
    const nextKey = displayBoundsKey(nextBounds);
    if (nextKey !== prevKey) {
      state.activeDisplayBounds = nextBounds;
      if (state.activePerfProfile) {
        state.activePerfProfile = toCloneablePerfProfile(
          state.activePerfProfile,
          state.activeDisplayBounds
        );
      }
    }
    if (nextKey !== prevKey || nextKey !== state.lastSentDisplayBoundsKey) {
      return notifyWorkersDisplayBounds(state.activeDisplayBounds);
    }
    return false;
  }

  function setPerfProfile(profileOrName) {
    if (state.destroyed) {
      return state.activePerfProfile;
    }
    const resolved = resolveBootstrapPerfProfile({
      options: {
        ...options,
        perfProfile: profileOrName,
      },
      windowObj,
      navigatorObj,
      urlSearch: '',
      displayBounds: state.activeDisplayBounds,
    });
    state.activePerfProfile = resolved.perfProfile;
    if (resolved.displayBounds) {
      state.activeDisplayBounds = resolved.displayBounds;
    }
    const msg = {
      type: 'apply-perf-profile',
      perfProfile: state.activePerfProfile,
    };
    const loaderWorker =
      state.activeWasmHandle &&
      state.activeWasmHandle.worker &&
      typeof state.activeWasmHandle.worker.postMessage === 'function'
        ? state.activeWasmHandle.worker
        : null;
    if (loaderWorker) {
      try {
        loaderWorker.postMessage(msg);
      } catch {
        // Non-fatal perf profile forwarding error.
      }
    }
    if (externalIoWorker && typeof externalIoWorker.postMessage === 'function') {
      try {
        externalIoWorker.postMessage(msg);
      } catch {
        // Non-fatal perf profile forwarding error.
      }
    }
    if (externalGpuWorker && typeof externalGpuWorker.postMessage === 'function') {
      try {
        externalGpuWorker.postMessage(msg);
      } catch {
        // Non-fatal perf profile forwarding error.
      }
    }
    return state.activePerfProfile;
  }

  function setDisplayBounds(boundsOrWidth, screenHeight, dpr) {
    if (state.destroyed) {
      return state.activeDisplayBounds;
    }
    let nextBounds = null;
    if (boundsOrWidth === null || boundsOrWidth === undefined) {
      nextBounds = null;
    } else if (typeof boundsOrWidth === 'object') {
      nextBounds = resolveDisplayBounds({
        windowObj,
        displayBounds: boundsOrWidth,
        maxTextureDimension2D: options.maxTextureDimension2D,
        perfProfileApi: options.perfProfileApi,
      });
    } else {
      nextBounds = resolveDisplayBounds({
        windowObj,
        screenWidth: boundsOrWidth,
        screenHeight,
        devicePixelRatio: dpr,
        maxTextureDimension2D: options.maxTextureDimension2D,
        perfProfileApi: options.perfProfileApi,
      });
    }
    state.activeDisplayBounds = nextBounds;
    if (state.activePerfProfile) {
      state.activePerfProfile = toCloneablePerfProfile(
        state.activePerfProfile,
        state.activeDisplayBounds
      );
    }
    notifyWorkersDisplayBounds(state.activeDisplayBounds);
    return state.activeDisplayBounds;
  }

  function resize(nextWidth, nextHeight, nextDpr) {
    if (state.destroyed) {
      return false;
    }
    if (!isPositiveFinite(nextWidth) || !isPositiveFinite(nextHeight)) {
      return false;
    }

    const resolvedDpr = isPositiveFinite(nextDpr)
      ? nextDpr
      : isPositiveFinite(windowObj && windowObj.devicePixelRatio)
        ? Math.min(windowObj.devicePixelRatio, maxDevicePixelRatio)
        : state.viewportDpr;

    state.viewportWidth = nextWidth;
    state.viewportHeight = nextHeight;
    state.viewportDpr = resolvedDpr;

    let handled = false;
    if (state.activeSmokeRunner && !state.activeSmokeRunner.destroyed) {
      handled = state.activeSmokeRunner.resize(nextWidth, nextHeight, resolvedDpr);
    } else if (state.activeWasmHandle) {
      handled = state.activeWasmHandle.resize(nextWidth, nextHeight, resolvedDpr);
    }
    syncDisplayBoundsFromWindow(isPositiveFinite(nextDpr) ? nextDpr : undefined);
    return handled;
  }

  let resizeListenerAttached = false;
  let canvasResizeObserver = null;

  const measureAndResizeViewport = () => {
    if (state.destroyed) return;
    const canvas = state.canvas;
    const w =
      isPositiveFinite(canvas && canvas.clientWidth)
        ? canvas.clientWidth
        : windowObj && windowObj.innerWidth;
    const h =
      isPositiveFinite(canvas && canvas.clientHeight)
        ? canvas.clientHeight
        : windowObj && windowObj.innerHeight;
    if (isPositiveFinite(w) && isPositiveFinite(h)) {
      resize(w, h);
    } else {
      syncDisplayBoundsFromWindow();
    }
  };

  const onWindowResize = () => {
    measureAndResizeViewport();
  };

  function attachResizeListeners() {
    if (state.destroyed) {
      return;
    }
    detachResizeListeners();
    if (options.autoResize !== false && isEventTargetLike(windowObj)) {
      windowObj.addEventListener('resize', onWindowResize, { passive: true });
      resizeListenerAttached = true;
    }

    const ResizeObserverCtor =
      (windowObj && typeof windowObj.ResizeObserver === 'function' && windowObj.ResizeObserver) ||
      (typeof globalThis !== 'undefined' && typeof globalThis.ResizeObserver === 'function'
        ? globalThis.ResizeObserver
        : null);
    if (
      options.autoResize !== false &&
      ResizeObserverCtor &&
      state.canvas &&
      typeof state.canvas === 'object'
    ) {
      try {
        canvasResizeObserver = new ResizeObserverCtor(onWindowResize);
        if (typeof canvasResizeObserver.observe === 'function') {
          canvasResizeObserver.observe(state.canvas);
        }
      } catch {
        canvasResizeObserver = null;
      }
    }
  }

  function detachResizeListeners() {
    if (canvasResizeObserver) {
      const observer = canvasResizeObserver;
      canvasResizeObserver = null;
      try {
        if (typeof observer.disconnect === 'function') {
          observer.disconnect();
        }
      } catch {
        // Ignore ResizeObserver teardown errors.
      }
    }

    if (resizeListenerAttached && isEventTargetLike(windowObj)) {
      resizeListenerAttached = false;
      windowObj.removeEventListener('resize', onWindowResize);
    }
  }

  return {
    notifyWorkersDisplayBounds,
    syncDisplayBoundsFromWindow,
    setPerfProfile,
    setDisplayBounds,
    resize,
    attachResizeListeners,
    detachResizeListeners,
  };
}
