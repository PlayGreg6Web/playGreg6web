// WebGPU worker initialization, boot shader/reflection preloading, ABI v2 packet
// extension installation, prewarm bridge wiring, and W100 device-loss recovery.
// Dual Browser classic Web Worker (importScripts + globalThis.PlayGta6WgpuWorkerInit)
// and Node.js CommonJS (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuWorkerInit) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuWorkerInit;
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
  const presentSurfaceMod = resolveSiblingModule('PlayGta6WgpuPresentSurface', './wgpu_present_surface.js') || {};
  const fallbackShadersMod = resolveSiblingModule('PlayGta6WgpuFallbackShaders', './wgpu_fallback_shaders.js') || {};
  const deviceRecoveryMod = resolveSiblingModule('PlayGta6WgpuDeviceRecovery', './wgpu_device_recovery.js') || {};
  const resourceOpsMod = resolveSiblingModule('PlayGta6WgpuResourceOps', './wgpu_resource_ops.js') || {};
  resolveSiblingModule('PlayGta6TextureReusePool', './texture_reuse_pool.js');
  const shaderPackBridgeMod = resolveSiblingModule('PlayGta6WgpuShaderPackBridge', './wgpu_shader_pack_bridge.js') || {};
  const telemetrySnapshotMod = resolveSiblingModule('PlayGta6WgpuTelemetrySnapshot', './wgpu_telemetry_snapshot.js') || {};

  const { resolveSubsystemCtor, resolvePrewarmBridgeApi } = resolversMod;
  const {
    normalizeSwapchainAlphaMode,
    configureCanvasContextWithCopySrc,
    configureSwapchainWithCopySrc,
    buildMergedBinkPresenterOptions,
  } = presentSurfaceMod;
  const { ensureRtBvhPreludeLoaded } = fallbackShadersMod;
  const {
    MAX_DEVICE_RECOVERY_ATTEMPTS = 5,
    DEFAULT_DEVICE_RECOVERY_MIN_INTERVAL_MS = 1000,
    sanitizeGpuErrorDetail,
    sanitizeGpuAdapterInfo,
    extractSanitizedGpuAdapter,
    requestNegotiatedDevice,
    recoverGpuDeviceWithAdapter,
  } = deviceRecoveryMod;
  const {
    DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES = 1024 * 1024,
  } = resourceOpsMod;
  const {
    WGPK_HEADER_BYTES = 16,
    resolveShaderPackStreamThresholdBytes,
    loadWgslPackIntoCache,
  } = shaderPackBridgeMod;
  const { toNonNegativeInt } = telemetrySnapshotMod;
  const DISABLED_VISUAL_PROBE = Object.freeze({ enabled: false });

  function resolveVisualProbeConfig(initPayload, workerOptions) {
    const raw =
      initPayload && initPayload.visualProbe !== undefined
        ? initPayload.visualProbe
        : workerOptions && workerOptions.visualProbe !== undefined
          ? workerOptions.visualProbe
          : false;
    const baseOpts =
      workerOptions && workerOptions.visualProbeOptions && typeof workerOptions.visualProbeOptions === 'object'
        ? workerOptions.visualProbeOptions
        : null;
    const payloadOpts =
      initPayload && initPayload.visualProbeOptions && typeof initPayload.visualProbeOptions === 'object'
        ? initPayload.visualProbeOptions
        : null;
    const mergedOpts =
      baseOpts && payloadOpts ? Object.assign({}, baseOpts, payloadOpts) : payloadOpts || baseOpts;
    if (
      raw &&
      typeof raw === 'object' &&
      typeof raw.beginFrame === 'function' &&
      typeof raw.captureFrameTextures === 'function'
    ) {
      return { probe: raw, options: mergedOpts };
    }
    const enabled =
      raw === true ||
      raw === 1 ||
      raw === '1' ||
      raw === 'true' ||
      (raw !== null && typeof raw === 'object' && raw.enabled === true);
    if (!enabled) {
      const existingMod =
        typeof globalThis !== 'undefined' && globalThis.PlayGta6FrameVisualProbe
          ? globalThis.PlayGta6FrameVisualProbe
          : null;
      const disabled =
        existingMod && typeof existingMod.createFrameVisualProbe === 'function'
          ? existingMod.createFrameVisualProbe({ enabled: false })
          : DISABLED_VISUAL_PROBE;
      return { probe: disabled, options: mergedOpts };
    }
    const probeMod = resolveSiblingModule('PlayGta6FrameVisualProbe', './frame_visual_probe.js');
    const createOpts = Object.assign({}, mergedOpts || null, raw && typeof raw === 'object' ? raw : null, {
      enabled: true,
    });
    const probe =
      probeMod && typeof probeMod.createFrameVisualProbe === 'function'
        ? probeMod.createFrameVisualProbe(createOpts)
        : DISABLED_VISUAL_PROBE;
    return { probe, options: createOpts };
  }

  function createWgpuWorkerInitHelpers(ctx) {
    const {
      state,
      options,
      postMessage,
      injectedRingCtor,
      telemetryNow,
      pipelineWarm,
      resolveWgpuCommandProcessor,
      bindProcessorValidationErrors,
      bindProcessorFirstVisibleFrame,
      notifyHandlerFirstPresent,
      emitTelemetry,
    } = ctx;
    const WgpuCommandProcessorCtor =
      typeof resolveWgpuCommandProcessor === 'function'
        ? function WgpuCommandProcessorProxy(...args) {
            const Ctor = resolveWgpuCommandProcessor();
            return new Ctor(...args);
          }
        : null;

    function detachWorkerPrewarmBridge() {
      const prevBridge = state.prewarmBridge;
      const prevProc = state.boundPrewarmProcessor;
      state.prewarmBridge = null;
      state.boundPrewarmProcessor = null;
      if (prevProc && prevProc.prewarmBridge === prevBridge) {
        prevProc.prewarmBridge = null;
      }
      if (prevBridge && state.ownsPrewarmBridge && typeof prevBridge.detach === 'function') {
        try {
          prevBridge.detach();
        } catch (_) {
          // Ignore prewarm bridge detach errors.
        }
      }
      state.ownsPrewarmBridge = false;
    }

    function pumpWorkerPrewarmBridge() {
      if (state.prewarmBridge && typeof state.prewarmBridge.pump === 'function') {
        try {
          state.prewarmBridge.pump();
        } catch (_) {
          // Non-fatal: prewarm pump errors must never disrupt worker message handling.
        }
      }
    }

    function bindProcessorPrewarmBridge(targetProcessor, initPayload = null) {
      if (targetProcessor && targetProcessor === state.boundPrewarmProcessor && state.prewarmBridge) {
        return state.prewarmBridge;
      }
      detachWorkerPrewarmBridge();
      if (!targetProcessor || options.enablePrewarmBridge === false) {
        return null;
      }
      if (initPayload && initPayload.enablePrewarmBridge === false) {
        return null;
      }
      const injectedBridge =
        (initPayload && initPayload.prewarmBridge && typeof initPayload.prewarmBridge === 'object'
          ? initPayload.prewarmBridge
          : null) ||
        (options.prewarmBridge && typeof options.prewarmBridge === 'object'
          ? options.prewarmBridge
          : null) ||
        (targetProcessor.prewarmBridge && typeof targetProcessor.prewarmBridge === 'object'
          ? targetProcessor.prewarmBridge
          : null);
      if (injectedBridge) {
        state.prewarmBridge = injectedBridge;
        state.ownsPrewarmBridge = false;
        state.boundPrewarmProcessor = targetProcessor;
        targetProcessor.prewarmBridge = state.prewarmBridge;
      } else {
        const api = resolvePrewarmBridgeApi(
          (initPayload && (initPayload.prewarmBridgeApi || initPayload.attachPrewarmBridge)) ||
            options.prewarmBridgeApi ||
            options.attachPrewarmBridge
        );
        if (!api || typeof api.attachPrewarmBridge !== 'function') {
          return null;
        }
        if (typeof api.PREWARM_MSG_REQUEST === 'string' && api.PREWARM_MSG_REQUEST.length > 0) {
          state.prewarmMsgRequestType = api.PREWARM_MSG_REQUEST;
        }
        const mergedOpts = {
          ...(options.prewarmBridgeOptions && typeof options.prewarmBridgeOptions === 'object'
            ? options.prewarmBridgeOptions
            : {}),
          ...(initPayload &&
          initPayload.prewarmBridgeOptions &&
          typeof initPayload.prewarmBridgeOptions === 'object'
            ? initPayload.prewarmBridgeOptions
            : {}),
        };
        if (typeof mergedOpts.postMessage !== 'function') {
          mergedOpts.postMessage = (m) => postMessage(m);
        }
        if (
          typeof mergedOpts.isIdle !== 'function' &&
          typeof targetProcessor.isPrewarmIdle === 'function'
        ) {
          mergedOpts.isIdle = () => targetProcessor.isPrewarmIdle();
        }
        if (typeof mergedOpts.now !== 'function') {
          mergedOpts.now = telemetryNow;
        }
        if (mergedOpts.maxInFlight === undefined) {
          const activeProf =
            (initPayload && initPayload.perfProfile && typeof initPayload.perfProfile === 'object'
              ? initPayload.perfProfile
              : null) ||
            (targetProcessor && targetProcessor._perfProfile) ||
            (state.pendingPerfProfile && typeof state.pendingPerfProfile === 'object'
              ? state.pendingPerfProfile
              : null);
          if (
            activeProf &&
            Number.isInteger(activeProf.prewarmMaxInFlight) &&
            activeProf.prewarmMaxInFlight >= 1
          ) {
            mergedOpts.maxInFlight = activeProf.prewarmMaxInFlight;
          }
        }
        try {
          state.prewarmBridge = api.attachPrewarmBridge(targetProcessor, mergedOpts);
          state.ownsPrewarmBridge = true;
          state.boundPrewarmProcessor = targetProcessor;
          targetProcessor.prewarmBridge = state.prewarmBridge;
        } catch (_) {
          state.prewarmBridge = null;
          state.ownsPrewarmBridge = false;
          state.boundPrewarmProcessor = null;
          return null;
        }
      }
      if (state.prewarmBridge && state.pendingPrewarmMessages.length > 0 && typeof state.prewarmBridge.handleMessage === 'function') {
        const queued = state.pendingPrewarmMessages.splice(0, state.pendingPrewarmMessages.length);
        for (let i = 0; i < queued.length; i += 1) {
          state.prewarmBridge.handleMessage(queued[i]);
        }
      }
      return state.prewarmBridge;
    }

    // W100: bounded device-loss recovery state (per worker session).
    const deviceRecoveryEnabled = options.enableDeviceRecovery !== false;
    const maxDeviceRecoveries =
      Number.isInteger(options.maxDeviceRecoveries) && options.maxDeviceRecoveries >= 0
        ? options.maxDeviceRecoveries
        : MAX_DEVICE_RECOVERY_ATTEMPTS;
    const deviceRecoveryMinIntervalMs =
      typeof options.deviceRecoveryMinIntervalMs === 'number' &&
      Number.isFinite(options.deviceRecoveryMinIntervalMs) &&
      options.deviceRecoveryMinIntervalMs >= 0
        ? options.deviceRecoveryMinIntervalMs
        : DEFAULT_DEVICE_RECOVERY_MIN_INTERVAL_MS;
    const recoverGpuDevice =
      typeof options.recoverGpuDevice === 'function'
        ? options.recoverGpuDevice
        : (targetProcessor) => defaultRecoverGpuDevice(targetProcessor);
    let deviceRecoveryAttempts = 0;
    let deviceRecoveryInFlight = null;
    let deviceRecoveryExhaustedLogged = false;
    let lastDeviceRecoveryStartMs = -Infinity;
    let boundDeviceLossProcessor = null;

    function deriveInterstageReflectionUrl(packUrl) {
      if (typeof packUrl !== 'string') {
        return null;
      }
      const trimmed = packUrl.trim();
      if (trimmed.length === 0) {
        return null;
      }
      const hashIdx = trimmed.indexOf('#');
      const beforeHash = hashIdx >= 0 ? trimmed.slice(0, hashIdx) : trimmed;
      const hashSuffix = hashIdx >= 0 ? trimmed.slice(hashIdx) : '';
      const queryIdx = beforeHash.indexOf('?');
      const basePath = queryIdx >= 0 ? beforeHash.slice(0, queryIdx) : beforeHash;
      const querySuffix = queryIdx >= 0 ? beforeHash.slice(queryIdx) : '';
      if (basePath.length === 0) {
        return null;
      }
      if (basePath.toLowerCase().endsWith('.interstage.json')) {
        return `${basePath}${querySuffix}${hashSuffix}`;
      }
      return `${basePath}.interstage.json${querySuffix}${hashSuffix}`;
    }

    async function preloadBootShaderAssets(targetProcessor, initPayload = {}) {
      const summary = {
        shaderPackLoaded: false,
        shaderPackShaders: 0,
        reflectionLoaded: false,
        reflectionShaders: 0,
        interstageReflectionLoaded: false,
        interstageReflectionStages: 0,
      };
      if (!targetProcessor || !initPayload || typeof initPayload !== 'object') {
        return summary;
      }

      const activeFetch =
        typeof initPayload.fetch === 'function'
          ? initPayload.fetch
          : typeof options.fetch === 'function'
            ? options.fetch
            : typeof globalThis !== 'undefined' && typeof globalThis.fetch === 'function'
              ? globalThis.fetch
              : null;

      const shaderPackUrl =
        typeof initPayload.shaderPackUrl === 'string' && initPayload.shaderPackUrl.trim().length > 0
          ? initPayload.shaderPackUrl.trim()
          : null;
      const rawSubgroupsPackUrl =
        initPayload.wgslSubgroupsPackUrl ??
        initPayload.subgroupsPackUrl ??
        initPayload.subgroupsShaderPackUrl ??
        options.wgslSubgroupsPackUrl ??
        options.subgroupsPackUrl ??
        options.subgroupsShaderPackUrl ??
        null;
      const wgslSubgroupsPackUrl =
        typeof rawSubgroupsPackUrl === 'string' && rawSubgroupsPackUrl.trim().length > 0
          ? rawSubgroupsPackUrl.trim()
          : null;
      const preferSubgroups =
        initPayload.preferSubgroups !== undefined
          ? initPayload.preferSubgroups !== false
          : options.preferSubgroups !== false;
      const processorHasSubgroups = Boolean(
        targetProcessor && targetProcessor._hasSubgroups === true
      );
      const shouldTrySubgroupsPack = Boolean(
        processorHasSubgroups && preferSubgroups && wgslSubgroupsPackUrl
      );
      const effectivePackUrl = shaderPackUrl || (shouldTrySubgroupsPack ? wgslSubgroupsPackUrl : null);
      const processorThresholdFallback =
        targetProcessor &&
        typeof targetProcessor._shaderPackStreamThresholdBytes === 'number'
          ? { streamThresholdBytes: targetProcessor._shaderPackStreamThresholdBytes }
          : null;
      const streamThresholdBytes = resolveShaderPackStreamThresholdBytes(
        initPayload,
        options,
        processorThresholdFallback
      );
      const initialRangeBytes =
        initPayload.initialRangeBytes !== undefined
          ? initPayload.initialRangeBytes
          : options.initialRangeBytes;
      const maxCachedWgslBytes =
        initPayload.maxCachedWgslBytes !== undefined
          ? initPayload.maxCachedWgslBytes
          : options.maxCachedWgslBytes;
      const fetchInit =
        initPayload.fetchInit !== undefined ? initPayload.fetchInit : options.fetchInit;
      const reflectionManifestUrl =
        typeof initPayload.reflectionManifestUrl === 'string' &&
        initPayload.reflectionManifestUrl.trim().length > 0
          ? initPayload.reflectionManifestUrl.trim()
          : null;
      const explicitInterstageUrl =
        typeof initPayload.interstageReflectionUrl === 'string' &&
        initPayload.interstageReflectionUrl.trim().length > 0
          ? initPayload.interstageReflectionUrl.trim()
          : typeof options.interstageReflectionUrl === 'string' &&
              options.interstageReflectionUrl.trim().length > 0
            ? options.interstageReflectionUrl.trim()
            : null;
      const interstageReflectionUrl =
        initPayload.interstageReflectionUrl === false
          ? null
          : explicitInterstageUrl ||
            (effectivePackUrl ? deriveInterstageReflectionUrl(effectivePackUrl) : null);

      const tasks = [];

      if (effectivePackUrl && activeFetch) {
        tasks.push(
          (async () => {
            try {
              if (targetProcessor && typeof targetProcessor === 'object') {
                targetProcessor._activeShaderPackStreamThresholdBytes = streamThresholdBytes;
              }
              const hasLoadPackUrl = Boolean(
                targetProcessor.wgslPackCache &&
                  typeof targetProcessor.wgslPackCache.loadPackUrl === 'function'
              );
              if (hasLoadPackUrl) {
                const loadOpts = {
                  fetch: activeFetch,
                  packName: effectivePackUrl,
                  streamThresholdBytes,
                  hasSubgroups: processorHasSubgroups,
                  preferSubgroups, maxConcurrentRangeFetches: 5,
                };
                if (wgslSubgroupsPackUrl) {
                  loadOpts.subgroupsPackUrl = wgslSubgroupsPackUrl;
                }
                if (Number.isInteger(initialRangeBytes) && initialRangeBytes >= WGPK_HEADER_BYTES) loadOpts.initialRangeBytes = initialRangeBytes;
                if (Number.isInteger(maxCachedWgslBytes) && maxCachedWgslBytes >= 0) loadOpts.maxCachedWgslBytes = maxCachedWgslBytes;
                if (fetchInit !== undefined) loadOpts.fetchInit = fetchInit;
                const loadedPack = await targetProcessor.wgslPackCache.loadPackUrl(effectivePackUrl, loadOpts);
                if (targetProcessor._wgslPackMetaMode && targetProcessor._wgslPackMetaMode !== 'off') resolveSiblingModule('PlayGta6WgslPackMeta', './wgsl_pack_meta.js')?.loadForPack(targetProcessor, (loadedPack && typeof loadedPack.url === 'string' && loadedPack.url) || (targetProcessor.wgslPackCache.activePackVariant === 'subgroups' && wgslSubgroupsPackUrl) || effectivePackUrl, activeFetch, fetchInit);
                if (
                  targetProcessor.shaderFallbackRouter &&
                  targetProcessor.shaderFallbackRouter._packLoader == null &&
                  typeof targetProcessor.shaderFallbackRouter.setPackLoader === 'function'
                ) {
                  targetProcessor.shaderFallbackRouter.setPackLoader(targetProcessor.wgslPackCache);
                }
              } else {
                const candidateUrls =
                  shouldTrySubgroupsPack &&
                  shaderPackUrl &&
                  wgslSubgroupsPackUrl !== shaderPackUrl
                    ? [wgslSubgroupsPackUrl, shaderPackUrl]
                    : [effectivePackUrl];
                let loaded = false;
                let lastErr = null;
                for (let c = 0; c < candidateUrls.length && !loaded; c += 1) {
                  const candidateUrl = candidateUrls[c];
                  try {
                    if (typeof targetProcessor.loadShaderPackUrl === 'function') {
                      await targetProcessor.loadShaderPackUrl(candidateUrl, {
                        fetch: activeFetch,
                        packName: candidateUrl,
                        streamThresholdBytes,
                        initialRangeBytes,
                        maxCachedWgslBytes,
                        fetchInit,
                      });
                      loaded = true;
                    } else {
                      const resp = await activeFetch(candidateUrl);
                      if (!resp || !resp.ok || typeof resp.arrayBuffer !== 'function') {
                        throw new Error(`HTTP ${resp ? resp.status : 'unknown'}`);
                      }
                      const buffer = await resp.arrayBuffer();
                      if (typeof targetProcessor.loadWgslPack === 'function') {
                        targetProcessor.loadWgslPack(buffer, candidateUrl);
                      } else if (targetProcessor.wgslPackCache) {
                        loadWgslPackIntoCache(targetProcessor.wgslPackCache, buffer, candidateUrl);
                      }
                      loaded = true;
                    }
                    if (loaded && targetProcessor && typeof targetProcessor === 'object') {
                      targetProcessor._activeShaderPackVariant =
                        shouldTrySubgroupsPack && candidateUrl === wgslSubgroupsPackUrl
                          ? 'subgroups'
                          : 'workgroup-lds';
                    }
                  } catch (candidateErr) {
                    lastErr = candidateErr;
                  }
                }
                if (!loaded && lastErr) {
                  throw lastErr;
                }
              }
              summary.shaderPackLoaded = true;
              if (
                targetProcessor.wgslPackCache &&
                typeof targetProcessor.wgslPackCache.getStats === 'function'
              ) {
                const packStats = targetProcessor.wgslPackCache.getStats();
                summary.shaderPackShaders = packStats ? packStats.shaderCount || 0 : 0;
              }
            } catch (err) {
              // Non-fatal: worker init must never abort if shader pack fetch/parse fails.
              if (typeof targetProcessor._logDiagnostic === 'function') {
                targetProcessor._logDiagnostic(
                  'warn',
                  `[wgpu_worker] shader pack preload failed: ${sanitizeGpuErrorDetail(err)}`
                );
              }
            }
          })()
        );
      }

      if (reflectionManifestUrl && activeFetch) {
        tasks.push(
          (async () => {
            try {
              const resp = await activeFetch(reflectionManifestUrl);
              if (!resp || !resp.ok) {
                return;
              }
              const manifestData =
                typeof resp.text === 'function'
                  ? await resp.text()
                  : typeof resp.json === 'function'
                    ? await resp.json()
                    : null;
              if (
                manifestData !== null &&
                typeof targetProcessor.loadReflectionManifest === 'function'
              ) {
                targetProcessor.loadReflectionManifest(manifestData);
                summary.reflectionLoaded = true;
                if (typeof targetProcessor.getStats === 'function') {
                  const pStats = targetProcessor.getStats();
                  summary.reflectionShaders = pStats ? pStats.reflectionShaderCount || 0 : 0;
                }
              }
            } catch (_) {
              // Non-fatal: worker init must never abort if reflection manifest fetch/parse fails.
            }
          })()
        );
      }

      if (
        interstageReflectionUrl &&
        interstageReflectionUrl !== reflectionManifestUrl &&
        activeFetch
      ) {
        tasks.push(
          (async () => {
            try {
              const resp =
                fetchInit !== undefined
                  ? await activeFetch(interstageReflectionUrl, fetchInit)
                  : await activeFetch(interstageReflectionUrl);
              if (!resp || !resp.ok) {
                return;
              }
              const sidecarData =
                typeof resp.text === 'function'
                  ? await resp.text()
                  : typeof resp.json === 'function'
                    ? await resp.json()
                    : null;
              if (sidecarData === null) {
                return;
              }
              let parsedSidecar = null;
              if (typeof targetProcessor.loadStageReflection === 'function') {
                parsedSidecar = targetProcessor.loadStageReflection(sidecarData);
              } else if (typeof targetProcessor.loadReflectionManifest === 'function') {
                parsedSidecar = targetProcessor.loadReflectionManifest(sidecarData);
              } else if (
                targetProcessor.reflectionRegistry &&
                typeof targetProcessor.reflectionRegistry.loadStageReflection === 'function'
              ) {
                parsedSidecar = targetProcessor.reflectionRegistry.loadStageReflection(sidecarData);
                if (typeof targetProcessor._syncPipelineCacheReflectionRegistry === 'function') {
                  targetProcessor._syncPipelineCacheReflectionRegistry();
                }
              }
              if (parsedSidecar !== null) {
                summary.interstageReflectionLoaded = true;
                summary.reflectionLoaded = true;
                summary.interstageReflectionStages =
                  parsedSidecar && parsedSidecar.stages instanceof Map
                    ? parsedSidecar.stages.size
                    : 0;
                if (typeof targetProcessor.getStats === 'function') {
                  const pStats = targetProcessor.getStats();
                  summary.reflectionShaders = pStats ? pStats.reflectionShaderCount || 0 : 0;
                }
              }
            } catch (_) {
              // Non-fatal: interstage sidecar is best-effort (404 / network / parse errors never abort init).
            }
          })()
        );
      }

      if (tasks.length > 0) {
        await Promise.all(tasks);
      }
      if (
        summary.shaderPackShaders >= 1000 &&
        summary.interstageReflectionLoaded &&
        summary.interstageReflectionStages === 0
      ) {
        summary.shaderPackStaleWarning =
          `Loaded shader pack (${summary.shaderPackShaders} shaders) has 0 FSSM inter-stage reflection stages; ` +
          'pack/reflect.json predates #2077/#2085 (UI/calibration blits may not render). Rebuild/overlay the pack and .reflect.json.';
        if (typeof targetProcessor._logDiagnostic === 'function') {
          targetProcessor._logDiagnostic('warn', `[wgpu_worker] ${summary.shaderPackStaleWarning}`);
        }
      }
      return summary;
    }

    function installPacketExtensions(targetProcessor) {
      try {
        let renderStateApi =
          typeof globalThis !== 'undefined' && globalThis.PlayGta6RenderState
            ? globalThis.PlayGta6RenderState
            : null;
        if (!renderStateApi && typeof importScripts === 'function') {
          importScripts('./bind_group_v2_fastpath.js', './sample_type_hints.js', './render_state_packets.js');
          renderStateApi =
            typeof globalThis !== 'undefined' && globalThis.PlayGta6RenderState
              ? globalThis.PlayGta6RenderState
              : null;
        } else if (!renderStateApi && typeof require === 'function') {
          renderStateApi = require('./render_state_packets.js');
        }
        if (renderStateApi && typeof renderStateApi.installRenderStatePackets === 'function') {
          renderStateApi.installRenderStatePackets(targetProcessor);
        }
        let texturePacketsApi =
          typeof globalThis !== 'undefined' && globalThis.PlayGta6TexturePackets
            ? globalThis.PlayGta6TexturePackets
            : null;
        if (!texturePacketsApi && typeof importScripts === 'function') {
          importScripts('./texture_write_chunker.js', './texture_packets.js');
          texturePacketsApi =
            typeof globalThis !== 'undefined' && globalThis.PlayGta6TexturePackets
              ? globalThis.PlayGta6TexturePackets
              : null;
        } else if (!texturePacketsApi && typeof require === 'function') {
          texturePacketsApi = require('./texture_packets.js');
        }
        if (texturePacketsApi && typeof texturePacketsApi.installTexturePackets === 'function') {
          texturePacketsApi.installTexturePackets(targetProcessor, {
            promote1DTo2D: targetProcessor._promote1DTo2D,
            maxWriteChunkBytes: targetProcessor._stagingHelper &&
              ['low', 'low-ram', '16gb'].includes(targetProcessor._stagingHelper.memoryProfile)
              ? targetProcessor._stagingHelper.maxDirectWriteTextureChunkBytes : undefined,
          });
        }
        return true;
      } catch (err) {
        postMessage({ error: `packet ABI v2 unavailable: ${String(err)}` });
        return false;
      }
    }

    /**
     * W100 default device re-acquisition: re-request adapter + device with the same feature /
     * limit negotiation as init and re-acquire the OffscreenCanvas `webgpu` context.
     *
     * @returns {Promise<{ device: GPUDevice, ctx: GPUCanvasContext | null, format: string }>}
     */
    async function defaultRecoverGpuDevice(targetProcessor) {
      return recoverGpuDeviceWithAdapter(targetProcessor, { canvas: state.canvas });
    }

    /**
     * W100: one async recovery attempt. Never rejects; always leaves recovery mode.
     */
    async function runDeviceRecovery(targetProcessor, attempt) {
      // Synchronous before the first await so submissions are dropped immediately.
      targetProcessor.beginDeviceRecovery();
      let ok = false;
      let acquiredDevice = null;
      try {
        const acquired = await recoverGpuDevice(targetProcessor, { canvas: state.canvas, attempt });
        if (!acquired || !acquired.device) {
          throw new Error('device recovery returned no device');
        }
        acquiredDevice = acquired.device;
        if (pipelineWarm) pipelineWarm.instrument(acquiredDevice);
        if (targetProcessor !== state.processor || targetProcessor.destroyed) {
          throw new Error('state.processor replaced or destroyed during recovery');
        }
        if (acquired.gpuAdapter && typeof acquired.gpuAdapter === 'object') {
          state.currentGpuAdapter = Object.freeze(sanitizeGpuAdapterInfo(acquired.gpuAdapter));
          if (typeof targetProcessor.setGpuAdapter === 'function') {
            targetProcessor.setGpuAdapter(state.currentGpuAdapter);
          }
        }
        targetProcessor.rebindDevice(acquired.device, acquired.ctx, {
          format: acquired.format,
          alphaMode: targetProcessor._alphaMode || 'opaque',
          adapter: acquired.adapter,
          enabledFeatures: acquired.enabledFeatures,
          hasSubgroups: acquired.hasSubgroups,
          subgroupMinSize: acquired.subgroupMinSize,
          subgroupMaxSize: acquired.subgroupMaxSize,
        });
        installPacketExtensions(targetProcessor);
        await ensureRtBvhPreludeLoaded();
        // W104/W105: recreate live pre-loss guest resources on the new device in async chunks so
        // Chrome's GPU IPC drains cleanly without stalling the worker.
        let replaySummary = null;
        if (typeof targetProcessor.replayRecordedResourcesAsync === 'function') {
          try {
            replaySummary = await targetProcessor.replayRecordedResourcesAsync();
          } catch (replayErr) {
            targetProcessor._logDiagnostic(
              'warn',
              `[wgpu_worker] GPU resource replay failed: ${sanitizeGpuErrorDetail(replayErr)}`
            );
          }
        } else if (typeof targetProcessor.replayRecordedResources === 'function') {
          try {
            replaySummary = targetProcessor.replayRecordedResources();
          } catch (replayErr) {
            targetProcessor._logDiagnostic(
              'warn',
              `[wgpu_worker] GPU resource replay failed: ${sanitizeGpuErrorDetail(replayErr)}`
            );
          }
        }
        bindProcessorValidationErrors(targetProcessor);
        ok = true;
        const replayedRes = replaySummary ? toNonNegativeInt(replaySummary.replayedResources, 0) : 0;
        const replayedWrites = replaySummary
          ? toNonNegativeInt(replaySummary.replayedBufferWrites, 0)
          : 0;
        const failedRes = replaySummary ? toNonNegativeInt(replaySummary.failedResources, 0) : 0;
        targetProcessor._logDiagnostic(
          'warn',
          `[wgpu_worker] WebGPU device recovered (attempt ${attempt}/${maxDeviceRecoveries}, replayed=${replayedRes}, bufferWrites=${replayedWrites}${failedRes > 0 ? `, failed=${failedRes}` : ''})`
        );
      } catch (err) {
        if (acquiredDevice && acquiredDevice !== targetProcessor.device) {
          try {
            if (typeof acquiredDevice.destroy === 'function') {
              acquiredDevice.destroy();
            }
          } catch (_) {
            // Ignore cleanup failure of an unused device.
          }
        }
        if (typeof targetProcessor._logDiagnostic === 'function') {
          targetProcessor._logDiagnostic(
            'error',
            `[wgpu_worker] WebGPU device recovery failed (attempt ${attempt}/${maxDeviceRecoveries}): ${sanitizeGpuErrorDetail(err)}`
          );
        }
      } finally {
        try {
          targetProcessor.endDeviceRecovery(ok);
        } catch (_) {
          // Never let bookkeeping escape.
        }
        try {
          if (targetProcessor === state.processor) {
            emitTelemetry();
          }
        } catch (_) {
          // Telemetry is best-effort.
        }
      }
      return ok;
    }

    /**
     * W100: device-loss listener. Re-entrancy guarded, rate limited (min interval between
     * attempts) and bounded (`maxDeviceRecoveries` attempts per worker session).
     */
    function handleProcessorDeviceLost(targetProcessor) {
      if (!deviceRecoveryEnabled || targetProcessor !== state.processor || deviceRecoveryInFlight) {
        return;
      }
      if (deviceRecoveryAttempts >= maxDeviceRecoveries) {
        if (!deviceRecoveryExhaustedLogged) {
          deviceRecoveryExhaustedLogged = true;
          targetProcessor._logDiagnostic(
            'error',
            `[wgpu_worker] WebGPU device recovery budget exhausted (${maxDeviceRecoveries} attempts); rendering stays disabled`
          );
        }
        return;
      }
      const nowVal = telemetryNow();
      const now = typeof nowVal === 'number' && Number.isFinite(nowVal) ? nowVal : Date.now();
      if (now - lastDeviceRecoveryStartMs < deviceRecoveryMinIntervalMs) {
        return;
      }
      lastDeviceRecoveryStartMs = now;
      deviceRecoveryAttempts += 1;
      const pending = runDeviceRecovery(targetProcessor, deviceRecoveryAttempts);
      deviceRecoveryInFlight = pending;
      pending.then(
        () => {
          if (deviceRecoveryInFlight === pending) {
            deviceRecoveryInFlight = null;
          }
        },
        () => {
          if (deviceRecoveryInFlight === pending) {
            deviceRecoveryInFlight = null;
          }
        }
      );
    }

    function bindProcessorDeviceLoss(targetProcessor) {
      if (boundDeviceLossProcessor && boundDeviceLossProcessor !== targetProcessor) {
        try {
          boundDeviceLossProcessor.setDeviceLossListener(null);
        } catch (_) {
          // Ignore cleanup errors on prior processor.
        }
      }
      boundDeviceLossProcessor = null;
      if (!targetProcessor || typeof targetProcessor.setDeviceLossListener !== 'function') {
        return;
      }
      targetProcessor.setDeviceLossListener(() => {
        handleProcessorDeviceLost(targetProcessor);
      });
      boundDeviceLossProcessor = targetProcessor;
    }

    async function defaultInitGpu(offscreen, width, height, initPayload = {}) {
      const rtPreludePromise = ensureRtBvhPreludeLoaded();
      state.canvas = offscreen;
      state.canvas.width = width;
      state.canvas.height = height;

      if (typeof navigator === 'undefined' || !navigator.gpu) {
        postMessage({ error: 'navigator.gpu unavailable in worker' });
        return null;
      }

      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) {
        postMessage({ error: 'no WebGPU adapter available' });
        return null;
      }
      const gpuAdapter = Object.freeze(await extractSanitizedGpuAdapter(adapter));
      state.currentGpuAdapter = gpuAdapter;
      if (adapter.info && typeof adapter.info === 'object') {
        const desc = [adapter.info.vendor, adapter.info.architecture, adapter.info.description]
          .filter((s) => typeof s === 'string' && s.length > 0)
          .join(' / ');
        const adapterLogger =
          (options && options.logger) || (typeof console !== 'undefined' ? console : null);
        if (desc && adapterLogger && typeof adapterLogger.info === 'function') {
          adapterLogger.info(`[wgpu_worker] WebGPU adapter: ${sanitizeGpuErrorDetail(desc)}`);
        }
      }

      const {
        device,
        enabledFeatures,
        hasSubgroups,
        subgroupMinSize,
        subgroupMaxSize,
      } = await requestNegotiatedDevice(adapter, resolveSiblingModule('PlayGta6GpuPassTimestamps', './gpu_pass_timestamps.js')?.requiredFeaturesFor(initPayload.gpuPassTime ?? options.gpuPassTime)); // #2419 opt-in pass timestamps
      if (pipelineWarm) pipelineWarm.attach(device, initPayload);
      const format = navigator.gpu.getPreferredCanvasFormat();
      const ctx = state.canvas.getContext('webgpu');

      const enableSwapchain =
        initPayload.enableSwapchain !== undefined
          ? initPayload.enableSwapchain !== false
          : options.enableSwapchain !== false;
      const injectedSwapchain =
        initPayload.swapchain && typeof initPayload.swapchain === 'object'
          ? initPayload.swapchain
          : options.swapchain && typeof options.swapchain === 'object'
            ? options.swapchain
            : null;

      const resolvedVisualProbe = resolveVisualProbeConfig(initPayload, options);
      const visualProbe = resolvedVisualProbe.probe;
      const visualProbeEnabled = Boolean(visualProbe && visualProbe.enabled === true);

      const wantCopySrcForProbe =
        visualProbeEnabled || Boolean(initPayload.frameGraphTrace ?? options.frameGraphTrace) ||
        (initPayload.requireNonBlackFrame !== false &&
          initPayload.requireNonBlackPixels !== false &&
          options.requireNonBlackFrame !== false &&
          options.requireNonBlackPixels !== false);

      const resolvedInitPerfProfile =
        initPayload.perfProfile !== undefined
          ? initPayload.perfProfile
          : state.pendingPerfProfile !== null
            ? state.pendingPerfProfile
            : options.perfProfile !== undefined
              ? options.perfProfile
              : null;
      const resolvedInitDisplayBounds =
        initPayload.displayBounds !== undefined
          ? initPayload.displayBounds
          : state.pendingDisplayBounds !== null
            ? state.pendingDisplayBounds
            : initPayload.swapchainOptions && initPayload.swapchainOptions.displayBounds !== undefined
              ? initPayload.swapchainOptions.displayBounds
              : resolvedInitPerfProfile &&
                  typeof resolvedInitPerfProfile === 'object' &&
                  resolvedInitPerfProfile.displayNativeBounds
                ? resolvedInitPerfProfile.displayNativeBounds
                : options.displayBounds !== undefined
                  ? options.displayBounds
                  : null;

      let activeSwapchain = null;
      let ownsSwapchain = false;
      if (injectedSwapchain) {
        activeSwapchain = injectedSwapchain;
        if (
          resolvedInitDisplayBounds !== null &&
          typeof activeSwapchain.setDisplayBounds === 'function'
        ) {
          try {
            activeSwapchain.setDisplayBounds(resolvedInitDisplayBounds);
          } catch (_) {
            // Ignore best-effort displayBounds application on injected swapchain.
          }
        }
        if (
          !activeSwapchain.isConfigured &&
          typeof activeSwapchain.configure === 'function'
        ) {
          configureSwapchainWithCopySrc(activeSwapchain, {
            width,
            height,
            devicePixelRatio: initPayload.devicePixelRatio || 1,
            format,
          });
        } else if (
          wantCopySrcForProbe &&
          activeSwapchain.hasCopySrcUsage === false &&
          typeof activeSwapchain.ensureCopySrcUsage === 'function'
        ) {
          try {
            activeSwapchain.ensureCopySrcUsage();
          } catch (_) {
            // Ignore best-effort COPY_SRC enablement on injected swapchain.
          }
        }
      } else if (enableSwapchain) {
        const injectedSwapchainCtor =
          initPayload.WgpuSwapchain !== undefined
            ? initPayload.WgpuSwapchain
            : options.WgpuSwapchain;
        const SwapchainCtor =
          injectedSwapchainCtor === null || injectedSwapchainCtor === false
            ? null
            : resolveSubsystemCtor(
                injectedSwapchainCtor,
                'PlayGta6WgpuSwapchain',
                'WgpuSwapchain',
                './wgpu_swapchain.js'
              );
        if (SwapchainCtor) {
          try {
            const swapOpts = {
              ...(options.swapchainOptions || {}),
              ...(initPayload.swapchainOptions || {}),
              ...(resolvedInitDisplayBounds !== null &&
              !(initPayload.swapchainOptions && initPayload.swapchainOptions.displayBounds !== undefined) &&
              !(options.swapchainOptions && options.swapchainOptions.displayBounds !== undefined)
                ? { displayBounds: resolvedInitDisplayBounds }
                : {}),
              canvas: state.canvas,
              device,
              context: ctx,
              format,
              enableDepth:
                initPayload.enableDepth !== undefined
                  ? Boolean(initPayload.enableDepth)
                  : options.enableDepth !== undefined
                    ? Boolean(options.enableDepth)
                    : false,
              preserveCopySrcUntilVisible: wantCopySrcForProbe,
              now: telemetryNow,
            };
            activeSwapchain = new SwapchainCtor(swapOpts);
            const swapConfigureOpts = {
              width,
              height,
              devicePixelRatio: initPayload.devicePixelRatio || 1,
            };
            if (
              swapOpts.usage !== undefined ||
              !wantCopySrcForProbe ||
              (!visualProbeEnabled && activeSwapchain._preserveCopySrcUntilVisible === true)
            ) {
              activeSwapchain.configure(swapConfigureOpts);
            } else {
              configureSwapchainWithCopySrc(activeSwapchain, swapConfigureOpts);
            }
            ownsSwapchain = true;
          } catch (_) {
            if (activeSwapchain && typeof activeSwapchain.destroy === 'function') {
              try {
                activeSwapchain.destroy();
              } catch (_destroyErr) {
                // Ignore teardown error on fallback.
              }
            }
            activeSwapchain = null;
            ownsSwapchain = false;
          }
        }
      }

      const resolvedAlphaMode = normalizeSwapchainAlphaMode(
        initPayload.alphaMode ??
          options.alphaMode ??
          (initPayload.swapchainOptions && initPayload.swapchainOptions.alphaMode) ??
          (options.swapchainOptions && options.swapchainOptions.alphaMode)
      );
      if (!activeSwapchain) {
        configureCanvasContextWithCopySrc(ctx, {
          device,
          format,
          alphaMode: resolvedAlphaMode,
        });
      }
      state.swapchain = activeSwapchain;

      await rtPreludePromise;

      const resolvedCanvasFormat =
        activeSwapchain &&
        typeof activeSwapchain.format === 'string' &&
        activeSwapchain.format.length > 0
          ? activeSwapchain.format
          : format;

      state.processor = new WgpuCommandProcessorCtor(device, ctx, {
        format: resolvedCanvasFormat,
        alphaMode: resolvedAlphaMode,
        hdrMode:
          initPayload.hdrMode ??
          initPayload.swapchainHdrMode ??
          options.hdrMode ??
          options.swapchainHdrMode ??
          'sdr-tonemap',
        directSrgbView:
          initPayload.directSrgbView ??
          options.directSrgbView ??
          (initPayload.swapchainOptions && initPayload.swapchainOptions.directSrgbView) ??
          (options.swapchainOptions && options.swapchainOptions.directSrgbView),
        toneMapMode:
          initPayload.toneMapMode ??
          options.toneMapMode ??
          (initPayload.swapchainOptions && initPayload.swapchainOptions.toneMapMode) ??
          (options.swapchainOptions && options.swapchainOptions.toneMapMode),
        exposure:
          initPayload.exposure ??
          options.exposure ??
          (initPayload.swapchainOptions && initPayload.swapchainOptions.exposure) ??
          (options.swapchainOptions && options.swapchainOptions.exposure),
        applySrgbEncode:
          initPayload.applySrgbEncode ??
          options.applySrgbEncode ??
          (initPayload.swapchainOptions && initPayload.swapchainOptions.applySrgbEncode) ??
          (options.swapchainOptions && options.swapchainOptions.applySrgbEncode),
        rgb10a2Transfer:
          initPayload.rgb10a2Transfer ??
          options.rgb10a2Transfer ??
          (initPayload.swapchainOptions && initPayload.swapchainOptions.rgb10a2Transfer) ??
          (options.swapchainOptions && options.swapchainOptions.rgb10a2Transfer),
        width,
        height,
        now: telemetryNow,
        gpuAdapter,
        adapter,
        enabledFeatures,
        hasSubgroups,
        subgroupMinSize,
        subgroupMaxSize,
        preferDrainInto:
          initPayload.preferDrainInto !== undefined
            ? initPayload.preferDrainInto
            : options.preferDrainInto,
        drawExecutor: initPayload.drawExecutor ?? options.drawExecutor,
        enableDrawExecutor: initPayload.enableDrawExecutor ?? options.enableDrawExecutor,
        DrawExecutor:
          initPayload.DrawExecutor !== undefined
            ? initPayload.DrawExecutor
            : options.DrawExecutor,
        drawExecutorOptions:
          initPayload.drawExecutorOptions ?? options.drawExecutorOptions,
        reuseDrawResult:
          initPayload.reuseDrawResult !== undefined
            ? initPayload.reuseDrawResult
            : options.reuseDrawResult,
        resourceTable: initPayload.resourceTable ?? options.resourceTable,
        memoryProfile: initPayload.memoryProfile ?? options.memoryProfile,
        oversizedRtReclaimIdleFrames:
          initPayload.oversizedRtReclaimIdleFrames ?? options.oversizedRtReclaimIdleFrames,
        oversizedRtReclaimIntervalFrames:
          initPayload.oversizedRtReclaimIntervalFrames ??
          options.oversizedRtReclaimIntervalFrames,
        swapchain: activeSwapchain,
        ownsSwapchain,
        logger: options.logger,
        captureValidationErrors: true,
        maxValidationErrorHistory:
          initPayload.maxValidationErrorHistory ?? options.maxValidationErrorHistory,
        maxValidationErrorPosts:
          initPayload.maxValidationErrorPosts ?? options.maxValidationErrorPosts,
        defaultFallbackProfile:
          initPayload.defaultFallbackProfile ?? options.defaultFallbackProfile,
        GpuRingBuffer: injectedRingCtor,
        stagingPool: options.stagingPool,
        uniformRing: options.uniformRing,
        passTimer: options.passTimer ?? options.gpuTimer,
        gpuTimer: options.gpuTimer,
        passTimerOptions: initPayload.passTimerOptions ?? options.passTimerOptions ?? initPayload.gpuTimerOptions ?? options.gpuTimerOptions,
        gpuRecorder: initPayload.gpuRecorder ?? options.gpuRecorder,
        GpuFrameRecorder:
          initPayload.GpuFrameRecorder !== undefined
            ? initPayload.GpuFrameRecorder
            : options.GpuFrameRecorder,
        gpuRecorderOptions: initPayload.gpuRecorderOptions ?? options.gpuRecorderOptions,
        enableGpuDetiler:
          initPayload.enableGpuDetiler !== undefined
            ? initPayload.enableGpuDetiler
            : options.enableGpuDetiler,
        gpuDetilerEnabled:
          initPayload.gpuDetilerEnabled !== undefined
            ? initPayload.gpuDetilerEnabled
            : options.gpuDetilerEnabled,
        gpuDetiler: initPayload.gpuDetiler ?? options.gpuDetiler,
        GpuTextureDetiler:
          initPayload.GpuTextureDetiler !== undefined
            ? initPayload.GpuTextureDetiler
            : options.GpuTextureDetiler,
        gpuDetilerApi: initPayload.gpuDetilerApi ?? options.gpuDetilerApi,
        gpuDetilerOptions: initPayload.gpuDetilerOptions ?? options.gpuDetilerOptions,
        reflectionRegistry: options.reflectionRegistry,
        resourceRegistry: options.resourceRegistry,
        rtPool: options.rtPool,
        requireNonBlackFrame:
          initPayload.requireNonBlackFrame !== undefined
            ? initPayload.requireNonBlackFrame
            : options.requireNonBlackFrame,
        swapchainProbeIntervalMs:
          initPayload.swapchainProbeIntervalMs !== undefined
            ? initPayload.swapchainProbeIntervalMs
            : options.swapchainProbeIntervalMs,
        swapchainProbeTimeoutMs:
          initPayload.swapchainProbeTimeoutMs !== undefined
            ? initPayload.swapchainProbeTimeoutMs
            : options.swapchainProbeTimeoutMs,
        gpuStallWarnMs:
          initPayload.gpuStallWarnMs !== undefined
            ? initPayload.gpuStallWarnMs
            : options.gpuStallWarnMs,
        gpuStallWarnMinIntervalMs:
          initPayload.gpuStallWarnMinIntervalMs !== undefined
            ? initPayload.gpuStallWarnMinIntervalMs
            : options.gpuStallWarnMinIntervalMs,
        minVisibleLuma: initPayload.minVisibleLuma ?? options.minVisibleLuma,
        minVisiblePixels: initPayload.minVisiblePixels ?? options.minVisiblePixels,
        nonBlackPixelProbe:
          initPayload.nonBlackPixelProbe ??
          options.nonBlackPixelProbe ??
          initPayload.pixelProbe ??
          options.pixelProbe,
        pipelineCache: initPayload.pipelineCache ?? options.pipelineCache,
        enablePipelineCache:
          initPayload.enablePipelineCache ?? options.enablePipelineCache,
        WebGpuPipelineCache:
          initPayload.WebGpuPipelineCache !== undefined
            ? initPayload.WebGpuPipelineCache
            : options.WebGpuPipelineCache,
        pipelineCacheOptions:
          initPayload.pipelineCacheOptions ?? options.pipelineCacheOptions,
        asyncPipelineCache:
          initPayload.asyncPipelineCache ?? options.asyncPipelineCache,
        AsyncPipelineCache:
          initPayload.AsyncPipelineCache !== undefined
            ? initPayload.AsyncPipelineCache
            : options.AsyncPipelineCache,
        enableAsyncPipelines:
          initPayload.enableAsyncPipelines !== undefined
            ? initPayload.enableAsyncPipelines
            : options.enableAsyncPipelines,
        maxConcurrentCompiles:
          initPayload.maxConcurrentCompiles !== undefined
            ? initPayload.maxConcurrentCompiles
            : options.maxConcurrentCompiles,
        maxConcurrentPipelineCompiles:
          initPayload.maxConcurrentPipelineCompiles !== undefined
            ? initPayload.maxConcurrentPipelineCompiles
            : options.maxConcurrentPipelineCompiles,
        deviceMemory: initPayload.deviceMemory !== undefined ? initPayload.deviceMemory : options.deviceMemory,
        stallVramPressureBytes: initPayload.stallVramPressureBytes ?? options.stallVramPressureBytes,
        stallTextureChurnInterval: initPayload.stallTextureChurnInterval ?? options.stallTextureChurnInterval,
        lazyPso: initPayload.lazyPso ?? options.lazyPso,
        pipelineBudget: initPayload.pipelineBudget ?? options.pipelineBudget, // #2419 ?pipelineBudget=N (0 = off)
        compilePriority: initPayload.compilePriority ?? options.compilePriority, // #2419 ?compilePriority=demand
        prioritizeGraphics:
          initPayload.prioritizeGraphics !== undefined
            ? initPayload.prioritizeGraphics
            : options.prioritizeGraphics,
        wgslPackCache: initPayload.wgslPackCache ?? options.wgslPackCache,
        wgslPackBuffer: initPayload.wgslPackBuffer ?? options.wgslPackBuffer,
        streamThresholdBytes:
          initPayload.streamThresholdBytes ?? options.streamThresholdBytes,
        skipShaders: initPayload.skipShaders ?? options.skipShaders,
        safeSkips: initPayload.safeSkips ?? options.safeSkips,
        shaderFallbackRouter: options.shaderFallbackRouter,
        ShaderFallbackRouter: options.ShaderFallbackRouter,
        shaderFallbackRouterOptions: options.shaderFallbackRouterOptions,
        binkPresenter: initPayload.binkPresenter ?? options.binkPresenter,
        splashFrameBridge: initPayload.splashFrameBridge ?? options.splashFrameBridge,
        BinkVideoPresenter:
          initPayload.BinkVideoPresenter !== undefined
            ? initPayload.BinkVideoPresenter
            : options.BinkVideoPresenter,
        SplashFrameBridge:
          initPayload.SplashFrameBridge !== undefined
            ? initPayload.SplashFrameBridge
            : options.SplashFrameBridge,
        binkPresenterOptions: buildMergedBinkPresenterOptions(
          {
            ...(options.binkPresenterOptions || {}),
            ...(options.enableTripleBuffering !== undefined &&
            (!options.binkPresenterOptions ||
              options.binkPresenterOptions.enableTripleBuffering === undefined)
              ? { enableTripleBuffering: Boolean(options.enableTripleBuffering) }
              : {}),
            ...(options.allowUnalignedDirectUpload !== undefined &&
            (!options.binkPresenterOptions ||
              options.binkPresenterOptions.allowUnalignedDirectUpload === undefined)
              ? { allowUnalignedDirectUpload: Boolean(options.allowUnalignedDirectUpload) }
              : {}),
          },
          {
            ...(initPayload.binkPresenterOptions || {}),
            ...(initPayload.enableTripleBuffering !== undefined &&
            (!initPayload.binkPresenterOptions ||
              initPayload.binkPresenterOptions.enableTripleBuffering === undefined)
              ? { enableTripleBuffering: Boolean(initPayload.enableTripleBuffering) }
              : {}),
            ...(initPayload.allowUnalignedDirectUpload !== undefined &&
            (!initPayload.binkPresenterOptions ||
              initPayload.binkPresenterOptions.allowUnalignedDirectUpload === undefined)
              ? { allowUnalignedDirectUpload: Boolean(initPayload.allowUnalignedDirectUpload) }
              : options.allowUnalignedDirectUpload === undefined &&
                  (!options.binkPresenterOptions ||
                    options.binkPresenterOptions.allowUnalignedDirectUpload === undefined) &&
                  (!initPayload.binkPresenterOptions ||
                    initPayload.binkPresenterOptions.allowUnalignedDirectUpload === undefined) &&
                  !(initPayload.enableStagingPool ?? options.enableStagingPool)
                ? { allowUnalignedDirectUpload: true }
                : {}),
          }
        ),
        binkChromaOrder:
          initPayload.binkChromaOrder ??
          initPayload.chromaOrder ??
          options.binkChromaOrder ??
          options.chromaOrder,
        binkLoadOp:
          initPayload.binkLoadOp ??
          initPayload.loadOp ??
          options.binkLoadOp ??
          options.loadOp,
        splashFrameBridgeOptions:
          initPayload.splashFrameBridgeOptions ??
          initPayload.splashBridgeOptions ??
          options.splashFrameBridgeOptions ??
          options.splashBridgeOptions,
        enableStagingPool: initPayload.enableStagingPool ?? options.enableStagingPool,
        stagingPoolOptions: initPayload.stagingPoolOptions ?? options.stagingPoolOptions,
        enableUniformRing: initPayload.enableUniformRing ?? options.enableUniformRing,
        enablePassTimer:
          initPayload.enablePassTimer ??
          initPayload.enableGpuTimer ??
          options.enablePassTimer ??
          options.enableGpuTimer,
        enableGpuRecorder: initPayload.enableGpuRecorder ?? options.enableGpuRecorder,
        enableReflectionRegistry:
          initPayload.enableReflectionRegistry ?? options.enableReflectionRegistry,
        enableResourceRegistry:
          initPayload.enableResourceRegistry ?? options.enableResourceRegistry,
        enableRtPool: initPayload.enableRtPool ?? options.enableRtPool,
        enableShaderFallback:
          initPayload.enableShaderFallback ?? options.enableShaderFallback,
        enableResourceReplay:
          initPayload.enableResourceReplay !== undefined
            ? initPayload.enableResourceReplay
            : options.enableResourceReplay,
        enableShadowBufferReplay:
          initPayload.enableShadowBufferReplay !== undefined
            ? initPayload.enableShadowBufferReplay
            : options.enableShadowBufferReplay,
        shadowBufferMaxBytes:
          initPayload.shadowBufferMaxBytes ?? options.shadowBufferMaxBytes,
        shadowBufferTotalMaxBytes:
          initPayload.shadowBufferTotalMaxBytes ?? options.shadowBufferTotalMaxBytes,
        replayShadows: options.replayShadows,
        WgpuReplayShadows: options.WgpuReplayShadows,
        memoryPressure: options.memoryPressure ?? options.memoryPressureController,
        MemoryPressureController: options.MemoryPressureController,
        memoryPressureOptions:
          initPayload.memoryPressureOptions ?? options.memoryPressureOptions,
        memoryPressureSoftLimitBytes:
          initPayload.memoryPressureSoftLimitBytes ?? options.memoryPressureSoftLimitBytes,
        memoryPressureHardLimitBytes:
          initPayload.memoryPressureHardLimitBytes ?? options.memoryPressureHardLimitBytes,
        enableSplashBridge:
          initPayload.enableSplashBridge ?? options.enableSplashBridge,
        fallbackShaderHashes:
          initPayload.fallbackShaderHashes ?? options.fallbackShaderHashes,
        reflectionManifest: initPayload.reflectionManifest ?? options.reflectionManifest,
        lazyShaderCompile:
          initPayload.lazyShaderCompile !== undefined
            ? initPayload.lazyShaderCompile
            : options.lazyShaderCompile !== undefined
              ? options.lazyShaderCompile
              : 'pack',
        lazyRangedShaderCompile:
          initPayload.lazyRangedShaderCompile !== undefined
            ? initPayload.lazyRangedShaderCompile
            : options.lazyRangedShaderCompile !== undefined
              ? options.lazyRangedShaderCompile
              : true,
        maxWgslCompileBytes:
          initPayload.maxWgslCompileBytes !== undefined
            ? initPayload.maxWgslCompileBytes
            : options.maxWgslCompileBytes,
        maxGraphicsWgslCompileBytes:
          initPayload.maxGraphicsWgslCompileBytes !== undefined
            ? initPayload.maxGraphicsWgslCompileBytes
            : options.maxGraphicsWgslCompileBytes !== undefined
              ? options.maxGraphicsWgslCompileBytes
              : initPayload.maxWgslCompileBytes !== undefined ||
                  options.maxWgslCompileBytes !== undefined
                ? undefined
                : DEFAULT_MAX_GRAPHICS_WGSL_COMPILE_BYTES,
        promoteStorageBufferUniform:
          initPayload.promoteStorageBufferUniform !== undefined
            ? Boolean(initPayload.promoteStorageBufferUniform)
            : options.promoteStorageBufferUniform !== undefined
              ? Boolean(options.promoteStorageBufferUniform)
              : true,
        maxConcurrentShaderCompiles:
          initPayload.maxConcurrentShaderCompiles !== undefined
            ? initPayload.maxConcurrentShaderCompiles
            : options.maxConcurrentShaderCompiles,
        disableShaderModuleLru: initPayload.disableShaderModuleLru ?? options.disableShaderModuleLru, shaderModuleLruPolicy: options.shaderModuleLruPolicy ?? resolveSiblingModule('PlayGta6ShaderModuleLru', './shader_module_lru.js')?.WORKER_LRU_POLICY, // #2419 recency guard + 10 s counters
        maxLivePackShaderModules:
          initPayload.maxLivePackShaderModules !== undefined ? initPayload.maxLivePackShaderModules
            : options.maxLivePackShaderModules !== undefined ? options.maxLivePackShaderModules
              : initPayload.maxLiveShaderModules !== undefined ? initPayload.maxLiveShaderModules
                : options.maxLiveShaderModules !== undefined ? options.maxLiveShaderModules
                  : initPayload.maxLive !== undefined ? initPayload.maxLive
                    : options.maxLive !== undefined ? options.maxLive : resolveSiblingModule('PlayGta6ShaderModuleLru', './shader_module_lru.js')?.resolveWorkerMaxLiveModules?.(initPayload.shaderModuleMb ?? options.shaderModuleMb) ?? 1024,
        maxResidentWgslBytes:
          initPayload.maxResidentWgslBytes !== undefined ? initPayload.maxResidentWgslBytes
            : options.maxResidentWgslBytes !== undefined ? options.maxResidentWgslBytes
              : initPayload.maxWgslBytes !== undefined ? initPayload.maxWgslBytes
                : options.maxWgslBytes !== undefined ? options.maxWgslBytes : resolveSiblingModule('PlayGta6ShaderModuleLru', './shader_module_lru.js')?.resolveWorkerWgslBudgetBytes?.(initPayload.shaderModuleMb ?? options.shaderModuleMb) ?? 16 * 1024 * 1024,
        shaderCompileSliceBudgetMs:
          initPayload.shaderCompileSliceBudgetMs !== undefined
            ? initPayload.shaderCompileSliceBudgetMs
            : options.shaderCompileSliceBudgetMs,
        maxPendingRangedPipelines:
          initPayload.maxPendingRangedPipelines !== undefined
            ? initPayload.maxPendingRangedPipelines
            : options.maxPendingRangedPipelines,
        deferRangedFallbackPipelines:
          initPayload.deferRangedFallbackPipelines !== undefined
            ? initPayload.deferRangedFallbackPipelines
            : options.deferRangedFallbackPipelines,
        coalescePresents:
          initPayload.coalescePresents !== undefined
            ? initPayload.coalescePresents
            : initPayload.coalescePresent !== undefined
              ? initPayload.coalescePresent
              : options.coalescePresents,
        promote1DTo2D:
          initPayload.promote1DTo2D !== undefined
            ? initPayload.promote1DTo2D
            : options.promote1DTo2D,
        perfProfile: resolvedInitPerfProfile,
        perfProfileApi: initPayload.perfProfileApi ?? options.perfProfileApi,
        displayBounds: resolvedInitDisplayBounds,
        visualProbe,
        visualProbeOptions: resolvedVisualProbe.options, onDeviceRecovered: initPayload.onDeviceRecovered ?? options.onDeviceRecovered, deviceRecoveryGenSlot: initPayload.deviceRecoveryGenSlot ?? options.deviceRecoveryGenSlot, deviceRecoveryGenIndex: initPayload.deviceRecoveryGenIndex ?? options.deviceRecoveryGenIndex,
      });
      state.processor._visualProbe = visualProbe;
      state.processor.visualProbe = visualProbe;
      if (resolvedVisualProbe.options && typeof resolvedVisualProbe.options.logFn === 'function') {
        state.processor._visualProbeLogFn = resolvedVisualProbe.options.logFn;
      }
      if (state.processor._passDispatch) {
        state.processor._passDispatch._visualProbe = visualProbe;
      }
      bindProcessorValidationErrors(state.processor);
      const initProc = state.processor;
      if (initProc.asyncPipelineCache && typeof initProc.asyncPipelineCache.setHasPendingGraphicsWork === 'function') {
        initProc.asyncPipelineCache.setHasPendingGraphicsWork(() => Boolean(initProc._resourceOps && typeof initProc._resourceOps.hasPendingGraphicsWork === 'function' && initProc._resourceOps.hasPendingGraphicsWork(initProc)));
      }
      bindProcessorPrewarmBridge(state.processor, initPayload);
      const remapCache = initPayload.remapCache ?? options.remapCache; if (Number.isInteger(remapCache) && remapCache >= 256 && remapCache <= 65536) state.processor._remapCacheLimit = remapCache; installPacketExtensions(state.processor); // #2419 opt-in layout:'auto' remap cache size (?remapCache=N), read by installRenderStatePackets
      resolveSiblingModule('PlayGta6GpuSubmitBreadcrumbs', './gpu_submit_breadcrumbs.js')?.installIfEnabled(device, state.processor, initPayload.gpuBreadcrumbs ?? options.gpuBreadcrumbs); // #2419 opt-in submit breadcrumbs
      resolveSiblingModule('PlayGta6GpuSubmitCap', './gpu_submit_cap.js')?.installIfEnabled(state.processor, initPayload.submitCap ?? options.submitCap); resolveSiblingModule('PlayGta6ShaderModuleChurn', './shader_module_churn.js')?.installIfEnabled(device, state.processor, initPayload.shaderChurn ?? options.shaderChurn); resolveSiblingModule('PlayGta6GpuPassTimestamps', './gpu_pass_timestamps.js')?.installIfEnabled(device, state.processor, initPayload.gpuPassTime ?? options.gpuPassTime); resolveSiblingModule('PlayGta6FrameGraphTracer', './frame_graph_tracer.js')?.installIfEnabled(device, state.processor, initPayload.frameGraphTrace ?? options.frameGraphTrace); resolveSiblingModule('PlayGta6WgslPackMeta', './wgsl_pack_meta.js')?.installIfEnabled(state.processor, initPayload.wgslPackMeta ?? options.wgslPackMeta); resolveSiblingModule('PlayGta6GpuSubmitBatch', './gpu_submit_batch.js')?.installIfEnabled(device, state.processor, initPayload.submitBatch ?? options.submitBatch); // #2419 opt-in smaller submits; shader-module churn counters; per-pass GPU timestamps; 1-frame backwards swapchain tracer; precomputed pack WGSL metadata (on by default); chunk batching
      const bgFastPath = (initPayload.bgFastPath ?? options.bgFastPath) !== false; resolveSiblingModule('PlayGta6PassBindGroupDedup', './pass_bind_group_dedup.js')?.install(bgFastPath); if (!bgFastPath) state.processor._replayBgLazyOpt = state.processor._replayBgLazy = false; if (initPayload.computeNoSkip ?? options.computeNoSkip) state.processor._computeNoSkip = true; resolveSiblingModule('PlayGta6PresentPolicy', './present_policy.js')?.installIfEnabled(state.processor, initPayload.presentPolicy ?? options.presentPolicy); // #2419: setBindGroup dedup + lazy replay bind groups (?bgFastPath=0: off, dedup only counts); opt-in computeNoSkip builds pending compute pipelines synchronously instead of skipping dispatches; ?presentPolicy re-presents the last fully rendered frame
      if (initPayload.bgTrace ?? options.bgTrace) resolveSiblingModule('PlayGta6BindGroupLifecycleTrace', './bind_group_lifecycle_trace.js')?.installIfEnabled(state.processor, true); // #2419 opt-in bind-group id lifecycle trace
      if (initPayload.rbTrace ?? options.rbTrace) resolveSiblingModule('PlayGta6ReadbackStallTrace', './readback_stall_trace.js')?.installIfEnabled(state.processor, true); // #2419 opt-in read-back / drain stall trace
      if (initPayload.gpuObjLog ?? options.gpuObjLog) resolveSiblingModule('PlayGta6GpuObjectCensus', './gpu_object_census.js')?.installIfEnabled(state.processor, true); // #2419 opt-in WebGPU object census
      if (initPayload.gpuCallTiming ?? options.gpuCallTiming) resolveSiblingModule('PlayGta6GpuCallTiming', './gpu_call_timing.js')?.installIfEnabled(state.processor, true); resolveSiblingModule('PlayGta6PresentPipelineWait', './present_pipeline_wait.js')?.installForWorker(state.processor, initPayload.pipelineWaitMs ?? options.pipelineWaitMs, initPayload.pipelineWaitAll ?? options.pipelineWaitAll); // #2419 opt-in WebGPU call timing; triple-bounded TDR-safe default pipeline wait (?pipelineWaitMs=0 disables, ?pipelineWaitMs=X overrides)
      resolveSiblingModule('PlayGta6WgpuTwinLazyRefresh', './wgpu_twin_lazy_refresh.js')?.installIfEnabled(state.processor, initPayload.twinLazy ?? options.twinLazy); // #2419 lazy texture-twin refresh, on unless ?twinLazy=0
      resolveSiblingModule('PlayGta6RingDrainSlicer', './ring_drain_slicer.js')?.install(state.processor, initPayload.drainSliceMs ?? options.drainSliceMs); // #2419 time-sliced ring drain (?drainSliceMs=, 0 = off)
      if (state.attachedRing) {
        state.processor.attachRing(state.attachedRing);
      }
      if (state.pendingGuestMemory && typeof state.processor.attachGuestMemory === 'function') {
        state.processor.attachGuestMemory(state.pendingGuestMemory);
      }

      await preloadBootShaderAssets(state.processor, initPayload);
      state.preloadedInDefaultInit = true;

      const info = adapter.info
        ? `${adapter.info.vendor || 'gpu'} ${adapter.info.architecture || ''}`.trim()
        : gpuAdapter && (gpuAdapter.vendor || gpuAdapter.architecture)
          ? `${gpuAdapter.vendor || 'gpu'} ${gpuAdapter.architecture || ''}`.trim()
          : 'WebGPU';
      postMessage({
        ready: true,
        adapter: info,
        gpuAdapter,
        adapterLimits: (adapter.limits || (device && device.limits)) ? { maxBufferSize: Number((adapter.limits || device.limits).maxBufferSize) || 0, maxStorageBufferBindingSize: Number((adapter.limits || device.limits).maxStorageBufferBindingSize) || 0, maxTextureDimension2D: Number((adapter.limits || device.limits).maxTextureDimension2D) || 0 } : null,
        features: enabledFeatures,
        hasSubgroups,
        subgroupMinSize,
        subgroupMaxSize,
      });
      return state.processor;
    }

    return {
      detachWorkerPrewarmBridge,
      pumpWorkerPrewarmBridge,
      bindProcessorPrewarmBridge,
      deriveInterstageReflectionUrl,
      preloadBootShaderAssets,
      installPacketExtensions,
      defaultRecoverGpuDevice,
      runDeviceRecovery,
      handleProcessorDeviceLost,
      bindProcessorDeviceLoss,
      defaultInitGpu,
      getDeviceRecoveryInFlight: () => deviceRecoveryInFlight,
      clearBoundDeviceLossProcessor: (prev) => {
        if (boundDeviceLossProcessor === prev) {
          boundDeviceLossProcessor = null;
        }
      },
      resetDeviceRecoveryState: () => {
        deviceRecoveryInFlight = null;
        boundDeviceLossProcessor = null;
      },
    };
  }

  const exportedApi = Object.freeze({
    createWgpuWorkerInitHelpers,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuWorkerInit = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
