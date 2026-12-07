// Sibling module and subsystem resolvers for the WebGPU command processor worker.
// Dual Browser classic Web Worker (importScripts + globalThis.PlayGta6WgpuWorkerResolvers)
// and Node.js CommonJS (module.exports) compatible.

(function (globalScope) {
  'use strict';

  if (globalScope && globalScope.PlayGta6WgpuWorkerResolvers) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6WgpuWorkerResolvers;
    }
    return;
  }

  let compileConcurrencyGateMod = null;
  if (typeof globalThis !== 'undefined' && globalThis.PlayGta6CompileConcurrencyGate) {
    compileConcurrencyGateMod = globalThis.PlayGta6CompileConcurrencyGate;
  } else if (typeof importScripts === 'function') {
    try {
      importScripts('./compile_concurrency_gate.js');
      if (typeof globalThis !== 'undefined' && globalThis.PlayGta6CompileConcurrencyGate) {
        compileConcurrencyGateMod = globalThis.PlayGta6CompileConcurrencyGate;
      }
    } catch (_) {
      // Optional compile_concurrency_gate.js unavailable in isolated worker mock.
    }
  } else if (typeof require === 'function') {
    try {
      compileConcurrencyGateMod = require('./compile_concurrency_gate.js') || null;
    } catch (_) {
      // Optional compile_concurrency_gate.js unavailable.
    }
  }

  function isPlainArrayBuffer(value) {
    if (!value || typeof value !== 'object') {
      return false;
    }
    if (
      typeof SharedArrayBuffer !== 'undefined' &&
      (value instanceof SharedArrayBuffer ||
        Object.prototype.toString.call(value) === '[object SharedArrayBuffer]')
    ) {
      return false;
    }
    return (
      value instanceof ArrayBuffer ||
      Object.prototype.toString.call(value) === '[object ArrayBuffer]'
    );
  }

  const RECYCLE_CMD_BUFFER_MIN_BYTES = 256 * 1024;
  const RECYCLE_CMD_BUFFER_MAX_BYTES = 32 * 1024 * 1024;

  function defaultNowMs() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  function resolveSubsystemCtor(injectedCtor, globalNamespace, exportName, scriptRelPath) {
    if (typeof injectedCtor === 'function') {
      return injectedCtor;
    }
    if (
      typeof globalThis !== 'undefined' &&
      globalThis[globalNamespace] &&
      typeof globalThis[globalNamespace][exportName] === 'function'
    ) {
      return globalThis[globalNamespace][exportName];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(scriptRelPath);
        if (
          typeof globalThis !== 'undefined' &&
          globalThis[globalNamespace] &&
          typeof globalThis[globalNamespace][exportName] === 'function'
        ) {
          return globalThis[globalNamespace][exportName];
        }
      } catch (_) {
        // Optional helper script unavailable in this worker environment.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(scriptRelPath);
        if (mod && typeof mod[exportName] === 'function') {
          return mod[exportName];
        }
      } catch (_) {
        // Optional helper module unavailable.
      }
    }
    return null;
  }

  function resolvePrewarmBridgeApi(injectedApi) {
    if (injectedApi && typeof injectedApi === 'object' && typeof injectedApi.attachPrewarmBridge === 'function') {
      return injectedApi;
    }
    if (typeof injectedApi === 'function') {
      return {
        attachPrewarmBridge: injectedApi,
        PREWARM_MSG_REQUEST: 'prewarm-task',
        PREWARM_MSG_RESULT: 'prewarm-task-result',
      };
    }
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6PrewarmBridge &&
      typeof globalThis.PlayGta6PrewarmBridge.attachPrewarmBridge === 'function'
    ) {
      return globalThis.PlayGta6PrewarmBridge;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./prewarm_bridge.js');
        if (
          typeof globalThis !== 'undefined' &&
          globalThis.PlayGta6PrewarmBridge &&
          typeof globalThis.PlayGta6PrewarmBridge.attachPrewarmBridge === 'function'
        ) {
          return globalThis.PlayGta6PrewarmBridge;
        }
      } catch (_) {
        // Optional prewarm_bridge.js unavailable in this worker environment.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./prewarm_bridge.js');
        if (mod && typeof mod.attachPrewarmBridge === 'function') {
          return mod;
        }
      } catch (_) {
        // Optional prewarm_bridge.js unavailable.
      }
    }
    return null;
  }

  function resolvePerfProfileApi(injectedApi) {
    if (injectedApi && typeof injectedApi === 'object' && typeof injectedApi.coercePerfProfile === 'function') {
      return injectedApi;
    }
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6PerfProfile &&
      typeof globalThis.PlayGta6PerfProfile.coercePerfProfile === 'function'
    ) {
      return globalThis.PlayGta6PerfProfile;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./perf_profile.js');
        if (
          typeof globalThis !== 'undefined' &&
          globalThis.PlayGta6PerfProfile &&
          typeof globalThis.PlayGta6PerfProfile.coercePerfProfile === 'function'
        ) {
          return globalThis.PlayGta6PerfProfile;
        }
      } catch (_) {
        // Optional perf_profile.js unavailable in this worker environment.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./perf_profile.js');
        if (mod && typeof mod.coercePerfProfile === 'function') {
          return mod;
        }
      } catch (_) {
        // Optional perf_profile.js unavailable.
      }
    }
    return null;
  }

  function resolveGpuDetilerApi(injectedApi) {
    if (
      injectedApi &&
      typeof injectedApi === 'object' &&
      (typeof injectedApi.GpuTextureDetiler === 'function' ||
        typeof injectedApi.detile2DReference === 'function')
    ) {
      return injectedApi;
    }
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6GpuDetiler &&
      (typeof globalThis.PlayGta6GpuDetiler.GpuTextureDetiler === 'function' ||
        typeof globalThis.PlayGta6GpuDetiler.detile2DReference === 'function')
    ) {
      return globalThis.PlayGta6GpuDetiler;
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./gpu_row_repacker.js');
      } catch (_) {
        // Optional gpu_row_repacker.js unavailable in this worker environment.
      }
      try {
        importScripts('./gpu_detiler.js');
        if (
          typeof globalThis !== 'undefined' &&
          globalThis.PlayGta6GpuDetiler &&
          (typeof globalThis.PlayGta6GpuDetiler.GpuTextureDetiler === 'function' ||
            typeof globalThis.PlayGta6GpuDetiler.detile2DReference === 'function')
        ) {
          return globalThis.PlayGta6GpuDetiler;
        }
      } catch (_) {
        // Optional gpu_detiler.js unavailable in this worker environment.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./gpu_detiler.js');
        if (
          mod &&
          typeof mod === 'object' &&
          (typeof mod.GpuTextureDetiler === 'function' ||
            typeof mod.detile2DReference === 'function')
        ) {
          return mod;
        }
      } catch (_) {
        // Optional gpu_detiler.js unavailable.
      }
    }
    return null;
  }

  function resolveWorkerModuleApi(injectedApi, globalNamespace, primaryExport, factoryExport, scriptRelPath) {
    if (typeof injectedApi === 'function') {
      return { [primaryExport]: injectedApi };
    }
    const hasApi = (obj) =>
      Boolean(
        obj &&
          typeof obj === 'object' &&
          (typeof obj[primaryExport] === 'function' || typeof obj[factoryExport] === 'function')
      );
    if (hasApi(injectedApi)) {
      return injectedApi;
    }
    if (typeof globalThis !== 'undefined' && hasApi(globalThis[globalNamespace])) {
      return globalThis[globalNamespace];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(scriptRelPath);
        if (typeof globalThis !== 'undefined' && hasApi(globalThis[globalNamespace])) {
          return globalThis[globalNamespace];
        }
      } catch (_) {
        // Optional helper unavailable in this worker environment.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(scriptRelPath);
        if (hasApi(mod)) {
          return mod;
        }
      } catch (_) {
        // Optional helper unavailable.
      }
    }
    return null;
  }

  function resolveMemoryPressureApi(injectedApi) {
    return resolveWorkerModuleApi(
      injectedApi,
      'PlayGta6MemoryPressure',
      'MemoryPressureController',
      'createMemoryPressureController',
      './memory_pressure.js'
    );
  }

  function resolveReplayShadowsApi(injectedApi) {
    return resolveWorkerModuleApi(
      injectedApi,
      'PlayGta6WgpuReplayShadows',
      'WgpuReplayShadows',
      'createWgpuReplayShadows',
      './wgpu_replay_shadows.js'
    );
  }

  function resolveWgpuStagingPoolApi(injectedApi) {
    return resolveWorkerModuleApi(
      injectedApi,
      'PlayGta6WgpuStagingPool',
      'WgpuStagingPool',
      'createWgpuStagingPool',
      './wgpu_staging_pool.js'
    );
  }

  function resolveWgpuPresentSurfaceApi(injectedApi) {
    return resolveWorkerModuleApi(
      injectedApi,
      'PlayGta6WgpuPresentSurface',
      'WgpuPresentSurface',
      'createWgpuPresentSurface',
      './wgpu_present_surface.js'
    );
  }

  function resolveWgpuFallbackShadersApi(injectedApi) {
    return resolveWorkerModuleApi(
      injectedApi,
      'PlayGta6WgpuFallbackShaders',
      'WgpuFallbackShaders',
      'createWgpuFallbackShaders',
      './wgpu_fallback_shaders.js'
    );
  }

  function resolveWgpuDeviceRecoveryApi(injectedApi) {
    return resolveWorkerModuleApi(
      injectedApi,
      'PlayGta6WgpuDeviceRecovery',
      'WgpuDeviceRecovery',
      'createWgpuDeviceRecovery',
      './wgpu_device_recovery.js'
    );
  }

  function resolveWgpuResourceOpsApi(injectedApi) {
    return resolveWorkerModuleApi(
      injectedApi,
      'PlayGta6WgpuResourceOps',
      'WgpuResourceOps',
      'createWgpuResourceOps',
      './wgpu_resource_ops.js'
    );
  }

  function resolveWgpuPassDispatchApi(injectedApi) {
    return resolveWorkerModuleApi(
      injectedApi,
      'PlayGta6WgpuPassDispatch',
      'WgpuPassDispatch',
      'createWgpuPassDispatch',
      './wgpu_pass_dispatch.js'
    );
  }

  function coerceWgpuPerfProfile(profileOrName, injectedApi) {
    const api = resolvePerfProfileApi(injectedApi);
    if (api && typeof api.coercePerfProfile === 'function') {
      return api.coercePerfProfile(profileOrName);
    }
    if (profileOrName && typeof profileOrName === 'object') {
      return Object.freeze({ ...profileOrName });
    }
    throw new TypeError(
      'perfProfile must be a preset name ("low" | "balanced" | "high" | "auto") or profile object'
    );
  }

  function resolvePipelineCacheHelper(exportName) {
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6PipelineCache &&
      typeof globalThis.PlayGta6PipelineCache[exportName] === 'function'
    ) {
      return globalThis.PlayGta6PipelineCache[exportName];
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./pipeline_cache.js');
        if (mod && typeof mod[exportName] === 'function') {
          return mod[exportName];
        }
      } catch (_) {
        // Optional pipeline_cache.js unavailable.
      }
    }
    return null;
  }

  const DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES = 2;

  function resolveGpuRingBuffer(injectedCtor) {
    if (typeof injectedCtor === 'function') {
      return injectedCtor;
    }
    if (
      typeof globalThis !== 'undefined' &&
      globalThis.PlayGta6GpuRing &&
      typeof globalThis.PlayGta6GpuRing.GpuRingBuffer === 'function'
    ) {
      return globalThis.PlayGta6GpuRing.GpuRingBuffer;
    }
    if (typeof importScripts === 'function') {
      importScripts('./gpu_ring.js');
      if (
        typeof globalThis !== 'undefined' &&
        globalThis.PlayGta6GpuRing &&
        typeof globalThis.PlayGta6GpuRing.GpuRingBuffer === 'function'
      ) {
        return globalThis.PlayGta6GpuRing.GpuRingBuffer;
      }
    }
    if (typeof require === 'function') {
      const mod = require('./gpu_ring.js');
      if (mod && typeof mod.GpuRingBuffer === 'function') {
        return mod.GpuRingBuffer;
      }
    }
    throw new Error('GpuRingBuffer unavailable; load ./gpu_ring.js or inject GpuRingBuffer');
  }

  function resolveMaxConcurrentCompilesOption(options) {
    if (compileConcurrencyGateMod && typeof compileConcurrencyGateMod.resolveWorkerCompileCap === 'function') {
      return compileConcurrencyGateMod.resolveWorkerCompileCap(options, DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES);
    }
    if (options && typeof options === 'object') {
      const raw = options.maxConcurrentCompiles !== undefined ? options.maxConcurrentCompiles : options.maxConcurrentPipelineCompiles;
      if (raw === 0 || (Number.isInteger(raw) && raw >= 1)) return raw;
    }
    return DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES;
  }

  const exportedApi = Object.freeze({
    isPlainArrayBuffer,
    RECYCLE_CMD_BUFFER_MIN_BYTES,
    RECYCLE_CMD_BUFFER_MAX_BYTES,
    defaultNowMs,
    resolveSubsystemCtor,
    resolvePrewarmBridgeApi,
    resolvePerfProfileApi,
    resolveGpuDetilerApi,
    resolveWorkerModuleApi,
    resolveMemoryPressureApi,
    resolveReplayShadowsApi,
    resolveWgpuStagingPoolApi,
    resolveWgpuPresentSurfaceApi,
    resolveWgpuFallbackShadersApi,
    resolveWgpuDeviceRecoveryApi,
    resolveWgpuResourceOpsApi,
    resolveWgpuPassDispatchApi,
    coerceWgpuPerfProfile,
    resolvePipelineCacheHelper,
    DEFAULT_MAX_CONCURRENT_PIPELINE_COMPILES,
    resolveGpuRingBuffer,
    resolveMaxConcurrentCompilesOption,
  });

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6WgpuWorkerResolvers = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
