// Async stage waiter, immediate-pin-on-resolve LRU guard, lifecycle hook builder, and
// __pg6Shader metadata helper extracted from web/workers/pipeline_packet_codec.js.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts -> globalThis.PlayGta6PipelineDeferredStageWaiter) and Node.js CommonJS
// (module.exports), with zero leaked top-level lexical bindings.

(function (globalScope) {
  'use strict';

  if (
    globalScope &&
    typeof globalScope === 'object' &&
    globalScope.PlayGta6PipelineDeferredStageWaiter &&
    typeof globalScope.PlayGta6PipelineDeferredStageWaiter.buildAsyncCompileLifecycleOptions === 'function'
  ) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = globalScope.PlayGta6PipelineDeferredStageWaiter;
    }
    return;
  }

  const MAX_STAGE_REFETCH_RETRIES = 4;

  function defaultEnsureShaderModule(handler, shaderId) {
    if (handler && handler.processor && typeof handler.processor.ensureShaderModule === 'function') {
      return handler.processor.ensureShaderModule(shaderId);
    }
    return handler && handler.processor && handler.processor.shaderModules
      ? handler.processor.shaderModules.get(shaderId) || null
      : null;
  }

  function attachPg6ShaderMeta(mod, hash, code) {
    if (!mod || typeof mod !== 'object') return mod;
    const bytes =
      typeof code === 'string'
        ? code.length
        : typeof code === 'number' && Number.isFinite(code) && code >= 0
          ? Math.floor(code)
          : 0;
    try {
      Object.defineProperty(mod, '__pg6Shader', {
        value: { hash: typeof hash === 'string' && hash.length > 0 ? hash : null, bytes },
        configurable: true,
      });
    } catch (_) {
      // Non-extensible test double shader modules: leave untagged.
    }
    return mod;
  }

  function getInFlightRangedPromise(proc, shaderId) {
    if (!proc || !shaderId) return null;
    const map = proc._inFlightRangedShaders;
    if (!map || typeof map.get !== 'function') return null;
    const rec = map.get(shaderId);
    return rec && rec.promise && typeof rec.promise.then === 'function' ? rec.promise : null;
  }

  function isShaderPermanentlyFailed(proc, shaderId) {
    const entry = proc && proc.shaderModules ? proc.shaderModules.get(shaderId) : null;
    return !entry || Boolean(entry.rangedFailed || entry.oversizedRejected);
  }

  function markSlotAwaitedIfPossible(proc, shaderId) {
    if (!proc || !shaderId) return false;
    const ops = proc._resourceOps;
    return Boolean(ops && typeof ops.markRangedShaderAwaitedBySlot === 'function' && ops.markRangedShaderAwaitedBySlot(proc, shaderId));
  }

  function pinTokenForActiveCompile(handler, token) {
    if (!token || token._pinned) return;
    const proc = handler && handler.processor;
    if (!proc || typeof proc._pinShaderModuleIds !== 'function') return;
    const rawA = token._rawShaderIdA || 0;
    const rawB = token._rawShaderIdB && token._rawShaderIdB !== rawA ? token._rawShaderIdB : 0;
    const lru = proc._shaderModuleLru;
    let pinA = rawA;
    let pinB = rawB;
    if (lru && typeof lru.has === 'function') {
      pinA = rawA && lru.has(rawA) ? rawA : 0;
      pinB = rawB && lru.has(rawB) ? rawB : 0;
    }
    if (pinA || pinB) {
      proc._pinShaderModuleIds(pinA, pinB);
      token.shaderIdA = pinA;
      token.shaderIdB = pinB;
      token._pinned = true;
    }
  }

  function unpinTokenIfOwned(handler, pending, id, token) {
    if (!token) return;
    const isCurrentOwner = pending && pending.get(id) === token;
    const hadPin = Boolean(token._pinned || token.shaderIdA || token.shaderIdB);
    const idA = token.shaderIdA;
    const idB = token.shaderIdB;
    token.shaderIdA = 0;
    token.shaderIdB = 0;
    token._pinned = false;
    if (isCurrentOwner && hadPin && handler && handler.processor && typeof handler.processor._unpinShaderModuleIds === 'function') {
      handler.processor._unpinShaderModuleIds(idA, idB);
    }
  }

  function createTempStagePinTracker(proc) {
    let pinnedA = 0;
    let pinnedB = 0;
    let released = false;
    const lru = proc && proc._shaderModuleLru;
    const canPin = Boolean(proc && typeof proc._pinShaderModuleIds === 'function');
    const canUnpin = Boolean(proc && typeof proc._unpinShaderModuleIds === 'function');

    function pin(shaderId) {
      if (released || !canPin || !shaderId) return false;
      if (shaderId === pinnedA || shaderId === pinnedB) return true;
      if (lru && typeof lru.has === 'function' && !lru.has(shaderId)) return false;
      proc._pinShaderModuleIds(shaderId, 0);
      if (pinnedA === 0) pinnedA = shaderId;
      else if (pinnedB === 0) pinnedB = shaderId;
      return true;
    }

    function release() {
      if (released) return;
      released = true;
      const a = pinnedA;
      const b = pinnedB;
      pinnedA = 0;
      pinnedB = 0;
      if (canUnpin && (a || b)) proc._unpinShaderModuleIds(a, b);
    }

    return { pin, release };
  }

  function resolveStageSyncOrAsync(handler, proc, shaderId, ensureFn) {
    const entry = ensureFn(handler, shaderId);
    if (entry && entry.module) return { status: 'ready', entry };
    let inFlightPromise = getInFlightRangedPromise(proc, shaderId);
    if (!inFlightPromise && proc && typeof proc._isRangedShaderPending === 'function' && proc._isRangedShaderPending(shaderId)) {
      const cur = proc.shaderModules ? proc.shaderModules.get(shaderId) : null;
      if (cur && cur.lazyRanged && typeof proc._triggerLazyRangedShaderResolve === 'function') {
        proc._triggerLazyRangedShaderResolve(shaderId, cur);
        inFlightPromise = getInFlightRangedPromise(proc, shaderId);
      }
    }
    if (inFlightPromise) {
      markSlotAwaitedIfPossible(proc, shaderId);
      return { status: 'pending', promise: inFlightPromise };
    }
    return { status: 'failed' };
  }

  function awaitStagePromise(handler, proc, shaderId, initialPromise, ensureFn, isAliveFn, onReadyFn) {
    function step(promise, attempt) {
      return Promise.resolve(promise).then(
        () => {
          if (typeof isAliveFn === 'function' && !isAliveFn()) return false;
          const refreshed = ensureFn(handler, shaderId);
          if (refreshed && refreshed.module) {
            onReadyFn(refreshed.module);
            return true;
          }
          if (attempt < MAX_STAGE_REFETCH_RETRIES && !isShaderPermanentlyFailed(proc, shaderId)) {
            const retryPromise = getInFlightRangedPromise(proc, shaderId);
            if (retryPromise) {
              markSlotAwaitedIfPossible(proc, shaderId);
              return step(retryPromise, attempt + 1);
            }
          }
          return false;
        },
        () => false
      );
    }
    return step(initialPromise, 0);
  }

  function reattachDetachedStageModule(handler, proc, shaderId, assignFn, pinStageFn, ensureShaderModuleFn, isAliveFn) {
    const ensureFn = typeof ensureShaderModuleFn === 'function' ? ensureShaderModuleFn : defaultEnsureShaderModule;
    const res = resolveStageSyncOrAsync(handler, proc, shaderId, ensureFn);
    if (res.status === 'ready') {
      assignFn(res.entry.module);
      return null;
    }
    if (res.status === 'pending') {
      return awaitStagePromise(handler, proc, shaderId, res.promise, ensureFn, isAliveFn, (mod) => {
        assignFn(mod);
        if (typeof pinStageFn === 'function') pinStageFn(shaderId);
      });
    }
    return false;
  }

  function runDeferredBuildWithStageWait(opts) {
    const { handler, stageIdA, stageIdB = 0, ensureShaderModule, buildSync, ctx = null } = opts;
    const proc = handler ? handler.processor : null;
    const ensureFn = typeof ensureShaderModule === 'function' ? ensureShaderModule : defaultEnsureShaderModule;
    const hasB = Boolean(stageIdB && stageIdB !== stageIdA);

    const resA = resolveStageSyncOrAsync(handler, proc, stageIdA, ensureFn);
    if (resA.status === 'failed') return { cancel: true };
    const resB = hasB ? resolveStageSyncOrAsync(handler, proc, stageIdB, ensureFn) : null;
    if (hasB && resB.status === 'failed') return { cancel: true };

    if (resA.status === 'ready' && (!hasB || resB.status === 'ready')) {
      const built = buildSync();
      return !built || built.cancel === true || !built.descriptor ? { cancel: true } : built;
    }

    const tempPins = createTempStagePinTracker(proc);
    if (ctx && typeof ctx.onRegisterTempPinRelease === 'function') ctx.onRegisterTempPinRelease(tempPins.release);
    if (resA.status === 'ready') tempPins.pin(stageIdA);
    if (hasB && resB.status === 'ready') tempPins.pin(stageIdB);

    const isAliveFn = ctx && typeof ctx.isAlive === 'function' ? ctx.isAlive : null;
    const waitA =
      resA.status === 'pending'
        ? awaitStagePromise(handler, proc, stageIdA, resA.promise, ensureFn, isAliveFn, () => tempPins.pin(stageIdA))
        : true;
    const waitB =
      hasB && resB.status === 'pending'
        ? awaitStagePromise(handler, proc, stageIdB, resB.promise, ensureFn, isAliveFn, () => tempPins.pin(stageIdB))
        : true;

    return Promise.all([waitA, waitB]).then(
      ([okA, okB]) => {
        try {
          if (!okA || !okB || (isAliveFn && !isAliveFn())) return { cancel: true };
          const built = buildSync();
          if (!built || built.cancel === true || !built.descriptor) return { cancel: true };
          if (ctx && typeof ctx.onBuiltReady === 'function') ctx.onBuiltReady();
          return built;
        } finally {
          tempPins.release();
        }
      },
      () => {
        tempPins.release();
        return { cancel: true };
      }
    );
  }

  function detachQueuedStageModules(asyncCache, proc, isCompute, descriptor, fallbackDescriptor, shaderIdA, shaderIdB, isLruManagedFn) {
    let detachA = false;
    let detachB = false;
    if (
      asyncCache.coalesceByDescriptor !== true &&
      typeof asyncCache.isAtCapacity === 'function' &&
      asyncCache.isAtCapacity() &&
      descriptor &&
      typeof descriptor === 'object' &&
      proc &&
      proc.shaderModules
    ) {
      if (isCompute) {
        const csEntry = shaderIdA ? proc.shaderModules.get(shaderIdA) : null;
        if (descriptor.compute && isLruManagedFn(proc, shaderIdA, csEntry, descriptor.compute.module)) {
          detachA = true;
          descriptor.compute.module = null;
          if (fallbackDescriptor && fallbackDescriptor.compute) fallbackDescriptor.compute.module = null;
        }
      } else {
        const vsEntry = shaderIdA ? proc.shaderModules.get(shaderIdA) : null;
        if (descriptor.vertex && isLruManagedFn(proc, shaderIdA, vsEntry, descriptor.vertex.module)) {
          detachA = true;
          descriptor.vertex.module = null;
          if (fallbackDescriptor && fallbackDescriptor.vertex) fallbackDescriptor.vertex.module = null;
        }
        const fsEntry = shaderIdB ? proc.shaderModules.get(shaderIdB) : null;
        if (descriptor.fragment && isLruManagedFn(proc, shaderIdB, fsEntry, descriptor.fragment.module)) {
          detachB = true;
          descriptor.fragment.module = null;
          if (fallbackDescriptor && fallbackDescriptor.fragment) fallbackDescriptor.fragment.module = null;
        }
      }
    }
    return { detachA, detachB, detachedAny: detachA || detachB };
  }

  function reattachDetachedStagesForStart(opts) {
    const {
      handler, proc, pending, id, token, waiterCount, isCompute,
      detachA, detachB, shaderIdA, shaderIdB, descriptor, fallbackDescriptor,
      ensureShaderModule, onRegisterTempPinRelease,
    } = opts;

    let tempPins = null;
    let abortedSync = false;
    const isAlive = () => !abortedSync && (pending.get(id) === token || waiterCount > 1);
    const pinOnAsyncResolve = (sid) => { if (tempPins) tempPins.pin(sid); };

    let syncReadyA = false;
    let syncReadyB = false;
    let waitA = null;
    let waitB = null;

    if (detachA) {
      const resA = reattachDetachedStageModule(handler, proc, shaderIdA, (mod) => {
        if (abortedSync) return;
        if (isCompute) {
          if (descriptor.compute) descriptor.compute.module = mod;
          if (fallbackDescriptor && fallbackDescriptor.compute) fallbackDescriptor.compute.module = mod;
        } else {
          if (descriptor.vertex) descriptor.vertex.module = mod;
          if (fallbackDescriptor && fallbackDescriptor.vertex) fallbackDescriptor.vertex.module = mod;
        }
      }, pinOnAsyncResolve, ensureShaderModule, isAlive);
      if (resA === false) { abortedSync = true; return { cancel: true }; }
      if (resA) waitA = resA;
      else syncReadyA = true;
    }

    if (detachB) {
      const resB = reattachDetachedStageModule(handler, proc, shaderIdB, (mod) => {
        if (abortedSync) return;
        if (descriptor.fragment) descriptor.fragment.module = mod;
        if (fallbackDescriptor && fallbackDescriptor.fragment) fallbackDescriptor.fragment.module = mod;
      }, pinOnAsyncResolve, ensureShaderModule, isAlive);
      if (resB === false) { abortedSync = true; return { cancel: true }; }
      if (resB) waitB = resB;
      else syncReadyB = true;
    }

    if (waitA || waitB) {
      tempPins = createTempStagePinTracker(proc);
      if (typeof onRegisterTempPinRelease === 'function') onRegisterTempPinRelease(tempPins.release);
      if (syncReadyA) tempPins.pin(shaderIdA);
      if (syncReadyB) tempPins.pin(shaderIdB);
      return Promise.all([waitA || true, waitB || true]).then(
        ([okA, okB]) => {
          try {
            const stillOwner = pending.get(id) === token;
            if (!okA || !okB || (!stillOwner && !(waiterCount > 1))) return { cancel: true };
            if (stillOwner) pinTokenForActiveCompile(handler, token);
            return { descriptor, fallbackDescriptor };
          } finally {
            tempPins.release();
          }
        },
        () => {
          tempPins.release();
          return { cancel: true };
        }
      );
    }

    if (pending.get(id) === token) pinTokenForActiveCompile(handler, token);
    return undefined;
  }

  function buildAsyncCompileLifecycleOptions(opts) {
    const {
      handler, asyncCache, proc, pending, id, token, isCompute, hasDeferredBuild,
      descriptor, fallbackDescriptor, dedupeKey, shaderIdA, shaderIdB,
      ensureShaderModule, isLruManagedPackShaderModule,
    } = opts;

    let releaseTempPins = null;
    const onSettle = () => {
      if (typeof releaseTempPins === 'function') {
        const rel = releaseTempPins;
        releaseTempPins = null;
        rel();
      }
      unpinTokenIfOwned(handler, pending, id, token);
      if (proc && typeof proc._evictColdShaderModules === 'function') proc._evictColdShaderModules();
    };

    if (hasDeferredBuild) {
      const buildFn = descriptor._deferredBuild;
      if (typeof descriptor._clearDeferredState === 'function') token._onFinallyCleanup = descriptor._clearDeferredState;
      const compileOpts = {
        fallbackDescriptor: null,
        onStart: (_ownerId, waiterCount) => {
          const isOwnerAlive = pending.get(id) === token;
          if (!isOwnerAlive && !(waiterCount > 1)) return { cancel: true };
          const built = buildFn({
            isAlive: () => pending.get(id) === token || waiterCount > 1,
            onRegisterTempPinRelease: (fn) => { releaseTempPins = fn; },
            onBuiltReady: () => { if (pending.get(id) === token) pinTokenForActiveCompile(handler, token); },
          });
          if (built && typeof built.then === 'function') return built;
          if (!built || built.cancel === true || !built.descriptor) return { cancel: true };
          if (isOwnerAlive) pinTokenForActiveCompile(handler, token);
          return built;
        },
        onSettle,
      };
      if (dedupeKey !== null) compileOpts.dedupeKey = dedupeKey;
      return { compileOpts, detachedAny: false };
    }

    const { detachA, detachB, detachedAny } = detachQueuedStageModules(
      asyncCache, proc, isCompute, descriptor, fallbackDescriptor, shaderIdA, shaderIdB, isLruManagedPackShaderModule
    );
    const compileOpts = {
      fallbackDescriptor,
      onStart: (_ownerId, waiterCount) => {
        const isOwnerAlive = pending.get(id) === token;
        if (!isOwnerAlive && !(waiterCount > 1)) return { cancel: true };
        if (detachedAny) {
          return reattachDetachedStagesForStart({
            handler, proc, pending, id, token, waiterCount, isCompute,
            detachA, detachB, shaderIdA, shaderIdB, descriptor, fallbackDescriptor,
            ensureShaderModule, onRegisterTempPinRelease: (fn) => { releaseTempPins = fn; },
          });
        }
        if (isOwnerAlive) pinTokenForActiveCompile(handler, token);
        return undefined;
      },
      onSettle,
    };
    if (dedupeKey !== null) compileOpts.dedupeKey = dedupeKey;
    return { compileOpts, detachedAny };
  }

  const exportedApi = Object.freeze({
    MAX_STAGE_REFETCH_RETRIES,
    attachPg6ShaderMeta,
    markSlotAwaitedIfPossible,
    pinTokenForActiveCompile,
    unpinTokenIfOwned,
    createTempStagePinTracker,
    reattachDetachedStageModule,
    runDeferredBuildWithStageWait,
    reattachDetachedStagesForStart,
    buildAsyncCompileLifecycleOptions,
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6PipelineDeferredStageWaiter = exportedApi;
  if (globalScope && typeof globalScope === 'object' && globalScope !== globalThis) {
    globalScope.PlayGta6PipelineDeferredStageWaiter = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
