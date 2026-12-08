// Dual-source blending compat for render pipelines whose color target 0 blends with `src1`
// factors (D3D12 SRC1_COLOR / INV_SRC1_ALPHA / ...).
//
// RDNA2 has no dedicated dual-source export: the pixel shader exports the second blend source to
// MRT1 while the pipeline binds a single color target. The translator therefore emits
// `@location(0) mrt_0` and `@location(1) mrt_1`, which WebGPU rejects for `src1` factors (it needs
// `@location(0) @blend_src(0)` + `@location(0) @blend_src(1)`). This module rewrites those two
// outputs in place (exact), and, when the shader has no second source to give, provides the
// src1 -> src factor downgrade so the pipeline still validates instead of skipping its draws.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts -> globalThis.PlayGta6DualSourceBlendCompat) and Node.js CommonJS.

(function (globalScope) {
  'use strict';

  const DUAL_SOURCE_FACTOR_FALLBACKS = new Map([
    ['src1', 'src'],
    ['one-minus-src1', 'one-minus-src'],
    ['src1-alpha', 'src-alpha'],
    ['one-minus-src1-alpha', 'one-minus-src-alpha'],
  ]);
  const ENABLE_DIRECTIVE = 'enable dual_source_blending;';
  const RE_ENABLE_DIRECTIVE = /\benable\s+[^;]*\bdual_source_blending\b[^;]*;/;

  function componentUsesDualSource(comp) {
    return Boolean(
      comp &&
        (DUAL_SOURCE_FACTOR_FALLBACKS.has(comp.srcFactor) ||
          DUAL_SOURCE_FACTOR_FALLBACKS.has(comp.dstFactor))
    );
  }

  function targetUsesDualSource(target) {
    const blend = target && typeof target === 'object' ? target.blend : null;
    return Boolean(blend && (componentUsesDualSource(blend.color) || componentUsesDualSource(blend.alpha)));
  }

  function targetsUseDualSource(targets) {
    if (!Array.isArray(targets)) return false;
    for (let i = 0; i < targets.length; i += 1) {
      if (targetUsesDualSource(targets[i])) return true;
    }
    return false;
  }

  function downgradeComponent(comp) {
    if (!componentUsesDualSource(comp)) return comp;
    return {
      ...comp,
      srcFactor: DUAL_SOURCE_FACTOR_FALLBACKS.get(comp.srcFactor) || comp.srcFactor,
      dstFactor: DUAL_SOURCE_FACTOR_FALLBACKS.get(comp.dstFactor) || comp.dstFactor,
    };
  }

  // Returns a new targets array with every src1 factor mapped to its src equivalent, or the
  // input array unchanged when no target uses dual-source factors.
  function downgradeDualSourceTargets(targets) {
    if (!targetsUseDualSource(targets)) return targets;
    const out = new Array(targets.length);
    for (let i = 0; i < targets.length; i += 1) {
      const t = targets[i];
      out[i] = targetUsesDualSource(t)
        ? { ...t, blend: { color: downgradeComponent(t.blend.color), alpha: downgradeComponent(t.blend.alpha) } }
        : t;
    }
    return out;
  }

  function hasBlendSrcAttr(member) {
    const attrs = member && Array.isArray(member.attrs) ? member.attrs : [];
    for (let i = 0; i < attrs.length; i += 1) {
      if (attrs[i].name === 'blend_src') return true;
    }
    return false;
  }

  function memberTypeKey(member) {
    return member.typeInfo && member.typeInfo.canonical ? member.typeInfo.canonical : member.rawType;
  }

  /**
   * Rewrites a fragment shader's `@location(0)` / `@location(1)` struct outputs into the
   * `@location(0) @blend_src(0|1)` pair WebGPU dual-source blending requires.
   *
   * @param {string} fsWgsl
   * @param {string | null} entryPoint
   * @param {(code: string, ep: string | null) => object | null} parseFragmentOutputs
   *   pipeline_wgsl_compat.js's parser (members carry source spans).
   * @returns {{ status: 'patched' | 'already' | 'unsupported', psCode: string, reason: string | null }}
   */
  function patchDualSourceBlendWgsl(fsWgsl, entryPoint, parseFragmentOutputs) {
    const fail = (reason) => ({ status: 'unsupported', psCode: fsWgsl, reason });
    if (typeof fsWgsl !== 'string' || fsWgsl.length === 0 || typeof parseFragmentOutputs !== 'function') {
      return fail('no-source');
    }
    const outputs = parseFragmentOutputs(fsWgsl, entryPoint || null);
    if (!outputs || !outputs.locations) return fail('no-fragment-outputs');
    const loc0 = outputs.locations.get(0) || null;
    const loc1 = outputs.locations.get(1) || null;
    if (loc0 && hasBlendSrcAttr(loc0)) {
      return { status: 'already', psCode: fsWgsl, reason: null };
    }
    if (outputs.returnKind !== 'struct' || !loc0 || !loc1) return fail('no-second-source-output');
    if (outputs.locations.size !== 2) return fail('extra-location-outputs');
    if (!loc0.locationAttrSpan || !loc1.locationAttrSpan) return fail('no-second-source-output');
    if (memberTypeKey(loc0) !== memberTypeKey(loc1)) return fail('source-type-mismatch');

    // Apply the later span first so the earlier offsets stay valid.
    const edits = [
      { start: loc0.locationAttrSpan.end, end: loc0.locationAttrSpan.end, text: ' @blend_src(0)' },
      { start: loc1.locationAttrSpan.start, end: loc1.locationAttrSpan.end, text: '@location(0) @blend_src(1)' },
    ].sort((a, b) => b.start - a.start);
    let code = fsWgsl;
    for (let i = 0; i < edits.length; i += 1) {
      const e = edits[i];
      code = code.slice(0, e.start) + e.text + code.slice(e.end);
    }
    if (!RE_ENABLE_DIRECTIVE.test(code)) {
      code = `${ENABLE_DIRECTIVE}\n${code}`;
    }
    return { status: 'patched', psCode: code, reason: null };
  }

  const MAX_CACHED_STAGES = 128;

  /**
   * Pipeline-build entry point. For targets without src1 factors it returns the inputs untouched.
   * Otherwise it returns a `@blend_src`-patched fragment module (cached per shader + entry point on
   * `handler._dualSourceBlendCache`, bounded, reset on device change), or — when the shader has no
   * second source output or the patched module cannot be created — the targets with src1 factors
   * downgraded, logging once per shader through `handler._recordTelemetryWarningOnce`.
   *
   * @returns {{ fragmentModule: object, targets: Array<object | null>, patched: boolean, downgraded: boolean }}
   */
  function resolveDualSourceBlendStage(handler, fsKey, fragmentModule, fsCode, entryPoint, targets, parseFragmentOutputs) {
    const passthrough = { fragmentModule, targets, patched: false, downgraded: false };
    if (!handler || !handler.device || !targetsUseDualSource(targets)) return passthrough;
    const features = handler.device.features;
    if (features && typeof features.has === 'function' && !features.has('dual-source-blending')) {
      if (typeof handler._recordTelemetryWarningOnce === 'function') {
        handler._recordTelemetryWarningOnce(
          `dual-source-blend-unsupported:${fsKey}|${entryPoint || ''}`,
          `fragment shader ${fsKey}: device lacks dual-source-blending; blending with src instead of src1`
        );
      }
      return { fragmentModule, targets: downgradeDualSourceTargets(targets), patched: false, downgraded: true };
    }
    let cache = handler._dualSourceBlendCache;
    if (!(cache instanceof Map) || cache._device !== handler.device) {
      cache = new Map();
      cache._device = handler.device;
      handler._dualSourceBlendCache = cache;
    }
    const cacheKey = `${fsKey}|${entryPoint || ''}`;
    let entry = cache.get(cacheKey);
    if (entry === undefined) {
      const result = patchDualSourceBlendWgsl(fsCode, entryPoint, parseFragmentOutputs);
      entry = { module: null, reason: result.reason };
      if (result.status === 'already') {
        entry.module = fragmentModule;
      } else if (result.status === 'patched' && typeof handler.device.createShaderModule === 'function') {
        try {
          entry.module = handler.device.createShaderModule({ label: `${fsKey}:dual-source-blend`, code: result.psCode });
        } catch (_) {
          entry.reason = 'module-create-failed';
        }
      }
      if (cache.size >= MAX_CACHED_STAGES) cache.delete(cache.keys().next().value);
      cache.set(cacheKey, entry);
      if (!entry.module && typeof handler._recordTelemetryWarningOnce === 'function') {
        handler._recordTelemetryWarningOnce(
          `dual-source-blend-downgrade:${cacheKey}`,
          `fragment shader ${fsKey}: no @blend_src(1) source (${entry.reason}); blending with src instead of src1`
        );
      }
    }
    if (entry.module) {
      return { fragmentModule: entry.module, targets, patched: entry.module !== fragmentModule, downgraded: false };
    }
    return { fragmentModule, targets: downgradeDualSourceTargets(targets), patched: false, downgraded: true };
  }

  const exportedApi = {
    targetUsesDualSource,
    targetsUseDualSource,
    downgradeDualSourceTargets,
    patchDualSourceBlendWgsl,
    resolveDualSourceBlendStage,
  };

  if (globalScope && typeof globalScope === 'object') {
    globalScope.PlayGta6DualSourceBlendCompat = exportedApi;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
