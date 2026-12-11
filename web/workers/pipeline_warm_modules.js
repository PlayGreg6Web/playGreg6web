'use strict';

// Shader modules and pack check for the browser pipeline warm list (pipeline_warm_list.js, #2419).
//
// WarmModulePool: the GPUShaderModules prewarm creates while it replays a list. Each live module keeps its
// parsed program in Chrome's GPU process (~7 MB in game), and a compiled pipeline does not need its module
// object, so the pool only holds a module while a queued pipeline still uses it (remaining-use count), at
// most `maxLive` of them (least recently used dropped first, re-created if a later pipeline needs it), and
// is cleared when prewarm finishes. The modules never enter the executor's shader-module LRU or the replay log.
//
// samplePackMatch: module entries carry the pack shader key (PG6W key1: the RDNA2 code_identity, recorded from
// the executor's modules or stamped by tools/pack_prewarm_list.py). A sample of them is looked up in the loaded
// pack: a list whose keys mostly miss the pack (another game build) is skipped; a list whose keys resolve but
// whose WGSL differs (made by another translator) is re-based onto the pack's WGSL (pipeline_warm_list.js
// ROADMAP B1) instead of compiling stale shaders. packModuleCode is the WGSL the executor builds for pack WGSL.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6PipelineWarmModules) and Node CommonJS.
(function initPlayGta6PipelineWarmModules(root) {
  const DEFAULT_MAX_LIVE = 64;
  const MIN_PACK_SHARE = 0.5;
  const DEFAULT_PACK_SAMPLES = 24;
  const MODULE_REF_RE = /\{"\$m":"([0-9a-f]{16})"\}/g;

  // Module keys ({"$m": key}) a canonical pipeline JSON references, in order, without duplicates.
  function moduleRefs(json, out = []) {
    out.length = 0;
    if (typeof json !== 'string') return out;
    MODULE_REF_RE.lastIndex = 0;
    let m;
    while ((m = MODULE_REF_RE.exec(json)) !== null) {
      if (out.indexOf(m[1]) < 0) out.push(m[1]);
    }
    return out;
  }

  // '0x00ab..' / 'AB..' / bigint -> 16 lowercase hex digits; null when not a non-zero u64.
  function normalizePackKey(value) {
    let hex = typeof value === 'bigint' ? value.toString(16) : typeof value === 'string' ? value.trim().toLowerCase() : '';
    if (hex.startsWith('0x')) hex = hex.slice(2);
    if (!/^[0-9a-f]{1,16}$/.test(hex) || /^0+$/.test(hex)) return null;
    return hex.padStart(16, '0');
  }

  class WarmModulePool {
    constructor(options = {}) {
      const o = options && typeof options === 'object' ? options : {};
      const n = Number(o.maxLive);
      this.maxLive = Number.isFinite(n) && n >= 1 ? Math.floor(n) : DEFAULT_MAX_LIVE;
      this._live = new Map(); // key -> GPUShaderModule, least recently used first
      this._uses = new Map(); // key -> queued pipelines still referencing it
      this._everCreated = new Set();
      this.counted = false;
      this.stats = { created: 0, recreated: 0, released: 0, peakLive: 0 };
    }

    get size() {
      return this._live.size;
    }

    /** Count one more queued pipeline that will use each key. */
    retain(keys) {
      for (let i = 0; i < keys.length; i += 1) this._uses.set(keys[i], (this._uses.get(keys[i]) || 0) + 1);
    }

    /** The live module for `key`, created with `create()` when absent. */
    acquire(key, create) {
      let mod = this._live.get(key);
      if (mod !== undefined) {
        this._live.delete(key);
        this._live.set(key, mod);
        return mod;
      }
      mod = create();
      this.stats.created += 1;
      if (this._everCreated.has(key)) this.stats.recreated += 1;
      else this._everCreated.add(key);
      this._live.set(key, mod);
      while (this._live.size > this.maxLive) this._drop(this._live.keys().next().value);
      if (this._live.size > this.stats.peakLive) this.stats.peakLive = this._live.size;
      return mod;
    }

    /** A pipeline using `keys` was started: drop modules no queued pipeline needs any more. */
    release(keys) {
      for (let i = 0; i < keys.length; i += 1) {
        const left = (this._uses.get(keys[i]) || 1) - 1;
        if (left > 0) {
          this._uses.set(keys[i], left);
        } else {
          this._uses.delete(keys[i]);
          if (this._live.has(keys[i])) this._drop(keys[i]);
        }
      }
    }

    _drop(key) {
      this._live.delete(key);
      this.stats.released += 1;
    }

    /** Drop every module reference (prewarm finished or device detached). */
    clear() {
      this.stats.released += this._live.size;
      this._live.clear();
      this._uses.clear();
      this.counted = false;
    }
  }

  // The subgroup diagnostic the executor inserts when the pack's WGSL lacks it (wgpu_resource_shader_compile_ops.js).
  const SUBGROUP_DIAGNOSTIC = '\ndiagnostic(off, subgroup_uniformity);';

  function normalizeWgsl(code) {
    return typeof code === 'string' ? code.split(SUBGROUP_DIAGNOSTIC).join('') : null;
  }

  // The code the executor passes to createShaderModule for pack WGSL `wgsl` (wgpu_resource_shader_compile_ops.js).
  function packModuleCode(wgsl) {
    if (typeof wgsl !== 'string') return null;
    const hdr = wgsl.length > 2048 ? wgsl.slice(0, 2048) : wgsl;
    const sgPos = hdr.indexOf('enable subgroups;');
    if (sgPos < 0 || hdr.indexOf('subgroup_uniformity') >= 0) return wgsl;
    const sgIdx = sgPos + 'enable subgroups;'.length;
    return wgsl.slice(0, sgIdx) + SUBGROUP_DIAGNOSTIC + wgsl.slice(sgIdx);
  }

  /**
   * Share of a list's shader modules whose WGSL equals the loaded pack's WGSL for their pack key. Pack keys are
   * game shader hashes, so they survive a translator change; the WGSL (and every pipeline key) does not.
   * `resolved` counts sampled keys the pack has: ok (the list is for this game build) when at least half resolve;
   * `rebase` when some resolved module's WGSL differs (the list's WGSL must be re-based onto the pack).
   * @param {Iterable<{json: string}>} pipelines  queued pipeline entries of one list
   * @param {Map<string, string>} modules  module content key -> WGSL
   * @param {Map<string, string>} modulePack  module content key -> pack shader key (16 hex)
   * @param {(packKey: string) => Promise<string | null> | string | null} packWgsl  null when the key is absent
   * @param {number} [maxSamples]  modules compared, spread evenly over the list
   * @returns {Promise<{sampled: number, matched: number, resolved: number, share: number | null, ok: boolean,
   *   rebase: boolean}>} share null (ok) when no module carries a pack key.
   */
  async function samplePackMatch(pipelines, modules, modulePack, packWgsl, maxSamples = DEFAULT_PACK_SAMPLES) {
    const keyed = [];
    const seen = new Set();
    const refs = [];
    for (const p of pipelines) {
      moduleRefs(p && p.json, refs);
      for (let i = 0; i < refs.length; i += 1) {
        if (seen.has(refs[i]) || !modulePack.has(refs[i]) || !modules.has(refs[i])) continue;
        seen.add(refs[i]);
        keyed.push(refs[i]);
      }
    }
    const n = Math.min(keyed.length, Math.max(1, Math.floor(maxSamples)));
    let sampled = 0;
    let matched = 0;
    let resolved = 0;
    for (let i = 0; i < n; i += 1) {
      const key = keyed[Math.floor((i * keyed.length) / n)];
      let wgsl;
      try {
        wgsl = await packWgsl(modulePack.get(key));
      } catch (_) {
        continue; // fetch error: not counted
      }
      sampled += 1;
      if (typeof wgsl !== 'string') continue;
      resolved += 1;
      if (normalizeWgsl(wgsl) === normalizeWgsl(modules.get(key))) matched += 1;
    }
    const share = sampled > 0 ? matched / sampled : null;
    const ok = sampled === 0 || resolved / sampled >= MIN_PACK_SHARE;
    return { sampled, matched, resolved, share, ok, rebase: ok && matched < resolved };
  }

  const api = {
    DEFAULT_MAX_LIVE, MIN_PACK_SHARE, DEFAULT_PACK_SAMPLES, WarmModulePool, samplePackMatch, moduleRefs,
    normalizePackKey, normalizeWgsl, packModuleCode,
  };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6PipelineWarmModules = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
