'use strict';

// The loaded warm list against the loaded shader pack (pipeline_warm_list.js): PipelineWarmList's pack check
// and re-base, installed on its prototype.
//
// A loaded list whose modules mostly differ from the pack's WGSL (made by another translator) is skipped
// (pipeline_warm_modules.js samplePackMatch).
//
// ROADMAP B1: a translator change rewrites every shader's WGSL, and with it every module and pipeline key. The
// pack key (key1: the RDNA2 code_identity) does not change, so a list whose modules resolve in the loaded pack
// but carry other WGSL is re-based just ahead of prewarm: each module takes the pack's current WGSL (as the
// executor builds it), and each pipeline's key is re-derived from its descriptor with the new module keys, so
// the prewarmed pipeline is the one the title will create. Modules without a pack key, or whose key the pack
// lacks, keep their recorded WGSL (exact-match fallback).
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6PipelineWarmPack) and Node CommonJS.
(function initPlayGta6PipelineWarmPack(root) {
  // Set by install() from pipeline_warm_list.js.
  let warmModules = null;
  let warmUse = null;
  let pipelineKeyOfJson = null;

  const SCRATCH_MODULE_KEYS = [];
  const MODULE_REF_RE = /\{"\$m":"([0-9a-f]{16})"\}/g;
  const REBASE_BATCH = 32; // queued pipelines whose modules are resolved against the pack per step

  class PipelineWarmListPack {
    // Skip a loaded list whose modules mostly differ from the loaded pack's WGSL (made by another translator).
    // False until checked: waits for the pack index (at most packWaitMs after the start delay), then compares.
    _checkPack(now) {
      if (this._packCheckRun) return false;
      const ready = this._packReady ? Boolean(this._packReady()) : false;
      if (!ready && this._packReady && now - this._attachMs < this._startDelayMs + this._packWaitMs) return false;
      const src = this._packChecks.shift();
      if (!ready || !this._packWgsl) return this._packChecks.length === 0;
      const loaded = [];
      for (const e of this._pipelines.values()) if (e.src === src && e.state === 'queued') loaded.push(e);
      this._packCheckRun = warmModules
        .samplePackMatch(loaded, this._modules, this._modulePack, this._packWgsl)
        .then((res) => {
          if (res.share !== null) this.stats.packMatch = Math.round(res.share * 100);
          if (res.rebase && !this._destroyed) this._startRebase(src);
          if (res.ok || this._destroyed) return;
          for (let i = 0; i < loaded.length; i += 1) if (loaded[i].state === 'queued') loaded[i].state = 'failed';
          this.stats.packSkipped += loaded.length;
          if (this._logger && typeof this._logger.warn === 'function') {
            this._logger.warn(`[prewarm] list does not match this pack (${this.stats.packMatch}% of entries)`);
          }
        })
        .catch(() => {})
        .then(() => {
          this._packCheckRun = null;
          this._schedule(0);
        });
      return false;
    }

    _startRebase(src) {
      this._rebaseSrcs.add(src);
      if (this._moduleUsers !== null) return;
      this._moduleUsers = new Map();
      for (const e of this._pipelines.values()) {
        if (!e.loaded || typeof e.json !== 'string') continue;
        warmModules.moduleRefs(e.json, SCRATCH_MODULE_KEYS);
        for (let i = 0; i < SCRATCH_MODULE_KEYS.length; i += 1) {
          const m = SCRATCH_MODULE_KEYS[i];
          this._moduleUsers.set(m, (this._moduleUsers.get(m) || 0) + 1);
        }
      }
      SCRATCH_MODULE_KEYS.length = 0;
    }

    // ROADMAP B1: re-base the next queued pipelines of re-based lists before they are built. False while their
    // modules' pack WGSL is being fetched (the tick is rescheduled when it arrives).
    _rebaseAhead() {
      if (this._rebaseRun) return false;
      const missing = [];
      const refs = [];
      const end = Math.min(this._queue.length, this._queueHead + REBASE_BATCH);
      for (let i = this._queueHead; i < end; i += 1) {
        const key = this._queue[i];
        const e = key !== null ? this._pipelines.get(key) : undefined;
        if (!warmUse.prewarmable(e) || e.rebased || !this._rebaseSrcs.has(e.src)) continue;
        warmModules.moduleRefs(e.json, refs);
        let ready = true;
        for (let r = 0; r < refs.length; r += 1) {
          if (!this._modulePack.has(refs[r]) || this._moduleRebase.has(refs[r])) continue;
          ready = false;
          if (missing.indexOf(refs[r]) < 0) missing.push(refs[r]);
        }
        if (ready) this._rebaseEntry(i, key, e);
      }
      if (missing.length === 0) return true;
      this._rebaseRun = Promise.all(missing.map((m) => this._rebaseModule(m))).then(() => {
        this._rebaseRun = null;
        this._schedule(0);
      });
      return false;
    }

    async _rebaseModule(m) {
      let code = null;
      try {
        code = warmModules.packModuleCode(await this._packWgsl(this._modulePack.get(m)));
      } catch (_) {
        code = null; // fetch error: the recorded WGSL stays
      }
      if (this._destroyed) return;
      const h = typeof code === 'string' ? this._hashModuleCode(code) : m;
      if (h !== m) {
        if (!this._modules.has(h)) {
          this._modules.set(h, code);
          this._moduleBytes += code.length;
        }
        this._modulePack.set(h, this._modulePack.get(m));
        this.stats.rebasedModules += 1;
      }
      this._moduleRebase.set(m, h);
    }

    // Point queue slot `i` (pipeline `key`) at its re-based modules and its re-derived key.
    _rebaseEntry(i, key, e) {
      e.rebased = true;
      const json = e.json.replace(MODULE_REF_RE, (ref, m) => {
        const h = this._moduleRebase.get(m);
        return h !== undefined && h !== m ? `{"$m":"${h}"}` : ref;
      });
      if (json === e.json) return;
      let newKey;
      try {
        newKey = pipelineKeyOfJson(e.kind, json);
      } catch (_) {
        return;
      }
      const oldRefs = warmModules.moduleRefs(e.json);
      const newRefs = warmModules.moduleRefs(json);
      const pool = this._session && this._session.modules;
      if (pool && pool.counted) {
        pool.retain(newRefs);
        pool.release(oldRefs);
      }
      for (let r = 0; r < oldRefs.length; r += 1) this._dropModuleUser(oldRefs[r]);
      this.stats.rebasedPipelines += 1;
      this._pipelines.delete(key);
      this._revision += 1;
      if (this._pipelines.has(newKey)) {
        // The title (or another list) already has the re-based pipeline.
        this._queue[i] = null;
        this.stats.rebaseMerged += 1;
        return;
      }
      e.json = json;
      this._pipelines.set(newKey, e);
      this._queue[i] = newKey;
    }

    // A re-based pipeline no longer uses list module `m`: drop the stale WGSL after its last loaded user.
    _dropModuleUser(m) {
      if (this._moduleUsers === null || this._moduleRebase.get(m) === m) return;
      const left = (this._moduleUsers.get(m) || 1) - 1;
      if (left > 0) {
        this._moduleUsers.set(m, left);
        return;
      }
      this._moduleUsers.delete(m);
      const code = this._modules.get(m);
      if (code === undefined) return;
      this._modules.delete(m);
      this._modulePack.delete(m);
      this._moduleBytes -= code.length;
    }
  }

  // Install the pack methods on PipelineWarmList.prototype; deps: { warmModules, warmUse, pipelineKeyOfJson }.
  function install(proto, deps) {
    ({ warmModules, warmUse, pipelineKeyOfJson } = deps);
    const src = PipelineWarmListPack.prototype;
    for (const name of Object.getOwnPropertyNames(src)) {
      if (name !== 'constructor') Object.defineProperty(proto, name, Object.getOwnPropertyDescriptor(src, name));
    }
  }

  const api = { install };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root) root.PlayGta6PipelineWarmPack = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
