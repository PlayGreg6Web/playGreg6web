'use strict';

// Per-run use of warm-list pipelines (pipeline_warm_list.js, #2419).
//
// In game the executor's compile queue (async_pipeline_cache.js) grows to 1,000+ jobs and does not drain
// for minutes, so a list that only held pipelines the device had compiled missed most of the world. A
// pipeline is therefore recorded when the title REQUESTS it (the queued job's full descriptor), and its
// `use` advances as the title gets to it:
//   'requested' queued in the executor, create not called yet (prewarm may still build it)
//   'created'   the title called create; its compile is running
//   'compiled'  the create succeeded (or the title took the prewarmed pipeline)
//   'failed'    the create failed: never saved, so the next run's prewarm does not retry it
// A request whose job then issues a different descriptor (onStart) is dropped (supersede), and one with a
// detached stage module is not recorded until the job's create (stagesKnown).
// The list format is unchanged: `use` only decides which entries a save keeps when the cap is reached
// (compiled first, then requested / created), and the saved list stays in first-request order.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6PipelineWarmUse) and Node CommonJS.
(function initPlayGta6PipelineWarmUse(root) {
  // A failed title create, or a prewarm failure the title never got past, marks a pipeline that does not build.
  function isFailed(e) {
    return e.use === 'failed' || (e.state === 'failed' && e.use !== 'compiled');
  }

  // A title create reached `e`; counts how it found prewarm (hits / raced / titleFirst). True when `use` changed.
  function noteCreate(e, built, stats) {
    if (e.use === 'created' || e.use === 'compiled') return false; // a failed one may be retried
    if (e.state === 'built') stats.hits += 1;
    else if (e.state === 'inflight') stats.raced += 1;
    else if (e.state === 'queued') stats.titleFirst += 1;
    e.use = built ? 'compiled' : 'created';
    return true;
  }

  // The title's create of `e` settled. True when `use` changed.
  function settle(e, ok) {
    if (!e || e.use !== 'created') return false;
    e.use = ok ? 'compiled' : 'failed';
    return true;
  }

  // A queued list entry the title has not reached, or only requested (its compile waits in the executor's
  // queue, so building it ahead still pays off).
  function prewarmable(e) {
    return Boolean(e) && e.state === 'queued' && (!e.titleSeen || e.use === 'requested');
  }

  // This run's pipelines in first-request order (up to `max`, compiled ones win the cap), then loaded ones
  // this run did not reach (age + 1, dropped past maxAge). Returns [{kind, key, entry, age}].
  function pickEntriesForSave(titleOrder, pipelines, max, maxAge) {
    let compiled = 0;
    for (let i = 0; i < titleOrder.length; i += 1) {
      const e = pipelines.get(titleOrder[i]);
      if (e && e.use === 'compiled' && !isFailed(e)) compiled += 1;
    }
    let otherRoom = Math.max(0, max - compiled);
    const picked = [];
    for (let i = 0; i < titleOrder.length && picked.length < max; i += 1) {
      const key = titleOrder[i];
      const e = pipelines.get(key);
      if (!e || isFailed(e)) continue;
      if (e.use !== 'compiled') {
        if (otherRoom === 0) continue;
        otherRoom -= 1;
      }
      picked.push({ kind: e.kind, key, entry: e, age: 0 });
    }
    for (const [key, e] of pipelines) {
      if (picked.length >= max) break;
      if (!e.loaded || e.titleSeen || e.state === 'failed' || e.age + 1 > maxAge) continue;
      picked.push({ kind: e.kind, key, entry: e, age: e.age + 1 });
    }
    return picked;
  }

  // Drops the most recently requested pipeline the title has not created yet (recorded this run), so a
  // created one can take its place under the cap. True when one was dropped.
  function evictRequested(titleOrder, pipelines) {
    for (let i = titleOrder.length - 1; i >= 0; i -= 1) {
      const e = pipelines.get(titleOrder[i]);
      if (!e || e.use !== 'requested' || e.loaded) continue;
      pipelines.delete(titleOrder[i]);
      titleOrder.splice(i, 1);
      return true;
    }
    return false;
  }

  // At queue time the executor may detach a stage module (module: null, pipeline_deferred_stage_waiter.js)
  // until the job starts. Such a descriptor never builds, so a request is only recorded with every stage's
  // module known to the recorder (`modules`: WeakMap of the recorded GPUShaderModules).
  function stagesKnown(desc, modules) {
    const stages = [desc.vertex, desc.fragment, desc.compute];
    for (let i = 0; i < stages.length; i += 1) {
      const s = stages[i];
      if (s && !(s.module && modules.has(s.module))) return false;
    }
    return Boolean(desc.vertex || desc.compute);
  }

  // The job queued as `key` was issued. Its onStart hook may have swapped the descriptor (deferred build,
  // reattached modules), so an entry the title's create did not reach is not what compiles: drop it (a
  // loaded one is marked failed). True when the list changed.
  function supersede(key, pipelines, titleOrder, stats) {
    const e = pipelines.get(key);
    if (!e || e.use !== 'requested') return false;
    stats.superseded += 1;
    if (e.loaded) {
      e.use = 'failed';
      return true;
    }
    pipelines.delete(key);
    const i = titleOrder.lastIndexOf(key);
    if (i >= 0) titleOrder.splice(i, 1);
    stats.recorded -= 1;
    return true;
  }

  const api = { isFailed, noteCreate, settle, prewarmable, pickEntriesForSave, evictRequested, stagesKnown, supersede };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root) root.PlayGta6PipelineWarmUse = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
