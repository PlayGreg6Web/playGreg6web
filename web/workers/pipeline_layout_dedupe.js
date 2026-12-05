// #2419: compute-pipeline request census and opt-in structural GPUPipelineLayout dedupe.
//
// The guest creates a pipeline layout per pipeline layout id, each its own GPUPipelineLayout, and
// the async compile dedupe key (pipeline_packet_codec.js) uses layout object identity. Layouts whose
// bind group layouts are structurally equal are group-equivalent in WebGPU, so ?layoutDedupe=1
// (processor._layoutDedupe === true) shares one GPUPipelineLayout per structure. Off by default: in
// Chrome A/B runs every queued compute pipeline was a distinct shader, so it merged no compiles.
//
// The census counts compute pipeline requests by id, shader, layout object and layout structure,
// which ids were bound for a dispatch, and what the async compile queue holds. Counts only; keys
// stay in memory and are never logged. UMD export for classic Web Workers (importScripts ->
// globalThis.PlayGta6PipelineLayoutDedupe) and Node.js CommonJS (module.exports).

(function (root) {
  'use strict';

  const MAX_LAYOUTS_PER_DEVICE = 4096;
  const MAX_CENSUS_KEYS = 200000;
  const STUCK_MS = 60000;
  const DEFAULT_LOG_INTERVAL_MS = 30000;

  const layoutsByDevice = new WeakMap(); // device -> Map(structKey -> GPUPipelineLayout)
  const layoutStructKeys = new WeakMap(); // GPUPipelineLayout -> structKey
  const bglStructKeys = new WeakMap(); // bind group layout record -> structKey
  const objIds = new WeakMap();
  let nextObjId = 1;

  function objId(obj) {
    if (!obj || (typeof obj !== 'object' && typeof obj !== 'function')) return 0;
    let id = objIds.get(obj);
    if (id === undefined) {
      id = nextObjId;
      nextObjId += 1;
      objIds.set(obj, id);
    }
    return id;
  }

  function stableStringify(v) {
    if (v === null || v === undefined) return 'null';
    if (typeof v !== 'object') return JSON.stringify(v);
    if (Array.isArray(v)) return `[${v.map(stableStringify).join(',')}]`;
    const keys = Object.keys(v).filter((k) => v[k] !== undefined).sort();
    return `{${keys.map((k) => `${JSON.stringify(k)}:${stableStringify(v[k])}`).join(',')}}`;
  }

  /** Structure key of one bind group layout record (bind_group_layout_codec.js); null record = empty group. */
  function bindGroupLayoutStructKey(record) {
    if (!record) return 'e';
    let key = bglStructKeys.get(record);
    if (key !== undefined) return key;
    if (Array.isArray(record.entries)) {
      const sorted = record.entries
        .slice()
        .sort((a, b) => ((a && a.binding) || 0) - ((b && b.binding) || 0));
      key = sorted.length === 0 ? 'e' : `s${stableStringify(sorted)}`;
    } else {
      // Manifest layouts carry no entries: only the same object is known to be equal.
      key = `o${objId(record.layout)}`;
    }
    bglStructKeys.set(record, key);
    return key;
  }

  function pipelineLayoutStructKey(records) {
    let key = '';
    for (let i = 0; i < records.length; i += 1) {
      key += `${i === 0 ? '' : '|'}${bindGroupLayoutStructKey(records[i])}`;
    }
    return `${records.length}:${key}`;
  }

  function isEnabled(handler) {
    const proc = handler && handler.processor;
    return Boolean((proc && proc._layoutDedupe === true) || (handler && handler._layoutDedupe === true));
  }

  function census(handler) {
    const proc = (handler && handler.processor) || handler;
    if (!proc || typeof proc !== 'object') return null;
    if (!proc._computePipelineCensus) {
      proc._computePipelineCensus = {
        requests: 0,
        ids: new Set(),
        shaders: new Set(),
        shaderLayoutObj: new Set(),
        shaderLayoutStruct: new Set(),
        idKey: new Map(), // pipeline id -> shader|layoutStruct key of its latest request
        boundIds: new Set(),
        lastBound: -1,
        layoutCreates: 0,
        layoutReuses: 0,
        layoutStructs: 0,
        lastLogMs: 0,
      };
    }
    return proc._computePipelineCensus;
  }

  function addBounded(set, v) {
    if (set.size < MAX_CENSUS_KEYS || set.has(v)) set.add(v);
  }

  /**
   * Returns a GPUPipelineLayout for `bindGroupLayouts`, reusing one created for a structurally equal
   * list of bind group layout `records` on the same device.
   */
  function getOrCreatePipelineLayout(handler, records, bindGroupLayouts) {
    const device = handler.device;
    const c = census(handler);
    if (c) c.layoutCreates += 1;
    const key = pipelineLayoutStructKey(records);
    if (!isEnabled(handler)) {
      const layout = device.createPipelineLayout({ bindGroupLayouts });
      if (layout && typeof layout === 'object') layoutStructKeys.set(layout, key);
      return layout;
    }
    let map = layoutsByDevice.get(device);
    if (!map) {
      map = new Map();
      layoutsByDevice.set(device, map);
    }
    const hit = map.get(key);
    if (hit !== undefined) {
      if (c) c.layoutReuses += 1;
      return hit;
    }
    const layout = device.createPipelineLayout({ bindGroupLayouts });
    if (map.size >= MAX_LAYOUTS_PER_DEVICE) {
      const oldest = map.keys().next().value;
      if (oldest !== undefined) map.delete(oldest);
    }
    map.set(key, layout);
    if (c) c.layoutStructs = Math.max(c.layoutStructs, map.size);
    if (layout && typeof layout === 'object') layoutStructKeys.set(layout, key);
    return layout;
  }

  function layoutKeyFor(layout) {
    if (!layout || layout === 'auto') return 'auto';
    if (typeof layout !== 'object') return String(layout);
    const k = layoutStructKeys.get(layout);
    return k !== undefined ? k : `o${objId(layout)}`;
  }

  /** One CreateComputePipeline request: `shaderKey` is the codec's stage dedupe key (memory only). */
  function noteComputeRequest(handler, id, shaderKey, layout) {
    const c = census(handler);
    if (!c) return;
    c.requests += 1;
    addBounded(c.ids, id);
    addBounded(c.shaders, shaderKey);
    addBounded(c.shaderLayoutObj, `${shaderKey}#${layout && typeof layout === 'object' ? objId(layout) : String(layout)}`);
    const structPair = `${shaderKey}#${layoutKeyFor(layout)}`;
    addBounded(c.shaderLayoutStruct, structPair);
    if (c.idKey.size < MAX_CENSUS_KEYS || c.idKey.has(id)) c.idKey.set(id, structPair);
  }

  /** A SetComputePipeline in a recorded pass: the pipeline is wanted for a dispatch. */
  function noteComputeBound(proc, id) {
    const c = proc && proc._computePipelineCensus;
    if (!c || c.lastBound === id) return;
    c.lastBound = id;
    addBounded(c.boundIds, id);
  }

  function snapshot(proc, nowMs) {
    const c = proc && proc._computePipelineCensus;
    if (!c) return null;
    const t = typeof nowMs === 'number' ? nowMs : Date.now();
    const out = {
      requests: c.requests,
      ids: c.ids.size,
      shaders: c.shaders.size,
      shaderLayoutObj: c.shaderLayoutObj.size,
      shaderLayoutStruct: c.shaderLayoutStruct.size,
      boundIds: c.boundIds.size,
      layoutCreates: c.layoutCreates,
      layoutReuses: c.layoutReuses,
      layoutStructs: c.layoutStructs,
      queued: 0,
      queuedStuck: 0,
      queuedIds: 0,
      queuedDemand: 0,
      queuedBound: 0,
      queuedStructKeys: 0,
      queuedStructDup: 0,
    };
    const cache = proc.asyncPipelineCache;
    const queue = cache && Array.isArray(cache._queue) ? cache._queue : [];
    const structKeys = new Set();
    for (let i = 0; i < queue.length; i += 1) {
      const job = queue[i];
      if (!job || job.kind !== 'compute') continue;
      out.queued += 1;
      if (typeof job.enqueuedAtMs === 'number' && t - job.enqueuedAtMs >= STUCK_MS) out.queuedStuck += 1;
      if (job.drawn === true) out.queuedDemand += 1;
      let bound = false;
      let firstKey = null;
      if (job.ids && typeof job.ids.forEach === 'function') {
        job.ids.forEach((jid) => {
          out.queuedIds += 1;
          if (c.boundIds.has(jid)) bound = true;
          if (firstKey === null) {
            const k = c.idKey.get(jid);
            if (k !== undefined) firstKey = k;
          }
        });
      }
      if (bound) out.queuedBound += 1;
      if (firstKey !== null) {
        if (structKeys.has(firstKey)) out.queuedStructDup += 1;
        else structKeys.add(firstKey);
      }
    }
    out.queuedStructKeys = structKeys.size;
    return out;
  }

  function formatLine(s) {
    return (
      `[compute_census] req=${s.requests} ids=${s.ids} shaders=${s.shaders} ` +
      `shader+layoutObj=${s.shaderLayoutObj} shader+layoutStruct=${s.shaderLayoutStruct} bound=${s.boundIds} ` +
      `layouts{create=${s.layoutCreates} reuse=${s.layoutReuses} structs=${s.layoutStructs}} ` +
      `queue{n=${s.queued} stuck=${s.queuedStuck} ids=${s.queuedIds} demand=${s.queuedDemand} ` +
      `bound=${s.queuedBound} structKeys=${s.queuedStructKeys} structDup=${s.queuedStructDup}}`
    );
  }

  function maybeLog(proc, logFn, nowMs, intervalMs = DEFAULT_LOG_INTERVAL_MS) {
    const c = proc && proc._computePipelineCensus;
    if (!c || typeof logFn !== 'function') return false;
    const t = typeof nowMs === 'number' ? nowMs : Date.now();
    if (c.lastLogMs !== 0 && t - c.lastLogMs < intervalMs) return false;
    c.lastLogMs = t;
    logFn(formatLine(snapshot(proc, t)));
    return true;
  }

  const api = Object.freeze({
    bindGroupLayoutStructKey,
    pipelineLayoutStructKey,
    getOrCreatePipelineLayout,
    noteComputeRequest,
    noteComputeBound,
    snapshot,
    formatLine,
    maybeLog,
  });
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root) root.PlayGta6PipelineLayoutDedupe = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
