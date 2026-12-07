'use strict';

// Opt-in WebGPU object census for the browser executor (#2419). Off by default: `?gpuObjLog=1`,
// worker option `gpuObjLog`.
//
// The GPU process grows to tens of GB at world entry. WebGPU pipelines, shader modules, bind groups
// and samplers have no destroy(): their GPU-process objects (D3D12 PSOs, DXIL, Tint state) live until
// the worker's JS wrapper is garbage collected. This census wraps the GPUDevice create* methods and
// the destroy() methods once per global, and counts per kind: created, destroyed (explicit
// destroy()), collected (FinalizationRegistry callback after GC) and alive = created - max(destroyed,
// collected). Buffers, textures and query sets also carry bytes. Once per `everyMs` (default 5000) one
// `[gpu_obj] {...}` line goes to the console with those counts plus the executor's own cache and
// queue sizes. Counts and bytes only; no labels, keys or shader data.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6GpuObjectCensus) and Node CommonJS.
(function initPlayGta6GpuObjectCensus(root) {
  const DEFAULT_EVERY_MS = 5000;
  const WRAPPED = Symbol.for('playgta6.gpuObjectCensus.wrapped');
  // GPUDevice method -> census kind.
  const CREATE_METHODS = {
    createBuffer: 'buffer',
    createTexture: 'texture',
    createSampler: 'sampler',
    createBindGroup: 'bindGroup',
    createBindGroupLayout: 'bindGroupLayout',
    createPipelineLayout: 'pipelineLayout',
    createShaderModule: 'shaderModule',
    createRenderPipeline: 'renderPipeline',
    createComputePipeline: 'computePipeline',
    createRenderPipelineAsync: 'renderPipeline',
    createComputePipelineAsync: 'computePipeline',
    createQuerySet: 'querySet',
    createCommandEncoder: 'commandEncoder',
    createRenderBundleEncoder: 'renderBundleEncoder',
  };
  const DESTROY_INTERFACES = [
    ['GPUBuffer', 'buffer'],
    ['GPUTexture', 'texture'],
    ['GPUQuerySet', 'querySet'],
  ];

  function defaultNow() {
    return typeof performance !== 'undefined' && performance && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  function textureBytes(desc) {
    if (!desc || !desc.size) return 0;
    const s = desc.size;
    const w = Number(Array.isArray(s) ? s[0] : s.width) || 1;
    const h = Number(Array.isArray(s) ? s[1] : s.height) || 1;
    const d = Number(Array.isArray(s) ? s[2] : s.depthOrArrayLayers) || 1;
    const fmt = typeof desc.format === 'string' ? desc.format : '';
    // Rough texel size: block formats 0.5-1 B, 64/128-bit formats 8/16 B, else 4 B.
    let bpp = 4;
    if (/^bc[14]-|^etc2-rgb8|^eac-r11/.test(fmt)) bpp = 0.5;
    else if (/^(bc|astc|etc|eac)/.test(fmt)) bpp = 1;
    else if (/32float|32uint|32sint/.test(fmt) && /^rgba/.test(fmt)) bpp = 16;
    else if (/16float|16uint|16sint|16unorm|16snorm/.test(fmt) && /^rgba/.test(fmt)) bpp = 8;
    else if (/^rg32/.test(fmt)) bpp = 8;
    else if (/^(r8|stencil8)/.test(fmt)) bpp = 1;
    else if (/^(rg8|r16|depth16)/.test(fmt)) bpp = 2;
    const mips = Number(desc.mipLevelCount) || 1;
    const samples = Number(desc.sampleCount) || 1;
    const base = w * h * d * bpp * samples;
    return Math.round(mips > 1 ? base * 1.334 : base);
  }

  function bytesOf(kind, desc) {
    if (!desc) return 0;
    if (kind === 'buffer') return Number(desc.size) || 0;
    if (kind === 'texture') return textureBytes(desc);
    if (kind === 'querySet') return (Number(desc.count) || 0) * 8;
    return 0;
  }

  class GpuObjectCensus {
    constructor(options = {}) {
      this.everyMs = Number(options.everyMs) > 0 ? Number(options.everyMs) : DEFAULT_EVERY_MS;
      this.now = typeof options.now === 'function' ? options.now : defaultNow;
      this.log = typeof options.log === 'function' ? options.log : (line) => console.log(line);
      this.processor = options.processor || null;
      this.kinds = Object.create(null);
      for (const k of new Set(Object.values(CREATE_METHODS))) {
        this.kinds[k] = { created: 0, destroyed: 0, collected: 0, live: 0, liveBytes: 0, destroyedBytes: 0, collectedBytes: 0 };
      }
      this.asyncPending = { renderPipeline: 0, computePipeline: 0 };
      this.asyncFailed = 0;
      this.writeBufferBytes = 0;
      this.writeTextureBytes = 0;
      this.mapAsyncPending = 0;
      this.lastLogMs = 0;
      this.startMs = this.now();
      // Per-object record: kind, bytes, destroyed flag (WeakMap, so the census never pins an object).
      this.records = new WeakMap();
      this.registry = typeof FinalizationRegistry === 'function'
        ? new FinalizationRegistry((held) => this._onCollected(held))
        : null;
    }

    track(kind, obj, bytes) {
      if (!obj || typeof obj !== 'object') return;
      const k = this.kinds[kind];
      if (!k) return;
      k.created += 1;
      k.live += 1;
      k.liveBytes += bytes;
      // The held value must not reference obj; a small record shared with the WeakMap does not.
      const rec = { kind, bytes, destroyed: false, collected: false };
      this.records.set(obj, rec);
      if (this.registry) this.registry.register(obj, rec);
    }

    markDestroyed(obj) {
      const rec = obj ? this.records.get(obj) : null;
      if (!rec || rec.destroyed) return;
      rec.destroyed = true;
      const k = this.kinds[rec.kind];
      k.destroyed += 1;
      k.destroyedBytes += rec.bytes;
      if (!rec.collected) { k.live -= 1; k.liveBytes -= rec.bytes; }
    }

    _onCollected(rec) {
      if (!rec || rec.collected) return;
      rec.collected = true;
      const k = this.kinds[rec.kind];
      if (!k) return;
      k.collected += 1;
      k.collectedBytes += rec.bytes;
      if (!rec.destroyed) { k.live -= 1; k.liveBytes -= rec.bytes; }
    }

    snapshot() {
      const out = { tS: Math.round((this.now() - this.startMs) / 1000) };
      for (const [name, k] of Object.entries(this.kinds)) {
        if (k.created === 0) continue;
        out[name] = { c: k.created, d: k.destroyed, gc: k.collected, live: k.live, liveMB: +(k.liveBytes / 1048576).toFixed(1) };
      }
      out.asyncPending = { ...this.asyncPending };
      out.asyncFailed = this.asyncFailed;
      out.writeBufferMB = +(this.writeBufferBytes / 1048576).toFixed(1);
      out.writeTextureMB = +(this.writeTextureBytes / 1048576).toFixed(1);
      out.mapAsyncPending = this.mapAsyncPending;
      out.exec = this.executorSnapshot();
      return out;
    }

    /** Cache and queue sizes the executor already keeps; every field is optional. */
    executorSnapshot() {
      const p = this.processor;
      if (!p) return null;
      const out = {};
      const size = (m) => (m && typeof m.size === 'number' ? m.size : (Array.isArray(m) ? m.length : undefined));
      try {
        const ac = p.asyncPipelineCache || (p.pipelineCache && p.pipelineCache._asyncPipelineCache) || null;
        if (ac) {
          out.acEntries = size(ac._entries);
          out.acReady = size(ac._readyLruIds);
          out.acQueue = size(ac._queue);
          out.acInFlight = ac._inFlight | 0;
          out.acLimit = ac._concurrencyLimit | 0;
          out.acMaxCached = ac._maxCachedPipelines === Infinity ? -1 : ac._maxCachedPipelines;
        }
        const pc = p.pipelineCache;
        if (pc) {
          out.pcRender = size(pc._renderPipelines);
          out.pcCompute = size(pc._computePipelines);
          out.pcBgl = size(pc._bindGroupLayouts);
        }
        const lru = p._shaderModuleLru;
        if (lru && typeof lru.getTelemetry === 'function') {
          const t = lru.getTelemetry();
          out.smLive = t.liveCount;
          out.smWgslMB = +((t.residentBytes || 0) / 1048576).toFixed(1);
          out.smEvict = t.evictions;
        }
        // Guest-id tables: what the title still holds (it releases ids with DestroyResource).
        out.idPipe = size(p.pipelines);
        out.idCompute = size(p.computePipelines);
        out.idShader = size(p.shaderModules);
        out.idBg = size(p.bindGroups);
        out.idBuf = size(p.buffers);
        out.idTex = size(p.textures);
        out.rangedPending = size(p._pendingRangedPipelines);
        out.rangedCompileQ = size(p._rangedShaderCompileQueue);
        out.rangedInFlight = size(p._inFlightRangedShaders);
        const rt = p.resourceTable || p._resourceTable || null;
        if (rt) {
          out.rtBufMB = rt._liveBufferBytes !== undefined ? +(rt._liveBufferBytes / 1048576).toFixed(1) : undefined;
          out.rtTexMB = rt._liveTextureBytes !== undefined ? +(rt._liveTextureBytes / 1048576).toFixed(1) : undefined;
        }
      } catch (_) {
        // Diagnostics only: a renamed field must never break the executor.
      }
      return out;
    }

    maybeLog(force = false) {
      const t = this.now();
      if (!force && t - this.lastLogMs < this.everyMs) return false;
      this.lastLogMs = t;
      this.log(`[gpu_obj] ${JSON.stringify(this.snapshot())}`);
      return true;
    }
  }

  let active = null;

  function wrapDevice(proto, getCensus) {
    if (!proto || proto[WRAPPED]) return 0;
    let wrapped = 0;
    for (const [method, kind] of Object.entries(CREATE_METHODS)) {
      const desc = Object.getOwnPropertyDescriptor(proto, method);
      if (!desc || typeof desc.value !== 'function') continue;
      const original = desc.value;
      const isAsync = method.endsWith('Async');
      const fn = function gpuObjCensusCreate(descriptor, ...rest) {
        const census = getCensus();
        const result = original.call(this, descriptor, ...rest);
        if (!census) return result;
        census.maybeLog();
        if (isAsync) {
          census.asyncPending[kind] += 1;
          return Promise.resolve(result).then(
            (obj) => { census.asyncPending[kind] -= 1; census.track(kind, obj, 0); return obj; },
            (err) => { census.asyncPending[kind] -= 1; census.asyncFailed += 1; throw err; },
          );
        }
        census.track(kind, result, bytesOf(kind, descriptor));
        return result;
      };
      Object.defineProperty(proto, method, { ...desc, value: fn });
      wrapped += 1;
    }
    Object.defineProperty(proto, WRAPPED, { value: true });
    return wrapped;
  }

  function wrapDestroy(proto, getCensus) {
    if (!proto || proto[WRAPPED]) return 0;
    const desc = Object.getOwnPropertyDescriptor(proto, 'destroy');
    if (!desc || typeof desc.value !== 'function') return 0;
    const original = desc.value;
    Object.defineProperty(proto, 'destroy', {
      ...desc,
      value: function gpuObjCensusDestroy(...args) {
        const census = getCensus();
        if (census) census.markDestroyed(this);
        return original.apply(this, args);
      },
    });
    Object.defineProperty(proto, WRAPPED, { value: true });
    return 1;
  }

  function wrapQueue(proto, getCensus) {
    if (!proto || proto[WRAPPED]) return 0;
    let wrapped = 0;
    const wb = Object.getOwnPropertyDescriptor(proto, 'writeBuffer');
    if (wb && typeof wb.value === 'function') {
      const original = wb.value;
      Object.defineProperty(proto, 'writeBuffer', {
        ...wb,
        value: function gpuObjCensusWriteBuffer(buffer, offset, data, dataOffset, size) {
          const census = getCensus();
          if (census) {
            const bpe = data && data.BYTES_PER_ELEMENT ? data.BYTES_PER_ELEMENT : 1;
            const n = size !== undefined ? size * bpe : (data ? data.byteLength - (dataOffset || 0) * bpe : 0);
            census.writeBufferBytes += n > 0 ? n : 0;
          }
          return original.apply(this, arguments);
        },
      });
      wrapped += 1;
    }
    const wt = Object.getOwnPropertyDescriptor(proto, 'writeTexture');
    if (wt && typeof wt.value === 'function') {
      const original = wt.value;
      Object.defineProperty(proto, 'writeTexture', {
        ...wt,
        value: function gpuObjCensusWriteTexture(dst, data) {
          const census = getCensus();
          if (census && data && typeof data.byteLength === 'number') census.writeTextureBytes += data.byteLength;
          return original.apply(this, arguments);
        },
      });
      wrapped += 1;
    }
    Object.defineProperty(proto, WRAPPED, { value: true });
    return wrapped;
  }

  function wrapMapAsync(proto, getCensus) {
    const desc = proto ? Object.getOwnPropertyDescriptor(proto, 'mapAsync') : null;
    if (!desc || typeof desc.value !== 'function' || proto[Symbol.for('playgta6.gpuObjectCensus.map')]) return 0;
    const original = desc.value;
    Object.defineProperty(proto, 'mapAsync', {
      ...desc,
      value: function gpuObjCensusMapAsync(...args) {
        const census = getCensus();
        const p = original.apply(this, args);
        if (!census) return p;
        census.mapAsyncPending += 1;
        const done = () => { census.mapAsyncPending -= 1; };
        p.then(done, done);
        return p;
      },
    });
    Object.defineProperty(proto, Symbol.for('playgta6.gpuObjectCensus.map'), { value: true });
    return 1;
  }

  function isEnabled(value) {
    return value === true || value === 1 || value === '1' || value === 'true';
  }

  /** Worker init: installs the census as `processor._gpuObjectCensus` when `gpuObjLog` is on. */
  function installIfEnabled(processor, value, options) {
    if (!isEnabled(value)) return null;
    const opts = options || {};
    const log = opts.log || (processor && typeof processor._logDiagnostic === 'function'
      ? (line) => processor._logDiagnostic('info', line)
      : undefined);
    const census = new GpuObjectCensus({ ...opts, log, processor });
    active = census;
    const globals = opts.globals || (typeof globalThis !== 'undefined' ? globalThis : null);
    const get = () => active;
    let wrapped = 0;
    if (globals) {
      if (globals.GPUDevice) wrapped += wrapDevice(globals.GPUDevice.prototype, get);
      for (const [name] of DESTROY_INTERFACES) {
        if (globals[name]) wrapped += wrapDestroy(globals[name].prototype, get);
      }
      if (globals.GPUQueue) wrapped += wrapQueue(globals.GPUQueue.prototype, get);
      if (globals.GPUBuffer) wrapped += wrapMapAsync(globals.GPUBuffer.prototype, get);
    }
    // The create wrappers log on activity; a timer covers a stalled executor too.
    if (typeof setInterval === 'function') {
      const timer = setInterval(() => census.maybeLog(), census.everyMs);
      if (timer && typeof timer.unref === 'function') timer.unref();
      census.timer = timer;
    }
    if (processor) processor._gpuObjectCensus = census;
    census.log(`[gpu_obj] ${JSON.stringify({ installed: true, wrapped, finalization: census.registry !== null })}`);
    return census;
  }

  const api = { GpuObjectCensus, installIfEnabled, isEnabled, textureBytes };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6GpuObjectCensus = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
