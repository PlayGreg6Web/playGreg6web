'use strict';

// Browser pipeline warm list (#2419): records the render / compute pipelines the executor creates in a run
// and, on the next boot, creates them again at a low, throttled rate while the title sits in its menus, so
// the burst of several hundred pipeline requests at world load finds them already compiled.
//
// The recorder sits on the GPUDevice (instrumentDevice): every shader module, bind group layout and pipeline
// layout the executor creates is remembered by content, so a pipeline descriptor is stored without per-run
// object ids. A prewarmed pipeline is kept alive until the title creates the same descriptor. Dawn
// deduplicates identical pipelines (and their modules / layouts) while one is alive, so the title's create
// then returns the compiled pipeline instead of queueing another compile behind the world-load burst.
//
// List format: the PG6W container of runtime/gpu/pipeline_prewarm.h (16-byte header {"PG6W", u32 version,
// u32 count, u32 0}, then per entry {u8 kind, u8 age, u8 reserved[2], u32 detail_len, u64 key0, u64 key1}
// + detail) under its own version, so the native loader rejects a browser list instead of misreading it.
// Kinds: 0 render pipeline, 1 compute pipeline (detail: canonical descriptor JSON), 2 shader module (detail:
// WGSL), 3 bind group layout, 4 pipeline layout (detail: canonical descriptor JSON). key0 is the content
// hash; `age` counts the runs an entry went unused. The list holds WGSL from the local shader pack: it stays
// in OPFS or local run directories and is never committed.
//
// Compute prewarm (opt-in, `?pipelineWarmCompute=1|only`): world load stalls on several hundred compute
// pipelines while the menus leave the compile queue idle for minutes. In this mode loaded compute pipelines
// are queued before render ones (`only` drops render), builds follow the browser compile gate's anti-hang
// pacing (2 in flight, one mega shader at a time, a pause after each compile and a longer one after a slow
// compile, one start per tick, 1 in flight while presents stall) and the shader modules prewarm keeps alive
// stay under a byte budget (half the worker's shader-module budget, #3101): the oldest unused ones are
// released, the compiled pipelines stay referenced.
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6PipelineWarmList) and Node CommonJS.
(function initPlayGta6PipelineWarmList(root) {
  const WARM_MAGIC = [0x50, 0x47, 0x36, 0x57]; // "PG6W"
  const WARM_VERSION = 0x102; // browser descriptor list (native lists are 1 / 2)
  const HEADER_BYTES = 16;
  const ENTRY_BYTES = 24;
  const KIND_RENDER = 0;
  const KIND_COMPUTE = 1;
  const KIND_MODULE = 2;
  const KIND_BGL = 3;
  const KIND_LAYOUT = 4;
  const MAX_DETAIL_BYTES = 8 * 1024 * 1024;
  const MAX_FILE_ENTRIES = 1 << 16;

  const DEFAULTS = Object.freeze({
    maxPipelines: 4096,
    maxModuleBytes: 96 * 1024 * 1024,
    maxInFlight: 4,
    maxAge: 3,
    startDelayMs: 5000,
    pollMs: 50,
    quietMs: 250,
    saveIntervalMs: 60000,
    logIntervalMs: 15000,
    storeKey: 'default',
  });
  const HARD_MAX_IN_FLIGHT = 4;
  // Compute mode pacing; mirrors compile_concurrency_gate.js browser defaults (speculative cap, yields, mega).
  const COMPUTE_DEFAULTS = Object.freeze({
    maxInFlight: 2,
    maxMegaInFlight: 1,
    megaModuleBytes: 256 * 1024,
    interCompileYieldMs: 4,
    slowCompileMs: 100,
    slowCompileYieldMs: 96,
    presentStallMs: 250,
    sessionModuleBytes: 24 * 1024 * 1024,
  });
  const OPFS_DIR = 'playgta6-pipeline-warm';

  const PIPELINE_METHODS = Object.freeze([
    ['createRenderPipeline', 'render', false],
    ['createRenderPipelineAsync', 'render', true],
    ['createComputePipeline', 'compute', false],
    ['createComputePipelineAsync', 'compute', true],
  ]);

  function defaultNow() {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? performance.now()
      : Date.now();
  }

  function hex32(n) {
    return (n >>> 0).toString(16).padStart(8, '0');
  }

  // 64-bit content hash as 16 hex digits (two independent 32-bit lanes).
  function hashString(str) {
    let h1 = 0x811c9dc5 ^ str.length;
    let h2 = 0x9747b28c ^ str.length;
    for (let i = 0; i < str.length; i += 1) {
      const c = str.charCodeAt(i);
      h1 = Math.imul(h1 ^ c, 0x01000193);
      h2 = Math.imul(h2 ^ c, 0x5bd1e995);
      h2 ^= h2 >>> 15;
    }
    h1 ^= h1 >>> 16;
    h1 = Math.imul(h1, 0x85ebca6b);
    h1 ^= h1 >>> 13;
    h2 ^= h2 >>> 16;
    h2 = Math.imul(h2, 0xc2b2ae35);
    h2 ^= h2 >>> 13;
    return hex32(h1) + hex32(h2);
  }

  function isPlainObject(v) {
    const proto = Object.getPrototypeOf(v);
    return proto === Object.prototype || proto === null;
  }

  // Canonical JSON of a WebGPU descriptor: sorted keys, no labels, GPU objects replaced by `refOf(obj)`
  // (a JSON fragment such as {"$m":"<hash>"}). Throws on objects it cannot describe.
  function canonicalJson(value, refOf, depth = 0, path = '') {
    if (depth > 24) throw new Error('descriptor too deep');
    if (value === null) return 'null';
    switch (typeof value) {
      case 'number':
        return Number.isFinite(value) ? String(value) : 'null';
      case 'string':
        return JSON.stringify(value);
      case 'boolean':
        return value ? 'true' : 'false';
      case 'object':
        break;
      default:
        return undefined;
    }
    const ref = refOf ? refOf(value) : undefined;
    if (ref !== undefined) return ref;
    if (Array.isArray(value)) {
      let out = '[';
      for (let i = 0; i < value.length; i += 1) {
        const s = canonicalJson(value[i], refOf, depth + 1, path);
        out += (i > 0 ? ',' : '') + (s === undefined ? 'null' : s);
      }
      return out + ']';
    }
    if (!isPlainObject(value)) {
      const ctor = value.constructor && typeof value.constructor.name === 'string' ? value.constructor.name : '?';
      throw new Error(`unrecordable ${ctor.slice(0, 40)} at ${path || '<root>'}`);
    }
    const keys = Object.keys(value).sort();
    let out = '{';
    let first = true;
    for (let i = 0; i < keys.length; i += 1) {
      const k = keys[i];
      if (k === 'label') continue;
      const s = canonicalJson(value[k], refOf, depth + 1, path ? `${path}.${k}` : k);
      if (s === undefined) continue;
      out += (first ? '' : ',') + JSON.stringify(k) + ':' + s;
      first = false;
    }
    return out + '}';
  }

  // References ({"$m"|"$b"|"$l": key}) a canonical JSON string depends on.
  function collectRefs(json, out) {
    const re = /\{"\$([mbl])":"([0-9a-f]{16})"\}/g;
    let m;
    while ((m = re.exec(json)) !== null) {
      out.push(m[1], m[2]);
    }
    return out;
  }

  function hexToU64(hex) {
    return BigInt('0x' + hex);
  }

  function u64ToHex(v) {
    return v.toString(16).padStart(16, '0');
  }

  const textEncoder = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;
  const textDecoder = typeof TextDecoder !== 'undefined' ? new TextDecoder() : null;

  /**
   * Encode warm-list entries ({kind, key (16 hex), detail (string), age}) as a PG6W browser list.
   */
  function encodeWarmList(entries) {
    const details = new Array(entries.length);
    let total = HEADER_BYTES;
    for (let i = 0; i < entries.length; i += 1) {
      details[i] = textEncoder.encode(entries[i].detail);
      total += ENTRY_BYTES + details[i].byteLength;
    }
    const bytes = new Uint8Array(total);
    const view = new DataView(bytes.buffer);
    bytes.set(WARM_MAGIC, 0);
    view.setUint32(4, WARM_VERSION, true);
    view.setUint32(8, entries.length, true);
    let off = HEADER_BYTES;
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      view.setUint8(off, e.kind);
      view.setUint8(off + 1, Math.min(255, e.age | 0));
      view.setUint32(off + 4, details[i].byteLength, true);
      view.setBigUint64(off + 8, hexToU64(e.key), true);
      off += ENTRY_BYTES;
      bytes.set(details[i], off);
      off += details[i].byteLength;
    }
    return bytes;
  }

  /**
   * Parse a PG6W browser list. Returns {ok, entries, error}; entries as for encodeWarmList.
   */
  function decodeWarmList(input) {
    const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
    if (bytes.byteLength < HEADER_BYTES) return { ok: false, entries: [], error: 'truncated header' };
    for (let i = 0; i < 4; i += 1) {
      if (bytes[i] !== WARM_MAGIC[i]) return { ok: false, entries: [], error: 'bad magic' };
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const version = view.getUint32(4, true);
    if (version !== WARM_VERSION) {
      return { ok: false, entries: [], error: `unsupported version ${version}` };
    }
    const count = view.getUint32(8, true);
    if (count > MAX_FILE_ENTRIES) return { ok: false, entries: [], error: 'too many entries' };
    const entries = [];
    let off = HEADER_BYTES;
    for (let i = 0; i < count; i += 1) {
      if (off + ENTRY_BYTES > bytes.byteLength) return { ok: false, entries: [], error: 'truncated entry' };
      const kind = view.getUint8(off);
      const age = view.getUint8(off + 1);
      const len = view.getUint32(off + 4, true);
      const key = u64ToHex(view.getBigUint64(off + 8, true));
      off += ENTRY_BYTES;
      if (kind > KIND_LAYOUT || len > MAX_DETAIL_BYTES || off + len > bytes.byteLength) {
        return { ok: false, entries: [], error: 'bad entry' };
      }
      const detail = textDecoder.decode(bytes.subarray(off, off + len));
      off += len;
      entries.push({ kind, key, detail, age });
    }
    return { ok: true, entries, error: null };
  }

  async function gzipBytes(bytes, enabled) {
    if (!enabled || typeof CompressionStream === 'undefined' || typeof Response === 'undefined') return bytes;
    const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  async function maybeGunzip(bytes) {
    if (bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
      if (typeof DecompressionStream === 'undefined') throw new Error('gzip list without DecompressionStream');
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Uint8Array(await new Response(stream).arrayBuffer());
    }
    return bytes;
  }

  // OPFS store: <OPFS_DIR>/<key>.pg6w. Null when OPFS is unavailable.
  function createOpfsStore() {
    const storage = typeof navigator !== 'undefined' ? navigator.storage : null;
    if (!storage || typeof storage.getDirectory !== 'function') return null;
    const dir = async () => (await storage.getDirectory()).getDirectoryHandle(OPFS_DIR, { create: true });
    return {
      async load(key) {
        try {
          const fh = await (await dir()).getFileHandle(`${key}.pg6w`);
          return new Uint8Array(await (await fh.getFile()).arrayBuffer());
        } catch (_) {
          return null;
        }
      },
      async save(key, bytes) {
        const fh = await (await dir()).getFileHandle(`${key}.pg6w`, { create: true });
        const w = await fh.createWritable();
        await w.write(bytes);
        await w.close();
      },
    };
  }

  function sanitizeStoreKey(key) {
    const s = String(key || '').replace(/[^A-Za-z0-9._-]/g, '_').slice(0, 96);
    return s || DEFAULTS.storeKey;
  }

  class PipelineWarmList {
    /**
     * @param {object} [options]
     *   enabled, maxPipelines, maxModuleBytes, maxInFlight (<= 4), maxAge, startDelayMs, pollMs, quietMs,
     *   saveIntervalMs, logIntervalMs, storeKey, store ({load, save}), url (list to fetch when the store
     *   has none), exportUrl (POST target for each save), fetch, isTitleBusy(), now(), logger,
     *   setTimeout / clearTimeout, compress (gzip saved lists, default true).
     */
    constructor(options = {}) {
      const o = options && typeof options === 'object' ? options : {};
      const num = (v, d) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : d);
      this.enabled = o.enabled !== false;
      this._maxPipelines = Math.max(1, Math.floor(num(o.maxPipelines, DEFAULTS.maxPipelines)));
      this._maxModuleBytes = num(o.maxModuleBytes, DEFAULTS.maxModuleBytes);
      this._maxInFlight = Math.max(1, Math.min(HARD_MAX_IN_FLIGHT, Math.floor(num(o.maxInFlight, DEFAULTS.maxInFlight))));
      this._maxAge = Math.floor(num(o.maxAge, DEFAULTS.maxAge));
      this._startDelayMs = num(o.startDelayMs, DEFAULTS.startDelayMs);
      this._pollMs = Math.max(1, num(o.pollMs, DEFAULTS.pollMs));
      this._quietMs = num(o.quietMs, DEFAULTS.quietMs);
      this._saveIntervalMs = num(o.saveIntervalMs, DEFAULTS.saveIntervalMs);
      this._logIntervalMs = num(o.logIntervalMs, DEFAULTS.logIntervalMs);
      this._storeKey = sanitizeStoreKey(o.storeKey);
      this._store = o.store !== undefined ? o.store : createOpfsStore();
      this._url = typeof o.url === 'string' && o.url ? o.url : null;
      this._exportUrl = typeof o.exportUrl === 'string' && o.exportUrl ? o.exportUrl : null;
      this._fetch =
        typeof o.fetch === 'function' ? o.fetch : typeof fetch === 'function' ? (url, init) => fetch(url, init) : null;
      this._isTitleBusy = typeof o.isTitleBusy === 'function' ? o.isTitleBusy : null;
      this._now = typeof o.now === 'function' ? o.now : defaultNow;
      this._logger = o.logger === null ? null : o.logger || (typeof console !== 'undefined' ? console : null);
      // Wrapped: browsers reject timer calls whose receiver is not the global ("Illegal invocation").
      // Unref'd where supported (Node): an idle prewarm timer must not keep a process alive.
      this._setTimeout = o.setTimeout || (typeof setTimeout === 'function' ? (fn, ms) => {
        const t = setTimeout(fn, ms);
        if (t && typeof t.unref === 'function') t.unref();
        return t;
      } : null);
      this._clearTimeout = o.clearTimeout || (typeof clearTimeout === 'function' ? (t) => clearTimeout(t) : null);
      this._compress = o.compress !== false;
      // Compute prewarm mode: null (off), 'first' (compute before render) or 'only' (no render prewarm).
      this._computeMode = o.computeMode === 'only' ? 'only' : o.computeMode ? 'first' : null;
      const cm = this._computeMode !== null;
      if (cm && !(typeof o.maxInFlight === 'number')) this._maxInFlight = COMPUTE_DEFAULTS.maxInFlight;
      this._maxMegaInFlight = cm ? COMPUTE_DEFAULTS.maxMegaInFlight : Infinity;
      this._megaModuleBytes = num(o.megaModuleBytes, COMPUTE_DEFAULTS.megaModuleBytes);
      this._interYieldMs = cm ? num(o.interCompileYieldMs, COMPUTE_DEFAULTS.interCompileYieldMs) : 0;
      this._slowCompileMs = num(o.slowCompileMs, COMPUTE_DEFAULTS.slowCompileMs);
      this._slowYieldMs = cm ? num(o.slowCompileYieldMs, COMPUTE_DEFAULTS.slowCompileYieldMs) : 0;
      this._presentStallMs = num(o.presentStallMs, COMPUTE_DEFAULTS.presentStallMs);
      this._getPresentCount = cm && typeof o.getPresentCount === 'function' ? o.getPresentCount : null;
      this._sessionModuleBudget = cm ? num(o.sessionModuleBytes, COMPUTE_DEFAULTS.sessionModuleBytes) : Infinity;

      // Content tables shared by recorded and loaded entries: hash -> WGSL / canonical JSON.
      this._modules = new Map();
      this._moduleBytes = 0;
      this._bgls = new Map();
      this._layouts = new Map();
      // Pipelines: key -> {kind, json, age, loaded, titleSeen, state}. state: queued | inflight | built | failed.
      this._pipelines = new Map();
      this._titleOrder = [];
      this._queue = [];
      this._queueHead = 0;

      // Per-device state.
      this._device = null;
      this._orig = null;
      this._moduleInfo = new WeakMap(); // GPUShaderModule -> {code, hash}
      this._bglInfo = new WeakMap(); // GPUBindGroupLayout -> {key, json}
      this._layoutInfo = new WeakMap(); // GPUPipelineLayout -> {key, json}
      this._built = new Map(); // key -> prewarmed pipeline (kept alive until the title creates it)
      this._session = null; // objects prewarm created on this device, by content key

      this._titlePending = 0;
      this._lastTitleCreateMs = -Infinity;
      this._attachMs = 0;
      this._loadPromise = null;
      this._loaded = false;
      this._timer = null;
      this._busySinceMs = null;
      this._dirty = false;
      this._lastSaveMs = -Infinity;
      this._saving = null;
      this._lastLogMs = -Infinity;
      this._doneLogged = false;
      this._destroyed = false;
      this._yieldUntilMs = -Infinity;
      this._megaInFlight = 0;
      this._sessionModuleBytes = 0;
      this._lastPresentCount = -1;
      this._lastPresentMs = 0;

      this.stats = {
        recorded: 0,
        unrecordedAuto: 0,
        unrecordedOther: 0,
        unrecordedReason: null,
        overBudget: 0,
        loaded: 0,
        loadedFrom: null,
        loadError: null,
        prewarmStarted: 0,
        prewarmed: 0,
        prewarmFailed: 0,
        hits: 0,
        titleFirst: 0,
        raced: 0,
        titleCreates: 0,
        titleCreatesDuringPrewarm: 0,
        pausedMs: 0,
        firstPrewarmMs: null,
        lastPrewarmMs: null,
        saves: 0,
        savedEntries: 0,
        savedBytes: 0,
        saveError: null,
        deviceAttaches: 0,
        computeMode: this._computeMode,
        computePrewarmed: 0,
        renderPrewarmed: 0,
        megaPrewarmStarted: 0,
        slowCompiles: 0,
        presentStallTicks: 0,
        sessionModuleEvictions: 0,
        renderSkipped: 0,
      };
    }

    // ---- hook 1: record on create -------------------------------------------------------------------

    /**
     * Wrap `device`'s create methods so the executor's modules, layouts and pipelines are recorded.
     * Call once per device (also after device recovery); loads the warm list and schedules prewarm on the
     * first call. Never throws.
     */
    instrumentDevice(device) {
      if (!this.enabled || this._destroyed || !device || typeof device !== 'object') return false;
      if (this._device === device) return true;
      try {
        this._detachDevice();
        const orig = {};
        const names = ['createShaderModule', 'createBindGroupLayout', 'createPipelineLayout'];
        for (let i = 0; i < PIPELINE_METHODS.length; i += 1) names.push(PIPELINE_METHODS[i][0]);
        for (let i = 0; i < names.length; i += 1) {
          if (typeof device[names[i]] === 'function') orig[names[i]] = device[names[i]];
        }
        this._device = device;
        this._orig = orig;
        this._session = { modules: new Map(), bgls: new Map(), layouts: new Map() };
        this._installWrappers(device, orig);
        this.stats.deviceAttaches += 1;
        if (this.stats.deviceAttaches === 1) {
          this._attachMs = this._now();
          this._log('attached');
          this._loadPromise = this._load();
        } else {
          // A recovered device starts without the prewarmed pipelines; only the remaining queue is built.
          this._requeueBuilt();
        }
        this._schedule(this._pollMs);
        return true;
      } catch (_) {
        return false;
      }
    }

    _installWrappers(device, orig) {
      const self = this;
      if (orig.createShaderModule) {
        device.createShaderModule = function createShaderModule(desc) {
          const mod = orig.createShaderModule.call(this === undefined ? device : this, desc);
          try {
            if (mod && desc && typeof desc.code === 'string') self._moduleInfo.set(mod, { code: desc.code, hash: null });
          } catch (_) {
            // Recording must never disturb the executor.
          }
          return mod;
        };
      }
      if (orig.createBindGroupLayout) {
        device.createBindGroupLayout = function createBindGroupLayout(desc) {
          const bgl = orig.createBindGroupLayout.call(this === undefined ? device : this, desc);
          try {
            const json = canonicalJson(desc, null);
            self._bglInfo.set(bgl, { key: hashString('b' + json), json });
          } catch (_) {
            // Unrecordable layout: pipelines using it stay out of the list.
          }
          return bgl;
        };
      }
      if (orig.createPipelineLayout) {
        device.createPipelineLayout = function createPipelineLayout(desc) {
          const layout = orig.createPipelineLayout.call(this === undefined ? device : this, desc);
          try {
            const bgls = [];
            const json = canonicalJson(desc, (v) => {
              const info = self._bglInfo.get(v);
              if (!info) return undefined; // a plain object, or an unknown GPU object canonicalJson rejects
              bgls.push(info);
              return `{"$b":"${info.key}"}`;
            });
            self._layoutInfo.set(layout, { key: hashString('l' + json), json, bgls });
          } catch (_) {
            // Unrecordable layout.
          }
          return layout;
        };
      }
      for (let i = 0; i < PIPELINE_METHODS.length; i += 1) {
        const [name, kind, isAsync] = PIPELINE_METHODS[i];
        const fn = orig[name];
        if (!fn) continue;
        device[name] = function wrappedCreatePipeline(desc) {
          try {
            self._noteTitlePipeline(kind, desc);
          } catch (_) {
            // Recording must never disturb the executor.
          }
          const target = this === undefined ? device : this;
          if (!isAsync) return fn.call(target, desc);
          const p = fn.call(target, desc);
          self._titlePending += 1;
          const settle = () => {
            self._titlePending -= 1;
          };
          if (p && typeof p.then === 'function') p.then(settle, settle);
          else settle();
          return p;
        };
      }
    }

    _detachDevice() {
      const device = this._device;
      if (device && this._orig) {
        const names = Object.keys(this._orig);
        for (let i = 0; i < names.length; i += 1) {
          try {
            delete device[names[i]];
          } catch (_) {
            // Ignore non-configurable properties.
          }
        }
      }
      this._device = null;
      this._orig = null;
      this._built.clear();
      this._session = null;
      this._sessionModuleBytes = 0;
      this._megaInFlight = 0;
      this._titlePending = 0;
    }

    _moduleHash(info) {
      if (info.hash === null) info.hash = hashString('m' + info.code);
      return info.hash;
    }

    _noteTitlePipeline(kind, desc) {
      this._lastTitleCreateMs = this._now();
      this.stats.titleCreates += 1;
      if (this._prewarmActive()) this.stats.titleCreatesDuringPrewarm += 1;
      if (!desc || typeof desc !== 'object' || !desc.layout || desc.layout === 'auto') {
        this.stats.unrecordedAuto += 1;
        return;
      }
      const deps = [];
      let json;
      try {
        json = canonicalJson(desc, (v) => {
          const m = this._moduleInfo.get(v);
          if (m) {
            const h = this._moduleHash(m);
            deps.push(m, h);
            return `{"$m":"${h}"}`;
          }
          const l = this._layoutInfo.get(v);
          if (l) {
            deps.push(l, null);
            return `{"$l":"${l.key}"}`;
          }
          return undefined;
        });
      } catch (err) {
        this.stats.unrecordedOther += 1;
        if (this.stats.unrecordedReason === null) {
          this.stats.unrecordedReason = String(err && err.message ? err.message : err).slice(0, 120);
          this._log(`first unrecorded pipeline (${this.stats.unrecordedReason})`);
        }
        return;
      }
      const kindCode = kind === 'compute' ? KIND_COMPUTE : KIND_RENDER;
      const key = hashString(kindCode + json);
      const existing = this._pipelines.get(key);
      if (existing) {
        if (!existing.titleSeen) {
          existing.titleSeen = true;
          this._titleOrder.push(key);
          this._dirty = true;
          if (existing.state === 'built') {
            this.stats.hits += 1;
            this._built.delete(key); // the title holds it now
          } else if (existing.state === 'inflight') {
            this.stats.raced += 1;
          } else if (existing.state === 'queued') {
            this.stats.titleFirst += 1;
          }
        }
        return;
      }
      if (this.stats.recorded >= this._maxPipelines) {
        this.stats.overBudget += 1;
        return;
      }
      // Store the module code and layouts this pipeline needs.
      let addBytes = 0;
      for (let i = 0; i < deps.length; i += 2) {
        if (deps[i + 1] !== null && !this._modules.has(deps[i + 1])) addBytes += deps[i].code.length;
      }
      if (this._moduleBytes + addBytes > this._maxModuleBytes) {
        this.stats.overBudget += 1;
        return;
      }
      for (let i = 0; i < deps.length; i += 2) {
        const info = deps[i];
        if (deps[i + 1] !== null) {
          if (!this._modules.has(deps[i + 1])) {
            this._modules.set(deps[i + 1], info.code);
            this._moduleBytes += info.code.length;
          }
        } else if (!this._layouts.has(info.key)) {
          this._layouts.set(info.key, info.json);
          for (let b = 0; b < info.bgls.length; b += 1) {
            if (!this._bgls.has(info.bgls[b].key)) this._bgls.set(info.bgls[b].key, info.bgls[b].json);
          }
        }
      }
      this._pipelines.set(key, { kind: kindCode, json, age: 0, loaded: false, titleSeen: true, state: 'title' });
      this._titleOrder.push(key);
      this.stats.recorded += 1;
      this._dirty = true;
    }

    // ---- hook 2: prewarm on idle --------------------------------------------------------------------

    _prewarmActive() {
      return this._loaded && this._device !== null && this._queueHead < this._queue.length;
    }

    _schedule(ms) {
      if (this._timer !== null || this._destroyed || !this._setTimeout) return;
      this._timer = this._setTimeout(() => {
        this._timer = null;
        this._tick();
      }, ms);
    }

    _isBusy(now) {
      if (this._titlePending > 0) return true;
      if (now - this._lastTitleCreateMs < this._quietMs) return true;
      if (this._isTitleBusy) {
        try {
          return Boolean(this._isTitleBusy());
        } catch (_) {
          return false;
        }
      }
      return false;
    }

    /** One scheduling step: start queued builds while the title has no compiles of its own. */
    _tick() {
      if (this._destroyed || !this._device) return;
      const now = this._now();
      this._maybeSave(now);
      this._maybeLog(now);
      if (!this._loaded) {
        this._schedule(this._pollMs);
        return;
      }
      const remaining = this._queue.length - this._queueHead;
      if (remaining > 0 || this._inFlight() > 0) {
        if (now - this._attachMs < this._startDelayMs) {
          this._schedule(Math.max(1, this._startDelayMs - (now - this._attachMs)));
          return;
        }
        if (this._isBusy(now)) {
          if (this._busySinceMs === null) this._busySinceMs = now;
        } else {
          if (this._busySinceMs !== null) {
            this.stats.pausedMs += now - this._busySinceMs;
            this._busySinceMs = null;
          }
          this._startQueued(now);
        }
      } else if (!this._doneLogged && this._queue.length > 0) {
        this._doneLogged = true;
        this._log('prewarm done');
      }
      this._schedule(this._pollMs);
    }

    _startQueued(now) {
      if (this._computeMode === null) {
        while (this._inFlight() < this._maxInFlight && this._queueHead < this._queue.length) {
          const key = this._queue[this._queueHead];
          this._queue[this._queueHead] = null;
          this._queueHead += 1;
          const entry = this._pipelines.get(key);
          if (entry && entry.state === 'queued' && !entry.titleSeen) this._startBuild(key, entry);
        }
        return;
      }
      // Compute mode: one start per tick, after the post-compile yield, 1 in flight while presents stall.
      if (now < this._yieldUntilMs) return;
      const limit = this._presentStalled(now) ? 1 : this._maxInFlight;
      while (this._inFlight() < limit && this._queueHead < this._queue.length) {
        const key = this._queue[this._queueHead];
        const entry = this._pipelines.get(key);
        if (!entry || entry.state !== 'queued' || entry.titleSeen) {
          this._queue[this._queueHead] = null;
          this._queueHead += 1;
          continue;
        }
        if (entry.mega === undefined) entry.mega = this._isMega(entry.json);
        if (entry.mega && this._megaInFlight >= this._maxMegaInFlight) return; // keep order; retry next tick
        this._queue[this._queueHead] = null;
        this._queueHead += 1;
        this._startBuild(key, entry);
        return;
      }
    }

    // Presents have not advanced for presentStallMs (title loading, or a GPU thread busy with our modules).
    _presentStalled(now) {
      if (!this._getPresentCount) return false;
      let count;
      try {
        count = Number(this._getPresentCount());
      } catch (_) {
        return false;
      }
      if (!Number.isFinite(count)) return false;
      if (count !== this._lastPresentCount) {
        this._lastPresentCount = count;
        this._lastPresentMs = now;
        return false;
      }
      if (now - this._lastPresentMs < this._presentStallMs) return false;
      this.stats.presentStallTicks += 1;
      return true;
    }

    _isMega(json) {
      const refs = [];
      collectRefs(json, refs);
      for (let r = 0; r < refs.length; r += 2) {
        if (refs[r] !== 'm') continue;
        const code = this._modules.get(refs[r + 1]);
        if (code !== undefined && code.length >= this._megaModuleBytes) return true;
      }
      return false;
    }

    // Release the oldest prewarm-held shader modules no in-flight build uses until under the budget.
    // Compiled pipelines keep what they need; only the JS references (and Dawn's parsed AST) go.
    _trimSessionModules() {
      const mods = this._session && this._session.modules;
      if (!mods || this._sessionModuleBytes <= this._sessionModuleBudget) return;
      for (const [key, rec] of mods) {
        if (this._sessionModuleBytes <= this._sessionModuleBudget) break;
        if (rec.inUse > 0) continue;
        mods.delete(key);
        this._sessionModuleBytes -= rec.bytes;
        this.stats.sessionModuleEvictions += 1;
      }
    }

    _inFlight() {
      return this.stats.prewarmStarted - this.stats.prewarmed - this.stats.prewarmFailed;
    }

    // Recreate the modules / layouts of `json` with the original (unrecorded) device methods.
    _materialize(json, used = null) {
      const dev = this._device;
      const orig = this._orig;
      const session = this._session;
      const make = (tag, key) => {
        if (tag === 'm') {
          let rec = session.modules.get(key);
          if (rec) {
            session.modules.delete(key); // most recently used last
          } else {
            const code = this._modules.get(key);
            if (code === undefined) throw new Error('module missing from list');
            rec = { mod: orig.createShaderModule.call(dev, { code }), bytes: code.length, inUse: 0 };
            this._sessionModuleBytes += rec.bytes;
          }
          session.modules.set(key, rec);
          if (used) {
            rec.inUse += 1;
            used.push(rec);
          }
          return rec.mod;
        }
        if (tag === 'b') {
          let bgl = session.bgls.get(key);
          if (!bgl) {
            const bj = this._bgls.get(key);
            if (bj === undefined) throw new Error('bind group layout missing from list');
            bgl = orig.createBindGroupLayout.call(dev, JSON.parse(bj));
            session.bgls.set(key, bgl);
          }
          return bgl;
        }
        let layout = session.layouts.get(key);
        if (!layout) {
          const lj = this._layouts.get(key);
          if (lj === undefined) throw new Error('pipeline layout missing from list');
          layout = orig.createPipelineLayout.call(dev, this._revive(lj, make));
          session.layouts.set(key, layout);
        }
        return layout;
      };
      return this._revive(json, make);
    }

    _revive(json, make) {
      return JSON.parse(json, (k, v) => {
        if (v && typeof v === 'object' && !Array.isArray(v)) {
          const keys = Object.keys(v);
          if (keys.length === 1 && (keys[0] === '$m' || keys[0] === '$b' || keys[0] === '$l')) {
            return make(keys[0].charAt(1), v[keys[0]]);
          }
        }
        return v;
      });
    }

    _startBuild(key, entry) {
      const dev = this._device;
      const orig = this._orig;
      const method = entry.kind === KIND_COMPUTE ? orig.createComputePipelineAsync : orig.createRenderPipelineAsync;
      if (!method) {
        entry.state = 'failed';
        return;
      }
      entry.state = 'inflight';
      this.stats.prewarmStarted += 1;
      const startMs = this._now();
      if (this.stats.firstPrewarmMs === null) this.stats.firstPrewarmMs = startMs;
      const mega = entry.mega === true;
      if (mega) {
        this._megaInFlight += 1;
        this.stats.megaPrewarmStarted += 1;
      }
      const used = [];
      let desc = null;
      const scoped = typeof dev.pushErrorScope === 'function' && typeof dev.popErrorScope === 'function';
      if (scoped) dev.pushErrorScope('validation');
      try {
        desc = this._materialize(entry.json, used);
      } catch (_) {
        desc = null;
      }
      const scope = scoped ? Promise.resolve(dev.popErrorScope()).catch(() => null) : Promise.resolve(null);
      const finish = (pipeline) => {
        const endMs = this._now();
        if (mega) this._megaInFlight -= 1;
        for (let i = 0; i < used.length; i += 1) used[i].inUse -= 1;
        if (this._computeMode !== null) {
          const slow = endMs - startMs >= this._slowCompileMs;
          if (slow) this.stats.slowCompiles += 1;
          this._yieldUntilMs = Math.max(this._yieldUntilMs, endMs + (slow ? this._slowYieldMs : this._interYieldMs));
          if (this._session && this._device === dev) this._trimSessionModules();
        }
        if (pipeline) {
          entry.state = 'built';
          this.stats.prewarmed += 1;
          if (entry.kind === KIND_COMPUTE) this.stats.computePrewarmed += 1;
          else this.stats.renderPrewarmed += 1;
          this.stats.lastPrewarmMs = endMs;
          // Keep it alive until the title creates the same descriptor (not across a device change).
          if (!entry.titleSeen && this._device === dev) this._built.set(key, pipeline);
        } else {
          entry.state = 'failed';
          this.stats.prewarmFailed += 1;
        }
        this._schedule(0);
      };
      if (!desc) {
        scope.then(() => finish(null));
        return;
      }
      let p;
      try {
        p = Promise.resolve(method.call(dev, desc));
      } catch (_) {
        p = Promise.resolve(null);
      }
      Promise.all([p, scope]).then(
        ([pipeline, err]) => finish(err ? null : pipeline),
        () => finish(null)
      );
    }

    _requeueBuilt() {
      for (const [key, entry] of this._pipelines) {
        if (entry.state === 'built' && !entry.titleSeen) {
          entry.state = 'queued';
          this._queue.push(key);
        }
      }
    }

    // ---- persistence ----------------------------------------------------------------------------

    async _load() {
      let bytes = null;
      try {
        if (this._store) {
          bytes = await this._store.load(this._storeKey);
          if (bytes) this.stats.loadedFrom = 'store';
        }
        if (!bytes && this._url && this._fetch) {
          const res = await this._fetch(this._url, { cache: 'no-store' });
          if (res && res.ok) {
            bytes = new Uint8Array(await res.arrayBuffer());
            this.stats.loadedFrom = 'url';
          }
        }
        if (bytes && bytes.byteLength > 0) {
          const n = this.loadWarmList(await maybeGunzip(bytes));
          this._log(`loaded ${n} pipelines from ${this.stats.loadedFrom}`);
        }
      } catch (err) {
        this.stats.loadError = String(err && err.message ? err.message : err).slice(0, 160);
      }
      this._loaded = true;
    }

    /** Queue the pipelines of a decoded list (bytes). Returns how many were queued. */
    loadWarmList(bytes) {
      const parsed = decodeWarmList(bytes);
      if (!parsed.ok) {
        this.stats.loadError = parsed.error;
        return 0;
      }
      let queued = 0;
      const entries = parsed.entries;
      for (let i = 0; i < entries.length; i += 1) {
        const e = entries[i];
        if (e.kind === KIND_MODULE) {
          if (!this._modules.has(e.key)) {
            this._modules.set(e.key, e.detail);
            this._moduleBytes += e.detail.length;
          }
        } else if (e.kind === KIND_BGL) {
          this._bgls.set(e.key, e.detail);
        } else if (e.kind === KIND_LAYOUT) {
          this._layouts.set(e.key, e.detail);
        }
      }
      // Compute mode queues compute pipelines first (and, with 'only', render ones not at all).
      const passes =
        this._computeMode === null ? [-1] : this._computeMode === 'only' ? [KIND_COMPUTE] : [KIND_COMPUTE, KIND_RENDER];
      for (let p = 0; p < passes.length; p += 1) {
        for (let i = 0; i < entries.length && queued < this._maxPipelines; i += 1) {
          const e = entries[i];
          if (e.kind !== KIND_RENDER && e.kind !== KIND_COMPUTE) continue;
          if (passes[p] !== -1 && e.kind !== passes[p]) continue;
          if (this._pipelines.has(e.key)) continue;
          this._pipelines.set(e.key, { kind: e.kind, json: e.detail, age: e.age, loaded: true, titleSeen: false, state: 'queued' });
          this._queue.push(e.key);
          queued += 1;
        }
      }
      if (this._computeMode === 'only') {
        for (let i = 0; i < entries.length; i += 1) if (entries[i].kind === KIND_RENDER) this.stats.renderSkipped += 1;
      }
      this.stats.loaded += queued;
      return queued;
    }

    /**
     * Serialize this run's pipelines (first-use order) followed by loaded ones this run did not reach
     * (age + 1, dropped past maxAge), with the modules and layouts they reference.
     */
    buildWarmList() {
      const picked = [];
      for (let i = 0; i < this._titleOrder.length && picked.length < this._maxPipelines; i += 1) {
        const e = this._pipelines.get(this._titleOrder[i]);
        if (e) picked.push({ kind: e.kind, key: this._titleOrder[i], detail: e.json, age: 0 });
      }
      for (const [key, e] of this._pipelines) {
        if (picked.length >= this._maxPipelines) break;
        if (!e.loaded || e.titleSeen || e.state === 'failed' || e.age + 1 > this._maxAge) continue;
        picked.push({ kind: e.kind, key, detail: e.json, age: e.age + 1 });
      }
      const mods = new Set();
      const layouts = new Set();
      const bgls = new Set();
      const refs = [];
      for (let i = 0; i < picked.length; i += 1) {
        refs.length = 0;
        collectRefs(picked[i].detail, refs);
        for (let r = 0; r < refs.length; r += 2) {
          if (refs[r] === 'm') mods.add(refs[r + 1]);
          else if (refs[r] === 'l') layouts.add(refs[r + 1]);
        }
      }
      for (const l of layouts) {
        const lj = this._layouts.get(l);
        if (lj === undefined) continue;
        refs.length = 0;
        collectRefs(lj, refs);
        for (let r = 0; r < refs.length; r += 2) if (refs[r] === 'b') bgls.add(refs[r + 1]);
      }
      const out = [];
      for (const m of mods) if (this._modules.has(m)) out.push({ kind: KIND_MODULE, key: m, detail: this._modules.get(m), age: 0 });
      for (const b of bgls) if (this._bgls.has(b)) out.push({ kind: KIND_BGL, key: b, detail: this._bgls.get(b), age: 0 });
      for (const l of layouts) if (this._layouts.has(l)) out.push({ kind: KIND_LAYOUT, key: l, detail: this._layouts.get(l), age: 0 });
      for (let i = 0; i < picked.length; i += 1) out.push(picked[i]);
      return { entries: out, pipelines: picked.length };
    }

    _maybeSave(now) {
      if (!this._dirty || this._saving || now - this._lastSaveMs < this._saveIntervalMs) return;
      this.save().catch(() => {});
    }

    /** Persist the list to the store (and POST it to exportUrl). Resolves to the encoded byte length. */
    save() {
      if (this._saving) return this._saving;
      this._dirty = false;
      this._lastSaveMs = this._now();
      this._saving = (async () => {
        try {
          const built = this.buildWarmList();
          if (built.pipelines === 0) return 0;
          const bytes = await gzipBytes(encodeWarmList(built.entries), this._compress);
          if (this._store) await this._store.save(this._storeKey, bytes);
          if (this._exportUrl && this._fetch) {
            await this._fetch(this._exportUrl, { method: 'POST', body: bytes });
          }
          this.stats.saves += 1;
          this.stats.savedEntries = built.pipelines;
          this.stats.savedBytes = bytes.byteLength;
          return bytes.byteLength;
        } catch (err) {
          this.stats.saveError = String(err && err.message ? err.message : err).slice(0, 160);
          return 0;
        } finally {
          this._saving = null;
        }
      })();
      return this._saving;
    }

    // ---- telemetry ------------------------------------------------------------------------------

    getStats() {
      return {
        ...this.stats,
        enabled: this.enabled,
        queued: this._queue.length - this._queueHead,
        inFlight: this._inFlight(),
        held: this._built.size,
        titlePending: this._titlePending,
        listModules: this._modules.size,
        listModuleBytes: this._moduleBytes,
        sessionModules: this._session ? this._session.modules.size : 0,
        sessionModuleBytes: this._sessionModuleBytes,
      };
    }

    _maybeLog(now) {
      if (!this._logger || now - this._lastLogMs < this._logIntervalMs) return;
      if (!this._prewarmActive() && this.stats.prewarmStarted === 0 && this.stats.titleCreates === 0) return;
      this._lastLogMs = now;
      this._log('progress');
    }

    _log(what) {
      if (!this._logger || typeof this._logger.info !== 'function') return;
      const s = this.getStats();
      this._logger.info(
        `[pipeline_warm] ${what}: loaded=${s.loaded} prewarmed=${s.prewarmed} failed=${s.prewarmFailed} ` +
          `queued=${s.queued} inFlight=${s.inFlight} hits=${s.hits} titleFirst=${s.titleFirst} raced=${s.raced} ` +
          `recorded=${s.recorded} unrecorded=${s.unrecordedAuto}/${s.unrecordedOther} ` +
          `titleCreates=${s.titleCreates} titlePending=${s.titlePending} ` +
          `pausedMs=${Math.round(s.pausedMs)} saved=${s.savedEntries}` +
          (s.computeMode
            ? ` compute{mode=${s.computeMode} compute=${s.computePrewarmed} render=${s.renderPrewarmed} ` +
              `mega=${s.megaPrewarmStarted} slow=${s.slowCompiles} stallTicks=${s.presentStallTicks} ` +
              `sessionMods=${s.sessionModules}/${Math.round(s.sessionModuleBytes / 1024)}KiB ` +
              `evicted=${s.sessionModuleEvictions}}`
            : '')
      );
    }

    destroy() {
      this._destroyed = true;
      if (this._timer !== null && this._clearTimeout) this._clearTimeout(this._timer);
      this._timer = null;
      this._detachDevice();
    }
  }

  // Half the worker's pack shader-module byte budget (shader_module_lru.js, ?shaderModuleMb=N).
  function computeSessionModuleBytes(initPayload) {
    let lru = root && root.PlayGta6ShaderModuleLru;
    if (!lru && typeof require === 'function') {
      try {
        lru = require('./shader_module_lru.js');
      } catch (_) {
        lru = null;
      }
    }
    if (lru && typeof lru.resolveWorkerWgslBudgetBytes === 'function') {
      const bytes = lru.resolveWorkerWgslBudgetBytes(initPayload.shaderModuleMb);
      if (Number.isFinite(bytes) && bytes > 0) return Math.floor(bytes / 2);
    }
    return COMPUTE_DEFAULTS.sessionModuleBytes;
  }

  // wgpu_worker.js glue (#2419): one warm list per worker, attached to the first device and
  // re-instrumented on every recovered one; `pipelineWarm: false` (option or init payload) opts out.
  function createWorkerAttacher(options, getProcessor) {
    let warm = null;
    return {
      attach(device, initPayload = {}) {
        if (warm) {
          warm.instrumentDevice(device);
          return;
        }
        if ((options && options.pipelineWarm === false) || initPayload.pipelineWarm === false) return;
        const computeMode =
          initPayload.pipelineWarmCompute === 'only' ? 'only' : initPayload.pipelineWarmCompute === true ? 'first' : null;
        warm = new PipelineWarmList({
          computeMode,
          sessionModuleBytes: computeSessionModuleBytes(initPayload),
          getPresentCount: () => {
            const processor = getProcessor();
            return processor ? processor.presentCount : NaN;
          },
          url: typeof initPayload.pipelineWarmUrl === 'string' ? initPayload.pipelineWarmUrl : null,
          exportUrl: initPayload.pipelineWarmExport === true ? '/__pg6_dump/pipeline-warm.pg6w' : null,
          isTitleBusy: () => {
            const processor = getProcessor();
            const cache = processor && processor.asyncPipelineCache;
            // lazy_pso_compile.js: with ?lazyPso=1, held speculative PSOs are not title work.
            if (cache && cache._lazyPso && cache._lazyPso.enabled) return cache._lazyPso.isDemandBusy(cache);
            return Boolean(cache && ((cache._inFlight | 0) > 0 || (cache._queue && cache._queue.length > 0)));
          },
          logger: (options && options.logger) || (typeof console !== 'undefined' ? console : null),
        });
        warm.instrumentDevice(device);
      },
      instrument(device) {
        if (warm) warm.instrumentDevice(device);
      },
      get list() {
        return warm;
      },
    };
  }

  const api = {
    WARM_VERSION,
    KIND_RENDER,
    KIND_COMPUTE,
    KIND_MODULE,
    KIND_BGL,
    KIND_LAYOUT,
    DEFAULTS,
    COMPUTE_DEFAULTS,
    hashString,
    canonicalJson,
    encodeWarmList,
    decodeWarmList,
    PipelineWarmList,
    createWorkerAttacher,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6PipelineWarmList = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
