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
// A pipeline is recorded when the executor queues it, not only once compiled (pipeline_warm_use.js).
//
// List format (codec: pipeline_warm_codec.js): the PG6W container of runtime/gpu/pipeline_prewarm.h under its
// own version. Kinds: 0 render pipeline, 1 compute pipeline (detail: canonical descriptor JSON), 2 shader
// module (detail: WGSL), 3 bind group layout, 4 pipeline layout (detail: canonical descriptor JSON). key0 is
// the content hash, key1 a module's pack shader key; `age` counts the runs an entry went unused. The list holds
// WGSL from the local shader pack: it stays in OPFS or local run directories and is never committed. A first
// launch has no profile list: a list shipped next to the shader pack (<pack>.prewarm.pg6w,
// tools/pack_prewarm_list.py) tops up a missing or smaller one. Prewarm's shader modules are released as it goes
// and a list that does not match the loaded pack is skipped (pipeline_warm_modules.js).
//
// ROADMAP B1: a translator change rewrites every shader's WGSL, and with it every module and pipeline key. The
// pack key (key1: the RDNA2 code_identity) does not change, so a list whose modules resolve in the loaded pack
// but carry other WGSL is re-based just ahead of prewarm: each module takes the pack's current WGSL (as the
// executor builds it), and each pipeline's key is re-derived from its descriptor with the new module keys, so
// the prewarmed pipeline is the one the title will create. Modules without a pack key, or whose key the pack
// lacks, keep their recorded WGSL (exact-match fallback).
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6PipelineWarmList) and Node CommonJS.
(function initPlayGta6PipelineWarmList(root) {
  const loadSibling = (key, file) =>
    (root && root[key]) ||
    (typeof importScripts === 'function' && (() => {
      try { importScripts(file); } catch (_) { /* resolved below */ }
      return root && root[key];
    })()) ||
    (typeof require === 'function' ? require(file) : null);
  // PG6W codec (pipeline_warm_codec.js); prewarm's shader modules and the list/pack check (pipeline_warm_modules.js).
  const codec = loadSibling('PlayGta6PipelineWarmCodec', './pipeline_warm_codec.js');
  const warmModules = loadSibling('PlayGta6PipelineWarmModules', './pipeline_warm_modules.js');
  // Request-time recording: per-run `use` of a pipeline, save priority under the cap (pipeline_warm_use.js).
  const warmUse = loadSibling('PlayGta6PipelineWarmUse', './pipeline_warm_use.js');
  const { WARM_VERSION, KIND_RENDER, KIND_COMPUTE, KIND_MODULE, KIND_BGL, KIND_LAYOUT } = codec;
  const { encodeWarmList, encodeWarmListAsync, decodeWarmList, maybeGunzip } = codec;

  const DEFAULTS = Object.freeze({
    maxPipelines: 4096,
    maxModuleBytes: 96 * 1024 * 1024,
    maxInFlight: 4,
    maxAge: 3,
    startDelayMs: 1500,
    pollMs: 50,
    quietMs: 100,
    saveIntervalMs: 60000,
    maxSaveDeferMs: 15000,
    logIntervalMs: 15000,
    encodeSliceMs: 4,
    encodeSliceBytes: 512 * 1024,
    storeKey: 'default',
    maxLiveModules: 64,
    packWaitMs: 30000,
  });
  const HARD_MAX_IN_FLIGHT = 4;
  const MAX_DESCRIPTOR_CACHE_ENTRIES = 4096;
  const OPFS_DIR = 'playgta6-pipeline-warm';

  const HAS_OWN = Object.prototype.hasOwnProperty;
  const HASH_F64 = new Float64Array(1);
  const HASH_U32 = new Uint32Array(HASH_F64.buffer);
  const HASH_OUT = new Int32Array(2);
  const REF_OUT = { tag: 0, key: '' };
  const SCRATCH_BGLS = [];
  const SCRATCH_DEPS = [];
  const SCRATCH_MODULE_KEYS = [];
  const MODULE_REF_RE = /\{"\$m":"([0-9a-f]{16})"\}/g;
  const REBASE_BATCH = 32; // queued pipelines whose modules are resolved against the pack per step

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

  function fin1(h) {
    h ^= h >>> 16;
    return (h = Math.imul(h, 0x85ebca6b)) ^ (h >>> 13);
  }
  function fin2(h) {
    h ^= h >>> 16;
    return (h = Math.imul(h, 0xc2b2ae35)) ^ (h >>> 13);
  }
  function setHashOut(h1, h2) {
    HASH_OUT[0] = fin1(h1);
    HASH_OUT[1] = fin2(h2);
    return true;
  }
  function hashStrLanes(seed1, seed2, str) {
    let h1 = seed1 ^ str.length;
    let h2 = seed2 ^ str.length;
    for (let i = 0; i < str.length; i += 1) {
      const c = str.charCodeAt(i);
      h1 = Math.imul(h1 ^ c, 0x01000193);
      h2 = Math.imul(h2 ^ c, 0x5bd1e995);
      h2 ^= h2 >>> 15;
    }
    HASH_OUT[0] = h1;
    HASH_OUT[1] = h2;
  }

  // 64-bit content hash as 16 hex digits (two independent 32-bit lanes).
  function hashString(str) {
    hashStrLanes(0x811c9dc5, 0x9747b28c, str);
    return hex32(fin1(HASH_OUT[0])) + hex32(fin2(HASH_OUT[1]));
  }

  // Same 64-bit hash as hashString(String.fromCharCode(prefixCharCode) + str) without concatenating str.
  function hashPrefixedString(prefixCharCode, str) {
    const len = str.length + 1;
    let h1 = Math.imul((0x811c9dc5 ^ len) ^ prefixCharCode, 0x01000193);
    let h2 = Math.imul((0x9747b28c ^ len) ^ prefixCharCode, 0x5bd1e995);
    h2 ^= h2 >>> 15;
    for (let i = 0; i < str.length; i += 1) {
      const c = str.charCodeAt(i);
      h1 = Math.imul(h1 ^ c, 0x01000193);
      h2 = Math.imul(h2 ^ c, 0x5bd1e995);
      h2 ^= h2 >>> 15;
    }
    return hex32(fin1(h1)) + hex32(fin2(h2));
  }

  function isPlainObject(v) {
    const proto = Object.getPrototypeOf(v);
    return proto === Object.prototype || proto === null;
  }

  function unrecordableError(value, path) {
    const ctor = value.constructor && typeof value.constructor.name === 'string' ? value.constructor.name : '?';
    return new Error(path ? `unrecordable ${ctor.slice(0, 40)} at ${path}` : `unrecordable ${ctor.slice(0, 40)}`);
  }

  // Allocation-free incremental FNV-1a / Murmur structural hash for WebGPU descriptors.
  // Order-independent for plain object keys (matches canonicalJson equivalence), ignores `label`
  // and `undefined` object properties, treats `undefined` array elements and non-finite numbers
  // as `null`, and rejects unknown non-plain objects or excessive depth.
  function _hashValue(value, refOf, depth) {
    if (depth > 24) throw new Error('descriptor too deep');
    if (value === null) {
      HASH_OUT[0] = 0x4e1c9dc5;
      HASH_OUT[1] = 0x4e47b28c;
      return true;
    }
    const t = typeof value;
    if (t === 'number') {
      if (!Number.isFinite(value)) {
        HASH_OUT[0] = 0x4e1c9dc5;
        HASH_OUT[1] = 0x4e47b28c;
        return true;
      }
      HASH_F64[0] = value === 0 ? 0 : value;
      const lo = HASH_U32[0];
      const hi = HASH_U32[1];
      let h1 = Math.imul(Math.imul((0x811c9dc5 ^ 0x44) ^ lo, 0x01000193) ^ hi, 0x01000193);
      let h2 = Math.imul((0x9747b28c ^ 0x44) ^ hi, 0x5bd1e995);
      h2 = Math.imul((h2 ^ (h2 >>> 15)) ^ lo, 0x5bd1e995);
      return setHashOut(h1, h2);
    }
    if (t === 'string') {
      hashStrLanes(0x811c9dc5 ^ 0x53, 0x9747b28c ^ 0x53, value);
      return setHashOut(HASH_OUT[0], HASH_OUT[1]);
    }
    if (t === 'boolean') {
      HASH_OUT[0] = value ? 0x421c9dc5 : 0x421c9dc4;
      HASH_OUT[1] = value ? 0x4247b28c : 0x4247b28d;
      return true;
    }
    if (t !== 'object') return false;

    if (refOf && refOf(value, REF_OUT)) {
      const s1 = Math.imul((0x811c9dc5 ^ 0x52) ^ REF_OUT.tag, 0x01000193);
      let s2 = Math.imul((0x9747b28c ^ 0x52) ^ REF_OUT.tag, 0x5bd1e995);
      s2 ^= s2 >>> 15;
      hashStrLanes(s1, s2, REF_OUT.key);
      return setHashOut(HASH_OUT[0], HASH_OUT[1]);
    }

    if (Array.isArray(value)) {
      const len = value.length;
      let h1 = (0x811c9dc5 ^ 0x41) ^ len;
      let h2 = (0x9747b28c ^ 0x41) ^ len;
      for (let i = 0; i < len; i += 1) {
        const ok = _hashValue(value[i], refOf, depth + 1);
        const eh1 = ok ? HASH_OUT[0] : 0x4e1c9dc5;
        const eh2 = ok ? HASH_OUT[1] : 0x4e47b28c;
        h1 = Math.imul(h1 ^ eh1 ^ i, 0x01000193);
        h2 = Math.imul(h2 ^ eh2 ^ Math.imul(i + 1, 0x9e3779b1), 0x5bd1e995);
        h2 ^= h2 >>> 15;
      }
      return setHashOut(h1, h2);
    }

    if (!isPlainObject(value)) throw unrecordableError(value);

    // Commutative (sum + xor) fold over own keys so property insertion order never changes the hash.
    let sum1 = 0, sum2 = 0, xor1 = 0, xor2 = 0, count = 0;
    for (const k in value) {
      if (!HAS_OWN.call(value, k) || k === 'label') continue;
      if (!_hashValue(value[k], refOf, depth + 1)) continue;
      const vh1 = HASH_OUT[0];
      const vh2 = HASH_OUT[1];
      hashStrLanes(0x811c9dc5 ^ 0x4b, 0x9747b28c ^ 0x4b, k);
      let eh1 = Math.imul(HASH_OUT[0] ^ 0x9e3779b1, 0x85ebca6b) ^ Math.imul((vh1 + 0x7f4a7c15) | 0, 0xc2b2ae35);
      eh1 = Math.imul((eh1 ^ (eh1 >>> 16)) ^ vh2, 0x27d4eb2d);
      eh1 ^= eh1 >>> 15;
      let eh2 = Math.imul(HASH_OUT[1] ^ 0x85ebca6b, 0xc2b2ae35) ^ Math.imul((vh2 + 0x9e3779b1) | 0, 0x01000193);
      eh2 = Math.imul((eh2 ^ (eh2 >>> 16)) ^ vh1, 0x165667b1);
      eh2 ^= eh2 >>> 15;
      sum1 = (sum1 + eh1) | 0;
      sum2 = (sum2 + eh2) | 0;
      xor1 ^= eh1;
      xor2 ^= eh2;
      count += 1;
    }

    let h1 = Math.imul(Math.imul(Math.imul((0x811c9dc5 ^ 0x4f) ^ count, 0x01000193) ^ sum1, 0x01000193) ^ xor1, 0x01000193);
    let h2 = Math.imul((0x9747b28c ^ 0x4f) ^ count, 0x5bd1e995);
    h2 = Math.imul((h2 ^ (h2 >>> 15)) ^ sum2, 0x5bd1e995);
    h2 = Math.imul((h2 ^ (h2 >>> 15)) ^ xor2, 0x5bd1e995);
    return setHashOut(h1, h2);
  }

  function hashDescriptor(prefix, value, refOf) {
    const ok = _hashValue(value, refOf, 0);
    hashStrLanes(ok ? HASH_OUT[0] : 0, ok ? HASH_OUT[1] : 0, prefix);
    return hex32(fin1(HASH_OUT[0])) + hex32(fin2(HASH_OUT[1]));
  }

  // hashDescriptor refOf for a parsed canonical JSON: {"$m"|"$b"|"$l": key} hashes like the GPU object it names.
  function jsonRefHash(v, out) {
    let ref = null;
    for (const k in v) {
      if (ref !== null || (k !== '$m' && k !== '$b' && k !== '$l') || typeof v[k] !== 'string') return false;
      ref = k;
    }
    if (ref === null) return false;
    out.tag = ref.charCodeAt(1);
    out.key = v[ref];
    return true;
  }

  // Pipeline key of a canonical pipeline JSON: the key the recorder gives the descriptor it was saved from.
  function pipelineKeyOfJson(kind, json) {
    return hashDescriptor(kind === KIND_COMPUTE ? '1' : '0', JSON.parse(json), jsonRefHash);
  }

  // Lightweight pure-data descriptor copy used when recording a brand-new unique pipeline/layout:
  // avoids Object.keys().sort() and JSON.stringify on the hot frame, replaces GPU objects with
  // {"$m"|"$b"|"$l": key} tokens so no GPU objects are retained, and isolates from caller mutation.
  function snapshotDescriptor(value, refOf, depth = 0) {
    if (depth > 24) throw new Error('descriptor too deep');
    if (value === null) return null;
    const t = typeof value;
    if (t === 'number') return Number.isFinite(value) ? value : null;
    if (t === 'string' || t === 'boolean') return value;
    if (t !== 'object') return undefined;
    if (refOf) {
      const ref = refOf(value);
      if (ref !== undefined) return ref;
    }
    if (Array.isArray(value)) {
      const len = value.length;
      const out = new Array(len);
      for (let i = 0; i < len; i += 1) {
        const s = snapshotDescriptor(value[i], refOf, depth + 1);
        out[i] = s === undefined ? null : s;
      }
      return out;
    }
    if (!isPlainObject(value)) throw unrecordableError(value);
    const out = {};
    for (const k in value) {
      if (!HAS_OWN.call(value, k) || k === 'label') continue;
      const s = snapshotDescriptor(value[k], refOf, depth + 1);
      if (s !== undefined) out[k] = s;
    }
    return out;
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
    if (!isPlainObject(value)) throw unrecordableError(value, path || '<root>');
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
     *   saveIntervalMs, maxSaveDeferMs, logIntervalMs, storeKey, store ({load, save}), url (list to fetch when the store
     *   has none), packUrl (pack-shipped list, used when it has more pipelines), exportUrl (POST target for each save),
     *   fetch, isTitleBusy(), now(), logger, setTimeout / clearTimeout, compress (gzip saved lists, default true),
     *   maxLiveModules (prewarm's live shader modules), packReady() / packWaitMs / packWgsl(packKeyHex) -> WGSL or
     *   null (a loaded list whose modules mostly differ from the pack's WGSL is skipped).
     */
    constructor(options = {}) {
      const o = options && typeof options === 'object' ? options : {};
      const num = (v, d) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : d);
      this.enabled = o.enabled !== false;
      this._recordAutoLayout = o.recordAutoLayout !== false;
      this._maxPipelines = Math.max(1, Math.floor(num(o.maxPipelines, DEFAULTS.maxPipelines)));
      this._maxModuleBytes = num(o.maxModuleBytes, DEFAULTS.maxModuleBytes);
      this._maxInFlight = Math.max(1, Math.min(HARD_MAX_IN_FLIGHT, Math.floor(num(o.maxInFlight, DEFAULTS.maxInFlight))));
      this._maxAge = Math.floor(num(o.maxAge, DEFAULTS.maxAge));
      this._startDelayMs = num(o.startDelayMs, DEFAULTS.startDelayMs);
      this._pollMs = Math.max(1, num(o.pollMs, DEFAULTS.pollMs));
      this._quietMs = num(o.quietMs, DEFAULTS.quietMs);
      this._saveIntervalMs = num(o.saveIntervalMs, DEFAULTS.saveIntervalMs);
      this._maxSaveDeferMs = num(o.maxSaveDeferMs, DEFAULTS.maxSaveDeferMs);
      this._logIntervalMs = num(o.logIntervalMs, DEFAULTS.logIntervalMs);
      this._encodeSliceMs = num(o.encodeSliceMs, DEFAULTS.encodeSliceMs);
      this._encodeSliceBytes = Math.max(1024, Math.floor(num(o.encodeSliceBytes, DEFAULTS.encodeSliceBytes)));
      this._storeKey = sanitizeStoreKey(o.storeKey);
      this._store = o.store !== undefined ? o.store : createOpfsStore();
      this._url = typeof o.url === 'string' && o.url ? o.url : null;
      this._packUrl = typeof o.packUrl === 'string' && o.packUrl ? o.packUrl : null;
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
      this._yieldSlice = typeof o.yieldFn === 'function'
        ? o.yieldFn
        : !o.setTimeout && typeof setTimeout === 'function'
          ? () => new Promise((r) => {
              const t = setTimeout(r, 0);
              if (t && typeof t.unref === 'function') t.unref();
            })
          : typeof setImmediate === 'function'
            ? () => new Promise((r) => setImmediate(r))
            : () => Promise.resolve();
      this._compress = o.compress !== false;
      this._maxLiveModules = Math.max(1, Math.floor(num(o.maxLiveModules, DEFAULTS.maxLiveModules)));
      this._packReady = typeof o.packReady === 'function' ? o.packReady : null;
      this._packWgsl = typeof o.packWgsl === 'function' ? o.packWgsl : null;
      this._packCheckRun = null;
      this._packWaitMs = num(o.packWaitMs, DEFAULTS.packWaitMs);
      this._packChecks = []; // list sources ('list' | 'pack') not yet checked against the pack
      this._rebaseSrcs = new Set(); // list sources whose modules are re-based onto the pack's WGSL
      this._rebaseRun = null;
      this._moduleRebase = new Map(); // list module key -> current pack module key (itself when unchanged)
      this._moduleUsers = null; // list module key -> loaded pipelines still referencing it (while re-basing)
      this._gzip = typeof o.gzip === 'function' ? o.gzip : null; // gzip(bytes) off this thread

      // Content tables shared by recorded and loaded entries: hash -> WGSL / canonical JSON (or lazy info).
      this._modules = new Map();
      this._moduleBytes = 0;
      this._modulePack = new Map(); // module hash -> pack shader key (16 hex)
      this._bgls = new Map();
      this._layouts = new Map();
      // Bounded descriptor dedupe caches so repeated BGL / PipelineLayout creates do zero allocations.
      this._bglByKey = new Map();
      this._layoutByKey = new Map();
      // Pipelines: key -> {kind, json, snapshot, age, loaded, titleSeen, state}.
      this._pipelines = new Map();
      this._titleOrder = [];
      this._queue = [];
      this._queueHead = 0;

      // Per-device state.
      this._device = null;
      this._orig = null;
      this._moduleInfo = new WeakMap(); // GPUShaderModule -> {code, hash, pack}
      this._bglInfo = new WeakMap(); // GPUBindGroupLayout -> {key, json, snapshot}
      this._layoutInfo = new WeakMap(); // GPUPipelineLayout -> {key, json, snapshot, bgls}
      this._built = new Map(); // key -> prewarmed pipeline (kept cached for sync handoff; cleared on device loss/destroy)
      this._builtModules = new Set(); // module content keys referenced by pipelines in _built
      this._builtPackKeys = new Set(); // normalized 16-hex pack keys referenced by pipelines in _built
      this._session = null; // objects prewarm created on this device, by content key

      // Bound hot-path ref callbacks (allocated once per instance, zero per-call closures).
      this._bglRefHash = (v, out) => {
        const info = this._bglInfo.get(v);
        if (!info) return false;
        SCRATCH_BGLS.push(info);
        out.tag = 0x62; // 'b'
        out.key = info.key;
        return true;
      };
      this._bglRefSnapshot = (v) => {
        const info = this._bglInfo.get(v);
        return info ? { $b: info.key } : undefined;
      };
      this._pipelineRefHash = (v, out) => {
        const m = this._moduleInfo.get(v);
        if (m) {
          const h = this._moduleHash(m);
          if (m.pack === undefined) m.pack = warmModules.normalizePackKey(v.__pg6Shader && v.__pg6Shader.hash);
          SCRATCH_DEPS.push(m, h);
          out.tag = 0x6d; // 'm'
          out.key = h;
          return true;
        }
        const l = this._layoutInfo.get(v);
        if (l) {
          SCRATCH_DEPS.push(l, null);
          out.tag = 0x6c; // 'l'
          out.key = l.key;
          return true;
        }
        return false;
      };
      this._pipelineRefSnapshot = (v) => {
        const m = this._moduleInfo.get(v);
        if (m) return { $m: this._moduleHash(m) };
        const l = this._layoutInfo.get(v);
        if (l) return { $l: l.key };
        return undefined;
      };

      this._titlePending = 0;
      this._noted = null; // entry of the create being wrapped (_noteTitlePipeline -> _settleUse)
      this._lastTitleCreateMs = -Infinity;
      this._attachMs = 0;
      this._loadPromise = null;
      this._loaded = false;
      this._timer = null;
      this._timerAtMs = Infinity;
      this._busySinceMs = null;
      this._dirty = false;
      this._firstDirtyMs = -Infinity;
      this._revision = 0;
      this._savedRevision = -1;
      this._lastSaveMs = -Infinity;
      this._saving = null;
      this._lastLogMs = -Infinity;
      this._doneLogged = false;
      this._destroyed = false;

      this.stats = {
        recorded: 0, unrecordedAuto: 0, unrecordedOther: 0, unrecordedReason: null, overBudget: 0, requestDetached: 0, superseded: 0,
        loaded: 0, loadedFrom: null, packLoaded: 0, loadError: null,
        prewarmStarted: 0, prewarmed: 0, prewarmFailed: 0,
        hits: 0, titleHits: 0, titleSyncHits: 0, titleFirst: 0, raced: 0, titleCreates: 0, titleCreatesDuringPrewarm: 0, pausedMs: 0,
        firstPrewarmMs: null, lastPrewarmMs: null,
        saves: 0, savedEntries: 0, savedBytes: 0, saveError: null, deviceAttaches: 0,
        packMatch: null, packSkipped: 0, modulesCreated: 0, modulesRecreated: 0, modulesPeakLive: 0,
        rebasedModules: 0, rebasedPipelines: 0, rebaseMerged: 0,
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
        this._session = { modules: new warmModules.WarmModulePool({ maxLive: this._maxLiveModules }), bgls: new Map(), layouts: new Map() };
        this._installWrappers(device, orig);
        try { device.__playgta6WarmList = this; } catch (_) {}
        this.stats.deviceAttaches += 1;
        if (this.stats.deviceAttaches === 1) {
          this._attachMs = this._now();
          this._log('attached');
          this._loadPromise = this._load();
        } else {
          // A recovered device starts without the prewarmed pipelines; only the remaining queue is built.
          this._requeueBuilt();
          this._wakeIfNeeded();
        }
        return true;
      } catch (_) {
        return false;
      }
    }

    _cacheSetBounded(map, key, val) {
      if (map.size >= MAX_DESCRIPTOR_CACHE_ENTRIES && !map.has(key)) {
        const oldest = map.keys().next().value;
        if (oldest !== undefined) map.delete(oldest);
      }
      map.set(key, val);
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
            const key = hashDescriptor('b', desc, null);
            let info = self._bglByKey.get(key);
            if (!info) {
              const existing = self._bgls.get(key);
              const existingJson = typeof existing === 'string' ? existing : null;
              info = {
                key,
                json: existingJson,
                snapshot: existingJson === null ? snapshotDescriptor(desc, null) : null,
              };
              self._cacheSetBounded(self._bglByKey, key, info);
            }
            self._bglInfo.set(bgl, info);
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
            SCRATCH_BGLS.length = 0;
            const key = hashDescriptor('l', desc, self._bglRefHash);
            let info = self._layoutByKey.get(key);
            if (!info) {
              const bgls = SCRATCH_BGLS.slice();
              const existing = self._layouts.get(key);
              const existingJson = typeof existing === 'string' ? existing : null;
              info = {
                key,
                json: existingJson,
                snapshot: existingJson === null ? snapshotDescriptor(desc, self._bglRefSnapshot) : null,
                bgls,
              };
              self._cacheSetBounded(self._layoutByKey, key, info);
            }
            SCRATCH_BGLS.length = 0;
            self._layoutInfo.set(layout, info);
          } catch (_) {
            SCRATCH_BGLS.length = 0;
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
          let built = null;
          try {
            built = self._noteTitlePipeline(kind, desc);
          } catch (_) {
            // Recording must never disturb the executor.
          }
          const noted = self._noted;
          self._noted = null;
          if (built) return isAsync ? Promise.resolve(built) : built;
          const target = this === undefined ? device : this;
          if (!isAsync) {
            const pipeline = fn.call(target, desc);
            self._settleUse(noted, true);
            return pipeline;
          }
          const p = fn.call(target, desc);
          self._titlePending += 1;
          const settle = (ok) => {
            self._titlePending -= 1;
            self._settleUse(noted, ok);
          };
          if (p && typeof p.then === 'function') p.then(() => settle(true), () => settle(false));
          else settle(true);
          return p;
        };
      }
    }

    _detachDevice() {
      this._clearTimer();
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
      if (device && device.__playgta6WarmList === this) {
        try { delete device.__playgta6WarmList; } catch (_) { device.__playgta6WarmList = null; }
      }
      this._device = null;
      this._orig = null;
      this._built.clear();
      this._builtModules.clear();
      this._builtPackKeys.clear();
      this._releaseModules();
      this._session = null;
      this._titlePending = 0;
    }

    _moduleHash(info) { return info.hash !== null ? info.hash : (info.hash = this._hashModuleCode(info.code)); }

    /** The executor queued a compile for `desc` (async_pipeline_cache.js): record it now (pipeline_warm_use.js). Returns its key for noteRequestStarted. */
    noteRequestedPipeline(kind, desc) {
      if (!this.enabled || this._destroyed || !this._device || !desc || typeof desc !== 'object') return null;
      if (!warmUse.stagesKnown(desc, this._moduleInfo)) return (this.stats.requestDetached += 1, null); // recorded at its create instead
      try { return this._noteTitlePipeline(kind === 'compute' ? 'compute' : 'render', desc, true); } catch (_) { return null; /* never disturb the executor */ } finally { this._noted = null; }
    }

    /** That key's job was issued after its onStart hook: a request its create did not reach is dropped. Returns null. */
    noteRequestStarted(key) { if (this._device && warmUse.supersede(key, this._pipelines, this._titleOrder, this.stats)) this._markDirty(); return null; }

    // A failure leaves the saved list; success only changes it when the cap makes compiled ones win.
    _settleUse(entry, ok) {
      if (warmUse.settle(entry, ok) && (!ok || this._titleOrder.length > this._maxPipelines)) this._markDirty();
    }

    _overBudget() {
      SCRATCH_DEPS.length = 0;
      this.stats.overBudget += 1;
      return null;
    }

    // Title create (or, with `requested`, a queued request: returns its key). A create leaves its entry in this._noted.
    _noteTitlePipeline(kind, desc, requested = false) {
      this._noted = null;
      if (!requested) {
        this._lastTitleCreateMs = this._now();
        this.stats.titleCreates += 1;
        if (this._prewarmActive()) this.stats.titleCreatesDuringPrewarm += 1;
      }
      if (!desc || typeof desc !== 'object' || !desc.layout || (desc.layout === 'auto' && !this._recordAutoLayout)) {
        if (!requested) this.stats.unrecordedAuto += 1;
        return null;
      }
      const kindCode = kind === 'compute' ? KIND_COMPUTE : KIND_RENDER;
      SCRATCH_DEPS.length = 0;
      let key;
      try {
        key = hashDescriptor(kindCode === KIND_COMPUTE ? '1' : '0', desc, this._pipelineRefHash);
      } catch (err) {
        SCRATCH_DEPS.length = 0;
        this.stats.unrecordedOther += 1;
        if (this.stats.unrecordedReason === null) {
          this.stats.unrecordedReason = String(err && err.message ? err.message : err).slice(0, 120);
          this._log(`first unrecorded pipeline (${this.stats.unrecordedReason})`);
        }
        return null;
      }
      const existing = this._pipelines.get(key);
      if (existing) {
        SCRATCH_DEPS.length = 0;
        if (!existing.titleSeen) {
          existing.titleSeen = true;
          this._titleOrder.push(key);
          this._markDirty();
        }
        if (requested) {
          if (existing.use === undefined) existing.use = 'requested';
          return key;
        }
        const built = this._built.get(key) || null;
        if (built) this.stats.titleHits += 1;
        if (warmUse.noteCreate(existing, built, this.stats)) this._noted = existing;
        return built;
      }
      const full = this.stats.recorded >= this._maxPipelines;
      if (full && requested) return this._overBudget();
      // Store the module code and layouts this pipeline needs.
      let addBytes = 0;
      for (let i = 0; i < SCRATCH_DEPS.length; i += 2) {
        if (SCRATCH_DEPS[i + 1] !== null && !this._modules.has(SCRATCH_DEPS[i + 1])) addBytes += SCRATCH_DEPS[i].code.length;
      }
      // At the cap a created pipeline takes the place of one only requested so far.
      if (this._moduleBytes + addBytes > this._maxModuleBytes || (full && !warmUse.evictRequested(this._titleOrder, this._pipelines))) {
        return this._overBudget();
      }
      if (full) this.stats.recorded -= 1;
      for (let i = 0; i < SCRATCH_DEPS.length; i += 2) {
        const info = SCRATCH_DEPS[i];
        if (SCRATCH_DEPS[i + 1] !== null) {
          if (!this._modules.has(SCRATCH_DEPS[i + 1])) {
            this._modules.set(SCRATCH_DEPS[i + 1], info.code);
            this._moduleBytes += info.code.length;
          }
          if (info.pack) this._modulePack.set(SCRATCH_DEPS[i + 1], info.pack);
        } else if (!this._layouts.has(info.key)) {
          this._layouts.set(info.key, info.json !== null ? info.json : info);
          for (let b = 0; b < info.bgls.length; b += 1) {
            const bInfo = info.bgls[b];
            if (!this._bgls.has(bInfo.key)) this._bgls.set(bInfo.key, bInfo.json !== null ? bInfo.json : bInfo);
          }
        }
      }
      SCRATCH_DEPS.length = 0;
      const snapshot = snapshotDescriptor(desc, this._pipelineRefSnapshot);
      const entry = { kind: kindCode, json: null, snapshot, age: 0, loaded: false, titleSeen: true, state: 'title', use: requested ? 'requested' : 'created' };
      if (!requested) this._noted = entry;
      this._pipelines.set(key, entry);
      this._titleOrder.push(key);
      this.stats.recorded += 1;
      this._markDirty();
      return requested ? key : null;
    }

    _hashModuleCode(code) { return hashPrefixedString(0x6d, code); }

    _indexBuiltModules(json) {
      if (typeof json !== 'string') return;
      warmModules.moduleRefs(json, SCRATCH_MODULE_KEYS);
      for (let i = 0; i < SCRATCH_MODULE_KEYS.length; i += 1) {
        const mk = SCRATCH_MODULE_KEYS[i];
        this._builtModules.add(mk);
        const pk = this._modulePack.get(mk);
        if (pk) this._builtPackKeys.add(pk);
      }
      SCRATCH_MODULE_KEYS.length = 0;
    }

    tryAcquireBuiltPipeline(kind, desc, device = this._device) {
      if (!this.enabled || this._destroyed || !this._device || device !== this._device) return null;
      if (this._built.size === 0 || !desc || typeof desc !== 'object') return null;
      if (!desc.layout || (desc.layout === 'auto' && !this._recordAutoLayout)) return null;
      const kindCode = kind === 'compute' ? KIND_COMPUTE : KIND_RENDER;
      SCRATCH_DEPS.length = 0;
      let key;
      try {
        key = hashDescriptor(kindCode === KIND_COMPUTE ? '1' : '0', desc, this._pipelineRefHash);
      } catch (_) {
        SCRATCH_DEPS.length = 0;
        return null;
      }
      SCRATCH_DEPS.length = 0;
      const pipeline = this._built.get(key);
      if (!pipeline) return null;
      this._lastTitleCreateMs = this._now();
      this.stats.titleCreates += 1;
      if (this._prewarmActive()) this.stats.titleCreatesDuringPrewarm += 1;
      this.stats.titleHits += 1;
      this.stats.titleSyncHits += 1;
      const existing = this._pipelines.get(key);
      if (existing && !existing.titleSeen) {
        existing.titleSeen = true;
        this._titleOrder.push(key);
        this.stats.hits += 1;
        this._markDirty();
      }
      if (existing) existing.use = 'compiled';
      return pipeline;
    }

    // ---- hook 2: prewarm on idle --------------------------------------------------------------------

    _prewarmActive() {
      return this._loaded && this._device !== null && this._queueHead < this._queue.length;
    }

    _hasPersistSink() {
      return Boolean(this._store || (this._exportUrl && this._fetch));
    }

    _markDirty() {
      this._revision += 1;
      if (!this._dirty) this._firstDirtyMs = this._now();
      this._dirty = true;
      this._wakeIfNeeded();
    }

    _clearTimer() {
      if (this._timer !== null && this._clearTimeout) this._clearTimeout(this._timer);
      this._timer = null;
      this._timerAtMs = Infinity;
    }

    _schedule(ms) {
      if (this._destroyed || !this._setTimeout) return;
      const delay = Math.max(0, Math.ceil(ms));
      const targetAt = this._now() + delay;
      if (this._timer !== null) {
        if (targetAt >= this._timerAtMs) return;
        this._clearTimer();
      }
      const handle = this._setTimeout(() => {
        this._timer = null;
        this._timerAtMs = Infinity;
        this._tick();
      }, delay);
      if (handle !== null && handle !== undefined) {
        this._timer = handle;
        this._timerAtMs = targetAt;
      } else {
        this._timer = null;
        this._timerAtMs = Infinity;
      }
    }

    _nextSaveDelayMs(now) {
      if (!this._dirty || this._saving || !this._hasPersistSink()) return Infinity;
      if (this.stats.saves > 0 && this._revision === this._savedRevision) return Infinity;
      const baseMs = this._lastSaveMs === -Infinity ? this._firstDirtyMs : this._lastSaveMs;
      const remaining = this._saveIntervalMs - (now - baseMs);
      if (remaining > 0) return Math.max(1, remaining);
      if (this._isBusy(now)) {
        // In-game the compile backlog keeps the title busy for minutes, so waiting for quiet starved every
        // save after the menus. The save is time-sliced, so it runs anyway once overdue by maxSaveDeferMs.
        const deferRem = this._maxSaveDeferMs + remaining;
        if (deferRem <= 0) return 0;
        const quietRem = this._quietMs - (now - this._lastTitleCreateMs);
        return Math.min(deferRem, Math.max(this._pollMs, quietRem > 0 ? quietRem : this._pollMs));
      }
      return 0;
    }

    // Event-driven wake scheduler: only arms a timer when prewarm work or a persistable save is due.
    // Leaves zero timers running when idle (eliminating the permanent 50 ms idle poll loop).
    _wakeIfNeeded() {
      if (this._destroyed || !this._device || !this._loaded) return;
      const now = this._now();
      let nextDelay = Infinity;
      const remaining = this._queue.length - this._queueHead;
      const inFlight = this._inFlight();
      if (remaining > 0) {
        const startRem = this._startDelayMs - (now - this._attachMs);
        if (startRem > 0) {
          nextDelay = Math.min(nextDelay, Math.max(1, startRem));
        } else if (this._isBusy(now)) {
          const quietRem = this._quietMs - (now - this._lastTitleCreateMs);
          nextDelay = Math.min(nextDelay, Math.max(this._pollMs, quietRem > 0 ? quietRem : this._pollMs));
        } else if (inFlight < this._maxInFlight) {
          nextDelay = 0;
        }
      }
      const saveDelay = this._nextSaveDelayMs(now);
      if (saveDelay < nextDelay) nextDelay = saveDelay;
      if (Number.isFinite(nextDelay)) this._schedule(nextDelay);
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
      if (!this._loaded) return;
      const remaining = this._queue.length - this._queueHead;
      if (remaining > 0 || this._inFlight() > 0) {
        if (now - this._attachMs < this._startDelayMs) {
          this._wakeIfNeeded();
          return;
        }
        if (this._isBusy(now)) {
          if (this._busySinceMs === null) this._busySinceMs = now;
        } else {
          if (this._busySinceMs !== null) {
            this.stats.pausedMs += now - this._busySinceMs;
            this._busySinceMs = null;
          }
          if (this._packChecks.length > 0 && !this._checkPack(now)) {
            this._schedule(this._pollMs * 10);
            return;
          }
          if (this._rebaseSrcs.size > 0 && !this._rebaseAhead()) return;
          while (this._inFlight() < this._maxInFlight && this._queueHead < this._queue.length) {
            const key = this._queue[this._queueHead];
            this._queue[this._queueHead] = null;
            this._queueHead += 1;
            const entry = this._pipelines.get(key);
            if (warmUse.prewarmable(entry)) this._startBuild(key, entry);
          }
        }
      } else if (this._queue.length > 0) {
        // Compiled pipelines do not need their modules: drop prewarm's references once the queue is done.
        this._releaseModules();
        if (!this._doneLogged) {
          this._doneLogged = true;
          this._log('prewarm done');
        }
      }
      this._wakeIfNeeded();
    }

    _inFlight() {
      return this.stats.prewarmStarted - this.stats.prewarmed - this.stats.prewarmFailed;
    }

    _releaseModules() {
      const pool = this._session && this._session.modules;
      if (!pool || (pool.size === 0 && !pool.counted)) return;
      this.stats.modulesCreated += pool.stats.created;
      this.stats.modulesRecreated += pool.stats.recreated;
      this.stats.modulesPeakLive = Math.max(this.stats.modulesPeakLive, pool.stats.peakLive);
      this._session.modules = new warmModules.WarmModulePool({ maxLive: this._maxLiveModules });
      pool.clear();
    }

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

    // Recreate the modules / layouts of `json` with the original (unrecorded) device methods.
    _materialize(json) {
      const dev = this._device;
      const orig = this._orig;
      const session = this._session;
      const make = (tag, key) => {
        if (tag === 'm') {
          const code = this._modules.get(key);
          if (code === undefined) throw new Error('module missing from list');
          SCRATCH_MODULE_KEYS.push(key);
          return session.modules.acquire(key, () => orig.createShaderModule.call(dev, { code }));
        }
        if (tag === 'b') {
          let bgl = session.bgls.get(key);
          if (!bgl) {
            const bj = this._getBglJson(key);
            if (bj === undefined) throw new Error('bind group layout missing from list');
            bgl = orig.createBindGroupLayout.call(dev, JSON.parse(bj));
            session.bgls.set(key, bgl);
          }
          return bgl;
        }
        let layout = session.layouts.get(key);
        if (!layout) {
          const lj = this._getLayoutJson(key);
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
      if (this.stats.firstPrewarmMs === null) this.stats.firstPrewarmMs = this._now();
      let desc = null;
      const scoped = typeof dev.pushErrorScope === 'function' && typeof dev.popErrorScope === 'function';
      const pool = this._session.modules;
      if (!pool.counted) {
        // Remaining uses: this pipeline plus every queued one, so a module is dropped after its last user.
        pool.counted = true;
        pool.retain(warmModules.moduleRefs(entry.json));
        for (let i = this._queueHead; i < this._queue.length; i += 1) {
          const q = this._queue[i] !== null ? this._pipelines.get(this._queue[i]) : null;
          if (warmUse.prewarmable(q)) pool.retain(warmModules.moduleRefs(q.json));
        }
      }
      if (scoped) dev.pushErrorScope('validation');
      SCRATCH_MODULE_KEYS.length = 0;
      try {
        desc = this._materialize(entry.json);
      } catch (_) {
        desc = null;
      }
      // The descriptor holds this pipeline's modules until the create call; the pool keeps shared ones.
      pool.release(SCRATCH_MODULE_KEYS);
      SCRATCH_MODULE_KEYS.length = 0;
      const scope = scoped ? Promise.resolve(dev.popErrorScope()).catch(() => null) : Promise.resolve(null);
      const finish = (pipeline) => {
        if (pipeline) {
          entry.state = 'built';
          this.stats.prewarmed += 1;
          this.stats.lastPrewarmMs = this._now();
          // Keep cached on this device for 0ms sync handoff & duplicate PSO IDs (cleared on device change/destroy).
          if (this._device === dev && (this._built.has(key) || this._built.size < this._maxPipelines)) {
            this._built.set(key, pipeline);
            this._indexBuiltModules(entry.json);
          }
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

    _getPipelineJson(entry) {
      if (entry.json === null && entry.snapshot !== null) {
        entry.json = canonicalJson(entry.snapshot, null);
        entry.snapshot = null;
      }
      return entry.json;
    }

    _getMapJson(map, key) {
      const v = map.get(key);
      if (v === undefined || typeof v === 'string') return v;
      if (v.json === null && v.snapshot !== null) {
        v.json = canonicalJson(v.snapshot, null);
        v.snapshot = null;
      }
      if (v.json !== null) map.set(key, v.json);
      return v.json;
    }

    _getLayoutJson(key) {
      return this._getMapJson(this._layouts, key);
    }

    _getBglJson(key) {
      return this._getMapJson(this._bgls, key);
    }

    async _fetchList(url) {
      const res = this._fetch ? await this._fetch(url, { cache: 'no-store' }) : null;
      return res && res.ok ? new Uint8Array(await res.arrayBuffer()) : null;
    }

    async _load() {
      try {
        let bytes = this._store ? await this._store.load(this._storeKey) : null;
        if (bytes) this.stats.loadedFrom = 'store';
        else if (this._url && (bytes = await this._fetchList(this._url))) this.stats.loadedFrom = 'url';
        if (bytes && bytes.byteLength > 0) this.loadWarmList(await maybeGunzip(bytes), 'list');
        // Pack-shipped list: always merge any missing entries (up to maxPipelines) after the profile's.
        const pack = this._packUrl ? await this._fetchList(this._packUrl).catch(() => null) : null;
        const parsed = pack && pack.byteLength > 0 ? decodeWarmList(await maybeGunzip(pack)) : null;
        if (parsed && !parsed.ok) this.stats.loadError = `pack: ${parsed.error}`;
        else if (parsed) {
          const added = this._queueEntries(parsed.entries, 'pack');
          this.stats.packLoaded = added;
          if (added > 0) this.stats.loadedFrom = this.stats.loadedFrom ? `${this.stats.loadedFrom}+pack` : 'pack';
        }
        if (this.stats.loadedFrom) this._log(`loaded ${this.stats.loaded} pipelines from ${this.stats.loadedFrom}`);
      } catch (err) {
        this.stats.loadError = String(err && err.message ? err.message : err).slice(0, 160);
      }
      this._loaded = true;
      this._wakeIfNeeded();
    }

    /** Queue the pipelines of a decoded list (bytes). Returns how many were queued. */
    loadWarmList(bytes, src = 'list') {
      const parsed = decodeWarmList(bytes);
      if (parsed.ok) return this._queueEntries(parsed.entries, src);
      this.stats.loadError = parsed.error;
      return 0;
    }

    _queueEntries(entries, src) {
      if (this._pipelines.size >= this._maxPipelines) return 0;
      let queued = 0;
      for (let i = 0; i < entries.length; i += 1) {
        const e = entries[i];
        if (e.kind === KIND_MODULE) {
          if (!this._modules.has(e.key)) {
            this._modules.set(e.key, e.detail);
            this._moduleBytes += e.detail.length;
          }
          if (e.pack && !this._modulePack.has(e.key)) this._modulePack.set(e.key, e.pack);
        } else if (e.kind === KIND_BGL) {
          this._bgls.set(e.key, e.detail);
        } else if (e.kind === KIND_LAYOUT) {
          this._layouts.set(e.key, e.detail);
        }
      }
      for (let i = 0; i < entries.length && this._pipelines.size < this._maxPipelines; i += 1) {
        const e = entries[i];
        if ((e.kind !== KIND_RENDER && e.kind !== KIND_COMPUTE) || this._pipelines.has(e.key)) continue;
        this._pipelines.set(e.key, {
          kind: e.kind, json: e.detail, snapshot: null, age: e.age, loaded: true, titleSeen: false, state: 'queued', src,
        });
        this._queue.push(e.key);
        queued += 1;
      }
      if (queued > 0) {
        if (this._packChecks.indexOf(src) < 0) this._packChecks.push(src);
        this.stats.loaded += queued;
        this._revision += 1;
        this._wakeIfNeeded();
      }
      return queued;
    }

    _pickEntriesForSave() {
      return warmUse.pickEntriesForSave(this._titleOrder, this._pipelines, this._maxPipelines, this._maxAge);
    }

    _assembleWarmEntries(picked) {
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
        const lj = this._getLayoutJson(l);
        if (lj === undefined) continue;
        refs.length = 0;
        collectRefs(lj, refs);
        for (let r = 0; r < refs.length; r += 2) if (refs[r] === 'b') bgls.add(refs[r + 1]);
      }
      const out = [];
      for (const m of mods) {
        if (!this._modules.has(m)) continue;
        const e = { kind: KIND_MODULE, key: m, detail: this._modules.get(m), age: 0 };
        if (this._modulePack.has(m)) e.pack = this._modulePack.get(m);
        out.push(e);
      }
      for (const b of bgls) {
        const bj = this._getBglJson(b);
        if (bj !== undefined) out.push({ kind: KIND_BGL, key: b, detail: bj, age: 0 });
      }
      for (const l of layouts) {
        const lj = this._getLayoutJson(l);
        if (lj !== undefined) out.push({ kind: KIND_LAYOUT, key: l, detail: lj, age: 0 });
      }
      for (let i = 0; i < picked.length; i += 1) out.push(picked[i]);
      return { entries: out, pipelines: picked.length };
    }

    /**
     * Serialize this run's pipelines (first-use order) followed by loaded ones this run did not reach
     * (age + 1, dropped past maxAge), with the modules and layouts they reference.
     */
    buildWarmList() {
      const raw = this._pickEntriesForSave();
      const picked = new Array(raw.length);
      for (let i = 0; i < raw.length; i += 1) {
        const r = raw[i];
        picked[i] = { kind: r.kind, key: r.key, detail: this._getPipelineJson(r.entry), age: r.age };
      }
      return this._assembleWarmEntries(picked);
    }

    async _buildWarmListAsync() {
      const raw = this._pickEntriesForSave();
      const picked = new Array(raw.length);
      let sliceStart = this._now();
      for (let i = 0; i < raw.length; i += 1) {
        if (this._destroyed) return null;
        const r = raw[i];
        picked[i] = { kind: r.kind, key: r.key, detail: this._getPipelineJson(r.entry), age: r.age };
        if (
          this._yieldSlice &&
          this._encodeSliceMs > 0 &&
          (i & 31) === 31 &&
          i + 1 < raw.length &&
          this._now() - sliceStart >= this._encodeSliceMs
        ) {
          await this._yieldSlice();
          if (this._destroyed) return null;
          sliceStart = this._now();
        }
      }
      return this._assembleWarmEntries(picked);
    }

    _maybeSave(now) {
      if (this._nextSaveDelayMs(now) !== 0) return;
      this.save().catch(() => {});
    }

    /** Persist the list to the store (and POST it to exportUrl). Resolves to the encoded byte length. */
    save() {
      if (this._saving) return this._saving;
      if (!this._hasPersistSink()) {
        this._dirty = false;
        return Promise.resolve(0);
      }
      if (this.stats.saves > 0 && this._revision === this._savedRevision) {
        this._dirty = false;
        return Promise.resolve(this.stats.savedBytes);
      }
      const saveRev = this._revision;
      this._dirty = false;
      this._firstDirtyMs = -Infinity;
      this._lastSaveMs = this._now();
      this._saving = (async () => {
        try {
          const built = await this._buildWarmListAsync();
          if (!built || this._destroyed || built.pipelines === 0) return 0;
          const bytes = await encodeWarmListAsync(built.entries, {
            compress: this._compress,
            gzip: this._gzip,
            sliceMs: this._encodeSliceMs,
            sliceBytes: this._encodeSliceBytes,
            now: this._now,
            yieldFn: this._yieldSlice,
            isCancelled: () => this._destroyed,
          });
          if (!bytes || this._destroyed) return 0;
          if (this._store) await this._store.save(this._storeKey, bytes);
          if (this._exportUrl && this._fetch) {
            await this._fetch(this._exportUrl, { method: 'POST', body: bytes });
          }
          this._savedRevision = saveRev;
          this.stats.saves += 1;
          this.stats.savedEntries = built.pipelines;
          this.stats.savedBytes = bytes.byteLength;
          this.stats.saveError = null;
          this._log(`saved ${built.pipelines} pipelines (${bytes.byteLength} bytes)`);
          return bytes.byteLength;
        } catch (err) {
          this.stats.saveError = String(err && err.message ? err.message : err).slice(0, 160);
          return 0;
        } finally {
          this._saving = null;
          if (this._dirty && !this._destroyed) this._wakeIfNeeded();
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
        liveModules: this._session ? this._session.modules.size : 0,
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
          `pausedMs=${Math.round(s.pausedMs)} saved=${s.savedEntries} liveModules=${s.liveModules}` +
          (s.rebasedPipelines > 0 ? ` rebased=${s.rebasedPipelines}/${s.rebasedModules}m` : '') +
          (s.saveError ? ` saveError=${s.saveError}` : '')
      );
    }

    destroy() {
      this._destroyed = true;
      this._clearTimer();
      this._detachDevice();
      this._bglByKey.clear();
      this._layoutByKey.clear();
    }
  }

  // <pack>.prewarm.pg6w next to the shader pack (query / fragment dropped); null without a pack URL.
  function packPrewarmUrl(url) {
    return typeof url === 'string' && url.trim() ? `${url.trim().replace(/[?#].*$/, '')}.prewarm.pg6w` : null;
  }

  // #2419: gzip saves in a helper worker (pipeline_warm_gzip.js) instead of on the GPU worker thread.
  function createDefaultGzip() {
    if (!(root && root.PlayGta6WarmGzip) && typeof importScripts === 'function') {
      try { importScripts('./pipeline_warm_gzip.js'); } catch (_) { /* optional helper */ }
    }
    return root && root.PlayGta6WarmGzip ? root.PlayGta6WarmGzip.createWorkerGzip() : null;
  }

  // wgpu_worker.js glue (#2419): one warm list per worker, attached to the first device and
  // re-instrumented on every recovered one; `pipelineWarm: false` (option or init payload) opts out.
  function createWorkerAttacher(options, getProcessor) {
    let warm = null;
    return {
      attach(device, initPayload = {}) {
        if (warm) {
          warm.instrumentDevice(device);
          const proc = typeof getProcessor === 'function' ? getProcessor() : null;
          if (proc && typeof proc === 'object') proc._pipelineWarmList = warm;
          return;
        }
        if ((options && options.pipelineWarm === false) || initPayload.pipelineWarm === false) return;
        warm = new PipelineWarmList({
          url: typeof initPayload.pipelineWarmUrl === 'string' ? initPayload.pipelineWarmUrl : null,
          packUrl: initPayload.pipelineWarmPack === false ? null : packPrewarmUrl(initPayload.shaderPackUrl),
          exportUrl: initPayload.pipelineWarmExport === true ? '/__pg6_dump/pipeline-warm.pg6w' : null,
          gzip: createDefaultGzip(),
          isTitleBusy: () => {
            const processor = getProcessor();
            const cache = processor && processor.asyncPipelineCache;
            // lazy_pso_compile.js: with lazyPso enabled, held speculative PSOs are not title work.
            if (cache && cache._lazyPso && cache._lazyPso.enabled) return cache._lazyPso.isDemandBusy(cache);
            return Boolean(cache && ((cache._inFlight | 0) > 0 || (cache._queue && cache._queue.length > 0)));
          },
          // The processor's pack (wgsl_pack_loader.js WgslPackCache); list modules carry 16-hex pack keys.
          packReady: () => {
            const processor = getProcessor();
            const pack = processor && processor.wgslPackCache;
            return Boolean(pack && typeof pack.getWgslAsync === 'function' && pack._shaderEntries && pack._shaderEntries.size > 0);
          },
          packWgsl: (key) => {
            const pack = getProcessor().wgslPackCache;
            return pack.hasShader(`0x${key}`) ? pack.getWgslAsync(`0x${key}`) : null;
          },
          logger: (options && options.logger) || (typeof console !== 'undefined' ? console : null),
        });
        warm.instrumentDevice(device);
        const proc = typeof getProcessor === 'function' ? getProcessor() : null;
        if (proc && typeof proc === 'object') proc._pipelineWarmList = warm;
      },
      instrument(device) {
        if (warm) warm.instrumentDevice(device);
        const proc = typeof getProcessor === 'function' ? getProcessor() : null;
        if (warm && proc && typeof proc === 'object') proc._pipelineWarmList = warm;
      },
      get list() {
        return warm;
      },
    };
  }

  const api = {
    WARM_VERSION, KIND_RENDER, KIND_COMPUTE, KIND_MODULE, KIND_BGL, KIND_LAYOUT, DEFAULTS,
    hashString, hashDescriptor, pipelineKeyOfJson, canonicalJson, encodeWarmList, encodeWarmListAsync, decodeWarmList,
    PipelineWarmList, packPrewarmUrl, createWorkerAttacher,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6PipelineWarmList = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
