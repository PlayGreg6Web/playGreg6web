'use strict';

// Pipeline creation census (#2419): how many WebGPU pipelines the bridge asks for per title PSO.
//
// The state bridge turns one D3D12 PSO into several CreateRenderPipeline2 packets because WebGPU
// bakes state that D3D12 sets per draw (bound RTV/DSV formats, sample count, topology, vertex
// strides, read-only depth). The worker then adds pass-compatible variants of its own. This module
// records every create packet and classifies it so a boot report can say where the extra compiles
// come from:
//   - newPso:        first request for a PSO identity (shader hashes + root signature + fixed state)
//   - variant:       same PSO identity, different baked dynamic state (reason = changed fields)
//   - duplicate:     identical module ids + layout id + key under another pipeline id
//   - recreate:      the same pipeline id created again
// Cheap enough to stay on: one FNV-1a pass over the 376-byte key per create packet, bounded maps.
//
// Zero dependencies; UMD for classic workers (globalThis.PlayGta6PipelineCensus) and Node CommonJS.
(function (root) {
  // GpuRenderPipelineKey byte offsets (runtime/abi/playgta6_abi.h, pso::GraphicsPipelineKey).
  const KEY_OFFSET = 16;
  const KEY_SIZE = 376;
  const COLOR_TARGETS = 24;
  const COLOR_TARGET_STRIDE = 12;
  const MAX_COLOR_TARGETS = 8;
  const DEPTH_FORMAT = 120;
  const DEPTH_WRITE = 121;
  const STENCIL_WRITE_MASK = 132;
  const TOPOLOGY = 152;
  const STRIP_INDEX_FORMAT = 153;
  const SAMPLE_COUNT = 160;
  const SAMPLE_MASK = 164;
  const VERTEX_BUFFERS = 180;
  const VERTEX_BUFFER_STRIDE = 8;
  const MAX_VERTEX_BUFFERS = 8;

  const DEFAULT_MAX_ENTRIES = 16384;
  const TOP_GROUPS = 8;

  // Fields of the key that come from per-draw D3D12 state rather than from the PSO.
  const VARIANT_FIELDS = [
    'colorFormats',
    'depthFormat',
    'depthReadOnly',
    'topology',
    'sampleCount',
    'vertexStrides',
  ];
  const COMPUTE_VARIANT_FIELDS = ['module', 'layout'];

  function fnv1a(bytes, h) {
    let x = h >>> 0;
    for (let i = 0; i < bytes.length; i += 1) {
      x ^= bytes[i];
      x = Math.imul(x, 0x01000193) >>> 0;
    }
    return x;
  }

  function hashKey(bytes) {
    // Two independent 32-bit lanes; collisions at a few thousand keys are negligible.
    const a = fnv1a(bytes, 0x811c9dc5);
    const b = fnv1a(bytes, 0x9e3779b9);
    return `${a.toString(16)}:${b.toString(16)}`;
  }

  function readVariantFields(key) {
    const colors = [];
    for (let i = 0; i < MAX_COLOR_TARGETS; i += 1) colors.push(key[COLOR_TARGETS + i * COLOR_TARGET_STRIDE]);
    const strides = [];
    const dv = new DataView(key.buffer, key.byteOffset, key.byteLength);
    for (let i = 0; i < MAX_VERTEX_BUFFERS; i += 1) {
      strides.push(dv.getUint32(VERTEX_BUFFERS + i * VERTEX_BUFFER_STRIDE, true));
    }
    return {
      colorFormats: colors.join(','),
      depthFormat: String(key[DEPTH_FORMAT]),
      depthReadOnly: `${key[DEPTH_WRITE]}/${dv.getUint32(STENCIL_WRITE_MASK, true)}`,
      topology: `${key[TOPOLOGY]}/${key[STRIP_INDEX_FORMAT]}`,
      sampleCount: String(dv.getUint32(SAMPLE_COUNT, true)),
      vertexStrides: strides.join(','),
    };
  }

  // The key with every per-draw field zeroed: what the title's PSO alone determines.
  function psoIdentityBytes(key) {
    const id = key.slice();
    for (let i = 0; i < MAX_COLOR_TARGETS; i += 1) id[COLOR_TARGETS + i * COLOR_TARGET_STRIDE] = 0;
    id[DEPTH_FORMAT] = 0;
    id[DEPTH_WRITE] = 0;
    id.fill(0, STENCIL_WRITE_MASK, STENCIL_WRITE_MASK + 4);
    id[TOPOLOGY] = 0;
    id[STRIP_INDEX_FORMAT] = 0;
    id.fill(0, SAMPLE_COUNT, SAMPLE_MASK + 4);
    for (let i = 0; i < MAX_VERTEX_BUFFERS; i += 1) {
      const at = VERTEX_BUFFERS + i * VERTEX_BUFFER_STRIDE;
      id.fill(0, at, at + 4);
    }
    return id;
  }

  function bump(map, key, n = 1) {
    map[key] = (map[key] || 0) + n;
  }

  class PipelineCensus {
    constructor(options = {}) {
      this.maxEntries =
        Number.isInteger(options.maxEntries) && options.maxEntries > 0 ? options.maxEntries : DEFAULT_MAX_ENTRIES;
      this.now = typeof options.now === 'function' ? options.now : () => Date.now();
      this.reset();
    }

    reset() {
      this.render = this._emptyKind();
      this.compute = this._emptyKind();
      /** psoIdentity -> { fields, variants: Set<fullKey>, requests } */
      this._renderGroups = new Map();
      this._computeGroups = new Map();
      this.passVariants = { created: 0, reasons: {} };
      this.overflow = 0;
    }

    _emptyKind() {
      return {
        requests: 0,
        newPso: 0,
        variant: 0,
        duplicate: 0,
        recreate: 0,
        variantReasons: {},
        _ids: new Set(),
        _full: new Set(),
      };
    }

    _full(kindStats) {
      return kindStats._ids.size + kindStats._full.size >= this.maxEntries;
    }

    /** Record one CreateRenderPipeline2 payload (392 bytes at `offset`). */
    recordRender(view, offset) {
      if (!view || offset + KEY_OFFSET + KEY_SIZE > view.byteLength) return null;
      const s = this.render;
      s.requests += 1;
      const id = view.getUint32(offset, true);
      const vsId = view.getUint32(offset + 4, true);
      const fsId = view.getUint32(offset + 8, true);
      const layoutId = view.getUint32(offset + 12, true);
      const key = new Uint8Array(view.buffer, view.byteOffset + offset + KEY_OFFSET, KEY_SIZE);
      const keyHash = hashKey(key);
      const fullKey = `${vsId}/${fsId}/${layoutId}/${keyHash}`;
      const psoKey = hashKey(psoIdentityBytes(key));
      return this._classify(s, this._renderGroups, id, fullKey, psoKey, VARIANT_FIELDS, () => readVariantFields(key), {
        vsId,
        fsId,
        layoutId,
        keyHash,
      });
    }

    /** Record one compute create: v2 payload (cs module, layout, 16-byte key) or v1 (cs module only). */
    recordCompute(id, csId, layoutId = 0, csShaderHash = '') {
      const s = this.compute;
      s.requests += 1;
      const fullKey = `${csId}/${layoutId}`;
      const psoKey = csShaderHash ? `h${csShaderHash}` : `m${csId}`;
      const fields = () => ({ module: String(csId), layout: String(layoutId) });
      return this._classify(s, this._computeGroups, id, fullKey, psoKey, COMPUTE_VARIANT_FIELDS, fields, {
        csId,
        layoutId,
      });
    }

    recordComputeV2(view, offset) {
      if (!view || offset + 32 > view.byteLength) return null;
      const hash =
        view.getUint32(offset + 20, true).toString(16).padStart(8, '0') +
        view.getUint32(offset + 16, true).toString(16).padStart(8, '0');
      const rootSig = view.getUint32(offset + 24, true);
      return this.recordCompute(
        view.getUint32(offset, true),
        view.getUint32(offset + 4, true),
        view.getUint32(offset + 8, true),
        `${hash}/${rootSig}`
      );
    }

    _classify(s, groups, id, fullKey, psoKey, fieldNames, readFields, detail) {
      if (s._ids.has(id)) {
        s.recreate += 1;
        return { kind: 'recreate', ...detail };
      }
      if (this._full(s)) {
        this.overflow += 1;
        return null;
      }
      s._ids.add(id);
      if (s._full.has(fullKey)) {
        s.duplicate += 1;
        const g = groups.get(psoKey);
        if (g) g.requests += 1;
        return { kind: 'duplicate', ...detail };
      }
      s._full.add(fullKey);
      const fields = readFields();
      const group = groups.get(psoKey);
      if (!group) {
        groups.set(psoKey, { fields, variants: 1, requests: 1 });
        s.newPso += 1;
        return { kind: 'newPso', ...detail };
      }
      group.variants += 1;
      group.requests += 1;
      const changed = [];
      for (let i = 0; i < fieldNames.length; i += 1) {
        const name = fieldNames[i];
        if (fields[name] !== group.fields[name]) changed.push(name);
      }
      // Same PSO identity and same per-draw fields: only module or layout ids differ.
      const reason = changed.length > 0 ? changed.join('+') : 'moduleOrLayoutId';
      bump(s.variantReasons, reason);
      s.variant += 1;
      return { kind: 'variant', reason, ...detail };
    }

    /**
     * Record a worker-side pass-compatible variant build (pipeline_packet_codec
     * getOrCreatePassCompatibleRenderPipeline): the pass's attachments differ from the pipeline's.
     */
    recordPassVariant(reasons) {
      this.passVariants.created += 1;
      bump(this.passVariants.reasons, Array.isArray(reasons) && reasons.length > 0 ? reasons.join('+') : 'unknown');
    }

    _kindSnapshot(s, groups) {
      const top = [];
      for (const g of groups.values()) {
        if (g.requests > 1) top.push(g.requests);
      }
      top.sort((a, b) => b - a);
      return {
        requests: s.requests,
        distinctIds: s._ids.size,
        distinctDescriptors: s._full.size,
        psoIdentities: groups.size,
        newPso: s.newPso,
        variant: s.variant,
        duplicate: s.duplicate,
        recreate: s.recreate,
        variantReasons: { ...s.variantReasons },
        requestsPerPsoTop: top.slice(0, TOP_GROUPS),
      };
    }

    snapshot() {
      return {
        render: this._kindSnapshot(this.render, this._renderGroups),
        compute: this._kindSnapshot(this.compute, this._computeGroups),
        passVariants: { created: this.passVariants.created, reasons: { ...this.passVariants.reasons } },
        overflow: this.overflow,
      };
    }
  }

  const exportedApi = {
    KEY_OFFSET,
    KEY_SIZE,
    VARIANT_FIELDS,
    hashKey,
    psoIdentityBytes,
    readVariantFields,
    PipelineCensus,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6PipelineCensus = exportedApi;
  } else if (root) {
    root.PlayGta6PipelineCensus = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
