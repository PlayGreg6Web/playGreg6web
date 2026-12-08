'use strict';

// O(1) bitmask kind index for WebGPU resource handle IDs.
// Flat Uint16Array(65536) for normal handles (0..65535, zero heap allocations)
// with overflow Map for handle IDs >= 65536.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6ResourceKindIndex) and Node.js CommonJS (module.exports).

(function (root) {
  const FAST_HANDLE_LIMIT = 65536;

  const KIND_NONE = 0;
  const KIND_BUFFER = 1 << 0; // 1
  const KIND_TEXTURE = 1 << 1; // 2
  const KIND_SAMPLER = 1 << 2; // 4
  const KIND_BIND_GROUP = 1 << 3; // 8
  const KIND_BIND_GROUP_LAYOUT = 1 << 4; // 16
  const KIND_PIPELINE = 1 << 5; // 32 (render pipeline)
  const KIND_RENDER_PIPELINE = KIND_PIPELINE;
  const KIND_SHADER_MODULE = 1 << 6; // 64
  const KIND_QUERY_SET = 1 << 7; // 128
  const KIND_SWAPCHAIN = 1 << 8; // 256
  const KIND_VIEW = 1 << 9; // 512 (texture view)
  const KIND_TEXTURE_VIEW = KIND_VIEW;
  const KIND_EXTRA_META = 1 << 10; // 1024
  const KIND_COMPUTE_PIPELINE = 1 << 11; // 2048
  const KIND_PIPELINE_LAYOUT = 1 << 12; // 4096
  const KIND_PENDING_RANGED_PIPELINE = 1 << 13; // 8192

  const KIND_ANY_TEXTURE = KIND_TEXTURE | KIND_VIEW;
  const KIND_ANY_PIPELINE = KIND_PIPELINE | KIND_COMPUTE_PIPELINE | KIND_PENDING_RANGED_PIPELINE;
  const KIND_BG_ENTRY_RESOURCE =
    KIND_BUFFER | KIND_TEXTURE | KIND_VIEW | KIND_SAMPLER | KIND_BIND_GROUP_LAYOUT;
  const KIND_ALL = 0xffff;

  const KIND_NAME_TO_MASK = Object.freeze(
    Object.assign(Object.create(null), {
      buffer: KIND_BUFFER,
      texture: KIND_TEXTURE,
      textureView: KIND_VIEW,
      sampler: KIND_SAMPLER,
      bindGroup: KIND_BIND_GROUP,
      bindGroupLayout: KIND_BIND_GROUP_LAYOUT,
      pipelineLayout: KIND_PIPELINE_LAYOUT,
      shaderModule: KIND_SHADER_MODULE,
      renderPipeline: KIND_PIPELINE,
      computePipeline: KIND_COMPUTE_PIPELINE,
      querySet: KIND_QUERY_SET,
      swapchain: KIND_SWAPCHAIN,
      extraMeta: KIND_EXTRA_META,
      pendingRangedPipeline: KIND_PENDING_RANGED_PIPELINE,
    })
  );

  const REGISTRY_KIND_BITS = Object.freeze([
    KIND_BUFFER, KIND_TEXTURE, KIND_VIEW, KIND_SAMPLER, KIND_BIND_GROUP,
    KIND_BIND_GROUP_LAYOUT, KIND_PIPELINE_LAYOUT, KIND_SHADER_MODULE,
    KIND_PIPELINE, KIND_COMPUTE_PIPELINE,
  ]);

  const REGISTRY_KIND_NAMES = Object.freeze([
    'buffer', 'texture', 'textureView', 'sampler', 'bindGroup',
    'bindGroupLayout', 'pipelineLayout', 'shaderModule',
    'renderPipeline', 'computePipeline',
  ]);

  function kindNameToMask(name) {
    if (typeof name !== 'string') return 0;
    const mask = KIND_NAME_TO_MASK[name];
    return mask !== undefined ? mask : 0;
  }

  class ResourceKindIndex {
    constructor(options = null) {
      const fastLimit =
        options &&
        typeof options === 'object' &&
        typeof options.fastLimit === 'number' &&
        Number.isSafeInteger(options.fastLimit) &&
        options.fastLimit >= 0
          ? options.fastLimit
          : FAST_HANDLE_LIMIT;
      this._fastLimit = fastLimit;
      this._table = new Uint16Array(fastLimit);
      this._highWater = 0;
      this._overflow = new Map();
    }

    get fastLimit() { return this._fastLimit; }
    get highWater() { return this._highWater; }
    get overflowSize() { return this._overflow.size; }

    mark(id, mask) {
      const bits = mask & 0xffff;
      if (bits === 0 || typeof id !== 'number' || id < 0) return;
      if (id < this._fastLimit && (id | 0) === id) {
        this._table[id] |= bits;
        if (id >= this._highWater) this._highWater = id + 1;
        return;
      }
      if (Number.isSafeInteger(id)) {
        this._overflow.set(id, ((this._overflow.get(id) || 0) | bits) & 0xffff);
      }
    }

    unmark(id, mask) {
      const bits = mask & 0xffff;
      if (bits === 0 || typeof id !== 'number' || id < 0) return;
      const keep = (~bits) & 0xffff;
      if (id < this._fastLimit && (id | 0) === id) {
        if (id < this._highWater) this._table[id] &= keep;
        return;
      }
      if (this._overflow.size > 0 && Number.isSafeInteger(id)) {
        const prev = this._overflow.get(id);
        if (prev !== undefined) {
          const next = prev & keep;
          if (next === 0) this._overflow.delete(id);
          else this._overflow.set(id, next);
        }
      }
    }

    get(id) {
      if (typeof id !== 'number' || id < 0) return 0;
      if (id < this._fastLimit && (id | 0) === id) {
        return id < this._highWater ? this._table[id] : 0;
      }
      return this._overflow.size > 0 && Number.isSafeInteger(id)
        ? this._overflow.get(id) || 0
        : 0;
    }

    has(id, mask) {
      return (this.get(id) & (mask & 0xffff)) !== 0;
    }

    take(id) {
      if (typeof id !== 'number' || id < 0) return 0;
      if (id < this._fastLimit && (id | 0) === id) {
        if (id >= this._highWater) return 0;
        const mask = this._table[id];
        if (mask !== 0) this._table[id] = 0;
        return mask;
      }
      if (this._overflow.size > 0 && Number.isSafeInteger(id)) {
        const mask = this._overflow.get(id) || 0;
        if (mask !== 0) this._overflow.delete(id);
        return mask;
      }
      return 0;
    }

    clear() {
      if (this._highWater > 0) {
        this._table.fill(0, 0, this._highWater);
        this._highWater = 0;
      }
      if (this._overflow.size > 0) this._overflow.clear();
    }
  }

  function createResourceKindIndex(options = null) {
    return new ResourceKindIndex(options);
  }

  function getOrCreateProcessorKindIndex(processor) {
    if (!processor || typeof processor !== 'object') return null;
    let idx = processor._resourceKindIndex;
    if (!idx) {
      idx = new ResourceKindIndex();
      processor._resourceKindIndex = idx;
    }
    return idx;
  }

  function wrapCreator(TargetProto, methodName, kindMask, fromView) {
    const orig = TargetProto[methodName];
    if (typeof orig !== 'function' || orig._playGta6KindWrapped) return;
    const wrapped = fromView
      ? function kindTrackedViewCreate(processor, view, payloadOffset) {
          const result = orig.apply(this, arguments);
          if (processor && view && typeof view.getUint32 === 'function') {
            getOrCreateProcessorKindIndex(processor).mark(view.getUint32(payloadOffset, true), kindMask);
          }
          return result;
        }
      : function kindTrackedDirectCreate(processor, id) {
          const result = orig.apply(this, arguments);
          if (processor && typeof id === 'number') {
            getOrCreateProcessorKindIndex(processor).mark(id, kindMask);
          }
          return result;
        };
    wrapped._playGta6KindWrapped = true;
    TargetProto[methodName] = wrapped;
  }

  function markProcessorResourceKind(processor, id, kindMask) {
    if (!processor || typeof processor !== 'object' || typeof id !== 'number' || id < 0) return;
    getOrCreateProcessorKindIndex(processor).mark(id, kindMask);
  }

  function wrapPendingRangedPipeline(TargetProto) {
    const orig = TargetProto.registerPendingRangedPipeline;
    if (typeof orig !== 'function' || orig._playGta6KindWrapped) return;
    const wrapped = function kindTrackedPendingRangedPipeline(processor, id, kind) {
      const result = orig.apply(this, arguments);
      if (processor && typeof id === 'number') {
        const baseMask =
          kind === 'compute' || kind === 'compute2' ? KIND_COMPUTE_PIPELINE : KIND_PIPELINE;
        const isPending = Boolean(result && (result === true || result.pending));
        const markMask = isPending ? (baseMask | KIND_PENDING_RANGED_PIPELINE) : baseMask;
        getOrCreateProcessorKindIndex(processor).mark(id, markMask);
      }
      return result;
    };
    wrapped._playGta6KindWrapped = true;
    TargetProto.registerPendingRangedPipeline = wrapped;
  }

  function wrapWgpuResourceOpsCreateMethods(TargetProto) {
    if (!TargetProto || typeof TargetProto !== 'object') return;
    wrapCreator(TargetProto, 'handleCreateBuffer', KIND_BUFFER, true);
    wrapCreator(TargetProto, 'createTrackedTexture', KIND_ANY_TEXTURE, false);
    wrapCreator(TargetProto, 'reconcileTrackedTextureAfterExternalCreate', KIND_ANY_TEXTURE, false);
    wrapCreator(TargetProto, 'handleCreateSampler', KIND_SAMPLER, true);
    wrapCreator(TargetProto, 'handleCreateBindGroup', KIND_BIND_GROUP, true);
    wrapCreator(TargetProto, 'handleCreateRenderPipeline', KIND_PIPELINE, true);
    wrapCreator(TargetProto, 'handleCreateComputePipeline', KIND_COMPUTE_PIPELINE, true);
    wrapCreator(TargetProto, 'registerComputePipelineV1', KIND_COMPUTE_PIPELINE, false);
    wrapCreator(TargetProto, 'handleCreateShaderModule', KIND_SHADER_MODULE, true);
    wrapPendingRangedPipeline(TargetProto);
  }

  const api = Object.freeze({
    FAST_HANDLE_LIMIT,
    KIND_NONE, KIND_BUFFER, KIND_TEXTURE, KIND_SAMPLER, KIND_BIND_GROUP,
    KIND_BIND_GROUP_LAYOUT, KIND_PIPELINE, KIND_RENDER_PIPELINE,
    KIND_SHADER_MODULE, KIND_QUERY_SET, KIND_SWAPCHAIN, KIND_VIEW,
    KIND_TEXTURE_VIEW, KIND_EXTRA_META, KIND_COMPUTE_PIPELINE,
    KIND_PIPELINE_LAYOUT, KIND_PENDING_RANGED_PIPELINE,
    KIND_ANY_TEXTURE, KIND_ANY_PIPELINE, KIND_BG_ENTRY_RESOURCE, KIND_ALL,
    KIND_NAME_TO_MASK, REGISTRY_KIND_BITS, REGISTRY_KIND_NAMES,
    kindNameToMask, ResourceKindIndex, createResourceKindIndex,
    getOrCreateProcessorKindIndex, markProcessorResourceKind, wrapWgpuResourceOpsCreateMethods,
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6ResourceKindIndex = api;
  if (root && typeof root === 'object') root.PlayGta6ResourceKindIndex = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
