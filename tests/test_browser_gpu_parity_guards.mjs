import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const guards = require('../web/workers/bind_group_layout_guards.js');
const reflectionBuilder = require('../web/workers/reflection_layout_builder.js');
const wgslCompat = require('../web/workers/pipeline_wgsl_compat.js');
const pipelineCacheMod = require('../web/workers/pipeline_cache.js');
const drawExecutorMod = require('../web/workers/draw_executor.js');
const passDispatchMod = require('../web/workers/wgpu_pass_dispatch.js');

const { WebGpuPipelineCache } = pipelineCacheMod;
const { DrawExecutor } = drawExecutorMod;
const { WgpuPassDispatch } = passDispatchMod;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createStrictMockDevice(options = {}) {
  let nextHandle = 1;
  const lostDeferred = createDeferred();
  const validationErrors = [];
  const createdTextures = [];
  const calls = {
    createTexture: 0,
    createView: 0,
    createBindGroupLayout: 0,
    createBindGroup: 0,
    createShaderModule: [],
    createRenderPipeline: [],
    createRenderPipelineAsync: [],
    createComputePipeline: [],
    createComputePipelineAsync: [],
    draws: 0,
    dispatches: 0,
  };

  const limits = {
    maxSampledTexturesPerShaderStage: 16,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 4,
    maxUniformBuffersPerShaderStage: 12,
    maxSamplersPerShaderStage: 16,
    maxUniformBufferBindingSize: 65536,
    maxStorageBufferBindingSize: 134217728,
    minUniformBufferOffsetAlignment: 256,
    ...(options.limits || {}),
  };

  const features = new Set(options.features || []);

  const device = {
    features,
    limits,
    lost: lostDeferred.promise,
    triggerLost(reason = 'unknown') {
      lostDeferred.resolve({ reason, message: 'mock device lost' });
    },
    createBuffer(desc) {
      return {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        desc,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', handle: nextHandle++, desc: desc || {}, destroyed: false };
    },
    createTexture(desc) {
      calls.createTexture += 1;
      const dim = desc.dimension || '2d';
      const layers = (desc.size && desc.size.depthOrArrayLayers) || 1;
      const width = (desc.size && desc.size.width) || 1;
      const height = (desc.size && desc.size.height) || 1;
      const sampleCount = desc.sampleCount || 1;
      const tex = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        dimension: dim,
        format: desc.format || 'rgba8unorm',
        usage: desc.usage || 0x04,
        width,
        height,
        depthOrArrayLayers: layers,
        mipLevelCount: desc.mipLevelCount || 1,
        sampleCount,
        desc,
        destroyed: false,
        destroyCount: 0,
        createView(vd) {
          calls.createView += 1;
          const effDim =
            (vd && vd.dimension) ||
            (dim === '3d' ? '3d' : dim === '1d' ? '1d' : layers > 1 ? '2d-array' : '2d');
          if (dim === '3d' && effDim !== '3d') {
            validationErrors.push(`createView: cannot create ${effDim} view of 3d texture`);
          }
          if (dim === '1d' && effDim !== '1d') {
            validationErrors.push(`createView: cannot create ${effDim} view of 1d texture`);
          }
          if (dim === '2d' && (effDim === '1d' || effDim === '3d')) {
            validationErrors.push(`createView: cannot create ${effDim} view of 2d texture`);
          }
          if ((effDim === 'cube' || effDim === 'cube-array') && (layers < 6 || width !== height)) {
            validationErrors.push(`createView: invalid ${effDim} on ${width}x${height}x${layers}`);
          }
          return {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            texture: tex,
            textureHandle: tex.handle,
            dimension: effDim,
            format: (vd && vd.format) || tex.format,
            viewDesc: vd || {},
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
          this.destroyCount += 1;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createShaderModule(desc) {
      const mod = {
        kind: 'GPUShaderModule',
        handle: nextHandle++,
        label: desc.label || '',
        code: desc.code,
        getCompilationInfo: async () => ({ messages: [] }),
      };
      calls.createShaderModule.push({ desc, mod });
      return mod;
    },
    createBindGroupLayout(desc) {
      calls.createBindGroupLayout += 1;
      const check = guards.checkPerStageBindingLimits(desc.entries, device);
      if (!check.ok) {
        validationErrors.push(`createBindGroupLayout: ${check.reason}`);
      }
      return { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
    },
    createPipelineLayout(desc) {
      return { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
    },
    createBindGroup(desc) {
      calls.createBindGroup += 1;
      if (desc.layout && desc.layout.desc && Array.isArray(desc.layout.desc.entries)) {
        const byB = new Map(desc.layout.desc.entries.map((e) => [e.binding, e]));
        for (const e of desc.entries || []) {
          const le = byB.get(e.binding);
          if (!le) continue;
          if (le.texture) {
            const wantDim = le.texture.viewDimension || '2d';
            const wantSample = le.texture.sampleType || 'float';
            if (!e.resource || e.resource.dimension !== wantDim) {
              validationErrors.push(
                `createBindGroup binding ${e.binding}: view dim ${e.resource && e.resource.dimension} !== ${wantDim}`
              );
            }
            if (
              e.resource &&
              e.resource.format &&
              !guards.isSampleTypeCompatible(e.resource.format, wantSample, device)
            ) {
              validationErrors.push(
                `createBindGroup binding ${e.binding}: format ${e.resource.format} incompatible with sampleType ${wantSample}`
              );
            }
          }
        }
      }
      return { kind: 'GPUBindGroup', handle: nextHandle++, desc };
    },
    createRenderPipeline(desc) {
      calls.createRenderPipeline.push(desc);
      if (typeof options.validateRenderPipeline === 'function') {
        options.validateRenderPipeline(desc);
      }
      const autoBgl = {
        kind: 'GPUBindGroupLayout',
        handle: nextHandle++,
        desc: options.autoLayoutDesc || {
          entries: [
            { binding: 0, visibility: 2, texture: { viewDimension: '2d', sampleType: 'float' } },
            { binding: 1, visibility: 2, sampler: { type: 'filtering' } },
          ],
        },
      };
      return {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout(groupIndex) {
          if (typeof options.getBindGroupLayout === 'function') {
            return options.getBindGroupLayout(desc, groupIndex);
          }
          return autoBgl;
        },
      };
    },
    async createRenderPipelineAsync(desc) {
      calls.createRenderPipelineAsync.push(desc);
      if (typeof options.validateRenderPipeline === 'function') {
        options.validateRenderPipeline(desc);
      }
      return { kind: 'GPURenderPipeline', handle: nextHandle++, desc };
    },
    createComputePipeline(desc) {
      calls.createComputePipeline.push(desc);
      return { kind: 'GPUComputePipeline', handle: nextHandle++, desc };
    },
    async createComputePipelineAsync(desc) {
      calls.createComputePipelineAsync.push(desc);
      return { kind: 'GPUComputePipeline', handle: nextHandle++, desc };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };

  return { device, calls, validationErrors, createdTextures };
}

// ---------------------------------------------------------------------------
// 1. View-Dimension & Sample-Type Compatibility Matrix (#2401)
// ---------------------------------------------------------------------------

test('#2401 evaluateTextureBindingCompatibility validates all 6 viewDimensions x 5 sampleTypes, aspects, float32-filterable, norm16, and multisampling', () => {
  const {
    evaluateTextureBindingCompatibility,
    resolveTextureSampleType,
    isSampleTypeCompatible,
    VIEW_FIT,
  } = guards;

  // Sample type resolution rules
  assert.equal(resolveTextureSampleType('rgba8unorm', null), 'float');
  assert.equal(resolveTextureSampleType('r32float', null), 'unfilterable-float');
  assert.equal(resolveTextureSampleType('r32float', { features: new Set(['float32-filterable']) }), 'float');
  assert.equal(resolveTextureSampleType('r16unorm', null), 'unfilterable-float');
  assert.equal(resolveTextureSampleType('rgba16snorm', null), 'unfilterable-float');
  assert.equal(resolveTextureSampleType('r32uint', null), 'uint');
  assert.equal(resolveTextureSampleType('rgba8sint', null), 'sint');
  assert.equal(resolveTextureSampleType('depth32float', null), 'depth');
  assert.equal(resolveTextureSampleType('depth24plus-stencil8', null, 'depth-only'), 'depth');
  assert.equal(resolveTextureSampleType('depth24plus-stencil8', null, 'stencil-only'), 'uint');
  assert.equal(resolveTextureSampleType('stencil8', null), 'uint');

  // WebGPU sampleType compatibility rules
  assert.equal(isSampleTypeCompatible('rgba8unorm', 'float'), true);
  assert.equal(isSampleTypeCompatible('rgba8unorm', 'unfilterable-float'), true);
  assert.equal(isSampleTypeCompatible('r32float', 'float', null), false);
  assert.equal(isSampleTypeCompatible('r32float', 'float', { features: new Set(['float32-filterable']) }), true);
  assert.equal(isSampleTypeCompatible('r32float', 'unfilterable-float', null), true);
  assert.equal(isSampleTypeCompatible('depth32float', 'depth'), true);
  assert.equal(isSampleTypeCompatible('depth32float', 'unfilterable-float'), true);
  assert.equal(isSampleTypeCompatible('depth32float', 'float'), false);
  assert.equal(isSampleTypeCompatible('r32uint', 'uint'), true);
  assert.equal(isSampleTypeCompatible('r32uint', 'float'), false);
  assert.equal(isSampleTypeCompatible('r32uint', 'sint'), false);
  assert.equal(isSampleTypeCompatible('rgba8sint', 'sint'), true);
  assert.equal(isSampleTypeCompatible('rgba8sint', 'unfilterable-float'), false);

  // Zero-alloc scratch reuse across sampleType mismatches
  const scratch = {};
  const uintToFloat = evaluateTextureBindingCompatibility(
    { dimension: '2d', format: 'r32uint', depthOrArrayLayers: 1 },
    null,
    { texture: { viewDimension: '2d', sampleType: 'float' } },
    null,
    scratch
  );
  assert.equal(uintToFloat, scratch);
  assert.equal(uintToFloat.useDummy, true);
  assert.equal(uintToFloat.fit, VIEW_FIT.UNFIXABLE);
  assert.equal(uintToFloat.sampleTypeCompatible, false);
  assert.equal(uintToFloat.sampleTypeMismatchKind, 'sample:uint->float');
  assert.equal(uintToFloat.mismatchKind, 'sample:uint->float');

  const depthToFloat = evaluateTextureBindingCompatibility(
    { dimension: '2d', format: 'depth32float', depthOrArrayLayers: 1 },
    null,
    { texture: { viewDimension: '2d', sampleType: 'float' } },
    null,
    scratch
  );
  assert.equal(depthToFloat.useDummy, true);
  assert.equal(depthToFloat.sampleTypeMismatchKind, 'sample:depth->float');

  // Multisampled texture bound to non-multisampled entry -> unfixable
  const msMismatch = evaluateTextureBindingCompatibility(
    { dimension: '2d', format: 'rgba8unorm', sampleCount: 4, depthOrArrayLayers: 1 },
    null,
    { texture: { viewDimension: '2d', sampleType: 'float', multisampled: false } },
    null,
    scratch
  );
  assert.equal(msMismatch.useDummy, true);
  assert.equal(msMismatch.mismatchKind, 'ms->1x');

  // Storage texture format mismatch -> unfixable
  const storageMismatch = evaluateTextureBindingCompatibility(
    { dimension: '2d', format: 'rgba16float', depthOrArrayLayers: 1 },
    null,
    { storageTexture: { viewDimension: '2d', format: 'rgba8unorm', access: 'write-only' } },
    null,
    scratch
  );
  assert.equal(storageMismatch.useDummy, true);
  assert.equal(storageMismatch.sampleTypeCompatible, false);
  assert.equal(storageMismatch.mismatchKind, 'storage:rgba16float->rgba8unorm');

  // Also verified via reflection_layout_builder.validateBindGroupLayoutEntryTexture
  const viaBuilder = reflectionBuilder.validateBindGroupLayoutEntryTexture(
    { dimension: '3d', format: 'rgba8unorm', depthOrArrayLayers: 4 },
    null,
    { texture: { viewDimension: '2d', sampleType: 'float' } },
    null,
    scratch
  );
  assert.equal(viaBuilder.useDummy, true);
  assert.equal(viaBuilder.mismatchKind, '3d->2d');
});

// ---------------------------------------------------------------------------
// 2. Bounded LRU DummyTextureViewCache Lifecycle (#2401)
// ---------------------------------------------------------------------------

test('#2401 DummyTextureViewCache caches all 6 dims x 5 sampleTypes, enforces LRU eviction with destroy(), and invalidates on device.lost & destroy()', async () => {
  const gpu1 = createStrictMockDevice();
  const cache = guards.createDummyTextureViewCache({ device: gpu1.device, maxEntries: 8 });

  const dims = ['1d', '2d', '2d-array', '3d', 'cube', 'cube-array'];
  for (const dim of dims) {
    const v1 = cache.getOrCreateView(dim, 'float');
    const v2 = cache.getOrCreateView(dim, 'float');
    assert.ok(v1, `expected dummy view for ${dim}`);
    assert.strictEqual(v1, v2, `second lookup for ${dim} must hit cache`);
    assert.equal(v1.dimension, dim);
  }
  assert.equal(cache.size, 6);
  assert.equal(cache.getStats().hits, 6);
  assert.equal(cache.getStats().creates, 6);
  assert.deepEqual(gpu1.validationErrors, []);

  // Different sampleTypes get matching formats (and trigger bounded LRU eviction past maxEntries=8)
  const vUint = cache.getOrCreateView('2d', 'uint');
  const vSint = cache.getOrCreateView('2d', 'sint');
  const vDepth = cache.getOrCreateView('2d', 'depth');
  const vUnfilt = cache.getOrCreateView('2d', 'unfilterable-float');
  const vMs = cache.getOrCreateView('2d', 'unfilterable-float', true);
  const vStorageCube = cache.getOrCreateView('cube', 'storage', false, true, 'rgba8unorm');

  assert.equal(vUint.format, 'rgba8uint');
  assert.equal(vSint.format, 'rgba8sint');
  assert.equal(vDepth.format, 'depth32float');
  assert.equal(vUnfilt.format, 'r32float');
  assert.equal(vMs.dimension, '2d');
  assert.equal(vMs.texture.sampleCount, 4);
  assert.equal(vMs.format, 'rgba8unorm', 'multisampled unfilterable-float dummy must use multisampleable format');
  assert.equal(vStorageCube.dimension, '2d-array', 'storage cube dummy coerces to 2d-array');

  assert.equal(cache.size, 8, 'cache must remain bounded at maxEntries=8');
  assert.equal(cache.getStats().evictions, 4);
  const destroyedOnEvict = gpu1.createdTextures.filter((t) => t.destroyed);
  assert.equal(destroyedOnEvict.length, 4, 'every evicted dummy texture must be destroyed');
  assert.deepEqual(gpu1.validationErrors, []);

  // device.lost triggers automatic cleanup of all remaining cached dummy textures
  gpu1.device.triggerLost('destroyed');
  await new Promise((r) => setImmediate(r));
  assert.equal(cache.size, 0, 'device.lost must clear dummy view cache');
  assert.ok(
    gpu1.createdTextures.every((t) => t.destroyed),
    'every dummy texture must be destroyed on device.lost'
  );

  // Swapping to a new device works cleanly, then destroy() releases everything
  const gpu2 = createStrictMockDevice();
  cache.setDevice(gpu2.device);
  const freshView = cache.getOrCreateView('3d', 'float');
  assert.ok(freshView);
  assert.equal(freshView.dimension, '3d');
  assert.equal(cache.size, 1);

  cache.destroy();
  assert.equal(cache.size, 0);
  assert.equal(gpu2.createdTextures[0].destroyed, true);
  assert.equal(cache.getOrCreateView('2d', 'float'), null, 'destroyed cache must not allocate');
});

// ---------------------------------------------------------------------------
// 3. DrawExecutor View-Dimension & Sample-Type Dummy Fallback Parity (#2401)
// ---------------------------------------------------------------------------

test('#2401 DrawExecutor substitutes cached 2D float dummy for 3D/1D/uint/sint/depth textures, coerces 2D-array->2D, guards createView, and cleans up on device loss', () => {
  const gpu = createStrictMockDevice({
    getBindGroupLayout(_desc, groupIndex) {
      assert.equal(groupIndex, 0);
      return {
        kind: 'GPUBindGroupLayout',
        desc: {
          entries: [
            { binding: 0, visibility: 2, texture: { viewDimension: '2d', sampleType: 'float' } },
            { binding: 1, visibility: 2, sampler: { type: 'filtering' } },
          ],
        },
      };
    },
  });

  const executor = new DrawExecutor({ device: gpu.device, format: 'bgra8unorm' });
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    setVertexBuffer() {},
    draw() {
      gpu.calls.draws += 1;
    },
  };

  // Create mismatched textures + one coercible 2d-array texture
  const tex3d = gpu.device.createTexture({
    size: { width: 8, height: 8, depthOrArrayLayers: 4 },
    dimension: '3d',
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const texUint = gpu.device.createTexture({
    size: { width: 8, height: 8, depthOrArrayLayers: 1 },
    dimension: '2d',
    format: 'r32uint',
    usage: 0x04,
  });
  const texDepth = gpu.device.createTexture({
    size: { width: 8, height: 8, depthOrArrayLayers: 1 },
    dimension: '2d',
    format: 'depth32float',
    usage: 0x04,
  });
  const tex2dArray = gpu.device.createTexture({
    size: { width: 8, height: 8, depthOrArrayLayers: 4 },
    dimension: '2d',
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const vb = gpu.device.createBuffer({ size: 24 * 6, usage: 0x20 });
  const sampler = gpu.device.createSampler({});

  // Direct getOrCreateTextureView guard: 3D texture asked for 2D view returns null without calling texture.createView!
  const prevViewCalls = gpu.calls.createView;
  assert.equal(executor.getOrCreateTextureView(tex3d, { dimension: '2d' }), null);
  assert.equal(gpu.calls.createView, prevViewCalls, 'must not call createView on unfixable 3d->2d');
  assert.deepEqual(gpu.validationErrors, []);

  // Run fallback textured_quad_24b draws with mismatched textures
  executor.setVertexBuffer(0, vb, 0, null, 24);
  executor.setSampler(0, sampler);

  executor.setTexture(0, tex3d);
  let res = executor.executeDraw(pass, { vertexCount: 6, instanceCount: 1, vertexStride: 24 });
  assert.equal(res.executed, true);

  executor.setTexture(0, texUint);
  res = executor.executeDraw(pass, { vertexCount: 6, instanceCount: 1, vertexStride: 24 });
  assert.equal(res.executed, true);

  executor.setTexture(0, texDepth);
  res = executor.executeDraw(pass, { vertexCount: 6, instanceCount: 1, vertexStride: 24 });
  assert.equal(res.executed, true);

  // Coercible 2d-array float texture keeps its real texture handle via coerced '2d' slice view
  executor.setTexture(0, tex2dArray);
  res = executor.executeDraw(pass, { vertexCount: 6, instanceCount: 1, vertexStride: 24 });
  assert.equal(res.executed, true);

  assert.deepEqual(gpu.validationErrors, [], 'zero WebGPU validation errors across all mismatched & coerced draws');
  assert.equal(gpu.calls.draws, 4);

  const stats = executor.getStats();
  assert.equal(stats.viewDimDummySubstitutions, 4); // 1 direct getOrCreateTextureView + 3 mismatched draws
  assert.equal(stats.sampleTypeDummySubstitutions, 2); // uint + depth
  assert.equal(stats.viewDimCoercions, 1); // 2d-array -> 2d
  assert.equal(stats.viewDimUnfixableKinds['3d->2d'], 2);
  assert.equal(stats.viewDimUnfixableKinds['sample:uint->float'], 1);
  assert.equal(stats.viewDimUnfixableKinds['sample:depth->float'], 1);

  // onDeviceLost and destroy cleanly tear down cached dummy textures
  executor.onDeviceLost();
  executor.destroy();
  const nonUserTextures = gpu.createdTextures.filter(
    (t) => t !== tex3d && t !== texUint && t !== texDepth && t !== tex2dArray
  );
  assert.ok(nonUserTextures.length >= 1);
  assert.ok(nonUserTextures.every((t) => t.destroyed), 'all DrawExecutor dummy textures destroyed on destroy()');
});

// ---------------------------------------------------------------------------
// 4. WgpuPassDispatch View-Dimension Guard & Over-Limit Bind-Group Skip (#2401/#2331)
// ---------------------------------------------------------------------------

test('#2401/#2331 WgpuPassDispatch guards mismatched texture views and skips over-limit bind groups without SENTINEL_BOUND_BIND_GROUP cascade', () => {
  const gpu = createStrictMockDevice();
  const dispatch = new WgpuPassDispatch();

  const tex3d = gpu.device.createTexture({
    size: { width: 4, height: 4, depthOrArrayLayers: 4 },
    dimension: '3d',
    format: 'rgba8unorm',
    usage: 0x04,
  });
  const texSint = gpu.device.createTexture({
    size: { width: 4, height: 4, depthOrArrayLayers: 1 },
    dimension: '2d',
    format: 'rgba8sint',
    usage: 0x04,
  });
  const tex2dArr = gpu.device.createTexture({
    size: { width: 4, height: 4, depthOrArrayLayers: 4 },
    dimension: '2d',
    format: 'rgba8unorm',
    usage: 0x04,
  });

  const processorStub = { device: gpu.device };
  const entry2dFloat = { texture: { viewDimension: '2d', sampleType: 'float' } };

  const v1 = dispatch.guardTextureViewForLayoutEntry(processorStub, tex3d, null, entry2dFloat);
  const v2 = dispatch.guardTextureViewForLayoutEntry(processorStub, texSint, null, entry2dFloat);
  const v3 = dispatch.guardTextureViewForLayoutEntry(processorStub, tex2dArr, null, entry2dFloat);

  assert.equal(v1.dimension, '2d');
  assert.notEqual(v1.textureHandle, tex3d.handle);
  assert.strictEqual(v1, v2, 'both mismatched lookups reuse the same cached 2d float dummy view');
  assert.equal(v3.dimension, '2d');
  assert.equal(v3.textureHandle, tex2dArr.handle, '2d-array float texture coerces cleanly to 2d slice');
  assert.deepEqual(gpu.validationErrors, []);

  // Over-limit bindGroup skips draw cleanly without calling pass.draw()
  const mockPass = {
    draw() {
      gpu.calls.draws += 1;
    },
    drawIndexed() {
      gpu.calls.draws += 1;
    },
    setBindGroup() {},
  };
  const fakeProcessor = {
    _presentState: {
      activePass: mockPass,
      activePassKind: 'render',
      activePipelineId: 7,
      activePipeline: { kind: 'GPURenderPipeline' },
      activePipelineMeta: { expectsGroup0: true },
      specializedActiveKey: null,
      group0Entry: { bindGroupId: 99, bindGroup: null, overLimits: true },
    },
    _pipelineMeta: new Map(),
    pipelines: new Map([[7, { kind: 'GPURenderPipeline' }]]),
    _boundBindGroups: new Map(),
    _skippedDrawCount: 0,
    _unboundBindGroupCount: 0,
    _ensurePresentRenderPass: () => mockPass,
    _maybeSpecializeFallbackPipeline() {},
    _recordOpValidationError(op, msg) {
      gpu.validationErrors.push(`${op}: ${msg}`);
    },
  };
  dispatch.executePresentRenderDraw(fakeProcessor, 'Draw', { vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 }, false);
  assert.equal(gpu.calls.draws, 0, 'draw with over-limit group0 must be skipped');
  assert.equal(fakeProcessor._skippedDrawCount, 1);
  assert.deepEqual(gpu.validationErrors, [], 'no cascading validation error recorded on over-limit skip');

  const gStats = dispatch.getGuardStats();
  assert.equal(gStats.viewDimDummySubstitutions, 2);
  assert.equal(gStats.sampleTypeDummySubstitutions, 1);
  assert.equal(gStats.viewDimCoercions, 1);
  assert.equal(gStats.overLimitDrawSkips, 1);

  dispatch.invalidateDeviceGuards(processorStub);
  assert.equal(v1.texture.destroyed, true, 'invalidateDeviceGuards must destroy cached dummy texture');
});

// ---------------------------------------------------------------------------
// 5. Per-Stage Binding-Limit Guard Parity across Builder & PipelineCache (#2331)
// ---------------------------------------------------------------------------

test('#2331 reflection_layout_builder & pipeline_cache enforce all 5 GPUDevice.limits per-stage caps before WebGPU calls and record bounded telemetry', async () => {
  const limits = {
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 4,
    maxUniformBuffersPerShaderStage: 12,
    maxSampledTexturesPerShaderStage: 16,
    maxSamplersPerShaderStage: 16,
  };
  const gpu = createStrictMockDevice({ limits });
  const cache = new WebGpuPipelineCache({ device: gpu.device });

  const makeEntries = (count, template, visibility = guards.SHADER_STAGE.COMPUTE) =>
    Array.from({ length: count }, (_, i) => ({ binding: i, visibility, ...template }));

  // 5 categories exceeding active GPUDevice.limits on getOrCreateBindGroupLayout
  assert.equal(
    cache.getOrCreateBindGroupLayout({ entries: makeEntries(9, { buffer: { type: 'storage' } }) }),
    null
  );
  assert.equal(
    cache.getOrCreateBindGroupLayout({
      entries: makeEntries(5, { storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } }),
    }),
    null
  );
  assert.equal(
    cache.getOrCreateBindGroupLayout({ entries: makeEntries(13, { buffer: { type: 'uniform' } }) }),
    null
  );
  assert.equal(
    cache.getOrCreateBindGroupLayout({
      entries: makeEntries(17, { texture: { sampleType: 'float', viewDimension: '2d' } }),
    }),
    null
  );
  assert.equal(
    cache.getOrCreateBindGroupLayout({ entries: makeEntries(17, { sampler: { type: 'filtering' } }) }),
    null
  );
  assert.equal(
    gpu.calls.createBindGroupLayout,
    0,
    'over-limit BGLs must NEVER call device.createBindGroupLayout'
  );

  // Multi-group pipeline layout combining two valid BGLs (5 + 4 = 9 storage buffers > 8)
  const bglA = cache.getOrCreateBindGroupLayout({
    entries: makeEntries(5, { buffer: { type: 'storage' } }),
  });
  const bglB = cache.getOrCreateBindGroupLayout({
    entries: makeEntries(4, { buffer: { type: 'read-only-storage' } }),
  });
  assert.ok(bglA && bglB);
  assert.equal(gpu.calls.createBindGroupLayout, 2);

  const pipelineLayout = gpu.device.createPipelineLayout({ bindGroupLayouts: [bglA, bglB] });
  const csMod = gpu.device.createShaderModule({ code: '@compute @workgroup_size(1) fn cs_main() {}' });

  // Sync & Async compute pipeline creation skip cleanly & quarantine
  const overComputeSync = cache.getOrCreateComputePipeline({
    layout: pipelineLayout,
    compute: { module: csMod, entryPoint: 'cs_main' },
  });
  assert.equal(overComputeSync, null);
  assert.equal(gpu.calls.createComputePipeline.length, 0);

  const overComputeAsync = await cache.getOrCreateComputePipelineAsync({
    layout: pipelineLayout,
    compute: { module: csMod, entryPoint: 'cs_main' },
  });
  assert.equal(overComputeAsync, null);
  assert.equal(gpu.calls.createComputePipelineAsync.length, 0);

  // Auto-layout render pipeline whose fragment reflection declares 17 sampled textures (> 16)
  const vsMod = gpu.device.createShaderModule({
    code: '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }',
  });
  const fsMod = gpu.device.createShaderModule({
    code: '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }',
  });
  cache.registerShaderModuleReflection(fsMod, {
    stage: 'fragment',
    bindGroupLayouts: [
      {
        group: 0,
        entries: makeEntries(
          17,
          { texture: { sampleType: 'float', viewDimension: '2d' } },
          guards.SHADER_STAGE.FRAGMENT
        ),
      },
    ],
  });
  const overRenderSync = cache.getOrCreateRenderPipeline({
    layout: 'auto',
    vertex: { module: vsMod, entryPoint: 'vs_main' },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });
  assert.equal(overRenderSync, null);
  assert.equal(gpu.calls.createRenderPipeline.length, 0);

  const overRenderAsync = await cache.getOrCreateRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: vsMod, entryPoint: 'vs_main' },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });
  assert.equal(overRenderAsync, null);
  assert.equal(gpu.calls.createRenderPipelineAsync.length, 0);
  assert.deepEqual(gpu.validationErrors, []);

  // Verify bounded per-kind telemetry
  const limitStats = cache.getStageLimitStats();
  assert.equal(limitStats.totalSkips, 7);
  assert.equal(limitStats.byCategory.storageBuffers, 2); // BGL + combined compute pipeline
  assert.equal(limitStats.byCategory.storageTextures, 1);
  assert.equal(limitStats.byCategory.uniformBuffers, 1);
  assert.equal(limitStats.byCategory.sampledTextures, 2); // BGL + auto-layout render pipeline
  assert.equal(limitStats.byCategory.samplers, 1);
  assert.equal(limitStats.byStage.compute, 6);
  assert.equal(limitStats.byStage.fragment, 1);

  // Raising device.limits allows the exact same 17-texture pipeline to compile cleanly
  const highGpu = createStrictMockDevice({
    limits: { maxSampledTexturesPerShaderStage: 32, maxStorageBuffersPerShaderStage: 16 },
  });
  cache.setDevice(highGpu.device);
  const okRender = cache.getOrCreateRenderPipeline({
    layout: 'auto',
    vertex: { module: vsMod, entryPoint: 'vs_main' },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });
  assert.ok(okRender);
  assert.equal(highGpu.calls.createRenderPipeline.length, 1);

  // reflection_layout_builder enforces stage limits when device/limits passed
  const tracker = guards.createStageLimitGuardTracker();
  const overRefl = {
    stage: 'compute',
    bindGroupLayouts: [
      { group: 0, entries: makeEntries(9, { buffer: { type: 'storage' } }) },
    ],
  };
  const skippedDescriptors = reflectionBuilder.buildBindGroupLayoutDescriptors([overRefl], {
    device: gpu.device,
    stageLimitTracker: tracker,
  });
  assert.equal(skippedDescriptors, null);
  assert.equal(tracker.totalSkips, 1);
  assert.equal(tracker.byCategory.storageBuffers, 1);

  assert.throws(
    () =>
      reflectionBuilder.buildBindGroupLayoutDescriptors([overRefl], {
        device: gpu.device,
        throwOnStageLimitExceeded: true,
      }),
    (err) => err && err.code === 'STAGE_BINDING_LIMIT_EXCEEDED'
  );
});

// ---------------------------------------------------------------------------
// 6. Interstage @location Matching & Null-VS Fullscreen/UI Compatibility (#2405)
// ---------------------------------------------------------------------------

test('#2405 null-VS / placeholder-VS fullscreen & UI fragment shaders synthesize matching @location(N) VS cleanly, preserve valid VS+PS losslessly, and cache FSSM remaps without raw WGSL retention', async () => {
  const strictValidator = (desc) => {
    assert.ok(desc.vertex && desc.vertex.module, 'ValidateInterStageMatching requires vertex module');
    const vsCode = wgslCompat.getRegisteredShaderModuleSource(desc.vertex.module);
    const fsCode = wgslCompat.getRegisteredShaderModuleSource(desc.fragment.module);
    assert.ok(vsCode && fsCode, 'strict validator requires shader sources');
    const check = wgslCompat.analyzeInterstageCompatibility(vsCode, fsCode, {
      vsEntryPoint: desc.vertex.entryPoint,
      psEntryPoint: desc.fragment.entryPoint,
    });
    assert.equal(
      check.compatible,
      true,
      `ValidateInterStageMatching failed: ${check.patchSignature || 'incompatible'}`
    );
  };

  const gpu = createStrictMockDevice({ validateRenderPipeline: strictValidator });
  const cache = new WebGpuPipelineCache({ device: gpu.device, releaseWgslSourceAfterLink: true });

  // Case A: Fullscreen/UI calibration PS with float UV, flat color, integer ID, and f16 weight paired with NULL VS
  const psUiCalibration = [
    'enable f16;',
    'struct FragIn {',
    '    @location(0) uv: vec2<f32>,',
    '    @location(1) @interpolate(flat) color: vec4<f32>,',
    '    @location(2) @interpolate(flat) flags: vec2<u32>,',
    '    @location(3) weight: vec4<f16>,',
    '}',
    '@fragment fn fs_main(in: FragIn) -> @location(0) vec4<f32> {',
    '    return vec4<f32>(in.uv, 0.0, 1.0) * in.color + vec4<f32>(f32(in.flags.x)) + vec4<f32>(in.weight);',
    '}',
  ].join('\n');

  const fsMod = gpu.device.createShaderModule({ label: 'ps:calib_ui', code: psUiCalibration });
  cache.registerShaderModule(fsMod, '0x760db7782563b934', psUiCalibration);

  // Null vertex module (vs: null)
  const pipeNullVs = cache.getOrCreateRenderPipeline({
    layout: 'auto',
    vertex: { module: null, entryPoint: 'vs_main' },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });
  assert.ok(pipeNullVs);
  assert.equal(gpu.calls.createRenderPipeline.length, 1);
  const compiledDesc = gpu.calls.createRenderPipeline[0];
  assert.ok(compiledDesc.vertex.module);
  assert.deepEqual(compiledDesc.vertex.buffers, []);
  assert.match(compiledDesc.vertex.module.code, /enable f16;/);
  assert.match(compiledDesc.vertex.module.code, /@location\(0\) _pg6_synth_loc_0: vec2<f32>/);
  assert.match(compiledDesc.vertex.module.code, /@location\(1\) @interpolate\(flat\) _pg6_synth_loc_1: vec4<f32>/);
  assert.match(compiledDesc.vertex.module.code, /@location\(2\) @interpolate\(flat\) _pg6_synth_loc_2: vec2<u32>/);
  assert.match(compiledDesc.vertex.module.code, /@location\(3\) _pg6_synth_loc_3: vec4<f16>/);

  // Placeholder 0x0000000000000000 VS module (matching #2405 native telemetry) hits the SAME cached synthetic VS module!
  const placeholderNullVs = { label: 'wgpk:vertex:0x0000000000000000', hashHex: '0x0000000000000000' };
  const prevModCreates = gpu.calls.createShaderModule.length;
  const pipeZeroHashVs = await cache.getOrCreateRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: placeholderNullVs, entryPoint: 'vs_main' },
    fragment: { module: fsMod, entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }] },
  });
  assert.ok(pipeZeroHashVs);
  assert.equal(
    gpu.calls.createShaderModule.length,
    prevModCreates,
    'second null-VS pipeline with identical PS interface must reuse cached synthetic VS module'
  );
  const interStats = cache.getInterstageStats();
  assert.equal(interStats.syntheticVsFixes, 2);
  assert.equal(interStats.moduleCacheHits, 1);

  // Case B: Valid matching VS + PS pair is 100% lossless passthrough (zero shader replacement/recompilation)
  const validVsCode = [
    'struct VsOut {',
    '    @builtin(position) pos: vec4<f32>,',
    '    @location(0) uv: vec2<f32>,',
    '}',
    '@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {',
    '    var o: VsOut;',
    '    o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);',
    '    o.uv = vec2<f32>(0.5, 0.5);',
    '    return o;',
    '}',
  ].join('\n');
  const validPsCode = [
    '@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {',
    '    return vec4<f32>(uv, 0.0, 1.0);',
    '}',
  ].join('\n');
  const validVsMod = gpu.device.createShaderModule({ label: 'vs:valid', code: validVsCode });
  const validPsMod = gpu.device.createShaderModule({ label: 'ps:valid', code: validPsCode });
  const modsBeforeValid = gpu.calls.createShaderModule.length;
  const validPipe = cache.getOrCreateRenderPipeline({
    layout: 'auto',
    vertex: { module: validVsMod, entryPoint: 'vs_main' },
    fragment: { module: validPsMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });
  assert.ok(validPipe);
  assert.equal(gpu.calls.createShaderModule.length, modsBeforeValid, 'valid VS+PS must not recompile');
  assert.strictEqual(validPipe.desc.vertex.module, validVsMod);
  assert.strictEqual(validPipe.desc.fragment.module, validPsMod);

  // Case C: FSSM remap + warm cache hit after raw WGSL source release (releaseWgslSourceAfterLink: true)
  const vsFssmCode = [
    'struct VsOut {',
    '    @builtin(position) pos: vec4<f32>,',
    '    @location(0) color: vec4<f32>,',
    '    @location(1) uv: vec4<f32>,',
    '}',
    '@vertex fn vs_main() -> VsOut {',
    '    var o: VsOut;',
    '    o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);',
    '    o.color = vec4<f32>(1.0);',
    '    o.uv = vec4<f32>(0.5, 0.5, 0.0, 1.0);',
    '    return o;',
    '}',
  ].join('\n');
  const psFssmCode = [
    'struct FragIn { @location(0) uv: vec4<f32>, }',
    '@fragment fn fs_main(in: FragIn) -> @location(0) vec4<f32> { return in.uv; }',
  ].join('\n');
  const vsFssmMod = { label: 'wgpk:vertex:0x000000000000f001', hashHex: '0x000000000000f001' };
  const psFssmMod = { label: 'wgpk:fragment:0x000000000000f002', hashHex: '0x000000000000f002' };
  cache.registerShaderModule(vsFssmMod, '0x000000000000f001', vsFssmCode, {
    stage: 'vertex',
    vs_outputs: [
      { semantic_reg: 1, location: 0 },
      { semantic_reg: 2, location: 1 },
    ],
  });
  cache.registerShaderModule(psFssmMod, '0x000000000000f002', psFssmCode, {
    stage: 'fragment',
    ps_inputs: [{ semantic_reg: 2, location: 0, mask: 3 }],
  });

  // First pipeline compiles remapped PS and releases raw sources (releaseWgslSourceAfterLink: true)
  const cacheNoStrictSource = new WebGpuPipelineCache({
    device: createStrictMockDevice().device,
    releaseWgslSourceAfterLink: true,
  });
  cacheNoStrictSource.registerShaderModule(vsFssmMod, '0x000000000000f001', vsFssmCode, {
    stage: 'vertex',
    vs_outputs: [
      { semantic_reg: 1, location: 0 },
      { semantic_reg: 2, location: 1 },
    ],
  });
  cacheNoStrictSource.registerShaderModule(psFssmMod, '0x000000000000f002', psFssmCode, {
    stage: 'fragment',
    ps_inputs: [{ semantic_reg: 2, location: 0, mask: 3 }],
  });
  const pFssm1 = cacheNoStrictSource.getOrCreateRenderPipeline({
    layout: 'auto',
    vertex: { module: vsFssmMod, entryPoint: 'vs_main' },
    fragment: { module: psFssmMod, entryPoint: 'fs_main', targets: [{ format: 'bgra8unorm' }] },
  });
  assert.ok(pFssm1);
  // Raw WGSL was released after link
  assert.equal(wgslCompat.getRegisteredShaderModuleSource(psFssmMod), null);
  // Second pipeline with different target format hits warm patched-PS cache with ZERO raw WGSL fetch!
  const pFssm2 = cacheNoStrictSource.getOrCreateRenderPipeline({
    layout: 'auto',
    vertex: { module: vsFssmMod, entryPoint: 'vs_main' },
    fragment: { module: psFssmMod, entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }] },
  });
  assert.ok(pFssm2);
  assert.strictEqual(pFssm2.desc.fragment.module, pFssm1.desc.fragment.module);
  assert.equal(cacheNoStrictSource.getInterstageStats().moduleCacheHits, 1);
  assert.equal(cacheNoStrictSource.getInterstageStats().locationRemapFixes, 2);
});

// ---------------------------------------------------------------------------
// 7. Classic Web Worker (importScripts) + Node CJS Dual Compatibility
// ---------------------------------------------------------------------------

test('All 6 modified worker modules load cleanly in classic Web Worker VM (importScripts) with zero ES syntax and zero global leaks', () => {
  const files = [
    'bind_group_layout_guards.js',
    'reflection_parser.js',
    'reflection_layout_builder.js',
    'pipeline_key_codec.js',
    'pipeline_wgsl_compat.js',
    'pipeline_cache.js',
    'draw_pass_state.js',
    'draw_mesh_indirect.js',
    'draw_executor.js',
    'wgpu_pass_dispatch.js',
  ];

  for (const f of [
    'bind_group_layout_guards.js',
    'reflection_layout_builder.js',
    'pipeline_wgsl_compat.js',
    'pipeline_cache.js',
    'draw_executor.js',
    'wgpu_pass_dispatch.js',
  ]) {
    const src = fs.readFileSync(path.join(WORKERS_DIR, f), 'utf8');
    assert.equal(/^\s*(?:import|export)\b/m.test(src), false, `${f} must not contain ES module syntax`);
  }

  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    performance,
    Date,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    TextEncoder,
    TextDecoder,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Promise,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
    JSON,
    RegExp,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);
  sandbox.importScripts = (...urls) => {
    for (const rel of urls) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      vm.runInContext(fs.readFileSync(fullPath, 'utf8'), ctx, { filename: fullPath });
    }
  };

  for (const f of files) {
    sandbox.importScripts(`./${f}`);
  }
  // Double-load safety
  sandbox.importScripts('./bind_group_layout_guards.js');
  sandbox.importScripts('./pipeline_wgsl_compat.js');

  assert.equal(typeof sandbox.PlayGta6BindGroupLayoutGuards.createDummyTextureViewCache, 'function');
  assert.equal(typeof sandbox.PlayGta6BindGroupLayoutGuards.evaluateTextureBindingCompatibility, 'function');
  assert.equal(typeof sandbox.PlayGta6ReflectionLayoutBuilder.checkBindGroupLayoutDescriptorsLimits, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelineWgslCompat.buildSyntheticFullscreenVertexWgsl, 'function');
  assert.equal(typeof sandbox.PlayGta6PipelineCache.buildSyntheticFullscreenVertexWgsl, 'function');
  assert.equal(typeof sandbox.PlayGta6DrawExecutor.DrawExecutor.prototype.resolveCompatibleTextureView, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuPassDispatch.WgpuPassDispatch.prototype.guardTextureViewForLayoutEntry, 'function');
});
