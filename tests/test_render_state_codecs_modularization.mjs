import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const enumTables = require('../web/workers/wgpu_enum_tables.js');
const passCodec = require('../web/workers/render_pass_packet_codec.js');
const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');
const renderState = require('../web/workers/render_state_packets.js');

function readWorkerSource(filename) {
  return readFileSync(path.join(WORKERS_DIR, filename), 'utf8');
}

function createWorkerVm({ withImportScripts = true } = {}) {
  const imported = [];
  const sandbox = {
    console,
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    BigUint64Array,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Symbol,
    Promise,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;

  if (withImportScripts) {
    ctx.importScripts = (...urls) => {
      for (const rel of urls) {
        imported.push(rel);
        const fullPath = path.resolve(WORKERS_DIR, rel);
        const src = readFileSync(fullPath, 'utf8');
        vm.runInContext(src, ctx, { filename: fullPath });
      }
    };
  }

  return { ctx, imported };
}

function createMockDevice({ features = [], limits = {} } = {}) {
  let nextHandle = 1;
  const calls = {
    createBuffer: [],
    createTexture: [],
    createSampler: [],
    createShaderModule: [],
    createBindGroupLayout: [],
    createPipelineLayout: [],
    createBindGroup: [],
    createRenderPipeline: [],
    createComputePipeline: [],
  };
  const device = {
    features: new Set(features),
    limits: {
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      maxBindGroups: 4,
      ...limits,
    },
    createBuffer(desc) {
      const obj = {
        kind: 'GPUBuffer',
        handle: nextHandle++,
        size: desc.size,
        usage: desc.usage,
        desc,
        destroyed: false,
      };
      calls.createBuffer.push({ desc, result: obj });
      return obj;
    },
    createTexture(desc) {
      const obj = {
        kind: 'GPUTexture',
        handle: nextHandle++,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        width: desc.size.width,
        height: desc.size.height,
        depthOrArrayLayers: desc.size.depthOrArrayLayers || 1,
        sampleCount: desc.sampleCount || 1,
        desc,
        destroyed: false,
        createView(viewDesc) {
          return {
            kind: 'GPUTextureView',
            handle: nextHandle++,
            textureHandle: obj.handle,
            viewDesc: viewDesc || {},
            destroyed: false,
          };
        },
      };
      calls.createTexture.push({ desc, result: obj });
      return obj;
    },
    createSampler(desc) {
      const obj = { kind: 'GPUSampler', handle: nextHandle++, desc, destroyed: false };
      calls.createSampler.push({ desc, result: obj });
      return obj;
    },
    createShaderModule(desc) {
      const obj = { kind: 'GPUShaderModule', handle: nextHandle++, code: desc.code };
      calls.createShaderModule.push({ desc, result: obj });
      return obj;
    },
    createBindGroupLayout(desc) {
      const obj = { kind: 'GPUBindGroupLayout', handle: nextHandle++, desc };
      calls.createBindGroupLayout.push({ desc, result: obj });
      return obj;
    },
    createPipelineLayout(desc) {
      const obj = { kind: 'GPUPipelineLayout', handle: nextHandle++, desc };
      calls.createPipelineLayout.push({ desc, result: obj });
      return obj;
    },
    createBindGroup(desc) {
      const obj = { kind: 'GPUBindGroup', handle: nextHandle++, desc, destroyed: false };
      calls.createBindGroup.push({ desc, result: obj });
      return obj;
    },
    createRenderPipeline(desc) {
      const autoBgl = { kind: 'GPUBindGroupLayout', auto: true, handle: nextHandle++ };
      const obj = {
        kind: 'GPURenderPipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: () => autoBgl,
      };
      calls.createRenderPipeline.push({ desc, result: obj });
      return obj;
    },
    createComputePipeline(desc) {
      const autoBgl = { kind: 'GPUBindGroupLayout', auto: true, handle: nextHandle++ };
      const obj = {
        kind: 'GPUComputePipeline',
        handle: nextHandle++,
        desc,
        getBindGroupLayout: () => autoBgl,
      };
      calls.createComputePipeline.push({ desc, result: obj });
      return obj;
    },
  };
  return { device, calls };
}

function createMockProcessor(device) {
  return {
    device,
    _deviceGeneration: 1,
    buffers: new Map(),
    textures: new Map(),
    samplers: new Map(),
    shaderModules: new Map(),
    pipelines: new Map(),
    computePipelines: new Map(),
    bindGroups: new Map(),
    _pipelineMeta: new Map(),
    _bufferMeta: new Map(),
    _passCommands: [],
  };
}

// ---------------------------------------------------------------------------
// 1. Standalone Node CommonJS & classic Web Worker VM loading / double reload
// ---------------------------------------------------------------------------

test('#2370 pipeline_packet_codec.js: zero ES syntax, frozen exports, double importScripts, preloaded VM, missing-dep errors', () => {
  const src = readWorkerSource('pipeline_packet_codec.js');
  const enumSrc = readWorkerSource('wgpu_enum_tables.js');
  const passSrc = readWorkerSource('render_pass_packet_codec.js');

  assert.equal(/^\s*(?:import|export)\b/m.test(src), false, 'must have zero ES import/export syntax');
  assert.equal(globalThis.PlayGta6PipelinePacketCodec, pipelineCodec);
  assert.equal(Object.isFrozen(pipelineCodec), true, 'exported pipeline codec API must be frozen');

  // Case A: classic Worker with importScripts auto-loads dependencies and handles double importScripts
  const { ctx: autoCtx, imported } = createWorkerVm({ withImportScripts: true });
  assert.doesNotThrow(() => {
    autoCtx.importScripts('./pipeline_packet_codec.js');
    autoCtx.importScripts('./pipeline_packet_codec.js');
  });
  assert.ok(imported.includes('./wgpu_enum_tables.js'));
  assert.ok(imported.includes('./render_pass_packet_codec.js'));
  assert.ok(autoCtx.PlayGta6PipelinePacketCodec);
  assert.equal(typeof autoCtx.PlayGta6PipelinePacketCodec.buildRenderPipelineDescriptor, 'function');
  assert.equal(typeof autoCtx.PlayGta6PipelinePacketCodec.parseWgslGroup0Bindings, 'function');
  assert.equal(typeof autoCtx.PlayGta6PipelinePacketCodec.resolveShaderEntryPoint, 'function');

  // Verify zero leaked top-level lexical declarations.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const stripWgslComments = null;
      const parseWgslGroup0Bindings = null;
      const buildRenderPipelineDescriptor = null;
      const exportedApi = {};
      `,
      autoCtx
    );
  });

  // Case B: preloaded globals without importScripts
  const { ctx: preloadedCtx } = createWorkerVm({ withImportScripts: false });
  vm.runInContext(enumSrc, preloadedCtx, { filename: 'wgpu_enum_tables.js' });
  vm.runInContext(passSrc, preloadedCtx, { filename: 'render_pass_packet_codec.js' });
  assert.doesNotThrow(() => {
    vm.runInContext(src, preloadedCtx, { filename: 'pipeline_packet_codec.js' });
  });
  assert.equal(
    typeof preloadedCtx.PlayGta6PipelinePacketCodec.decodeCreateRenderPipeline2Header,
    'function'
  );

  // Case C: bare VM missing wgpu_enum_tables.js throws clear diagnostic
  const { ctx: bareCtx1 } = createWorkerVm({ withImportScripts: false });
  assert.throws(
    () => vm.runInContext(src, bareCtx1, { filename: 'pipeline_packet_codec.js' }),
    /wgpu_enum_tables\.js/
  );

  // Case D: bare VM with enum tables but missing render_pass_packet_codec.js throws clear diagnostic
  const { ctx: bareCtx2 } = createWorkerVm({ withImportScripts: false });
  vm.runInContext(enumSrc, bareCtx2, { filename: 'wgpu_enum_tables.js' });
  assert.throws(
    () => vm.runInContext(src, bareCtx2, { filename: 'pipeline_packet_codec.js' }),
    /render_pass_packet_codec\.js/
  );
});

test('#2370 bind_group_packet_codec.js: zero ES syntax, frozen exports, double importScripts, preloaded VM, missing-dep errors', () => {
  const src = readWorkerSource('bind_group_packet_codec.js');
  const enumSrc = readWorkerSource('wgpu_enum_tables.js');
  const passSrc = readWorkerSource('render_pass_packet_codec.js');

  assert.equal(/^\s*(?:import|export)\b/m.test(src), false, 'must have zero ES import/export syntax');
  assert.equal(globalThis.PlayGta6BindGroupPacketCodec, bindGroupCodec);
  assert.equal(Object.isFrozen(bindGroupCodec), true, 'exported bind-group codec API must be frozen');

  // Case A: classic Worker with importScripts auto-loads dependencies and handles double importScripts
  const { ctx: autoCtx, imported } = createWorkerVm({ withImportScripts: true });
  assert.doesNotThrow(() => {
    autoCtx.importScripts('./bind_group_packet_codec.js');
    autoCtx.importScripts('./bind_group_packet_codec.js');
  });
  assert.ok(imported.includes('./wgpu_enum_tables.js'));
  assert.ok(imported.includes('./render_pass_packet_codec.js'));
  assert.ok(autoCtx.PlayGta6BindGroupPacketCodec);
  assert.equal(typeof autoCtx.PlayGta6BindGroupPacketCodec.createBindGroupLayout, 'function');
  assert.equal(typeof autoCtx.PlayGta6BindGroupPacketCodec.createPipelineLayout, 'function');
  assert.equal(typeof autoCtx.PlayGta6BindGroupPacketCodec.createBindGroup, 'function');
  assert.equal(typeof autoCtx.PlayGta6BindGroupPacketCodec.setBindGroup, 'function');
  assert.equal(typeof autoCtx.PlayGta6BindGroupPacketCodec.createSampler, 'function');

  // Verify zero leaked top-level lexical declarations.
  assert.doesNotThrow(() => {
    vm.runInContext(
      `
      const createBindGroup = null;
      const createBindGroupLayout = null;
      const gpuObjectId = null;
      const exportedApi = {};
      `,
      autoCtx
    );
  });

  // Case B: preloaded globals without importScripts
  const { ctx: preloadedCtx } = createWorkerVm({ withImportScripts: false });
  vm.runInContext(enumSrc, preloadedCtx, { filename: 'wgpu_enum_tables.js' });
  vm.runInContext(passSrc, preloadedCtx, { filename: 'render_pass_packet_codec.js' });
  assert.doesNotThrow(() => {
    vm.runInContext(src, preloadedCtx, { filename: 'bind_group_packet_codec.js' });
  });
  assert.equal(
    typeof preloadedCtx.PlayGta6BindGroupPacketCodec.decodeCreateBindGroup2Header,
    'function'
  );

  // Case C: bare VM missing wgpu_enum_tables.js throws clear diagnostic
  const { ctx: bareCtx1 } = createWorkerVm({ withImportScripts: false });
  assert.throws(
    () => vm.runInContext(src, bareCtx1, { filename: 'bind_group_packet_codec.js' }),
    /wgpu_enum_tables\.js/
  );

  // Case D: bare VM missing render_pass_packet_codec.js throws clear diagnostic
  const { ctx: bareCtx2 } = createWorkerVm({ withImportScripts: false });
  vm.runInContext(enumSrc, bareCtx2, { filename: 'wgpu_enum_tables.js' });
  assert.throws(
    () => vm.runInContext(src, bareCtx2, { filename: 'bind_group_packet_codec.js' }),
    /render_pass_packet_codec\.js/
  );
});

test('#2370 render_state_packets.js: classic Worker auto-imports all 4 siblings (double reload safe) and supports bare VM lazy binding', () => {
  const rsSrc = readWorkerSource('render_state_packets.js');
  const enumSrc = readWorkerSource('wgpu_enum_tables.js');
  const passSrc = readWorkerSource('render_pass_packet_codec.js');
  const pipeSrc = readWorkerSource('pipeline_packet_codec.js');
  const bgSrc = readWorkerSource('bind_group_packet_codec.js');

  const { ctx: workerCtx, imported } = createWorkerVm({ withImportScripts: true });
  assert.doesNotThrow(() => {
    workerCtx.importScripts('./render_state_packets.js');
    workerCtx.importScripts('./render_state_packets.js');
  });

  assert.ok(imported.includes('./wgpu_enum_tables.js'));
  assert.ok(imported.includes('./render_pass_packet_codec.js'));
  assert.ok(imported.includes('./pipeline_packet_codec.js'));
  assert.ok(imported.includes('./bind_group_packet_codec.js'));

  assert.equal(
    workerCtx.PlayGta6RenderState.resolveShaderEntryPoint,
    workerCtx.PlayGta6PipelinePacketCodec.resolveShaderEntryPoint
  );
  assert.equal(
    workerCtx.PlayGta6RenderState.findWgslStageEntryPoints,
    workerCtx.PlayGta6PipelinePacketCodec.findWgslStageEntryPoints
  );
  assert.equal(
    workerCtx.PlayGta6RenderState.parseWgslFragmentOutputLocations,
    workerCtx.PlayGta6PipelinePacketCodec.parseWgslFragmentOutputLocations
  );
  assert.equal(
    workerCtx.PlayGta6RenderState.parseWgslGroup0Bindings,
    workerCtx.PlayGta6PipelinePacketCodec.parseWgslGroup0Bindings
  );
  assert.equal(
    workerCtx.PlayGta6RenderState.isExplicitLayoutCompatibleWithWgsl,
    workerCtx.PlayGta6PipelinePacketCodec.isExplicitLayoutCompatibleWithWgsl
  );

  // Bare VM sandbox: loads cleanly without siblings, throws clear error before siblings load,
  // and resolves lazily once sibling globals appear.
  const { ctx: bareCtx } = createWorkerVm({ withImportScripts: false });
  assert.doesNotThrow(() => {
    vm.runInContext(rsSrc, bareCtx, { filename: 'render_state_packets.js' });
  });
  assert.throws(
    () => bareCtx.PlayGta6RenderState.parseWgslGroup0Bindings(''),
    /PlayGta6PipelinePacketCodec\.parseWgslGroup0Bindings is unavailable/
  );

  vm.runInContext(enumSrc, bareCtx, { filename: 'wgpu_enum_tables.js' });
  vm.runInContext(passSrc, bareCtx, { filename: 'render_pass_packet_codec.js' });
  vm.runInContext(pipeSrc, bareCtx, { filename: 'pipeline_packet_codec.js' });
  vm.runInContext(bgSrc, bareCtx, { filename: 'bind_group_packet_codec.js' });
  assert.deepEqual(Array.from(bareCtx.PlayGta6RenderState.parseWgslGroup0Bindings('')), []);
});

// ---------------------------------------------------------------------------
// 2. Exact === export identity across all extracted modules
// ---------------------------------------------------------------------------

test('#2370 render_state_packets.js preserves exact === reference identity for every extracted pipeline and bind-group export', () => {
  const pipelineExports = [
    'resolveShaderEntryPoint',
    'findWgslStageEntryPoints',
    'parseWgslFragmentOutputLocations',
    'parseWgslGroup0Bindings',
    'isExplicitLayoutCompatibleWithWgsl',
    'decodeRenderPipelineKey',
    'validateVertexBufferLayouts',
    'sanitizeColorTargetBlendState',
    'DEFAULT_ENTRY_POINTS',
  ];

  for (const key of pipelineExports) {
    assert.ok(key in renderState, `render_state_packets.js must export ${key}`);
    assert.equal(
      renderState[key],
      pipelineCodec[key],
      `render_state_packets.${key} must === pipeline_packet_codec.${key}`
    );
  }

  const bindGroupExports = [
    'decodeBindGroupLayoutEntry',
    'decodeSetBindGroup2Packet',
    'decodeSampler2Packet',
    'decodeTextureViewDesc',
    'sanitizeSamplerDescriptor',
    'BINDING_ARRAYS_LAYOUT_FLAG',
    'BINDING_ARRAYS_BG_FLAG',
    'RT_ARENA_GROUP_INDEX',
    'RT_ARENA_BINDING_MIN',
    'RT_ARENA_BINDING_MAX',
  ];

  for (const key of bindGroupExports) {
    assert.ok(key in renderState, `render_state_packets.js must export ${key}`);
    assert.equal(
      renderState[key],
      bindGroupCodec[key],
      `render_state_packets.${key} must === bind_group_packet_codec.${key}`
    );
  }

  // Pass codec identity must still hold too.
  assert.equal(renderState.decodeRenderPipelineKey, passCodec.decodeRenderPipelineKey);
  assert.equal(renderState.decodeSampler2Packet, passCodec.decodeSampler2Packet);
  assert.equal(renderState.V2_OPCODES, enumTables.V2_OPCODES);
  assert.equal(typeof renderState.RenderStatePackets, 'function');
  assert.equal(typeof renderState.installRenderStatePackets, 'function');
});

// ---------------------------------------------------------------------------
// 3. Pipeline packet codec parity: headers, WGSL analyzers, descriptor sanitization
// ---------------------------------------------------------------------------

test('#2370 pipeline_packet_codec.js: header decoders, zero-alloc scratch parity, and truncated rejection', () => {
  const rpBuf = new ArrayBuffer(408);
  const rpView = new DataView(rpBuf);
  const off = 8;
  rpView.setUint32(off + 0, 42, true); // id
  rpView.setUint32(off + 4, 10, true); // vsId
  rpView.setUint32(off + 8, 20, true); // fsId
  rpView.setUint32(off + 12, 30, true); // layoutId

  const freshRp = pipelineCodec.decodeCreateRenderPipeline2Header(rpView, off);
  const scratchRp = { id: 0, vsId: 0, fsId: 0, layoutId: 0, keyOffset: 0 };
  const reusedRp = pipelineCodec.decodeCreateRenderPipeline2Header(rpView, off, scratchRp);
  assert.equal(reusedRp, scratchRp);
  assert.deepEqual(freshRp, { id: 42, vsId: 10, fsId: 20, layoutId: 30, keyOffset: 24 });
  assert.deepEqual(reusedRp, freshRp);
  assert.equal(pipelineCodec.decodeCreateRenderPipeline2Header(null, 0), null);
  assert.equal(pipelineCodec.decodeCreateRenderPipeline2Header(rpView, -4), null);
  assert.equal(pipelineCodec.decodeCreateRenderPipeline2Header(rpView, 32), null); // truncated key

  const cpBuf = new ArrayBuffer(20);
  const cpView = new DataView(cpBuf);
  cpView.setUint32(4, 99, true);
  cpView.setUint32(8, 7, true);
  cpView.setUint32(12, 3, true);
  const freshCp = pipelineCodec.decodeCreateComputePipeline2Header(cpView, 4);
  const scratchCp = { id: 0, csId: 0, layoutId: 0 };
  const reusedCp = pipelineCodec.decodeCreateComputePipeline2Header(cpView, 4, scratchCp);
  assert.equal(reusedCp, scratchCp);
  assert.deepEqual(freshCp, { id: 99, csId: 7, layoutId: 3 });
  assert.deepEqual(reusedCp, freshCp);
  assert.equal(pipelineCodec.decodeCreateComputePipeline2Header(cpView, 12), null);
});

test('#2370 pipeline_packet_codec.js: WGSL analyzers and Dawn-strict pipeline state normalizers', () => {
  const wgsl = `
    // @fragment fn commented_out() {}
    /* nested /* comment */ @fragment fn also_commented() {} */
    @group(0) @binding(0) var<uniform> cb0: vec4<f32>;
    @binding(1) @group(0) var tex0: texture_2d<f32>;
    @group(0) @binding(2) var smp0: sampler;
    @group(0) @binding(3) var<storage, read_write> unused_buf: array<u32>;
    struct FsOut { @location(0) c0: vec4<f32>, @location(2) c2: vec4<f32>, };
    @fragment fn ps_main() -> FsOut {
      let x = cb0 + textureSample(tex0, smp0, vec2<f32>(0.0, 0.0));
      return FsOut(x, x);
    }
  `;

  assert.deepEqual(Array.from(pipelineCodec.findWgslStageEntryPoints(wgsl, 'fragment')), ['ps_main']);
  assert.deepEqual(Array.from(pipelineCodec.parseWgslFragmentOutputLocations(wgsl, 'ps_main')), [0, 2]);
  assert.deepEqual(pipelineCodec.parseWgslGroup0Bindings(wgsl), [
    { binding: 0, kind: 'uniform' },
    { binding: 1, kind: 'texture', viewDimension: '2d' },
    { binding: 2, kind: 'sampler' },
  ]);

  const resolved = pipelineCodec.resolveShaderEntryPoint({ code: wgsl }, 'fragment');
  assert.equal(resolved.entryPoint, 'ps_main');
  assert.equal(resolved.remapped, true);
  assert.equal(resolved.reason, 'source-inspect');

  const compatEntries = [
    { binding: 0, buffer: { type: 'uniform' } },
    { binding: 1, texture: { sampleType: 'float' } },
    { binding: 2, sampler: { type: 'filtering' } },
  ];
  assert.equal(
    pipelineCodec.isExplicitLayoutCompatibleWithWgsl(compatEntries, pipelineCodec.parseWgslGroup0Bindings(wgsl)),
    true
  );
  assert.equal(
    pipelineCodec.isExplicitLayoutCompatibleWithWgsl(
      compatEntries.slice(0, 2),
      pipelineCodec.parseWgslGroup0Bindings(wgsl)
    ),
    false
  );

  // Dawn-strict normalizers
  const warnings = [];
  const warnOnce = (k, m) => warnings.push([k, m]);
  const noFeatureDev = { features: new Set() };

  const prim = { topology: 'line-list', unclippedDepth: true };
  pipelineCodec.sanitizeRenderPipelinePrimitive(prim, noFeatureDev, 7, warnOnce);
  assert.equal('unclippedDepth' in prim, false);

  const ds = pipelineCodec.sanitizeRenderPipelineDepthStencil(
    {
      format: 'depth32float-stencil8',
      depthBias: 2,
      depthBiasSlopeScale: 1,
      depthBiasClamp: 0.5,
    },
    'line-list',
    noFeatureDev,
    7,
    warnOnce
  );
  assert.equal(ds.format, 'depth24plus-stencil8');
  assert.equal(ds.depthBias, 0);
  assert.equal(ds.depthBiasSlopeScale, 0);
  assert.equal(ds.depthBiasClamp, 0);

  const ms = pipelineCodec.sanitizeRenderPipelineMultisample(
    { count: 4, mask: 0xffffffff, alphaToCoverageEnabled: true },
    [{ format: 'rg8unorm' }],
    null,
    noFeatureDev
  );
  assert.equal(ms.count, 4);
  assert.equal(ms.alphaToCoverageEnabled, false, 'alpha-less target 0 must disable alphaToCoverage');
  assert.ok(warnings.length >= 3);
});

// ---------------------------------------------------------------------------
// 4. Bind-group packet codec parity: headers, BGL/PL/BG2/SetBG2/Sampler2, caches
// ---------------------------------------------------------------------------

test('#2370 bind_group_packet_codec.js: header decoders, zero-alloc scratch parity, and truncated rejection', () => {
  // CreateBindGroupLayout (manifest ref & explicit)
  const bglBuf = new ArrayBuffer(24 + 24);
  const bglView = new DataView(bglBuf);
  bglView.setUint32(0, 5, true); // id
  bglView.setUint32(4, 1, true); // count
  bglView.setUint32(8, enumTables.BINDING_ARRAYS_LAYOUT_FLAG, true); // flags
  bglView.setBigUint64(16, 0x1234n, true); // contentId

  const bglFresh = bindGroupCodec.decodeCreateBindGroupLayoutHeader(bglView, 0, 48);
  const bglScratch = { id: 0, count: 0, flags: 0, contentId: 0n, isManifestRef: false, hasBindingArrays: false };
  const bglReused = bindGroupCodec.decodeCreateBindGroupLayoutHeader(bglView, 0, 48, bglScratch);
  assert.equal(bglReused, bglScratch);
  assert.deepEqual(bglFresh, {
    id: 5,
    count: 1,
    flags: enumTables.BINDING_ARRAYS_LAYOUT_FLAG,
    contentId: 0x1234n,
    isManifestRef: false,
    hasBindingArrays: true,
  });
  assert.deepEqual(bglReused, bglFresh);
  assert.equal(bindGroupCodec.decodeCreateBindGroupLayoutHeader(bglView, 0, 24), null); // truncated entry

  // CreatePipelineLayout
  const plBuf = new ArrayBuffer(32);
  const plView = new DataView(plBuf);
  plView.setUint32(0, 8, true); // id
  plView.setUint32(4, 2, true); // count
  plView.setUint32(8, 0, true); // flags
  plView.setBigUint64(16, 0xabcdn, true);
  const plFresh = bindGroupCodec.decodeCreatePipelineLayoutHeader(plView, 0, 32);
  assert.deepEqual(plFresh, { id: 8, count: 2, flags: 0, contentId: 0xabcdn, isManifestRef: false });
  assert.equal(bindGroupCodec.decodeCreatePipelineLayoutHeader(plView, 0, 28), null); // truncated group ids

  // CreateBindGroup2
  const bgBuf = new ArrayBuffer(16 + 48);
  const bgView = new DataView(bgBuf);
  bgView.setUint32(0, 11, true); // id
  bgView.setUint32(4, 5, true); // layoutId
  bgView.setUint32(8, 1, true); // count
  bgView.setUint32(12, enumTables.BINDING_ARRAYS_BG_FLAG, true);
  const bgFresh = bindGroupCodec.decodeCreateBindGroup2Header(bgView, 0, 64);
  assert.deepEqual(bgFresh, {
    id: 11,
    layoutId: 5,
    count: 1,
    flags: enumTables.BINDING_ARRAYS_BG_FLAG,
    isBindingArrayBg: true,
  });
  assert.equal(bindGroupCodec.decodeCreateBindGroup2Header(bgView, 0, 40), null); // truncated entry
});

test('#2370 end-to-end RenderStatePackets parity across CreateBindGroupLayout, CreatePipelineLayout, CreateSampler2, CreateBindGroup2, SetBindGroup2, and CreateComputePipeline2', () => {
  const { device, calls } = createMockDevice();
  const processor = createMockProcessor(device);
  const handler = renderState.installRenderStatePackets(processor);

  // Register a real uniform buffer + compute shader
  const buf = device.createBuffer({
    size: 512,
    usage: enumTables.GPU_BUFFER_USAGE_UNIFORM | 0x0008,
  });
  processor.buffers.set(10, buf);
  const csCode = `
    @group(0) @binding(0) var<uniform> cb: vec4<f32>;
    @compute @workgroup_size(1) fn cs_main() { let _x = cb; }
  `;
  processor.shaderModules.set(100, {
    module: device.createShaderModule({ code: csCode }),
    code: csCode,
    source: 'pack',
  });

  // 1. CreateBindGroupLayout (id=1, 1 dynamic uniform buffer at binding 0)
  const bglBuf = new ArrayBuffer(24 + 24);
  const bglView = new DataView(bglBuf);
  bglView.setUint32(0, 1, true); // id
  bglView.setUint32(4, 1, true); // count
  bglView.setUint32(8, 0, true); // flags
  bglView.setBigUint64(16, 0x99n, true); // contentId
  // Entry 0 at +24: binding=0, visibility=COMPUTE(4), type=BUFFER(0), subtype=uniform(0), dynamic=1
  bglView.setUint32(24 + 0, 0, true);
  bglView.setUint32(24 + 4, 4, true);
  bglView.setUint8(24 + 8, 0);
  bglView.setUint8(24 + 9, 0);
  bglView.setUint8(24 + 10, 0); // dimension (unused for buffer)
  bglView.setUint8(24 + 11, 1); // flags: hasDynamicOffset
  bglView.setBigUint64(24 + 16, 64n, true); // minBindingSize
  assert.equal(
    handler.handlePacket(enumTables.V2_OPCODES.CREATE_BIND_GROUP_LAYOUT, bglView, 0, bglBuf.byteLength),
    true
  );
  assert.equal(calls.createBindGroupLayout.length, 1);

  // 2. CreatePipelineLayout (id=2, 1 group = bgl 1)
  const plBuf = new ArrayBuffer(24 + 4);
  const plView = new DataView(plBuf);
  plView.setUint32(0, 2, true);
  plView.setUint32(4, 1, true);
  plView.setUint32(8, 0, true);
  plView.setBigUint64(16, 0x77n, true);
  plView.setUint32(24, 1, true);
  assert.equal(
    handler.handlePacket(enumTables.V2_OPCODES.CREATE_PIPELINE_LAYOUT, plView, 0, plBuf.byteLength),
    true
  );
  assert.equal(calls.createPipelineLayout.length, 1);

  // 3. CreateComputePipeline2 (id=3, cs=100, layout=2, 32B ABI v2 payload)
  const cpBuf = new ArrayBuffer(32);
  const cpView = new DataView(cpBuf);
  cpView.setUint32(0, 3, true);
  cpView.setUint32(4, 100, true);
  cpView.setUint32(8, 2, true);
  assert.equal(
    handler.handlePacket(enumTables.V2_OPCODES.CREATE_COMPUTE_PIPELINE2, cpView, 0, cpBuf.byteLength),
    true
  );
  assert.equal(calls.createComputePipeline.length, 1);
  assert.equal(processor.computePipelines.has(3), true);

  // 4. CreateBindGroup2 (id=4, layout=1, binding 0 -> buffer 10 offset=0 size=64)
  const bgBuf = new ArrayBuffer(16 + 48);
  const bgView = new DataView(bgBuf);
  bgView.setUint32(0, 4, true);
  bgView.setUint32(4, 1, true);
  bgView.setUint32(8, 1, true);
  bgView.setUint32(12, 0, true);
  bgView.setUint32(16 + 0, 0, true); // binding
  bgView.setUint32(16 + 4, enumTables.BIND_RESOURCE_TYPE.BUFFER, true);
  bgView.setUint32(16 + 8, 10, true); // resourceId
  bgView.setBigUint64(16 + 16, 0n, true); // offset
  bgView.setBigUint64(16 + 24, 64n, true); // size
  assert.equal(
    handler.handlePacket(enumTables.V2_OPCODES.CREATE_BIND_GROUP2, bgView, 0, bgBuf.byteLength),
    true
  );
  assert.equal(processor.bindGroups.has(4), true);

  // 5. SetBindGroup2 (group=0, bg=4, dynamicOffset=256)
  const sbgBuf = new ArrayBuffer(20);
  const sbgView = new DataView(sbgBuf);
  sbgView.setUint32(0, 0, true);
  sbgView.setUint32(4, 4, true);
  sbgView.setUint32(8, 1, true);
  sbgView.setUint32(16, 256, true);
  assert.equal(
    handler.handlePacket(enumTables.V2_OPCODES.SET_BIND_GROUP2, sbgView, 0, sbgBuf.byteLength),
    true
  );
  assert.equal(processor._passCommands.length, 1);
  assert.deepEqual(processor._passCommands[0].offsets, [256]);

  // Verify dynamic offset sanitization clamps misaligned offsets
  const sanitized = handler._sanitizeExplicitDynamicOffsets(
    4,
    handler.bindGroupDescriptors.get(4),
    [300]
  );
  assert.deepEqual(sanitized, [256]);

  // 6. CreateSampler2 (id=5, comparison sampler)
  const smpBuf = new ArrayBuffer(24);
  const smpView = new DataView(smpBuf);
  smpView.setUint32(0, 5, true); // id
  smpView.setUint8(4, 0); // clamp-to-edge
  smpView.setUint8(5, 0);
  smpView.setUint8(6, 0);
  smpView.setUint8(7, 1); // mag=linear
  smpView.setUint8(8, 1); // min=linear
  smpView.setUint8(9, 1); // mip=linear
  smpView.setUint8(10, 2); // compare=less
  smpView.setUint8(11, 1); // maxAnisotropy=1
  smpView.setFloat32(12, 0, true);
  smpView.setFloat32(16, 32, true);
  assert.equal(
    handler.handlePacket(enumTables.V2_OPCODES.CREATE_SAMPLER2, smpView, 0, smpBuf.byteLength),
    true
  );
  assert.equal(processor.samplers.has(5), true);
  assert.deepEqual(handler.samplerMeta.get(5), { comparison: true, filtering: true });
});
