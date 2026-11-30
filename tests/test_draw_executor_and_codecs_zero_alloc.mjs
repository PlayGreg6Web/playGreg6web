import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const WORKERS_DIR = path.resolve(process.cwd(), 'web', 'workers');

const drawExecutorMod = require('../web/workers/draw_executor.js');
const renderPassCodec = require('../web/workers/render_pass_packet_codec.js');
const pipelineKeyCodec = require('../web/workers/pipeline_key_codec.js');
const textureFormats = require('../web/workers/texture_formats.js');
const enumTables = require('../web/workers/wgpu_enum_tables.js');

const { DrawExecutor, FALLBACK_PROFILE } = drawExecutorMod;

function createMockGpuDevice() {
  let nextId = 1;
  const created = {
    shaderModules: 0,
    pipelines: 0,
    bindGroups: 0,
    buffers: 0,
    textures: 0,
    samplers: 0,
    views: 0,
  };
  return {
    created,
    features: new Set(['texture-compression-bc', 'depth32float-stencil8']),
    limits: { maxVertexBufferArrayStride: 2048, maxComputeWorkgroupsPerDimension: 65535 },
    queue: {
      writeBuffer() {},
      writeTexture() {},
    },
    createShaderModule(desc) {
      created.shaderModules += 1;
      return { id: nextId++, kind: 'GPUShaderModule', code: desc.code, label: desc.label };
    },
    createRenderPipeline(desc) {
      created.pipelines += 1;
      const layouts = new Map();
      return {
        id: nextId++,
        kind: 'GPURenderPipeline',
        label: desc.label || 'pipe',
        desc,
        getBindGroupLayoutCalls: 0,
        getBindGroupLayout(groupIndex) {
          this.getBindGroupLayoutCalls += 1;
          let l = layouts.get(groupIndex);
          if (!l) {
            l = { id: nextId++, kind: 'GPUBindGroupLayout', groupIndex };
            layouts.set(groupIndex, l);
          }
          return l;
        },
      };
    },
    createBindGroup(desc) {
      created.bindGroups += 1;
      return { id: nextId++, kind: 'GPUBindGroup', layout: desc.layout, entries: desc.entries };
    },
    createBuffer(desc) {
      created.buffers += 1;
      return {
        id: nextId++,
        kind: 'GPUBuffer',
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createTexture(desc) {
      created.textures += 1;
      const tex = {
        id: nextId++,
        kind: 'GPUTexture',
        format: desc.format,
        dimension: desc.dimension || '2d',
        usage: desc.usage,
        destroyed: false,
        createViewCalls: 0,
        createView(viewDesc) {
          created.views += 1;
          this.createViewCalls += 1;
          return {
            id: nextId++,
            kind: 'GPUTextureView',
            texture: this,
            viewDesc: viewDesc || null,
            destroyed: false,
          };
        },
        destroy() {
          this.destroyed = true;
        },
      };
      return tex;
    },
    createSampler(desc) {
      created.samplers += 1;
      return { id: nextId++, kind: 'GPUSampler', desc, destroyed: false };
    },
  };
}

function createMockPass(options = {}) {
  const calls = [];
  return {
    calls,
    setPipeline(p) {
      calls.push(['setPipeline', p]);
    },
    setBindGroup(slot, bg, dyn, start, len) {
      calls.push(['setBindGroup', slot, bg, dyn, start, len]);
    },
    setVertexBuffer(slot, buf, off, size) {
      calls.push(['setVertexBuffer', slot, buf, off, size]);
    },
    setIndexBuffer(buf, fmt, off, size) {
      calls.push(['setIndexBuffer', buf, fmt, off, size]);
    },
    setViewport(x, y, w, h, minD, maxD) {
      calls.push(['setViewport', x, y, w, h, minD, maxD]);
    },
    setScissorRect(x, y, w, h) {
      calls.push(['setScissorRect', x, y, w, h]);
    },
    setBlendConstant(c) {
      calls.push(['setBlendConstant', c]);
    },
    setStencilReference(ref) {
      calls.push(['setStencilReference', ref]);
    },
    draw(vc, ic, fv, fi) {
      calls.push(['draw', vc, ic, fv, fi]);
    },
    drawIndexed(ic, inst, fi, bv, finst) {
      calls.push(['drawIndexed', ic, inst, fi, bv, finst]);
    },
    dispatchWorkgroups(x, y, z) {
      calls.push(['dispatchWorkgroups', x, y, z]);
    },
    dispatchWorkgroupsIndirect(buf, off) {
      if (options.throwOnIndirectDispatch) {
        throw new Error('injected dispatchWorkgroupsIndirect failure');
      }
      calls.push(['dispatchWorkgroupsIndirect', buf, off]);
    },
  };
}

// -----------------------------------------------------------------------------
// 1. render_pass_packet_codec.js parity & zero-alloc scratch reuse
// -----------------------------------------------------------------------------

test('render_pass_packet_codec: decodeTextureViewDesc fast-zero path & dirty field cleanup', () => {
  const buf = new ArrayBuffer(16);
  const view = new DataView(buf);
  const scratch = {};

  // All-zero 16-byte default view descriptor
  assert.deepEqual(renderPassCodec.decodeTextureViewDesc(view, 0), {});
  assert.equal(renderPassCodec.decodeTextureViewDesc(view, 0, scratch), scratch);
  assert.deepEqual(scratch, {});

  // Populate non-zero fields
  view.setUint8(0, 23); // bgra8unorm
  view.setUint8(1, 2); // 2d
  view.setUint8(2, 1); // all
  view.setUint16(4, 2, true); // baseMipLevel
  view.setUint16(6, 4, true); // mipLevelCount
  view.setUint32(8, 1, true); // baseArrayLayer
  view.setUint32(12, 6, true); // arrayLayerCount

  const fresh = renderPassCodec.decodeTextureViewDesc(view, 0);
  const reused = renderPassCodec.decodeTextureViewDesc(view, 0, scratch);
  assert.equal(reused, scratch);
  assert.deepEqual(reused, fresh);
  assert.equal(reused.baseMipLevel, 2);
  assert.equal(reused.arrayLayerCount, 6);

  // Zero buffer again and verify scratch removes all stale fields cleanly
  new Uint8Array(buf).fill(0);
  const cleared = renderPassCodec.decodeTextureViewDesc(view, 0, scratch);
  assert.equal(cleared, scratch);
  assert.deepEqual(cleared, {});
  assert.equal(Object.keys(cleared).length, 0);
});

test('render_pass_packet_codec: decodeBindGroupLayoutEntry minBindingSize u32/u53/u64 parity', () => {
  const buf = new ArrayBuffer(24);
  const view = new DataView(buf);
  const scratch = renderPassCodec.createRenderStateScratch().bindGroupLayoutEntry;

  const cases = [
    0n,
    256n,
    0xffffffffn,
    0x100000000n,
    0x1fffff_ffffffffn, // max exact hi < 0x200000 (~9 PB)
    0x00200000_00000001n, // hi >= 0x200000 BigInt fallback path
  ];

  for (const val of cases) {
    view.setUint32(0, 3, true); // binding
    view.setUint32(4, 0x3, true); // VERTEX | FRAGMENT
    view.setUint8(8, enumTables.BINDING_LAYOUT_TYPE.BUFFER);
    view.setUint8(9, 1); // uniform
    view.setUint8(10, 0);
    view.setUint8(11, 1); // hasDynamicOffset
    view.setUint8(12, 0);
    view.setUint16(14, 0, true);
    view.setBigUint64(16, val, true);

    const fresh = renderPassCodec.decodeBindGroupLayoutEntry(view, 0);
    const reused = renderPassCodec.decodeBindGroupLayoutEntry(view, 0, scratch);
    assert.equal(reused, scratch);
    assert.deepEqual(reused, fresh);
    assert.equal(reused.buffer.minBindingSize, Number(val));
  }
});

test('render_pass_packet_codec: decodeRenderPipelineKey, decodeBeginRenderPass, viewport & scissor out parity', () => {
  const scratch = renderPassCodec.createRenderStateScratch();

  // Viewport + clamp
  const vpBuf = new ArrayBuffer(24);
  const vpView = new DataView(vpBuf);
  vpView.setFloat32(0, 10, true);
  vpView.setFloat32(4, 20, true);
  vpView.setFloat32(8, 2000, true);
  vpView.setFloat32(12, 1000, true);
  vpView.setFloat32(16, 0.25, true);
  vpView.setFloat32(20, 0.75, true);
  const targetSize = { width: 1280, height: 720 };
  assert.deepEqual(
    renderPassCodec.decodeViewportPacket(vpView, 0, scratch.viewport, targetSize),
    renderPassCodec.decodeViewportPacket(vpView, 0, null, targetSize)
  );

  // Scissor + clamp
  const scBuf = new ArrayBuffer(16);
  const scView = new DataView(scBuf);
  scView.setUint32(0, 100, true);
  scView.setUint32(4, 50, true);
  scView.setUint32(8, 5000, true);
  scView.setUint32(12, 5000, true);
  assert.deepEqual(
    renderPassCodec.decodeScissorPacket(scView, 0, scratch.scissor, targetSize),
    renderPassCodec.decodeScissorPacket(scView, 0, null, targetSize)
  );

  // RenderPipelineKey with depthBiasSlopeScale & depthBiasClamp float32s
  const keyBuf = new ArrayBuffer(enumTables.KEY_SIZE);
  const keyView = new DataView(keyBuf);
  keyView.setUint32(20, 1, true); // colorTargetCount = 1
  keyView.setUint8(24, 23); // bgra8unorm
  keyView.setUint8(25, 1); // blendEnable
  keyView.setUint8(26, 0x0f); // writeMask
  keyView.setUint8(28, 0); // add
  keyView.setUint8(29, 4); // src-alpha
  keyView.setUint8(30, 5); // one-minus-src-alpha
  keyView.setUint8(120, 41); // depth32float
  keyView.setUint8(121, 1); // depthWriteEnabled
  keyView.setUint8(122, 2); // less
  keyView.setInt32(140, -2, true); // depthBias
  keyView.setFloat32(144, 1.5, true); // depthBiasSlopeScale
  keyView.setFloat32(148, 0.25, true); // depthBiasClamp
  keyView.setUint32(160, 1, true); // multisample.count
  keyView.setUint32(164, 0xffffffff, true); // multisample.mask

  const freshKey = renderPassCodec.decodeRenderPipelineKey(keyView, 0);
  const reusedKey = renderPassCodec.decodeRenderPipelineKey(keyView, 0, scratch.renderPipelineKey);
  assert.equal(reusedKey, scratch.renderPipelineKey);
  assert.deepEqual(reusedKey, freshKey);
  assert.equal(reusedKey.depthStencil.depthBiasSlopeScale, 1.5);
  assert.equal(reusedKey.depthStencil.depthBiasClamp, 0.25);

  // BeginRenderPass
  const rpBuf = new ArrayBuffer(enumTables.BEGIN_RENDER_PASS_BYTES);
  const rpView = new DataView(rpBuf);
  rpView.setUint32(0, 2, true);
  rpView.setUint32(8, 101, true); // color[0] texId
  rpView.setUint8(12, 1); // loadOp
  rpView.setUint8(13, 1); // storeOp
  rpView.setFloat32(32, 0.1, true);
  rpView.setFloat32(36, 0.2, true);
  rpView.setFloat32(40, 0.3, true);
  rpView.setFloat32(44, 1.0, true);
  rpView.setUint32(48, 0, true); // color[1] null slot
  rpView.setUint32(328, 202, true); // depth texId
  rpView.setFloat32(352, 1.0, true);

  const freshRp = renderPassCodec.decodeBeginRenderPass(rpView, 0);
  const reusedRp = renderPassCodec.decodeBeginRenderPass(rpView, 0, scratch.beginRenderPass);
  assert.equal(reusedRp, scratch.beginRenderPass);
  assert.deepEqual(reusedRp, freshRp);
});

test('render_pass_packet_codec: validateVertexBufferLayouts bitmask, blend/sampler/rp sanitize out reuse', () => {
  const scratch = renderPassCodec.createRenderStateScratch();

  // validateVertexBufferLayouts valid + duplicate location + out reuse clearing stale error
  const dupLayout = [
    {
      arrayStride: 24,
      stepMode: 'vertex',
      attributes: [
        { format: 'float32x4', offset: 0, shaderLocation: 0 },
        { format: 'float32x2', offset: 16, shaderLocation: 0 },
      ],
    },
  ];
  const validLayout = [
    {
      arrayStride: 24,
      stepMode: 'vertex',
      attributes: [
        { format: 'float32x4', offset: 0, shaderLocation: 0 },
        { format: 'float32x2', offset: 16, shaderLocation: 15 },
      ],
    },
  ];
  const errFresh = renderPassCodec.validateVertexBufferLayouts(dupLayout);
  const errOut = renderPassCodec.validateVertexBufferLayouts(
    dupLayout,
    null,
    scratch.vertexLayoutValidation
  );
  assert.equal(errOut, scratch.vertexLayoutValidation);
  assert.deepEqual(errOut, errFresh);
  assert.equal(errOut.valid, false);
  assert.match(errOut.error, /duplicate shaderLocation 0/);

  const okOut = renderPassCodec.validateVertexBufferLayouts(
    validLayout,
    null,
    scratch.vertexLayoutValidation
  );
  assert.equal(okOut, scratch.vertexLayoutValidation);
  assert.deepEqual(okOut, { valid: true });
  assert.equal('error' in okOut, false);

  // sanitizeColorTargetBlendState canonical lowercase vs uppercase + out reuse
  const canonicalTarget = {
    format: 'bgra8unorm',
    blend: {
      color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
      alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
    },
  };
  const upperIntTarget = {
    format: '  RGBA32UINT ',
    blend: canonicalTarget.blend,
  };
  assert.deepEqual(
    renderPassCodec.sanitizeColorTargetBlendState(canonicalTarget, null, 1, scratch.sanitizeBlend),
    renderPassCodec.sanitizeColorTargetBlendState(canonicalTarget, null, 1)
  );
  assert.equal(scratch.sanitizeBlend.stripped, false);
  assert.equal(scratch.sanitizeBlend.target, canonicalTarget);

  const strippedOut = renderPassCodec.sanitizeColorTargetBlendState(
    upperIntTarget,
    null,
    1,
    scratch.sanitizeBlend
  );
  assert.equal(strippedOut, scratch.sanitizeBlend);
  assert.deepEqual(strippedOut, renderPassCodec.sanitizeColorTargetBlendState(upperIntTarget, null, 1));
  assert.equal(strippedOut.stripped, true);
  assert.equal(strippedOut.reason, 'integer-format-not-blendable');

  // sanitizeSamplerDescriptor in-place & scratch reuse
  const rawSampler = {
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    addressModeW: 'repeat',
    magFilter: 'nearest',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    lodMinClamp: -5,
    lodMaxClamp: 2,
    maxAnisotropy: 8,
    compare: 'undefined',
  };
  const samplerOut = {};
  assert.deepEqual(
    renderPassCodec.sanitizeSamplerDescriptor(rawSampler, samplerOut),
    renderPassCodec.sanitizeSamplerDescriptor(rawSampler)
  );
  assert.equal(samplerOut.maxAnisotropy, 1);
  assert.equal('compare' in samplerOut, false);

  // sanitizeRenderPassAttachments clean path & mismatch path with scratch.sanitizeRenderPass
  const viewA = { width: 1280, height: 720, format: 'bgra8unorm', sampleCount: 1 };
  const viewB = { width: 640, height: 360, format: 'bgra8unorm', sampleCount: 1 };
  const cleanRpDesc = {
    colorAttachments: [{ view: viewA, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
  };
  const rpOut1 = renderPassCodec.sanitizeRenderPassAttachments(
    cleanRpDesc,
    null,
    scratch.sanitizeRenderPass
  );
  assert.equal(rpOut1, scratch.sanitizeRenderPass);
  assert.equal(Object.keys(rpOut1).includes('_pool'), false);
  assert.deepEqual(rpOut1, renderPassCodec.sanitizeRenderPassAttachments(cleanRpDesc, null));
  const refSizeObj = rpOut1.referenceSize;

  // Second call reuses the exact same pooled referenceSize object without reallocating
  const rpDesc2 = {
    colorAttachments: [
      { view: viewB, loadOp: 'load', storeOp: 'store' },
      { view: viewA, loadOp: 'load', storeOp: 'store' },
    ],
  };
  const rpOut2 = renderPassCodec.sanitizeRenderPassAttachments(
    rpDesc2,
    null,
    scratch.sanitizeRenderPass
  );
  assert.equal(rpOut2.referenceSize, refSizeObj);
  assert.deepEqual(rpOut2.referenceSize, { width: 640, height: 360 });
  assert.equal(rpOut2.sanitizedCount, 1);
  assert.deepEqual(rpOut2, renderPassCodec.sanitizeRenderPassAttachments(rpDesc2, null));

  // normalizeDynamicOffsets with out + dynamicOffsetIndicesForLayoutEntries 0/1/multi
  const dynOut = [99, 88, 77];
  assert.equal(renderPassCodec.normalizeDynamicOffsets([256, 512], dynOut), dynOut);
  assert.deepEqual(dynOut, [256, 512]);
  assert.equal(renderPassCodec.normalizeDynamicOffsets([], dynOut), dynOut);
  assert.deepEqual(dynOut, []);

  assert.equal(renderPassCodec.dynamicOffsetIndicesForLayoutEntries([]).size, 0);
  const singleDyn = renderPassCodec.dynamicOffsetIndicesForLayoutEntries([
    { binding: 5, buffer: { hasDynamicOffset: true } },
    { binding: 2, buffer: { hasDynamicOffset: false } },
  ]);
  assert.deepEqual([...singleDyn.entries()], [[5, 0]]);
  const multiDyn = renderPassCodec.dynamicOffsetIndicesForLayoutEntries([
    { binding: 7, buffer: { hasDynamicOffset: true } },
    { binding: 1, buffer: { hasDynamicOffset: true } },
  ]);
  assert.deepEqual([...multiDyn.entries()], [[1, 0], [7, 1]]);
});

// -----------------------------------------------------------------------------
// 2. pipeline_key_codec.js fast canonical paths, zero-alloc hashing & out reuse
// -----------------------------------------------------------------------------

test('pipeline_key_codec: canonical fast paths match mixed-case/padded normalization exactly', () => {
  assert.equal(pipelineKeyCodec.isSrgbColorFormat('rgba8unorm-srgb'), true);
  assert.equal(pipelineKeyCodec.isSrgbColorFormat('  BGRA8UNORM-SRGB '), true);
  assert.equal(pipelineKeyCodec.isSrgbColorFormat('rgba8unorm'), false);
  assert.equal(pipelineKeyCodec.isSrgbColorFormat('depth32float'), false);
  assert.equal(pipelineKeyCodec.isSrgbColorFormat('custom-srgb'), true);

  assert.equal(pipelineKeyCodec.normalizeDefaultSamplerKind('filtering'), 'filtering');
  assert.equal(pipelineKeyCodec.normalizeDefaultSamplerKind('  NEAREST '), 'non-filtering');
  assert.equal(pipelineKeyCodec.normalizeDefaultSamplerKind('comparison'), 'comparison');

  assert.equal(pipelineKeyCodec.normalizeFallbackProfile('splash_rect_24b'), 'splash_rect_24b');
  assert.equal(
    pipelineKeyCodec.normalizeFallbackProfile('  FULLSCREEN-TRIANGLE-CBV '),
    'fullscreen_triangle_cbv'
  );

  assert.equal(pipelineKeyCodec.normalizeVisibility('vertex'), pipelineKeyCodec.SHADER_STAGE_BITS.VERTEX);
  assert.equal(
    pipelineKeyCodec.normalizeVisibility('VERTEX | FRAGMENT'),
    pipelineKeyCodec.SHADER_STAGE_BITS.VERTEX | pipelineKeyCodec.SHADER_STAGE_BITS.FRAGMENT
  );

  assert.equal(pipelineKeyCodec.getVertexFormatByteSize('float32x4'), 16);
  assert.equal(pipelineKeyCodec.getVertexFormatByteSize('unorm8x4'), 4);
  assert.equal(pipelineKeyCodec.getVertexFormatByteSize('invalid'), 0);
});

test('pipeline_key_codec: fnv1a64Hex, buildFastPipelineKey, hashDescriptorKey & fast int hashes preserve exact determinism', () => {
  const vsMod = { wgpkHash: 0x123456789abcdef0n, label: 'wgpk:vertex:0x123456789abcdef0' };
  const fsMod = { wgpkHash: 0xfedcba9876543210n, label: 'wgpk:fragment:0xfedcba9876543210' };
  const descA = {
    layout: 'auto',
    vertex: {
      module: vsMod,
      entryPoint: 'vs_main',
      buffers: [
        {
          arrayStride: 24,
          stepMode: 'vertex',
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 1, offset: 16, format: 'float32x2' },
          ],
        },
      ],
    },
    fragment: {
      module: fsMod,
      entryPoint: 'fs_main',
      targets: [{ format: 'bgra8unorm', writeMask: 0x0f }],
    },
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    multisample: { count: 1, mask: 0xffffffff, alphaToCoverageEnabled: false },
  };
  const descB = {
    multisample: { alphaToCoverageEnabled: false, mask: 0xffffffff, count: 1 },
    depthStencil: { depthCompare: 'less', depthWriteEnabled: true, format: 'depth32float' },
    primitive: { cullMode: 'back', frontFace: 'ccw', topology: 'triangle-list' },
    fragment: {
      targets: [{ writeMask: 0x0f, format: 'bgra8unorm' }],
      entryPoint: 'fs_main',
      module: fsMod,
    },
    vertex: {
      buffers: descA.vertex.buffers,
      entryPoint: 'vs_main',
      module: vsMod,
    },
    layout: 'auto',
  };

  const keyA = pipelineKeyCodec.buildFastPipelineKey(descA);
  const keyB = pipelineKeyCodec.buildFastPipelineKey(descB);
  assert.equal(keyA, keyB);
  assert.equal(pipelineKeyCodec.hashDescriptorKey(descA), pipelineKeyCodec.fnv1a64Hex(keyA));
  assert.equal(pipelineKeyCodec.hashDescriptorKey(descB), pipelineKeyCodec.fnv1a64Hex(keyB));
  assert.equal(
    pipelineKeyCodec.computeFastRenderIntHash(descA),
    pipelineKeyCodec.computeFastRenderIntHash(descB)
  );
  assert.equal(typeof pipelineKeyCodec.computeFastRenderIntHash(descA), 'number');

  // Verify constants hashing & generic Map/Set canonicalization still work cleanly
  const descWithConstants = {
    ...descA,
    vertex: { ...descA.vertex, constants: { b: 2, a: 1, flag: true } },
  };
  const descWithConstantsReordered = {
    ...descA,
    vertex: { ...descA.vertex, constants: { flag: true, a: 1, b: 2 } },
  };
  assert.equal(
    pipelineKeyCodec.hashDescriptorKey(descWithConstants),
    pipelineKeyCodec.hashDescriptorKey(descWithConstantsReordered)
  );
});

test('pipeline_key_codec: normalizeRenderPipelineDescriptor & normalizeComputePipelineDescriptor out scratch parity', () => {
  const vsMod = { wgpkHash: 1n, label: 'wgpk:vertex:0x0000000000000001' };
  const fsMod = { wgpkHash: 2n, label: 'wgpk:fragment:0x0000000000000002' };

  const cleanRender = {
    layout: 'auto',
    vertex: {
      module: vsMod,
      entryPoint: 'vs_main',
      buffers: [
        {
          arrayStride: 24,
          stepMode: 'vertex',
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 1, offset: 16, format: 'float32x2' },
          ],
        },
      ],
    },
    fragment: {
      module: fsMod,
      entryPoint: 'fs_main',
      targets: [
        {
          format: 'bgra8unorm',
          writeMask: 0x0f,
          blend: {
            color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
            alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' },
          },
        },
      ],
    },
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  };

  const outScratch = { reasons: [] };
  const reasonsRef = outScratch.reasons;
  const freshClean = pipelineKeyCodec.normalizeRenderPipelineDescriptor(cleanRender);
  const reusedClean = pipelineKeyCodec.normalizeRenderPipelineDescriptor(cleanRender, null, outScratch);
  assert.equal(reusedClean, outScratch);
  assert.equal(reusedClean.reasons, reasonsRef);
  assert.equal(reusedClean.descriptor, cleanRender);
  assert.equal(reusedClean.normalized, false);
  assert.deepEqual(reusedClean, freshClean);

  // Dirty render descriptor with uppercase format, bad blend on integer, duplicate vertex locations
  const dirtyRender = {
    vertex: {
      module: vsMod,
      entryPoint: 'vs_main',
      buffers: [
        {
          arrayStride: 24,
          stepMode: 'vertex',
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 0, offset: 16, format: 'float32x2' },
          ],
        },
      ],
    },
    fragment: {
      module: fsMod,
      entryPoint: 'fs_main',
      targets: [
        {
          format: '  RGBA8UINT ',
          blend: { color: { operation: 'add', srcFactor: 'one', dstFactor: 'zero' } },
        },
      ],
    },
    depthStencil: { format: '  DEPTH32FLOAT ', depthWriteEnabled: true },
  };
  const freshDirty = pipelineKeyCodec.normalizeRenderPipelineDescriptor(dirtyRender);
  const reusedDirty = pipelineKeyCodec.normalizeRenderPipelineDescriptor(dirtyRender, null, outScratch);
  assert.equal(reusedDirty, outScratch);
  assert.equal(reusedDirty.reasons, reasonsRef);
  assert.deepEqual(reusedDirty, freshDirty);
  assert.equal(reusedDirty.normalized, true);
  assert.equal(reusedDirty.descriptor.fragment.targets[0].format, 'rgba8uint');
  assert.equal('blend' in reusedDirty.descriptor.fragment.targets[0], false);
  assert.equal(reusedDirty.descriptor.depthStencil.format, 'depth32float');
  assert.equal(reusedDirty.descriptor.depthStencil.depthCompare, 'always');

  // Calling again with clean descriptor resets outScratch.reasons cleanly
  const reusedClean2 = pipelineKeyCodec.normalizeRenderPipelineDescriptor(cleanRender, null, outScratch);
  assert.equal(reusedClean2.reasons.length, 0);
  assert.equal(reusedClean2.normalized, false);

  // Compute pipeline normalization with out scratch
  const computeScratch = {};
  const cleanCompute = { layout: 'auto', compute: { module: vsMod, entryPoint: 'cs_main' } };
  const dirtyCompute = { compute: { module: vsMod, entryPoint: 'cs_main' } };
  assert.deepEqual(
    pipelineKeyCodec.normalizeComputePipelineDescriptor(cleanCompute, computeScratch),
    pipelineKeyCodec.normalizeComputePipelineDescriptor(cleanCompute)
  );
  assert.equal(computeScratch.normalized, false);
  assert.deepEqual(
    pipelineKeyCodec.normalizeComputePipelineDescriptor(dirtyCompute, computeScratch),
    pipelineKeyCodec.normalizeComputePipelineDescriptor(dirtyCompute)
  );
  assert.equal(computeScratch.normalized, true);
  assert.equal(computeScratch.descriptor.layout, 'auto');
});

// -----------------------------------------------------------------------------
// 3. texture_formats.js prebuilt lookup tables, fast paths & out scratch reuse
// -----------------------------------------------------------------------------

test('texture_formats: canonical fast paths, cached capabilities & validateTextureDimensionAndFormat out reuse', () => {
  // Canonical lowercase & mixed-case parity
  assert.equal(
    textureFormats.getWebGpuFormatInfo('rgba8unorm'),
    textureFormats.getWebGpuFormatInfo('  RGBA8UNORM ')
  );
  assert.equal(
    textureFormats.getSrgbSiblingFormat('rgba8unorm'),
    'rgba8unorm-srgb'
  );
  assert.equal(textureFormats.getSrgbSiblingFormat('  BGRA8UNORM-SRGB '), 'bgra8unorm');
  assert.equal(textureFormats.getSrgbSiblingFormat('r32float'), null);
  assert.equal(textureFormats.getSrgbSiblingFormat('depth32float'), null);

  // Prebuilt frozen capability singleton identity for feature-independent formats & repeated feature queries
  const cap1 = textureFormats.describeTextureFormatCapabilities('rgba8unorm');
  const cap2 = textureFormats.describeTextureFormatCapabilities('rgba8unorm', {
    deviceFeatures: new Set(['texture-compression-bc', 'float32-filterable']),
  });
  assert.equal(cap1, cap2);
  assert.equal(Object.isFrozen(cap1), true);

  const bcFeatures = new Set(['texture-compression-bc', 'texture-compression-bc-sliced-3d']);
  const bcCap1 = textureFormats.describeTextureFormatCapabilities('bc7-rgba-unorm', {
    dimension: '3d',
    deviceFeatures: bcFeatures,
  });
  const bcCap2 = textureFormats.describeTextureFormatCapabilities('bc7-rgba-unorm', {
    dimension: '3d',
    deviceFeatures: bcFeatures,
  });
  assert.equal(bcCap1, bcCap2);
  assert.equal(bcCap1.supported, true);
  assert.equal(bcCap1.supports3d, true);

  // validateTextureDimensionAndFormat with & without out scratch
  const valScratch = {};
  const msaaDesc = {
    format: 'rgba16float',
    dimension: '2d',
    width: 1280,
    height: 720,
    sampleCount: 4,
  };
  const freshMsaa = textureFormats.validateTextureDimensionAndFormat(msaaDesc);
  const reusedMsaa = textureFormats.validateTextureDimensionAndFormat(msaaDesc, null, valScratch);
  assert.equal(reusedMsaa, valScratch);
  assert.deepEqual(reusedMsaa, freshMsaa);
  assert.equal(reusedMsaa.valid, true);

  const badMsaaDesc = {
    format: 'rgba32float',
    dimension: '2d',
    width: 256,
    height: 256,
    sampleCount: 4,
  };
  assert.deepEqual(
    textureFormats.validateTextureDimensionAndFormat(badMsaaDesc, null, valScratch),
    textureFormats.validateTextureDimensionAndFormat(badMsaaDesc)
  );
  assert.equal(valScratch.valid, false);
  assert.equal(valScratch.reason, 'multisample-unsupported');

  // calcMipSize / calcMipLayout / alignCopyExtentForFormat / calcMipUploadLayout with out scratch
  const mipSizeOut = {};
  assert.deepEqual(
    textureFormats.calcMipSize(512, 256, 16, 2, true, mipSizeOut),
    textureFormats.calcMipSize(512, 256, 16, 2, true)
  );
  const mipLayoutOut = {};
  assert.deepEqual(
    textureFormats.calcMipLayout('bc7-rgba-unorm', 63, 33, 2, 256, mipLayoutOut),
    textureFormats.calcMipLayout('bc7-rgba-unorm', 63, 33, 2, 256)
  );
  const alignOut = {};
  assert.deepEqual(
    textureFormats.alignCopyExtentForFormat('bc1-rgba-unorm', 2, 2, 1, alignOut),
    textureFormats.alignCopyExtentForFormat('bc1-rgba-unorm', 2, 2, 1)
  );
  const uploadOut = {};
  assert.deepEqual(
    textureFormats.calcMipUploadLayout('bc3-rgba-unorm', 2, 2, 1, 256, uploadOut),
    textureFormats.calcMipUploadLayout('bc3-rgba-unorm', 2, 2, 1, 256)
  );

  // TextureScratchPool.acquire with out + expandA8ToRgba8 vs expandA8ToRgba8Layout parity
  const pool = new textureFormats.TextureScratchPool({ maxBytes: 65536 });
  const acqOut = {};
  const acq1 = pool.acquire(1024, null, acqOut);
  assert.equal(acq1, acqOut);
  assert.equal(acq1.reused, false);
  const acq2 = pool.acquire(512, null, acqOut);
  assert.equal(acq2, acqOut);
  assert.equal(acq2.reused, true);
  assert.equal(acq2.view.byteLength, 512);

  const a8 = new Uint8Array([10, 20, 30, 40]);
  const a8Tight = textureFormats.expandA8ToRgba8(a8, 2, 2);
  const a8Layout = textureFormats.expandA8ToRgba8Layout(a8, 2, 2, { alignBytesPerRow: 1 });
  assert.deepEqual(a8Tight, a8Layout.data);
  const a8Aligned = textureFormats.expandA8ToRgba8(a8, 2, 2, { alignTo256: true, scratchPool: pool });
  const a8AlignedLayout = textureFormats.expandA8ToRgba8Layout(a8, 2, 2, {
    alignBytesPerRow: 256,
  });
  assert.deepEqual(a8Aligned, a8AlignedLayout.data);

  // Consecutive BC1/BC3/BC4 decodes reusing module-level scratch palettes produce exact independent results
  const bc1Block = new Uint8Array([0x00, 0xf8, 0x1f, 0x00, 0x00, 0x55, 0xaa, 0xff]);
  const bc1A = textureFormats.decodeBc1ToRgba8(bc1Block, 4, 4);
  const bc1B = textureFormats.decodeBc1ToRgba8(bc1Block, 4, 4);
  assert.notEqual(bc1A, bc1B);
  assert.deepEqual(bc1A, bc1B);

  pool.destroy();
  assert.equal(pool.retainedBytes, 0);
});

// -----------------------------------------------------------------------------
// 4. draw_executor.js fast caches, state-diff parity & clean reset()/destroy()
// -----------------------------------------------------------------------------

test('DrawExecutor: fast default texture view cache, array layout cache, pipeline meta cache & fallback pipe fast-hit', () => {
  const device = createMockGpuDevice();
  const exec = new DrawExecutor({ device, reuseDrawResult: true });

  // 1. Default texture view fast path (omitted vs null vs {})
  const tex = device.createTexture({ format: 'rgba8unorm', usage: 0x04 });
  const v1 = exec.getOrCreateTextureView(tex);
  const v2 = exec.getOrCreateTextureView(tex, null);
  const v3 = exec.getOrCreateTextureView(tex, {});
  assert.equal(v1, v2);
  assert.equal(v1, v3);
  assert.equal(tex.createViewCalls, 1);

  const subView = exec.getOrCreateTextureView(tex, { baseMipLevel: 0, mipLevelCount: 1 });
  assert.notEqual(subView, v1);
  assert.equal(exec.getOrCreateTextureView(tex, { baseMipLevel: 0, mipLevelCount: 1 }), subView);
  assert.equal(tex.createViewCalls, 2);

  // 2. _getPipelineBindGroupLayout array cache for slots 0..3 + overflow slot 5
  const pipe = device.createRenderPipeline({ label: 'ui_quad_alpha' });
  pipe.alphaBlended = true;
  const l0a = exec._getPipelineBindGroupLayout(pipe, 0);
  const l0b = exec._getPipelineBindGroupLayout(pipe, 0);
  const l5a = exec._getPipelineBindGroupLayout(pipe, 5);
  const l5b = exec._getPipelineBindGroupLayout(pipe, 5);
  assert.equal(l0a, l0b);
  assert.equal(l5a, l5b);
  assert.equal(pipe.getBindGroupLayoutCalls, 2);

  // 3. Repeated normal draws hit 1-entry _lastMetaPipe cache and elide redundant pass state
  const pass = createMockPass();
  exec.beginFrame();
  exec.beginPass();
  exec.setPipeline(pipe);
  const r1 = exec.draw(pass, 6, 1, 0, 0);
  assert.equal(r1.executed, true);
  assert.equal(r1.pipelineElided, false);
  const r2 = exec.draw(pass, 6, 1, 0, 0);
  assert.equal(r2, r1); // reuseDrawResult: true
  assert.equal(r2.executed, true);
  assert.equal(r2.pipelineElided, true);
  const stats = exec.getStats();
  assert.equal(stats.normalDraws, 2);
  assert.equal(stats.uiQuadDraws, 2);
  assert.equal(stats.alphaBlendedDraws, 2);
  assert.equal(stats.elidedPipelineSets, 1);

  // 4. Repeated fallback draws hit 1-entry fallback pipeline fast cache
  exec.endPass();
  const fbPass = createMockPass();
  exec.setPipeline(null);
  const fb1 = exec.draw(fbPass, 3, 1, 0, 0);
  const fb2 = exec.draw(fbPass, 3, 1, 0, 0);
  assert.equal(fb1.executed, true);
  assert.equal(fb1.isFallback, true);
  assert.equal(fb2.pipelineElided, true);
  const fbStats = exec.getStats();
  assert.equal(fbStats.fallbackPipelineCacheMisses, 1);
  assert.equal(fbStats.fallbackPipelineCacheHits, 1);

  // 5. Positional compute dispatch reuses scratch args and clears indirectBuffer even on throw
  const computePipe = { id: 999, kind: 'GPUComputePipeline', destroyed: false };
  const indirectBuf = device.createBuffer({ size: 64, usage: 0x0100 });
  const cPass = createMockPass();
  exec.setComputePipeline(computePipe);
  const cr1 = exec.dispatchWorkgroups(cPass, 4, 2, 1);
  assert.equal(cr1.executed, true);
  const cr2 = exec.dispatchWorkgroupsIndirect(cPass, indirectBuf, 0);
  assert.equal(cr2.executed, true);
  assert.equal(exec._scratchComputeIndirectArgs.indirectBuffer, null);

  const throwingPass = createMockPass({ throwOnIndirectDispatch: true });
  const cr3 = exec.dispatchWorkgroupsIndirect(throwingPass, indirectBuf, 0);
  assert.equal(cr3.skipped, true);
  assert.equal(exec._scratchComputeIndirectArgs.indirectBuffer, null);

  // 6. reset({ caches: true, stats: true }) & destroy() clear all scratch refs & fast caches cleanly
  exec.reset({ caches: true, stats: true });
  assert.equal(exec._lastMetaPipe, null);
  assert.equal(exec._lastFbPipe, null);
  assert.equal(exec._scratchCbvCandidate.buffer, null);
  assert.equal(exec._scratchResolvedFallback.vertex, null);
  assert.equal(exec._scratchResolvedFallback.fragment, null);
  assert.equal(exec.getStats().totalDraws, 0);

  exec.destroy();
  assert.equal(exec._lastMetaPipe, null);
  assert.equal(exec._lastFbPipe, null);
  assert.equal(exec._scratchCbvCandidate.buffer, null);
  const afterDestroy = exec.draw(pass, 3, 1, 0, 0);
  assert.equal(afterDestroy.skipped, true);
  assert.equal(afterDestroy.reason, 'executor-destroyed');
});

// -----------------------------------------------------------------------------
// 5. Classic Web Worker VM (importScripts) + Node CJS dual compatibility
// -----------------------------------------------------------------------------

test('classic Web Worker importScripts VM loads all 4 optimized modules cleanly with double-load safety', () => {
  const ctx = {
    console,
    Math,
    Date,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Map,
    Set,
    WeakMap,
    WeakSet,
    RegExp,
    Error,
    TypeError,
    RangeError,
    BigInt,
    Symbol,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    Promise,
  };
  ctx.globalThis = ctx;
  ctx.self = ctx;
  vm.createContext(ctx);

  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const fullPath = path.resolve(WORKERS_DIR, rel);
      const code = fs.readFileSync(fullPath, 'utf8');
      vm.runInContext(code, ctx, { filename: fullPath });
    }
  };

  const loadList = [
    './wgpu_enum_tables.js',
    './texture_formats.js',
    './render_pass_packet_codec.js',
    './pipeline_key_codec.js',
    './bind_group_cache.js',
    './draw_pass_state.js',
    './draw_mesh_indirect.js',
    './draw_executor.js',
  ];

  // Load twice to prove zero top-level const/let/class global leaks
  ctx.importScripts(...loadList);
  ctx.importScripts(...loadList);

  assert.equal(typeof ctx.PlayGta6DrawExecutor.DrawExecutor, 'function');
  assert.equal(typeof ctx.PlayGta6RenderPassPacketCodec.decodeBeginRenderPass, 'function');
  assert.equal(typeof ctx.PlayGta6PipelineKeyCodec.normalizeRenderPipelineDescriptor, 'function');
  assert.equal(typeof ctx.PlayGta6TextureFormats.describeTextureFormatCapabilities, 'function');

  // Verify functional execution inside classic worker VM
  const vmCap = ctx.PlayGta6TextureFormats.describeTextureFormatCapabilities('rgba8unorm');
  assert.equal(vmCap.webgpuFormat, 'rgba8unorm');
  assert.equal(vmCap.renderable, true);

  const vmOut = {};
  const vmVal = ctx.PlayGta6TextureFormats.validateTextureDimensionAndFormat(
    { format: 'rgba16float', dimension: '2d', width: 64, height: 64, sampleCount: 4 },
    null,
    vmOut
  );
  assert.equal(vmVal, vmOut);
  assert.equal(vmVal.valid, true);

  const vmKey = ctx.PlayGta6PipelineKeyCodec.hashDescriptorKey({
    layout: 'auto',
    vertex: { module: { wgpkHash: 7n }, entryPoint: 'vs_main' },
  });
  assert.match(vmKey, /^0x[0-9a-f]{16}$/);

  const vmExec = new ctx.PlayGta6DrawExecutor.DrawExecutor({ device: createMockGpuDevice() });
  assert.equal(vmExec.getStats().totalDraws, 0);
  vmExec.destroy();
});
