// Unit & integration tests for single-pass dynamic-offset sanitization and the
// O(1) zero-alloc `tryFastUpdateDynamicOffsetsSetBindGroup2` fast path (#2419).
import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKERS_DIR = path.resolve(__dirname, '..', 'web', 'workers');

const fastPath = require('../web/workers/wgpu_pass_bindgroup_fastpath.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const { BEGIN_RENDER_PASS_BYTES } = require('../web/workers/wgpu_enum_tables.js');

const BUF_USAGE_RW_UNIFORM = 0x04 | 0x08 | 0x40 | 0x80; // COPY_SRC|COPY_DST|UNIFORM|STORAGE

function encodePacket(opcode, payloadBytes, write) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint32(4, payloadBytes, true);
  if (write) write(view, 8);
  return new Uint8Array(buf);
}

function makeDirectFastPathFixture({
  passKind = 'compute',
  aliasMask = 0,
  slot = 0,
  bgId = 42,
  dynamicSlotMeta = [{ type: 'uniform', baseOffset: 0, bindingSize: 256, bufferSize: 4096, isDummy: false }],
  initialOffsets = [0],
  hasWritableTexture = false,
  hasWritableBuffer = false,
  entries = [],
  elideRedundantState = true,
} = {}) {
  const bg = { kind: 'GPUBindGroup', id: bgId, destroyed: false };
  const gDesc = { layoutId: 1, dynamicSlotMeta, hasWritableTexture, hasWritableBuffer, entries, resources: entries };
  const passCalls = [];
  const recordedRsCalls = [];
  const pass = {
    kind: passKind,
    setBindGroup(g, group, offs) { passCalls.push({ g, group, offs: offs ? Array.from(offs) : null }); },
  };
  const aps = {
    bindGroups: [null, null, null, null],
    bindGroupDynamicOffsets: Array.from({ length: 4 }, () => ({ count: 0, values: [] })),
  };
  aps.bindGroups[slot] = bg;
  aps.bindGroupDynamicOffsets[slot].count = initialOffsets.length;
  for (let i = 0; i < initialOffsets.length; i += 1) aps.bindGroupDynamicOffsets[slot].values[i] = initialOffsets[i];
  const ps = {
    activePass: pass, activePassKind: passKind, pendingRenderPass: null, passHasAppliedAliasRemap: false,
    deferredRenderBindGroupsMask: 0, overLimitGroupsMask: 0,
    activeComputePipelineId: passKind === 'compute' ? 7 : null,
    activeComputePipeline: passKind === 'compute' ? { kind: 'GPUComputePipeline', destroyed: false } : null,
    activePipelineId: passKind === 'render' ? 9 : null,
    activePipeline: passKind === 'render' ? { kind: 'GPURenderPipeline', destroyed: false } : null,
    activePipelineMeta: passKind === 'render' ? { layoutId: 10, isV2: true, autoLayoutRemap: false } : null,
    activeGroupIds: [0, 0, 0, 0], activeGroupBindGroups: [null, null, null, null],
    activeGroupDescs: [null, null, null, null], activeGroupDynamicOffsets: [null, null, null, null],
    frameGroupIds: [0, 0, 0, 0], frameGroupBindGroups: [null, null, null, null],
    frameGroupDescs: [null, null, null, null], frameGroupDynamicOffsets: [null, null, null, null],
    frameGroupPassKinds: [null, null, null, null], activeRenderPassAttachments: [],
    renderPassReadTex: new Set(), renderPassWriteTex: new Set(), renderPassReadBuf: new Set(), renderPassWriteBuf: new Set(),
    bindGroupIdentityGen: 5, bindGroupStateGen: 5,
    verifiedComputePass: passKind === 'compute' ? pass : null, lastWatermarkComputeIdentityGen: 5, lastWatermarkComputeAliasMask: aliasMask,
    verifiedRenderPass: passKind === 'render' ? pass : null, lastWatermarkRenderIdentityGen: 5, lastWatermarkRenderAliasMask: aliasMask,
  };
  ps.activeGroupIds[slot] = bgId; ps.activeGroupBindGroups[slot] = bg; ps.activeGroupDescs[slot] = gDesc;
  ps.activeGroupDynamicOffsets[slot] = initialOffsets.slice();
  ps.frameGroupIds[slot] = bgId; ps.frameGroupBindGroups[slot] = bg; ps.frameGroupDescs[slot] = gDesc;
  ps.frameGroupDynamicOffsets[slot] = initialOffsets.slice(); ps.frameGroupPassKinds[slot] = passKind;

  const device = { limits: { minUniformBufferOffsetAlignment: 256, minStorageBufferOffsetAlignment: 256 } };
  const rsExt = {
    device, elideRedundantState, _flushHasV1BindGroup: false,
    computePipelineMeta: new Map([[7, { layoutId: 10, autoLayoutRemap: false }]]),
    renderPipelineAutoLayoutMeta: new Map(),
    _recordPassBindGroup(p, g, group, offs, kind) {
      recordedRsCalls.push({ p, g, group, offs: offs ? Array.from(offs) : null, kind });
    },
  };
  const processor = {
    device, _presentState: ps, _activePassState: aps, _fastDynamicOffsetUpdates: 0,
    _passSetBindGroup(p, s, group, offs) {
      p.setBindGroup(s, group, offs);
      aps.bindGroups[s] = group;
      const d = aps.bindGroupDynamicOffsets[s];
      d.count = offs ? offs.length : 0;
      for (let i = 0; i < d.count; i += 1) d.values[i] = offs[i] >>> 0;
      return true;
    },
  };
  const makeCmd = (offsets) => {
    const cmd = {
      type: 'renderState', kind: 'setBindGroup2', groupIndex: slot, bindGroupId: bgId,
      bindGroup: bg, bindGroupDesc: gDesc, offsets, _rsSetBindGroup: null, _wgpuMeta: null,
    };
    cmd._rsSetBindGroup = cmd; cmd._wgpuMeta = cmd;
    return cmd;
  };
  return { processor, ps, rsExt, aps, bg, gDesc, pass, passCalls, recordedRsCalls, makeCmd };
}

test('Test 1: same-bindGroupId dynamic-offset updates hit fast path on compute & render passes with exact #3346 watermark behavior', () => {
  // Compute pass, aliasMask === 0 -> preserves verifiedComputePass & bumps stateGen only.
  {
    const f = makeDirectFastPathFixture({ passKind: 'compute', aliasMask: 0 });
    const mutableOff = [512];
    const cmd = f.makeCmd(mutableOff);
    assert.equal(fastPath.tryFastUpdateDynamicOffsetsSetBindGroup2(f.processor, f.ps, f.rsExt, cmd, cmd), true);
    mutableOff[0] = 9999; // mutating caller array must NOT corrupt stored active/frame offsets
    assert.deepEqual(f.passCalls, [{ g: 0, group: f.bg, offs: [512] }]);
    assert.deepEqual(f.recordedRsCalls, [{ p: f.pass, g: 0, group: f.bg, offs: [512], kind: 'compute' }]);
    assert.deepEqual(f.ps.activeGroupDynamicOffsets[0], [512]);
    assert.deepEqual(f.ps.frameGroupDynamicOffsets[0], [512]);
    assert.equal(f.aps.bindGroupDynamicOffsets[0].values[0], 512);
    assert.equal(f.ps.bindGroupStateGen, 6);
    assert.equal(f.ps.bindGroupIdentityGen, 5, 'must NOT bump bindGroupIdentityGen');
    assert.strictEqual(f.ps.verifiedComputePass, f.pass, 'must preserve verifiedComputePass when aliasMask === 0');
    assert.equal(f.processor._fastDynamicOffsetUpdates, 1);
  }

  // Compute pass, aliasMask === 16 (dynamic RW+RW bit) -> clears verifiedComputePass watermark.
  {
    const f = makeDirectFastPathFixture({ passKind: 'compute', aliasMask: 16 });
    const cmd = f.makeCmd([768]);
    assert.equal(fastPath.tryFastUpdateDynamicOffsetsSetBindGroup2(f.processor, f.ps, f.rsExt, cmd, cmd), true);
    assert.equal(f.ps.verifiedComputePass, null, 'must clear verifiedComputePass when lastWatermarkComputeAliasMask !== 0');
    assert.equal(f.ps.lastWatermarkComputeIdentityGen, -1);
    assert.equal(f.ps.lastWatermarkComputeAliasMask, -1);
    assert.equal(f.processor._fastDynamicOffsetUpdates, 1);
  }

  // Render pass, aliasMask === 0 -> preserves verifiedRenderPass; aliasMask !== 0 -> clears it.
  {
    const f0 = makeDirectFastPathFixture({ passKind: 'render', aliasMask: 0 });
    const cmd0 = f0.makeCmd([256]);
    assert.equal(fastPath.tryFastUpdateDynamicOffsetsSetBindGroup2(f0.processor, f0.ps, f0.rsExt, cmd0, cmd0), true);
    assert.deepEqual(f0.passCalls, [{ g: 0, group: f0.bg, offs: [256] }]);
    assert.strictEqual(f0.ps.verifiedRenderPass, f0.pass, 'must preserve verifiedRenderPass when aliasMask === 0');
    assert.equal(f0.processor._fastDynamicOffsetUpdates, 1);

    const f1 = makeDirectFastPathFixture({ passKind: 'render', aliasMask: 2 });
    const cmd1 = f1.makeCmd([256]);
    assert.equal(fastPath.tryFastUpdateDynamicOffsetsSetBindGroup2(f1.processor, f1.ps, f1.rsExt, cmd1, cmd1), true);
    assert.equal(f1.ps.verifiedRenderPass, null, 'must clear verifiedRenderPass when lastWatermarkRenderAliasMask !== 0');
    assert.equal(f1.ps.lastWatermarkRenderIdentityGen, -1);
    assert.equal(f1.ps.lastWatermarkRenderAliasMask, -1);
  }
});

test('Test 2: fast path bails out cleanly to exact slow path on every invalid, remapped, deferred, or lazy-pass condition', () => {
  const assertBail = (label, setup, offsets = [256]) => {
    const f = makeDirectFastPathFixture(setup.fixtureOpts || {});
    if (setup.mutate) setup.mutate(f);
    const cmd = f.makeCmd(offsets);
    assert.equal(
      fastPath.tryFastUpdateDynamicOffsetsSetBindGroup2(f.processor, f.ps, f.rsExt, cmd, cmd),
      false,
      `expected bailout for: ${label}`
    );
    assert.equal(f.passCalls.length, 0, `${label}: must not emit pass.setBindGroup on bailout`);
    assert.equal(f.processor._fastDynamicOffsetUpdates, 0, `${label}: must not increment fast counter`);
  };

  assertBail('out-of-bounds offset', {}, [4096]);
  assertBail('unaligned uniform offset', {}, [128]);
  assertBail('unaligned storage offset', {
    fixtureOpts: { dynamicSlotMeta: [{ type: 'read-only-storage', baseOffset: 0, bindingSize: 128, bufferSize: 4096, isDummy: false }] },
  }, [64]);
  assertBail('negative offset', {}, [-256]);
  assertBail('NaN offset', {}, [Number.NaN]);
  assertBail('fractional offset', {}, [256.5]);
  assertBail('dummy slot', {
    fixtureOpts: { dynamicSlotMeta: [{ type: 'uniform', baseOffset: 0, bindingSize: 256, bufferSize: 4096, isDummy: true }] },
  }, [256]);
  assertBail('offsets length mismatch', {
    fixtureOpts: {
      dynamicSlotMeta: [
        { type: 'uniform', baseOffset: 0, bindingSize: 256, bufferSize: 4096, isDummy: false },
        { type: 'read-only-storage', baseOffset: 0, bindingSize: 256, bufferSize: 4096, isDummy: false },
      ],
      initialOffsets: [0, 0],
    },
  }, [256]);
  assertBail('empty offsets', {}, []);
  assertBail('bg._aliasDesc', { mutate: (f) => { f.bg._aliasDesc = {}; } });
  assertBail('bg._remappedForPipeline', { mutate: (f) => { f.bg._remappedForPipeline = {}; } });
  assertBail('compute pipeline autoLayoutRemap', {
    mutate: (f) => { f.rsExt.computePipelineMeta.set(7, { layoutId: 10, autoLayoutRemap: true }); },
  });
  assertBail('render pipeline autoLayoutRemap', {
    fixtureOpts: { passKind: 'render' },
    mutate: (f) => { f.rsExt.renderPipelineAutoLayoutMeta.set(9, { autoLayoutRemap: true }); },
  });
  assertBail('passHasAppliedAliasRemap === true', { mutate: (f) => { f.ps.passHasAppliedAliasRemap = true; } });
  assertBail('aps.bindGroups[slot] !== bg', { mutate: (f) => { f.aps.bindGroups[0] = { kind: 'OtherBG' }; } });
  assertBail('deferredRenderBindGroupsMask on slot', {
    fixtureOpts: { passKind: 'render' },
    mutate: (f) => { f.ps.deferredRenderBindGroupsMask = 1; },
  });
  assertBail('deferredRenderBindGroupsMask on another slot', {
    fixtureOpts: { passKind: 'render' },
    mutate: (f) => { f.ps.deferredRenderBindGroupsMask = 2; },
  });
  assertBail('writable buffer on render pass must defer', {
    fixtureOpts: { passKind: 'render', hasWritableBuffer: true },
  });
  assertBail('pendingRenderPass active', {
    fixtureOpts: { passKind: 'render' },
    mutate: (f) => { f.ps.pendingRenderPass = { active: true, recorderPass: f.pass }; },
  });
  assertBail('identical offsets with elision disabled', {
    fixtureOpts: { elideRedundantState: false, initialOffsets: [256] },
  }, [256]);
});

function createMockWgpuEnv() {
  let nextId = 1;
  const renderSetBindGroupCalls = [];
  const computeSetBindGroupCalls = [];
  const makePass = (kind) => ({
    kind, id: nextId++, setPipeline() {}, setViewport() {}, setScissorRect() {}, draw() {}, dispatchWorkgroups() {}, end() {},
    setBindGroup(slot, bg, offs) {
      const rec = { slot, bg, offs: offs ? Array.from(offs) : null };
      (kind === 'render' ? renderSetBindGroupCalls : computeSetBindGroupCalls).push(rec);
    },
  });
  const device = {
    features: new Set(),
    limits: { maxBindGroups: 4, minUniformBufferOffsetAlignment: 256, minStorageBufferOffsetAlignment: 256 },
    queue: { submit() {}, writeBuffer() {}, writeTexture() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer: (d) => ({ kind: 'GPUBuffer', id: nextId++, size: d.size, usage: d.usage, destroyed: false, destroy() { this.destroyed = true; } }),
    createTexture: (d) => {
      const t = {
        kind: 'GPUTexture', id: nextId++, desc: d, width: d.size?.width || 64, height: d.size?.height || 64,
        depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1, format: d.format || 'rgba8unorm', dimension: '2d',
        usage: d.usage || 0, destroyed: false, createView: () => ({ kind: 'GPUTextureView', id: nextId++, texture: t }),
        destroy() { this.destroyed = true; },
      };
      return t;
    },
    createBindGroupLayout: (d) => ({ kind: 'GPUBindGroupLayout', id: nextId++, entries: d.entries || [] }),
    createPipelineLayout: (d) => ({ kind: 'GPUPipelineLayout', id: nextId++, bindGroupLayouts: d.bindGroupLayouts || [] }),
    createBindGroup: (d) => ({ kind: 'GPUBindGroup', id: nextId++, desc: d, layout: d.layout, destroyed: false }),
    createRenderPipeline: (d) => ({ kind: 'GPURenderPipeline', id: nextId++, desc: d, destroyed: false }),
    createComputePipeline: (d) => ({ kind: 'GPUComputePipeline', id: nextId++, desc: d, destroyed: false }),
    createCommandEncoder: () => ({
      copyBufferToBuffer() {}, copyTextureToTexture() {},
      beginRenderPass: () => makePass('render'), beginComputePass: () => makePass('compute'),
      finish: () => ({ kind: 'GPUCommandBuffer' }),
    }),
  };
  const swapTex = device.createTexture({ size: { width: 64, height: 64 }, format: 'bgra8unorm', usage: 0x10 });
  const proc = new WgpuCommandProcessor(
    device,
    { getCurrentTexture: () => swapTex, canvas: { width: 64, height: 64 } },
    { enableShaderFallback: false, enableAsyncPipelines: false, requireNonBlackFrame: false, logger: null }
  );
  const rsExt = installRenderStatePackets(proc, { elideRedundantState: true });
  return { device, proc, rsExt, renderSetBindGroupCalls, computeSetBindGroupCalls };
}

const encodeSbg2 = (g, bgId, offs) => encodePacket(OPCODES.SET_BIND_GROUP2, 16 + offs.length * 4, (v, o) => {
  v.setUint32(o, g, true); v.setUint32(o + 4, bgId, true); v.setUint32(o + 8, offs.length, true);
  for (let i = 0; i < offs.length; i += 1) v.setUint32(o + 16 + i * 4, offs[i], true);
});
const encodeCreateDynamicBgl = (bglId, entries) => encodePacket(OPCODES.CREATE_BIND_GROUP_LAYOUT, 24 + entries.length * 24, (v, o) => {
  v.setUint32(o, bglId, true); v.setUint32(o + 4, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i], b = o + 24 + i * 24;
    v.setUint32(b, e.binding, true); v.setUint32(b + 4, 7, true);
    v.setUint8(b + 8, 0); v.setUint8(b + 9, e.bufType); v.setUint8(b + 11, e.hasDynamic ? 1 : 0);
  }
});
const encodeBeginSwapchainRenderPass = () => encodePacket(OPCODES.BEGIN_RENDER_PASS, BEGIN_RENDER_PASS_BYTES, (v, o) => {
  v.setUint32(o, 1, true); v.setUint32(o + 8, 0xffffffff, true); v.setUint8(o + 12, 1); v.setUint8(o + 13, 1);
});
const encodeCreateBg2 = (bgId, bglId, entries) => encodePacket(OPCODES.CREATE_BIND_GROUP2, 16 + entries.length * 48, (v, o) => {
  v.setUint32(o, bgId, true); v.setUint32(o + 4, bglId, true); v.setUint32(o + 8, entries.length, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i], b = o + 16 + i * 48;
    v.setUint32(b, e.binding, true); v.setUint32(b + 4, 0, true); v.setUint32(b + 8, e.bufferId, true);
    v.setUint32(b + 16, e.offset || 0, true); v.setUint32(b + 24, e.size || 256, true);
  }
});

test('Test 3: single-pass sanitization invokes sanitizeExplicitDynamicOffsets <= 1x on slow-path/clamped/deferred and 0x on valid fast-path', () => {
  const { device, proc, rsExt, computeSetBindGroupCalls, renderSetBindGroupCalls } = createMockWgpuEnv();
  proc.buffers.set(1, device.createBuffer({ size: 4096, usage: BUF_USAGE_RW_UNIFORM }));
  proc.executeCommandBuffer(encodeCreateDynamicBgl(1, [{ binding: 0, bufType: 0, hasDynamic: true }]));
  proc.executeCommandBuffer(encodeCreateDynamicBgl(2, [{ binding: 0, bufType: 1, hasDynamic: true }]));
  proc.executeCommandBuffer(encodePacket(OPCODES.CREATE_PIPELINE_LAYOUT, 28, (v, o) => {
    v.setUint32(o, 10, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 24, 1, true);
  }));
  proc.executeCommandBuffer(encodePacket(OPCODES.CREATE_PIPELINE_LAYOUT, 28, (v, o) => {
    v.setUint32(o, 11, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 24, 2, true);
  }));
  proc.executeCommandBuffer(encodeCreateBg2(50, 1, [{ binding: 0, bufferId: 1, offset: 0, size: 256 }]));
  proc.executeCommandBuffer(encodeCreateBg2(51, 2, [{ binding: 0, bufferId: 1, offset: 0, size: 256 }]));

  proc.computePipelines.set(7, device.createComputePipeline({ layout: rsExt.pipelineLayouts.get(10) }));
  rsExt.computePipelineMeta.set(7, { layoutId: 10, autoLayoutRemap: false });
  proc.pipelines.set(9, device.createRenderPipeline({ layout: rsExt.pipelineLayouts.get(11) }));
  proc._pipelineMeta.set(9, { layoutId: 11, isV2: true, autoLayoutRemap: false, colorFormats: ['bgra8unorm'], depthFormat: null, sampleCount: 1 });

  let rsSanitizeCalls = 0;
  let fallbackSanitizeCalls = 0;
  const origRsSanitize = rsExt._sanitizeExplicitDynamicOffsets.bind(rsExt);
  rsExt._sanitizeExplicitDynamicOffsets = (...args) => { rsSanitizeCalls += 1; return origRsSanitize(...args); };
  const origFallbackHandler = proc._passDispatch._getFallbackSanitizeHandler.bind(proc._passDispatch);
  proc._passDispatch._getFallbackSanitizeHandler = (...args) => { fallbackSanitizeCalls += 1; return origFallbackHandler(...args); };

  // Frame 1: compute first-bind (valid -> 1x), fast update (valid -> 0x), unaligned update (clamped -> 1x + 1 clamp).
  proc.executeCommandBuffer(encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 7, true)));
  proc.executeCommandBuffer(encodeSbg2(0, 50, [0]));
  proc.executeCommandBuffer(encodeSbg2(0, 50, [512]));
  proc.executeCommandBuffer(encodeSbg2(0, 50, [300]));
  proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => {
    v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true);
  }));
  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

  assert.equal(rsSanitizeCalls, 2, '1x first-bind + 0x valid fast-path + 1x clamped update = 2 total');
  assert.equal(fallbackSanitizeCalls, 0, 'must never re-sanitize via fallback handler');
  assert.equal(proc._fastDynamicOffsetUpdates, 1);
  assert.equal(rsExt.telemetry.dynamicOffsetClamps, 1, 'clamped offset records telemetry once');
  assert.deepEqual(computeSetBindGroupCalls.map((c) => c.offs), [[0], [512], [256]]);
  assert.equal(proc._presentState._lastSanitizedRawOffsets || null, null);

  // Frame 2: open render pass with deferred render bind group (RW storage) + clamped offset -> 1x sanitize, 1x telemetry.
  rsSanitizeCalls = 0;
  const clampsBefore = rsExt.telemetry.dynamicOffsetClamps;
  proc.executeCommandBuffer(encodeBeginSwapchainRenderPass());
  proc.executeCommandBuffer(encodePacket(OPCODES.SET_PIPELINE, 4, (v, o) => v.setUint32(o, 9, true)));
  proc.executeCommandBuffer(encodeSbg2(0, 51, [300]));
  proc.executeCommandBuffer(encodePacket(OPCODES.DRAW, 16, (v, o) => { v.setUint32(o, 3, true); v.setUint32(o + 4, 1, true); }));
  proc.executeCommandBuffer(encodePacket(OPCODES.END_RENDER_PASS, 0));
  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

  assert.equal(rsSanitizeCalls, 1, 'deferred render SetBindGroup2 invokes sanitizeExplicitDynamicOffsets once');
  assert.equal(rsExt.telemetry.dynamicOffsetClamps - clampsBefore, 1, 'deferred clamped offset records telemetry once');
  assert.deepEqual(renderSetBindGroupCalls[renderSetBindGroupCalls.length - 1].offs, [256]);
  assert.equal(proc._presentState._lastSanitizedRawOffsets || null, null);
  proc.destroy();
});

test('Test 4: end-to-end WgpuCommandProcessor 20 dynamic CBV+ROStorage draws & 20 dispatches + Classic Worker VM double-load', () => {
  const { device, proc, rsExt, renderSetBindGroupCalls, computeSetBindGroupCalls } = createMockWgpuEnv();
  proc.buffers.set(1, device.createBuffer({ size: 16384, usage: BUF_USAGE_RW_UNIFORM }));
  proc.executeCommandBuffer(encodeCreateDynamicBgl(1, [
    { binding: 0, bufType: 0, hasDynamic: true },
    { binding: 1, bufType: 2, hasDynamic: true },
  ]));
  proc.executeCommandBuffer(encodePacket(OPCODES.CREATE_PIPELINE_LAYOUT, 28, (v, o) => {
    v.setUint32(o, 10, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 24, 1, true);
  }));
  proc.executeCommandBuffer(encodeCreateBg2(60, 1, [
    { binding: 0, bufferId: 1, offset: 0, size: 256 },
    { binding: 1, bufferId: 1, offset: 0, size: 256 },
  ]));

  proc.pipelines.set(9, device.createRenderPipeline({ layout: rsExt.pipelineLayouts.get(10) }));
  proc._pipelineMeta.set(9, { layoutId: 10, isV2: true, autoLayoutRemap: false, colorFormats: ['bgra8unorm'], depthFormat: null, sampleCount: 1 });
  proc.computePipelines.set(7, device.createComputePipeline({ layout: rsExt.pipelineLayouts.get(10) }));
  rsExt.computePipelineMeta.set(7, { layoutId: 10, autoLayoutRemap: false });

  let sanitizeCalls = 0;
  const origSanitize = rsExt._sanitizeExplicitDynamicOffsets.bind(rsExt);
  rsExt._sanitizeExplicitDynamicOffsets = (...args) => { sanitizeCalls += 1; return origSanitize(...args); };

  proc.executeCommandBuffer(encodeBeginSwapchainRenderPass());
  proc.executeCommandBuffer(encodePacket(OPCODES.SET_PIPELINE, 4, (v, o) => v.setUint32(o, 9, true)));
  const expectedOffsets = [];
  for (let i = 0; i < 20; i += 1) {
    const offs = [i * 256, (i + 1) * 256];
    expectedOffsets.push(offs);
    proc.executeCommandBuffer(encodeSbg2(0, 60, offs));
    proc.executeCommandBuffer(encodePacket(OPCODES.DRAW, 16, (v, o) => { v.setUint32(o, 3, true); v.setUint32(o + 4, 1, true); }));
  }
  proc.executeCommandBuffer(encodePacket(OPCODES.END_RENDER_PASS, 0));

  proc.executeCommandBuffer(encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 7, true)));
  for (let i = 0; i < 20; i += 1) {
    const offs = [i * 256, (i + 1) * 256];
    proc.executeCommandBuffer(encodeSbg2(0, 60, offs));
    proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => {
      v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true);
    }));
  }
  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

  assert.deepEqual(renderSetBindGroupCalls.map((c) => c.offs), expectedOffsets);
  assert.deepEqual(computeSetBindGroupCalls.map((c) => c.offs), expectedOffsets);
  assert.equal(proc._fastDynamicOffsetUpdates, 38, '19 render + 19 compute updates hit fast path');
  assert.equal(sanitizeCalls, 2, 'only the 2 first-binds invoke _sanitizeExplicitDynamicOffsets');
  assert.equal(rsExt.telemetry.dynamicOffsetClamps, 0);
  assert.equal(proc._validationErrorCount, 0);
  assert.equal(rsExt.stats.errors, 0);
  proc.destroy();

  // Classic Web Worker VM double-load idempotency across all modified modules
  const ctx = vm.createContext({ console, TextDecoder, TextEncoder });
  ctx.self = ctx; ctx.globalThis = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const base = path.basename(String(rel));
      vm.runInContext(readFileSync(path.join(WORKERS_DIR, base), 'utf8'), ctx, { filename: base });
    }
  };
  ctx.importScripts(
    './wgpu_enum_tables.js', './render_pass_packet_codec.js', './bind_group_packet_codec.js',
    './pipeline_packet_codec.js', './wgpu_pass_alias_helpers.js', './wgpu_pass_bindgroup_fastpath.js',
    './wgpu_pass_pipeline_compat_ops.js', './wgpu_pass_bindgroup_compat_ops.js',
    './wgpu_pass_present_flush_ops.js', './render_state_packets.js'
  );
  ctx.importScripts(
    './wgpu_pass_bindgroup_fastpath.js', './wgpu_pass_pipeline_compat_ops.js',
    './wgpu_pass_bindgroup_compat_ops.js', './wgpu_pass_present_flush_ops.js', './render_state_packets.js'
  );
  assert.equal(typeof ctx.PlayGta6WgpuPassBindGroupFastPath.tryFastUpdateDynamicOffsetsSetBindGroup2, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassBindGroupFastPath.areExplicitDynamicOffsetsValidFast, 'function');
  assert.equal(typeof ctx.PlayGta6RenderState.installRenderStatePackets, 'function');
});
