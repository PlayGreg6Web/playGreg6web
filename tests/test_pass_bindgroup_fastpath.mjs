// #2419: Unit & integration tests for bind-group identity/state gen split, exact SetBindGroup2
// rebind short-circuit, precomputed immutable bind-group alias summaries, single-pass immediate
// render bind-group read tracking, and BeginRenderPass double-rebuild elimination.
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

const fastPathMod = require('../web/workers/wgpu_pass_bindgroup_fastpath.js');
const aliasSummaryMod = require('../web/workers/wgpu_bindgroup_alias_summary.js');
const aliasHelpersMod = require('../web/workers/wgpu_pass_alias_helpers.js');
const aliasResolverMod = require('../web/workers/wgpu_pass_alias_resolver.js');
const { WgpuCommandProcessor, OPCODES } = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');

const BUFFER_USAGE_UNIFORM = 0x40;
const BUFFER_USAGE_STORAGE = 0x80;
const BUFFER_USAGE_COPY_SRC = 0x04;
const BUFFER_USAGE_COPY_DST = 0x08;
const TEXTURE_USAGE_TEXTURE_BINDING = 0x04;
const TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10;

function readWorkerSource(name) {
  return readFileSync(path.join(WORKERS_DIR, name), 'utf8');
}

function createWorkerVm() {
  const loaded = [];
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
    Float64Array,
    BigUint64Array,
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
    TextEncoder,
    TextDecoder,
    URL,
    performance,
    setTimeout,
    clearTimeout,
    postMessage() {},
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const base = path.basename(String(rel));
      loaded.push(base);
      vm.runInContext(readWorkerSource(base), ctx, { filename: base });
    }
  };
  return { ctx, loaded };
}

function encodePacket(opcode, payloadBytes, writePayload) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (writePayload) writePayload(view, 8);
  return new Uint8Array(buf);
}

function createBglPacket(layoutId, entries) {
  // CreateBindGroupLayout: 24B header + 24B per entry (u32 binding, u32 vis, u8 type, u8 subtype, u8 dim, u8 flags, ...)
  const bytes = 24 + entries.length * 24;
  return encodePacket(OPCODES.CREATE_BIND_GROUP_LAYOUT, bytes, (v, o) => {
    v.setUint32(o, layoutId, true);
    v.setUint32(o + 4, entries.length, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const eo = o + 24 + i * 24;
      v.setUint32(eo, e.binding, true);
      v.setUint32(eo + 4, e.visibility ?? 0x7, true);
      v.setUint8(eo + 8, e.entryType); // 0=buffer,1=sampler,2=texture,3=storageTexture
      v.setUint8(eo + 9, e.subType ?? 0); // buffer: 0=uniform,1=storage,2=read-only-storage
      v.setUint8(eo + 10, e.dimension ?? 0);
      v.setUint8(eo + 11, e.flags ?? 0); // bit0=hasDynamicOffset
      if (e.minBindingSize) v.setUint32(eo + 16, e.minBindingSize, true);
    }
  });
}

function createPipelineLayoutPacket(plId, bglIds) {
  const bytes = 24 + bglIds.length * 4;
  return encodePacket(OPCODES.CREATE_PIPELINE_LAYOUT, bytes, (v, o) => {
    v.setUint32(o, plId, true);
    v.setUint32(o + 4, bglIds.length, true);
    for (let i = 0; i < bglIds.length; i += 1) v.setUint32(o + 24 + i * 4, bglIds[i], true);
  });
}

function createBindGroup2Packet(bgId, layoutId, entries) {
  const bytes = 16 + entries.length * 48;
  return encodePacket(OPCODES.CREATE_BIND_GROUP2, bytes, (v, o) => {
    v.setUint32(o, bgId, true);
    v.setUint32(o + 4, layoutId, true);
    v.setUint32(o + 8, entries.length, true);
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      const eo = o + 16 + i * 48;
      v.setUint32(eo, e.binding, true);
      v.setUint32(eo + 4, e.type, true); // 0=buffer, 1=textureView, 2=sampler
      v.setUint32(eo + 8, e.resourceId, true);
      if (e.offset) v.setUint32(eo + 16, e.offset, true);
      if (e.size) v.setUint32(eo + 24, e.size, true);
    }
  });
}

function setBindGroup2Packet(groupIndex, bgId, offsets = []) {
  const bytes = 16 + offsets.length * 4;
  return encodePacket(OPCODES.SET_BIND_GROUP2, bytes, (v, o) => {
    v.setUint32(o, groupIndex, true);
    v.setUint32(o + 4, bgId, true);
    v.setUint32(o + 8, offsets.length, true);
    for (let i = 0; i < offsets.length; i += 1) v.setUint32(o + 16 + i * 4, offsets[i], true);
  });
}

function createMockProcessor(extraOpts = {}) {
  const passOps = [];
  let nextId = 1;
  const makePass = (kind) => ({
    kind,
    id: nextId++,
    setPipeline(p) { passOps.push({ op: 'setPipeline', kind, p }); },
    setBindGroup(slot, bg, dyn) {
      passOps.push({ op: 'setBindGroup', kind, slot, bg, dyn: dyn ? Array.from(dyn) : undefined });
    },
    draw(vc, ic, fv, fi) { passOps.push({ op: 'draw', kind, vc, ic, fv, fi }); },
    dispatchWorkgroups(x, y, z) { passOps.push({ op: 'dispatch', kind, x, y, z }); },
    end() { passOps.push({ op: 'end', kind }); },
  });
  const device = {
    features: new Set(),
    limits: { maxBindGroups: 4, minUniformBufferOffsetAlignment: 256, minStorageBufferOffsetAlignment: 256 },
    queue: { submit() {}, writeBuffer() {}, writeTexture() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer(desc) {
      return { kind: 'GPUBuffer', id: nextId++, size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
    },
    createTexture(desc) {
      const tex = {
        kind: 'GPUTexture', id: nextId++, desc, width: desc.size?.width || 4, height: desc.size?.height || 4,
        depthOrArrayLayers: desc.size?.depthOrArrayLayers || 1, mipLevelCount: desc.mipLevelCount || 1,
        sampleCount: desc.sampleCount || 1, format: desc.format || 'rgba8unorm', dimension: desc.dimension || '2d',
        usage: desc.usage || 0, destroyed: false,
        createView(vd) { return { kind: 'GPUTextureView', id: nextId++, texture: tex, format: (vd && vd.format) || tex.format, viewDesc: vd || null }; },
        destroy() { this.destroyed = true; },
      };
      return tex;
    },
    createSampler(desc) { return { kind: 'GPUSampler', id: nextId++, desc }; },
    createBindGroupLayout(desc) { return { kind: 'GPUBindGroupLayout', id: nextId++, entries: desc.entries || [] }; },
    createPipelineLayout(desc) { return { kind: 'GPUPipelineLayout', id: nextId++, bindGroupLayouts: desc.bindGroupLayouts || [] }; },
    createBindGroup(desc) { return { kind: 'GPUBindGroup', id: nextId++, desc, layout: desc.layout, destroyed: false }; },
    createShaderModule(desc) { return { kind: 'GPUShaderModule', id: nextId++, code: desc.code }; },
    createRenderPipeline(desc) { return { kind: 'GPURenderPipeline', id: nextId++, desc, destroyed: false }; },
    createComputePipeline(desc) { return { kind: 'GPUComputePipeline', id: nextId++, desc, destroyed: false }; },
    createCommandEncoder() {
      return {
        copyBufferToBuffer() {},
        copyTextureToTexture() {},
        beginRenderPass() { return makePass('render'); },
        beginComputePass() { return makePass('compute'); },
        finish() { return { kind: 'GPUCommandBuffer' }; },
      };
    },
  };
  const swapTex = device.createTexture({ size: { width: 128, height: 128 }, format: 'bgra8unorm', usage: TEXTURE_USAGE_RENDER_ATTACHMENT });
  const ctx = { getCurrentTexture: () => swapTex, canvas: { width: 128, height: 128 } };
  const proc = new WgpuCommandProcessor(device, ctx, {
    enableShaderFallback: false,
    enableAsyncPipelines: false,
    requireNonBlackFrame: false,
    logger: null,
    ...extraOpts,
  });
  const rsExt = installRenderStatePackets(proc, { elideRedundantState: extraOpts.elideRedundantState !== false });
  return { proc, rsExt, device, passOps };
}

test('UMD dual compatibility: classic Web Worker importScripts & Node CJS parity for both new modules', () => {
  const esRe = /^\s*(import\s+[\s{*]|export\s+(default|const|let|var|function|class|\{))/m;
  for (const [file, key, cjs] of [
    ['wgpu_pass_bindgroup_fastpath.js', 'PlayGta6WgpuPassBindGroupFastPath', fastPathMod],
    ['wgpu_bindgroup_alias_summary.js', 'PlayGta6WgpuBindGroupAliasSummary', aliasSummaryMod],
  ]) {
    const src = readWorkerSource(file);
    assert.equal(esRe.test(src), false, `${file} must have zero ES module syntax`);
    const lines = src.split(/\r?\n/).length;
    assert.ok(lines <= 350, `${file} must stay compact, got ${lines} lines`);

    const { ctx } = createWorkerVm();
    const before = new Set(Object.keys(ctx));
    ctx.importScripts(`./${file}`);
    ctx.importScripts(`./${file}`); // double-load idempotent
    const added = Object.keys(ctx).filter((k) => !before.has(k));
    assert.deepEqual(added, [key], `${file} must register only globalThis.${key}`);
    assert.equal(Object.isFrozen(ctx[key]), true, `${file} API must be frozen`);
    assert.deepEqual(Object.keys(ctx[key]).sort(), Object.keys(cjs).sort());
  }

  // Full wgpu_worker.js classic Worker VM auto-loads both modules via importScripts.
  const { ctx, loaded } = createWorkerVm();
  ctx.importScripts('./wgpu_worker.js');
  assert.ok(loaded.includes('wgpu_bindgroup_alias_summary.js'));
  assert.ok(loaded.includes('wgpu_pass_bindgroup_fastpath.js'));
  assert.ok(ctx.PlayGta6WgpuBindGroupAliasSummary);
  assert.ok(ctx.PlayGta6WgpuPassBindGroupFastPath);
});

test('CreateBindGroup2 attaches precomputed immutable alias summary; buffer-only groups skip O(N) & O(N^2) scans', () => {
  const { proc, rsExt, device } = createMockProcessor();
  const bufRO = device.createBuffer({ size: 1024, usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST });
  const bufRW = device.createBuffer({ size: 1024, usage: BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST });
  const texRO = device.createTexture({ size: { width: 16, height: 16 }, format: 'rgba8unorm', usage: TEXTURE_USAGE_TEXTURE_BINDING });
  proc.buffers.set(10, bufRO);
  proc.buffers.set(11, bufRW);
  proc.textures.set(20, texRO);
  proc.textureViews.set(20, texRO.createView());

  // Layout 1: uniform buffer only (dynamic offset)
  proc.executeCommandBuffer(createBglPacket(1, [{ binding: 0, entryType: 0, subType: 0, flags: 1 }]));
  proc.executeCommandBuffer(createBindGroup2Packet(100, 1, [{ binding: 0, type: 0, resourceId: 10, size: 256 }]));

  const desc100 = rsExt.bindGroupDescriptors.get(100);
  assert.ok(desc100 && desc100._aliasSummary, 'CreateBindGroup2 must attach _aliasSummary');
  assert.equal(desc100.hasWritableResource, false);
  assert.equal(desc100.hasWritableBuffer, false);
  assert.equal(desc100.hasWritableTexture, false);
  assert.equal(desc100.texEntryIndices.length, 0);
  assert.equal(Object.isFrozen(desc100._aliasSummary), true);
  assert.equal(Object.isFrozen(desc100.texEntryIndices), true);

  // Layout 2: uniform buffer + sampled texture
  proc.executeCommandBuffer(createBglPacket(2, [
    { binding: 0, entryType: 0, subType: 0 },
    { binding: 1, entryType: 2, subType: 0 },
  ]));
  proc.executeCommandBuffer(createBindGroup2Packet(101, 2, [
    { binding: 0, type: 0, resourceId: 10, size: 256 },
    { binding: 1, type: 1, resourceId: 20 },
  ]));
  const desc101 = rsExt.bindGroupDescriptors.get(101);
  assert.equal(desc101.hasWritableResource, false);
  assert.deepEqual(Array.from(desc101.texEntryIndices), [1]);

  // Layout 3: writable storage buffer
  proc.executeCommandBuffer(createBglPacket(3, [{ binding: 0, entryType: 0, subType: 1 }]));
  proc.executeCommandBuffer(createBindGroup2Packet(102, 3, [{ binding: 0, type: 0, resourceId: 11, size: 256 }]));
  const desc102 = rsExt.bindGroupDescriptors.get(102);
  assert.equal(desc102.hasWritableResource, true);
  assert.equal(desc102.hasWritableBuffer, true);
  assert.equal(desc102.hasWritableTexture, false);

  // canEmitRenderBindGroupImmediately + recordSingleBindGroupReadUsages single-pass handoff:
  const ps = proc._presentState;
  ps.deferredRenderBindGroupsMask = 0;
  ps.renderPassWriteTex.clear();
  ps.renderPassWriteBuf.clear();
  ps.renderPassReadTex.clear();
  ps.renderPassReadBuf.clear();
  ps.activeRenderPassAttachments.length = 0;

  // Buffer-only group returns true in O(1) without touching textures map.
  let texLookups = 0;
  const origGet = proc.textures.get.bind(proc.textures);
  proc.textures.get = (k) => { texLookups += 1; return origGet(k); };
  assert.equal(aliasHelpersMod.canEmitRenderBindGroupImmediately(proc, ps, desc100, 100), true);
  aliasHelpersMod.recordSingleBindGroupReadUsages(proc, ps, desc100, 100);
  assert.equal(texLookups, 0);
  assert.equal(ps.renderPassReadBuf.has(bufRO), true);

  // Texture + buffer group: single pass over texEntryIndices populates readTex without double scan
  // (simulate real browser GPUTextureView without .texture property so proc.textures.get(id) is used).
  desc101.entries[1].textureObj = null;
  desc101.entries[1].texture = null;
  desc101.entries[1].boundResource = {};
  desc101.entries[1].resource = {};
  desc101.entries[1].textureId = 20;
  assert.equal(aliasHelpersMod.canEmitRenderBindGroupImmediately(proc, ps, desc101, 101), true);
  assert.equal(texLookups, 1, 'canEmitRenderBindGroupImmediately resolves texture once');
  aliasHelpersMod.recordSingleBindGroupReadUsages(proc, ps, desc101, 101);
  assert.equal(texLookups, 1, 'recordSingleBindGroupReadUsages reuses immediate scratch without second lookup');
  assert.equal(ps.renderPassReadTex.has(texRO), true);
  assert.equal(ps.renderPassReadTex.has(20), true);
  proc.textures.get = origGet;

  // PassAliasResolver fast-path skips O(N^2) scan in O(1) when no active group has writable resources.
  const resolver = new aliasResolverMod.PassAliasResolver(device);
  const enc = device.createCommandEncoder();
  assert.equal(resolver.resolvePassAliases(enc, [desc100, desc101], null, null), null);
  assert.equal(resolver.getStats().fastPathHits, 1);
  // hasRenderAttachmentTextureConflict skips buffer-only desc100 in O(1) and detects texRO on desc101.
  const att = { texture: texRO, textureId: 20, isColor: true, baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 };
  assert.equal(aliasResolverMod.hasRenderAttachmentTextureConflict([desc100], [att]), false);
  assert.equal(aliasResolverMod.hasRenderAttachmentTextureConflict([desc100, desc101], [att]), true);
});

test('SetBindGroup2 preserves self-serving _wgpuMeta === cmd and exact rebind short-circuits with zero Map lookups', () => {
  const { proc, rsExt, device, passOps } = createMockProcessor();
  const buf = device.createBuffer({ size: 2048, usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST });
  proc.buffers.set(1, buf);
  proc.executeCommandBuffer(createBglPacket(1, [{ binding: 0, entryType: 0, subType: 0, flags: 1 }]));
  proc.executeCommandBuffer(createPipelineLayoutPacket(10, [1]));
  proc.executeCommandBuffer(createBindGroup2Packet(50, 1, [{ binding: 0, type: 0, resourceId: 1, size: 256 }]));

  const cPipe = device.createComputePipeline({ layout: rsExt.pipelineLayouts.get(10) });
  proc.computePipelines.set(7, cPipe);
  rsExt.computePipelineMeta.set(7, { layoutId: 10, autoLayoutRemap: false });

  // Issue SetComputePipeline + two identical SetBindGroup2 + Dispatch + identical SetBindGroup2 + Dispatch
  proc.executeCommandBuffer(encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 7, true)));
  proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [256]));
  const pushedSbg = proc._passCommands[proc._passCommands.length - 1];
  assert.strictEqual(pushedSbg._wgpuMeta, pushedSbg, 'dispatchExtensionPacket must not overwrite SetBindGroup2Command._wgpuMeta');
  assert.equal(proc._setBindGroup2MetaPoolUsed, 0, 'no extra pooled meta object allocated for SetBindGroup2Command');

  proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [256])); // exact duplicate before dispatch
  proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
  proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [256])); // exact duplicate after dispatch
  proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 2, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));

  let metaGetCount = 0;
  const origMetaGet = proc._bindGroupMeta.get.bind(proc._bindGroupMeta);
  proc._bindGroupMeta.get = (k) => { metaGetCount += 1; return origMetaGet(k); };
  let verifyCalls = 0;
  const origVerify = proc._passDispatch._verifyComputePassBindGroupsBeforeDispatch;
  proc._passDispatch._verifyComputePassBindGroupsBeforeDispatch = function (...args) {
    verifyCalls += 1;
    return origVerify.apply(this, args);
  };

  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

  const setBgOps = passOps.filter((op) => op.op === 'setBindGroup');
  assert.equal(setBgOps.length, 1, 'exact duplicate SetBindGroup2 calls emit only one pass.setBindGroup');
  assert.equal(rsExt.getTelemetry().elidedBindGroupSets, 2, 'telemetry elidedBindGroupSets matches exact elisions');
  assert.equal(proc._presentState.exactBindGroupShortCircuits, 2, 'exact rebind short-circuit fired twice');
  assert.equal(metaGetCount, 1, 'short-circuited SetBindGroup2 calls perform zero _bindGroupMeta.get lookups');
  assert.equal(verifyCalls, 1, 'compute dispatch watermark survives exact duplicate SetBindGroup2');
});

test('dynamic-offset-only SetBindGroup2 preserves identity watermark when aliasMask === 0, and invalidates when aliasMask !== 0', () => {
  // Case 1: Alias-free compute pass (uniform buf 1 on group 0, storage buf 2 on group 1 -> aliasMask === 0).
  {
    const { proc, rsExt, device, passOps } = createMockProcessor();
    const buf1 = device.createBuffer({ size: 4096, usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST });
    const buf2 = device.createBuffer({ size: 4096, usage: BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_DST });
    proc.buffers.set(1, buf1);
    proc.buffers.set(2, buf2);
    proc.executeCommandBuffer(createBglPacket(1, [{ binding: 0, entryType: 0, subType: 0, flags: 1 }]));
    proc.executeCommandBuffer(createBglPacket(2, [{ binding: 0, entryType: 0, subType: 1 }]));
    proc.executeCommandBuffer(createPipelineLayoutPacket(10, [1, 2]));
    proc.executeCommandBuffer(createBindGroup2Packet(50, 1, [{ binding: 0, type: 0, resourceId: 1, size: 256 }]));
    proc.executeCommandBuffer(createBindGroup2Packet(51, 2, [{ binding: 0, type: 0, resourceId: 2, size: 256 }]));

    const cPipe = device.createComputePipeline({ layout: rsExt.pipelineLayouts.get(10) });
    proc.computePipelines.set(7, cPipe);
    rsExt.computePipelineMeta.set(7, { layoutId: 10, autoLayoutRemap: false });

    let verifyCalls = 0;
    const origVerify = proc._passDispatch._verifyComputePassBindGroupsBeforeDispatch;
    proc._passDispatch._verifyComputePassBindGroupsBeforeDispatch = function (...args) {
      verifyCalls += 1;
      return origVerify.apply(this, args);
    };

    proc.executeCommandBuffer(encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 7, true)));
    proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [0]));
    proc.executeCommandBuffer(setBindGroup2Packet(1, 51, []));
    proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
    // Dynamic-offset-only update on group 0 (0 -> 256 -> 512):
    proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [256]));
    proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
    proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [512]));
    proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
    proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

    assert.equal(verifyCalls, 1, 'dynamic-offset-only updates with aliasMask===0 keep compute dispatch watermark valid');
    const bg0Calls = passOps.filter((op) => op.op === 'setBindGroup' && op.slot === 0);
    assert.deepEqual(bg0Calls.map((c) => c.dyn), [[0], [256], [512]], 'all three dynamic offsets were issued to GPU');
  }

  // Case 2: Aliased compute pass (same buffer 1 in group 0 read-only AND group 1 writable -> aliasMask === 1).
  {
    const { proc, rsExt, device } = createMockProcessor();
    const sharedBuf = device.createBuffer({ size: 4096, usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_STORAGE | BUFFER_USAGE_COPY_SRC | BUFFER_USAGE_COPY_DST });
    proc.buffers.set(1, sharedBuf);
    proc.executeCommandBuffer(createBglPacket(1, [{ binding: 0, entryType: 0, subType: 0, flags: 1 }]));
    proc.executeCommandBuffer(createBglPacket(2, [{ binding: 0, entryType: 0, subType: 1 }]));
    proc.executeCommandBuffer(createPipelineLayoutPacket(10, [1, 2]));
    proc.executeCommandBuffer(createBindGroup2Packet(50, 1, [{ binding: 0, type: 0, resourceId: 1, size: 256 }]));
    proc.executeCommandBuffer(createBindGroup2Packet(51, 2, [{ binding: 0, type: 0, resourceId: 1, offset: 1024, size: 256 }]));

    const cPipe = device.createComputePipeline({ layout: rsExt.pipelineLayouts.get(10) });
    proc.computePipelines.set(7, cPipe);
    rsExt.computePipelineMeta.set(7, { layoutId: 10, autoLayoutRemap: false });

    let verifyCalls = 0;
    const origVerify = proc._passDispatch._verifyComputePassBindGroupsBeforeDispatch;
    proc._passDispatch._verifyComputePassBindGroupsBeforeDispatch = function (...args) {
      verifyCalls += 1;
      return origVerify.apply(this, args);
    };

    proc.executeCommandBuffer(encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 7, true)));
    proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [0]));
    proc.executeCommandBuffer(setBindGroup2Packet(1, 51, []));
    proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
    proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [1024])); // now overlaps writable range!
    proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
    proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

    assert.equal(verifyCalls, 2, 'dynamic-offset-only update MUST re-validate when aliasMask !== 0');
  }
});

test('render draw watermark survives dynamic-offset-only SetBindGroup2 on alias-free pass and skips redundant BeginRenderPass rebuild', () => {
  const { proc, rsExt, device, passOps } = createMockProcessor();
  const buf = device.createBuffer({ size: 4096, usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST });
  proc.buffers.set(1, buf);
  const rt = device.createTexture({ size: { width: 64, height: 64 }, format: 'rgba8unorm', usage: TEXTURE_USAGE_RENDER_ATTACHMENT });
  proc.textures.set(30, rt);
  proc.textureViews.set(30, rt.createView());
  rsExt.textureMeta.set(30, { width: 64, height: 64, format: 'rgba8unorm', usage: TEXTURE_USAGE_RENDER_ATTACHMENT, sampleCount: 1, mipLevelCount: 1, depthOrArrayLayers: 1, dimension: '2d' });

  proc.executeCommandBuffer(createBglPacket(1, [{ binding: 0, entryType: 0, subType: 0, flags: 1 }]));
  proc.executeCommandBuffer(createPipelineLayoutPacket(10, [1]));
  proc.executeCommandBuffer(createBindGroup2Packet(50, 1, [{ binding: 0, type: 0, resourceId: 1, size: 256 }]));

  const rPipe = device.createRenderPipeline({ layout: rsExt.pipelineLayouts.get(10) });
  proc.pipelines.set(5, rPipe);
  proc._pipelineMeta.set(5, { layoutId: 10, colorFormats: ['rgba8unorm'], depthFormat: null, sampleCount: 1, expectsGroup0: true });

  // Count how many times _ensureExplicitLayoutGroupsCompatible runs across 3 draws with changing dynamic offsets.
  let compatChecks = 0;
  const origCompat = proc._passDispatch._ensureExplicitLayoutGroupsCompatible;
  proc._passDispatch._ensureExplicitLayoutGroupsCompatible = function (...args) {
    compatChecks += 1;
    return origCompat.apply(this, args);
  };
  let updatePassFromDescCalls = 0;
  const origUpdateFromDesc = proc._passDispatch._updatePassFormatsFromDescriptor;
  proc._passDispatch._updatePassFormatsFromDescriptor = function (...args) {
    updatePassFromDescCalls += 1;
    return origUpdateFromDesc.apply(this, args);
  };

  const BEGIN_RENDER_PASS_BYTES = 368; // 8B header + 8 * 40B color + 40B depthStencil
  const beginRpPkt = encodePacket(OPCODES.BEGIN_RENDER_PASS, BEGIN_RENDER_PASS_BYTES, (v, o) => {
    v.setUint32(o, 1, true); // colorCount = 1
    const co = o + 8;
    v.setUint32(co, 30, true); // textureId = 30
    v.setUint8(co + 4, 2); // loadOp = clear
    v.setUint8(co + 5, 1); // storeOp = store
  });

  proc.executeCommandBuffer(beginRpPkt);
  proc.executeCommandBuffer(encodePacket(OPCODES.SET_PIPELINE, 4, (v, o) => v.setUint32(o, 5, true)));
  proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [0]));
  proc.executeCommandBuffer(encodePacket(OPCODES.DRAW, 16, (v, o) => { v.setUint32(o, 3, true); v.setUint32(o + 4, 1, true); }));
  proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [256]));
  proc.executeCommandBuffer(encodePacket(OPCODES.DRAW, 16, (v, o) => { v.setUint32(o, 3, true); v.setUint32(o + 4, 1, true); }));
  proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [512]));
  proc.executeCommandBuffer(encodePacket(OPCODES.DRAW, 16, (v, o) => { v.setUint32(o, 3, true); v.setUint32(o + 4, 1, true); }));
  proc.executeCommandBuffer(encodePacket(OPCODES.END_RENDER_PASS, 0));
  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

  assert.equal(updatePassFromDescCalls, 1, 'BeginRenderPass populates formats once');
  assert.equal(compatChecks, 1, 'render draw watermark survives dynamic-offset-only SetBindGroup2 updates');
  const draws = passOps.filter((op) => op.op === 'draw');
  assert.equal(draws.length, 3);
  const bg0Calls = passOps.filter((op) => op.op === 'setBindGroup' && op.slot === 0);
  assert.deepEqual(bg0Calls.map((c) => c.dyn), [[0], [256], [512]]);
});

test('elideRedundantState=false disables exact SetBindGroup2 short-circuit', () => {
  const { proc, rsExt, device, passOps } = createMockProcessor({ elideRedundantState: false });
  const buf = device.createBuffer({ size: 1024, usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST });
  proc.buffers.set(1, buf);
  proc.executeCommandBuffer(createBglPacket(1, [{ binding: 0, entryType: 0, subType: 0, flags: 1 }]));
  proc.executeCommandBuffer(createPipelineLayoutPacket(10, [1]));
  proc.executeCommandBuffer(createBindGroup2Packet(50, 1, [{ binding: 0, type: 0, resourceId: 1, size: 256 }]));

  const cPipe = device.createComputePipeline({ layout: rsExt.pipelineLayouts.get(10) });
  proc.computePipelines.set(7, cPipe);
  rsExt.computePipelineMeta.set(7, { layoutId: 10, autoLayoutRemap: false });

  proc.executeCommandBuffer(encodePacket(OPCODES.SET_COMPUTE_PIPELINE, 4, (v, o) => v.setUint32(o, 7, true)));
  proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [256]));
  proc.executeCommandBuffer(setBindGroup2Packet(0, 50, [256]));
  proc.executeCommandBuffer(encodePacket(OPCODES.DISPATCH_COMPUTE, 12, (v, o) => { v.setUint32(o, 1, true); v.setUint32(o + 4, 1, true); v.setUint32(o + 8, 1, true); }));
  proc.executeCommandBuffer(encodePacket(OPCODES.PRESENT, 0));

  const setBgOps = passOps.filter((op) => op.op === 'setBindGroup');
  assert.equal(setBgOps.length, 2, 'elideRedundantState=false must still issue every pass.setBindGroup');
  assert.equal(proc._presentState.exactBindGroupShortCircuits || 0, 0);
});
