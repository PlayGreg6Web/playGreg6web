import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const workersDir = path.join(repoRoot, 'web/workers');
const require = createRequire(import.meta.url);

const drawPassStateMod = require('../web/workers/draw_pass_state.js');
const drawMeshIndirectMod = require('../web/workers/draw_mesh_indirect.js');
const drawExecutorMod = require('../web/workers/draw_executor.js');
const indirectDrawMod = require('../web/workers/indirect_draw.js');
const bindGroupCacheMod = require('../web/workers/bind_group_cache.js');

const DRAW_PASS_STATE_PATH = path.join(workersDir, 'draw_pass_state.js');
const DRAW_MESH_INDIRECT_PATH = path.join(workersDir, 'draw_mesh_indirect.js');
const DRAW_EXECUTOR_PATH = path.join(workersDir, 'draw_executor.js');

const {
  DrawPassState,
  createDrawPassState,
  MAX_FAST_VB_SLOTS,
  MAX_FAST_BG_SLOTS,
  MAX_FAST_DYN_OFFSETS,
  IB_STATUS_INVALID,
  IB_STATUS_INVALID_RANGE,
  IB_STATUS_EMITTED,
  IB_STATUS_ELIDED,
  BIND_STATUS_ELIDED,
  BIND_STATUS_EMITTED,
  dynamicOffsetsRangeEqual,
  copyDynamicOffsetsRangeInto,
  normalizeViewportArgsInto,
  normalizeScissorRectArgsInto,
  normalizeBlendConstantArgsInto,
  normalizeStencilReference,
  createDrawResultObject,
  resetDrawResultInPlace,
  computeStateElisionHitRate,
} = drawPassStateMod;

const {
  FALLBACK_PROFILE,
  TEXTURED_QUAD_VERTEX_STRIDE,
  FRAME1_CBV_MIN_BYTES,
  I32_MIN,
  I32_MAX,
  INDIRECT_STATUS_INVALID,
  INDIRECT_STATUS_INVALID_RANGE,
  INDIRECT_STATUS_OK,
  BUFFER_USAGE,
  FALLBACK_VERTEX_LAYOUT_24B,
  FRAME1_SPLASH_VERTEX_LAYOUT_24B,
  normalizeProfileName,
  toNonNegativeInt,
  normalizeSignedBaseVertex,
  fnv1a64Hex,
  expandRectListVertices24B,
  selectFallbackShaderProfile,
  validateIndirectBufferStatus,
  isValidIndirectBuffer,
  validateComputeIndirectBufferStatus,
  isValidCbvBinding,
  isValidVertexBufferParts,
  isValidTextureOrView,
  isValidSampler,
  unwrapSampler,
  buildTextureViewDescriptorKey,
  hasAlphaBlendDescriptor,
} = drawMeshIndirectMod;

const { DrawExecutor } = drawExecutorMod;

function createClassicWorkerVm(extraGlobals = {}) {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    performance,
    Date,
    Float32Array,
    Float64Array,
    Uint32Array,
    Uint16Array,
    Uint8Array,
    Int32Array,
    ArrayBuffer,
    DataView,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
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
    ...extraGlobals,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  return sandbox;
}

function runScriptInVm(sandbox, filePath) {
  const src = fs.readFileSync(filePath, 'utf8');
  vm.runInContext(src, sandbox, { filename: filePath });
}

function createMockPass(label = 'pass') {
  const calls = {
    setPipeline: [],
    setBindGroup: [],
    setVertexBuffer: [],
    setIndexBuffer: [],
    setViewport: [],
    setScissorRect: [],
    setBlendConstant: [],
    setStencilReference: [],
    draw: [],
    drawIndexed: [],
    drawIndirect: [],
    drawIndexedIndirect: [],
    dispatchWorkgroups: [],
    dispatchWorkgroupsIndirect: [],
    ended: 0,
  };
  const pass = {
    label,
    calls,
    setPipeline(p) {
      calls.setPipeline.push(p);
    },
    setBindGroup(slot, bg, dyn, start, len) {
      calls.setBindGroup.push({
        slot,
        bg,
        dyn: dyn ? Array.from(dyn) : null,
        start,
        len,
      });
    },
    setVertexBuffer(slot, buf, offset, size) {
      calls.setVertexBuffer.push({ slot, buf, offset, size });
    },
    setIndexBuffer(buf, format, offset, size) {
      calls.setIndexBuffer.push({ buf, format, offset, size });
    },
    setViewport(x, y, w, h, minD, maxD) {
      calls.setViewport.push({ x, y, w, h, minD, maxD });
    },
    setScissorRect(x, y, w, h) {
      calls.setScissorRect.push({ x, y, w, h });
    },
    setBlendConstant(c) {
      calls.setBlendConstant.push({ r: c.r, g: c.g, b: c.b, a: c.a });
    },
    setStencilReference(ref) {
      calls.setStencilReference.push(ref);
    },
    draw(vc, ic, fv, fi) {
      calls.draw.push({ vc, ic, fv, fi });
    },
    drawIndexed(ic, inst, fi, bv, finst) {
      calls.drawIndexed.push({ ic, inst, fi, bv, finst });
    },
    drawIndirect(buf, off) {
      calls.drawIndirect.push({ buf, off });
    },
    drawIndexedIndirect(buf, off) {
      calls.drawIndexedIndirect.push({ buf, off });
    },
    dispatchWorkgroups(x, y, z) {
      calls.dispatchWorkgroups.push({ x, y, z });
    },
    dispatchWorkgroupsIndirect(buf, off) {
      calls.dispatchWorkgroupsIndirect.push({ buf, off });
    },
    end() {
      calls.ended += 1;
    },
  };
  return pass;
}

function createMockDevice({ indirectFirstInstance = false } = {}) {
  const features = new Set(indirectFirstInstance ? ['indirect-first-instance'] : []);
  let nextId = 1;
  const created = {
    buffers: [],
    bindGroups: [],
    shaderModules: [],
    computePipelines: [],
    renderPipelines: [],
  };
  const device = {
    features,
    limits: { maxComputeWorkgroupsPerDimension: 65535 },
    queue: {
      writeBuffer() {},
      writeTexture() {},
    },
    createBuffer(desc) {
      const b = { id: nextId++, label: desc.label || 'buf', size: desc.size, usage: desc.usage, destroyed: false, destroy() { this.destroyed = true; } };
      created.buffers.push(b);
      return b;
    },
    createShaderModule(desc) {
      const m = { id: nextId++, code: desc.code, label: desc.label };
      created.shaderModules.push(m);
      return m;
    },
    createComputePipeline(desc) {
      const p = {
        id: nextId++,
        label: desc.label || 'compute',
        getBindGroupLayout(idx) {
          return { id: `bgl:${p.id}:${idx}` };
        },
      };
      created.computePipelines.push(p);
      return p;
    },
    createRenderPipeline(desc) {
      const p = {
        id: nextId++,
        label: desc.label || 'render',
        getBindGroupLayout(idx) {
          return { id: `bgl:${p.id}:${idx}` };
        },
      };
      created.renderPipelines.push(p);
      return p;
    },
    createBindGroup(desc) {
      const bg = { id: nextId++, kind: 'GPUBindGroup', label: desc.label, layout: desc.layout, entries: desc.entries, destroyed: false };
      created.bindGroups.push(bg);
      return bg;
    },
  };
  return { device, created };
}

test('UMD dual loading: draw_pass_state.js and draw_mesh_indirect.js load standalone in Node and classic Worker VMs with double importScripts safety and zero global leaks', () => {
  assert.strictEqual(globalThis.PlayGta6DrawPassState, drawPassStateMod);
  assert.strictEqual(globalThis.PlayGta6DrawMeshIndirect, drawMeshIndirectMod);
  assert.strictEqual(globalThis.PlayGta6DrawExecutor, drawExecutorMod);

  // Zero ES module syntax in all three worker scripts
  for (const filePath of [DRAW_PASS_STATE_PATH, DRAW_MESH_INDIRECT_PATH, DRAW_EXECUTOR_PATH]) {
    const src = fs.readFileSync(filePath, 'utf8');
    assert.ok(!/^\s*(import|export)\b/m.test(src), `${path.basename(filePath)} must not use ES module syntax`);
  }

  // 1. Standalone classic Worker VM for draw_pass_state.js (no require, no importScripts)
  const passVm = createClassicWorkerVm();
  runScriptInVm(passVm, DRAW_PASS_STATE_PATH);
  assert.ok(passVm.PlayGta6DrawPassState, 'expected globalThis.PlayGta6DrawPassState');
  assert.equal(typeof passVm.PlayGta6DrawPassState.DrawPassState, 'function');
  assert.equal(typeof passVm.PlayGta6DrawPassState.createDrawPassState, 'function');
  assert.equal(typeof passVm.PlayGta6DrawPassState.bindPipelineOnPass, 'function');
  assert.equal(typeof passVm.PlayGta6DrawPassState.dynamicOffsetsRangeEqual, 'function');
  assert.equal(typeof passVm.PlayGta6DrawPassState.clearBoundBindGroups, 'function');
  // Zero leaked internal identifiers
  assert.equal(passVm.MAX_FAST_VB_SLOTS, undefined);
  assert.equal(passVm.DrawPassState, undefined);
  assert.equal(passVm.bindPipelineOnPass, undefined);
  assert.equal(passVm.dynamicOffsetsRangeEqual, undefined);
  // Double-load safety
  assert.doesNotThrow(() => runScriptInVm(passVm, DRAW_PASS_STATE_PATH));
  assert.doesNotThrow(() => {
    vm.runInContext('const MAX_FAST_VB_SLOTS = 1; class DrawPassState {} function bindPipelineOnPass() {}', passVm);
  });

  // 2. Standalone classic Worker VM for draw_mesh_indirect.js (no require, no importScripts)
  const meshVm = createClassicWorkerVm();
  runScriptInVm(meshVm, DRAW_MESH_INDIRECT_PATH);
  assert.ok(meshVm.PlayGta6DrawMeshIndirect, 'expected globalThis.PlayGta6DrawMeshIndirect');
  assert.equal(typeof meshVm.PlayGta6DrawMeshIndirect.executeMeshComputeDraw, 'function');
  assert.equal(typeof meshVm.PlayGta6DrawMeshIndirect.executeMultiPassInstancedDraw, 'function');
  assert.equal(typeof meshVm.PlayGta6DrawMeshIndirect.clampIndirectArgs, 'function');
  assert.equal(typeof meshVm.PlayGta6DrawMeshIndirect.selectFallbackShaderProfile, 'function');
  assert.equal(typeof meshVm.PlayGta6DrawMeshIndirect.expandRectListVertices24B, 'function');
  // Zero leaked internal identifiers
  assert.equal(meshVm.FALLBACK_PROFILE, undefined);
  assert.equal(meshVm.selectFallbackShaderProfile, undefined);
  assert.equal(meshVm.executeMeshComputeDraw, undefined);
  // Double-load safety
  assert.doesNotThrow(() => runScriptInVm(meshVm, DRAW_MESH_INDIRECT_PATH));
  assert.doesNotThrow(() => {
    vm.runInContext('const FALLBACK_PROFILE = {}; function selectFallbackShaderProfile() {}', meshVm);
  });

  // 3. Combined classic Worker VM loading draw_executor.js via real importScripts (including double importScripts)
  const imported = [];
  const combinedVm = createClassicWorkerVm();
  combinedVm.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const resolved = path.resolve(workersDir, rel);
      runScriptInVm(combinedVm, resolved);
    }
  };
  runScriptInVm(combinedVm, DRAW_EXECUTOR_PATH);

  assert.ok(imported.includes('./draw_pass_state.js'), 'draw_executor.js must auto-load ./draw_pass_state.js');
  assert.ok(imported.includes('./draw_mesh_indirect.js'), 'draw_executor.js must auto-load ./draw_mesh_indirect.js');
  assert.ok(combinedVm.PlayGta6DrawPassState);
  assert.ok(combinedVm.PlayGta6DrawMeshIndirect);
  assert.ok(combinedVm.PlayGta6DrawExecutor);

  // Exact === identity inside classic Worker VM
  assert.strictEqual(
    combinedVm.PlayGta6DrawExecutor.FALLBACK_PROFILE,
    combinedVm.PlayGta6DrawMeshIndirect.FALLBACK_PROFILE
  );
  assert.strictEqual(
    combinedVm.PlayGta6DrawExecutor.TEXTURED_QUAD_VERTEX_STRIDE,
    combinedVm.PlayGta6DrawMeshIndirect.TEXTURED_QUAD_VERTEX_STRIDE
  );
  assert.strictEqual(
    combinedVm.PlayGta6DrawExecutor.FRAME1_CBV_MIN_BYTES,
    combinedVm.PlayGta6DrawMeshIndirect.FRAME1_CBV_MIN_BYTES
  );
  assert.strictEqual(
    combinedVm.PlayGta6DrawExecutor.FALLBACK_VERTEX_LAYOUT_24B,
    combinedVm.PlayGta6DrawMeshIndirect.FALLBACK_VERTEX_LAYOUT_24B
  );
  assert.strictEqual(
    combinedVm.PlayGta6DrawExecutor.FRAME1_SPLASH_VERTEX_LAYOUT_24B,
    combinedVm.PlayGta6DrawMeshIndirect.FRAME1_SPLASH_VERTEX_LAYOUT_24B
  );
  assert.strictEqual(
    combinedVm.PlayGta6DrawExecutor.expandRectListVertices24B,
    combinedVm.PlayGta6DrawMeshIndirect.expandRectListVertices24B
  );
  assert.strictEqual(
    combinedVm.PlayGta6DrawExecutor.selectFallbackShaderProfile,
    combinedVm.PlayGta6DrawMeshIndirect.selectFallbackShaderProfile
  );

  // Double importScripts of all three modules must succeed without re-declaring globals
  const countBefore = imported.length;
  assert.doesNotThrow(() => {
    combinedVm.importScripts('./draw_pass_state.js', './draw_mesh_indirect.js', './draw_executor.js');
  });
  assert.equal(imported.length, countBefore + 3);
  // Preloaded globals are reused on second draw_executor.js load (no extra nested importScripts)
  assert.ok(combinedVm.PlayGta6DrawExecutor.DrawExecutor);
});

test('Exact Node CommonJS === export identity between draw_executor.js and extracted modules', () => {
  const sharedExports = [
    'FALLBACK_PROFILE',
    'TEXTURED_QUAD_VERTEX_STRIDE',
    'FRAME1_CBV_MIN_BYTES',
    'FALLBACK_VERTEX_LAYOUT_24B',
    'FRAME1_SPLASH_VERTEX_LAYOUT_24B',
    'expandRectListVertices24B',
    'selectFallbackShaderProfile',
  ];

  for (const name of sharedExports) {
    assert.strictEqual(
      drawExecutorMod[name],
      drawMeshIndirectMod[name],
      `drawExecutorMod.${name} must be === drawMeshIndirectMod.${name}`
    );
  }

  assert.strictEqual(DrawExecutor.selectFallbackShaderProfile, selectFallbackShaderProfile);
  assert.strictEqual(DrawExecutor.expandRectListVertices24B, expandRectListVertices24B);

  // Verify draw_executor.js has genuinely been reduced well below the 5k-line mark
  const executorLineCount = fs.readFileSync(DRAW_EXECUTOR_PATH, 'utf8').split(/\r?\n/).length;
  assert.ok(
    executorLineCount < 5000,
    `Expected draw_executor.js to be < 5000 lines after extraction, got ${executorLineCount}`
  );
});

test('draw_pass_state.js standalone DrawPassState: O(1) slot elision, dynamic-offset range checks, pipeline-switch BG reset, Object.is -0/+0, and zero-alloc hot path', () => {
  assert.equal(MAX_FAST_VB_SLOTS, 16);
  assert.equal(MAX_FAST_BG_SLOTS, 8);
  assert.equal(MAX_FAST_DYN_OFFSETS, 8);

  const tracker = createDrawPassState();
  assert.ok(tracker instanceof DrawPassState);

  const pass1 = createMockPass('pass1');
  const pipeA = { id: 'pipeA', getBindGroupLayout: () => ({}) };
  const pipeB = { id: 'pipeB', getBindGroupLayout: () => ({}) };
  const bg0 = { id: 'bg0', destroyed: false };
  const bg9 = { id: 'bg9', destroyed: false };
  const vb0 = { id: 'vb0', size: 1024, usage: BUFFER_USAGE.VERTEX, destroyed: false };
  const vb18 = { id: 'vb18', size: 1024, usage: BUFFER_USAGE.VERTEX, destroyed: false };
  const ib0 = { id: 'ib0', size: 256, usage: BUFFER_USAGE.INDEX, destroyed: false };

  const dyn = new Uint32Array([0, 256, 512, 768]);
  tracker.setBindGroup(0, bg0, dyn, 1, 2); // window [256, 512]
  tracker.setBindGroup(9, bg9, [128, 256]);
  tracker.setVertexBuffer(0, vb0, 0, 512);
  tracker.setVertexBuffer(18, vb18, 16, 256);
  tracker.setIndexBuffer(ib0, 'uint16', 0, 128);
  tracker.setViewport(0, 0, 1280, 720, 0, 1);
  tracker.setScissorRect(10, 20, 640, 360);
  tracker.setBlendConstant(0.25, 0.5, 0.75, 1.0);
  tracker.setStencilReference(7);

  // Guard JSON.stringify and Object.keys during hot-path state-diff binding
  const origStringify = JSON.stringify;
  const origObjectKeys = Object.keys;
  JSON.stringify = () => {
    throw new Error('JSON.stringify forbidden on draw_pass_state hot path');
  };
  Object.keys = () => {
    throw new Error('Object.keys forbidden on draw_pass_state hot path');
  };

  try {
    const res1 = createDrawResultObject(true, false, 12, 1, 0);
    assert.equal(tracker.bindPipelineOnPass(pass1, pipeA), true);
    tracker.bindPassDynamicState(pass1, null, res1);
    tracker.bindNormalResources(pass1, res1);
    assert.equal(tracker.validateAndBindIndexBuffer(pass1, 12, 0), IB_STATUS_EMITTED);

    assert.equal(pass1.calls.setPipeline.length, 1);
    assert.equal(pass1.calls.setBindGroup.length, 2);
    assert.equal(pass1.calls.setVertexBuffer.length, 2);
    assert.equal(pass1.calls.setIndexBuffer.length, 1);
    assert.equal(pass1.calls.setViewport.length, 1);
    assert.equal(pass1.calls.setScissorRect.length, 1);
    assert.equal(pass1.calls.setBlendConstant.length, 1);
    assert.equal(pass1.calls.setStencilReference.length, 1);

    // Second draw with identical state: every call must be elided!
    const res2 = resetDrawResultInPlace(res1, true, false, 12, 1, 0);
    assert.equal(tracker.bindPipelineOnPass(pass1, pipeA), false);
    tracker.bindPassDynamicState(pass1, null, res2);
    tracker.bindNormalResources(pass1, res2);
    assert.equal(tracker.validateAndBindIndexBuffer(pass1, 12, 0), IB_STATUS_ELIDED);

    assert.equal(res2.bindGroupsElided, 2);
    assert.equal(res2.vertexBuffersElided, 2);
    assert.equal(res2.viewportElided, true);
    assert.equal(res2.scissorElided, true);
    assert.equal(res2.blendConstantElided, true);
    assert.equal(res2.stencilReferenceElided, true);
    assert.equal(pass1.calls.setPipeline.length, 1);
    assert.equal(pass1.calls.setBindGroup.length, 2);
    assert.equal(pass1.calls.setVertexBuffer.length, 2);
    assert.equal(pass1.calls.setIndexBuffer.length, 1);

    // Mutating dynamic offsets in place MUST break elision for slot 0 only
    dyn[2] = 1024;
    const res3 = resetDrawResultInPlace(res1, true, false, 12, 1, 0);
    tracker.bindNormalResources(pass1, res3);
    assert.equal(pass1.calls.setBindGroup.length, 3);
    assert.equal(pass1.calls.setBindGroup[2].slot, 0);
    assert.equal(res3.bindGroupsElided, 1); // overflow slot 9 still elided

    // Pipeline switch conservatively resets tracked bind groups (both fast and overflow)
    assert.equal(tracker.bindPipelineOnPass(pass1, pipeB), true);
    const res4 = resetDrawResultInPlace(res1, true, false, 12, 1, 0);
    tracker.bindNormalResources(pass1, res4);
    assert.equal(res4.bindGroupsElided, 0);
    assert.equal(pass1.calls.setBindGroup.length, 5);

    // Object.is(-0, +0) distinction on viewport
    const vpNegZero = { x: -0, y: 0, width: 1280, height: 720, minDepth: 0, maxDepth: 1 };
    assert.equal(tracker.bindViewportOnPass(pass1, vpNegZero), BIND_STATUS_EMITTED);
    assert.equal(tracker.bindViewportOnPass(pass1, vpNegZero), BIND_STATUS_ELIDED);

    // Invalidate bound buffer slot forces VB0 and IB re-bind while keeping VB18 elided
    tracker.invalidateBoundBufferSlot(vb0);
    tracker.invalidateBoundBufferSlot(ib0);
    const res5 = resetDrawResultInPlace(res1, true, false, 12, 1, 0);
    tracker.bindNormalResources(pass1, res5);
    assert.equal(tracker.validateAndBindIndexBuffer(pass1, 12, 0), IB_STATUS_EMITTED);
    assert.equal(res5.vertexBuffersElided, 1); // vb18 elided, vb0 re-bound
    assert.equal(pass1.calls.setVertexBuffer.length, 3);
    assert.equal(pass1.calls.setIndexBuffer.length, 2);

    // Overflow dynamic offsets (> MAX_FAST_DYN_OFFSETS = 8)
    const bigDyn = new Uint32Array([0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304]);
    tracker.setBindGroup(1, bg0, bigDyn);
    const res6 = resetDrawResultInPlace(res1, true, false, 12, 1, 0);
    tracker.bindNormalResources(pass1, res6);
    const bgCallsBefore = pass1.calls.setBindGroup.length;
    tracker.bindNormalResources(pass1, res6);
    assert.equal(pass1.calls.setBindGroup.length, bgCallsBefore);
    bigDyn[9] = 4096;
    tracker.bindNormalResources(pass1, res6);
    assert.equal(pass1.calls.setBindGroup.length, bgCallsBefore + 1);
  } finally {
    JSON.stringify = origStringify;
    Object.keys = origObjectKeys;
  }

  // Standalone helper unit checks
  const boundRec = { hasDynamicOffsets: false, dynamicOffsetsLength: 0, dynamicOffsetsSnapshot: null };
  assert.equal(dynamicOffsetsRangeEqual(boundRec, null, 0, -1), true);
  copyDynamicOffsetsRangeInto(boundRec, new Uint32Array([16, 32, 48]), 1, 2);
  assert.equal(dynamicOffsetsRangeEqual(boundRec, [32, 48], 0, 2), true);
  assert.equal(dynamicOffsetsRangeEqual(boundRec, [32, 64], 0, 2), false);

  const vpOut = {};
  assert.equal(normalizeViewportArgsInto(vpOut, 1, 2, 100, 200, 0.1, 0.9), true);
  assert.equal(normalizeViewportArgsInto(vpOut, 0, 0, -1, 100), false);
  const scOut = {};
  assert.equal(normalizeScissorRectArgsInto(scOut, 4, 8, 32, 64), true);
  assert.equal(normalizeScissorRectArgsInto(scOut, 4.5, 8, 32, 64), false);
  const bcOut = {};
  assert.equal(normalizeBlendConstantArgsInto(bcOut, [0.1, 0.2, 0.3, 0.4]), true);
  assert.equal(normalizeBlendConstantArgsInto(bcOut, [0.1, 0.2]), false);
  assert.equal(normalizeStencilReference(255), 255);
  assert.equal(normalizeStencilReference(-1), null);
  assert.equal(computeStateElisionHitRate(5, 10), 0.5);
  assert.equal(computeStateElisionHitRate(0, 0), 0);

  // resetPassState preserves staged state while clearing bound state
  tracker.resetPassState();
  const snap = tracker.getBoundPassState();
  assert.equal(snap.hasActivePass, false);
  assert.equal(snap.pipeline, null);
  assert.equal(tracker.getDrawState().vertexBuffers.length, 2);

  // resetState clears staged state too
  tracker.resetState();
  assert.equal(tracker.getDrawState().vertexBuffers.length, 0);
  assert.equal(tracker.getDrawState().bindGroups.length, 0);
  assert.equal(tracker.validateAndBindIndexBuffer(pass1, 1, 0), IB_STATUS_INVALID);

  // Invalid index buffer range check
  tracker.setIndexBuffer({ size: 8, usage: BUFFER_USAGE.INDEX }, 'uint32', 0, 8);
  assert.equal(tracker.validateAndBindIndexBuffer(pass1, 4, 0), IB_STATUS_INVALID_RANGE);
});

test('draw_mesh_indirect.js pure validation/normalization & mesh/indirect orchestration parity with DrawExecutor and BindGroupCache', () => {
  // 1. Validation & normalization helpers
  assert.equal(normalizeProfileName('frame1-splash-24b'), FALLBACK_PROFILE.SPLASH_RECT_24B);
  assert.equal(normalizeProfileName('fullscreen-cbv'), FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV);
  assert.equal(normalizeProfileName('unknown'), FALLBACK_PROFILE.DEFAULT);
  assert.equal(toNonNegativeInt(7.9, 0), 7);
  assert.equal(toNonNegativeInt(-2, 5), 5);
  assert.equal(normalizeSignedBaseVertex(-42.9), -42);
  assert.equal(normalizeSignedBaseVertex(1e12), I32_MAX);
  assert.equal(normalizeSignedBaseVertex(-1e12), I32_MIN);
  assert.match(fnv1a64Hex('test'), /^0x[0-9a-f]{16}$/);

  const indBuf16 = { size: 16, usage: BUFFER_USAGE.INDIRECT, destroyed: false };
  const indBuf20 = { size: 20, usage: BUFFER_USAGE.INDIRECT, destroyed: false };
  const indBuf12 = { size: 12, usage: BUFFER_USAGE.INDIRECT, destroyed: false };
  assert.equal(validateIndirectBufferStatus(indBuf16, 0, false), INDIRECT_STATUS_OK);
  assert.equal(validateIndirectBufferStatus(indBuf16, 0, true), INDIRECT_STATUS_INVALID_RANGE);
  assert.equal(validateIndirectBufferStatus(indBuf20, 0, true), INDIRECT_STATUS_OK);
  assert.equal(validateIndirectBufferStatus(indBuf20, 2, false), INDIRECT_STATUS_INVALID_RANGE);
  assert.equal(validateIndirectBufferStatus(null, 0, false), INDIRECT_STATUS_INVALID);
  assert.equal(isValidIndirectBuffer(indBuf20, 0, true), true);
  assert.equal(validateComputeIndirectBufferStatus(indBuf12, 0), INDIRECT_STATUS_OK);
  assert.equal(validateComputeIndirectBufferStatus(indBuf12, 4), INDIRECT_STATUS_INVALID_RANGE);

  assert.equal(
    isValidCbvBinding({ buffer: { size: 256, usage: BUFFER_USAGE.UNIFORM }, offset: 0, size: 256 }),
    true
  );
  assert.equal(
    isValidCbvBinding({ buffer: { size: 128, usage: BUFFER_USAGE.UNIFORM }, offset: 0, size: 128 }),
    false
  );
  assert.equal(
    isValidVertexBufferParts({ size: 96, usage: BUFFER_USAGE.VERTEX }, 0, 96, 24, 72, 24),
    true
  );
  assert.equal(
    isValidVertexBufferParts({ size: 96, usage: BUFFER_USAGE.VERTEX }, 0, 96, 16, 72, 24),
    false
  );
  assert.equal(isValidTextureOrView({ destroyed: false }), true);
  assert.equal(isValidTextureOrView({ destroyed: true }), false);
  const samp = { kind: 'GPUSampler', destroyed: false };
  assert.equal(isValidSampler({ sampler: samp }), true);
  assert.strictEqual(unwrapSampler({ sampler: samp }), samp);
  assert.equal(buildTextureViewDescriptorKey({ format: 'rgba8unorm', dimension: '2d' }), 'rgba8unorm|2d||||||');
  assert.equal(hasAlphaBlendDescriptor({ desc: { fragment: { targets: [{ blend: {} }] } } }), true);
  assert.equal(hasAlphaBlendDescriptor({}), false);

  // 2. End-to-end DrawExecutor mesh compute-then-draw + clamped indirect + multi-pass instanced + BindGroupCache
  const { device } = createMockDevice({ indirectFirstInstance: false });
  const bgCache = new bindGroupCacheMod.BindGroupCache({ device, maxEntries: 64 });
  const clampPass = new indirectDrawMod.GpuIndirectClampPass({
    device,
    indirectFirstInstance: false,
  });
  const executor = new DrawExecutor({
    device,
    bindGroupCache: bgCache,
    indirectClampExecutor: clampPass,
    reuseDrawResult: true,
  });
  assert.strictEqual(executor.getBindGroupCache(), bgCache);
  assert.strictEqual(executor.getIndirectClampExecutor(), clampPass);

  const computePasses = [];
  const renderPasses = [];
  const encoder = {
    beginComputePass() {
      const p = createMockPass('comp');
      computePasses.push(p);
      return p;
    },
    beginRenderPass() {
      const p = createMockPass('rend');
      renderPasses.push(p);
      return p;
    },
  };

  const meshPipe = device.createComputePipeline({ label: 'mesh-cs' });
  const renderPipe = device.createRenderPipeline({ label: 'mesh-render' });
  const uniformBuf = device.createBuffer({ label: 'ub', size: 256, usage: BUFFER_USAGE.UNIFORM });
  const drawIndBuf = device.createBuffer({ label: 'draw-ind', size: 64, usage: BUFFER_USAGE.INDIRECT | 0x0080 });
  const dispIndBuf = device.createBuffer({ label: 'disp-ind', size: 32, usage: BUFFER_USAGE.INDIRECT | 0x0080 });

  // Zero-count mesh draw elides cleanly with zero GPU passes
  const meshOut = {};
  const elidedRes = executor.executeMeshComputeDraw(
    encoder,
    { meshPipeline: meshPipe, renderPipeline: renderPipe, drawCount: 0 },
    meshOut
  );
  assert.strictEqual(elidedRes, meshOut);
  assert.equal(elidedRes.ok, true);
  assert.equal(elidedRes.elided, true);
  assert.equal(computePasses.length, 0);

  // Indirect mesh compute-then-draw with BindGroupCache reuse across two calls
  const meshSpec = {
    meshPipeline: meshPipe,
    meshBindGroups: [{ groupIndex: 0, entries: [{ binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 256 } }] }],
    renderPipeline: renderPipe,
    indirectDispatch: true,
    dispatchIndirectBuffer: dispIndBuf,
    drawIndirectBuffer: drawIndBuf,
    drawCount: 2,
    indexed: false,
  };
  const m1 = executor.executeMeshComputeDraw(encoder, meshSpec, meshOut);
  assert.strictEqual(m1, meshOut);
  assert.equal(m1.ok, true);
  assert.equal(m1.executed, true);
  assert.equal(m1.indirectDispatch, true);
  assert.equal(m1.dispatchClamped, true);
  assert.equal(m1.drawClamped, true);
  assert.equal(m1.drawsIssued, 2);
  assert.equal(m1.zeroedFirstInstance, true);

  const m2 = executor.executeMeshComputeDraw(encoder, meshSpec, meshOut);
  assert.equal(m2.ok, true);
  assert.equal(m2.drawsIssued, 2);

  // Multi-pass instanced draw with signed baseVertex + strict firstInstance policy + clamped indirect
  const mpPass = createMockPass('multipass');
  const ib = device.createBuffer({ label: 'ib', size: 128, usage: BUFFER_USAGE.INDEX });
  const mpOut = {};
  const mpRes = executor.executeMultiPassInstancedDraw(
    mpPass,
    {
      commandEncoder: encoder,
      firstInstancePolicy: 'strict',
      draws: [
        {
          pipeline: renderPipe,
          indexBuffer: { buffer: ib, format: 'uint32', offset: 0, size: 128 },
          indexed: true,
          indexCount: 6,
          instanceCount: 2,
          baseVertex: -12,
        },
        {
          pipeline: renderPipe,
          indirect: true,
          indirectBuffer: drawIndBuf,
          firstInstance: 3, // rejected under strict when indirect-first-instance is absent
        },
      ],
    },
    mpOut
  );
  assert.strictEqual(mpRes, mpOut);
  assert.equal(mpRes.executed, 1);
  assert.equal(mpRes.skipped, 1);
  assert.equal(mpRes.reason, 'indirect-first-instance-unsupported');
  assert.equal(mpPass.calls.drawIndexed[0].bv, -12);

  const stats = executor.getStats();
  assert.equal(stats.meshComputeDraws, 2);
  assert.equal(stats.meshIndirectComputeDraws, 2);
  assert.equal(stats.meshZeroCountElided, 1);
  assert.equal(stats.multiPassInstancedDraws, 1);
  assert.equal(stats.multiPassInstancedSubDraws, 1);
  assert.ok(stats.bindGroupCacheHits >= 1, 'BindGroupCache must deduplicate repeated mesh compute bind groups');

  executor.destroy();
  clampPass.destroy();
  bgCache.destroy();
});
