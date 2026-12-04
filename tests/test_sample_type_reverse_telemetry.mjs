import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const sampleTypeHintsMod = require('../web/workers/sample_type_hints.js');
const renderStateMod = require('../web/workers/render_state_packets.js');
const bindGroupCodec = require('../web/workers/bind_group_packet_codec.js');
const diagnosticsSummary = require('../web/workers/wgpu_diagnostics_summary.js');

const H_CS_POISONED = '0x1111222233334444';
const H_CS_VALID = '0x1111222233335555';
const H_VS_MAIN = '0xaaaa000000001001';
const H_FS_MAIN = '0xbbbb000000002002';
const H_FS_AUTO = '0xcccc000000003003';

function makeMockDevice() {
  let nextId = 1;
  return {
    features: new Set(['texture-compression-bc']),
    limits: {
      maxBindGroups: 4,
      maxUniformBufferBindingSize: 65536,
      maxStorageBufferBindingSize: 134217728,
      minUniformBufferOffsetAlignment: 256,
      minStorageBufferOffsetAlignment: 256,
    },
    createBindGroupLayout(desc) {
      return { id: nextId++, desc };
    },
    createPipelineLayout(desc) {
      return { id: nextId++, desc };
    },
    createBindGroup(desc) {
      return { id: nextId++, desc };
    },
    createTexture(desc) {
      return {
        id: nextId++,
        desc,
        format: desc.format,
        usage: desc.usage,
        dimension: desc.dimension || '2d',
        width: desc.size ? desc.size.width || 1 : 1,
        height: desc.size ? desc.size.height || 1 : 1,
        depthOrArrayLayers: desc.size ? desc.size.depthOrArrayLayers || 1 : 1,
        sampleCount: desc.sampleCount || 1,
        createView(vd) {
          return { kind: 'GPUTextureView', id: nextId++, viewDesc: vd || {} };
        },
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createBuffer(desc) {
      return { id: nextId++, desc, size: desc.size, usage: desc.usage, destroy() {} };
    },
    createSampler(desc) {
      return { kind: 'GPUSampler', id: nextId++, desc };
    },
  };
}

// BGL texture subtype codes: 0=float, 1=unfilterable-float, 2=depth, 3=sint, 4=uint
function buildCreateBindGroupLayoutPacket(id, entries) {
  const buf = new ArrayBuffer(24 + entries.length * 24);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, entries.length, true);
  view.setUint32(8, 0, true);
  view.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const o = 24 + i * 24;
    const e = entries[i];
    view.setUint32(o, e.binding, true);
    view.setUint32(o + 4, e.visibility ?? 7, true);
    view.setUint8(o + 8, e.kind); // 2=texture
    view.setUint8(o + 9, e.subtype ?? 0);
    view.setUint8(o + 10, e.dim ?? 2); // 2=2d
    view.setUint8(o + 11, e.format ?? 0);
  }
  return view;
}

function buildCreateBindGroup2Packet(id, layoutId, entries) {
  const buf = new ArrayBuffer(16 + entries.length * 48);
  const view = new DataView(buf);
  view.setUint32(0, id, true);
  view.setUint32(4, layoutId, true);
  view.setUint32(8, entries.length, true);
  view.setUint32(12, 0, true);
  for (let i = 0; i < entries.length; i += 1) {
    const o = 16 + i * 48;
    const e = entries[i];
    view.setUint32(o, e.binding, true);
    view.setUint32(o + 4, e.type, true); // 1=TEXTURE_VIEW
    view.setUint32(o + 8, e.resourceId, true);
    if (e.aspectCode !== undefined) {
      view.setUint8(o + 32 + 2, e.aspectCode);
    }
  }
  return view;
}

function makeHarness(textureSpecs, rsOptions = {}) {
  const device = makeMockDevice();
  const textures = new Map();
  const textureMeta = new Map();
  for (const [id, spec] of textureSpecs) {
    const usage = spec.usage ?? 0x04;
    const tex = device.createTexture({
      size: { width: 16, height: 16, depthOrArrayLayers: 1 },
      format: spec.format,
      usage,
    });
    textures.set(id, tex);
    textureMeta.set(id, {
      format: spec.format,
      usage,
      dimension: '2d',
      width: 16,
      height: 16,
      depthOrArrayLayers: 1,
      sampleCount: 1,
    });
  }
  const processor = {
    device,
    textures,
    _textureMeta: textureMeta,
    buffers: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    computePipelines: new Map(),
    shaderModules: new Map(),
    _pipelineMeta: new Map(),
    _computePipelineMeta: new Map(),
    _bindGroupMeta: new Map(),
    _passCommands: [],
    _recordOpValidationError() {},
  };
  const rsHandler = new renderStateMod.RenderStatePackets(processor, rsOptions);
  return { device, processor, rsHandler };
}

test('splits forward (int->float/unfilterable-float) vs reverse (float/BC/depth->uint/sint) sample_type_mismatch counters without double-counting totals', () => {
  const { rsHandler } = makeHarness([
    [1, { format: 'r32uint' }],
    [2, { format: 'rgba8sint' }],
    [3, { format: 'rgba16float' }],
    [4, { format: 'bc7-rgba-unorm' }],
    [5, { format: 'depth32float' }],
    [6, { format: 'rgba8unorm' }],
    [7, { format: 'depth24plus-stencil8' }],
  ]);

  // Mix of forward mismatches, reverse mismatches, depth->float (neither), and compatible bindings.
  const bglView = buildCreateBindGroupLayoutPacket(10, [
    { binding: 0, kind: 2, subtype: 0, dim: 2 }, // float <- r32uint (forward #1)
    { binding: 1, kind: 2, subtype: 1, dim: 2 }, // unfilterable-float <- rgba8sint (forward #2)
    { binding: 2, kind: 2, subtype: 4, dim: 2 }, // uint <- rgba16float (reverse #1)
    { binding: 3, kind: 2, subtype: 3, dim: 2 }, // sint <- bc7-rgba-unorm (reverse #2)
    { binding: 4, kind: 2, subtype: 4, dim: 2 }, // uint <- depth32float (reverse #3)
    { binding: 5, kind: 2, subtype: 0, dim: 2 }, // float <- depth32float (depth->float: total only)
    { binding: 6, kind: 2, subtype: 0, dim: 2 }, // float <- rgba8unorm (compatible)
    { binding: 7, kind: 2, subtype: 4, dim: 2 }, // uint <- depth24plus-stencil8 all->stencil8 (compatible)
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

  const bgView = buildCreateBindGroup2Packet(100, 10, [
    { binding: 0, type: 1, resourceId: 1 },
    { binding: 1, type: 1, resourceId: 2 },
    { binding: 2, type: 1, resourceId: 3 },
    { binding: 3, type: 1, resourceId: 4 },
    { binding: 4, type: 1, resourceId: 5 },
    { binding: 5, type: 1, resourceId: 5 },
    { binding: 6, type: 1, resourceId: 6 },
    { binding: 7, type: 1, resourceId: 7 },
  ]);
  assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);

  const stats = rsHandler.getStats();
  const telemetry = rsHandler.getTelemetry();

  // Exact total: 2 forward + 3 reverse + 1 depth-on-float = 6 (NOT double-counted!).
  assert.equal(stats.bindGroupValidationFallbacks, 6);
  assert.equal(telemetry.bindGroupValidationFallbacks, 6);
  assert.deepEqual(stats.bindGroupValidationFallbackReasons, {
    sample_type_mismatch: 6,
    sample_type_mismatch_forward: 2,
    sample_type_mismatch_reverse: 3,
  });
  assert.deepEqual(telemetry.bindGroupValidationFallbackReasons, stats.bindGroupValidationFallbackReasons);

  // wgpu_diagnostics_summary automatically preserves forward/reverse reason keys in boot-report.json!
  const diag = diagnosticsSummary.extractFullRenderStateStats(telemetry);
  assert.equal(diag.bindGroupValidationFallbacks, 6);
  assert.deepEqual(diag.bindGroupValidationFallbackReasons, {
    sample_type_mismatch: 6,
    sample_type_mismatch_forward: 2,
    sample_type_mismatch_reverse: 3,
  });

  // Bind group descriptor records forward dummies and reverse mismatches separately.
  const desc = rsHandler.bindGroupDescriptors.get(100);
  assert.deepEqual(desc.sampleTypeDummies, [
    { binding: 0, format: 'r32uint', sampleType: 'uint' },
    { binding: 1, format: 'rgba8sint', sampleType: 'sint' },
  ]);
  assert.deepEqual(desc.sampleTypeReverseMismatches, [
    { binding: 2, format: 'rgba16float', expectedSampleType: 'uint' },
    { binding: 3, format: 'bc7-rgba-unorm', expectedSampleType: 'sint' },
    { binding: 4, format: 'depth32float', expectedSampleType: 'uint' },
  ]);

  // Compatible bind group keeps sampleTypeReverseMismatches === null (zero-alloc hot path).
  const okBg = buildCreateBindGroup2Packet(101, 10, [
    { binding: 6, type: 1, resourceId: 6 },
    { binding: 7, type: 1, resourceId: 7 },
  ]);
  assert.equal(rsHandler._createBindGroup(okBg, 0, okBg.byteLength), true);
  assert.equal(rsHandler.bindGroupDescriptors.get(101).sampleTypeReverseMismatches, null);
});

test('reverse mismatches record direct draw/dispatch nonIntegerSlots with exact shader hash (render, compute, and auto-layout)', () => {
  const { processor, rsHandler } = makeHarness([
    [10, { format: 'rgba16float' }],
    [11, { format: 'bc7-rgba-unorm' }],
    [12, { format: 'depth32float' }],
    [13, { format: 'r32uint' }],
  ]);

  // BGL 20: poisoned uint/sint slots at vertex binding 4, fragment binding 130, and compute binding 7.
  const bglView = buildCreateBindGroupLayoutPacket(20, [
    { binding: 4, kind: 2, subtype: 4, dim: 2 },   // uint (poisoned VS/CS slot)
    { binding: 7, kind: 2, subtype: 3, dim: 2 },   // sint (poisoned CS slot)
    { binding: 130, kind: 2, subtype: 4, dim: 2 }, // uint (poisoned FS slot)
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

  // Register shaders and pipelines (no notePipelineLayout called yet, so ONLY draw/dispatch attribution runs!).
  processor.shaderModules.set(1, { resolvedHash: H_VS_MAIN });
  processor.shaderModules.set(2, { resolvedHash: H_FS_MAIN });
  processor.shaderModules.set(3, { resolvedHash: H_CS_POISONED });
  processor.shaderModules.set(4, { resolvedHash: H_FS_AUTO });
  rsHandler.pipelineLayoutMeta.set(200, { groupBglIds: [20], requiredGroupsMask: 1 });
  processor._pipelineMeta.set(501, { id: 501, vsShaderId: 1, fsShaderId: 2, layoutId: 200 });
  processor.computePipelines.set(601, { id: 601 });
  rsHandler.computePipelineMeta.set(601, { id: 601, csId: 3, layoutId: 200 });

  // Also test auto-layout render pipeline fallback path with direct reverse-mismatch attribution.
  const fakeAutoPipeline = {
    layout: 'auto',
    getBindGroupLayout() {
      return { id: 999 };
    },
  };
  processor.pipelines.set(502, fakeAutoPipeline);
  processor._pipelineMeta.set(502, { id: 502, vsShaderId: 1, fsShaderId: 4 });
  rsHandler.renderPipelineAutoLayoutMeta.set(502, {
    wgslBindings: [
      { binding: 130, kind: 'texture', sampleType: 'uint', viewDimension: '2d', multisampled: false },
    ],
  });

  // Pre-seed poisoned hints (as if collected earlier) so we also verify demotion + conflict summary.
  assert.equal(rsHandler.sampleTypeHints.note(H_VS_MAIN, 'vertex', 0, 4, 'r32uint'), true);
  assert.equal(rsHandler.sampleTypeHints.note(H_FS_MAIN, 'fragment', 0, 130, 'r32uint'), true);
  assert.equal(rsHandler.sampleTypeHints.note(H_CS_POISONED, 'compute', 0, 7, 'rgba8sint'), true);
  assert.equal(rsHandler.sampleTypeHints.note(H_FS_AUTO, 'fragment', 0, 130, 'r32uint'), true);
  assert.equal(rsHandler.sampleTypeHints.size, 4);

  // Create bind group 300 binding float/BC/depth into those uint/sint slots -> 3 reverse mismatches!
  const bgView = buildCreateBindGroup2Packet(300, 20, [
    { binding: 4, type: 1, resourceId: 10 },   // rgba16float -> uint
    { binding: 7, type: 1, resourceId: 11 },   // bc7-rgba-unorm -> sint
    { binding: 130, type: 1, resourceId: 12 }, // depth32float -> uint
  ]);
  assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);
  const bgDesc = rsHandler.bindGroupDescriptors.get(300);
  assert.equal(bgDesc.sampleTypeReverseMismatches.length, 3);

  // Execute render draw (501), auto-layout render draw (502), and compute dispatch (601).
  processor._passCommands = [
    { type: 'setPipeline', pipelineId: 501 },
    {
      type: 'renderState',
      _rsSetBindGroup: { groupIndex: 0, bindGroupId: 300, bindGroupDesc: bgDesc, offsets: [] },
    },
    { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
    { type: 'setPipeline', pipelineId: 502 },
    {
      type: 'renderState',
      _rsSetBindGroup: { groupIndex: 0, bindGroupId: 300, bindGroupDesc: bgDesc, offsets: [] },
    },
    { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
    { type: 'setComputePipeline', pipelineId: 601 },
    {
      type: 'renderState',
      _rsSetBindGroup: { groupIndex: 0, bindGroupId: 300, bindGroupDesc: bgDesc, offsets: [] },
    },
    { type: 'dispatchCompute', workgroupX: 1, workgroupY: 1, workgroupZ: 1 },
  ];
  rsHandler._preparePassCommandsForFlush();

  // All 4 poisoned hints must be demoted; retrying one increments blockedCount!
  assert.equal(rsHandler.sampleTypeHints.size, 0);
  assert.equal(rsHandler.sampleTypeHints.note(H_FS_MAIN, 'fragment', 0, 130, 'r32uint'), false);

  // Verify renderStateStats (getStats + getTelemetry) expose conflict summary AND nonIntegerSlots even with 0 hints!
  const stats = rsHandler.getStats();
  const telemetry = rsHandler.getTelemetry();
  assert.equal(stats.sampleTypeHintsCount, 0);
  assert.deepEqual(stats.sampleTypeHintsConflictSummary, {
    nonIntegerCount: 7,
    demotedCount: 4,
    blockedCount: 1,
    maxNonIntegerSlots: sampleTypeHintsMod.MAX_NON_INTEGER_SLOTS,
    truncated: false,
  });
  assert.deepEqual(telemetry.sampleTypeHintsConflictSummary, stats.sampleTypeHintsConflictSummary);
  assert.equal(telemetry.sampleTypeHints, undefined, 'empty hints array omitted as before');
  assert.ok(Array.isArray(telemetry.nonIntegerSlots), 'nonIntegerSlots exported even when hints is empty');
  assert.equal(telemetry.nonIntegerSlots.length, 7);

  // Confirm exact (hash, stage, group, binding, format) tuples for VS, FS, auto-FS, and CS.
  const keys = new Set(
    telemetry.nonIntegerSlots.map((s) => `${s.hash}|${s.stage}|${s.group}|${s.binding}|${s.format}`)
  );
  assert.equal(keys.has(`${H_VS_MAIN}|vertex|0|4|rgba16float`), true);
  assert.equal(keys.has(`${H_VS_MAIN}|vertex|0|7|bc7-rgba-unorm`), true);
  assert.equal(keys.has(`${H_FS_MAIN}|fragment|0|130|depth32float`), true);
  assert.equal(keys.has(`${H_FS_AUTO}|fragment|0|130|depth32float`), true);
  assert.equal(keys.has(`${H_CS_POISONED}|compute|0|4|rgba16float`), true);
  assert.equal(keys.has(`${H_CS_POISONED}|compute|0|7|bc7-rgba-unorm`), true);
  assert.equal(keys.has(`${H_CS_POISONED}|compute|0|130|depth32float`), true);

  // Exported sample_type_hints.json includes nonIntegerSlots even when hints is empty.
  const jsonDoc = JSON.parse(rsHandler.sampleTypeHints.toJson());
  assert.equal(jsonDoc.version, 1);
  assert.deepEqual(jsonDoc.hints, []);
  assert.equal(jsonDoc.nonIntegerSlots.length, 7);
});

test('noteActivePipelineNonInteger supports _computePipelineMeta fallback and direct hash metadata without shaderModules', () => {
  const { processor, rsHandler } = makeHarness([]);
  processor.shaderModules = null;
  processor._computePipelineMeta.set(801, { csHash: H_CS_POISONED });

  const added = sampleTypeHintsMod.noteActivePipelineNonInteger(rsHandler, true, 801, 0, [
    { binding: 3, format: 'rgba16float', expectedSampleType: 'uint' },
  ]);
  assert.equal(added, 1);
  assert.deepEqual(rsHandler.sampleTypeHints.getNonIntegerSlots(), [
    { hash: H_CS_POISONED, stage: 'compute', group: 0, binding: 3, format: 'rgba16float' },
  ]);
});

test('round-trip with tools/merge_sample_type_hints.py --demote-from-mismatches strips poisoned uint/sint hints from both sample_type_hints.json and boot-report.json', () => {
  const { processor, rsHandler } = makeHarness([
    [1, { format: 'rgba16float' }],
    [2, { format: 'bc7-rgba-unorm' }],
    [3, { format: 'depth32float' }],
  ]);

  const bglView = buildCreateBindGroupLayoutPacket(30, [
    { binding: 2, kind: 2, subtype: 4, dim: 2 },   // uint
    { binding: 130, kind: 2, subtype: 3, dim: 2 }, // sint
  ]);
  assert.equal(bindGroupCodec.createBindGroupLayout(rsHandler, bglView, 0, bglView.byteLength), true);

  processor.shaderModules.set(1, { resolvedHash: H_VS_MAIN });
  processor.shaderModules.set(2, { resolvedHash: H_FS_MAIN });
  processor.shaderModules.set(3, { resolvedHash: H_CS_POISONED });
  rsHandler.pipelineLayoutMeta.set(300, { groupBglIds: [30], requiredGroupsMask: 1 });
  processor._pipelineMeta.set(701, { id: 701, vsShaderId: 1, fsShaderId: 2, layoutId: 300 });
  processor.computePipelines.set(702, { id: 702 });
  rsHandler.computePipelineMeta.set(702, { id: 702, csId: 3, layoutId: 300 });

  const bgView = buildCreateBindGroup2Packet(400, 30, [
    { binding: 2, type: 1, resourceId: 1 },   // rgba16float -> uint
    { binding: 130, type: 1, resourceId: 2 }, // bc7-rgba-unorm -> sint
  ]);
  assert.equal(rsHandler._createBindGroup(bgView, 0, bgView.byteLength), true);
  const bgDesc = rsHandler.bindGroupDescriptors.get(400);

  processor._passCommands = [
    { type: 'setPipeline', pipelineId: 701 },
    {
      type: 'renderState',
      _rsSetBindGroup: { groupIndex: 0, bindGroupId: 400, bindGroupDesc: bgDesc, offsets: [] },
    },
    { type: 'draw', vertexCount: 3, instanceCount: 1, firstVertex: 0, firstInstance: 0 },
    { type: 'setComputePipeline', pipelineId: 702 },
    {
      type: 'renderState',
      _rsSetBindGroup: { groupIndex: 0, bindGroupId: 400, bindGroupDesc: bgDesc, offsets: [] },
    },
    { type: 'dispatchCompute', workgroupX: 1, workgroupY: 1, workgroupZ: 1 },
  ];
  rsHandler._preparePassCommandsForFlush();

  // Write existing poisoned hints file + new run's sample_type_hints.json & boot-report.json to a temp dir.
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'pg6-reverse-hints-'));
  try {
    const oldHintsPath = path.join(tmpDir, 'old_hints.json');
    const newRunHintsPath = path.join(tmpDir, 'sample_type_hints.json');
    const bootReportPath = path.join(tmpDir, 'boot-report.json');
    const mergedFromHintsOut = path.join(tmpDir, 'merged_from_hints.json');
    const mergedFromReportOut = path.join(tmpDir, 'merged_from_report.json');

    const oldHintsDoc = {
      version: 1,
      hints: [
        { hash: H_VS_MAIN, stage: 'vertex', group: 0, binding: 2, sample_type: 'uint', format: 'r32uint' },
        { hash: H_FS_MAIN, stage: 'fragment', group: 0, binding: 130, sample_type: 'sint', format: 'rgba8sint' },
        { hash: H_CS_POISONED, stage: 'compute', group: 0, binding: 2, sample_type: 'uint', format: 'r32uint' },
        { hash: H_CS_VALID, stage: 'compute', group: 0, binding: 5, sample_type: 'uint', format: 'rg32uint' },
      ],
    };
    fs.writeFileSync(oldHintsPath, JSON.stringify(oldHintsDoc, null, 2), 'utf8');
    fs.writeFileSync(newRunHintsPath, rsHandler.sampleTypeHints.toJson(), 'utf8');
    fs.writeFileSync(
      bootReportPath,
      JSON.stringify({ render_state: rsHandler.getTelemetry() }, null, 2),
      'utf8'
    );

    const scriptPath = path.resolve(process.cwd(), 'tools/merge_sample_type_hints.py');
    const pyBin = process.platform === 'win32' ? 'python' : 'python3';

    // 1) Merge using sample_type_hints.json (with hints: [] and nonIntegerSlots: [...]) via --demote-from-mismatches.
    const res1 = spawnSync(
      pyBin,
      [scriptPath, oldHintsPath, '--demote-from-mismatches', newRunHintsPath, '-o', mergedFromHintsOut],
      { encoding: 'utf8' }
    );
    assert.equal(res1.status, 0, `merge_sample_type_hints failed: ${res1.stderr}`);
    const out1 = JSON.parse(fs.readFileSync(mergedFromHintsOut, 'utf8'));
    assert.deepEqual(out1.hints, [
      { hash: H_CS_VALID, stage: 'compute', group: 0, binding: 5, sample_type: 'uint', format: 'rg32uint' },
    ]);

    // 2) Merge using boot-report.json (containing render_state from getTelemetry()) via --demote-from-mismatches.
    const res2 = spawnSync(
      pyBin,
      [scriptPath, oldHintsPath, '--demote-from-mismatches', bootReportPath, '-o', mergedFromReportOut],
      { encoding: 'utf8' }
    );
    assert.equal(res2.status, 0, `merge_sample_type_hints (boot-report) failed: ${res2.stderr}`);
    const out2 = JSON.parse(fs.readFileSync(mergedFromReportOut, 'utf8'));
    assert.deepEqual(out2.hints, [
      { hash: H_CS_VALID, stage: 'compute', group: 0, binding: 5, sample_type: 'uint', format: 'rg32uint' },
    ]);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
