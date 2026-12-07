import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const wgslParser = require('../web/workers/wgsl_binding_parser.js');
const remapPicker = require('../web/workers/bind_group_remap_picker.js');
const guards = require('../web/workers/bind_group_layout_guards.js');
const pipelineCodec = require('../web/workers/pipeline_packet_codec.js');

function makeStageUniformWgsl(stage, fnName, startBinding, count) {
  const decls = [];
  const uses = [];
  for (let i = 0; i < count; i += 1) {
    const b = startBinding + i;
    decls.push(`@group(0) @binding(${b}) var<uniform> u_${b} : vec4<f32>;`);
    uses.push(`acc += u_${b};`);
  }
  if (stage === 'vertex') {
    return `${decls.join('\n')}\n@vertex fn ${fnName}() -> @builtin(position) vec4<f32> {\n  var acc = vec4<f32>(0.0);\n  ${uses.join('\n  ')}\n  return acc;\n}\n`;
  }
  if (stage === 'fragment') {
    return `${decls.join('\n')}\n@fragment fn ${fnName}() -> @location(0) vec4<f32> {\n  var acc = vec4<f32>(0.0);\n  ${uses.join('\n  ')}\n  return acc;\n}\n`;
  }
  return `${decls.join('\n')}\n@group(0) @binding(30) var<storage, read_write> out_buf : array<vec4<f32>>;\n@compute @workgroup_size(1) fn ${fnName}() {\n  var acc = vec4<f32>(0.0);\n  ${uses.join('\n  ')}\n  out_buf[0] = acc;\n}\n`;
}

test('resolvePipelineWgslBindingsForGroup stamps VS/FS visibility so disjoint stages do not trip per-stage limits', () => {
  // VS uses 8 UBOs (0..7), FS uses 8 UBOs (8..15), plus 1 shared UBO (0) -> 8 VS, 9 FS, 16 total (> 12 limit).
  const vsSrc = makeStageUniformWgsl('vertex', 'vs_main', 0, 8);
  const fsDecls = ['@group(0) @binding(0) var<uniform> u_shared : vec4<f32>;'];
  const fsUses = ['acc += u_shared;'];
  for (let b = 8; b < 16; b += 1) {
    fsDecls.push(`@group(0) @binding(${b}) var<uniform> u_${b} : vec4<f32>;`);
    fsUses.push(`acc += u_${b};`);
  }
  const fsSrc = `${fsDecls.join('\n')}\n@fragment fn fs_main() -> @location(0) vec4<f32> {\n  var acc = vec4<f32>(0.0);\n  ${fsUses.join('\n  ')}\n  return acc;\n}\n`;

  const shaderModules = new Map([
    [101, { code: vsSrc }],
    [102, { code: fsSrc }],
  ]);
  const meta = { vsId: 101, fsId: 102, vsEntryPoint: 'vs_main', fsEntryPoint: 'fs_main' };
  const handler = {
    processor: { shaderModules, _pipelineMeta: new Map() },
    renderPipelineAutoLayoutMeta: new Map([[501, meta]]),
  };

  const bindings = remapPicker.resolvePipelineWgslBindingsForGroup(handler, false, 501, 0);
  assert.equal(bindings.length, 16);

  const byBinding = new Map(bindings.map((b) => [b.binding, b]));
  assert.equal(byBinding.get(0).visibility, 3, 'shared binding 0 must be VERTEX | FRAGMENT');
  assert.equal(byBinding.get(1).visibility, 1, 'VS-only binding 1 must be VERTEX');
  assert.equal(byBinding.get(8).visibility, 2, 'FS-only binding 8 must be FRAGMENT');
  assert.equal(Object.keys(byBinding.get(1)).includes('visibility'), false, 'visibility stays non-enumerable');

  const res = guards.checkPerStageBindingLimits(
    bindings,
    { maxUniformBuffersPerShaderStage: 12 },
    { defaultVisibility: 3 }
  );
  assert.equal(res.ok, true, `expected per-stage limit check to pass, got: ${res.reason}`);
});

test('mergeReachableBindingLists, fillGroupRemapMinBindingSizes, and mergeMetaMinSizesIntoBindings preserve visibility', () => {
  const vsList = wgslParser.withStageVisibility([{ binding: 0, kind: 'uniform', minBindingSize: 16 }], 1);
  const fsList = wgslParser.withStageVisibility(
    [
      { binding: 0, kind: 'uniform', minBindingSize: 64 },
      { binding: 2, kind: 'uniform', minBindingSize: 32 },
    ],
    2
  );

  const merged = wgslParser.mergeReachableBindingLists(vsList, fsList);
  assert.equal(merged.length, 2);
  assert.equal(merged[0].binding, 0);
  assert.equal(merged[0].minBindingSize, 64);
  assert.equal(merged[0].visibility, 3);
  assert.equal(merged[1].binding, 2);
  assert.equal(merged[1].visibility, 2);

  // Raising minBindingSize via reflection/meta must not drop non-enumerable visibility.
  const refl = [{ bindings: [{ group: 0, binding: 2, kind: 'uniform', minBindingSize: 256 }] }];
  const filled = wgslParser.fillGroupRemapMinBindingSizes(merged, 0, refl, null);
  assert.equal(filled[1].minBindingSize, 256);
  assert.equal(filled[1].visibility, 2);

  const metaRaised = remapPicker.mergeMetaMinSizesIntoBindings(filled, [{ binding: 2, minBindingSize: 512 }]);
  assert.equal(metaRaised[1].minBindingSize, 512);
  assert.equal(metaRaised[1].visibility, 2);
});

test('synthesizeWgslBindingsFromAutoBgl and refineBindingsAgainstAutoBgl preserve BGL visibility', () => {
  const autoBgl = {
    entries: [
      { binding: 0, visibility: 1, buffer: { type: 'uniform', minBindingSize: 128 } },
      { binding: 4, visibility: 2, texture: { sampleType: 'float', viewDimension: '2d' } },
    ],
  };

  const synth = remapPicker.synthesizeWgslBindingsFromAutoBgl(autoBgl, null, false);
  assert.equal(synth.length, 2);
  assert.equal(synth[0].visibility, 1);
  assert.equal(synth[1].visibility, 2);

  const raw = [
    wgslParser.attachBindingVisibility({ binding: 0, kind: 'uniform', minBindingSize: 16 }, 1),
    wgslParser.attachBindingVisibility({ binding: 4, kind: 'texture' }, 3),
  ];
  const refined = remapPicker.refineBindingsAgainstAutoBgl(raw, autoBgl);
  assert.equal(refined[0].minBindingSize, 128);
  assert.equal(refined[0].visibility, 1);
  assert.equal(refined[1].visibility, 2);
});

test('resolvePipelineWgslBindingsForGroup stamps COMPUTE visibility for compute pipelines', () => {
  const csSrc = makeStageUniformWgsl('compute', 'cs_main', 0, 2);
  const shaderModules = new Map([[201, { code: csSrc }]]);
  const handler = {
    processor: { shaderModules, _pipelineMeta: new Map() },
    computePipelineMeta: new Map([[601, { csId: 201, entryPoint: 'cs_main' }]]),
  };

  const bindings = remapPicker.resolvePipelineWgslBindingsForGroup(handler, true, 601, 0);
  assert.ok(bindings.length >= 2);
  for (const b of bindings) {
    assert.equal(b.visibility, 4, `compute binding ${b.binding} must carry COMPUTE visibility`);
  }
});

test('pipeline_packet_codec mergeWgslGroup0Bindings and fillRemapMinBindingSizes preserve VS/FS visibility', () => {
  const merged = pipelineCodec.mergeWgslGroup0Bindings(
    [
      { binding: 0, kind: 'uniform' },
      { binding: 1, kind: 'uniform' },
    ],
    [
      { binding: 1, kind: 'uniform' },
      { binding: 2, kind: 'uniform' },
    ]
  );
  assert.equal(merged.length, 3);
  assert.equal(merged[0].visibility, 1);
  assert.equal(merged[1].visibility, 3);
  assert.equal(merged[2].visibility, 2);

  const filled = pipelineCodec.fillRemapMinBindingSizes(
    merged,
    [{ bindings: [{ group: 0, binding: 0, kind: 'uniform', minBindingSize: 128 }] }],
    null
  );
  assert.equal(filled[0].minBindingSize, 128);
  assert.equal(filled[0].visibility, 1);
  assert.equal(filled[1].visibility, 3);
  assert.equal(filled[2].visibility, 2);
});
