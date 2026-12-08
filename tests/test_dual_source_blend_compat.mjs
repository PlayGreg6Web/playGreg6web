// Dual-source blending compat (#3253): `src1` blend factors on a single color target need the
// fragment shader's second source as `@location(0) @blend_src(1)`. Translator output exports MRT1
// as `@location(1)`; the worker rewrites that pair, or downgrades src1 -> src when the shader has
// no second source. Synthetic WGSL only.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const dsb = require('../web/workers/dual_source_blend_compat.js');
const { parseFragmentOutputs } = require('../web/workers/pipeline_wgsl_compat.js');

// Shape of translator output for a pixel shader exporting MRT0 and MRT1.
const TWO_SOURCE_FS = `struct FragIn {
@location(0) @interpolate(perspective, center) attr_0_: vec4<f32>,
}
struct PsOut {
@location(0) mrt_0_: vec4<f32>,
@location(1) mrt_1_: vec4<f32>,
}
@fragment
fn fs_main(frag_in: FragIn) -> PsOut {
var ps_out: PsOut;
ps_out.mrt_0_ = frag_in.attr_0_;
ps_out.mrt_1_ = vec4<f32>(0.5f);
return ps_out;
}
`;

const ONE_SOURCE_FS = `@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}
`;

const dualTarget = () => ({
  format: 'rgba8unorm',
  blend: {
    color: { operation: 'add', srcFactor: 'one', dstFactor: 'one-minus-src1-alpha' },
    alpha: { operation: 'add', srcFactor: 'src1-alpha', dstFactor: 'zero' },
  },
});

function fakeHandler() {
  const created = [];
  const warnings = [];
  return {
    created,
    warnings,
    device: {
      createShaderModule(desc) {
        created.push(desc);
        return { label: desc.label };
      },
    },
    _recordTelemetryWarningOnce(key, msg) {
      warnings.push([key, msg]);
    },
  };
}

test('MRT0 + MRT1 struct outputs become a blend_src(0/1) pair at location 0', () => {
  const res = dsb.patchDualSourceBlendWgsl(TWO_SOURCE_FS, 'fs_main', parseFragmentOutputs);
  assert.equal(res.status, 'patched');
  assert.ok(res.psCode.startsWith('enable dual_source_blending;\n'));
  assert.match(res.psCode, /@location\(0\) @blend_src\(0\) mrt_0_: vec4<f32>/);
  assert.match(res.psCode, /@location\(0\) @blend_src\(1\) mrt_1_: vec4<f32>/);
  assert.doesNotMatch(res.psCode, /@location\(1\)/);
  // Fragment inputs keep their locations.
  assert.match(res.psCode, /@location\(0\) @interpolate\(perspective, center\) attr_0_/);
  // Idempotent: a patched shader reports `already`.
  assert.equal(dsb.patchDualSourceBlendWgsl(res.psCode, 'fs_main', parseFragmentOutputs).status, 'already');
});

test('shaders without a usable second source are reported unsupported', () => {
  const single = dsb.patchDualSourceBlendWgsl(ONE_SOURCE_FS, 'fs_main', parseFragmentOutputs);
  assert.equal(single.status, 'unsupported');
  assert.equal(single.reason, 'no-second-source-output');

  const extra = TWO_SOURCE_FS.replace(
    '@location(1) mrt_1_: vec4<f32>,',
    '@location(1) mrt_1_: vec4<f32>,\n@location(2) mrt_2_: vec4<f32>,'
  );
  assert.equal(dsb.patchDualSourceBlendWgsl(extra, 'fs_main', parseFragmentOutputs).reason, 'extra-location-outputs');

  const mixed = TWO_SOURCE_FS.replace('@location(1) mrt_1_: vec4<f32>', '@location(1) mrt_1_: vec4<u32>');
  assert.equal(dsb.patchDualSourceBlendWgsl(mixed, 'fs_main', parseFragmentOutputs).reason, 'source-type-mismatch');
});

test('downgrade maps every src1 factor to its src equivalent and leaves other targets alone', () => {
  const plain = { format: 'rgba8unorm' };
  const targets = [dualTarget(), plain];
  const out = dsb.downgradeDualSourceTargets(targets);
  assert.notEqual(out, targets);
  assert.deepEqual(out[0].blend, {
    color: { operation: 'add', srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    alpha: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'zero' },
  });
  assert.equal(out[1], plain);
  assert.equal(targets[0].blend.color.dstFactor, 'one-minus-src1-alpha');
  const noDual = [plain];
  assert.equal(dsb.downgradeDualSourceTargets(noDual), noDual);
});

test('resolveDualSourceBlendStage patches once per shader and keeps src1 factors', () => {
  const handler = fakeHandler();
  const base = { label: 'base' };
  const targets = [dualTarget()];
  const first = dsb.resolveDualSourceBlendStage(handler, 'fsA', base, TWO_SOURCE_FS, 'fs_main', targets, parseFragmentOutputs);
  const second = dsb.resolveDualSourceBlendStage(handler, 'fsA', base, TWO_SOURCE_FS, 'fs_main', targets, parseFragmentOutputs);
  assert.equal(first.patched, true);
  assert.equal(first.downgraded, false);
  assert.equal(first.targets, targets);
  assert.equal(second.fragmentModule, first.fragmentModule);
  assert.equal(handler.created.length, 1);
  assert.match(handler.created[0].code, /@blend_src\(1\)/);
  assert.equal(handler.warnings.length, 0);
});

test('resolveDualSourceBlendStage falls back to src factors with a one-time warning', () => {
  const handler = fakeHandler();
  const base = { label: 'base' };
  const targets = [dualTarget()];
  for (let i = 0; i < 3; i += 1) {
    const res = dsb.resolveDualSourceBlendStage(handler, 'fsB', base, ONE_SOURCE_FS, 'fs_main', targets, parseFragmentOutputs);
    assert.equal(res.fragmentModule, base);
    assert.equal(res.downgraded, true);
    assert.equal(res.targets[0].blend.color.dstFactor, 'one-minus-src-alpha');
  }
  assert.equal(handler.created.length, 0);
  assert.equal(handler.warnings.length, 1);
  assert.match(handler.warnings[0][1], /no-second-source-output/);
});

test('targets without src1 factors pass through untouched', () => {
  const handler = fakeHandler();
  const base = { label: 'base' };
  const targets = [{ format: 'rgba8unorm', blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one' }, alpha: {} } }];
  const res = dsb.resolveDualSourceBlendStage(handler, 'fsC', base, TWO_SOURCE_FS, 'fs_main', targets, parseFragmentOutputs);
  assert.equal(res.fragmentModule, base);
  assert.equal(res.targets, targets);
  assert.equal(handler.created.length, 0);
});

test('#3379 device without dual-source-blending feature downgrades src1 -> src without emitting invalid enable directive', () => {
  const handler = fakeHandler();
  handler.device.features = new Set();
  const base = { label: 'base' };
  const targets = [dualTarget()];
  const res = dsb.resolveDualSourceBlendStage(handler, 'fsNoFeat', base, TWO_SOURCE_FS, 'fs_main', targets, parseFragmentOutputs);
  assert.equal(res.patched, false);
  assert.equal(res.downgraded, true);
  assert.equal(res.fragmentModule, base);
  assert.equal(res.targets[0].blend.color.dstFactor, 'one-minus-src-alpha');
  assert.equal(handler.created.length, 0);
  assert.equal(handler.warnings.length, 1);

  const supportedHandler = fakeHandler();
  supportedHandler.device.features = new Set(['dual-source-blending']);
  const resOk = dsb.resolveDualSourceBlendStage(supportedHandler, 'fsWithFeat', base, TWO_SOURCE_FS, 'fs_main', targets, parseFragmentOutputs);
  assert.equal(resOk.patched, true);
  assert.equal(resOk.downgraded, false);
  assert.equal(supportedHandler.created.length, 1);
});
