// GpuBindGroupEntry2::swizzle (offset 14) -> sampled texture-view swizzle: decode, the
// texture-component-swizzle feature path, the no-feature fallbacks, and the view cache key.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const swz = require('../web/workers/texture_view_swizzle.js');
const { copyViewDescWithOverrides } = require('../web/workers/bind_group_fallback_resources.js');
const { RenderStatePackets } = require('../web/workers/render_state_packets.js');
const { internTextureViewDesc } = require('../web/workers/bind_group_v2_fastpath.js');
const { buildTextureViewKey } = require('../web/workers/render_pass_packet_codec.js');
const { OPTIONAL_ADAPTER_FEATURES } = require('../web/workers/wgpu_device_recovery.js');

// D3D12 selectors: 0..3 = r/g/b/a, 4 = 0, 5 = 1.
function code(r, g, b, a) {
  return 0x8000 | r | (g << 3) | (b << 6) | (a << 9);
}

// A synthetic 48-byte GpuBindGroupEntry2 with the swizzle at offset 14.
function entryView(swizzle) {
  const view = new DataView(new ArrayBuffer(48));
  view.setUint32(0, 3, true); // binding
  view.setUint16(12, 0, true); // array_index
  view.setUint16(14, swizzle, true);
  return view;
}

function stubHandler(features = []) {
  const warnings = [];
  return {
    device: { features: new Set(features) },
    warnings,
    _recordTelemetryWarningOnce(key, msg) {
      if (!warnings.some((w) => w.key === key)) warnings.push({ key, msg });
    },
  };
}

test('decodes the offset-14 swizzle of synthetic bind-group entries', () => {
  const decode = (c) => swz.decodeViewSwizzle(entryView(c).getUint16(14, true));
  assert.equal(decode(0), null, '0 = identity');
  assert.equal(decode(code(0, 1, 2, 3)), null, 'explicit identity');
  assert.equal(decode(code(2, 1, 0, 3)), 'bgra');
  assert.equal(decode(code(0, 0, 0, 5)), 'rrr1');
  assert.equal(decode(code(4, 4, 4, 0)), '000r');
  assert.equal(decode(code(6, 1, 2, 3)), null, 'invalid selector');
  assert.equal(decode(0x0fff & code(2, 1, 0, 3)), null, 'no present bit');
  assert.equal(swz.classifyViewSwizzle('bgra'), 'permute');
  assert.equal(swz.classifyViewSwizzle('rrrr'), 'broadcast');
  assert.equal(swz.classifyViewSwizzle('rgb1'), 'constant');
});

test('requests texture-component-swizzle as an optional adapter feature', () => {
  assert.ok(OPTIONAL_ADAPTER_FEATURES.includes(swz.TEXTURE_COMPONENT_SWIZZLE_FEATURE));
});

test('feature path sets GPUTextureViewDescriptor.swizzle', () => {
  const handler = stubHandler(['texture-component-swizzle']);
  const tex = { format: 'r8unorm' };
  const base = { dimension: '2d' };
  const out = swz.applySampledViewSwizzle(
    handler, code(0, 0, 0, 5), base, 'r8unorm', tex, null, copyViewDescWithOverrides
  );
  assert.notEqual(out, base);
  assert.deepEqual(out, { dimension: '2d', swizzle: 'rrr1' });
  assert.deepEqual(base, { dimension: '2d' }, 'input desc untouched');
  assert.equal(handler.warnings.length, 0);
});

test('fallback: mappings equal to the identity for the format leave the view alone', () => {
  const handler = stubHandler();
  const base = { dimension: '2d' };
  // r8unorm already reads (r, 0, 0, 1); rg8unorm reads (r, g, 0, 1).
  for (const [c, fmt] of [
    [code(0, 4, 4, 5), 'r8unorm'],
    [code(0, 1, 4, 5), 'rg8unorm'],
    [code(0, 1, 2, 5), 'rg11b10ufloat'],
  ]) {
    assert.equal(
      swz.applySampledViewSwizzle(handler, c, base, fmt, { format: fmt }, null, copyViewDescWithOverrides),
      base,
      fmt
    );
  }
  // With the feature, format-equivalent mappings still avoid a swizzled view (better cache reuse).
  const plan = swz.planViewSwizzle(code(0, 4, 4, 5), 'r8unorm', 'r8unorm', null, true);
  assert.equal(plan.kind, 'identity');
  assert.equal(handler.warnings.length, 0);
});

test('fallback: BGRA<->RGBA through an allowed view format', () => {
  const handler = stubHandler();
  const bgra = code(2, 1, 0, 3);
  // rgba8unorm view of a bgra8unorm texture: the base format is always allowed.
  const out = swz.applySampledViewSwizzle(
    handler, bgra, { format: 'rgba8unorm' }, 'rgba8unorm', { format: 'bgra8unorm' }, null,
    copyViewDescWithOverrides
  );
  assert.deepEqual(out, { format: 'bgra8unorm' });
  // rgba8unorm texture listing bgra8unorm in viewFormats.
  const viaList = swz.planViewSwizzle(bgra, 'rgba8unorm', 'rgba8unorm', ['bgra8unorm'], false);
  assert.equal(viaList.kind, 'format');
  assert.equal(viaList.format, 'bgra8unorm');
  assert.equal(handler.warnings.length, 0);
});

test('fallback: unsupported mappings warn once per mapping, by kind', () => {
  const handler = stubHandler();
  const base = { dimension: '2d' };
  const tex = { format: 'rgba8unorm' };
  const apply = (c) =>
    swz.applySampledViewSwizzle(handler, c, base, 'rgba8unorm', tex, null, copyViewDescWithOverrides);
  assert.equal(apply(code(2, 1, 0, 3)), base, 'bgra without an allowed twin format');
  assert.equal(apply(code(2, 1, 0, 3)), base);
  assert.equal(apply(code(0, 0, 0, 0)), base);
  assert.equal(handler.warnings.length, 2);
  assert.match(handler.warnings[0].msg, /'bgra' \(permute\)/);
  assert.match(handler.warnings[1].msg, /'rrrr' \(broadcast\)/);
});

test('view cache keys differ by swizzle', () => {
  const created = [];
  const tex = {
    format: 'rgba8unorm',
    dimension: '2d',
    createView(desc) {
      const v = { desc: desc ? { ...desc } : undefined };
      created.push(v);
      return v;
    },
  };
  const proc = {
    device: {},
    textures: new Map([[1, tex]]),
    buffers: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    shaderModules: new Map(),
    errors: [],
  };
  const rsp = new RenderStatePackets(proc);
  const plain = rsp.getOrCreateTextureView(tex, { dimension: '2d' });
  const bgra = rsp.getOrCreateTextureView(tex, { dimension: '2d', swizzle: 'bgra' });
  const rrr1 = rsp.getOrCreateTextureView(tex, { dimension: '2d', swizzle: 'rrr1' });
  const swizzleOnly = rsp.getOrCreateTextureView(tex, { swizzle: 'bgra' });
  assert.notEqual(plain, bgra);
  assert.notEqual(bgra, rrr1);
  assert.notEqual(swizzleOnly, rsp.getOrCreateTextureView(tex, null), 'not the default view');
  assert.equal(bgra.desc.swizzle, 'bgra');
  assert.equal(swizzleOnly.desc.swizzle, 'bgra');
  assert.equal(rsp.getOrCreateTextureView(tex, { dimension: '2d', swizzle: 'bgra' }), bgra, 'cache hit');
  assert.equal(rsp.getOrCreateTextureView(tex, { dimension: '2d' }), plain, 'cache hit');

  assert.notEqual(buildTextureViewKey({ dimension: '2d' }), buildTextureViewKey({ dimension: '2d', swizzle: 'bgra' }));
  assert.equal(buildTextureViewKey({ dimension: '2d', swizzle: 'rgba' }), buildTextureViewKey({ dimension: '2d' }));
  const interned = internTextureViewDesc({ dimension: '2d', swizzle: 'bgra' });
  assert.equal(interned.swizzle, 'bgra');
  assert.notEqual(interned, internTextureViewDesc({ dimension: '2d' }));
  assert.equal(copyViewDescWithOverrides({ swizzle: 'bgra' }, { dimension: '2d' }).swizzle, 'bgra');
});
