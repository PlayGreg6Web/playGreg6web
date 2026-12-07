// GpuBindGroupEntry2::swizzle (offset 14) -> sampled texture-view swizzle: decode, the
// texture-component-swizzle feature path (with usage: TEXTURE_BINDING), zero-alloc interning,
// identity 'rgba' stripping, no-feature fallback, twin forwarding, and view cache keys.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const swz = require('../web/workers/texture_view_swizzle.js');
const { copyViewDescWithOverrides } = require('../web/workers/bind_group_fallback_resources.js');
const { RenderStatePackets } = require('../web/workers/render_state_packets.js');
const { internTextureViewDesc } = require('../web/workers/bind_group_v2_fastpath.js');
const {
  buildTextureViewKey,
  createMonomorphicTextureViewDesc,
} = require('../web/workers/render_pass_packet_codec.js');
const { OPTIONAL_ADAPTER_FEATURES } = require('../web/workers/wgpu_device_recovery.js');
const { TextureTwinManager } = require('../web/workers/wgpu_texture_twins.js');

const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x04;
const GPU_TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10;
const GPU_TEXTURE_USAGE_STORAGE_BINDING = 0x08;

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

function makeMockTexture(format = 'rgba8unorm', usage = GPU_TEXTURE_USAGE_TEXTURE_BINDING | GPU_TEXTURE_USAGE_RENDER_ATTACHMENT | GPU_TEXTURE_USAGE_STORAGE_BINDING) {
  const created = [];
  const tex = {
    format,
    dimension: '2d',
    usage,
    width: 64,
    height: 64,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    sampleCount: 1,
    createView(desc) {
      const v = { desc: desc ? { ...desc } : undefined };
      created.push(v);
      return v;
    },
  };
  return { tex, created };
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
  assert.equal(swz.classifyViewSwizzle('rgba'), 'identity');
  assert.equal(swz.classifyViewSwizzle('bgra'), 'permute');
  assert.equal(swz.classifyViewSwizzle('rrrr'), 'broadcast');
  assert.equal(swz.classifyViewSwizzle('rgb1'), 'constant');
});

test('requests texture-component-swizzle as an optional adapter feature', () => {
  assert.ok(OPTIONAL_ADAPTER_FEATURES.includes(swz.TEXTURE_COMPONENT_SWIZZLE_FEATURE));
});

test('feature path interns GPUTextureViewDescriptor.swizzle with zero repeat allocations', () => {
  const handler = stubHandler(['texture-component-swizzle']);
  const tex = { format: 'r8unorm' };
  const base = { dimension: '2d' };
  const out = swz.applySampledViewSwizzle(
    handler, code(0, 0, 0, 5), base, 'r8unorm', tex, null, copyViewDescWithOverrides
  );
  const out2 = swz.applySampledViewSwizzle(
    handler, code(0, 0, 0, 5), base, 'r8unorm', tex, null, copyViewDescWithOverrides
  );
  assert.notEqual(out, base);
  assert.equal(out2, out, 'steady-state call returns exact interned frozen descriptor');
  assert.equal(Object.isFrozen(out), true);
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
    [code(0, 4, 4, 5), 'bc4-r-unorm'],
    [code(0, 1, 4, 5), 'bc5-rg-unorm'],
  ]) {
    assert.equal(
      swz.applySampledViewSwizzle(handler, c, base, fmt, { format: fmt }, null, copyViewDescWithOverrides),
      base,
      fmt
    );
  }
  // With the feature, format-equivalent mappings still avoid a swizzled view (better cache reuse).
  const plan = swz.planViewSwizzle(code(0, 4, 4, 5), 'r8unorm', true);
  assert.equal(plan.kind, 'identity');
  assert.equal(plan.swizzle, null);
  assert.equal(handler.warnings.length, 0);
});

test('fallback: unsupported mappings (including BGRA without feature) warn once per mapping and leave view alone', () => {
  const handler = stubHandler();
  const base = { dimension: '2d' };
  const tex = { format: 'rgba8unorm', viewFormats: ['bgra8unorm'] };
  let warnCalls = 0;
  const origWarn = handler._recordTelemetryWarningOnce;
  handler._recordTelemetryWarningOnce = (key, msg) => {
    warnCalls += 1;
    origWarn(key, msg);
  };
  const apply = (c) =>
    swz.applySampledViewSwizzle(handler, c, base, 'rgba8unorm', tex, null, copyViewDescWithOverrides);
  assert.equal(apply(code(2, 1, 0, 3)), base, 'no dead BGRA view-format branch');
  assert.equal(apply(code(2, 1, 0, 3)), base);
  assert.equal(apply(code(0, 0, 0, 0)), base);
  assert.equal(apply(code(0, 0, 0, 0)), base);
  assert.equal(warnCalls, 2, 'deduplicated before formatting repeat warnings');
  assert.equal(handler.warnings.length, 2);
  assert.match(handler.warnings[0].msg, /'bgra' \(permute\)/);
  assert.match(handler.warnings[1].msg, /'rrrr' \(broadcast\)/);
});

test('RenderStatePackets sets usage: TEXTURE_BINDING for swizzled views, strips rgba, and handles monomorphic descs', () => {
  const { tex } = makeMockTexture('rgba8unorm');
  const proc = {
    device: { features: new Set(['texture-component-swizzle']) },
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
  const defView = rsp.getOrCreateTextureView(tex, null);

  assert.notEqual(plain, bgra);
  assert.notEqual(bgra, rrr1);
  assert.notEqual(swizzleOnly, defView, 'not the default view');
  assert.equal(plain.desc.swizzle, undefined);
  assert.equal(plain.desc.usage, undefined);
  assert.equal(bgra.desc.swizzle, 'bgra');
  assert.equal(bgra.desc.usage, GPU_TEXTURE_USAGE_TEXTURE_BINDING, 'WebGPU spec requires TEXTURE_BINDING usage');
  assert.equal(rrr1.desc.swizzle, 'rrr1');
  assert.equal(rrr1.desc.usage, GPU_TEXTURE_USAGE_TEXTURE_BINDING);
  assert.equal(swizzleOnly.desc.swizzle, 'bgra');
  assert.equal(swizzleOnly.desc.usage, GPU_TEXTURE_USAGE_TEXTURE_BINDING);
  assert.equal(rsp.getOrCreateTextureView(tex, { dimension: '2d', swizzle: 'bgra' }), bgra, 'cache hit');
  assert.equal(rsp.getOrCreateTextureView(tex, { dimension: '2d' }), plain, 'cache hit');

  // Identity 'rgba' swizzle is stripped and shares cache entries with unswizzled views.
  assert.equal(rsp.getOrCreateTextureView(tex, { swizzle: 'rgba' }), defView, 'rgba-only hits default view');
  assert.equal(rsp.getOrCreateTextureView(tex, { dimension: '2d', swizzle: 'rgba' }), plain, 'rgba hits plain view');

  // Monomorphic scratch view descriptor carrying a swizzle never leaks scratch object or drops usage/swizzle.
  const mono = createMonomorphicTextureViewDesc();
  mono.dimension = '2d';
  mono.swizzle = 'grba';
  const fromMono = rsp.getOrCreateTextureView(tex, mono);
  assert.equal(fromMono.desc.dimension, '2d');
  assert.equal(fromMono.desc.swizzle, 'grba');
  assert.equal(fromMono.desc.usage, GPU_TEXTURE_USAGE_TEXTURE_BINDING);
  assert.equal(rsp.getOrCreateTextureView(tex, { dimension: '2d', swizzle: 'grba' }), fromMono);
});

test('RenderStatePackets gates swizzle on device feature and strips swizzle when unsupported', () => {
  const { tex } = makeMockTexture('rgba8unorm');
  const proc = {
    device: { features: new Set() },
    textures: new Map([[1, tex]]),
    buffers: new Map(),
    samplers: new Map(),
    bindGroups: new Map(),
    pipelines: new Map(),
    shaderModules: new Map(),
    errors: [],
  };
  const rsp = new RenderStatePackets(proc);
  const plain = rsp.getOrCreateTextureView(tex, { dimension: '2d', swizzle: 'bgra' });
  assert.equal(plain.desc.swizzle, undefined, 'swizzle omitted without device feature');
  assert.equal(plain.desc.usage, undefined);
  assert.equal(rsp.getOrCreateTextureView(tex, { dimension: '2d' }), plain, 'shares unswizzled cache entry');

  const defFromSwz = rsp.getOrCreateTextureView(tex, { swizzle: 'bgra' });
  assert.equal(defFromSwz.desc.swizzle, undefined, 'default view strips unsupported swizzle');
  assert.equal(rsp.getOrCreateTextureView(tex, null), defFromSwz);
});

test('view keys, interning, and copyViewDescWithOverrides strip identity rgba and intern swizzles', () => {
  assert.notEqual(buildTextureViewKey({ dimension: '2d' }), buildTextureViewKey({ dimension: '2d', swizzle: 'bgra' }));
  assert.equal(buildTextureViewKey({ dimension: '2d', swizzle: 'rgba' }), buildTextureViewKey({ dimension: '2d' }));

  const interned = internTextureViewDesc({ dimension: '2d', swizzle: 'bgra' });
  const internedAgain = internTextureViewDesc({ dimension: '2d', swizzle: 'bgra' });
  assert.equal(interned.swizzle, 'bgra');
  assert.equal(internedAgain, interned, 'swizzled view desc is interned (same reference)');
  assert.notEqual(interned, internTextureViewDesc({ dimension: '2d' }));

  const stripped = internTextureViewDesc({ dimension: '2d', swizzle: 'rgba' });
  assert.equal('swizzle' in stripped, false, 'rgba stripped from interned view desc');
  assert.equal(stripped, internTextureViewDesc({ dimension: '2d' }));
  assert.equal(internTextureViewDesc({ swizzle: 'rgba' }), internTextureViewDesc({}));

  assert.equal(copyViewDescWithOverrides({ swizzle: 'bgra' }, { dimension: '2d' }).swizzle, 'bgra');
  assert.equal('swizzle' in copyViewDescWithOverrides({ swizzle: 'rgba' }, { dimension: '2d' }), false);
  assert.equal('swizzle' in copyViewDescWithOverrides({ swizzle: 'bgra' }, { swizzle: 'rgba' }), false);
});

test('TextureTwinManager forwards swizzle with usage: TEXTURE_BINDING when feature is supported', () => {
  const makeTwinDevice = (features) => ({
    features: new Set(features),
    createTexture(desc) {
      return {
        desc,
        format: desc.format,
        usage: desc.usage,
        createView(viewDesc) {
          return { desc: { ...viewDesc } };
        },
        destroy() {},
      };
    },
  });

  const srcTex = {
    format: 'r16unorm',
    dimension: '2d',
    usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    width: 32,
    height: 32,
    depthOrArrayLayers: 1,
    mipLevelCount: 1,
    sampleCount: 1,
  };

  // With texture-component-swizzle: twin views preserve swizzle + usage: TEXTURE_BINDING and separate cache entries.
  const twinsWith = new TextureTwinManager(makeTwinDevice(['float32-filterable', 'texture-component-swizzle']));
  const plainTwin = twinsWith.getOrCreateTwinView(1, srcTex, null, { dimension: '2d' }, 'float');
  const swzTwin = twinsWith.getOrCreateTwinView(1, srcTex, null, { dimension: '2d', swizzle: 'rrr1' }, 'float');
  const swzTwinHit = twinsWith.getOrCreateTwinView(1, srcTex, null, { dimension: '2d', swizzle: 'rrr1' }, 'float');
  const rgbaTwin = twinsWith.getOrCreateTwinView(1, srcTex, null, { dimension: '2d', swizzle: 'rgba' }, 'float');
  assert.ok(plainTwin && swzTwin);
  assert.notEqual(swzTwin, plainTwin, 'swizzled twin view cached separately');
  assert.equal(swzTwinHit, swzTwin, 'swizzled twin view cache hit');
  assert.equal(rgbaTwin, plainTwin, 'identity rgba shares unswizzled twin view');
  assert.equal(plainTwin.desc.swizzle, undefined);
  assert.equal(plainTwin.desc.usage, undefined);
  assert.equal(swzTwin.desc.swizzle, 'rrr1');
  assert.equal(swzTwin.desc.usage, GPU_TEXTURE_USAGE_TEXTURE_BINDING);

  // Without texture-component-swizzle: twin view omits swizzle and usage.
  const twinsWithout = new TextureTwinManager(makeTwinDevice(['float32-filterable']));
  const fallbackTwin = twinsWithout.getOrCreateTwinView(1, srcTex, null, { dimension: '2d', swizzle: 'rrr1' }, 'float');
  assert.ok(fallbackTwin);
  assert.equal(fallbackTwin.desc.swizzle, undefined);
  assert.equal(fallbackTwin.desc.usage, undefined);
});

test('classic Web Worker VM loads texture_view_swizzle.js via importScripts cleanly twice', () => {
  const workersDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../web/workers');
  const ctx = { console };
  ctx.self = ctx;
  ctx.globalThis = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const full = path.resolve(workersDir, rel);
      vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: full });
    }
  };
  vm.createContext(ctx);
  ctx.importScripts('./texture_view_swizzle.js');
  const first = ctx.PlayGta6TextureViewSwizzle;
  assert.ok(first && typeof first.applySampledViewSwizzle === 'function');
  ctx.importScripts('./texture_view_swizzle.js');
  assert.equal(ctx.PlayGta6TextureViewSwizzle, first, 'double importScripts is idempotent');
  assert.equal(first.decodeViewSwizzle(code(2, 1, 0, 3)), 'bgra');
});
