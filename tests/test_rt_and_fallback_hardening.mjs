import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

import * as rtBvhPrelude from '../web/workers/rt_bvh_prelude.js';

const require = createRequire(import.meta.url);
const rtPoolMod = require('../web/workers/rt_pool.js');
const routerMod = require('../web/workers/shader_fallback_router.js');
const fallbackShadersMod = require('../web/workers/wgpu_fallback_shaders.js');
const enumTablesMod = require('../web/workers/wgpu_enum_tables.js');
const reflectionLayoutMod = require('../web/workers/reflection_layout_builder.js');

const REPO_ROOT = path.resolve(fileURLToPath(new URL('..', import.meta.url)));

function readRepoFile(relPath) {
  return readFileSync(path.join(REPO_ROOT, relPath), 'utf8');
}

function createMockRtDevice(options = {}) {
  const createdTextures = [];
  let nextTexId = 1;
  let nextViewId = 1;
  const device = {
    features: options.features !== undefined ? options.features : undefined,
    limits: options.limits || {
      maxTextureDimension1D: 8192,
      maxTextureDimension2D: 8192,
      maxTextureDimension3D: 2048,
      maxTextureArrayLayers: 256,
    },
    createTexture(desc) {
      const texId = nextTexId++;
      const tex = {
        kind: 'GPUTexture',
        mockId: texId,
        desc,
        destroyed: false,
        destroyCount: 0,
        viewCreateCount: 0,
        createView(viewDesc) {
          tex.viewCreateCount += 1;
          return {
            kind: 'GPUTextureView',
            viewId: nextViewId++,
            textureMockId: texId,
            viewDesc: viewDesc || null,
          };
        },
        destroy() {
          tex.destroyCount += 1;
          tex.destroyed = true;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
  };
  return { device, createdTextures };
}

function extractCppPreludeWgsl(cppSource) {
  const fnIdx = cppSource.indexOf('const char* prelude_wgsl()');
  assert.notEqual(fnIdx, -1);
  const startMarker = 'R"WGSL(';
  const endMarker = ')WGSL"';
  const startIdx = cppSource.indexOf(startMarker, fnIdx);
  const endIdx = cppSource.indexOf(endMarker, startIdx + startMarker.length);
  return cppSource.slice(startIdx + startMarker.length, endIdx).replace(/\r\n/g, '\n');
}

function assertBalancedWgslDelimiters(wgsl, label) {
  let braceDepth = 0;
  let parenDepth = 0;
  for (let i = 0; i < wgsl.length; i += 1) {
    const c = wgsl[i];
    if (c === '{') braceDepth += 1;
    else if (c === '}') braceDepth -= 1;
    else if (c === '(') parenDepth += 1;
    else if (c === ')') parenDepth -= 1;
    assert.ok(braceDepth >= 0, `${label}: unbalanced closing brace at ${i}`);
    assert.ok(parenDepth >= 0, `${label}: unbalanced closing paren at ${i}`);
  }
  assert.equal(braceDepth, 0, `${label}: unclosed braces`);
  assert.equal(parenDepth, 0, `${label}: unclosed parens`);
}

// ============================================================================
// 1. rt_pool.js: bounded viewCache LRU, stale handle guards, DXGI 3D formats,
//    STORAGE_BINDING sRGB viewFormat safety, MSAA format clamp, device-lost reset
// ============================================================================

test('rt_pool: per-target viewCache enforces bounded LRU eviction and accurate viewsCached count', () => {
  const { RenderTargetPool, DEFAULT_MAX_CACHED_VIEWS_PER_TARGET } = rtPoolMod;
  assert.equal(DEFAULT_MAX_CACHED_VIEWS_PER_TARGET, 64);

  const { device } = createMockRtDevice();
  const pool = new RenderTargetPool({ device, maxCachedViewsPerTarget: 3 });

  const rt = pool.acquire({
    width: 128,
    height: 128,
    depthOrArrayLayers: 8,
    format: 'rgba16float',
  });

  // 1 default view already cached at acquire time.
  assert.equal(pool.getStats().viewsCached, 1);

  const v0 = rt.getSliceView(0, 0, '2d');
  const v1 = rt.getSliceView(1, 0, '2d');
  const v2 = rt.getSliceView(2, 0, '2d');
  assert.equal(pool.getStats().viewsCached, 4); // 1 default + 3 sub-views

  // Touch slice 0 so slice 1 becomes the LRU victim.
  assert.equal(rt.getSliceView(0, 0, '2d'), v0);

  // Adding slice 3 must evict slice 1 (oldest), keeping count bounded at 1 + 3 = 4.
  const v3 = rt.getSliceView(3, 0, '2d');
  assert.ok(v3 && v3 !== v1 && v3 !== v2);
  assert.equal(pool.getStats().viewsCached, 4);

  // Slice 0 and slice 2 remain hits; slice 1 was evicted and recreates.
  assert.equal(rt.getSliceView(0, 0, '2d'), v0);
  assert.equal(rt.getSliceView(2, 0, '2d'), v2);
  const v1Again = rt.getSliceView(1, 0, '2d');
  assert.notEqual(v1Again, v1);
  assert.equal(pool.getStats().viewsCached, 4);

  pool.destroy();
  assert.equal(pool.getStats().viewsCached, 0);
});

test('rt_pool: stale RenderTargetHandle view accessors reject re-leased textures', () => {
  const { RenderTargetPool } = rtPoolMod;
  const { device } = createMockRtDevice();
  const pool = new RenderTargetPool({ device });

  const h1 = pool.acquire({ width: 64, height: 64, format: 'depth24plus-stencil8' });
  assert.ok(h1.getDepthView());
  assert.ok(h1.getStencilView());
  assert.equal(pool.release(h1), true);

  // Re-acquire same pooled texture under a new lease token.
  const h2 = pool.acquire({ width: 64, height: 64, format: 'depth24plus-stencil8' });
  assert.equal(h2.id, h1.id);

  // Stale handle h1 must not mint/read views while h2 owns the active lease.
  assert.equal(h1.getView({ aspect: 'depth-only' }), null);
  assert.equal(h1.getDepthView(), null);
  assert.equal(h1.getStencilView(), null);
  assert.equal(h1.getSrgbView(), null);
  assert.equal(h1.getSliceView(0, 0), null);
  assert.equal(pool.getView(h1), null);

  // Active owner h2 continues working cleanly.
  assert.ok(h2.getDepthView());
  assert.ok(h2.getStencilView());

  pool.destroy();
});

test('rt_pool: 3D Xbox/D3D12 format aliases, snorm8 fallback, STORAGE_BINDING sRGB strip, and 32-bit MSAA clamp', () => {
  const {
    RenderTargetPool,
    normalizeRenderTargetFormat,
    resolveRenderTargetFormatForDevice,
    TEXTURE_USAGE,
  } = rtPoolMod;

  // Complete 3D Xbox/D3D12 DXGI render-target & typeless alias parity
  const aliasCases = [
    ['DXGI_FORMAT_R8G8B8A8_TYPELESS', 'rgba8unorm'],
    ['DXGI_FORMAT_B8G8R8A8_TYPELESS', 'bgra8unorm'],
    ['DXGI_FORMAT_B8G8R8X8_UNORM', 'bgra8unorm'],
    ['DXGI_FORMAT_B8G8R8X8_UNORM_SRGB', 'bgra8unorm-srgb'],
    ['DXGI_FORMAT_B8G8R8X8_TYPELESS', 'bgra8unorm'],
    ['DXGI_FORMAT_R16G16B16A16_TYPELESS', 'rgba16float'],
    ['DXGI_FORMAT_R32G32B32A32_TYPELESS', 'rgba32float'],
    ['DXGI_FORMAT_R32G32_TYPELESS', 'rg32float'],
    ['DXGI_FORMAT_R16G16_TYPELESS', 'rg16float'],
    ['DXGI_FORMAT_R32_TYPELESS', 'r32float'],
    ['DXGI_FORMAT_R16_TYPELESS', 'r16float'],
    ['DXGI_FORMAT_R8G8_TYPELESS', 'rg8unorm'],
    ['DXGI_FORMAT_R8_TYPELESS', 'r8unorm'],
    ['DXGI_FORMAT_R10G10B10A2_TYPELESS', 'rgb10a2unorm'],
    ['DXGI_FORMAT_R24_UNORM_X8_TYPELESS', 'depth24plus-stencil8'],
    ['DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS', 'depth32float-stencil8'],
    ['DXGI_FORMAT_D16_UNORM_S8_UINT', 'depth24plus-stencil8'],
    ['DXGI_FORMAT_R16_UNORM_X8_TYPELESS', 'depth24plus-stencil8'],
    ['DXGI_FORMAT_X16_TYPELESS_G8_UINT', 'depth24plus-stencil8'],
    ['DXGI_FORMAT_R10G10B10_7E3_A2_FLOAT', 'rgba16float'],
    ['DXGI_FORMAT_R10G10B10_6E4_A2_FLOAT', 'rgba16float'],
    ['DXGI_FORMAT_A8_UNORM', 'rgba8unorm'],
    ['DXGI_FORMAT_B5G5R5A1_UNORM', 'rgba8unorm'],
    ['DXGI_FORMAT_B4G4R4A4_UNORM', 'rgba8unorm'],
  ];
  for (const [alias, expected] of aliasCases) {
    assert.equal(normalizeRenderTargetFormat(alias), expected, `alias ${alias}`);
  }

  // snorm8 RENDER_ATTACHMENT fallback without texture-formats-tier1
  const bareFeatures = new Set();
  const tier1Features = new Set(['texture-formats-tier1']);
  for (const [snormFmt, expectedFallback] of [
    ['r8snorm', 'r16float'],
    ['rg8snorm', 'rg16float'],
    ['rgba8snorm', 'rgba16float'],
  ]) {
    const noTier1 = resolveRenderTargetFormatForDevice(snormFmt, {
      deviceFeatures: bareFeatures,
      usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING,
    });
    assert.equal(noTier1.format, expectedFallback);
    assert.equal(noTier1.formatFallback, true);
    const withTier1 = resolveRenderTargetFormatForDevice(snormFmt, {
      deviceFeatures: tier1Features,
      usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING,
    });
    assert.equal(withTier1.format, snormFmt);
    assert.equal(withTier1.formatFallback, false);
  }

  // STORAGE_BINDING textures must strip -srgb viewFormats even when autoIncludeSrgbSibling is true
  const { device, createdTextures } = createMockRtDevice({ features: bareFeatures });
  const pool = new RenderTargetPool({ device, autoIncludeSrgbSibling: true });
  const uavRt = pool.acquire({
    width: 128,
    height: 128,
    format: 'rgba8unorm',
    usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.STORAGE_BINDING | TEXTURE_USAGE.TEXTURE_BINDING,
    viewFormats: ['rgba8unorm-srgb'],
  });
  assert.deepEqual(uavRt.desc.viewFormats, []);
  assert.equal(createdTextures[0].desc.viewFormats, undefined);

  // 32-bit float/integer formats cannot use sampleCount: 4 in WebGPU
  const f32Msaa = pool.acquire({
    width: 64,
    height: 64,
    format: 'rgba32float',
    sampleCount: 4,
  });
  assert.equal(f32Msaa.desc.sampleCount, 1);
  assert.equal(pool.getStats().sampleCountNormalizeCount, 1);

  pool.destroy();
});

test('rt_pool: device-lost reset({ device, deviceFeatures }) destroys all textures and adopts new device features', () => {
  const { RenderTargetPool } = rtPoolMod;
  const oldMock = createMockRtDevice({ features: new Set() });
  const newMock = createMockRtDevice({
    features: new Set(['depth32float-stencil8', 'rg11b10ufloat-renderable', 'texture-formats-tier1']),
    limits: { maxTextureDimension2D: 16384 },
  });

  const pool = new RenderTargetPool({ device: oldMock.device, deviceFeatures: oldMock.device.features });
  const active = pool.acquire({ width: 256, height: 256, format: 'rg11b10ufloat' });
  const idle = pool.acquire({ width: 128, height: 128, format: 'depth32float-stencil8' });
  assert.equal(active.desc.format, 'rgba16float'); // fell back on old device
  assert.equal(idle.desc.format, 'depth24plus-stencil8');
  pool.release(idle);

  const destroyedCount = pool.reset({ device: newMock.device, resetStats: true });
  assert.equal(destroyedCount, 2);
  assert.equal(oldMock.createdTextures[0].destroyCount, 1);
  assert.equal(oldMock.createdTextures[1].destroyCount, 1);
  assert.equal(active.destroyed, true);
  assert.equal(idle.destroyed, true);
  assert.equal(pool.getStats().activeCount, 0);
  assert.equal(pool.getStats().idleCount, 0);
  assert.equal(pool.maxTextureDimension2D, 16384);

  // New device has the optional features, so no fallback occurs after recovery.
  const recoveredHdr = pool.acquire({ width: 256, height: 256, format: 'rg11b10ufloat' });
  const recoveredDepth = pool.acquire({ width: 128, height: 128, format: 'depth32float-stencil8' });
  assert.equal(recoveredHdr.desc.format, 'rg11b10ufloat');
  assert.equal(recoveredDepth.desc.format, 'depth32float-stencil8');

  pool.destroy();
  assert.equal(newMock.createdTextures[0].destroyCount, 1);
  assert.equal(newMock.createdTextures[1].destroyCount, 1);
  // Idempotent destroy does not double-destroy.
  pool.destroy();
  assert.equal(newMock.createdTextures[0].destroyCount, 1);
});

// ============================================================================
// 2. rt_bvh_prelude.js: WGSL safety, C++ parity, group 3 binding 16..21 vs 5/6
// ============================================================================

test('rt_bvh_prelude: C++ & inline WGSL parity, bounded loops, NaN/empty guards, and group 3 layout parity', () => {
  const cppSrc = readRepoFile('runtime/gpu/rt_bvh.cpp');
  const cppPrelude = extractCppPreludeWgsl(cppSrc);

  assert.equal(rtBvhPrelude.RT_BVH_PRELUDE_WGSL, cppPrelude);
  assert.equal(fallbackShadersMod.INLINE_RT_BVH_PRELUDE_WGSL, rtBvhPrelude.RT_BVH_PRELUDE_WGSL);
  assert.equal(rtBvhPrelude.RT_BVH_PRELUDE_VERSION, fallbackShadersMod.INLINE_RT_BVH_PRELUDE_VERSION);

  // WGSL structural safety: balanced delimiters, no unbounded while/loop constructs,
  // explicit NaN/empty-box/unmapped-page/empty-child guards.
  assertBalancedWgslDelimiters(rtBvhPrelude.RT_BVH_PRELUDE_WGSL, 'RT_BVH_PRELUDE_WGSL');
  assert.equal(/\bwhile\s*\(/.test(rtBvhPrelude.RT_BVH_PRELUDE_WGSL), false, 'no unbounded while loops');
  assert.equal(/\bloop\s*\{/.test(rtBvhPrelude.RT_BVH_PRELUDE_WGSL), false, 'no unbounded loop blocks');
  assert.ok(rtBvhPrelude.RT_BVH_PRELUDE_WGSL.includes('mn[a] > mx[a]'));
  assert.ok(rtBvhPrelude.RT_BVH_PRELUDE_WGSL.includes('if (e0 == 0u)'));
  assert.ok(rtBvhPrelude.RT_BVH_PRELUDE_WGSL.includes('if (ptr[i] == 0xffffffffu)'));
  assert.ok(rtBvhPrelude.RT_BVH_PRELUDE_WGSL.includes('if (kind >= 6u)'));

  // Exact @group(3) @binding(16..21) parity with wgpu_enum_tables & reflection_layout_builder (ro_pack=5, st_spill=6)
  assert.equal(rtBvhPrelude.RT_ARENA_GROUP_INDEX, enumTablesMod.RT_ARENA_GROUP_INDEX);
  assert.equal(rtBvhPrelude.RT_ARENA_BINDING_MIN, enumTablesMod.RT_ARENA_BINDING_MIN);
  assert.equal(rtBvhPrelude.RT_ARENA_BINDING_MAX, enumTablesMod.RT_ARENA_BINDING_MAX);
  assert.equal(rtBvhPrelude.RO_PACK_BINDING, 5);
  assert.equal(rtBvhPrelude.ST_SPILL_BINDING, 6);
  assert.equal(rtBvhPrelude.RT_ARENA_BINDINGS.length, 6);

  const rtEntries = rtBvhPrelude.buildRtArenaBindGroupLayoutEntries(0x7);
  assert.deepEqual(
    rtEntries.map((e) => [e.binding, e.buffer.type]),
    [
      [16, 'storage'],
      [17, 'storage'],
      [18, 'storage'],
      [19, 'storage'],
      [20, 'read-only-storage'],
      [21, 'storage'],
    ]
  );

  // Merge RT arena bindings (16..21) alongside ro_pack (5) and st_spill (6) in reflection_layout_builder
  const merged = reflectionLayoutMod.buildBindGroupLayoutDescriptors([
    {
      stage: 'compute',
      entryPoint: 'cs_rt',
      has_ro_pack: true,
      has_st_spill: true,
      bindGroupLayouts: [{ group: 3, entries: rtEntries }],
    },
  ]);
  assert.equal(merged.length, 4);
  assert.deepEqual(
    merged[3].entries.map((e) => [e.binding, e.buffer.type]),
    [
      [5, 'read-only-storage'],
      [6, 'storage'],
      [16, 'storage'],
      [17, 'storage'],
      [18, 'storage'],
      [19, 'storage'],
      [20, 'read-only-storage'],
      [21, 'storage'],
    ]
  );

  // Directive + same-line block comment stays intact before prelude
  const dirWithBlockComment =
    'enable f16; /* half floats */\n@compute @workgroup_size(1) fn main() { _ = pg6_load32(vec2<u32>(0u)); }';
  const applied = rtBvhPrelude.applyRtBvhPrelude(dirWithBlockComment);
  assert.ok(applied.startsWith('enable f16; /* half floats */\n' + rtBvhPrelude.RT_BVH_PRELUDE_WGSL));
  assert.equal(fallbackShadersMod.applyRtBvhPreludeInline(dirWithBlockComment), applied);

  // globalThis.PlayGta6RtBvhPrelude is published for classic Worker sync resolution
  assert.equal(globalThis.PlayGta6RtBvhPrelude.applyRtBvhPrelude, rtBvhPrelude.applyRtBvhPrelude);
  assert.equal(globalThis.PlayGta6RtBvhPrelude.RT_ARENA_BINDINGS, rtBvhPrelude.RT_ARENA_BINDINGS);

  // Bounded LRU cache eviction & clear
  rtBvhPrelude.clearRtBvhPreludeCache();
  for (let i = 0; i < rtBvhPrelude.MAX_RT_BVH_PRELUDE_CACHE_ENTRIES + 25; i += 1) {
    rtBvhPrelude.applyRtBvhPrelude(
      `@compute @workgroup_size(1) fn main_${i}() { _ = pg6_load32(vec2<u32>(${i}u, 0u)); }`
    );
  }
  const cacheStats = rtBvhPrelude.getRtBvhPreludeCacheStats();
  assert.ok(cacheStats.entries <= rtBvhPrelude.MAX_RT_BVH_PRELUDE_CACHE_ENTRIES);
  rtBvhPrelude.clearRtBvhPreludeCache();
  assert.equal(rtBvhPrelude.getRtBvhPreludeCacheStats().entries, 0);
});

// ============================================================================
// 3. shader_fallback_router.js & wgpu_fallback_shaders.js:
//    WGSL safety, target format/depth/MSAA matching, bounded sets, device-lost
// ============================================================================

test('shader_fallback_router: default fallback WGSL parity, f16 enable, flat integer interp, MRT/integer FS, bounded sets & onDeviceLost', () => {
  const {
    BUILTIN_FALLBACK_WGSL,
    buildInterstageFallbackVertexWgsl,
    buildFallbackFragmentWgslForTargets,
    ShaderFallbackRouter,
  } = routerMod;

  // Default fallback VS stays byte-identical to tools/gen_fallback_shaders.py parity contract
  assert.ok(BUILTIN_FALLBACK_WGSL.vertex.includes('let p = positions[vertex_index];'));
  assertBalancedWgslDelimiters(BUILTIN_FALLBACK_WGSL.vertex, 'BUILTIN_FALLBACK_WGSL.vertex');
  assertBalancedWgslDelimiters(BUILTIN_FALLBACK_WGSL.fragment, 'BUILTIN_FALLBACK_WGSL.fragment');
  assertBalancedWgslDelimiters(BUILTIN_FALLBACK_WGSL.compute, 'BUILTIN_FALLBACK_WGSL.compute');

  // Interstage fallback VS emits `enable f16;` for f16 varyings and forces @interpolate(flat) on integer I/O
  const f16AndIntVs = buildInterstageFallbackVertexWgsl({
    locations: [
      { location: 0, type: 'vec2<f16>' },
      { location: 1, type: 'u32', interpolate: 'linear' },
      { location: 2, type: 'vec4<i32>', interpolate: 'perspective' },
      { location: 3, type: 'vec4<f32>', interpolate: 'bogus_mode' },
    ],
  });
  assert.ok(f16AndIntVs.startsWith('enable f16;\n'));
  assert.ok(f16AndIntVs.includes('@location(1) @interpolate(flat) param_1_: u32,'));
  assert.ok(f16AndIntVs.includes('@location(2) @interpolate(flat) param_2_: vec4<i32>,'));
  assert.equal(f16AndIntVs.includes('bogus_mode'), false);
  assertBalancedWgslDelimiters(f16AndIntVs, 'f16AndIntVs');

  // Target-format-matching fallback fragment WGSL
  assert.equal(buildFallbackFragmentWgslForTargets([]), null);
  assert.equal(buildFallbackFragmentWgslForTargets([null, null]), null);
  assert.equal(buildFallbackFragmentWgslForTargets(['rgba8unorm']), BUILTIN_FALLBACK_WGSL.fragment);

  const uintFs = buildFallbackFragmentWgslForTargets(['r32uint']);
  assert.ok(uintFs.includes('-> @location(0) vec4<u32>'));
  assertBalancedWgslDelimiters(uintFs, 'uintFs');

  const sintFs = buildFallbackFragmentWgslForTargets(['rgba16sint']);
  assert.ok(sintFs.includes('-> @location(0) vec4<i32>'));
  assertBalancedWgslDelimiters(sintFs, 'sintFs');

  const mrtFs = buildFallbackFragmentWgslForTargets(['rgba16float', null, 'r32uint', 'rg16sint']);
  assert.ok(mrtFs.includes('struct FsOut'));
  assert.ok(mrtFs.includes('@location(0) target_0: vec4<f32>,'));
  assert.equal(mrtFs.includes('@location(1)'), false);
  assert.ok(mrtFs.includes('@location(2) target_2: vec4<u32>,'));
  assert.ok(mrtFs.includes('@location(3) target_3: vec4<i32>,'));
  assertBalancedWgslDelimiters(mrtFs, 'mrtFs');

  // Strict boundedness across all tracking maps under high-cardinality churn
  const pack = new Map([['0x000000000000aaaa', '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }']]);
  const router = new ShaderFallbackRouter({
    packLoader: pack,
    maxTrackedMissingHashes: 10,
    maxMissingHashes: 8,
    maxCategorizedMissingHashes: 12,
    maxCompileFailureEntries: 6,
    maxResolveCacheEntries: 16,
    maxRealShaders: 5,
  });

  for (let i = 1; i <= 40; i += 1) {
    router.resolve(BigInt(0x1000 + i), 'fragment');
    router.recordCompileFailure(BigInt(0x2000 + i), 'vertex', 'tint_error');
    router.registerRealShader(BigInt(0x3000 + i), 'fragment', { label: `real_${i}` });
  }
  const st = router.getStats();
  assert.ok(st.uniqueMissing <= 10);
  assert.ok(st.missingUniqueHashes <= 8);
  assert.ok(st.compileFailureEntries <= 6);
  assert.ok(router.getResolveCacheStats().entries <= 16);
  assert.ok(router.getMissingShaderSummary().uniqueMissingHashes <= 12);
  assert.ok(router.getRealShaderGuardStats().registeredRealShaders <= 5);

  // onDeviceLost clears compile failures and resolve cache while preserving packLoader
  router.recordCompileFailure(0xaaaan, 'fragment', 'device_lost_compile');
  assert.equal(router.hasCompileFailure(0xaaaan), true);
  router.onDeviceLost();
  assert.equal(router.hasCompileFailure(0xaaaan), false);
  assert.equal(router.getResolveCacheStats().entries, 0);
  const resolvedAfterLost = router.resolve(0xaaaan, 'fragment');
  assert.equal(resolvedAfterLost.source, 'pack');

  router.destroy();
});

test('wgpu_fallback_shaders: specialized pipeline matches render-pass color/depth/MSAA/integer targets and resets cleanly on device-lost', () => {
  const { WgpuFallbackShaders, FALLBACK_PROFILE } = fallbackShadersMod;
  const { ShaderFallbackRouter } = routerMod;

  const createdPipelines = [];
  const createdShaders = [];
  const createdBindGroups = [];
  let handle = 1;
  const device = {
    createShaderModule(desc) {
      const m = { kind: 'GPUShaderModule', id: handle++, code: desc.code };
      createdShaders.push(m);
      return m;
    },
    createRenderPipeline(desc) {
      const p = {
        kind: 'GPURenderPipeline',
        id: handle++,
        desc,
        getBindGroupLayout(g) {
          return { kind: 'GPUBindGroupLayout', pipeId: p.id, group: g };
        },
      };
      createdPipelines.push(p);
      return p;
    },
    createBindGroup(desc) {
      const bg = { kind: 'GPUBindGroup', id: handle++, desc };
      createdBindGroups.push(bg);
      return bg;
    },
  };

  const router = new ShaderFallbackRouter();
  const vsOrig = { module: { id: 'vs0' }, code: 'orig-vs', source: 'builtin', entryPoint: 'vs_main' };
  const fsOrig = { module: { id: 'fs0' }, code: 'orig-fs', source: 'builtin', entryPoint: 'fs_main' };

  const processor = {
    device,
    shaderFallbackRouter: router,
    pipelines: new Map(),
    _specializedFallbackPipelines: new Map(),
    _specializedFallbackBindGroups: new Map(),
    _specializedFallbackShaderModules: new Map(),
    _defaultFallbackSamplers: new Map(),
    _fallbackProfileCounts: {},
    _lastFallbackProfile: null,
    _presentState: { specializedActiveKey: 'stale-key' },
    _activeRenderPassInfo: null,
    _gpuStallWarnMs: 0,
    _getRenderTargetFormat: () => 'bgra8unorm',
    _recordFallbackProfileUsage(p) {
      this._lastFallbackProfile = p;
    },
    ensureShaderModule(id) {
      return id === 1 ? vsOrig : id === 2 ? fsOrig : null;
    },
  };

  const pipeMeta = {
    id: 77,
    vsShaderId: 1,
    fsShaderId: 2,
    topology: 'triangle-list',
    fallbackProfile: FALLBACK_PROFILE.DEFAULT,
    isFallback: true,
  };

  const coord = new WgpuFallbackShaders();

  // 1. 3D MRT + depth32float + 4x MSAA pass
  processor._activeRenderPassInfo = {
    colorFormats: ['rgba16float', 'rgba8unorm'],
    depthFormat: 'depth32float',
    sampleCount: 4,
  };
  const specMrt = coord.getOrCreateSpecializedFallbackPipeline(
    processor,
    pipeMeta,
    FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV
  );
  assert.ok(specMrt && specMrt.changed && specMrt.pipeline);
  assert.deepEqual(specMrt.pipeline.desc.fragment.targets, [
    { format: 'rgba16float' },
    { format: 'rgba8unorm', writeMask: 0 },
  ]);
  assert.deepEqual(specMrt.pipeline.desc.depthStencil, {
    format: 'depth32float',
    depthWriteEnabled: false,
    depthCompare: 'always',
  });
  assert.deepEqual(specMrt.pipeline.desc.multisample, { count: 4 });

  // 2. Depth-only shadow pass must omit fragment stage and match depthFormat
  processor._activeRenderPassInfo = {
    colorFormats: [],
    depthFormat: 'depth32float',
    sampleCount: 1,
  };
  const specDepthOnly = coord.getOrCreateSpecializedFallbackPipeline(
    processor,
    pipeMeta,
    FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV
  );
  assert.ok(specDepthOnly && specDepthOnly.changed && specDepthOnly.pipeline !== specMrt.pipeline);
  assert.equal(specDepthOnly.pipeline.desc.fragment, undefined);
  assert.equal(specDepthOnly.pipeline.desc.depthStencil.format, 'depth32float');

  // 3. Stencil-only depthStencil omits depthCompare
  processor._activeRenderPassInfo = {
    colorFormats: ['rgba8unorm'],
    depthFormat: 'stencil8',
    sampleCount: 1,
  };
  const specStencil = coord.getOrCreateSpecializedFallbackPipeline(
    processor,
    pipeMeta,
    FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV
  );
  assert.deepEqual(specStencil.pipeline.desc.depthStencil, {
    format: 'stencil8',
    depthWriteEnabled: false,
  });

  // 4. Integer color target slot 0 synthesizes matching vec4<u32> fallback FS
  processor._activeRenderPassInfo = {
    colorFormats: ['r32uint'],
    depthFormat: null,
    sampleCount: 1,
  };
  const specUint = coord.getOrCreateSpecializedFallbackPipeline(
    processor,
    pipeMeta,
    FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV
  );
  assert.ok(specUint && specUint.pipeline);
  assert.ok(specUint.pipeline.desc.fragment.module.code.includes('vec4<u32>'));

  // 5. Specialized bind groups separate cache keys by groupIndex and invalidate cleanly
  const bgMeta = { id: 9, entries: [{ binding: 0, resource: { buffer: {} } }], hasSampler: false };
  const bgG0 = coord.getOrCreateSpecializedBindGroup(
    processor,
    77,
    FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    specMrt.pipeline,
    0,
    bgMeta
  );
  const bgG1 = coord.getOrCreateSpecializedBindGroup(
    processor,
    77,
    FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV,
    specMrt.pipeline,
    1,
    bgMeta
  );
  assert.notEqual(bgG0, bgG1);
  assert.equal(bgG0.desc.layout.group, 0);
  assert.equal(bgG1.desc.layout.group, 1);

  coord.invalidateSpecializedBindGroupsFor(processor, 9);
  assert.equal(processor._specializedFallbackBindGroups.size, 0);

  // 6. onDeviceLost clears specialized pipelines, shader modules, specializedActiveKey, and router compile failures
  router.recordCompileFailure(0x1234n, 'vertex', 'compile_failed');
  processor._presentState.specializedActiveKey = specMrt.cacheKey;
  coord.onDeviceLost(processor);
  assert.equal(processor._specializedFallbackPipelines.size, 0);
  assert.equal(processor._specializedFallbackShaderModules.size, 0);
  assert.equal(processor._defaultFallbackSamplers.size, 0);
  assert.equal(processor._presentState.specializedActiveKey, null);
  assert.equal(router.hasCompileFailure(0x1234n), false);
});

// ============================================================================
// 4. wgpu_enum_tables.js: complete D3D12 / DXGI -> WebGPU parity & capabilities
// ============================================================================

test('wgpu_enum_tables: complete D3D12/DXGI -> WebGPU mapping parity with zero undefined on valid 3D states', () => {
  const {
    D3D12_BLEND_TO_WGPU,
    D3D12_BLEND_OP_TO_WGPU,
    D3D12_COMPARISON_FUNC_TO_WGPU,
    D3D12_CULL_MODE_TO_WGPU,
    D3D12_STENCIL_OP_TO_WGPU,
    D3D12_ADDRESS_MODE_TO_WGPU,
    DXGI_FORMAT_TO_WGPU,
    decodeD3D12BlendFactor,
    decodeD3D12BlendOp,
    decodeD3D12CompareFunction,
    decodeD3D12CullMode,
    decodeD3D12StencilOp,
    decodeD3D12AddressMode,
    decodeD3D12Filter,
    decodeDxgiFormat,
    isRenderAttachmentSupported,
    isBlendableTextureFormat,
    isMultisampleSupported,
    isDepthTextureFormat,
    resolveTextureSampleType,
  } = enumTablesMod;

  for (const tbl of [
    D3D12_BLEND_TO_WGPU,
    D3D12_BLEND_OP_TO_WGPU,
    D3D12_COMPARISON_FUNC_TO_WGPU,
    D3D12_CULL_MODE_TO_WGPU,
    D3D12_STENCIL_OP_TO_WGPU,
    D3D12_ADDRESS_MODE_TO_WGPU,
    DXGI_FORMAT_TO_WGPU,
  ]) {
    assert.equal(Object.isFrozen(tbl), true);
  }

  // Every valid D3D12_BLEND (1..11, 14..21)
  for (const code of [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 20, 21]) {
    assert.equal(typeof decodeD3D12BlendFactor(code), 'string', `D3D12Blend ${code}`);
  }
  assert.equal(decodeD3D12BlendFactor(0), undefined);
  assert.equal(decodeD3D12BlendFactor(12), undefined);
  assert.equal(decodeD3D12BlendFactor(22), undefined);

  // Every valid D3D12_BLEND_OP (1..5)
  assert.deepEqual(
    [1, 2, 3, 4, 5].map((c) => decodeD3D12BlendOp(c)),
    ['add', 'subtract', 'reverse-subtract', 'min', 'max']
  );
  assert.equal(decodeD3D12BlendOp(0), undefined);
  assert.equal(decodeD3D12BlendOp(6), undefined);

  // Every valid D3D12_COMPARISON_FUNC (1..8)
  assert.deepEqual(
    [1, 2, 3, 4, 5, 6, 7, 8].map((c) => decodeD3D12CompareFunction(c)),
    ['never', 'less', 'equal', 'less-equal', 'greater', 'not-equal', 'greater-equal', 'always']
  );
  assert.equal(decodeD3D12CompareFunction(0), undefined);
  assert.equal(decodeD3D12CompareFunction(9), undefined);

  // Every valid D3D12_CULL_MODE (1..3)
  assert.deepEqual(
    [1, 2, 3].map((c) => decodeD3D12CullMode(c)),
    ['none', 'front', 'back']
  );
  assert.equal(decodeD3D12CullMode(0), undefined);
  assert.equal(decodeD3D12CullMode(4), undefined);

  // Every valid D3D12_STENCIL_OP (1..8)
  assert.deepEqual(
    [1, 2, 3, 4, 5, 6, 7, 8].map((c) => decodeD3D12StencilOp(c)),
    [
      'keep',
      'zero',
      'replace',
      'increment-clamp',
      'decrement-clamp',
      'invert',
      'increment-wrap',
      'decrement-wrap',
    ]
  );
  assert.equal(decodeD3D12StencilOp(0), undefined);

  // Every valid D3D12_TEXTURE_ADDRESS_MODE (1..5)
  assert.deepEqual(
    [1, 2, 3, 4, 5].map((c) => decodeD3D12AddressMode(c)),
    ['repeat', 'mirror-repeat', 'clamp-to-edge', 'clamp-to-edge', 'mirror-repeat']
  );
  assert.equal(decodeD3D12AddressMode(0), undefined);

  // D3D12_FILTER standard + comparison + anisotropic + min/max codes
  const fPoint = decodeD3D12Filter(0x00);
  assert.deepEqual(fPoint, {
    minFilter: 'nearest',
    magFilter: 'nearest',
    mipmapFilter: 'nearest',
    comparison: false,
    anisotropic: false,
  });
  assert.equal(Object.isFrozen(fPoint), true);
  assert.equal(decodeD3D12Filter(0x00), fPoint); // zero-alloc frozen cache hit
  assert.deepEqual(decodeD3D12Filter(0x15), {
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
    comparison: false,
    anisotropic: false,
  });
  assert.deepEqual(decodeD3D12Filter(0x55), {
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
    comparison: false,
    anisotropic: true,
  });
  assert.deepEqual(decodeD3D12Filter(0x95), {
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
    comparison: true,
    anisotropic: false,
  });
  assert.deepEqual(decodeD3D12Filter(0xd5), {
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
    comparison: true,
    anisotropic: true,
  });
  assert.equal(decodeD3D12Filter(-1), undefined);
  assert.equal(decodeD3D12Filter(0x02), undefined);

  // DXGI_FORMAT key 3D formats + dual-use typeless depth/color + Xbox Series formats
  assert.equal(decodeDxgiFormat(28), 'rgba8unorm');
  assert.equal(decodeDxgiFormat(29), 'rgba8unorm-srgb');
  assert.equal(decodeDxgiFormat(10), 'rgba16float');
  assert.equal(decodeDxgiFormat(26), 'rg11b10ufloat');
  assert.equal(decodeDxgiFormat(39), 'r32float');
  assert.equal(decodeDxgiFormat(39, { usage: 'depth' }), 'depth32float');
  assert.equal(decodeDxgiFormat(53), 'r16float');
  assert.equal(decodeDxgiFormat(53, { depth: true }), 'depth16unorm');
  assert.equal(decodeDxgiFormat(40), 'depth32float');
  assert.equal(decodeDxgiFormat(45), 'depth24plus-stencil8');
  assert.equal(decodeDxgiFormat(20), 'depth32float-stencil8');
  assert.equal(decodeDxgiFormat(87), 'bgra8unorm');
  assert.equal(decodeDxgiFormat(91), 'bgra8unorm-srgb');
  assert.equal(decodeDxgiFormat(98), 'bc7-rgba-unorm');
  assert.equal(decodeDxgiFormat(99), 'bc7-rgba-unorm-srgb');
  assert.equal(decodeDxgiFormat(116), 'rgba16float');
  assert.equal(decodeDxgiFormat(118), 'depth24plus-stencil8');
  assert.equal(decodeDxgiFormat(0), undefined);

  // Format capability predicates parity with pso_cache.cpp & WebGPU spec
  const bareDevice = { features: new Set() };
  const tier1Device = { features: new Set(['texture-formats-tier1']) };
  const depth32S8Device = { features: new Set(['depth32float-stencil8']) };

  for (const snorm8 of ['r8snorm', 'rg8snorm', 'rgba8snorm']) {
    assert.equal(isRenderAttachmentSupported(snorm8, bareDevice), false);
    assert.equal(isRenderAttachmentSupported(snorm8, tier1Device), true);
    assert.equal(isBlendableTextureFormat(snorm8, bareDevice), false);
    assert.equal(isBlendableTextureFormat(snorm8, tier1Device), true);
    assert.equal(isMultisampleSupported(snorm8, bareDevice), false);
    assert.equal(isMultisampleSupported(snorm8, tier1Device), true);
  }
  assert.equal(isRenderAttachmentSupported('depth32float-stencil8', bareDevice), false);
  assert.equal(isRenderAttachmentSupported('depth32float-stencil8', depth32S8Device), true);
  assert.equal(isRenderAttachmentSupported('not-a-real-format', tier1Device), false);
  assert.equal(isMultisampleSupported('rgb10a2uint', bareDevice), true);
  assert.equal(isRenderAttachmentSupported('  RGBA16FLOAT  ', bareDevice), true);
  assert.equal(isDepthTextureFormat('  DEPTH32FLOAT  '), true);
  assert.equal(resolveTextureSampleType('  R32UINT  ', bareDevice), 'uint');
});

// ============================================================================
// 5. Classic Web Worker VM (importScripts + globalThis.PlayGta6*) dual compat
// ============================================================================

test('classic Web Worker VM loads and reloads all 4 UMD worker modules with zero lexical leaks', () => {
  const scripts = [
    'web/workers/wgpu_enum_tables.js',
    'web/workers/rt_pool.js',
    'web/workers/shader_fallback_router.js',
    'web/workers/wgpu_fallback_shaders.js',
  ];

  const sandbox = {
    console,
    TextEncoder,
    TextDecoder,
    performance,
    Date,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Promise,
    BigInt,
    Uint8Array,
    Int32Array,
    DataView,
    ArrayBuffer,
    Error,
    TypeError,
    RangeError,
    RegExp,
    Symbol,
  };
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);

  // Load twice to guarantee zero top-level const/let/class redeclaration collisions.
  for (let pass = 0; pass < 2; pass += 1) {
    for (const rel of scripts) {
      const src = readRepoFile(rel);
      vm.runInContext(src, ctx, { filename: rel });
    }
  }

  assert.equal(typeof sandbox.PlayGta6WgpuEnumTables.decodeDxgiFormat, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuEnumTables.decodeD3D12Filter, 'function');
  assert.equal(typeof sandbox.PlayGta6RenderTargetPool.RenderTargetPool, 'function');
  assert.equal(sandbox.PlayGta6RenderTargetPool.DEFAULT_MAX_CACHED_VIEWS_PER_TARGET, 64);
  assert.equal(typeof sandbox.PlayGta6ShaderFallbackRouter.buildFallbackFragmentWgslForTargets, 'function');
  assert.equal(typeof sandbox.PlayGta6WgpuFallbackShaders.WgpuFallbackShaders, 'function');

  // Verify classic worker instances operate cleanly end-to-end inside VM
  const router = new sandbox.PlayGta6ShaderFallbackRouter.ShaderFallbackRouter();
  const res = router.resolve(0xfeedbeefn, 'vertex');
  assert.equal(res.source, 'builtin');
  assert.ok(res.wgsl.includes('positions[vertex_index]'));
  router.onDeviceLost();
  router.destroy();

  assert.equal(sandbox.PlayGta6WgpuEnumTables.decodeD3D12BlendFactor(5), 'src-alpha');
  assert.equal(sandbox.PlayGta6WgpuEnumTables.decodeDxgiFormat(28), 'rgba8unorm');
});
