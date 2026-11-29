import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const WORKERS_DIR = fileURLToPath(new URL('../web/workers/', import.meta.url));

const fallbackShadersMod = require('../web/workers/wgpu_fallback_shaders.js');
const deviceRecoveryMod = require('../web/workers/wgpu_device_recovery.js');
const wgpuWorkerMod = require('../web/workers/wgpu_worker.js');

const {
  WgpuFallbackShaders,
  createWgpuFallbackShaders,
  FALLBACK_PROFILE,
  TEXTURED_QUAD_24B_STRIDE,
  INLINE_RT_BVH_PRELUDE_VERSION,
  INLINE_RT_BVH_PRELUDE_WGSL,
  DEFAULT_MISSING_SUMMARY_LIMIT,
  wgslDeclaresGroup0,
  stripWgslCommentsCompact,
  compactWgslForMetadata,
  fnv1a64Hex,
  extractWgslEntryPoint,
  stageCodeToName,
  normalizeFallbackProfileName,
  inspectBindGroupCollection,
  hasVertexStrideInState,
  selectFallbackShaderProfile,
  normalizeFallbackRouterResult,
  callFallbackRouterResolve,
  isRtWgslWhitespaceCode,
  skipRtWgslCommentAt,
  skipRtWgslLeadingTrivia,
  matchRtWgslDirectiveKeyword,
  findRtWgslGlobalDirectivesEnd,
  stripRtWgslComments,
  needsRtBvhPreludeInline,
  applyRtBvhPreludeInline,
  ensureRtBvhPreludeLoaded,
  applyRtBvhPreludeIfNeeded,
  normalizeFallbackSamplerKind,
  sanitizeMissingShaderReason,
  sanitizeTelemetryStage,
  sanitizeMissingShaderRecord,
  sanitizeMissingShaderSummary,
  resolveFallbackSamplerTelemetry,
} = fallbackShadersMod;

const {
  WgpuDeviceRecovery,
  createWgpuDeviceRecovery,
  DEFAULT_MAX_VALIDATION_ERROR_HISTORY,
  DEFAULT_MAX_VALIDATION_ERROR_POSTS,
  MAX_VALIDATION_ERROR_MESSAGE_LENGTH,
  MAX_GPU_ADAPTER_FIELD_LENGTH,
  OPTIONAL_ADAPTER_FEATURES,
  OPTIONAL_ADAPTER_LIMIT_SPECS,
  SUBGROUPS_FEATURE_NAME,
  REPLAY_SHADOW_BUFFER_MAX_BYTES,
  REPLAY_SHADOW_TOTAL_MAX_BYTES,
  REPLAY_LOG_MAX_ENTRIES,
  REPLAY_LOG_MAX_BYTES,
  REPLAY_LOG_MAX_BIND_GROUPS,
  classifyGpuErrorType,
  normalizeValidationErrorType,
  sanitizeValidationErrorMessage,
  sanitizeGpuErrorDetail,
  sanitizeGpuAdapterField,
  sanitizeGpuAdapterInfo,
  extractSanitizedGpuAdapter,
  selectSupportedAdapterFeatures,
  selectSupportedAdapterLimits,
  deviceSupportsTimestampQuery,
  adapterSupportsSubgroups,
  extractSubgroupCapabilities,
  requestNegotiatedDevice,
  resolvePositiveIntOption,
  isDeviceLostError,
  sanitizeDeviceLostInfo,
  resolveDeviceLossTelemetry,
  recoverGpuDeviceWithAdapter,
} = deviceRecoveryMod;

const { WgpuCommandProcessor, OPCODES, SHADER_STAGE, BUFFER_USAGE } = wgpuWorkerMod;

function readWorkerSource(filename) {
  return readFileSync(path.join(WORKERS_DIR, filename), 'utf8');
}

function createWorkerVm({ withImportScripts = true, extraGlobals = {} } = {}) {
  const imported = [];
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
    TextEncoder,
    TextDecoder,
    URL,
    performance,
    setTimeout,
    clearTimeout,
    ...extraGlobals,
  };
  const ctx = vm.createContext(sandbox);
  ctx.self = ctx;
  ctx.globalThis = ctx;

  if (withImportScripts) {
    ctx.importScripts = (...urls) => {
      for (const rel of urls) {
        imported.push(rel);
        const fullPath = path.resolve(WORKERS_DIR, rel);
        const src = readFileSync(fullPath, 'utf8');
        vm.runInContext(src, ctx, { filename: fullPath });
      }
    };
  }

  return { ctx, imported };
}

function encodePacket(opcode, payloadBytes, writePayload) {
  const buf = new ArrayBuffer(8 + payloadBytes);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes, true);
  if (writePayload) {
    writePayload(view, 8);
  }
  return new Uint8Array(buf);
}

function concatPackets(packets) {
  const total = packets.reduce((sum, p) => sum + p.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of packets) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function createMockDevice({ features = [], limits = {}, lostPromise = null } = {}) {
  const listeners = new Map();
  let nextId = 1;
  const createdBuffers = [];
  const destroyedBuffers = [];
  const createdSamplers = [];
  const createdModules = [];
  const createdPipelines = [];
  const createdBindGroups = [];
  const bufferWrites = [];

  const device = {
    features: new Set(features),
    limits: { ...limits },
    lost: lostPromise || new Promise(() => {}),
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      if (listeners.has(type)) listeners.get(type).delete(fn);
    },
    dispatchEvent(type, ev) {
      const set = listeners.get(type);
      if (set) {
        for (const fn of Array.from(set)) fn(ev);
      }
    },
    listenerCount(type) {
      return listeners.has(type) ? listeners.get(type).size : 0;
    },
    createBuffer(desc) {
      const buf = {
        id: nextId++,
        size: desc.size,
        usage: desc.usage,
        destroyed: false,
        destroy() {
          if (!buf.destroyed) {
            buf.destroyed = true;
            destroyedBuffers.push(buf);
          }
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createTexture(desc) {
      return {
        id: nextId++,
        size: desc.size,
        format: desc.format,
        usage: desc.usage,
        createView: (viewDesc) => ({ kind: 'GPUTextureView', viewDesc: viewDesc || null }),
        destroy() {},
      };
    },
    createSampler(desc) {
      const s = { id: nextId++, kind: 'GPUSampler', desc: { ...desc } };
      createdSamplers.push(s);
      return s;
    },
    createShaderModule(desc) {
      const m = { id: nextId++, code: desc.code };
      createdModules.push(m);
      return m;
    },
    createRenderPipeline(desc) {
      const p = {
        id: nextId++,
        desc,
        getBindGroupLayout: (idx) => ({ kind: 'GPUBindGroupLayout', groupIndex: idx }),
      };
      createdPipelines.push(p);
      return p;
    },
    createBindGroup(desc) {
      const bg = { id: nextId++, desc };
      createdBindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            draw() {},
            drawIndexed() {},
            end() {},
          };
        },
        finish: () => ({ kind: 'GPUCommandBuffer' }),
      };
    },
    queue: {
      writeBuffer(buf, dstOffset, data, dataOffset, size) {
        const bytes =
          data instanceof Uint8Array
            ? data.slice(dataOffset || 0, (dataOffset || 0) + (size || data.byteLength))
            : new Uint8Array(data);
        bufferWrites.push({ buf, dstOffset, bytes });
      },
      submit() {},
    },
  };

  return {
    device,
    createdBuffers,
    destroyedBuffers,
    createdSamplers,
    createdModules,
    createdPipelines,
    createdBindGroups,
    bufferWrites,
  };
}

function createMockCtx() {
  const configures = [];
  return {
    configures,
    configure(cfg) {
      configures.push({ ...cfg });
    },
    getCurrentTexture() {
      return {
        width: 1280,
        height: 720,
        format: 'bgra8unorm',
        createView: () => ({ kind: 'CanvasTextureView' }),
      };
    },
  };
}

// =============================================================================
// 1. Export Identity & Classic Web Worker Dual-Mode / Double-importScripts Tests
// =============================================================================

test('wgpu_worker.js preserves exact === export identity with wgpu_fallback_shaders.js and wgpu_device_recovery.js', () => {
  const fallbackIdentityKeys = [
    'WgpuFallbackShaders',
    'FALLBACK_PROFILE',
    'INLINE_RT_BVH_PRELUDE_VERSION',
    'DEFAULT_MISSING_SUMMARY_LIMIT',
    'compactWgslForMetadata',
    'fnv1a64Hex',
    'selectFallbackShaderProfile',
    'ensureRtBvhPreludeLoaded',
    'applyRtBvhPreludeIfNeeded',
    'sanitizeMissingShaderSummary',
  ];
  for (const key of fallbackIdentityKeys) {
    assert.notEqual(fallbackShadersMod[key], undefined, `wgpu_fallback_shaders.js must export ${key}`);
    assert.strictEqual(
      wgpuWorkerMod[key],
      fallbackShadersMod[key],
      `wgpu_worker.js export ${key} must be === wgpu_fallback_shaders.js.${key}`
    );
  }

  const recoveryIdentityKeys = [
    'WgpuDeviceRecovery',
    'DEFAULT_MAX_VALIDATION_ERROR_HISTORY',
    'DEFAULT_MAX_VALIDATION_ERROR_POSTS',
    'MAX_VALIDATION_ERROR_MESSAGE_LENGTH',
    'MAX_GPU_ADAPTER_FIELD_LENGTH',
    'OPTIONAL_ADAPTER_FEATURES',
    'OPTIONAL_ADAPTER_LIMIT_SPECS',
    'SUBGROUPS_FEATURE_NAME',
    'REPLAY_SHADOW_BUFFER_MAX_BYTES',
    'REPLAY_SHADOW_TOTAL_MAX_BYTES',
    'REPLAY_LOG_MAX_ENTRIES',
    'REPLAY_LOG_MAX_BYTES',
    'REPLAY_LOG_MAX_BIND_GROUPS',
    'normalizeValidationErrorType',
    'sanitizeValidationErrorMessage',
    'sanitizeGpuAdapterInfo',
    'extractSanitizedGpuAdapter',
    'selectSupportedAdapterFeatures',
    'selectSupportedAdapterLimits',
    'adapterSupportsSubgroups',
    'extractSubgroupCapabilities',
    'requestNegotiatedDevice',
  ];
  for (const key of recoveryIdentityKeys) {
    assert.notEqual(deviceRecoveryMod[key], undefined, `wgpu_device_recovery.js must export ${key}`);
    assert.strictEqual(
      wgpuWorkerMod[key],
      deviceRecoveryMod[key],
      `wgpu_worker.js export ${key} must be === wgpu_device_recovery.js.${key}`
    );
  }

  assert.strictEqual(typeof wgpuWorkerMod.resolveWgpuFallbackShadersApi, 'function');
  assert.strictEqual(typeof wgpuWorkerMod.resolveWgpuDeviceRecoveryApi, 'function');
  assert.strictEqual(typeof createWgpuFallbackShaders, 'function');
  assert.strictEqual(typeof createWgpuDeviceRecovery, 'function');
});

test('classic Web Worker VM loads wgpu_fallback_shaders.js and wgpu_device_recovery.js standalone and tolerates double importScripts', () => {
  const { ctx, imported } = createWorkerVm();

  assert.doesNotThrow(() => {
    ctx.importScripts('./wgpu_fallback_shaders.js');
    ctx.importScripts('./wgpu_fallback_shaders.js');
    ctx.importScripts('./wgpu_device_recovery.js');
    ctx.importScripts('./wgpu_device_recovery.js');
  }, 'double importScripts of both new modules must not throw SyntaxError');

  assert.equal(imported.length, 4);
  assert.ok(ctx.PlayGta6WgpuFallbackShaders, 'globalThis.PlayGta6WgpuFallbackShaders must exist');
  assert.ok(ctx.PlayGta6WgpuDeviceRecovery, 'globalThis.PlayGta6WgpuDeviceRecovery must exist');
  assert.strictEqual(typeof ctx.PlayGta6WgpuFallbackShaders.compactWgslForMetadata, 'function');
  assert.strictEqual(typeof ctx.PlayGta6WgpuFallbackShaders.selectFallbackShaderProfile, 'function');
  assert.strictEqual(typeof ctx.PlayGta6WgpuFallbackShaders.applyRtBvhPreludeIfNeeded, 'function');
  assert.strictEqual(typeof ctx.PlayGta6WgpuDeviceRecovery.classifyGpuErrorType, 'function');
  assert.strictEqual(typeof ctx.PlayGta6WgpuDeviceRecovery.sanitizeValidationErrorMessage, 'function');
  assert.strictEqual(typeof ctx.PlayGta6WgpuDeviceRecovery.sanitizeGpuAdapterInfo, 'function');
  assert.strictEqual(typeof ctx.PlayGta6WgpuDeviceRecovery.WgpuDeviceRecovery, 'function');

  // Now load wgpu_worker.js in the same classic Worker VM and verify exact === identity!
  const workerSrc = readWorkerSource('wgpu_worker.js');
  vm.runInContext(workerSrc, ctx, { filename: path.join(WORKERS_DIR, 'wgpu_worker.js') });
  assert.ok(ctx.PlayGta6Wgpu, 'wgpu_worker.js must expose PlayGta6Wgpu in classic Worker VM');
  assert.strictEqual(
    ctx.PlayGta6Wgpu.compactWgslForMetadata,
    ctx.PlayGta6WgpuFallbackShaders.compactWgslForMetadata
  );
  assert.strictEqual(
    ctx.PlayGta6Wgpu.selectFallbackShaderProfile,
    ctx.PlayGta6WgpuFallbackShaders.selectFallbackShaderProfile
  );
  assert.strictEqual(
    ctx.PlayGta6Wgpu.sanitizeValidationErrorMessage,
    ctx.PlayGta6WgpuDeviceRecovery.sanitizeValidationErrorMessage
  );
  assert.strictEqual(
    ctx.PlayGta6Wgpu.sanitizeGpuAdapterInfo,
    ctx.PlayGta6WgpuDeviceRecovery.sanitizeGpuAdapterInfo
  );
  assert.strictEqual(
    ctx.PlayGta6Wgpu.WgpuDeviceRecovery,
    ctx.PlayGta6WgpuDeviceRecovery.WgpuDeviceRecovery
  );
  assert.strictEqual(
    ctx.PlayGta6Wgpu.WgpuFallbackShaders,
    ctx.PlayGta6WgpuFallbackShaders.WgpuFallbackShaders
  );
});

test('classic Web Worker VM loading wgpu_worker.js directly auto-imports both new sibling modules', () => {
  const { ctx, imported } = createWorkerVm();
  const workerSrc = readWorkerSource('wgpu_worker.js');
  vm.runInContext(workerSrc, ctx, { filename: path.join(WORKERS_DIR, 'wgpu_worker.js') });

  assert.ok(imported.includes('./wgpu_fallback_shaders.js'));
  assert.ok(imported.includes('./wgpu_device_recovery.js'));
  assert.ok(imported.includes('./wgpu_staging_pool.js'));
  assert.ok(imported.includes('./wgpu_present_surface.js'));

  // Re-importing all 4 modular siblings must remain completely collision-free.
  assert.doesNotThrow(() => {
    ctx.importScripts(
      './wgpu_staging_pool.js',
      './wgpu_present_surface.js',
      './wgpu_fallback_shaders.js',
      './wgpu_device_recovery.js'
    );
  });
});

test('wgpu_worker.js size was genuinely reduced by 3,000+ lines after extraction', () => {
  const lineCount = readWorkerSource('wgpu_worker.js').split(/\r?\n/).length;
  assert.ok(
    lineCount < 17500,
    `expected wgpu_worker.js to be reduced below 17,500 lines (was 21,110); got ${lineCount}`
  );
});

// =============================================================================
// 2. wgpu_fallback_shaders.js Standalone Unit Tests
// =============================================================================

test('stripWgslCommentsCompact and compactWgslForMetadata preserve referenced group(0) bindings & entry points', () => {
  const stripped = stripWgslCommentsCompact(
    `// header\n/* outer /* nested */ comment */\n@group(0) @binding(0) var<uniform> cb0: vec4<f32>;`
  );
  assert.equal(stripped.includes('header'), false);
  assert.equal(stripped.includes('nested'), false);
  assert.ok(stripped.includes('@group(0) @binding(0)'));

  const largeBody = Array.from({ length: 400 }, (_, i) => `  acc = acc + f32(${i}u);`).join('\n');
  const wgsl = `
// Generated shader
@group(0) @binding(0) var<uniform> u_used: vec4<f32>;
@group(0) @binding(1) var t_used: texture_2d<f32>;
@group(0) @binding(2) var s_unused: sampler;
@group(0) @binding(3) var<uniform> u_also_used: vec4<f32>;
@group(0) @binding(4) var<uniform> u_never_used: vec4<f32>;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  var acc: f32 = u_used.x + u_also_used.y;
${largeBody}
  let dim = textureDimensions(t_used);
  return vec4<f32>(acc, f32(dim.x), uv.x, 1.0);
}
`;
  const compact = compactWgslForMetadata(wgsl);
  assert.ok(compact.length < wgsl.length * 0.2, 'compacted metadata stub should drop >80% of bytes');
  assert.ok(wgslDeclaresGroup0(compact));
  assert.ok(compact.includes('u_used'));
  assert.ok(compact.includes('t_used'));
  assert.ok(compact.includes('u_also_used'));
  assert.equal(compact.includes('s_unused'), false);
  assert.equal(compact.includes('u_never_used'), false);
  assert.equal(extractWgslEntryPoint(compact, SHADER_STAGE.FRAGMENT), 'fs_main');
  assert.equal(stageCodeToName(SHADER_STAGE.VERTEX), 'vertex');
  assert.equal(stageCodeToName(SHADER_STAGE.FRAGMENT), 'fragment');
  assert.equal(stageCodeToName(SHADER_STAGE.COMPUTE), 'compute');
  assert.equal(stageCodeToName(99), null);
  assert.match(fnv1a64Hex('playgta6-test'), /^0x[0-9a-f]{16}$/);
});

test('fallback shader profile selection, alias normalization, and router compatibility', () => {
  assert.equal(normalizeFallbackProfileName('fullscreen-cbv'), FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV);
  assert.equal(normalizeFallbackProfileName('TEXTURED_24B'), FALLBACK_PROFILE.TEXTURED_QUAD_24B);
  assert.equal(normalizeFallbackProfileName('frame1-splash-24b'), FALLBACK_PROFILE.SPLASH_RECT_24B);
  assert.equal(normalizeFallbackProfileName('unknown-profile'), FALLBACK_PROFILE.DEFAULT);

  assert.equal(
    selectFallbackShaderProfile({
      vertexCount: 3,
      bindGroups: [{ entries: [{ resourceType: 0, resource: { buffer: {} } }] }],
    }),
    FALLBACK_PROFILE.FULLSCREEN_TRIANGLE_CBV
  );

  assert.equal(
    selectFallbackShaderProfile({
      vertexCount: 6,
      vertexStride: TEXTURED_QUAD_24B_STRIDE,
      bindGroups: [{ hasTexture: true }],
    }),
    FALLBACK_PROFILE.TEXTURED_QUAD_24B
  );

  assert.equal(selectFallbackShaderProfile({ vertexCount: 3 }), FALLBACK_PROFILE.DEFAULT);
  assert.deepEqual(inspectBindGroupCollection([{ hasCbv: true, hasTexture: true, hasSampler: true }]), {
    hasCbv: true,
    hasTexture: true,
    hasSampler: true,
  });
  assert.equal(hasVertexStrideInState({ vertexBuffers: [{ stride: 24 }] }, 24), true);

  // Strict 2-arg legacy router throwing on 3rd argument falls back cleanly to 2-arg call.
  const calls = [];
  const strictLegacyRouter = {
    resolve(hash, stage, opts) {
      calls.push(arguments.length);
      if (arguments.length > 2) {
        throw new Error('legacy router accepts only 2 args');
      }
      return { wgsl: '@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }', source: 'builtin' };
    },
  };
  const resolved = callFallbackRouterResolve(
    strictLegacyRouter,
    '0x0000000000001234',
    'vertex',
    FALLBACK_PROFILE.TEXTURED_QUAD_24B
  );
  assert.deepEqual(calls, [3, 2]);
  assert.equal(resolved.source, 'builtin');
  assert.equal(resolved.requestedHash, '0x0000000000001234');

  const normStr = normalizeFallbackRouterResult('@compute fn main() {}', '0x1', 'compute');
  assert.equal(normStr.source, 'builtin');
  assert.equal(normStr.stage, 'compute');
});

test('RT WGSL scanner helpers and RT BVH prelude injection handle directives, comments, and idempotency', async () => {
  assert.equal(isRtWgslWhitespaceCode(0x20), true);
  assert.equal(isRtWgslWhitespaceCode(0x41), false);
  assert.equal(skipRtWgslCommentAt('// hi\nfoo', 0), 5);
  assert.equal(skipRtWgslCommentAt('/* a /* b */ c */x', 0), 17);
  assert.equal(skipRtWgslLeadingTrivia('  // c\n  enable f16;', 0), 9);
  assert.equal(matchRtWgslDirectiveKeyword('enable f16;', 0), 6);
  assert.equal(matchRtWgslDirectiveKeyword('diagnostic(off, derivative_uniformity);', 0), 10);
  assert.equal(matchRtWgslDirectiveKeyword('enable_flag', 0), -1);

  const rtWgsl = `enable f16; // keep directive first\n@compute @workgroup_size(1)\nfn main() { let x = pg6_load32(vec2<u32>(0u)); _ = x; }`;
  const dirEnd = findRtWgslGlobalDirectivesEnd(rtWgsl);
  assert.equal(rtWgsl.slice(0, dirEnd), 'enable f16; // keep directive first\n');
  assert.equal(stripRtWgslComments('a /* x */ b // y').includes('x'), false);
  assert.equal(needsRtBvhPreludeInline(rtWgsl), true);
  assert.equal(needsRtBvhPreludeInline('@vertex fn vs() {}'), false);

  const injected = applyRtBvhPreludeInline(rtWgsl);
  assert.ok(injected.startsWith('enable f16; // keep directive first\n'));
  assert.ok(injected.includes(INLINE_RT_BVH_PRELUDE_WGSL));
  assert.equal(applyRtBvhPreludeInline(injected), injected, 'prelude injection must be idempotent');
  assert.equal(INLINE_RT_BVH_PRELUDE_VERSION, 1);

  const api = await ensureRtBvhPreludeLoaded();
  assert.strictEqual(typeof api.applyRtBvhPrelude, 'function');
  assert.ok(applyRtBvhPreludeIfNeeded(rtWgsl).includes('fn pg6_load32('));
});

test('missing-shader sanitization and fallback sampler synthesis work standalone and via WgpuCommandProcessor', () => {
  assert.equal(normalizeFallbackSamplerKind('nearest'), 'non-filtering');
  assert.equal(normalizeFallbackSamplerKind('shadow'), 'comparison');
  assert.equal(normalizeFallbackSamplerKind('unknown'), 'filtering');
  assert.equal(sanitizeMissingShaderReason('Compile-Failed'), 'compile_failed');
  assert.equal(sanitizeMissingShaderReason('bogus'), 'other');
  assert.equal(sanitizeTelemetryStage('ps'), 'fragment');
  assert.equal(sanitizeTelemetryStage(3), 'compute');

  const rec = sanitizeMissingShaderRecord({ hash: 0xabcn, stage: 'vs', hits: 7 });
  assert.deepEqual(rec, { hash: '0x0000000000000abc', stage: 'vertex', hits: 7, hitCount: 7 });

  const summary = sanitizeMissingShaderSummary(
    {
      totalMissingEvents: 5,
      uniqueMissingHashes: 1,
      countsByReason: { not_in_pack: 5 },
      countsByStage: { fragment: 5 },
      topMissing: [{ hash: '0xdeadbeef', stage: 'fs', reason: 'not_in_pack', count: 5 }],
    },
    DEFAULT_MISSING_SUMMARY_LIMIT
  );
  assert.equal(summary.totalMissingEvents, 5);
  assert.equal(summary.topMissing.length, 1);
  assert.equal(summary.topMissing[0].hashHex, '0x00000000deadbeef');

  const { device, createdSamplers } = createMockDevice();
  const proc = new WgpuCommandProcessor(device, createMockCtx(), {
    enableShaderFallback: false,
  });
  const synth = proc.synthesizeFallbackSamplerEntries(
    [
      { binding: 0, buffer: { type: 'uniform' } },
      { binding: 1, sampler: { type: 'filtering' } },
      { binding: 2, sampler: { type: 'comparison' } },
    ],
    [{ binding: 0, resource: { buffer: { id: 1 } } }]
  );
  assert.equal(synth.synthesizedCount, 2);
  assert.equal(createdSamplers.length, 2);
  const tel = resolveFallbackSamplerTelemetry(proc, null);
  assert.equal(tel.fallbackSamplersCreated, 2);
  assert.equal(tel.fallbackSamplerBindingsSynthesized, 2);
  assert.equal(tel.fallbackSamplerCount, 2);
  proc.destroy();
});

// =============================================================================
// 3. wgpu_device_recovery.js Standalone & Integration Unit Tests
// =============================================================================

test('GPU error classification, validation message sanitization, and adapter sanitization strip host paths & secrets', async () => {
  assert.equal(classifyGpuErrorType('GPUOutOfMemoryError'), 'out-of-memory');
  assert.equal(classifyGpuErrorType('Validation'), 'validation');
  assert.equal(classifyGpuErrorType('InternalError'), 'internal');
  assert.equal(classifyGpuErrorType('something-else'), null);

  assert.equal(normalizeValidationErrorType({ name: 'GPUValidationError' }), 'validation');
  assert.equal(normalizeValidationErrorType({ type: 'oom' }), 'out-of-memory');
  assert.equal(normalizeValidationErrorType({}, { errorType: 'internal' }), 'internal');
  assert.equal(normalizeValidationErrorType(null), 'unknown');

  const dirtyMsg =
    'Failed at C:\\Users\\dev\\secret\\game.rpf and /Users/alice/private/dump.bin with ' +
    'data:application/octet-stream;base64,QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=\n\t' +
    '0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11';
  const cleanMsg = sanitizeValidationErrorMessage(dirtyMsg);
  assert.equal(cleanMsg.includes('secret'), false);
  assert.equal(cleanMsg.includes('alice'), false);
  assert.equal(cleanMsg.includes('QUJDRE'), false);
  assert.ok(cleanMsg.includes('<path>'));
  assert.ok(cleanMsg.includes('<buffer>'));
  assert.ok(cleanMsg.length <= MAX_VALIDATION_ERROR_MESSAGE_LENGTH);

  const longDetail = sanitizeGpuErrorDetail({
    name: 'OperationError',
    message: `https://internal.local/secret ${'x'.repeat(400)}`,
  });
  assert.ok(longDetail.startsWith('OperationError: <url> '));
  assert.ok(longDetail.length <= 256);

  assert.equal(isDeviceLostError({ name: 'OperationError', message: 'boom' }), true);
  assert.equal(isDeviceLostError('The GPU device was lost unexpectedly'), true);
  assert.equal(isDeviceLostError('ordinary error'), false);
  assert.match(sanitizeDeviceLostInfo({ reason: 'unknown', message: 'TDR reset' }), /^DeviceLost\(unknown\): TDR reset$/);

  assert.equal(sanitizeGpuAdapterField('  AMD C:\\Users\\dev\\driver.dll RDNA2  '), 'amd rdna2');
  const adapterInfo = sanitizeGpuAdapterInfo({
    vendor: 'AMD',
    architecture: 'RDNA-2',
    description: 'Radeon /Users/me/path/foo.so',
  });
  assert.equal(adapterInfo.vendor, 'amd');
  assert.equal(adapterInfo.label.includes('/Users'), false);
  assert.ok(adapterInfo.label.length <= MAX_GPU_ADAPTER_FIELD_LENGTH);

  const extracted = await extractSanitizedGpuAdapter({
    info: {},
    isFallbackAdapter: true,
    async requestAdapterInfo() {
      return { vendor: 'Intel', architecture: 'Xe', device: 'Arc' };
    },
  });
  assert.equal(extracted.vendor, 'intel');
  assert.equal(extracted.isFallbackAdapter, true);
  assert.equal(extracted.label, 'intel xe arc');
});

test('adapter feature/limit negotiation and requestNegotiatedDevice fall back cleanly across tiers', async () => {
  const mockAdapter = {
    features: new Set(['texture-compression-bc', SUBGROUPS_FEATURE_NAME, 'unknown-feat']),
    limits: {
      maxSampledTexturesPerShaderStage: 1024,
      maxStorageBufferBindingSize: 256 * 1024 * 1024,
      maxUniformBuffersPerShaderStage: 12, // equals defaultMin -> omitted
    },
    info: { subgroupMinSize: 32, subgroupMaxSize: 64 },
    calls: [],
    async requestDevice(desc) {
      this.calls.push(desc || null);
      // Reject first attempt (with subgroups), accept second attempt (base features + limits).
      if (desc && Array.isArray(desc.requiredFeatures) && desc.requiredFeatures.includes(SUBGROUPS_FEATURE_NAME)) {
        throw new Error('subgroups unsupported by driver');
      }
      return {
        features: new Set(['texture-compression-bc']),
        limits: { maxSampledTexturesPerShaderStage: 256 },
      };
    },
  };

  assert.deepEqual(selectSupportedAdapterFeatures(mockAdapter), ['texture-compression-bc']);
  assert.deepEqual(selectSupportedAdapterLimits(mockAdapter), {
    maxSampledTexturesPerShaderStage: 256,
    maxStorageBufferBindingSize: 256 * 1024 * 1024,
  });
  assert.equal(adapterSupportsSubgroups(mockAdapter), true);
  assert.equal(
    deviceSupportsTimestampQuery({
      features: new Set(['timestamp-query']),
      createQuerySet() {},
      createBuffer() {},
    }),
    true
  );

  const negotiated = await requestNegotiatedDevice(mockAdapter);
  assert.equal(mockAdapter.calls.length, 2);
  assert.deepEqual(negotiated.enabledFeatures, ['texture-compression-bc']);
  assert.equal(negotiated.hasSubgroups, false);
  assert.equal(negotiated.subgroupMinSize, 32);
  assert.equal(negotiated.subgroupMaxSize, 64);

  const caps = extractSubgroupCapabilities({
    enabledFeatures: [SUBGROUPS_FEATURE_NAME],
    subgroupMinSize: 16,
    subgroupMaxSize: 32,
  });
  assert.deepEqual(caps, { hasSubgroups: true, subgroupMinSize: 16, subgroupMaxSize: 32 });
  assert.equal(resolvePositiveIntOption(12, 5), 12);
  assert.equal(resolvePositiveIntOption(-1, 5), 5);
});

test('WgpuDeviceRecovery + WgpuCommandProcessor handle validation capture, device loss, rebind, and sync/async resource replay', async () => {
  let resolveLost;
  const lostPromise = new Promise((res) => {
    resolveLost = res;
  });
  const dev1 = createMockDevice({ lostPromise });
  const ctx1 = createMockCtx();

  const processor = new WgpuCommandProcessor(dev1.device, ctx1, {
    captureValidationErrors: true,
    enableShaderFallback: false,
    enableResourceReplay: true,
    enableShadowBufferReplay: true,
  });

  // 1. Capture + deduplicate + sanitize validation error
  const received = [];
  const unsub = processor.addValidationErrorListener((rec, total) => {
    received.push({ rec, total });
  });
  dev1.device.dispatchEvent('uncapturederror', {
    error: { name: 'GPUValidationError', message: 'Invalid usage at C:\\Users\\dev\\foo.wgsl' },
  });
  dev1.device.dispatchEvent('uncapturederror', {
    error: { name: 'GPUValidationError', message: 'Invalid usage at C:\\Users\\dev\\foo.wgsl' },
  });
  assert.equal(received.length, 1);
  assert.equal(received[0].rec.type, 'validation');
  assert.equal(received[0].rec.message.includes('dev'), false);
  assert.equal(processor.getValidationErrors().length, 1);
  unsub();

  // 2. Record a CreateBuffer + WriteBuffer into the replay log & shadow buffer cache
  const createBufPkt = encodePacket(OPCODES.CREATE_BUFFER, 16, (v, off) => {
    v.setUint32(off, 42, true); // id = 42
    v.setUint32(off + 4, BUFFER_USAGE.COPY_DST | BUFFER_USAGE.UNIFORM, true);
    v.setBigUint64(off + 8, 16n, true);
  });
  const writeBufPkt = encodePacket(OPCODES.WRITE_BUFFER, 16 + 8, (v, off) => {
    v.setUint32(off, 42, true);
    v.setUint32(off + 4, 0, true);
    v.setUint32(off + 8, 8, true);
    v.setUint32(off + 12, 0, true);
    for (let i = 0; i < 8; i += 1) {
      v.setUint8(off + 16 + i, 0xa0 + i);
    }
  });
  processor.executeCommandBuffer(concatPackets([createBufPkt, writeBufPkt]));

  const replayBefore = processor.getResourceReplayStats();
  assert.equal(replayBefore.recordedResourceCount, 1);
  assert.equal(replayBefore.shadowBufferCount, 1);

  // 3. Trigger device.lost and verify listener fires + recovery lifecycle
  const lostEvents = [];
  processor.setDeviceLossListener((ev) => lostEvents.push(ev));
  resolveLost({ reason: 'unknown', message: 'GPU reset' });
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(lostEvents.length, 1);
  assert.equal(processor.isDeviceLost, true);

  assert.equal(processor.beginDeviceRecovery(), true);
  assert.equal(processor.isDeviceRecovering, true);

  // 4. Rebind to a fresh device and replay recorded resources asynchronously
  const dev2 = createMockDevice();
  const ctx2 = createMockCtx();
  assert.equal(processor.rebindDevice(dev2.device, ctx2, { format: 'bgra8unorm' }), true);
  assert.equal(processor.buffers.size, 0, 'rebindDevice clears dead-device handles before replay');

  const asyncSummary = await processor.replayRecordedResourcesAsync({ chunkSize: 4 });
  assert.equal(asyncSummary.aborted, false);
  assert.equal(asyncSummary.replayedResources, 1);
  assert.equal(asyncSummary.replayedBufferWrites, 1);
  assert.ok(processor.buffers.has(42), 'buffer 42 must be recreated on recovered device');
  assert.equal(dev2.bufferWrites.length, 1);
  assert.equal(dev2.bufferWrites[0].bytes[0], 0xa0);

  processor.endDeviceRecovery(true);
  assert.equal(processor.isDeviceRecovering, false);
  assert.equal(processor.isDeviceLost, false);

  const lossTelemetry = resolveDeviceLossTelemetry(processor, null);
  assert.equal(lossTelemetry.deviceLostCount, 1);
  assert.equal(lossTelemetry.deviceRecoveredCount, 1);
  assert.equal(lossTelemetry.replayedResourceCount, 1);
  assert.equal(lossTelemetry.replayedBufferWriteCount, 1);

  // 5. Verify recoverGpuDeviceWithAdapter helper with a mock navigator.gpu
  const dev3 = createMockDevice();
  const mockCanvas = { getContext: (kind) => (kind === 'webgpu' ? createMockCtx() : null) };
  const recovered = await recoverGpuDeviceWithAdapter(processor, {
    canvas: mockCanvas,
    gpu: {
      async requestAdapter() {
        return {
          info: { vendor: 'Mock', architecture: 'Arch' },
          features: new Set(),
          async requestDevice() {
            return dev3.device;
          },
        };
      },
      getPreferredCanvasFormat() {
        return 'rgba8unorm';
      },
    },
  });
  assert.strictEqual(recovered.device, dev3.device);
  assert.equal(recovered.format, 'rgba8unorm');
  assert.equal(recovered.gpuAdapter.vendor, 'mock');

  processor.destroy();
});
