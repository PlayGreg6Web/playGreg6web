// Regression tests for Chrome Iter 13 first-3D-frame Dawn compile stall & 9.02 GB gpu_process spike
// (GUEST_TRAP watchdog abort at frame=23530).
// Covers:
//   1. Skipping getCompilationInfo() IPC on prevalidated builtin/fallback shaders while preserving
//      inline/unknown WGSL diagnostics and explicit opt-in inspection flags.
//   2. Cooperative macrotask yielding in pumpRangedShaderCompileQueue: per-slice sync cap (<=2),
//      always yielding after slow (>=8ms) createShaderModule calls, and extended backoff when
//      AsyncPipelineCache is saturated after a shader compile stall.
//   3. Dawn-safe default concurrency caps (high=3, balanced/low=2) and tight +1 forced headroom
//      in compile_concurrency_gate.js and perf_profile.js.
// Refs: #2419, #663

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

import {
  fnv1a64 as wgpkFnv1a64,
  formatHashHex as wgpkFormatHashHex,
} from '../web/workers/wgsl_pack_loader.js';

const require = createRequire(import.meta.url);
const REPO_ROOT = path.resolve(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')),
  '..'
);
const WORKERS_DIR = path.join(REPO_ROOT, 'web', 'workers');

const { WgpuCommandProcessor, OPCODES, SHADER_STAGE } = require('../web/workers/wgpu_worker.js');
const {
  WgpuResourceOps,
  DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS,
  DEFAULT_STALLED_PIPELINE_CAPACITY_YIELD_MS,
  DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS,
  DEFAULT_STALLED_SHADER_YIELD_MS,
  MAX_SYNC_RANGED_SHADERS_PER_SLICE,
} = require('../web/workers/wgpu_resource_ops.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const {
  CompileConcurrencyGate,
  DEFAULT_MAX_FORCED_HEADROOM,
  RAM_16GIB_CAP,
  RAM_32GIB_CAP,
  RAM_HIGH_CAP,
  DEFAULT_UNKNOWN_RAM_COMPILE_CAP,
  resolveDefaultCompileCap,
  resolveCompileCapPolicy,
} = require('../web/workers/compile_concurrency_gate.js');
const { PERF_PROFILES, resolvePerfProfile } = require('../web/workers/perf_profile.js');

function concat(...arrays) {
  const total = arrays.reduce((sum, a) => sum + a.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.byteLength;
  }
  return out.buffer;
}

function makePacket(opcode, payload) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const out = new Uint8Array(8 + bytes.byteLength);
  const v = new DataView(out.buffer);
  v.setUint16(0, opcode, true);
  v.setUint16(2, 0, true);
  v.setUint32(4, bytes.byteLength, true);
  out.set(bytes, 8);
  return out;
}

function createShaderModulePacket(id, stage, code) {
  const encoded = new TextEncoder().encode(code);
  const payload = new Uint8Array(16 + encoded.byteLength);
  const v = new DataView(payload.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, stage, true);
  v.setUint32(8, encoded.byteLength, true);
  v.setUint32(12, 0, true);
  payload.set(encoded, 16);
  return makePacket(OPCODES.CREATE_SHADER_MODULE, payload);
}

function createRenderPipeline2Packet(id, vsId, fsId, layoutId = 0) {
  const payload = new Uint8Array(16 + 376);
  const v = new DataView(payload.buffer);
  v.setUint32(0, id, true);
  v.setUint32(4, vsId, true);
  v.setUint32(8, fsId, true);
  v.setUint32(12, layoutId, true);
  v.setUint32(16 + 20, 1, true); // colorTargetCount = 1
  payload[16 + 24] = 27; // bgra8unorm
  payload[16 + 26] = 0x0f; // writeMask all
  v.setUint32(16 + 164, 1, true); // sampleCount = 1
  v.setUint32(16 + 168, 0xffffffff, true);
  return makePacket(OPCODES.CREATE_RENDER_PIPELINE2, payload);
}

function createMockWebGpu(options = {}) {
  let nextId = 1;
  let compilationInfoCalls = 0;
  const shaderModulesCreated = [];

  const device = {
    features: new Set(),
    createShaderModule(desc) {
      if (typeof options.onCreateShaderModule === 'function') {
        options.onCreateShaderModule(desc, nextId);
      }
      const mod = {
        kind: 'GPUShaderModule',
        id: nextId++,
        code: desc.code,
        getCompilationInfo() {
          compilationInfoCalls += 1;
          if (typeof options.onGetCompilationInfo === 'function') {
            return options.onGetCompilationInfo(desc, mod);
          }
          return Promise.resolve({ messages: [] });
        },
      };
      shaderModulesCreated.push(mod);
      return mod;
    },
    createRenderPipeline(desc) {
      return {
        kind: 'GPURenderPipeline',
        id: nextId++,
        desc,
        getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
      };
    },
    createComputePipeline(desc) {
      return {
        kind: 'GPUComputePipeline',
        id: nextId++,
        desc,
        getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
      };
    },
    createRenderPipelineAsync:
      typeof options.createRenderPipelineAsync === 'function'
        ? options.createRenderPipelineAsync
        : async (desc) => ({
            kind: 'GPURenderPipeline',
            id: nextId++,
            desc,
            getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
          }),
    createBindGroupLayout: (desc) => ({ kind: 'GPUBindGroupLayout', id: nextId++, desc }),
    createPipelineLayout: (desc) => ({ kind: 'GPUPipelineLayout', id: nextId++, desc }),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline() {},
        setBindGroup() {},
        draw() {},
        end() {},
      }),
      finish: () => ({ kind: 'GPUCommandBuffer' }),
    }),
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };

  const ctx = {
    configure() {},
    getCurrentTexture: () => ({
      width: 1280,
      height: 720,
      createView: () => ({ kind: 'GPUTextureView' }),
    }),
  };

  return {
    device,
    ctx,
    shaderModulesCreated,
    getCompilationInfoCalls: () => compilationInfoCalls,
  };
}

// ---------------------------------------------------------------------------
// 1. Prevalidated builtin/fallback shaders skip getCompilationInfo() by default
// ---------------------------------------------------------------------------

test('#2419/#663 builtin and fallback shaders skip getCompilationInfo() IPC by default while inline/unknown shaders still inspect it', async () => {
  const mock = createMockWebGpu({
    onGetCompilationInfo() {
      // Simulate Chrome Iter 13 stalled getCompilationInfo() IPC wire (1.1-1.45s each).
      return new Promise(() => {});
    },
  });

  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: true,
    captureValidationErrors: true,
  });

  // 1a. Missing hash routes to builtin compute fallback shader -> must NOT call getCompilationInfo()!
  proc.executeCommandBuffer(
    createShaderModulePacket(1, SHADER_STAGE.COMPUTE, '0xdeadbeef12345678')
  );
  assert.ok(proc.shaderModules.get(1)?.module, 'builtin fallback compute shader compiled');
  assert.equal(proc.shaderModules.get(1)?.source, 'builtin');
  assert.equal(
    mock.getCompilationInfoCalls(),
    0,
    'builtin shader must skip getCompilationInfo() IPC by default'
  );

  // 1b. Direct compileShaderModuleEntry with source === "fallback" -> must NOT call getCompilationInfo()!
  const fallbackEntry = {
    module: null,
    stage: SHADER_STAGE.COMPUTE,
    code: '@compute @workgroup_size(1) fn cs_fb() {}',
    codeLen: 40,
    isInlineCode: false,
    hashHex: '0x000000000000fb01',
    entryPoint: 'cs_fb',
    source: 'fallback',
    requestedHash: '0x000000000000fb01',
    resolvedHash: null,
    fallbackProfile: 'default',
  };
  const compiledFb = proc._compileShaderModuleEntry(2, fallbackEntry, false);
  assert.ok(compiledFb && compiledFb.module);
  assert.equal(compiledFb._compilationInfoPromise, null);
  assert.equal(
    mock.getCompilationInfoCalls(),
    0,
    'fallback shader must skip getCompilationInfo() IPC by default'
  );

  // 1c. Explicit opt-in (_inspectPackShaderCompilationInfo = true) DOES inspect builtin & fallback shaders.
  proc._inspectPackShaderCompilationInfo = true;
  const fallbackEntryOptIn = {
    ...fallbackEntry,
    module: null,
    code: '@compute @workgroup_size(1) fn cs_fb_optin() {}',
  };
  proc._compileShaderModuleEntry(3, fallbackEntryOptIn, false);
  assert.equal(
    mock.getCompilationInfoCalls(),
    1,
    'explicit _inspectPackShaderCompilationInfo opt-in must still inspect fallback shaders'
  );
  proc._inspectPackShaderCompilationInfo = false;

  // 1d. Inline / guest-supplied unknown WGSL MUST still call getCompilationInfo() and report errors!
  let inlineChecked = 0;
  const inlineMock = createMockWebGpu({
    onGetCompilationInfo() {
      inlineChecked += 1;
      return Promise.resolve({
        messages: [{ type: 'error', lineNum: 3, message: 'invalid inline WGSL token' }],
      });
    },
  });
  const inlineProc = new WgpuCommandProcessor(inlineMock.device, inlineMock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    captureValidationErrors: true,
  });
  inlineProc.executeCommandBuffer(
    createShaderModulePacket(10, SHADER_STAGE.COMPUTE, 'INVALID_INLINE_WGSL')
  );
  // Also verify missing entry.source still inspects getCompilationInfo().
  inlineProc._compileShaderModuleEntry(
    11,
    {
      module: null,
      stage: SHADER_STAGE.COMPUTE,
      code: 'UNKNOWN_SOURCE_WGSL',
      codeLen: 19,
      isInlineCode: true,
      hashHex: '0x11',
      entryPoint: 'main',
    },
    false
  );
  await Promise.resolve();
  await Promise.resolve();

  assert.equal(inlineChecked, 2, 'inline and unknown-source shaders must still run getCompilationInfo()');
  assert.ok(
    inlineProc.validationErrorCount >= 2,
    `inline/unknown compilation errors must still be recorded (got ${inlineProc.validationErrorCount})`
  );

  proc.destroy();
  inlineProc.destroy();
});

// ---------------------------------------------------------------------------
// 2a. Cooperative macrotask yielding: per-slice sync cap (MAX_SYNC_RANGED_SHADERS_PER_SLICE)
// ---------------------------------------------------------------------------

test('#2419/#663 pumpRangedShaderCompileQueue yields a macrotask after MAX_SYNC_RANGED_SHADERS_PER_SLICE even when 12 fast pack shaders resolve in one microtask burst', async () => {
  assert.equal(MAX_SYNC_RANGED_SHADERS_PER_SLICE, 2);

  const TOTAL = 12;
  const wgslByHash = new Map();
  const hashes = [];
  for (let i = 0; i < TOTAL; i += 1) {
    const wgsl = `@compute @workgroup_size(1) fn cs_burst_${i}() {}\n`;
    const h = wgpkFormatHashHex(wgpkFnv1a64(wgsl));
    hashes.push(h);
    wgslByHash.set(h, { wgsl, entryPoint: `cs_burst_${i}` });
  }

  let fakeNow = 1000; // Constant clock -> 0ms elapsed so ONLY sync-per-slice cap triggers yielding!
  const mock = createMockWebGpu();
  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    lazyRangedShaderCompile: false,
    shaderCompileSliceBudgetMs: 8,
    now: () => fakeNow,
  });

  proc.wgslPackCache = {
    mode: 'ranged',
    has: (h) => wgslByHash.has(h),
    async getWgslAsync(h) {
      return wgslByHash.get(h) || null;
    },
  };

  const pkts = [];
  for (let i = 0; i < TOTAL; i += 1) {
    pkts.push(createShaderModulePacket(i + 1, SHADER_STAGE.COMPUTE, hashes[i]));
  }
  proc.executeCommandBuffer(concat(...pkts));

  // Schedule a macrotask simulating wgpu_worker.onmessage (Present / drain-ring / mapAsync fence).
  let compiledBeforePresentMacrotask = -1;
  const presentProbeDone = new Promise((resolve) => {
    setTimeout(() => {
      compiledBeforePresentMacrotask = mock.shaderModulesCreated.length;
      resolve();
    }, 0);
  });

  await presentProbeDone;
  assert.ok(
    compiledBeforePresentMacrotask <= MAX_SYNC_RANGED_SHADERS_PER_SLICE,
    `Present/fence macrotask must run after <=${MAX_SYNC_RANGED_SHADERS_PER_SLICE} sync shader compiles, got ${compiledBeforePresentMacrotask}`
  );

  await proc.flushPendingRangedShaders();
  assert.equal(mock.shaderModulesCreated.length, TOTAL, 'all 12 ranged shaders eventually compile');
  assert.equal(proc.getStats().rangedShaderReady, TOTAL);
  assert.equal(proc.getStats().activeRangedShaderCompiles, 0);
  assert.ok(
    proc.getStats().rangedShaderCompileYields >= Math.floor((TOTAL - 1) / MAX_SYNC_RANGED_SHADERS_PER_SLICE),
    `expected >=5 macrotask yields for 12 sync shaders, got ${proc.getStats().rangedShaderCompileYields}`
  );

  proc.destroy();
});

// ---------------------------------------------------------------------------
// 2b. Slow (>=8ms) single createShaderModule ALWAYS yields a macrotask
// ---------------------------------------------------------------------------

test('#2419/#663 slow (>=8ms) createShaderModule ALWAYS yields a macrotask before the next ranged shader even with slice budget disabled', async () => {
  assert.equal(DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS, 8);

  const TOTAL = 4;
  const wgslByHash = new Map();
  const hashes = [];
  for (let i = 0; i < TOTAL; i += 1) {
    const wgsl = `@fragment fn fs_slow_${i}() -> @location(0) vec4<f32> { return vec4<f32>(0.5); }\n`;
    const h = wgpkFormatHashHex(wgpkFnv1a64(wgsl));
    hashes.push(h);
    wgslByHash.set(h, { wgsl, entryPoint: `fs_slow_${i}` });
  }

  let fakeNow = 500;
  const mock = createMockWebGpu({
    onCreateShaderModule() {
      // Simulate a slow synchronous Dawn createShaderModule stall (12ms >= 8ms threshold).
      fakeNow += 12;
    },
  });

  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    lazyRangedShaderCompile: false,
    shaderCompileSliceBudgetMs: 0, // Disabled slice budget!
    now: () => fakeNow,
  });
  // Disable per-slice count cap so ONLY the >=8ms slow-compile guard is exercised here.
  proc._maxSyncRangedShadersPerSlice = 0;

  proc.wgslPackCache = {
    mode: 'ranged',
    has: (h) => wgslByHash.has(h),
    async getWgslAsync(h) {
      return wgslByHash.get(h) || null;
    },
  };

  const pkts = hashes.map((h, i) => createShaderModulePacket(i + 1, SHADER_STAGE.FRAGMENT, h));
  proc.executeCommandBuffer(concat(...pkts));

  let compiledBeforeMacrotask = -1;
  await new Promise((resolve) => {
    setTimeout(() => {
      compiledBeforeMacrotask = mock.shaderModulesCreated.length;
      resolve();
    }, 0);
  });

  assert.equal(
    compiledBeforeMacrotask,
    1,
    `Slow (>=8ms) createShaderModule must yield immediately after 1 shader, got ${compiledBeforeMacrotask}`
  );

  await proc.flushPendingRangedShaders();
  assert.equal(mock.shaderModulesCreated.length, TOTAL);
  assert.ok(
    proc.getStats().rangedShaderCompileYields >= TOTAL - 1,
    `expected >=${TOTAL - 1} yields for ${TOTAL} slow compiles, got ${proc.getStats().rangedShaderCompileYields}`
  );

  proc.destroy();
});

// ---------------------------------------------------------------------------
// 2c. Saturated AsyncPipelineCache + recent shader compile stall backs off cleanly
// ---------------------------------------------------------------------------

test('#2419/#663 saturated AsyncPipelineCache backs off cleanly after a stalled createShaderModule without piling up or deadlocking', async () => {
  assert.equal(DEFAULT_MAX_PIPELINE_CAPACITY_YIELD_MS, 16);
  assert.equal(DEFAULT_STALLED_PIPELINE_CAPACITY_YIELD_MS, 32);
  assert.equal(DEFAULT_STALLED_SHADER_YIELD_MS, 16);

  const pipelineResolvers = [];
  let simulateSlowRanged = true;
  const mock = createMockWebGpu({
    createRenderPipelineAsync(desc) {
      return new Promise((resolve) => {
        pipelineResolvers.push(() =>
          resolve({
            kind: 'GPURenderPipeline',
            desc,
            getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout' }),
          })
        );
      });
    },
    onCreateShaderModule(desc) {
      if (simulateSlowRanged && desc.code.includes('fs_stalled_ranged')) {
        // Real wall-clock busy-spin for ~10ms (>=8ms threshold) to trigger recentCompileStalled
        const t0 = Date.now();
        while (Date.now() - t0 < 10) {
          // intentional short spin in test
        }
      }
    },
  });

  const proc = new WgpuCommandProcessor(mock.device, mock.ctx, {
    format: 'bgra8unorm',
    enableShaderFallback: false,
    lazyRangedShaderCompile: false,
    maxConcurrentCompiles: 2,
    maxPipelineCapacityYieldMs: 16,
  });
  installRenderStatePackets(proc);

  // Saturate AsyncPipelineCache (2/2 in-flight).
  proc.executeCommandBuffer(
    concat(
      createShaderModulePacket(
        1,
        SHADER_STAGE.VERTEX,
        '@vertex fn vs_base() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }'
      ),
      createShaderModulePacket(
        2,
        SHADER_STAGE.FRAGMENT,
        '@fragment fn fs_base() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }'
      ),
      createRenderPipeline2Packet(101, 1, 2, 0),
      createRenderPipeline2Packet(102, 1, 2, 0)
    )
  );
  assert.equal(proc._isAsyncPipelineCacheAtCapacity(), true);

  const s1 = '@fragment fn fs_stalled_ranged_1() -> @location(0) vec4<f32> { return vec4<f32>(0.1); }';
  const s2 = '@fragment fn fs_stalled_ranged_2() -> @location(0) vec4<f32> { return vec4<f32>(0.2); }';
  const h1 = wgpkFormatHashHex(wgpkFnv1a64(s1));
  const h2 = wgpkFormatHashHex(wgpkFnv1a64(s2));

  proc.wgslPackCache = {
    mode: 'ranged',
    has: (h) => h === h1 || h === h2,
    async getWgslAsync(h) {
      return h === h1 ? { wgsl: s1, entryPoint: 'fs_stalled_ranged_1' } : { wgsl: s2, entryPoint: 'fs_stalled_ranged_2' };
    },
  };

  const tStart = Date.now();
  proc.executeCommandBuffer(
    concat(
      createShaderModulePacket(3, SHADER_STAGE.FRAGMENT, h1),
      createShaderModulePacket(4, SHADER_STAGE.FRAGMENT, h2)
    )
  );

  // Even while AsyncPipelineCache stays saturated, both ranged shaders MUST eventually make forward
  // progress (no deadlock), while taking longer than a single 16ms bypass window due to extended backoff!
  await proc.flushPendingRangedShaders();
  const elapsedMs = Date.now() - tStart;

  assert.equal(proc.shaderModules.get(3)?.entryPoint, 'fs_stalled_ranged_1');
  assert.equal(proc.shaderModules.get(4)?.entryPoint, 'fs_stalled_ranged_2');
  assert.ok(
    elapsedMs >= 30,
    `Expected extended stalled-pipeline backoff (>=30ms) before 2nd stalled shader, got ${elapsedMs}ms`
  );
  assert.ok(
    proc.getStats().rangedShaderCompileYields >= 2,
    `Expected >=2 backoff yields under saturated pipelines, got ${proc.getStats().rangedShaderCompileYields}`
  );

  // Clean up pending mock pipelines.
  while (pipelineResolvers.length > 0) {
    pipelineResolvers.shift()();
  }
  await proc.asyncPipelineCache.whenIdle();
  proc.destroy();
});

// ---------------------------------------------------------------------------
// 3. Dawn-safe default concurrency caps & tight +1 forced/demand headroom
// ---------------------------------------------------------------------------

test('#2419/#663 CompileConcurrencyGate and perf_profile cap default concurrency to 3 (high) / 2 (balanced/low) with +1 forced headroom', async () => {
  assert.equal(DEFAULT_MAX_FORCED_HEADROOM, 1);
  assert.equal(RAM_16GIB_CAP, 2);
  assert.equal(RAM_32GIB_CAP, 3);
  assert.equal(RAM_HIGH_CAP, 3);
  assert.equal(DEFAULT_UNKNOWN_RAM_COMPILE_CAP, 2);

  // perf_profile defaults preserve 100% lossless quality while keeping concurrency Dawn-safe.
  assert.equal(PERF_PROFILES.low.shaderCompileConcurrency, 1);
  assert.equal(PERF_PROFILES.low.prewarmMaxInFlight, 1);
  assert.equal(PERF_PROFILES.balanced.shaderCompileConcurrency, 2);
  assert.equal(PERF_PROFILES.balanced.prewarmMaxInFlight, 2);
  assert.equal(PERF_PROFILES.high.shaderCompileConcurrency, 3);
  assert.equal(PERF_PROFILES.high.prewarmMaxInFlight, 3);
  for (const name of ['low', 'balanced', 'high']) {
    assert.equal(PERF_PROFILES[name].preserveFullQuality, true);
    assert.equal(PERF_PROFILES[name].textureMipCap, 0);
    assert.equal(PERF_PROFILES[name].dprCap, null);
  }

  // High-end Chrome desktop (deviceMemory=8 privacy cap, 24 threads) -> cap=3, hardCap=4 (NOT 6/12!).
  const desktopHigh = new CompileConcurrencyGate({ deviceMemory: 8, hardwareConcurrency: 24 });
  assert.equal(desktopHigh.cap, 3);
  assert.equal(desktopHigh.hardCap, 4);

  // Balanced Chrome desktop (deviceMemory=8, 8 threads) -> cap=2, hardCap=3.
  const desktopBalanced = new CompileConcurrencyGate({ deviceMemory: 8, hardwareConcurrency: 8 });
  assert.equal(desktopBalanced.cap, 2);
  assert.equal(desktopBalanced.hardCap, 3);

  // Explicit user overrides remain fully respected!
  const explicitCap = new CompileConcurrencyGate({
    deviceMemory: 8,
    hardwareConcurrency: 24,
    maxConcurrentCompiles: 5,
  });
  assert.equal(explicitCap.cap, 5);
  assert.equal(explicitCap.hardCap, 6);

  const explicitHeadroom = new CompileConcurrencyGate({
    deviceMemory: 8,
    hardwareConcurrency: 24,
    maxForcedHeadroom: 2,
  });
  assert.equal(explicitHeadroom.cap, 3);
  assert.equal(explicitHeadroom.hardCap, 5);

  assert.deepEqual(resolveCompileCapPolicy({ deviceMemory: 8, hardwareConcurrency: 24, maxConcurrentCompiles: 6 }), {
    cap: 6,
    source: 'explicit',
    deviceMemoryGiB: 8,
  });
  assert.equal(resolveDefaultCompileCap(8, 24), 3);
  assert.equal(resolveDefaultCompileCap(8, 12), 2);
  assert.equal(resolveDefaultCompileCap(64), 3);

  // Simulate Chrome Iter 13 first-3D-frame burst: 60 demand-promoted render + compute pipelines!
  // Peak in-flight compiles MUST NEVER exceed hardCap = 4 (cap + 1), preventing 9 GiB gpu_process spikes!
  let active = 0;
  let peak = 0;
  const tasks = [];
  for (let i = 0; i < 60; i += 1) {
    tasks.push(
      desktopHigh.run(
        `frame23530_pso_${i}`,
        () => {
          active += 1;
          if (active > peak) peak = active;
          return new Promise((resolve) => {
            setImmediate(() => {
              active -= 1;
              resolve(i);
            });
          });
        },
        { drawn: true, force: true, kind: i % 3 === 0 ? 'compute' : 'render' }
      )
    );
  }
  const results = await Promise.all(tasks);
  assert.equal(results.length, 60);
  assert.equal(desktopHigh.inFlight, 0);
  assert.equal(desktopHigh.queuedCount, 0);
  assert.ok(
    peak <= 4,
    `Demand-promoted 3D burst must never flood Dawn beyond cap+1=4 concurrent compiles (got peak=${peak})`
  );
  assert.equal(desktopHigh.getStats().compileInflightMax, peak);

  // Explicit perf_profile override still works cleanly.
  const customProf = resolvePerfProfile({ preset: 'high', shaderCompileConcurrency: 6 });
  assert.equal(customProf.shaderCompileConcurrency, 6);
});

// ---------------------------------------------------------------------------
// 4. Classic Web Worker VM (importScripts) dual compatibility
// ---------------------------------------------------------------------------

test('#2419/#663 modified worker modules load cleanly via importScripts in a classic Web Worker VM', () => {
  const sandbox = {
    console,
    Promise,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Uint8Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    ArrayBuffer,
    DataView,
    BigInt,
    TextDecoder,
    TextEncoder,
    Math,
    Number,
    Object,
    Array,
    String,
    Boolean,
    Error,
    TypeError,
    RangeError,
    RegExp,
    URLSearchParams,
    setTimeout,
    clearTimeout,
    navigator: { deviceMemory: 8, hardwareConcurrency: 24 },
  };
  const ctx = vm.createContext(sandbox);
  ctx.globalThis = ctx;
  ctx.self = ctx;
  ctx.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const full = path.join(WORKERS_DIR, path.basename(rel));
      vm.runInContext(fs.readFileSync(full, 'utf8'), ctx, { filename: path.basename(rel) });
    }
  };

  ctx.importScripts('./perf_profile.js', './compile_concurrency_gate.js', './wgpu_resource_ops.js');
  const res = vm.runInContext(
    `(() => {
      const prof = PlayGta6PerfProfile.resolvePerfProfile({ preset: 'auto' });
      const gate = new PlayGta6CompileConcurrencyGate.CompileConcurrencyGate();
      return {
        profile: prof.name,
        shaderCompileConcurrency: prof.shaderCompileConcurrency,
        prewarmMaxInFlight: prof.prewarmMaxInFlight,
        gateCap: gate.cap,
        gateHardCap: gate.hardCap,
        maxSyncPerSlice: PlayGta6WgpuResourceOps.MAX_SYNC_RANGED_SHADERS_PER_SLICE,
        slowThresholdMs: PlayGta6WgpuResourceOps.DEFAULT_SLOW_SHADER_COMPILE_YIELD_THRESHOLD_MS,
      };
    })()`,
    ctx
  );

  assert.deepEqual({ ...res }, {
    profile: 'high',
    shaderCompileConcurrency: 3,
    prewarmMaxInFlight: 3,
    gateCap: 3,
    gateHardCap: 4,
    maxSyncPerSlice: 2,
    slowThresholdMs: 8,
  });
});
