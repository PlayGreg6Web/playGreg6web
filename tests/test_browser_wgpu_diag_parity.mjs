import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const diagSummary = require('../web/workers/wgpu_diagnostics_summary.js');
const {
  WgpuDiagnosticsTracker,
  extractFullRenderStateStats,
  parseOverLimitReason,
  buildShaderModuleLruSummary,
  MAX_LAYOUT_OVER_LIMIT_ROWS,
} = diagSummary;
const {
  WgpuCommandProcessor,
  buildGpuTelemetrySnapshot,
  OPCODES,
  SHADER_STAGE,
} = require('../web/workers/wgpu_worker.js');
const { installRenderStatePackets } = require('../web/workers/render_state_packets.js');
const {
  SHADER_STAGE: WGPK_SHADER_STAGE,
  buildWgslPackBuffer,
  WgslPackCache,
  fnv1a64,
  formatHashHex,
} = await import('../web/workers/wgsl_pack_loader.js');
const {
  CONSOLE_WASM_LOG_PREFIX,
  parseConsoleWasmLogQuery,
  shouldStreamConsoleWasmLogLine,
} = await import('../web/bootstrap/config_and_urls.js');
const { bootstrapPlayGta6App } = await import('../web/app_bootstrap.js');

// ---- Packet helpers for live WgpuCommandProcessor integration tests ----

function concat(...arrays) {
  const total = arrays.reduce((s, a) => s + a.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.byteLength;
  }
  return out;
}

function makePacket(opcode, payloadBytes) {
  const buf = new ArrayBuffer(8 + payloadBytes.byteLength);
  const view = new DataView(buf);
  view.setUint16(0, opcode, true);
  view.setUint16(2, 0, true);
  view.setUint32(4, payloadBytes.byteLength, true);
  new Uint8Array(buf, 8).set(payloadBytes);
  return new Uint8Array(buf);
}

function createShaderPacket(id, stage, wgslOrHash) {
  const encoded = new TextEncoder().encode(wgslOrHash);
  const payload = new Uint8Array(16 + encoded.byteLength);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, stage, true);
  view.setUint32(8, encoded.byteLength, true);
  view.setUint32(12, 0, true);
  payload.set(encoded, 16);
  return makePacket(OPCODES.CREATE_SHADER_MODULE, payload);
}

function createBindGroupLayoutPacket(id, entries) {
  // Header: 24B (id, count, flags, pad, contentId:u64); Entry: 24B each.
  const payload = new Uint8Array(24 + entries.length * 24);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, entries.length, true);
  view.setUint32(8, 0, true);
  view.setUint32(12, 0, true);
  view.setBigUint64(16, 0n, true);
  for (let i = 0; i < entries.length; i += 1) {
    const e = entries[i];
    const base = 24 + i * 24;
    view.setUint32(base + 0, e.binding, true);
    view.setUint32(base + 4, e.visibility, true);
    view.setUint8(base + 8, e.kind); // 0=buffer, 1=sampler, 2=texture, 3=storageTexture
    view.setUint8(base + 9, e.subtype || 0);
    view.setUint8(base + 10, e.dimension || 0);
    view.setUint8(base + 11, e.flags || 0);
    view.setUint32(base + 12, e.storageFormat || 0, true);
    view.setBigUint64(base + 16, BigInt(e.minBindingSize || 0), true);
  }
  return makePacket(OPCODES.CREATE_BIND_GROUP_LAYOUT, payload);
}

function createPipelineLayoutPacket(id, bglIds) {
  // Header: 24B (id, count, flags, pad, contentId:u64) + count*4B bglIds
  const payload = new Uint8Array(24 + bglIds.length * 4);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, bglIds.length, true);
  view.setUint32(8, 0, true);
  view.setUint32(12, 0, true);
  view.setBigUint64(16, 0n, true);
  for (let i = 0; i < bglIds.length; i += 1) {
    view.setUint32(24 + i * 4, bglIds[i], true);
  }
  return makePacket(OPCODES.CREATE_PIPELINE_LAYOUT, payload);
}

function createComputePipeline2Packet(id, csId, layoutId) {
  const payload = new Uint8Array(32);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, csId, true);
  view.setUint32(8, layoutId, true);
  return makePacket(OPCODES.CREATE_COMPUTE_PIPELINE2, payload);
}

function createRenderPipeline2Packet(id, vsId, fsId, layoutId) {
  // 16B header (id, vsId, fsId, layoutId) + 376B RenderPipelineKey = 392B.
  const payload = new Uint8Array(392);
  const view = new DataView(payload.buffer);
  view.setUint32(0, id, true);
  view.setUint32(4, vsId, true);
  view.setUint32(8, fsId, true);
  view.setUint32(12, layoutId, true);
  // RenderPipelineKey at offset 16: color target count at key+20, target 0 format (bgra8unorm=2) + writeMask at key+24.
  view.setUint32(16 + 20, 1, true);
  payload.set([2, 0, 0xf, 0], 16 + 24);
  return makePacket(OPCODES.CREATE_RENDER_PIPELINE2, payload);
}

function createMockWebGpu(limits = {}) {
  let nextHandle = 1;
  const device = {
    features: new Set(),
    limits: {
      maxSampledTexturesPerShaderStage: 16,
      maxStorageBuffersPerShaderStage: 8,
      maxStorageTexturesPerShaderStage: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxSamplersPerShaderStage: 16,
      ...limits,
    },
    createBuffer: (d) => ({ size: d.size, usage: d.usage, destroy() {} }),
    createShaderModule: (d) => ({ kind: 'GPUShaderModule', handle: nextHandle++, code: d.code }),
    createBindGroupLayout: (d) => ({ kind: 'GPUBindGroupLayout', handle: nextHandle++, entries: d.entries }),
    createPipelineLayout: (d) => ({ kind: 'GPUPipelineLayout', handle: nextHandle++, bindGroupLayouts: d.bindGroupLayouts }),
    createRenderPipeline: (d) => ({
      kind: 'GPURenderPipeline',
      handle: nextHandle++,
      desc: d,
      getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout', auto: true }),
    }),
    createComputePipeline: (d) => ({
      kind: 'GPUComputePipeline',
      handle: nextHandle++,
      desc: d,
      getBindGroupLayout: () => ({ kind: 'GPUBindGroupLayout', auto: true }),
    }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const ctx = {
    configure() {},
    getCurrentTexture: () => ({ width: 640, height: 360, format: 'bgra8unorm', createView: () => ({}) }),
  };
  return { device, ctx };
}

// ---- 1. Classic Web Worker VM & Node CommonJS dual compatibility ----

test('#2419/#663 wgpu_diagnostics_summary.js exports new helpers in classic Web Worker VM and Node CommonJS with zero lexical leaks', () => {
  const src = fs.readFileSync(
    new URL('../web/workers/wgpu_diagnostics_summary.js', import.meta.url),
    'utf8'
  );
  assert.equal(/^\s*(?:import|export)\b/m.test(src), false, 'must contain zero ES module syntax');
  assert.equal(Object.isFrozen(diagSummary), true);
  assert.equal(MAX_LAYOUT_OVER_LIMIT_ROWS, 64);

  const sandbox = { globalThis: {} };
  sandbox.self = sandbox.globalThis;
  const ctx = vm.createContext(sandbox);
  assert.doesNotThrow(() => {
    vm.runInContext(src, ctx, { filename: 'wgpu_diagnostics_summary.js' });
    vm.runInContext(src, ctx, { filename: 'wgpu_diagnostics_summary.js' });
  });
  const api = ctx.globalThis.PlayGta6WgpuDiagnosticsSummary;
  assert.ok(api);
  assert.equal(api.MAX_LAYOUT_OVER_LIMIT_ROWS, 64);
  assert.equal(typeof api.parseOverLimitReason, 'function');
  assert.equal(typeof api.buildShaderModuleLruSummary, 'function');
  assert.doesNotThrow(() => {
    vm.runInContext('const MAX_LAYOUT_OVER_LIMIT_ROWS = 0; const parseOverLimitReason = null;', ctx);
  });
});

// ---- 2. Bounded layoutOverLimit tracker unit tests ----

test('#2419/#663 WgpuDiagnosticsTracker layoutOverLimit parses reasons, deduplicates in-place, caps at 64 rows, and resets cleanly', () => {
  const parsed1 = parseOverLimitReason('sampled textures 20 > 16 (fragment)');
  assert.deepEqual(parsed1, {
    stage: 'fragment',
    resourceType: 'sampled_textures',
    needed: 20,
    limit: 16,
  });
  const parsed2 = parseOverLimitReason('storage buffers 12 > 8 (compute)');
  assert.deepEqual(parsed2, {
    stage: 'compute',
    resourceType: 'storage_buffers',
    needed: 12,
    limit: 8,
  });
  assert.equal(parseOverLimitReason('not a limit message'), null);

  const tracker = new WgpuDiagnosticsTracker();
  // Insert duplicate pipeline over-limit entries -> merged into 1 row, pipelines incremented, max needed kept.
  assert.equal(
    tracker.recordLayoutOverLimit({
      vsHash: '0xAAAA1111BBBB2222',
      fsHash: '0xCCCC3333DDDD4444',
      reason: 'sampled textures 19 > 16 (fragment)',
    }),
    true
  );
  const firstRowRef = tracker._layoutOverLimitRows.values().next().value;
  assert.equal(
    tracker.recordLayoutOverLimit({
      vsHash: '0xaaaa1111bbbb2222',
      fsHash: '0xcccc3333dddd4444',
      stage: 'fragment',
      resourceType: 'sampledTextures',
      needed: 24,
      limit: 16,
    }),
    true
  );
  // Duplicate skip must mutate the existing row object in-place without allocating a replacement.
  assert.strictEqual(tracker._layoutOverLimitRows.values().next().value, firstRowRef);
  assert.equal(tracker._layoutOverLimitRows.size, 1);

  // Fill remaining 63 unique rows up to the 64-row cap, then overflow by 6 more unique rows.
  for (let i = 1; i < 70; i += 1) {
    const hash = `0x${(0x1000000000000000n + BigInt(i)).toString(16)}`;
    const accepted = tracker.recordLayoutOverLimit({
      csHash: hash,
      stage: 'compute',
      resourceType: 'storage_buffers',
      needed: 8 + (i % 5) + 1,
      limit: 8,
    });
    assert.equal(accepted, i < 64);
  }

  const summary = tracker.buildSummary();
  const lol = summary.layoutOverLimit;
  assert.equal(lol.maxRows, 64);
  assert.equal(lol.rows.length, 64);
  assert.equal(lol.rowsDropped, 6);
  assert.equal(lol.layoutOverLimitPipelines, 2 + 69);
  // Largest excess (24 - 16 = 8) sorts first.
  assert.deepEqual(lol.rows[0], {
    vsHash: '0xaaaa1111bbbb2222',
    fsHash: '0xcccc3333dddd4444',
    csHash: null,
    stage: 'fragment',
    resourceType: 'sampled_textures',
    needed: 24,
    limit: 16,
    pipelines: 2,
  });

  // Reset zeroes all layout-over-limit state.
  tracker.reset();
  const afterReset = tracker.buildSummary().layoutOverLimit;
  assert.equal(afterReset.rows.length, 0);
  assert.equal(afterReset.rowsDropped, 0);
  assert.equal(afterReset.layoutOverLimitPipelines, 0);
  assert.equal(afterReset.overLimitBindGroupLayouts, 0);
});

// ---- 3. End-to-end WgpuCommandProcessor -> buildGpuTelemetrySnapshot parity ----

test('#2419/#663 buildGpuTelemetrySnapshot surfaces live layoutOverLimit rows, renderStateDiagnostics over-limit counters, and shaderModuleLru telemetry', () => {
  const vsWgsl = '@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }\n';
  const fsWgsl = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }\n';
  const csWgsl0 = '// cs0 ' + 'A'.repeat(120) + '\n@compute @workgroup_size(1) fn cs_main() {}\n';
  const csWgsl1 = '// cs1 ' + 'B'.repeat(180) + '\n@compute @workgroup_size(1) fn cs_main() {}\n';

  const vsHash = fnv1a64('diag-overlimit-vs');
  const fsHash = fnv1a64('diag-overlimit-fs');
  const csHash0 = fnv1a64('diag-overlimit-cs0');
  const csHash1 = fnv1a64('diag-overlimit-cs1');

  const packBuf = buildWgslPackBuffer([
    { hash: vsHash, stage: WGPK_SHADER_STAGE.VERTEX, wgsl: vsWgsl },
    { hash: fsHash, stage: WGPK_SHADER_STAGE.FRAGMENT, wgsl: fsWgsl },
    { hash: csHash0, stage: WGPK_SHADER_STAGE.COMPUTE, wgsl: csWgsl0 },
    { hash: csHash1, stage: WGPK_SHADER_STAGE.COMPUTE, wgsl: csWgsl1 },
  ]);
  const packCache = new WgslPackCache();
  packCache.loadFromBuffer(packBuf);

  const { device, ctx } = createMockWebGpu({
    maxSampledTexturesPerShaderStage: 16,
    maxStorageBuffersPerShaderStage: 8,
  });
  const processor = new WgpuCommandProcessor(device, ctx, {
    format: 'bgra8unorm',
    wgslPackCache: packCache,
    maxLivePackShaderModules: 2,
    enableShaderFallback: false,
  });
  const rs = installRenderStatePackets(processor);

  // Over-limit BGL #10: 20 sampled textures in FRAGMENT (> limit 16).
  const texEntries = [];
  for (let i = 0; i < 20; i += 1) {
    texEntries.push({ binding: i, visibility: 0x2, kind: 2 }); // FRAGMENT, sampled texture
  }
  // Over-limit BGL #11: 11 storage buffers in COMPUTE (> limit 8).
  const sbEntries = [];
  for (let i = 0; i < 11; i += 1) {
    sbEntries.push({ binding: i, visibility: 0x4, kind: 0, subtype: 1 }); // COMPUTE, storage buffer
  }

  processor.executeCommandBuffer(
    concat(
      createBindGroupLayoutPacket(10, texEntries),
      createPipelineLayoutPacket(20, [10]),
      createShaderPacket(1, SHADER_STAGE.VERTEX, formatHashHex(vsHash)),
      createShaderPacket(2, SHADER_STAGE.FRAGMENT, formatHashHex(fsHash)),
      createRenderPipeline2Packet(100, 1, 2, 20),
      // Reuse shader 1 & 2 once more -> triggers LRU hits and duplicate pipeline merge!
      createRenderPipeline2Packet(101, 1, 2, 20),
      createBindGroupLayoutPacket(11, sbEntries),
      createPipelineLayoutPacket(21, [11]),
      createShaderPacket(3, SHADER_STAGE.COMPUTE, formatHashHex(csHash0)),
      createComputePipeline2Packet(102, 3, 21),
      createShaderPacket(4, SHADER_STAGE.COMPUTE, formatHashHex(csHash1)),
      createComputePipeline2Packet(103, 4, 21)
    )
  );

  assert.equal(rs.stats.errors, 0, rs.lastError);

  const snap = buildGpuTelemetrySnapshot(processor);

  // 1) renderStateDiagnostics exposes all #2729 over-limit counters.
  assert.equal(snap.renderStateDiagnostics.overLimitBindGroupLayouts, 2);
  assert.equal(snap.renderStateDiagnostics.overLimitPipelineLayouts, 2);
  assert.equal(snap.renderStateDiagnostics.stageLimitLayoutSkips, 2);

  // 2) layoutOverLimit surfaced on both snapshot and pipelineDiagnostics.
  assert.deepEqual(snap.layoutOverLimit, snap.pipelineDiagnostics.layoutOverLimit);
  const lol = snap.layoutOverLimit;
  assert.equal(lol.overLimitBindGroupLayouts, 2);
  assert.equal(lol.overLimitPipelineLayouts, 2);
  assert.equal(lol.layoutOverLimitPipelines, 4);
  assert.equal(lol.rowsDropped, 0);
  assert.equal(lol.rows.length, 3);

  // Largest excess first: fragment sampled_textures 20 > 16 (over=4, pipelines=2).
  assert.deepEqual(lol.rows[0], {
    vsHash: formatHashHex(vsHash).toLowerCase(),
    fsHash: formatHashHex(fsHash).toLowerCase(),
    csHash: null,
    stage: 'fragment',
    resourceType: 'sampled_textures',
    needed: 20,
    limit: 16,
    pipelines: 2,
  });
  const computeRows = lol.rows.slice(1);
  assert.equal(computeRows.length, 2);
  for (const r of computeRows) {
    assert.equal(r.vsHash, null);
    assert.equal(r.fsHash, null);
    assert.equal(r.stage, 'compute');
    assert.equal(r.resourceType, 'storage_buffers');
    assert.equal(r.needed, 11);
    assert.equal(r.limit, 8);
    assert.equal(r.pipelines, 1);
  }

  // 3) shaderModuleLru surfaced on both snapshot and pipelineDiagnostics with hits/misses/liveWgslBytes.
  assert.deepEqual(snap.shaderModuleLru, snap.pipelineDiagnostics.shaderModuleLru);
  const lru = snap.shaderModuleLru;
  assert.equal(lru.maxEntries, 2);
  assert.equal(lru.live, 2);
  assert.equal(lru.evicted, 2);
  assert.ok(lru.hits >= 2, `expected LRU hits >= 2 from repeated shader use, got ${lru.hits}`);
  assert.equal(lru.misses, 4);
  assert.equal(lru.liveWgslBytes, csWgsl0.length + csWgsl1.length);

  // Direct helper parity check.
  assert.deepEqual(buildShaderModuleLruSummary(processor), lru);

  rs.destroy();
  processor.destroy();
});

// ---- 4. ?consoleWasmLog=1 query parser + untruncated console streaming ----

test('#2419/#663 parseConsoleWasmLogQuery and shouldStreamConsoleWasmLogLine default off and match guest/boot/d3d12_xs lines', () => {
  for (const off of [
    undefined,
    null,
    '',
    '?',
    '?foo=bar',
    '?consoleWasmLog=0',
    '?consoleWasmLog=false',
    '?consoleWasmLog=no',
    '?consoleWasmLog=off',
    '?consoleWasmLog=maybe',
    '?consoleWasmLog=1&consoleWasmLog=0',
  ]) {
    assert.equal(parseConsoleWasmLogQuery(off), false, `expected false for ${JSON.stringify(off)}`);
  }
  for (const on of [
    '?consoleWasmLog=1',
    '?consolewasmlog=true',
    '?CONSOLEWASMLOG=YES',
    '?console_wasm_log=on',
    'https://playgta6.local/?foo=1&consoleWasmLog=0&consoleWasmLog=1#boot',
    new URLSearchParams('consoleWasmLog=1'),
    { search: '?consoleWasmLog=1' },
  ]) {
    assert.equal(parseConsoleWasmLogQuery(on), true, `expected true for ${JSON.stringify(on)}`);
  }

  assert.equal(CONSOLE_WASM_LOG_PREFIX, '[pg6-boot] ');
  assert.equal(shouldStreamConsoleWasmLogLine('[wasm] init ok'), true);
  assert.equal(shouldStreamConsoleWasmLogLine('[boot] FIRST_PRESENT'), true);
  assert.equal(shouldStreamConsoleWasmLogLine('d3d12_xs: CreateGraphicsPipelineState'), true);
  assert.equal(shouldStreamConsoleWasmLogLine('ERROR: [wasm] fault at 0x1000'), true);
  assert.equal(shouldStreamConsoleWasmLogLine('WebGPU frame #42 presented'), false);
  assert.equal(shouldStreamConsoleWasmLogLine('[loader] wgpu_worker ready'), false);
  assert.equal(shouldStreamConsoleWasmLogLine(''), false);
  assert.equal(shouldStreamConsoleWasmLogLine(null), false);
});

test('#2419/#663 ?consoleWasmLog=1 streams all [wasm]/[boot]/d3d12_xs lines untruncated to console.info while keeping recentLogs bounded at 200', async () => {
  async function runBootWithUrl(urlSearch) {
    const infoLines = [];
    const channels = new Map();
    class FakeBroadcastChannel {
      constructor(name) {
        this.name = name;
        this.onmessage = null;
        if (!channels.has(name)) channels.set(name, new Set());
        channels.get(name).add(this);
      }
      postMessage(data) {
        for (const ch of channels.get(this.name) || []) {
          if (typeof ch.onmessage === 'function') ch.onmessage({ data });
        }
      }
      close() {
        const set = channels.get(this.name);
        if (set) set.delete(this);
      }
    }

    const workerListeners = new Map();
    const fakeWorker = {
      addEventListener(type, fn) {
        if (!workerListeners.has(type)) workerListeners.set(type, new Set());
        workerListeners.get(type).add(fn);
      },
      removeEventListener(type, fn) {
        const set = workerListeners.get(type);
        if (set) set.delete(fn);
      },
      postMessage() {},
      terminate() {},
      emitMessage(data) {
        for (const fn of workerListeners.get('message') || []) {
          fn({ data });
        }
      },
    };

    const fakeWindow = {
      location: { search: urlSearch, origin: 'http://localhost:8080', reload() {} },
      BroadcastChannel: FakeBroadcastChannel,
      console: {
        info(msg) {
          infoLines.push(msg);
        },
      },
      crossOriginIsolated: true,
      SharedArrayBuffer,
      WebAssembly,
      addEventListener() {},
      removeEventListener() {},
    };

    const app = bootstrapPlayGta6App({
      windowObj: fakeWindow,
      documentObj: null,
      navigatorObj: { gpu: {} },
      capabilityProbe: () => ({
        crossOriginIsolated: true,
        sharedArrayBuffer: true,
        webgpu: true,
        wasm64: true,
        opfs: true,
        gamepad: true,
        audioWorklet: true,
      }),
      fetchImpl: async () => ({
        ok: true,
        status: 200,
        json: async () => ({
          hasWasmBinary: true,
          bootBase: '/boot/',
          gameBase: '/game/',
          shaderPackUrl: '/shaders/fallback.wgsl.pack',
        }),
      }),
      canvas: { width: 640, height: 360, clientWidth: 640, clientHeight: 360, dataset: {} },
      createWasmWorker: async () => fakeWorker,
      attachGlobalErrorHandlers: false,
      autoResize: false,
      enableSplashOverlay: false,
      enableGpuBootPanel: false,
    });

    await app.start();
    const progressCh = Array.from(channels.get('game-progress') || [])[0];
    assert.ok(progressCh, 'expected game-progress BroadcastChannel');

    const longSuffix = 'X'.repeat(3000);
    const longLine = `[wasm] d3d12_xs: untruncated-payload ${longSuffix}`;

    // Emit 260 lines via BroadcastChannel + 40 lines via worker postMessage = 300 guest/boot lines
    // (> 200 recentLogs ring cap!), plus non-matching noise lines.
    progressCh.postMessage({ label: '[boot] WASM_INIT start' });
    progressCh.postMessage({ label: longLine });
    progressCh.postMessage({ label: 'WebGPU frame #2 presented' }); // noise -> must NOT stream
    progressCh.postMessage({ label: '[loader] wgpu_worker ready' }); // noise -> must NOT stream
    for (let i = 0; i < 258; i += 1) {
      progressCh.postMessage({ label: `[wasm] tick ${i}` });
    }
    for (let i = 0; i < 40; i += 1) {
      fakeWorker.emitMessage({ type: 'log', message: `d3d12_xs: cmd ${i}` });
    }

    // Also deliver gpu-telemetry with layoutOverLimit + shaderModuleLru to verify end-to-end snapshotting.
    fakeWorker.emitMessage({
      type: 'gpu-telemetry',
      frameStats: { framesPresented: 5, drawCalls: 12, realPackDrawCount: 12, fallbackDrawCount: 0 },
      renderStateDiagnostics: extractFullRenderStateStats({
        overLimitBindGroupLayouts: 3,
        overLimitPipelineLayouts: 2,
        remapLayoutsOverLimits: 1,
        remapOverLimitSkips: 4,
        stageLimitLayoutSkips: 3,
      }),
      pipelineDiagnostics: {
        liveRenderPipelines: 2,
        drawnRenderPipelines: 2,
        layoutOverLimit: {
          layoutOverLimitPipelines: 3,
          overLimitBindGroupLayouts: 3,
          overLimitPipelineLayouts: 2,
          remapLayoutsOverLimits: 1,
          remapOverLimitSkips: 4,
          rowsDropped: 0,
          maxRows: 64,
          rows: [
            {
              vsHash: '0x1111222233334444',
              fsHash: '0x5555666677778888',
              csHash: null,
              stage: 'fragment',
              resourceType: 'sampled_textures',
              needed: 20,
              limit: 16,
              pipelines: 2,
            },
          ],
        },
        shaderModuleLru: {
          live: 8,
          evicted: 4,
          maxEntries: 32,
          hits: 19,
          misses: 12,
          liveWgslBytes: 65536,
          peakLive: 10,
          pinned: 1,
          rematerializations: 2,
        },
      },
    });

    const diag = app.getDiagnosticsSnapshot();
    const bootTel = app.getBootTelemetry();
    const report = app.crashReporter.buildReport();
    const bootUrlOptions = app.bootUrlOptions;
    await app.destroy();
    return { infoLines, longLine, diag, bootTel, report, bootUrlOptions };
  }

  // 1) Default (flag absent): zero console.info spam!
  const offRun = await runBootWithUrl('');
  assert.equal(offRun.bootUrlOptions.consoleWasmLog, false);
  assert.equal(offRun.infoLines.length, 0);

  // 2) Opt-in ?consoleWasmLog=1: all 300 [wasm]/[boot]/d3d12_xs lines streamed untruncated,
  //    while CrashReporter.recentLogs remains bounded at <= 200!
  const onRun = await runBootWithUrl('?consoleWasmLog=1');
  assert.equal(onRun.bootUrlOptions.consoleWasmLog, true);
  assert.equal(onRun.infoLines.length, 300);
  assert.equal(onRun.infoLines[0], '[pg6-boot] [boot] WASM_INIT start');
  assert.equal(onRun.infoLines[1], `[pg6-boot] ${onRun.longLine}`);
  assert.equal(onRun.infoLines[2], '[pg6-boot] [wasm] tick 0');
  assert.equal(onRun.infoLines[259], '[pg6-boot] [wasm] tick 257');
  assert.equal(onRun.infoLines[260], '[pg6-boot] d3d12_xs: cmd 0');
  assert.equal(onRun.infoLines[299], '[pg6-boot] d3d12_xs: cmd 39');
  assert.ok(
    onRun.report.recentLogs.length <= 200,
    `expected recentLogs to remain bounded at <= 200, got ${onRun.report.recentLogs.length}`
  );

  // 3) End-to-end diagnostics snapshot & boot telemetry expose layoutOverLimit + shaderModuleLru + renderStateStats.
  assert.equal(onRun.diag.renderStateStats.overLimitBindGroupLayouts, 3);
  assert.equal(onRun.diag.renderStateStats.remapLayoutsOverLimits, 1);
  assert.equal(onRun.diag.pipelineDiagnostics.layoutOverLimit.rows[0].vsHash, '0x1111222233334444');
  assert.equal(onRun.diag.pipelineDiagnostics.shaderModuleLru.liveWgslBytes, 65536);
  assert.equal(onRun.bootTel.gpu.pipelineDiagnostics.layoutOverLimit.layoutOverLimitPipelines, 3);
  assert.equal(onRun.bootTel.gpu.pipelineDiagnostics.shaderModuleLru.evicted, 4);
});
