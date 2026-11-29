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

const commandCodec = require('../web/workers/indirect_command_codec.js');
const clampShaders = require('../web/workers/indirect_clamp_shaders.js');
const indirectDraw = require('../web/workers/indirect_draw.js');

const COMMAND_CODEC_PATH = path.join(workersDir, 'indirect_command_codec.js');
const CLAMP_SHADERS_PATH = path.join(workersDir, 'indirect_clamp_shaders.js');
const INDIRECT_DRAW_PATH = path.join(workersDir, 'indirect_draw.js');

const COMMAND_CODEC_SHARED_EXPORTS = [
  'U32_MAX',
  'INDIRECT_OFFSET_ALIGNMENT',
  'DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION',
  'DEFAULT_MAX_INDIRECT_BATCH_COUNT',
  'DRAW_INDIRECT_BYTES',
  'DRAW_INDEXED_INDIRECT_BYTES',
  'DISPATCH_INDIRECT_BYTES',
  'BUFFER_USAGE',
  'INDIRECT_KIND',
  'DRAW_INDIRECT_LAYOUT',
  'DRAW_INDEXED_INDIRECT_LAYOUT',
  'DISPATCH_INDIRECT_LAYOUT',
  'IndirectDrawError',
  'recordByteSize',
  'wgslStructSource',
  'wgslArrayStride',
  'normalizeRecord',
  'encodeRecord',
  'decodeRecord',
  'encodeDrawIndirect',
  'encodeDrawIndexedIndirect',
  'encodeDispatchIndirect',
  'encodeDrawIndirectInto',
  'encodeDrawIndexedIndirectInto',
  'encodeDispatchIndirectInto',
  'decodeDrawIndirect',
  'decodeDrawIndexedIndirect',
  'decodeDispatchIndirect',
  'encodeBatch',
  'isValidIndirectRange',
  'checkIndirectRange',
  'isZeroCountRecord',
  'validateIndirectBufferArgs',
  'validateIndirectDrawArgs',
  'validateIndirectRange',
  'computeIndirectBatchStepPlan',
  'validateIndirectBatch',
  'validateDispatchCounts',
  'planDispatches',
  'encodeDispatches',
  'encodeDispatchForItems',
  'getStats',
  'resetStats',
];

const CLAMP_SHADERS_SHARED_EXPORTS = [
  'DEFAULT_CLAMP_WORKGROUP_SIZE',
  'CLAMP_PARAMS_UNIFORM_BYTES',
  'CLAMP_PARAMS_SLOT_STRIDE',
  'DISPATCH_MESH_CLAMP_OUTPUT_BYTES',
  'INDIRECT_CLAMP_KIND',
  'deviceSupportsIndirectFirstInstance',
  'resolveMaxComputeWorkgroups',
  'generateIndirectClampWgsl',
  'getOrCreateIndirectClampPipeline',
  'encodeClampedIndirectPass',
  'GpuIndirectClampPass',
  'IndirectClampExecutor',
];

function createClassicWorkerVm(extraGlobals = {}) {
  const sandbox = {
    console: { log() {}, warn() {}, error() {} },
    Uint8Array,
    Int32Array,
    Uint32Array,
    Float32Array,
    DataView,
    ArrayBuffer,
    Map,
    Set,
    WeakMap,
    Error,
    TypeError,
    RangeError,
    Number,
    Math,
    Object,
    Array,
    String,
    Boolean,
    Reflect,
    Symbol,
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

function createMockClampDevice({ hasIndirectFirstInstance = false, maxWorkgroups = 32768 } = {}) {
  const shaders = [];
  const bgls = [];
  const pls = [];
  const pipelines = [];
  const bindGroups = [];
  const writes = [];
  const buffers = [];

  const device = {
    features: {
      has(name) {
        return name === 'indirect-first-instance' ? hasIndirectFirstInstance : false;
      },
    },
    limits: {
      maxComputeWorkgroupsPerDimension: maxWorkgroups,
    },
    createShaderModule(desc) {
      const m = { ...desc, id: shaders.length + 1 };
      shaders.push(m);
      return m;
    },
    createBindGroupLayout(desc) {
      const b = { ...desc, id: bgls.length + 1 };
      bgls.push(b);
      return b;
    },
    createPipelineLayout(desc) {
      const p = { ...desc, id: pls.length + 1 };
      pls.push(p);
      return p;
    },
    createComputePipeline(desc) {
      const p = { ...desc, id: pipelines.length + 1, destroyed: false };
      pipelines.push(p);
      return p;
    },
    createBindGroup(desc) {
      const bg = {
        label: desc.label,
        layout: desc.layout,
        entries: desc.entries.map((e) => ({ binding: e.binding, resource: { ...e.resource } })),
        id: bindGroups.length + 1,
        destroyed: false,
      };
      bindGroups.push(bg);
      return bg;
    },
    createBuffer(desc) {
      const buf = {
        ...desc,
        id: buffers.length + 1,
        destroyed: false,
        destroy() {
          this.destroyed = true;
        },
      };
      buffers.push(buf);
      return buf;
    },
    createCommandEncoder() {
      const ops = [];
      return {
        ops,
        beginComputePass(desc) {
          const passOps = [];
          const pass = {
            kind: 'compute',
            desc,
            ops: passOps,
            ended: false,
            setPipeline(p) {
              passOps.push(['setPipeline', p]);
            },
            setBindGroup(idx, bg, dyn) {
              passOps.push(['setBindGroup', idx, bg, dyn ? Array.from(dyn) : null]);
            },
            dispatchWorkgroups(x, y, z) {
              passOps.push(['dispatchWorkgroups', x, y, z]);
            },
            end() {
              this.ended = true;
            },
          };
          ops.push(pass);
          return pass;
        },
      };
    },
    queue: {
      writeBuffer(buffer, offset, data) {
        const u32 = new Uint32Array(
          data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)
        );
        writes.push({ buffer, offset, u32 });
      },
    },
  };

  return { device, shaders, bgls, pls, pipelines, bindGroups, writes, buffers };
}

test('UMD dual loading: standalone Node CommonJS and classic Worker VM isolation + double importScripts safety', () => {
  assert.strictEqual(globalThis.PlayGta6IndirectCommandCodec, commandCodec);
  assert.strictEqual(globalThis.PlayGta6IndirectClampShaders, clampShaders);
  assert.strictEqual(globalThis.PlayGta6IndirectDraw, indirectDraw);

  // 1. Standalone classic Worker VM for indirect_command_codec.js (no sibling scripts, no require/importScripts)
  const codecVm = createClassicWorkerVm();
  runScriptInVm(codecVm, COMMAND_CODEC_PATH);
  assert.ok(codecVm.PlayGta6IndirectCommandCodec, 'expected globalThis.PlayGta6IndirectCommandCodec');
  assert.equal(typeof codecVm.PlayGta6IndirectCommandCodec.encodeRecord, 'function');
  assert.equal(typeof codecVm.PlayGta6IndirectCommandCodec.decodeRecord, 'function');
  assert.equal(typeof codecVm.PlayGta6IndirectCommandCodec.validateIndirectBufferArgs, 'function');
  assert.equal(typeof codecVm.PlayGta6IndirectCommandCodec.computeIndirectBatchStepPlan, 'function');
  assert.equal(typeof codecVm.PlayGta6IndirectCommandCodec.IndirectDrawError, 'function');
  // Zero leaked internal identifiers
  assert.equal(codecVm.encodeRecord, undefined);
  assert.equal(codecVm.IndirectDrawError, undefined);
  assert.equal(codecVm.LAYOUTS, undefined);
  // Double importScripts safety (no top-level const/let/class SyntaxError)
  assert.doesNotThrow(() => runScriptInVm(codecVm, COMMAND_CODEC_PATH));

  // 2. Standalone classic Worker VM for indirect_clamp_shaders.js (no sibling scripts, no require/importScripts)
  const clampVm = createClassicWorkerVm();
  runScriptInVm(clampVm, CLAMP_SHADERS_PATH);
  assert.ok(clampVm.PlayGta6IndirectClampShaders, 'expected globalThis.PlayGta6IndirectClampShaders');
  assert.equal(typeof clampVm.PlayGta6IndirectClampShaders.generateIndirectClampWgsl, 'function');
  assert.equal(typeof clampVm.PlayGta6IndirectClampShaders.buildClampBindGroupLayoutEntries, 'function');
  assert.equal(typeof clampVm.PlayGta6IndirectClampShaders.packClampParams, 'function');
  assert.equal(typeof clampVm.PlayGta6IndirectClampShaders.packClampParamsFields, 'function');
  assert.equal(typeof clampVm.PlayGta6IndirectClampShaders.getOrCreateIndirectClampPipeline, 'function');
  assert.equal(typeof clampVm.PlayGta6IndirectClampShaders.GpuIndirectClampPass, 'function');
  assert.strictEqual(
    clampVm.PlayGta6IndirectClampShaders.IndirectClampExecutor,
    clampVm.PlayGta6IndirectClampShaders.GpuIndirectClampPass
  );
  // Zero leaked internal identifiers
  assert.equal(clampVm.generateIndirectClampWgsl, undefined);
  assert.equal(clampVm.GpuIndirectClampPass, undefined);
  assert.equal(clampVm.packClampParams, undefined);
  // Double importScripts safety
  assert.doesNotThrow(() => runScriptInVm(clampVm, CLAMP_SHADERS_PATH));

  // Standalone GpuIndirectClampPass works cleanly without indirect_command_codec.js
  const standaloneEnv = createMockClampDevice();
  const standalonePass = new clampVm.PlayGta6IndirectClampShaders.GpuIndirectClampPass({
    device: standaloneEnv.device,
  });
  const standaloneSrc = standaloneEnv.device.createBuffer({ size: 64, usage: 0x0180 });
  const standaloneEnc = standaloneEnv.device.createCommandEncoder();
  const standaloneRes = standalonePass.clampDrawIndirect(standaloneEnc, {
    srcBuffer: standaloneSrc,
    commandCount: 2,
    maxVertexCount: 512,
  });
  assert.equal(standaloneRes.ok, true);
  assert.equal(standaloneRes.encoded, true);
  assert.equal(standalonePass.getStats().gpuClampPassesEncoded, 1);
  standalonePass.destroy();

  // 3. Combined classic Worker VM loading indirect_draw.js via importScripts + double importScripts
  const imported = [];
  const combinedVm = createClassicWorkerVm();
  combinedVm.importScripts = (...urls) => {
    for (const rel of urls) {
      imported.push(rel);
      const resolved = path.resolve(workersDir, rel);
      runScriptInVm(combinedVm, resolved);
    }
  };
  runScriptInVm(combinedVm, INDIRECT_DRAW_PATH);

  assert.ok(
    imported.includes('./indirect_command_codec.js'),
    'indirect_draw.js must auto-load ./indirect_command_codec.js via importScripts'
  );
  assert.ok(
    imported.includes('./indirect_clamp_shaders.js'),
    'indirect_draw.js must auto-load ./indirect_clamp_shaders.js via importScripts'
  );
  assert.ok(combinedVm.PlayGta6IndirectCommandCodec);
  assert.ok(combinedVm.PlayGta6IndirectClampShaders);
  assert.ok(combinedVm.PlayGta6IndirectDraw);

  for (const name of COMMAND_CODEC_SHARED_EXPORTS) {
    assert.strictEqual(
      combinedVm.PlayGta6IndirectDraw[name],
      combinedVm.PlayGta6IndirectCommandCodec[name],
      `Worker PlayGta6IndirectDraw.${name} must be === PlayGta6IndirectCommandCodec.${name}`
    );
  }
  for (const name of CLAMP_SHADERS_SHARED_EXPORTS) {
    assert.strictEqual(
      combinedVm.PlayGta6IndirectDraw[name],
      combinedVm.PlayGta6IndirectClampShaders[name],
      `Worker PlayGta6IndirectDraw.${name} must be === PlayGta6IndirectClampShaders.${name}`
    );
  }

  // Double importScripts of all three scripts must succeed without collision or broken identity
  assert.doesNotThrow(() => {
    combinedVm.importScripts('./indirect_command_codec.js');
    combinedVm.importScripts('./indirect_clamp_shaders.js');
    runScriptInVm(combinedVm, INDIRECT_DRAW_PATH);
  });
  assert.strictEqual(
    combinedVm.PlayGta6IndirectDraw.generateIndirectClampWgsl,
    combinedVm.PlayGta6IndirectClampShaders.generateIndirectClampWgsl
  );
  assert.strictEqual(
    combinedVm.PlayGta6IndirectDraw.encodeBatch,
    combinedVm.PlayGta6IndirectCommandCodec.encodeBatch
  );

  // 4. Out-of-order preload (clampShaders loaded BEFORE commandCodec + indirectDraw) still wires shared telemetry
  const oooVm = createClassicWorkerVm();
  runScriptInVm(oooVm, CLAMP_SHADERS_PATH);
  runScriptInVm(oooVm, COMMAND_CODEC_PATH);
  runScriptInVm(oooVm, INDIRECT_DRAW_PATH);
  oooVm.PlayGta6IndirectDraw.resetStats();
  const oooEnv = createMockClampDevice();
  const oooSrc = oooEnv.device.createBuffer({ size: 64, usage: 0x0180 });
  oooVm.PlayGta6IndirectClampShaders.encodeClampedIndirectPass(
    oooEnv.device.createCommandEncoder(),
    oooVm.PlayGta6IndirectClampShaders.INDIRECT_CLAMP_KIND.DRAW,
    { device: oooEnv.device, srcBuffer: oooSrc, commandCount: 3 }
  );
  assert.equal(oooVm.PlayGta6IndirectDraw.getStats().gpuClampPassesEncoded, 1);
  assert.equal(oooVm.PlayGta6IndirectDraw.getStats().gpuClampCommandsClamped, 3);
});

test('Exact Node CommonJS === export identity between indirect_draw.js and extracted modules', () => {
  for (const name of COMMAND_CODEC_SHARED_EXPORTS) {
    assert.strictEqual(
      indirectDraw[name],
      commandCodec[name],
      `indirectDraw.${name} must be strictly === to indirect_command_codec.${name}`
    );
  }

  for (const name of CLAMP_SHADERS_SHARED_EXPORTS) {
    assert.strictEqual(
      indirectDraw[name],
      clampShaders[name],
      `indirectDraw.${name} must be strictly === to indirect_clamp_shaders.${name}`
    );
  }

  assert.strictEqual(indirectDraw.IndirectClampExecutor, indirectDraw.GpuIndirectClampPass);
  assert.strictEqual(clampShaders.IndirectClampExecutor, clampShaders.GpuIndirectClampPass);

  // Shared telemetry across Node modules
  indirectDraw.resetStats();
  const env = createMockClampDevice();
  const src = env.device.createBuffer({ size: 64, usage: commandCodec.BUFFER_USAGE.STORAGE | commandCodec.BUFFER_USAGE.INDIRECT });
  clampShaders.encodeClampedIndirectPass(
    env.device.createCommandEncoder(),
    clampShaders.INDIRECT_CLAMP_KIND.DISPATCH,
    { device: env.device, srcBuffer: src, commandCount: 2 }
  );
  assert.equal(indirectDraw.getStats().gpuClampPassesEncoded, 1);
  assert.equal(commandCodec.getStats().gpuClampCommandsClamped, 2);
  commandCodec.resetStats();
  assert.equal(indirectDraw.getStats().gpuClampPassesEncoded, 0);
});

test('Bare sandbox fallback when importScripts throws or is absent', () => {
  const attempted = [];
  const bareVm = createClassicWorkerVm({
    importScripts(rel) {
      attempted.push(rel);
      throw new Error(`blocked in bare sandbox: ${rel}`);
    },
  });
  runScriptInVm(bareVm, INDIRECT_DRAW_PATH);

  assert.ok(attempted.includes('./indirect_command_codec.js'));
  assert.ok(attempted.includes('./indirect_clamp_shaders.js'));
  assert.ok(bareVm.PlayGta6IndirectDraw);
  assert.equal(typeof bareVm.PlayGta6IndirectDraw.encodeDrawIndirectInto, 'function');
  assert.equal(typeof bareVm.PlayGta6IndirectDraw.generateIndirectClampWgsl, 'function');
  assert.equal(typeof bareVm.PlayGta6IndirectDraw.GpuIndirectClampPass, 'function');
  assert.strictEqual(
    bareVm.PlayGta6IndirectDraw.IndirectClampExecutor,
    bareVm.PlayGta6IndirectDraw.GpuIndirectClampPass
  );
  assert.equal(typeof bareVm.PlayGta6IndirectDraw.encodeMeshComputeThenDraw, 'function');
  assert.throws(
    () => bareVm.PlayGta6IndirectDraw.generateIndirectClampWgsl('draw'),
    /PlayGta6IndirectClampShaders\.generateIndirectClampWgsl is unavailable/
  );
  assert.throws(
    () => new bareVm.PlayGta6IndirectDraw.GpuIndirectClampPass({}),
    /PlayGta6IndirectClampShaders\.GpuIndirectClampPass is unavailable/
  );
});

test('WGSL clamp shaders, layout builder, and parameter packing parity across all clamp kinds', () => {
  const entries = clampShaders.buildClampBindGroupLayoutEntries();
  assert.equal(entries.length, 4);
  assert.equal(entries[0].binding, 0);
  assert.equal(entries[0].buffer.type, 'uniform');
  assert.equal(entries[0].buffer.hasDynamicOffset, true);
  assert.equal(entries[0].buffer.minBindingSize, clampShaders.CLAMP_PARAMS_UNIFORM_BYTES);
  assert.equal(entries[1].buffer.type, 'read-only-storage');
  assert.equal(entries[2].buffer.type, 'read-only-storage');
  assert.equal(entries[3].buffer.type, 'storage');

  // Parameter packing matches both object form and zero-alloc scalar form
  const scratch = new Uint32Array(12);
  const packedScalar = clampShaders.packClampParamsFields(
    scratch,
    16,
    32,
    64,
    5,
    12,
    true,
    4096,
    128,
    1024,
    256,
    16,
    true
  );
  assert.strictEqual(packedScalar, scratch);
  const packedObj = clampShaders.packClampParams({
    srcOffset: 16,
    stride: 32,
    dstOffset: 64,
    commandCount: 5,
    countOffset: 12,
    hasCountBuffer: true,
    maxElementCount: 4096,
    maxInstanceCount: 128,
    maxGroupX: 1024,
    maxGroupY: 256,
    maxGroupZ: 16,
    zeroFirstInstance: true,
  });
  assert.deepEqual(Array.from(packedObj), Array.from(packedScalar));
  assert.deepEqual(Array.from(packedScalar), [4, 8, 16, 5, 3, 1, 4096, 128, 1024, 256, 16, 1]);

  // Cross-GPU standard WGSL emitted identically via clampShaders and indirectDraw
  for (const kind of Object.values(clampShaders.INDIRECT_CLAMP_KIND)) {
    const wgslA = clampShaders.generateIndirectClampWgsl(kind, { workgroupSize: 64 });
    const wgslB = indirectDraw.generateIndirectClampWgsl(kind, { workgroupSize: 64 });
    assert.strictEqual(wgslA, wgslB);
    assert.match(wgslA, /struct ClampParams \{/);
    assert.match(wgslA, /@compute @workgroup_size\(64\)/);
    assert.match(wgslA, /fn cs_main\(@builtin\(global_invocation_id\) gid: vec3<u32>\)/);
    assert.match(wgslA, /arrayLength\(&dst_args\)/);
    assert.match(wgslA, /arrayLength\(&src_args\)/);
    assert.doesNotMatch(wgslA, /\benable\s+/);
  }
  assert.equal(clampShaders.clampInputWordCount('draw'), 4);
  assert.equal(clampShaders.clampInputWordCount('drawIndexed'), 5);
  assert.equal(clampShaders.clampInputWordCount('dispatch'), 3);
  assert.equal(clampShaders.clampOutputWordCount('dispatchMesh'), 7);
});

test('Command-codec parity: record codec, argument validation, step planning, and IndirectDrawError identity', () => {
  const bytes = new Uint8Array(64);
  const written = commandCodec.encodeDrawIndexedIndirectInto(
    { indexCount: 36, instanceCount: 4, firstIndex: 6, baseVertex: -12, firstInstance: 2 },
    bytes,
    20
  );
  assert.equal(written, 20);
  const scratchRec = {};
  const decoded = indirectDraw.decodeDrawIndexedIndirect(bytes, 20, scratchRec);
  assert.strictEqual(decoded, scratchRec);
  assert.deepEqual(decoded, {
    indexCount: 36,
    instanceCount: 4,
    firstIndex: 6,
    baseVertex: -12,
    firstInstance: 2,
  });

  const buf = { usage: commandCodec.BUFFER_USAGE.INDIRECT, size: 120, destroyed: false };
  const valScratch = {};
  const valRes = commandCodec.validateIndirectDrawArgs(buf, 20, { indexed: true, out: valScratch });
  assert.strictEqual(valRes, valScratch);
  assert.equal(valRes.ok, true);
  assert.equal(valRes.recordSize, 20);

  const planScratch = {};
  const plan = commandCodec.computeIndirectBatchStepPlan(
    buf,
    { kind: commandCodec.INDIRECT_KIND.DRAW_INDEXED, count: 10, stride: 20, clampToBuffer: true },
    planScratch
  );
  assert.strictEqual(plan, planScratch);
  assert.equal(plan.valid, true);
  assert.equal(plan.effectiveCount, 6);
  assert.equal(plan.clamped, true);
  assert.equal(plan.clampedReason, 'CLAMPED_TO_BUFFER');

  // IndirectDrawError instanceof identity across modules
  assert.throws(
    () =>
      commandCodec.encodeBatch(commandCodec.INDIRECT_KIND.DRAW, [
        { vertexCount: 3, instanceCount: 1, firstInstance: 7 },
      ]),
    (err) =>
      err instanceof commandCodec.IndirectDrawError &&
      err instanceof indirectDraw.IndirectDrawError &&
      err.code === 'FIRST_INSTANCE_UNSUPPORTED'
  );
});

test('Structural modularization check: indirect_draw.js is substantially reduced and delegates cleanly', () => {
  const indirectDrawSrc = fs.readFileSync(INDIRECT_DRAW_PATH, 'utf8');
  const clampSrc = fs.readFileSync(CLAMP_SHADERS_PATH, 'utf8');
  const codecSrc = fs.readFileSync(COMMAND_CODEC_PATH, 'utf8');

  const indirectDrawLines = indirectDrawSrc.split(/\r?\n/).length;
  const clampLines = clampSrc.split(/\r?\n/).length;
  const codecLines = codecSrc.split(/\r?\n/).length;

  assert.ok(
    indirectDrawLines < 4000,
    `expected indirect_draw.js to be genuinely reduced (< 4000 lines), got ${indirectDrawLines}`
  );
  assert.ok(clampLines > 400, `expected indirect_clamp_shaders.js to hold extracted clamp code, got ${clampLines}`);
  assert.ok(codecLines > 800, `expected indirect_command_codec.js to hold extracted codec code, got ${codecLines}`);
  assert.doesNotMatch(indirectDrawSrc, /class GpuIndirectClampPass\b/);
  assert.doesNotMatch(indirectDrawSrc, /function generateIndirectClampWgsl\b/);
  assert.doesNotMatch(indirectDrawSrc, /function computeIndirectBatchStepPlanInto\b/);
  assert.match(clampSrc, /class GpuIndirectClampPass\b/);
  assert.match(clampSrc, /function generateIndirectClampWgsl\b/);
  assert.match(codecSrc, /function computeIndirectBatchStepPlanInto\b/);
});
