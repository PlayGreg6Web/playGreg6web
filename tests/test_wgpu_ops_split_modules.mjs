// Dedicated unit tests for the modular split of web/workers/wgpu_resource_ops.js
// (6 cohesive <= 1,500-line UMD sibling modules) and web/workers/wgpu_pass_dispatch.js
// (10 cohesive <= 1,500-line UMD sibling modules).

import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKERS_DIR = path.resolve(__dirname, '..', 'web', 'workers');
const require = createRequire(import.meta.url);

const RESOURCE_SPLIT_MODULES = [
  {
    file: 'wgpu_resource_memory_ops.js',
    globalKey: 'PlayGta6WgpuResourceMemoryOps',
    installer: 'installWgpuResourceMemoryOps',
    expectedMethods: [
      'acquireRenderTarget',
      'releaseRenderTarget',
      'trimTransientMemory',
      'onMemoryPressure',
      'retireOrDestroyGpuResource',
      'drainDeferredGpuDestroys',
      'reclaimStallTimeVram',
    ],
  },
  {
    file: 'wgpu_resource_shader_queue_ops.js',
    globalKey: 'PlayGta6WgpuResourceShaderQueueOps',
    installer: 'installWgpuResourceShaderQueueOps',
    expectedMethods: [
      'resolveShaderPayload',
      'enqueueRangedShaderCompile',
      'dequeueNextRangedShaderCompileJob',
      'pumpRangedShaderCompileQueue',
      'markRangedShaderAwaitedBySlot',
    ],
  },
  {
    file: 'wgpu_resource_shader_compile_ops.js',
    globalKey: 'PlayGta6WgpuResourceShaderCompileOps',
    installer: 'installWgpuResourceShaderCompileOps',
    expectedMethods: [
      'compileShaderModuleEntry',
      'ensureShaderModule',
      'flushPendingRangedShaders',
      'registerPendingRangedPipeline',
      'onRangedShaderSettled',
      'scheduleRangedShaderResolve',
      'handleCreateShaderModule',
    ],
  },
  {
    file: 'wgpu_resource_pipeline_bindgroup_ops.js',
    globalKey: 'PlayGta6WgpuResourcePipelineBindGroupOps',
    installer: 'installWgpuResourcePipelineBindGroupOps',
    expectedMethods: [
      'getBindGroupLayout',
      'resolveShaderReflection',
      'buildReflectedPipelineLayout',
      'computeBindGroupReuseKey',
      'handleCreateRenderPipeline',
      'handleCreateComputePipeline',
      'handleCreateSampler',
      'handleCreateBindGroup',
    ],
  },
  {
    file: 'wgpu_resource_texture_ops.js',
    globalKey: 'PlayGta6WgpuResourceTextureOps',
    installer: 'installWgpuResourceTextureOps',
    expectedMethods: [
      'enqueueOrderedWriteTexture',
      'handleCreateBuffer',
      'handleWriteBuffer',
      'normalizeTextureDescriptor',
      'createSafeTextureView',
      'createTrackedTexture',
      'handleCreateTexture',
      'handleCreateTexture2',
      'handleWriteTexture',
      'handleClearTexture',
    ],
  },
  {
    file: 'wgpu_resource_detile_copy_ops.js',
    globalKey: 'PlayGta6WgpuResourceDetileCopyOps',
    installer: 'installWgpuResourceDetileCopyOps',
    expectedMethods: [
      'ensureGpuDetiler',
      'writeTiledTextureToGpu',
      'detileTiledTextureUpload',
      'resolveCopyTextureInfo',
      'encodeCopyTextureOnEncoder',
      'copyTextureFromView',
      'handleCopyTexture',
    ],
  },
];

const PASS_SPLIT_MODULES = [
  {
    file: 'wgpu_pass_alias_helpers.js',
    globalKey: 'PlayGta6WgpuPassAliasHelpers',
    installer: null,
    expectedExports: [
      'clearRenderPassReloadScratch',
      'snapshotRenderPassReloadDesc',
      'populateActiveRenderPassAttachmentsFromDescriptor',
      'resolveLayoutGuards',
      'resolvePassAliasResolverModule',
      'detectPotentialPassAliasMask',
      'canEmitRenderBindGroupImmediately',
      'recordSingleBindGroupReadUsages',
    ],
  },
  {
    file: 'wgpu_pass_lifecycle_ops.js',
    globalKey: 'PlayGta6WgpuPassLifecycleOps',
    installer: 'installWgpuPassLifecycleOps',
    expectedMethods: [
      'guardTextureViewForLayoutEntry',
      'invalidateDeviceGuards',
      'reset',
      'onDeviceLost',
      'acquirePassCommand',
      'clearPassCommands',
      'beginSubsystemsForFrame',
      'endSubsystemsForFrame',
      'maybeWarnGpuStall',
    ],
  },
  {
    file: 'wgpu_pass_state_ops.js',
    globalKey: 'PlayGta6WgpuPassStateOps',
    installer: 'installWgpuPassStateOps',
    expectedMethods: [
      'dispatchExtensionPacket',
      'resetActivePassState',
      'passSetPipeline',
      'passSetBindGroup',
      'passSetVertexBuffer',
      'passSetIndexBuffer',
      'passSetViewport',
      'passSetScissorRect',
      'clearPresentPassBindings',
    ],
  },
  {
    file: 'wgpu_pass_pipeline_compat_ops.js',
    globalKey: 'PlayGta6WgpuPassPipelineCompatOps',
    installer: 'installWgpuPassPipelineCompatOps',
    expectedMethods: [
      '_updatePassFormatsFromDescriptor',
      '_resolvePassCompatibleRenderPipeline',
      '_resolveExplicitPipelineLayoutMeta',
      '_rebindActiveComputeBindGroups',
    ],
  },
  {
    file: 'wgpu_pass_bindgroup_compat_ops.js',
    globalKey: 'PlayGta6WgpuPassBindGroupCompatOps',
    installer: 'installWgpuPassBindGroupCompatOps',
    expectedMethods: [
      '_verifyComputePassBindGroupsBeforeDispatch',
      '_ensureExplicitLayoutGroupsCompatible',
      '_applyBindGroupWithAutoLayoutGuard',
      '_ensureAutoLayoutGroupsBound',
      '_activePassBindGroupMatches',
    ],
  },
  {
    file: 'wgpu_pass_alias_reopen_ops.js',
    globalKey: 'PlayGta6WgpuPassAliasReopenOps',
    installer: 'installWgpuPassAliasReopenOps',
    expectedMethods: [
      '_flushDeferredRenderBindGroups',
      '_resolveAliasesBeforeComputeDispatch',
      '_resolveIndirectBufferAliasForComputeDispatch',
      '_reopenActiveRenderPass',
      '_prepareRenderDrawPassSyncAndAliases',
      'endPresentActivePass',
    ],
  },
  {
    file: 'wgpu_pass_draw_ops.js',
    globalKey: 'PlayGta6WgpuPassDrawOps',
    installer: 'installWgpuPassDrawOps',
    expectedMethods: [
      'ensurePresentRenderPass',
      'ensurePresentComputePass',
      'beginExtensionRenderPass',
      'executePresentRenderDraw',
      '_noteSampleTypeHintsForActivePass',
      'ensurePresentFrameDrawSummary',
    ],
  },
  {
    file: 'wgpu_pass_present_flush_ops.js',
    globalKey: 'PlayGta6WgpuPassPresentFlushOps',
    installer: 'installWgpuPassPresentFlushOps',
    expectedMethods: ['flushPresent'],
  },
  {
    file: 'wgpu_pass_coalesce_ops.js',
    globalKey: 'PlayGta6WgpuPassCoalesceOps',
    installer: 'installWgpuPassCoalesceOps',
    expectedMethods: [
      '_clearCoalescePrePassState',
      '_bindRenderPipelineOnPass',
      '_applyCoalescePrePassState',
      'coalesceIntermediatePresent',
    ],
  },
  {
    file: 'wgpu_pass_stream_ops.js',
    globalKey: 'PlayGta6WgpuPassStreamOps',
    installer: 'installWgpuPassStreamOps',
    expectedMethods: [
      'dispatchSingleRingPacket',
      'attachRing',
      'drainRing',
      'executeCommandView',
      'executeCommandBuffer',
      'executeCommandBatches',
      'submitSplit',
      'dispatchPacket',
    ],
  },
];

const ALL_NEW_MODULES = [...RESOURCE_SPLIT_MODULES, ...PASS_SPLIT_MODULES];

function readWorkerSource(fileName) {
  return readFileSync(path.join(WORKERS_DIR, fileName), 'utf8');
}

function createClassicWorkerContext() {
  const loaded = [];
  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    performance,
    Promise,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    BigInt,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Error,
    TypeError,
    RangeError,
    TextEncoder,
    TextDecoder,
    postMessage() {},
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  sandbox.importScripts = (...relPaths) => {
    for (const rel of relPaths) {
      const base = path.basename(String(rel));
      loaded.push(base);
      const src = readWorkerSource(base);
      vm.runInContext(src, ctx, { filename: base });
    }
  };
  const ctx = vm.createContext(sandbox);
  return { ctx, loaded };
}

test('line ceilings: every extracted sibling module is <= 1,500 lines and both parent files stay < 3,000 lines', () => {
  const resLines = readWorkerSource('wgpu_resource_ops.js').split(/\r?\n/).length;
  const passLines = readWorkerSource('wgpu_pass_dispatch.js').split(/\r?\n/).length;

  assert.ok(
    resLines < 3000,
    `expected wgpu_resource_ops.js < 3,000 lines after split, got ${resLines}`
  );
  assert.ok(
    passLines < 3000,
    `expected wgpu_pass_dispatch.js < 3,000 lines after split, got ${passLines}`
  );

  for (const { file } of ALL_NEW_MODULES) {
    const lines = readWorkerSource(file).split(/\r?\n/).length;
    assert.ok(lines <= 1500, `expected ${file} <= 1,500 lines, got ${lines}`);
    assert.ok(lines >= 200, `expected cohesive non-trivial module in ${file}, got ${lines} lines`);
  }
});

test('all 16 extracted sibling modules have zero ES syntax, double-importScripts idempotency, zero lexical leaks, and Node CJS parity', () => {
  const esSyntaxRe = /^\s*(import\s+[\s{*]|export\s+(default|const|let|var|function|class|\{))/m;

  for (const mod of ALL_NEW_MODULES) {
    const src = readWorkerSource(mod.file);
    assert.equal(
      esSyntaxRe.test(src),
      false,
      `${mod.file} must not contain ES module import/export statements`
    );

    const { ctx } = createClassicWorkerContext();
    const keysBefore = new Set(Object.keys(ctx));
    assert.doesNotThrow(() => {
      vm.runInContext(src, ctx, { filename: mod.file });
      vm.runInContext(src, ctx, { filename: mod.file });
    }, `${mod.file} must load twice cleanly in classic WorkerGlobalScope`);

    const addedKeys = Object.keys(ctx).filter((k) => !keysBefore.has(k));
    assert.deepEqual(
      addedKeys,
      [mod.globalKey],
      `${mod.file} must register only globalThis.${mod.globalKey}, got [${addedKeys.join(', ')}]`
    );

    const cjsMod = require(path.join(WORKERS_DIR, mod.file));
    assert.deepEqual(
      Object.keys(ctx[mod.globalKey]).sort(),
      Object.keys(cjsMod).sort(),
      `${mod.file} Worker global and Node CJS exports must match`
    );

    if (mod.installer) {
      assert.equal(typeof cjsMod[mod.installer], 'function', `${mod.file} must export ${mod.installer}`);
    }
    if (mod.expectedExports) {
      for (const fnName of mod.expectedExports) {
        assert.equal(typeof cjsMod[fnName], 'function', `${mod.file} must export ${fnName}`);
      }
    }
  }
});

test('Node CJS and classic Web Worker VM install every extracted prototype method on WgpuResourceOps and WgpuPassDispatch with exact export parity', () => {
  const cjsRes = require(path.join(WORKERS_DIR, 'wgpu_resource_ops.js'));
  const cjsPass = require(path.join(WORKERS_DIR, 'wgpu_pass_dispatch.js'));
  const cjsWorker = require(path.join(WORKERS_DIR, 'wgpu_worker.js'));

  assert.strictEqual(cjsWorker.WgpuResourceOps, cjsRes.WgpuResourceOps);
  assert.strictEqual(cjsWorker.WgpuPassDispatch, cjsPass.WgpuPassDispatch);

  const { ctx, loaded } = createClassicWorkerContext();
  ctx.importScripts('./wgpu_resource_ops.js');
  ctx.importScripts('./wgpu_pass_dispatch.js');
  // Double-load parent modules after siblings are already loaded
  ctx.importScripts('./wgpu_resource_ops.js');
  ctx.importScripts('./wgpu_pass_dispatch.js');

  for (const mod of ALL_NEW_MODULES) {
    assert.ok(loaded.includes(mod.file), `expected parent module to auto-load ${mod.file}`);
    assert.ok(ctx[mod.globalKey], `expected globalThis.${mod.globalKey} registered in Worker VM`);
  }

  assert.deepEqual(
    Object.keys(ctx.PlayGta6WgpuResourceOps).sort(),
    Object.keys(cjsRes).sort(),
    'wgpu_resource_ops.js Worker/CJS export keys must match'
  );
  assert.deepEqual(
    Object.keys(ctx.PlayGta6WgpuPassDispatch).sort(),
    Object.keys(cjsPass).sort(),
    'wgpu_pass_dispatch.js Worker/CJS export keys must match'
  );

  for (const mod of RESOURCE_SPLIT_MODULES) {
    for (const methodName of mod.expectedMethods) {
      assert.equal(
        typeof cjsRes.WgpuResourceOps.prototype[methodName],
        'function',
        `CJS WgpuResourceOps.prototype.${methodName} must be installed`
      );
      assert.equal(
        typeof ctx.PlayGta6WgpuResourceOps.WgpuResourceOps.prototype[methodName],
        'function',
        `VM WgpuResourceOps.prototype.${methodName} must be installed`
      );
    }
  }

  for (const mod of PASS_SPLIT_MODULES) {
    if (!mod.expectedMethods) continue;
    for (const methodName of mod.expectedMethods) {
      assert.equal(
        typeof cjsPass.WgpuPassDispatch.prototype[methodName],
        'function',
        `CJS WgpuPassDispatch.prototype.${methodName} must be installed`
      );
      assert.equal(
        typeof ctx.PlayGta6WgpuPassDispatch.WgpuPassDispatch.prototype[methodName],
        'function',
        `VM WgpuPassDispatch.prototype.${methodName} must be installed`
      );
    }
  }
});

test('main-window Browser ESM load without pre-loaded new siblings never throws or hijacks window.onmessage', () => {
  const existingOnMessage = () => 'window-handler';
  const windowGlobal = {
    console,
    setTimeout,
    clearTimeout,
    performance,
    Promise,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigUint64Array,
    BigInt,
    DataView,
    ArrayBuffer,
    SharedArrayBuffer,
    Atomics,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Error,
    TypeError,
    RangeError,
    TextEncoder,
    TextDecoder,
    postMessage() {},
    onmessage: existingOnMessage,
  };
  windowGlobal.globalThis = windowGlobal;
  windowGlobal.self = windowGlobal;
  windowGlobal.window = windowGlobal;
  const ctx = vm.createContext(windowGlobal);

  // Neither importScripts nor require exists in main-window Browser ESM.
  assert.doesNotThrow(() => {
    vm.runInContext(readWorkerSource('wgpu_resource_ops.js'), ctx, { filename: 'wgpu_resource_ops.js' });
    vm.runInContext(readWorkerSource('wgpu_pass_dispatch.js'), ctx, { filename: 'wgpu_pass_dispatch.js' });
    vm.runInContext(readWorkerSource('wgpu_worker.js'), ctx, { filename: 'wgpu_worker.js' });
  });

  assert.strictEqual(ctx.onmessage, existingOnMessage, 'window.onmessage must not be overwritten');
  assert.ok(ctx.PlayGta6WgpuResourceOps && typeof ctx.PlayGta6WgpuResourceOps.WgpuResourceOps === 'function');
  assert.equal(ctx.PlayGta6WgpuResourceOps.normalizeGuestBufferUsage(0x88), 0xcc);
  assert.ok(ctx.PlayGta6WgpuPassDispatch && typeof ctx.PlayGta6WgpuPassDispatch.WgpuPassDispatch === 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassDispatch.passFormatsEqual, 'function');
  assert.equal(typeof ctx.PlayGta6WgpuPassDispatch.canResolverHandleAliasOnEncoder, 'function');
  const ps = ctx.PlayGta6WgpuPassDispatch.createInitialPresentState();
  assert.ok(ps && ps.activeRenderPassReloadScratch && ps.renderPassReadTex instanceof Set);
  const dispatch = new ctx.PlayGta6WgpuPassDispatch.WgpuPassDispatch();
  assert.equal(dispatch.getGuardStats().noPipelineDrawSkips, 0);
  const resOps = new ctx.PlayGta6WgpuResourceOps.WgpuResourceOps();
  assert.ok(resOps instanceof ctx.PlayGta6WgpuResourceOps.WgpuResourceOps);
});
