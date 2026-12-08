'use strict';

// GPU validation-error classification & sanitization, adapter info & capability negotiation
// (optional features, elevated limits, subgroups), device-lost handling, live-resource replay
// log & shadow-buffer replay, and device reset/rebind recovery helpers extracted from
// web/workers/wgpu_worker.js (Wave-12 Track 5 / Issue #2322).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuDeviceRecovery) and Node.js CommonJS (module.exports).

(function (root) {
  let _cachedRecoveryGenMod = null;
  function getRecoveryGenMod() {
    if (_cachedRecoveryGenMod !== null) return _cachedRecoveryGenMod;
    if (root && root.PlayGta6WgpuRecoveryGen) { _cachedRecoveryGenMod = root.PlayGta6WgpuRecoveryGen; return _cachedRecoveryGenMod; }
    if (typeof require === 'function') { try { const m = require('./wgpu_recovery_gen.js'); if (m) { _cachedRecoveryGenMod = m; return m; } } catch (_) {} }
    return null;
  }

  let _cachedReplayLogMod = null;
  function getReplayLogMod() {
    if (_cachedReplayLogMod !== null) return _cachedReplayLogMod;
    if (root && root.PlayGta6WgpuReplayLog) { _cachedReplayLogMod = root.PlayGta6WgpuReplayLog; return _cachedReplayLogMod; }
    if (typeof require === 'function') { try { const m = require('./wgpu_replay_log.js'); if (m) { _cachedReplayLogMod = m; return m; } } catch (_) {} }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./wgpu_replay_log.js');
        if (root && root.PlayGta6WgpuReplayLog) { _cachedReplayLogMod = root.PlayGta6WgpuReplayLog; return _cachedReplayLogMod; }
      } catch (_) {}
    }
    return null;
  }

  const OPCODES_LOCAL = Object.freeze({
    CREATE_BUFFER: 3,
    WRITE_BUFFER: 4,
    CREATE_SHADER_MODULE: 5,
    CREATE_RENDER_PIPELINE: 8,
    DESTROY_RESOURCE: 11,
    CREATE_TEXTURE: 12,
    CREATE_SAMPLER: 14,
    CREATE_BIND_GROUP: 15,
    CREATE_COMPUTE_PIPELINE: 19,
    CREATE_BIND_GROUP_LAYOUT: 22,
    CREATE_PIPELINE_LAYOUT: 23,
    CREATE_RENDER_PIPELINE2: 24,
    CREATE_COMPUTE_PIPELINE2: 25,
    CREATE_BIND_GROUP2: 32,
    CREATE_SAMPLER2: 34,
    CREATE_TEXTURE2: 35,
  });

  const BUFFER_USAGE_COPY_DST = 0x0008;

  const DEFAULT_MAX_VALIDATION_ERROR_HISTORY = 32;
  const DEFAULT_MAX_VALIDATION_ERROR_POSTS = 64;
  const MAX_VALIDATION_ERROR_MESSAGE_LENGTH = 512;
  const MAX_GPU_ADAPTER_FIELD_LENGTH = 96;
  const MAX_VALIDATION_ERROR_DEDUP_ENTRIES = 1024;
  const MAX_GPU_ERROR_DETAIL_CHARS = 256;

  // W104: live-resource replay log used to recreate guest GPU resources after device-loss recovery.
  // The guest never learns that the browser lost its GPUDevice, so every live resource creation
  // packet (and a bounded shadow of small/medium buffer contents) is kept and replayed in
  // dependency order on the recovered device.
  const REPLAY_SHADOW_BUFFER_MAX_BYTES = 2 * 1024 * 1024;
  const REPLAY_SHADOW_TOTAL_MAX_BYTES = 64 * 1024 * 1024;
  const REPLAY_LOG_MAX_ENTRIES = 262144;
  const REPLAY_LOG_MAX_BYTES = 64 * 1024 * 1024;
  const REPLAY_LOG_MAX_BIND_GROUPS = 65536;
  const BALANCED_REPLAY_LOG_MAX_ENTRIES = 196608;
  const BALANCED_REPLAY_LOG_MAX_BYTES = 48 * 1024 * 1024;
  const BALANCED_REPLAY_LOG_MAX_BIND_GROUPS = 12288;
  const LOW_RAM_REPLAY_LOG_MAX_ENTRIES = 131072;
  const LOW_RAM_REPLAY_LOG_MAX_BYTES = 32 * 1024 * 1024;
  const LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS = 8192;
  const REPLAY_BG_EVICT_SCAN_LIMIT = 16;
  const REPLAY_ASYNC_CHUNK_SIZE = 24;
  const REPLAY_PHASE_COUNT = 5;

  // Compact numeric dependency-key and replay-key encoding (`kind * 2^32 + resourceId`)
  // for O(1) lookups & dead bind-group pruning without per-lookup string allocations.
  const REPLAY_DEP_KEY_STRIDE = 0x100000000;
  const REPLAY_KIND_BUFFER = 1;
  const REPLAY_KIND_TEXTURE = 2;
  const REPLAY_KIND_SAMPLER = 3;
  const REPLAY_KIND_SHADER_MODULE = 4;
  const REPLAY_KIND_BIND_GROUP_LAYOUT = 5;
  const REPLAY_KIND_PIPELINE_LAYOUT = 6;
  const REPLAY_KIND_RENDER_PIPELINE = 7;
  const REPLAY_KIND_COMPUTE_PIPELINE = 8;
  const REPLAY_KIND_BIND_GROUP = 9;
  const REPLAY_DEP_KIND_BUFFER = 1;
  const REPLAY_DEP_KIND_TEXTURE = 2;
  const REPLAY_DEP_KIND_SAMPLER = 3;
  const REPLAY_DEP_KIND_LAYOUT = 4;
  const REPLAY_DEP_KIND_PIPELINE = 5;
  const REPLAY_BIND_RESOURCE_TYPE_BUFFER = 0;
  const REPLAY_BIND_RESOURCE_TYPE_TEXTURE_VIEW = 1;
  const REPLAY_BIND_RESOURCE_TYPE_SAMPLER = 2;
  const REPLAY_MAX_BIND_GROUP_ENTRIES = 4096;

  function readU16Local(viewOrBytes, offset) {
    if (typeof viewOrBytes.getUint16 === 'function') return viewOrBytes.getUint16(offset, true);
    return viewOrBytes[offset] | (viewOrBytes[offset + 1] << 8);
  }

  function readU32Local(viewOrBytes, offset) {
    if (typeof viewOrBytes.getUint32 === 'function') return viewOrBytes.getUint32(offset, true);
    return (
      (viewOrBytes[offset] |
        (viewOrBytes[offset + 1] << 8) |
        (viewOrBytes[offset + 2] << 16) |
        (viewOrBytes[offset + 3] << 24)) >>>
      0
    );
  }

  function resolveReplayLogLimitsForProfile(memoryProfile, perfProfileName) {
    const memNorm =
      typeof memoryProfile === 'string' ? memoryProfile.trim().toLowerCase() : '';
    const perfNorm =
      typeof perfProfileName === 'string' ? perfProfileName.trim().toLowerCase() : '';
    if (
      memNorm === 'low' ||
      memNorm === 'low-ram' ||
      memNorm === 'lowram' ||
      memNorm === '16gb' ||
      perfNorm === 'low'
    ) {
      return {
        maxEntries: LOW_RAM_REPLAY_LOG_MAX_ENTRIES,
        maxBytes: LOW_RAM_REPLAY_LOG_MAX_BYTES,
        maxBindGroups: LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS,
      };
    }
    if (perfNorm === 'balanced') {
      return {
        maxEntries: BALANCED_REPLAY_LOG_MAX_ENTRIES,
        maxBytes: BALANCED_REPLAY_LOG_MAX_BYTES,
        maxBindGroups: BALANCED_REPLAY_LOG_MAX_BIND_GROUPS,
      };
    }
    return {
      maxEntries: REPLAY_LOG_MAX_ENTRIES,
      maxBytes: REPLAY_LOG_MAX_BYTES,
      maxBindGroups: REPLAY_LOG_MAX_BIND_GROUPS,
    };
  }

  function addReplayIdIndex(processor, id, key) {
    if (!processor._replayKeysById) {
      processor._replayKeysById = new Map();
    }
    const existing = processor._replayKeysById.get(id);
    if (existing === undefined) {
      processor._replayKeysById.set(id, key);
      return;
    }
    if (typeof existing === 'number' || typeof existing === 'string') {
      if (existing === key) {
        return;
      }
      const set = new Set();
      set.add(existing);
      set.add(key);
      processor._replayKeysById.set(id, set);
      return;
    }
    existing.add(key);
  }

  function removeReplayIdIndex(processor, id, key) {
    const idx = processor._replayKeysById;
    if (!idx || idx.size === 0) {
      return;
    }
    const existing = idx.get(id);
    if (existing === undefined) {
      return;
    }
    if (typeof existing === 'number' || typeof existing === 'string') {
      if (existing === key) {
        idx.delete(id);
      }
      return;
    }
    existing.delete(key);
    if (existing.size === 0) {
      idx.delete(id);
    } else if (existing.size === 1) {
      const remaining = existing.values().next().value;
      idx.set(id, remaining);
    }
  }

  function makeReplayDepKey(depKind, resourceId) {
    return depKind * REPLAY_DEP_KEY_STRIDE + (resourceId >>> 0);
  }

  function addReplayBindGroupDepEdge(processor, depKey, bgId) {
    let depMap = processor._replayDepToBindGroups;
    if (!depMap) {
      depMap = new Map();
      processor._replayDepToBindGroups = depMap;
    }
    const existing = depMap.get(depKey);
    if (existing === undefined) {
      depMap.set(depKey, bgId);
      return;
    }
    if (typeof existing === 'number') {
      if (existing === bgId) {
        return;
      }
      const set = new Set();
      set.add(existing);
      set.add(bgId);
      depMap.set(depKey, set);
      return;
    }
    existing.add(bgId);
  }

  function removeReplayBindGroupDepEdge(processor, depKey, bgId) {
    const depMap = processor._replayDepToBindGroups;
    if (!depMap || depMap.size === 0) {
      return;
    }
    const existing = depMap.get(depKey);
    if (existing === undefined) {
      return;
    }
    if (typeof existing === 'number') {
      if (existing === bgId) {
        depMap.delete(depKey);
      }
      return;
    }
    existing.delete(bgId);
    if (existing.size === 0) {
      depMap.delete(depKey);
    } else if (existing.size === 1) {
      depMap.set(depKey, existing.values().next().value);
    }
  }

  function unlinkReplayBindGroupDeps(processor, bgId) {
    const fwd = processor._replayBindGroupDeps;
    if (!fwd || fwd.size === 0) {
      return;
    }
    const deps = fwd.get(bgId);
    if (deps === undefined) {
      return;
    }
    fwd.delete(bgId);
    if (typeof deps === 'number') {
      removeReplayBindGroupDepEdge(processor, deps, bgId);
      return;
    }
    for (let i = 0; i < deps.length; i += 1) {
      removeReplayBindGroupDepEdge(processor, deps[i], bgId);
    }
  }

  // Reused per call (single-threaded worker): no closure or temporary list per CreateBindGroup.
  const replayDepScratch = [];

  function pushReplayDep(n, depKind, resId) {
    const depKey = makeReplayDepKey(depKind, resId);
    for (let k = 0; k < n; k += 1) {
      if (replayDepScratch[k] === depKey) return n;
    }
    replayDepScratch[n] = depKey;
    return n + 1;
  }

  function pushReplayEntryDeps(n, view, entryOff, count, stride) {
    for (let i = 0; i < count; i += 1) {
      const resType = readU32Local(view, entryOff + i * stride + 4);
      const resId = readU32Local(view, entryOff + i * stride + 8);
      if (resId === 0) continue;
      if (resType === REPLAY_BIND_RESOURCE_TYPE_BUFFER) {
        n = pushReplayDep(n, REPLAY_DEP_KIND_BUFFER, resId);
      } else if (resType === REPLAY_BIND_RESOURCE_TYPE_TEXTURE_VIEW) {
        n = pushReplayDep(n, REPLAY_DEP_KIND_TEXTURE, resId);
      } else if (resType === REPLAY_BIND_RESOURCE_TYPE_SAMPLER) {
        n = pushReplayDep(n, REPLAY_DEP_KIND_SAMPLER, resId);
      }
    }
    return n;
  }

  // Fills replayDepScratch[0..n) with a CreateBindGroup(2) packet's dependency keys; returns n.
  function collectReplayBindGroupDeps(opcode, view, payloadOffset, payloadBytes) {
    if (payloadBytes < 16) return 0;
    let n = 0;
    if (opcode === OPCODES_LOCAL.CREATE_BIND_GROUP2) {
      const layoutId = readU32Local(view, payloadOffset + 4);
      if (layoutId > 0) n = pushReplayDep(n, REPLAY_DEP_KIND_LAYOUT, layoutId);
      const count = readU32Local(view, payloadOffset + 8);
      if (count > 0 && count <= REPLAY_MAX_BIND_GROUP_ENTRIES && 16 + count * 48 <= payloadBytes) {
        n = pushReplayEntryDeps(n, view, payloadOffset + 16, count, 48);
      }
    } else if (opcode === OPCODES_LOCAL.CREATE_BIND_GROUP) {
      const pipelineOrLayoutId = readU32Local(view, payloadOffset + 4);
      if (pipelineOrLayoutId > 0) n = pushReplayDep(n, REPLAY_DEP_KIND_PIPELINE, pipelineOrLayoutId);
      const count = readU32Local(view, payloadOffset + 12);
      if (count > 0 && count <= REPLAY_MAX_BIND_GROUP_ENTRIES && 16 + count * 32 <= payloadBytes) {
        n = pushReplayEntryDeps(n, view, payloadOffset + 16, count, 32);
      }
    }
    return n;
  }

  function indexReplayBindGroupDeps(processor, bgId, opcode, view, payloadOffset, payloadBytes) {
    unlinkReplayBindGroupDeps(processor, bgId);
    const n = collectReplayBindGroupDeps(opcode, view, payloadOffset, payloadBytes);
    if (n === 0) {
      return;
    }
    if (!processor._replayBindGroupDeps) {
      processor._replayBindGroupDeps = new Map();
    }
    if (n === 1) {
      processor._replayBindGroupDeps.set(bgId, replayDepScratch[0]);
      addReplayBindGroupDepEdge(processor, replayDepScratch[0], bgId);
      return;
    }
    const depList = replayDepScratch.slice(0, n);
    processor._replayBindGroupDeps.set(bgId, depList);
    for (let i = 0; i < n; i += 1) {
      addReplayBindGroupDepEdge(processor, depList[i], bgId);
    }
  }

  // Lazy bind-group records (#2419, replay_bind_group_stage.js); without it all records are eager.
  const EAGER_BG_STAGE = { init(p) { p._replayBgPending = new Map(); }, applyCap() {}, clear() {}, onRecreate() {},
    stageCreate: () => false, onDestroy: () => false, getStaged: () => undefined, touch: () => false, materialize: () => 0 };
  let bgStage = EAGER_BG_STAGE; let bgStageResolved = false; // resolved at the first processor init
  function resolveBgStage() {
    try {
      if (!(root && root.PlayGta6ReplayBindGroupStage) && typeof importScripts === 'function') importScripts('./replay_bind_group_stage.js');
      return (root && root.PlayGta6ReplayBindGroupStage) || (typeof require === 'function' ? require('./replay_bind_group_stage.js') : null) || EAGER_BG_STAGE;
    } catch (_) { return EAGER_BG_STAGE; }
  }

  function removeDeadReplayBindGroupById(processor, bgId) {
    unlinkReplayBindGroupDeps(processor, bgId);
    const bgKey = makeReplayDepKey(REPLAY_KIND_BIND_GROUP, bgId);
    if (processor._replayBindGroupKeys) {
      if (processor._replayBindGroupKeys.delete(bgId) && processor._replayBindGroupTailId === bgId) {
        processor._replayBindGroupTailId = undefined;
      }
    }
    removeReplayIdIndex(processor, bgId, bgKey);
    if (
      processor._bindGroupBudget &&
      typeof processor._bindGroupBudget.forgetEvicted === 'function'
    ) {
      processor._bindGroupBudget.forgetEvicted(bgId);
    }
    const entry = processor._replayLog.get(bgKey);
    if (!entry) {
      return 0;
    }
    processor._replayLog.delete(bgKey);
    const bytes = entry.payload.byteLength;
    processor._replayLogBytes = Math.max(0, processor._replayLogBytes - bytes);
    processor._replayBindGroupBytes = Math.max(0, (processor._replayBindGroupBytes || 0) - bytes);
    processor._replayBindGroupPrunedCount = (processor._replayBindGroupPrunedCount || 0) + 1;
    if (processor._replayAsyncActive && !processor._replayingResources) {
      processor._replayAsyncDeltaKeys.delete(bgKey);
    }
    return 1;
  }

  function pruneReplayBindGroupsForDepKey(processor, depKey) {
    const depMap = processor._replayDepToBindGroups;
    if (!depMap || depMap.size === 0) {
      return 0;
    }
    const stored = depMap.get(depKey);
    if (stored === undefined) {
      return 0;
    }
    depMap.delete(depKey);
    if (typeof stored === 'number') {
      return removeDeadReplayBindGroupById(processor, stored);
    }
    let pruned = 0;
    for (const bgId of stored) {
      pruned += removeDeadReplayBindGroupById(processor, bgId);
    }
    return pruned;
  }

  // opcode -> [resource kind, replay phase (1 = leaf resources ... 5 = bind groups), numeric kindCode]
  const REPLAY_CREATE_OPCODES = new Map([
    [OPCODES_LOCAL.CREATE_BUFFER, ['buffer', 1, REPLAY_KIND_BUFFER]],
    [OPCODES_LOCAL.CREATE_TEXTURE, ['texture', 1, REPLAY_KIND_TEXTURE]],
    [OPCODES_LOCAL.CREATE_TEXTURE2, ['texture', 1, REPLAY_KIND_TEXTURE]],
    [OPCODES_LOCAL.CREATE_SAMPLER, ['sampler', 1, REPLAY_KIND_SAMPLER]],
    [OPCODES_LOCAL.CREATE_SAMPLER2, ['sampler', 1, REPLAY_KIND_SAMPLER]],
    [OPCODES_LOCAL.CREATE_SHADER_MODULE, ['shaderModule', 1, REPLAY_KIND_SHADER_MODULE]],
    [OPCODES_LOCAL.CREATE_BIND_GROUP_LAYOUT, ['bindGroupLayout', 2, REPLAY_KIND_BIND_GROUP_LAYOUT]],
    [OPCODES_LOCAL.CREATE_PIPELINE_LAYOUT, ['pipelineLayout', 3, REPLAY_KIND_PIPELINE_LAYOUT]],
    [OPCODES_LOCAL.CREATE_RENDER_PIPELINE, ['renderPipeline', 4, REPLAY_KIND_RENDER_PIPELINE]],
    [OPCODES_LOCAL.CREATE_RENDER_PIPELINE2, ['renderPipeline', 4, REPLAY_KIND_RENDER_PIPELINE]],
    [OPCODES_LOCAL.CREATE_COMPUTE_PIPELINE, ['computePipeline', 4, REPLAY_KIND_COMPUTE_PIPELINE]],
    [OPCODES_LOCAL.CREATE_COMPUTE_PIPELINE2, ['computePipeline', 4, REPLAY_KIND_COMPUTE_PIPELINE]],
    [OPCODES_LOCAL.CREATE_BIND_GROUP, ['bindGroup', 5, REPLAY_KIND_BIND_GROUP]],
    [OPCODES_LOCAL.CREATE_BIND_GROUP2, ['bindGroup', 5, REPLAY_KIND_BIND_GROUP]],
  ]);

  const REPLAY_RESOURCE_KINDS = Object.freeze([
    'buffer',
    'texture',
    'sampler',
    'shaderModule',
    'bindGroupLayout',
    'pipelineLayout',
    'renderPipeline',
    'computePipeline',
    'bindGroup',
  ]);

  // ABI v2 opcodes are only meaningful once the packet extension is installed.
  const REPLAY_EXTENSION_OPCODES = new Set([
    OPCODES_LOCAL.CREATE_BIND_GROUP_LAYOUT,
    OPCODES_LOCAL.CREATE_PIPELINE_LAYOUT,
    OPCODES_LOCAL.CREATE_RENDER_PIPELINE2,
    OPCODES_LOCAL.CREATE_COMPUTE_PIPELINE2,
    OPCODES_LOCAL.CREATE_BIND_GROUP2,
    OPCODES_LOCAL.CREATE_SAMPLER2,
    OPCODES_LOCAL.CREATE_TEXTURE2,
  ]);

  // W100: bounded WebGPU device-loss recovery.
  const MAX_DEVICE_RECOVERY_ATTEMPTS = 5;
  const DEFAULT_DEVICE_RECOVERY_MIN_INTERVAL_MS = 1000;
  // #2419: after a failed attempt, re-signal the loss on a timer (2, 4, 8, 16 s). A TDR
  // (DXGI_ERROR_DEVICE_HUNG) leaves the removed D3D12 device in Chrome's GPU process for ~10-20 s, so
  // the first attempt (same millisecond as the loss) fails, and nothing else signals the lost device.
  const DEVICE_RECOVERY_RETRY_BASE_MS = 2000;
  const DEVICE_RECOVERY_RETRY_MAX_MS = 16000;
  const DEVICE_LOST_ERROR_PATTERN =
    /valid external instance reference no longer exists|instance (?:was |has been |is )?(?:lost|destroyed|dropped)|device (?:is |was |has been )?(?:lost|destroyed)/i;

  const OPTIONAL_ADAPTER_FEATURES = Object.freeze([
    'texture-compression-bc',
    // #2419: 3D BC textures otherwise fall back to rgba8 (4-8x the bytes, uploads skipped).
    'texture-compression-bc-sliced-3d',
    'depth32float-stencil8',
    'float32-filterable',
    'bgra8unorm-storage',
    'rg11b10ufloat-renderable',
    'texture-formats-tier1',
    'texture-formats-tier2',
    'float32-blendable',
    'dual-source-blending',
    'depth-clip-control',
    'indirect-first-instance',
    // GPUTextureViewDescriptor.swizzle for D3D12 SRV component mappings (texture_view_swizzle.js).
    'texture-component-swizzle',
  ]);

  const OPTIONAL_ADAPTER_LIMIT_SPECS = Object.freeze([
    Object.freeze({ name: 'maxSampledTexturesPerShaderStage', defaultMin: 16, cap: 256 }),
    Object.freeze({ name: 'maxSamplersPerShaderStage', defaultMin: 16, cap: 64 }),
    Object.freeze({ name: 'maxStorageBuffersPerShaderStage', defaultMin: 8, cap: 32 }),
    Object.freeze({ name: 'maxUniformBuffersPerShaderStage', defaultMin: 12, cap: 32 }),
    Object.freeze({ name: 'maxStorageTexturesPerShaderStage', defaultMin: 4, cap: 16 }),
    Object.freeze({ name: 'maxBindingsPerBindGroup', defaultMin: 1000, cap: 4096 }),
    Object.freeze({ name: 'maxBufferSize', defaultMin: 256 * 1024 * 1024, cap: 1024 * 1024 * 1024 }),
    Object.freeze({
      name: 'maxStorageBufferBindingSize',
      defaultMin: 128 * 1024 * 1024,
      cap: 512 * 1024 * 1024,
    }),
    Object.freeze({ name: 'maxComputeWorkgroupStorageSize', defaultMin: 16384, cap: 65536 }),
    // Texture dimension & array-layer parity with Native Dawn (runtime/gpu/native_exec/m2_model.h).
    Object.freeze({ name: 'maxTextureDimension1D', defaultMin: 8192, cap: 16384 }),
    Object.freeze({ name: 'maxTextureDimension2D', defaultMin: 8192, cap: 16384 }),
    Object.freeze({ name: 'maxTextureDimension3D', defaultMin: 2048, cap: 16384 }),
    Object.freeze({ name: 'maxTextureArrayLayers', defaultMin: 256, cap: 2048 }),
    // Per-pass & compute limits parity with Native Dawn: 5-MRT 3D G-buffer passes require
    // >= 40 bytes/sample (> 32 WebGPU core default); D3D12 allows 64 and Metal/Vulkan up to 128.
    Object.freeze({ name: 'maxColorAttachments', defaultMin: 8, cap: 16 }),
    Object.freeze({ name: 'maxColorAttachmentBytesPerSample', defaultMin: 32, cap: 128 }),
    Object.freeze({ name: 'maxBindGroups', defaultMin: 4, cap: 8 }),
    Object.freeze({ name: 'maxInterStageShaderVariables', defaultMin: 16, cap: 32 }),
    Object.freeze({ name: 'maxVertexBuffers', defaultMin: 8, cap: 16 }),
    Object.freeze({ name: 'maxVertexAttributes', defaultMin: 16, cap: 32 }),
    Object.freeze({ name: 'maxDynamicUniformBuffersPerPipelineLayout', defaultMin: 8, cap: 16 }),
    Object.freeze({ name: 'maxComputeInvocationsPerWorkgroup', defaultMin: 256, cap: 1024 }),
    Object.freeze({ name: 'maxComputeWorkgroupSizeX', defaultMin: 256, cap: 1024 }),
    Object.freeze({ name: 'maxComputeWorkgroupSizeY', defaultMin: 256, cap: 1024 }),
  ]);

  const SUBGROUPS_FEATURE_NAME = 'subgroups';

  function toNonNegativeInt(value, fallback = 0) {
    if (value === undefined || value === null || value === '') {
      return fallback;
    }
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n) || n < 0) {
      return fallback;
    }
    return Math.floor(n);
  }

  function resolvePositiveIntOption(value, fallback) {
    return Number.isInteger(value) && value > 0 ? value : fallback;
  }

  function fallbackNormalizeSwapchainAlphaMode(alphaMode) {
    if (typeof alphaMode === 'string') {
      const key = alphaMode.trim().toLowerCase();
      if (key === 'premultiplied' || key === 'opaque') {
        return key;
      }
    }
    return 'opaque';
  }

  function fallbackConfigureCanvasContextWithCopySrc(ctx, baseConfig) {
    if (!ctx || typeof ctx.configure !== 'function' || !baseConfig || typeof baseConfig !== 'object') {
      return { configured: false, copySrcEnabled: false };
    }
    const renderAttachment =
      typeof GPUTextureUsage !== 'undefined' && typeof GPUTextureUsage.RENDER_ATTACHMENT === 'number'
        ? GPUTextureUsage.RENDER_ATTACHMENT
        : 0x10;
    const copySrc =
      typeof GPUTextureUsage !== 'undefined' && typeof GPUTextureUsage.COPY_SRC === 'number'
        ? GPUTextureUsage.COPY_SRC
        : 0x01;
    const baseUsage =
      typeof baseConfig.usage === 'number' && Number.isFinite(baseConfig.usage) && baseConfig.usage > 0
        ? baseConfig.usage
        : renderAttachment;
    try {
      ctx.configure({ ...baseConfig, usage: baseUsage | copySrc });
      return { configured: true, copySrcEnabled: true };
    } catch (_) {
      ctx.configure({ ...baseConfig });
      return { configured: true, copySrcEnabled: false };
    }
  }

  function classifyGpuErrorType(raw) {
    if (typeof raw !== 'string') {
      return null;
    }
    const normalized = raw.trim().toLowerCase();
    if (!normalized) {
      return null;
    }
    if (
      normalized === 'out-of-memory' ||
      normalized === 'out_of_memory' ||
      normalized === 'outofmemory' ||
      normalized === 'oom' ||
      normalized.includes('outofmemory') ||
      normalized.includes('out-of-memory') ||
      normalized.includes('out_of_memory')
    ) {
      return 'out-of-memory';
    }
    if (normalized === 'validation' || normalized.includes('validation')) {
      return 'validation';
    }
    if (normalized === 'internal' || normalized.includes('internal')) {
      return 'internal';
    }
    return null;
  }

  function normalizeValidationErrorType(error, event) {
    if (error && typeof error === 'object') {
      if (typeof GPUOutOfMemoryError === 'function' && error instanceof GPUOutOfMemoryError) {
        return 'out-of-memory';
      }
      if (typeof GPUValidationError === 'function' && error instanceof GPUValidationError) {
        return 'validation';
      }
      if (typeof GPUInternalError === 'function' && error instanceof GPUInternalError) {
        return 'internal';
      }
      const fromType = classifyGpuErrorType(error.type);
      if (fromType) {
        return fromType;
      }
      const fromName = classifyGpuErrorType(error.name);
      if (fromName) {
        return fromName;
      }
      if (error.constructor && typeof error.constructor.name === 'string') {
        const fromCtor = classifyGpuErrorType(error.constructor.name);
        if (fromCtor) {
          return fromCtor;
        }
      }
    }
    if (event && typeof event === 'object') {
      const fromEventType = classifyGpuErrorType(event.errorType);
      if (fromEventType) {
        return fromEventType;
      }
    }
    return 'unknown';
  }

  function sanitizeValidationErrorMessage(rawMessage) {
    let msg;
    if (typeof rawMessage === 'string') {
      msg = rawMessage;
    } else if (rawMessage === null || rawMessage === undefined) {
      return '';
    } else {
      msg = String(rawMessage);
    }

    msg = msg.replace(/[\r\n\t]+/g, ' ').replace(/[\x00-\x1F\x7F]+/g, '');

    // Strip file:// URLs and host filesystem paths (Windows drive, UNC, and Unix paths).
    msg = msg.replace(/\bfile:\/\/[^\s"'`<>)\]]+/gi, '<path>');
    msg = msg.replace(/\\\\[^\s\\"'`<>)\]]+\\[^\s"'`<>)\]]+/g, '<path>');
    msg = msg.replace(/(["'`])[A-Za-z]:[\\\/][^"'`\r\n]+\1/g, '$1<path>$1');
    msg = msg.replace(/\b[A-Za-z]:[\\\/][^\s"'`<>)\],;]+/g, '<path>');
    msg = msg.replace(
      /(["'`])\/(?:Users|home|var|tmp|private|etc|opt|usr|Volumes|mnt|root|Library|Applications|System)\/[^"'`\r\n]+\1/gi,
      '$1<path>$1'
    );
    msg = msg.replace(
      /(^|[\s"'`(\[=,:])\/(?:[A-Za-z0-9._-]+\/)+[A-Za-z0-9._~+-]+/g,
      '$1<path>'
    );

    // Strip long embedded buffers (data URIs, byte arrays, hex dumps, base64 blobs).
    msg = msg.replace(/\bdata:[^\s;,'"`<>]+;base64,[A-Za-z0-9+/=]{16,}/gi, '<buffer>');
    msg = msg.replace(
      /(?:\b(?:0x)?[0-9a-fA-F]{1,4}\s*,\s*){16,}(?:0x)?[0-9a-fA-F]{1,4}\b/g,
      '<buffer>'
    );
    msg = msg.replace(/(?:\b[0-9a-fA-F]{2}\s+){16,}[0-9a-fA-F]{2}\b/g, '<buffer>');
    msg = msg.replace(/\b(?:0x)?[0-9a-fA-F]{48,}\b/g, '<buffer>');
    msg = msg.replace(
      /(^|[\s"'`(\[=,:])[A-Za-z0-9+/]{64,}={0,2}(?=$|[\s"'`)\]=,.;:])/g,
      '$1<buffer>'
    );

    msg = msg.replace(/\s{2,}/g, ' ').trim();

    if (msg.length > MAX_VALIDATION_ERROR_MESSAGE_LENGTH) {
      msg = `${msg.slice(0, MAX_VALIDATION_ERROR_MESSAGE_LENGTH - 3)}...`;
    }
    return msg;
  }

  /**
   * Reduce a thrown/rejected WebGPU error to a single-line `Name: message` string with URLs
   * stripped and length capped, suitable for validation telemetry.
   *
   * @param {unknown} err
   * @returns {string}
   */
  function sanitizeGpuErrorDetail(err) {
    let name = '';
    let message = '';
    try {
      if (err && typeof err === 'object') {
        name = typeof err.name === 'string' ? err.name : '';
        message = typeof err.message === 'string' ? err.message : '';
      } else if (err !== undefined && err !== null) {
        message = String(err);
      }
    } catch (_) {
      message = '';
    }
    message = message
      .replace(/\b(?:https?|file|blob):\/\/\S+/gi, '<url>')
      .replace(/\s+/g, ' ')
      .trim();
    if (message.length === 0) {
      message = 'operation failed';
    }
    const detail = name && name !== 'Error' ? `${name}: ${message}` : message;
    return detail.length > MAX_GPU_ERROR_DETAIL_CHARS
      ? `${detail.slice(0, MAX_GPU_ERROR_DETAIL_CHARS - 3)}...`
      : detail;
  }

  function sanitizeGpuAdapterField(rawValue) {
    if (typeof rawValue !== 'string') {
      return '';
    }
    let str = rawValue
      .replace(/[\r\n\t]+/g, ' ')
      .replace(/[\x00-\x1F\x7F]+/g, '');
    // Strip file:// URLs and host filesystem paths (Windows drive, UNC, and Unix paths).
    str = str.replace(/\bfile:\/\/[^\s"'`<>)\]]+/gi, '');
    str = str.replace(/\\\\[^\s\\"'`<>)\]]+\\[^\s"'`<>)\]]+/g, '');
    str = str.replace(/(["'`])[A-Za-z]:[\\\/][^"'`\r\n]+\1/g, '');
    str = str.replace(/\b[A-Za-z]:[\\\/][^\s"'`<>)\],;]+/g, '');
    str = str.replace(
      /(["'`])\/(?:Users|home|var|tmp|private|etc|opt|usr|Volumes|mnt|root|Library|Applications|System)\/[^"'`\r\n]+\1/gi,
      ''
    );
    str = str.replace(
      /(^|[\s"'`(\[=,:])\/(?:[A-Za-z0-9._-]+\/)+[A-Za-z0-9._~+-]+/g,
      '$1'
    );
    str = str.replace(/[^\x20-\x7E]/g, '');
    str = str.replace(/\s{2,}/g, ' ').trim().toLowerCase();
    if (str.length > MAX_GPU_ADAPTER_FIELD_LENGTH) {
      str = str.slice(0, MAX_GPU_ADAPTER_FIELD_LENGTH).trimEnd();
    }
    return str;
  }

  function sanitizeGpuAdapterInfo(rawInfo, adapter = null) {
    const src = rawInfo && typeof rawInfo === 'object' ? rawInfo : {};
    const vendor = sanitizeGpuAdapterField(src.vendor);
    const architecture = sanitizeGpuAdapterField(src.architecture);
    const device = sanitizeGpuAdapterField(src.device);
    const description = sanitizeGpuAdapterField(src.description);
    let label = sanitizeGpuAdapterField(src.label);
    if (!label) {
      const parts = [];
      for (const part of [vendor, architecture, device, description]) {
        if (part && !parts.includes(part)) {
          parts.push(part);
        }
      }
      label = sanitizeGpuAdapterField(parts.join(' ')) || 'unknown';
    }
    const isFallbackAdapter = Boolean(
      src.isFallbackAdapter === true ||
        (adapter && typeof adapter === 'object' && adapter.isFallbackAdapter === true)
    );
    return {
      vendor,
      architecture,
      device,
      description,
      label,
      isFallbackAdapter,
    };
  }

  /**
   * Extract and sanitize WebGPU adapter metadata from `adapter.info` or async
   * `adapter.requestAdapterInfo()` (W257), stripping host paths, control characters,
   * and bounding every string field to `MAX_GPU_ADAPTER_FIELD_LENGTH` (96) chars.
   *
   * @param {GPUAdapter | object | null | undefined} adapter
   */
  async function extractSanitizedGpuAdapter(adapter) {
    if (!adapter || typeof adapter !== 'object') {
      return sanitizeGpuAdapterInfo(null, null);
    }
    let rawInfo = null;
    try {
      if (adapter.info && typeof adapter.info === 'object') {
        rawInfo = adapter.info;
      }
    } catch (_) {
      rawInfo = null;
    }
    const hasPopulatedField = Boolean(
      rawInfo &&
        ((typeof rawInfo.vendor === 'string' && rawInfo.vendor.trim().length > 0) ||
          (typeof rawInfo.architecture === 'string' && rawInfo.architecture.trim().length > 0) ||
          (typeof rawInfo.device === 'string' && rawInfo.device.trim().length > 0) ||
          (typeof rawInfo.description === 'string' && rawInfo.description.trim().length > 0) ||
          (typeof rawInfo.label === 'string' && rawInfo.label.trim().length > 0))
    );
    if (!hasPopulatedField && typeof adapter.requestAdapterInfo === 'function') {
      try {
        const asyncInfo = await adapter.requestAdapterInfo();
        if (asyncInfo && typeof asyncInfo === 'object') {
          rawInfo = rawInfo ? { ...rawInfo, ...asyncInfo } : asyncInfo;
        }
      } catch (_) {
        // Gracefully ignore requestAdapterInfo rejections or unsupported environments.
      }
    }
    return sanitizeGpuAdapterInfo(rawInfo, adapter);
  }

  function selectSupportedAdapterFeatures(adapter) {
    if (!adapter || !adapter.features || typeof adapter.features.has !== 'function') {
      return [];
    }
    const supported = [];
    for (let i = 0; i < OPTIONAL_ADAPTER_FEATURES.length; i += 1) {
      const feature = OPTIONAL_ADAPTER_FEATURES[i];
      try {
        if (adapter.features.has(feature)) {
          supported.push(feature);
        }
      } catch (_) {
        // Ignore feature-probe errors from non-standard or mock adapter feature sets.
      }
    }
    return supported;
  }

  function selectSupportedAdapterLimits(adapter) {
    if (!adapter || typeof adapter !== 'object') {
      return {};
    }
    let limits;
    try {
      limits = adapter.limits;
    } catch (_) {
      return {};
    }
    if (!limits || typeof limits !== 'object') {
      return {};
    }
    const requiredLimits = {};
    for (let i = 0; i < OPTIONAL_ADAPTER_LIMIT_SPECS.length; i += 1) {
      const { name, defaultMin, cap } = OPTIONAL_ADAPTER_LIMIT_SPECS[i];
      let supported;
      try {
        supported = limits[name];
      } catch (_) {
        continue;
      }
      if (typeof supported !== 'number' || !Number.isFinite(supported)) {
        continue;
      }
      const clamped = Math.min(Math.floor(supported), cap);
      if (clamped > defaultMin) {
        requiredLimits[name] = clamped;
      }
    }
    return requiredLimits;
  }

  function deviceSupportsTimestampQuery(device) {
    if (!device || typeof device !== 'object') {
      return false;
    }
    const features = device.features;
    if (!features || typeof features.has !== 'function') {
      return false;
    }
    try {
      if (!features.has('timestamp-query')) {
        return false;
      }
    } catch (_) {
      return false;
    }
    return typeof device.createQuerySet === 'function' && typeof device.createBuffer === 'function';
  }

  function adapterSupportsSubgroups(adapterOrDevice) {
    if (
      !adapterOrDevice ||
      typeof adapterOrDevice !== 'object' ||
      !adapterOrDevice.features ||
      typeof adapterOrDevice.features.has !== 'function'
    ) {
      return false;
    }
    try {
      return Boolean(adapterOrDevice.features.has(SUBGROUPS_FEATURE_NAME));
    } catch (_) {
      return false;
    }
  }

  function sanitizeSubgroupSize(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return null;
    }
    const floored = Math.floor(value);
    return Number.isSafeInteger(floored) && floored > 0 ? floored : null;
  }

  function readSafeProp(obj, key) {
    if (!obj || typeof obj !== 'object') {
      return undefined;
    }
    try {
      return obj[key];
    } catch (_) {
      return undefined;
    }
  }

  function extractSubgroupCapabilities({
    adapter = null,
    device = null,
    enabledFeatures = null,
    gpuAdapter = null,
    hasSubgroups = undefined,
    subgroupMinSize = undefined,
    subgroupMaxSize = undefined,
  } = {}) {
    let resolvedHasSubgroups = false;
    if (typeof hasSubgroups === 'boolean') {
      resolvedHasSubgroups = hasSubgroups;
    } else if (Array.isArray(enabledFeatures)) {
      resolvedHasSubgroups = enabledFeatures.includes(SUBGROUPS_FEATURE_NAME);
    } else if (adapterSupportsSubgroups(device)) {
      resolvedHasSubgroups = true;
    }

    const deviceAdapterInfo = readSafeProp(device, 'adapterInfo');
    const adapterInfo = readSafeProp(adapter, 'info');
    const deviceLimits = readSafeProp(device, 'limits');
    const adapterLimits = readSafeProp(adapter, 'limits');

    const minCandidates = [
      subgroupMinSize,
      readSafeProp(deviceAdapterInfo, 'subgroupMinSize'),
      readSafeProp(adapterInfo, 'subgroupMinSize'),
      readSafeProp(gpuAdapter, 'subgroupMinSize'),
      readSafeProp(deviceLimits, 'subgroupMinSize'),
      readSafeProp(deviceLimits, 'minSubgroupSize'),
      readSafeProp(adapterLimits, 'subgroupMinSize'),
      readSafeProp(adapterLimits, 'minSubgroupSize'),
    ];
    let resolvedMinSize = null;
    for (let i = 0; i < minCandidates.length; i += 1) {
      const clean = sanitizeSubgroupSize(minCandidates[i]);
      if (clean !== null) {
        resolvedMinSize = clean;
        break;
      }
    }

    const maxCandidates = [
      subgroupMaxSize,
      readSafeProp(deviceAdapterInfo, 'subgroupMaxSize'),
      readSafeProp(adapterInfo, 'subgroupMaxSize'),
      readSafeProp(gpuAdapter, 'subgroupMaxSize'),
      readSafeProp(deviceLimits, 'subgroupMaxSize'),
      readSafeProp(deviceLimits, 'maxSubgroupSize'),
      readSafeProp(adapterLimits, 'subgroupMaxSize'),
      readSafeProp(adapterLimits, 'maxSubgroupSize'),
    ];
    let resolvedMaxSize = null;
    for (let i = 0; i < maxCandidates.length; i += 1) {
      const clean = sanitizeSubgroupSize(maxCandidates[i]);
      if (clean !== null) {
        resolvedMaxSize = clean;
        break;
      }
    }

    return {
      hasSubgroups: Boolean(resolvedHasSubgroups),
      subgroupMinSize: resolvedMinSize,
      subgroupMaxSize: resolvedMaxSize,
    };
  }

  /**
   * Request a GPUDevice from `adapter` using the optional feature / elevated limit negotiation
   * (including opportunistic `'subgroups'` when supported by `adapter.features`, with clean fallback
   * without `'subgroups'`, then features only, then a bare device). Shared by initial init and W100
   * device-loss recovery so a recovered device exposes the same capabilities.
   *
   * @param {GPUAdapter} adapter
   */
  async function requestNegotiatedDevice(adapter, extraFeatures = null) {
    if (!adapter || typeof adapter !== 'object' || typeof adapter.requestDevice !== 'function') {
      throw new Error('WebGPU adapter unavailable for requestDevice');
    }
    // Opt-in diagnostics features (e.g. timestamp-query for gpu_pass_timestamps.js), when supported.
    const baseFeatures = selectSupportedAdapterFeatures(adapter).concat(
      (Array.isArray(extraFeatures) ? extraFeatures : []).filter((f) => adapter.features && adapter.features.has(f))
    );
    const adapterHasSubgroups = adapterSupportsSubgroups(adapter);
    const requiredFeatures =
      adapterHasSubgroups && !baseFeatures.includes(SUBGROUPS_FEATURE_NAME)
        ? [...baseFeatures, SUBGROUPS_FEATURE_NAME]
        : baseFeatures;
    const requiredLimits = selectSupportedAdapterLimits(adapter);
    const hasRequiredFeatures = requiredFeatures.length > 0;
    const hasBaseFeatures = baseFeatures.length > 0;
    const hasRequiredLimits = Object.keys(requiredLimits).length > 0;
    let device;
    let enabledFeatures = [];
    if (hasRequiredFeatures || hasRequiredLimits) {
      const deviceDesc = {};
      if (hasRequiredFeatures) {
        deviceDesc.requiredFeatures = requiredFeatures;
      }
      if (hasRequiredLimits) {
        deviceDesc.requiredLimits = requiredLimits;
      }
      try {
        device = await adapter.requestDevice(deviceDesc);
        enabledFeatures = hasRequiredFeatures ? requiredFeatures.slice() : [];
      } catch (_) {
        let acquired = false;
        if (adapterHasSubgroups) {
          // Fallback 1: retry without `'subgroups'` while keeping all other negotiated features & limits.
          const fallbackDesc = {};
          if (hasBaseFeatures) {
            fallbackDesc.requiredFeatures = baseFeatures;
          }
          if (hasRequiredLimits) {
            fallbackDesc.requiredLimits = requiredLimits;
          }
          if (hasBaseFeatures || hasRequiredLimits) {
            try {
              device = await adapter.requestDevice(fallbackDesc);
              enabledFeatures = hasBaseFeatures ? baseFeatures.slice() : [];
              acquired = true;
            } catch (_withoutSubgroupsErr) {
              acquired = false;
            }
          }
        }
        if (!acquired) {
          const retryFeatures = adapterHasSubgroups ? baseFeatures : requiredFeatures;
          if (retryFeatures.length > 0 && hasRequiredLimits) {
            try {
              device = await adapter.requestDevice({ requiredFeatures: retryFeatures });
              enabledFeatures = retryFeatures.slice();
              acquired = true;
            } catch (_featureErr) {
              acquired = false;
            }
          }
        }
        if (!acquired) {
          device = await adapter.requestDevice();
          enabledFeatures = [];
        }
      }
    } else {
      device = await adapter.requestDevice();
    }
    if (device && device.features && typeof device.features.has === 'function') {
      enabledFeatures = selectSupportedAdapterFeatures(device);
      if (adapterSupportsSubgroups(device) && !enabledFeatures.includes(SUBGROUPS_FEATURE_NAME)) {
        enabledFeatures.push(SUBGROUPS_FEATURE_NAME);
      }
    }
    const subgroupCaps = extractSubgroupCapabilities({
      adapter,
      device,
      enabledFeatures,
    });
    return {
      device,
      enabledFeatures,
      hasSubgroups: subgroupCaps.hasSubgroups,
      subgroupMinSize: subgroupCaps.subgroupMinSize,
      subgroupMaxSize: subgroupCaps.subgroupMaxSize,
    };
  }

  /**
   * True when `err` looks like a lost GPUDevice / torn-down WebGPU instance (`OperationError`,
   * `A valid external Instance reference no longer exists.`, `... device is lost`).
   *
   * @param {unknown} err
   * @returns {boolean}
   */
  function isDeviceLostError(err) {
    if (err === null || err === undefined) {
      return false;
    }
    let name = '';
    let message = '';
    try {
      if (typeof err === 'object') {
        name = typeof err.name === 'string' ? err.name : '';
        message = typeof err.message === 'string' ? err.message : '';
      } else if (typeof err === 'string') {
        message = err;
      }
    } catch (_) {
      return false;
    }
    return name === 'OperationError' || DEVICE_LOST_ERROR_PATTERN.test(message);
  }

  /**
   * Reduce a `GPUDeviceLostInfo` (`{ reason, message }`) to a sanitized single-line string.
   *
   * @param {unknown} info
   * @returns {string}
   */
  function sanitizeDeviceLostInfo(info) {
    let reason = '';
    let message = '';
    try {
      if (info && typeof info === 'object') {
        reason = typeof info.reason === 'string' ? info.reason : '';
        message = typeof info.message === 'string' ? info.message : '';
      } else if (typeof info === 'string') {
        message = info;
      }
    } catch (_) {
      // Fall through with empty fields.
    }
    const safeReason = /^[A-Za-z_-]{1,32}$/.test(reason) ? reason : 'unknown';
    return sanitizeGpuErrorDetail({
      name: `DeviceLost(${safeReason})`,
      message: message || 'device lost',
    });
  }

  /**
   * W100: read sanitized device-loss counters from `processor.getDeviceLossStats()` (or a
   * `stats.deviceLoss` object), defaulting to zeros / null / false.
   */
  function resolveDeviceLossTelemetry(processor, stats) {
    let raw = null;
    if (processor && typeof processor.getDeviceLossStats === 'function') {
      try {
        raw = processor.getDeviceLossStats();
      } catch (_) {
        raw = null;
      }
    }
    if (
      (!raw || typeof raw !== 'object') &&
      stats &&
      stats.deviceLoss &&
      typeof stats.deviceLoss === 'object'
    ) {
      raw = stats.deviceLoss;
    }
    const src = raw && typeof raw === 'object' ? raw : {};
    let lastDeviceLostReason = null;
    if (typeof src.lastDeviceLostReason === 'string' && src.lastDeviceLostReason.length > 0) {
      lastDeviceLostReason = sanitizeGpuErrorDetail({ message: src.lastDeviceLostReason });
    }
    const deviceStats = {
      deviceLostCount: toNonNegativeInt(src.deviceLostCount, 0),
      deviceRecoveredCount: toNonNegativeInt(src.deviceRecoveredCount, 0),
      lastDeviceLostReason,
      deviceRecovering: src.deviceRecovering === true,
    };
    // W104: live-resource replay counters (only when the processor tracks replay).
    if (src.replayedResourceCount !== undefined || src.replayedBufferWriteCount !== undefined) {
      deviceStats.replayedResourceCount = toNonNegativeInt(src.replayedResourceCount, 0);
      deviceStats.replayedBufferWriteCount = toNonNegativeInt(src.replayedBufferWriteCount, 0);
    }
    if (src.replayBindGroupEvictions !== undefined || src.replayLogOverflowCount !== undefined) {
      deviceStats.replayBindGroupEvictions = toNonNegativeInt(src.replayBindGroupEvictions, 0);
      deviceStats.replayLogOverflowCount = toNonNegativeInt(src.replayLogOverflowCount, 0);
    }
    if (src.deviceGeneration !== undefined || src.deviceRecoveryGeneration !== undefined) {
      deviceStats.deviceGeneration = toNonNegativeInt(src.deviceGeneration, 0);
      deviceStats.deviceRecoveryGeneration = toNonNegativeInt(src.deviceRecoveryGeneration, 0);
      deviceStats.deviceRecoveryCount = toNonNegativeInt(src.deviceRecoveryCount !== undefined ? src.deviceRecoveryCount : src.deviceRecoveredCount, 0);
    }
    return deviceStats;
  }

  /**
   * Default WebGPU device re-acquisition helper used during W100 device-loss recovery.
   */
  async function recoverGpuDeviceWithAdapter(targetProcessor, { canvas = null, gpu = null } = {}) {
    const webgpu =
      gpu && typeof gpu === 'object'
        ? gpu
        : typeof navigator !== 'undefined' && navigator.gpu
          ? navigator.gpu
          : null;
    if (!webgpu) {
      throw new Error('navigator.gpu unavailable in worker');
    }
    const adapter = await webgpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('no WebGPU adapter available');
    }
    const gpuAdapter = await extractSanitizedGpuAdapter(adapter);
    const {
      device,
      enabledFeatures,
      hasSubgroups,
      subgroupMinSize,
      subgroupMaxSize,
    } = await requestNegotiatedDevice(adapter);
    if (!device || typeof device !== 'object') {
      throw new Error('requestDevice returned no device');
    }
    let format = targetProcessor && targetProcessor.format ? targetProcessor.format : 'bgra8unorm';
    try {
      const preferred = webgpu.getPreferredCanvasFormat();
      if (typeof preferred === 'string' && preferred.length > 0) {
        format = preferred;
      }
    } catch (_) {
      // Keep the previous format.
    }
    let ctx = targetProcessor ? targetProcessor.ctx : null;
    if (canvas && typeof canvas.getContext === 'function') {
      try {
        const nextCtx = canvas.getContext('webgpu');
        if (nextCtx) {
          ctx = nextCtx;
        }
      } catch (_) {
        // Fall back to the existing context object.
      }
    }
    return {
      device,
      ctx,
      format,
      gpuAdapter,
      adapter,
      enabledFeatures,
      hasSubgroups,
      subgroupMinSize,
      subgroupMaxSize,
    };
  }

  /**
   * Stateful coordinator for GPU validation-error capture, device-lost detection & bounded
   * recovery, live-resource replay log & shadow-buffer replay, and device reset/rebind.
   * Delegates cleanly from `WgpuCommandProcessor` while keeping processor fields and method
   * hooks 100% compatible.
   */
  class WgpuDeviceRecovery {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._normalizeSwapchainAlphaMode =
        typeof opts.normalizeSwapchainAlphaMode === 'function'
          ? opts.normalizeSwapchainAlphaMode
          : fallbackNormalizeSwapchainAlphaMode;
      this._configureCanvasContextWithCopySrc =
        typeof opts.configureCanvasContextWithCopySrc === 'function'
          ? opts.configureCanvasContextWithCopySrc
          : fallbackConfigureCanvasContextWithCopySrc;
    }

    // -------------------------------------------------------------------------
    // Validation error capture & swapchain / device error hooking
    // -------------------------------------------------------------------------

    ensureValidationErrorHooked(processor) {
      if (processor._destroyed) {
        return false;
      }
      if (processor._swapchainValidationAttached) {
        return true;
      }
      return processor._hookDeviceUncapturedError(processor.device);
    }

    addValidationErrorListener(processor, callback) {
      if (typeof callback !== 'function') {
        throw new TypeError('addValidationErrorListener requires a callback function');
      }
      processor._validationErrorCallbacks.add(callback);
      processor._ensureValidationErrorHooked();
      return () => {
        processor._validationErrorCallbacks.delete(callback);
        if (
          processor._validationErrorCallbacks.size === 0 &&
          !processor._captureValidationErrors &&
          !processor._swapchain
        ) {
          processor._unhookDeviceUncapturedError();
        }
      };
    }

    getValidationErrors(processor) {
      return processor._validationErrors.map((entry) => ({ ...entry }));
    }

    clearValidationErrors(processor) {
      processor._validationErrors.length = 0;
      processor._validationErrorDedup.clear();
      processor._validationErrorPostedCount = 0;
    }

    unhookDeviceUncapturedError(processor) {
      const prevDevice = processor._validationErrorHookedDevice;
      const prevHandler = processor._boundDeviceUncapturedErrorHandler;
      processor._validationErrorHookedDevice = null;
      processor._boundDeviceUncapturedErrorHandler = null;

      if (
        prevDevice &&
        prevHandler &&
        typeof prevDevice.removeEventListener === 'function'
      ) {
        try {
          prevDevice.removeEventListener('uncapturederror', prevHandler);
        } catch (_) {
          // Ignore removal failures on torn-down or mock devices.
        }
      }
    }

    hookDeviceUncapturedError(processor, device) {
      if (!device || typeof device !== 'object') {
        processor._unhookDeviceUncapturedError();
        return false;
      }
      if (
        device === processor._validationErrorHookedDevice &&
        processor._boundDeviceUncapturedErrorHandler
      ) {
        return true;
      }
      processor._unhookDeviceUncapturedError();
      if (typeof device.addEventListener !== 'function') {
        return false;
      }
      const handler = (event) => {
        if (processor._destroyed || processor.device !== device) {
          return;
        }
        processor._recordValidationError(event);
      };
      processor._validationErrorHookedDevice = device;
      processor._boundDeviceUncapturedErrorHandler = handler;
      device.addEventListener('uncapturederror', handler);
      return true;
    }

    unhookSwapchainValidation(processor) {
      const prevSwapchain = processor._swapchain;
      if (prevSwapchain && processor._swapchainValidationAttached) {
        if (
          '_onValidationError' in prevSwapchain &&
          prevSwapchain._onValidationError === processor._swapchainWrappedOnValidationError
        ) {
          prevSwapchain._onValidationError = processor._swapchainOriginalOnValidationError;
        }
      }
      processor._swapchainValidationAttached = false;
      processor._swapchainOriginalOnValidationError = null;
      processor._swapchainWrappedOnValidationError = null;
    }

    attachSwapchain(processor, swapchain, opts = {}) {
      processor._unhookSwapchainValidation();
      processor._unhookDeviceUncapturedError();

      if (!swapchain || typeof swapchain !== 'object') {
        processor._swapchain = null;
        processor._ownsSwapchain = false;
        if (processor._captureValidationErrors || processor._validationErrorCallbacks.size > 0) {
          processor._hookDeviceUncapturedError(processor.device);
        }
        return null;
      }

      processor._swapchain = swapchain;
      processor._ownsSwapchain = Boolean(opts && opts.owned);

      if (!processor.device && swapchain.device) {
        processor.device = swapchain.device;
      }
      if (!processor.ctx && swapchain.context) {
        processor.ctx = swapchain.context;
      }

      if ('_onValidationError' in swapchain) {
        const prevCb =
          typeof swapchain._onValidationError === 'function' ? swapchain._onValidationError : null;
        const wrappedCb = (record) => {
          if (prevCb) {
            try {
              prevCb(record);
            } catch (_) {
              // Isolate prior callback failures.
            }
          }
          processor._recordValidationError(record);
        };
        swapchain._onValidationError = wrappedCb;
        processor._swapchainOriginalOnValidationError = prevCb;
        processor._swapchainWrappedOnValidationError = wrappedCb;
        processor._swapchainValidationAttached = true;

        // If a custom mock swapchain exposes `_onValidationError` without hooking the device itself,
        // fall back to attaching directly on `device`.
        const swapchainHookedDevice =
          swapchain._errorHookedDevice === processor.device ||
          typeof swapchain._hookUncapturedError === 'function';
        if (!swapchainHookedDevice) {
          processor._hookDeviceUncapturedError(processor.device);
        }
      } else if (typeof swapchain.setOnValidationError === 'function') {
        swapchain.setOnValidationError((record) => {
          processor._recordValidationError(record);
        });
        processor._swapchainValidationAttached = true;
      } else {
        processor._hookDeviceUncapturedError(processor.device);
      }

      if (
        processor._displayBounds !== null &&
        !swapchain.isDestroyed &&
        typeof swapchain.setDisplayBounds === 'function'
      ) {
        try {
          swapchain.setDisplayBounds(processor._displayBounds);
        } catch (_) {
          // Non-fatal: ignore custom mock swapchain display bounds errors.
        }
      }

      return processor._swapchain;
    }

    bindDevice(processor, newDevice, opts = {}) {
      if (processor._destroyed) {
        throw new Error('WgpuCommandProcessor has been destroyed');
      }
      processor.device = newDevice;
      if (opts && typeof opts.format === 'string' && opts.format.length > 0) {
        processor.format = opts.format;
        processor._syncBinkPresentationFormat(processor.format);
      }
      if (processor.asyncPipelineCache && processor.asyncPipelineCache.device !== newDevice) {
        processor._resetAsyncPipelineCache(newDevice);
      }
      processor._specializedFallbackPipelines.clear();
      processor._specializedFallbackBindGroups.clear();

      if (
        processor._swapchain &&
        !processor._swapchain.isDestroyed &&
        typeof processor._swapchain.recover === 'function' &&
        opts.recoverSwapchain !== false
      ) {
        processor._swapchain.recover(newDevice, opts.format);
        if (
          !processor._swapchainValidationAttached &&
          (processor._captureValidationErrors || processor._validationErrorCallbacks.size > 0)
        ) {
          processor._hookDeviceUncapturedError(newDevice);
        }
      } else if (processor._captureValidationErrors || processor._validationErrorCallbacks.size > 0) {
        processor._hookDeviceUncapturedError(newDevice);
      } else {
        processor._unhookDeviceUncapturedError();
      }
    }

    recordValidationError(processor, eventOrRecord) {
      if (processor._destroyed) {
        return null;
      }
      const rawError =
        eventOrRecord && typeof eventOrRecord === 'object' && 'error' in eventOrRecord
          ? eventOrRecord.error
          : eventOrRecord;
      const type = normalizeValidationErrorType(rawError, eventOrRecord);

      let rawMessage = '';
      if (rawError && typeof rawError === 'object' && typeof rawError.message === 'string') {
        rawMessage = rawError.message;
      } else if (
        eventOrRecord &&
        typeof eventOrRecord === 'object' &&
        typeof eventOrRecord.message === 'string'
      ) {
        rawMessage = eventOrRecord.message;
      } else if (typeof rawError === 'string') {
        rawMessage = rawError;
      } else if (rawError !== null && rawError !== undefined) {
        rawMessage = String(rawError);
      }

      const message = sanitizeValidationErrorMessage(rawMessage);
      let timestampMs;
      if (
        rawError &&
        typeof rawError === 'object' &&
        typeof rawError.timestampMs === 'number' &&
        Number.isFinite(rawError.timestampMs)
      ) {
        timestampMs = rawError.timestampMs;
      } else if (
        eventOrRecord &&
        typeof eventOrRecord === 'object' &&
        typeof eventOrRecord.timestampMs === 'number' &&
        Number.isFinite(eventOrRecord.timestampMs)
      ) {
        timestampMs = eventOrRecord.timestampMs;
      } else {
        const nowVal = processor._validationNow();
        timestampMs = typeof nowVal === 'number' && Number.isFinite(nowVal) ? nowVal : Date.now();
      }

      processor._validationErrorCount += 1;

      const dedupKey = `${type}|${message}`;
      const existingDedup = processor._validationErrorDedup.get(dedupKey);
      if (existingDedup) {
        existingDedup.count += 1;
        processor._validationErrorSuppressedCount += 1;
        return null;
      }

      if (processor._validationErrorPostedCount >= processor._maxValidationErrorPosts) {
        if (processor._validationErrorDedup.size < MAX_VALIDATION_ERROR_DEDUP_ENTRIES) {
          processor._validationErrorDedup.set(dedupKey, { count: 1, seq: 0, capped: true });
        }
        processor._validationErrorSuppressedCount += 1;
        return null;
      }

      processor._validationErrorSeq += 1;
      processor._validationErrorPostedCount += 1;
      if (processor._validationErrorDedup.size >= MAX_VALIDATION_ERROR_DEDUP_ENTRIES) {
        const oldestKey = processor._validationErrorDedup.keys().next().value;
        if (oldestKey !== undefined) {
          processor._validationErrorDedup.delete(oldestKey);
        }
      }
      processor._validationErrorDedup.set(dedupKey, { count: 1, seq: processor._validationErrorSeq });

      const record = {
        seq: processor._validationErrorSeq,
        type,
        message,
        timestampMs,
      };

      processor._validationErrors.push(record);
      if (processor._validationErrors.length > processor._maxValidationErrorHistory) {
        processor._validationErrors.shift();
      }

      const totalCount = processor._validationErrorCount;
      for (const cb of Array.from(processor._validationErrorCallbacks)) {
        try {
          cb({ ...record }, totalCount);
        } catch (_) {
          // Isolate callback failures so validation error reporting never crashes the worker.
        }
      }

      return { ...record };
    }

    recordOpValidationError(processor, operation, errOrMessage, errorType = 'validation') {
      if (processor._destroyed) {
        return null;
      }
      const opPrefix = typeof operation === 'string' && operation.length > 0 ? operation : 'WebGPU';
      let detail;
      if (errOrMessage && typeof errOrMessage === 'object' && typeof errOrMessage.message === 'string') {
        detail = errOrMessage.message;
      } else if (typeof errOrMessage === 'string') {
        detail = errOrMessage;
      } else if (errOrMessage !== null && errOrMessage !== undefined) {
        detail = String(errOrMessage);
      } else {
        detail = 'operation failed';
      }
      const trimmed = detail.trim();
      const message =
        trimmed.length === 0
          ? `${opPrefix}: operation failed`
          : trimmed.toLowerCase().startsWith(`${opPrefix.toLowerCase()}:`)
            ? trimmed
            : `${opPrefix}: ${trimmed}`;
      return processor._recordValidationError({
        error: {
          type: errorType,
          message,
        },
      });
    }

    // -------------------------------------------------------------------------
    // Device-lost detection & bounded recovery lifecycle (W100)
    // -------------------------------------------------------------------------

    hookDeviceLost(processor, device) {
      if (!device || typeof device !== 'object') {
        processor._deviceLostHookedDevice = null;
        return false;
      }
      if (device === processor._deviceLostHookedDevice) {
        return false;
      }
      let lost;
      try {
        lost = device.lost;
      } catch (_) {
        processor._deviceLostHookedDevice = null;
        return false;
      }
      if (!lost || typeof lost.then !== 'function') {
        processor._deviceLostHookedDevice = null;
        return false;
      }
      processor._deviceLostHookedDevice = device;
      const generation = processor._deviceGeneration;
      try {
        Promise.resolve(lost).then(
          (info) => {
            try {
              processor._handleDeviceLostInfo(info, device, generation);
            } catch (_) {
              // Never allow device.lost handling errors to become unhandled rejections.
            }
          },
          () => {
            // A rejected `lost` promise carries no actionable information.
          }
        );
      } catch (_) {
        processor._deviceLostHookedDevice = null;
        return false;
      }
      return true;
    }

    handleDeviceLostInfo(processor, info, device, generation) {
      if (
        processor._destroyed ||
        generation !== processor._deviceGeneration ||
        processor.device !== device
      ) {
        return;
      }
      let reason = null;
      try {
        reason = info && typeof info === 'object' ? info.reason : null;
      } catch (_) {
        reason = null;
      }
      if (reason === 'destroyed') {
        // `device.destroy()` was called intentionally by the host; do not recover.
        return;
      }
      processor._signalDeviceLost(sanitizeDeviceLostInfo(info), 'device.lost');
    }

    maybeSignalDeviceLostFromError(processor, err, source) {
      try {
        if (!isDeviceLostError(err)) {
          return false;
        }
        return processor._signalDeviceLost(sanitizeGpuErrorDetail(err), source);
      } catch (_) {
        return false;
      }
    }

    signalDeviceLost(processor, reason, source) {
      if (processor._destroyed || processor._deviceRecovering || processor._signalingDeviceLost) {
        return false;
      }
      const firstForGeneration = processor._deviceLostGeneration !== processor._deviceGeneration;
      if (firstForGeneration) {
        processor._deviceLostGeneration = processor._deviceGeneration;
        processor._deviceLost = true;
        processor._deviceLostCount += 1;
        processor._lastDeviceLostReason =
          typeof reason === 'string' && reason.length > 0 ? reason : null;
        const pipeStats =
          processor.asyncPipelineCache &&
          typeof processor.asyncPipelineCache.getStats === 'function'
            ? processor.asyncPipelineCache.getStats()
            : null;
        const pipeDetail = pipeStats
          ? `, asyncPipeInFlight=${pipeStats.inFlight || 0}, asyncPipeQueued=${pipeStats.queued || 0}, asyncPipeCompiled=${pipeStats.compiled || 0}, asyncPipeMaxMs=${Math.round(pipeStats.maxCompileMs || 0)}`
          : '';
        processor._logDiagnostic(
          'warn',
          `[wgpu_worker] WebGPU device lost (${source}, gen=${processor._deviceGeneration}, replayEntries=${processor._replayLog.size}${pipeDetail}, rangedShaderActive=${processor._activeRangedShaderCompiles}, rangedShaderQueued=${processor._rangedShaderCompileQueue.length}): ${processor._lastDeviceLostReason || 'unknown'}`
        );
      }
      const listener = processor._deviceLossListener;
      if (listener) {
        processor._signalingDeviceLost = true;
        try {
          listener({
            reason: processor._lastDeviceLostReason,
            source,
            generation: processor._deviceGeneration,
            firstForGeneration,
          });
        } catch (_) {
          // Listener failures must not escape into the render loop.
        } finally {
          processor._signalingDeviceLost = false;
        }
      }
      return true;
    }

    setDeviceLossListener(processor, listener) {
      processor._deviceLossListener = typeof listener === 'function' ? listener : null;
    }

    getDeviceLossStats(processor) {
      return {
        deviceLostCount: processor._deviceLostCount,
        deviceRecoveredCount: processor._deviceRecoveredCount,
        deviceRecoveryCount: processor._deviceRecoveredCount,
        deviceGeneration: processor._deviceGeneration || 0,
        deviceRecoveryGeneration: processor._deviceRecoveryGeneration || 0,
        deviceRecoveryFailedCount: processor._deviceRecoveryFailedCount,
        lastDeviceLostReason: processor._lastDeviceLostReason,
        deviceRecovering: processor._deviceRecovering,
        deviceLost: processor._deviceLost,
        droppedWhileRecovering: processor._droppedWhileRecoveringCount,
        replayedResourceCount: processor._replayedResourceCount,
        replayedBufferWriteCount: processor._replayedBufferWriteCount,
        replayLogEntries: processor._replayLog.size,
        replayBindGroupEvictions: processor._replayBindGroupEvictions,
        replayBindGroupPrunedCount: processor._replayBindGroupPrunedCount || 0,
        replayLogOverflowCount: processor._replayLogOverflowCount,
      };
    }

    beginDeviceRecovery(processor) {
      if (processor._destroyed || processor._deviceRecovering) return false;
      processor._deviceRecovering = true;
      processor._pendingEncoder = null;
      processor._hasPendingUploadCommands = false;
      processor._hasPendingBatchedCopyOrClear = false;
      if (processor._bindGroupBudget && typeof processor._bindGroupBudget.reset === 'function') processor._bindGroupBudget.reset();
      if (processor._textureClearTracker && typeof processor._textureClearTracker.reset === 'function') processor._textureClearTracker.reset();
      if (processor._textureTwins && typeof processor._textureTwins.onDeviceLost === 'function') {
        try { processor._textureTwins.onDeviceLost(); } catch (_) {}
      }
      if (processor._textureReusePool && typeof processor._textureReusePool.onDeviceLost === 'function') { try { processor._textureReusePool.onDeviceLost(); } catch (_) {} }
      processor._clearPassCommands();
      return true;
    }

    endDeviceRecovery(processor, success) {
      const wasRecovering = processor._deviceRecovering;
      processor._deviceRecovering = false;
      if (!wasRecovering) return;
      if (success && !processor._destroyed) {
        processor._deviceRecoveredCount += 1;
        processor._deviceLost = false;
        const rg = getRecoveryGenMod();
        if (rg) rg.recordSuccessfulDeviceRecovery(processor);
        else processor._deviceRecoveryGeneration = ((processor._deviceRecoveryGeneration || 0) + 1) >>> 0;
      } else {
        processor._deviceRecoveryFailedCount += 1;
        this.scheduleDeviceRecoveryRetry(processor);
      }
    }

    /** Re-signals the loss after a backoff so the next attempt does not depend on later GPU errors. */
    scheduleDeviceRecoveryRetry(processor) {
      const base = Number.isFinite(processor._deviceRecoveryRetryBaseMs)
        ? processor._deviceRecoveryRetryBaseMs
        : DEVICE_RECOVERY_RETRY_BASE_MS;
      if (processor._destroyed || !(base > 0) || typeof setTimeout !== 'function') {
        return false;
      }
      const failures = Math.max(1, processor._deviceRecoveryFailedCount);
      const delay = Math.min(base * 2 ** Math.min(failures - 1, 16), Math.max(base, DEVICE_RECOVERY_RETRY_MAX_MS));
      const generation = processor._deviceGeneration;
      const timer = setTimeout(() => {
        if (processor._destroyed || !processor._deviceLost || processor._deviceGeneration !== generation) {
          return;
        }
        processor._signalDeviceLost(processor._lastDeviceLostReason, 'recovery-retry');
      }, delay);
      if (timer && typeof timer.unref === 'function') {
        timer.unref();
      }
      return true;
    }

    // -------------------------------------------------------------------------
    // Live-resource replay log & bounded shadow-buffer replay (W104 / W105)
    // -------------------------------------------------------------------------

    clearReplayLog(processor) {
      bgStage.clear(processor);
      const rl = getReplayLogMod();
      if (rl) {
        rl.clearReplayLog(processor);
        return;
      }
      if (processor._replayLog) processor._replayLog.clear();
      if (processor._bufferReplayMeta) processor._bufferReplayMeta.clear();
      if (processor._replayBindGroupKeys) processor._replayBindGroupKeys.clear();
      if (processor._replayKeysById) processor._replayKeysById.clear();
      if (processor._replayBindGroupDeps) processor._replayBindGroupDeps.clear();
      if (processor._replayDepToBindGroups) processor._replayDepToBindGroups.clear();
      processor._replayBindGroupTailId = undefined;
      processor._replayBindGroupBytes = 0;
      processor._replayLogBytes = 0;
      if (processor._replayAsyncDeltaKeys) processor._replayAsyncDeltaKeys.clear();
      if (processor._replayAsyncDestroyedIds) processor._replayAsyncDestroyedIds.clear();
      if (processor._replayAsyncShadowIds) processor._replayAsyncShadowIds.clear();
      processor._clearShadowBuffers();
    }

    setEnableResourceReplay(processor, enabled, opts = null) {
      processor._resourceReplayEnabled = enabled !== false;
      if (!processor._resourceReplayEnabled && opts && opts.clear === true) {
        this.clearReplayLog(processor);
      }
      return processor._resourceReplayEnabled;
    }

    setEnableShadowBufferReplay(processor, enabled, opts = null) {
      processor._shadowBufferReplayEnabled = enabled !== false;
      if (!processor._shadowBufferReplayEnabled && opts && opts.clear === true) {
        processor._clearShadowBuffers();
      }
      return processor._shadowBufferReplayEnabled;
    }

    clearShadowBuffers(processor) {
      if (processor.replayShadows && typeof processor.replayShadows.clear === 'function') {
        processor.replayShadows.clear();
      } else {
        processor._shadowBuffers.clear();
        processor._fallbackShadowBufferBytes = 0;
      }
    }

    touchReplayBindGroup(processor, id) {
      if (!processor._resourceReplayEnabled || bgStage.touch(processor, id) || processor._replayBindGroupKeys.size === 0) {
        return;
      }
      if (processor._replayBindGroupTailId === id) {
        return;
      }
      // Second-chance LRU (#2419): flag the entry instead of a Map delete + set per bind;
      // evictOldestReplayBindGroup requeues flagged entries once.
      const key = processor._replayBindGroupKeys.get(id);
      const entry = key !== undefined ? processor._replayLog.get(key) : undefined;
      if (entry !== undefined) {
        entry.touched = true;
        processor._replayBindGroupTailId = id;
      }
    }

    hasReplayBindGroup(processor, id) {
      const staged = bgStage.getStaged(processor, id); if (staged !== undefined) return staged !== null;
      return Boolean(
        processor &&
          processor._replayBindGroupKeys &&
          processor._replayBindGroupKeys.size > 0 &&
          processor._replayBindGroupKeys.has(id)
      );
    }

    getReplayBindGroupEntry(processor, id) {
      const staged = bgStage.getStaged(processor, id); if (staged !== undefined) return staged;
      if (!processor || !processor._replayBindGroupKeys || processor._replayBindGroupKeys.size === 0) {
        return null;
      }
      const key = processor._replayBindGroupKeys.get(id);
      if (key === undefined) {
        return null;
      }
      return processor._replayLog.get(key) || null;
    }

    evictOldestReplayBindGroup(processor) {
      const bgKeys = processor._replayBindGroupKeys;
      if (!bgKeys || bgKeys.size === 0) {
        return false;
      }
      const budget = processor._bindGroupBudget || null;
      const hasIsEvicted = Boolean(
        budget && !budget.destroyed && typeof budget.isEvicted === 'function'
      );
      const hasWasEvicted = Boolean(
        !hasIsEvicted && budget && !budget.destroyed && typeof budget.wasEvicted === 'function'
      );
      const canCheckEvicted = hasIsEvicted || hasWasEvicted;
      const hasTemplateCheck = Boolean(
        budget && typeof budget.hasPrunedRebuildDescriptor === 'function'
      );
      const hasLastUseCheck = Boolean(
        budget && !budget.destroyed && typeof budget.getLastUseFrame === 'function'
      );
      const currentFrame = typeof processor.frameCount === 'number' ? processor.frameCount : 0;

      let victimId = undefined;
      let victimKey = undefined;
      let victimEntry = null;
      let victimTier = 4;
      let scanned = 0;
      let requeueBudget = bgKeys.size;

      // Persistent live iterator (#2419): a fresh `for...of` walks every slot deleted by earlier evictions
      // until the Map rehashes; a live iterator resumes in oldest-first order and restarts once at the end.
      let iter = processor._replayBgEvictIterMap === bgKeys ? processor._replayBgEvictIter : null;
      for (let restarted = false; ; ) {
        let step = iter ? iter.next() : { done: true };
        if (step.done) {
          if (restarted) break;
          restarted = true;
          iter = processor._replayBgEvictIter = bgKeys.entries(); processor._replayBgEvictIterMap = bgKeys;
          step = iter.next();
          if (step.done) break;
        }
        const candId = step.value[0];
        const candKey = step.value[1];
        const entry = processor._replayLog.get(candKey);
        if (!entry) {
          bgKeys.delete(candId);
          if (processor._replayBindGroupTailId === candId) {
            processor._replayBindGroupTailId = undefined;
          }
          unlinkReplayBindGroupDeps(processor, candId);
          removeReplayIdIndex(processor, candId, candKey);
          if (
            budget &&
            typeof budget.forgetEvicted === 'function' &&
            !(hasTemplateCheck && budget.hasPrunedRebuildDescriptor(candId))
          ) {
            budget.forgetEvicted(candId);
          }
          continue;
        }
        if (entry.touched === true && requeueBudget > 0) {
          entry.touched = false;
          requeueBudget -= 1;
          bgKeys.delete(candId);
          bgKeys.set(candId, candKey);
          continue;
        }
        if (!canCheckEvicted) {
          victimId = candId;
          victimKey = candKey;
          victimEntry = entry;
          break;
        }
        const evictedByBudget = hasIsEvicted
          ? budget.isEvicted(candId)
          : budget.wasEvicted(candId);
        let tier;
        if (!evictedByBudget) {
          const lastUse = hasLastUseCheck ? budget.getLastUseFrame(candId) : -1;
          tier = lastUse >= currentFrame && lastUse >= 0 ? 3 : 0;
        } else {
          tier = hasTemplateCheck && budget.hasPrunedRebuildDescriptor(candId) ? 1 : 2;
        }
        if (tier < victimTier) {
          victimId = candId;
          victimKey = candKey;
          victimEntry = entry;
          victimTier = tier;
          if (tier === 0) {
            break;
          }
        }
        scanned += 1;
        if (scanned >= REPLAY_BG_EVICT_SCAN_LIMIT) {
          break;
        }
      }

      if (!victimEntry) {
        return false;
      }

      bgKeys.delete(victimId);
      if (processor._replayBindGroupTailId === victimId) {
        processor._replayBindGroupTailId = undefined;
      }
      unlinkReplayBindGroupDeps(processor, victimId);
      removeReplayIdIndex(processor, victimId, victimKey);

      if (budget) {
        const wasEvicted = canCheckEvicted
          ? hasIsEvicted
            ? budget.isEvicted(victimId)
            : budget.wasEvicted(victimId)
          : false;
        let hasRebuildPath = Boolean(
          hasTemplateCheck && budget.hasPrunedRebuildDescriptor(victimId)
        );
        if (
          wasEvicted &&
          !hasRebuildPath &&
          typeof budget.stashPrunedRebuildDescriptor === 'function'
        ) {
          hasRebuildPath = Boolean(budget.stashPrunedRebuildDescriptor(victimId, victimEntry));
        }
        if (!hasRebuildPath && typeof budget.forgetEvicted === 'function') {
          budget.forgetEvicted(victimId);
        }
      }

      processor._replayLog.delete(victimKey);
      const evictedBytes = victimEntry.payload.byteLength;
      processor._replayLogBytes = Math.max(0, processor._replayLogBytes - evictedBytes);
      processor._replayBindGroupBytes = Math.max(
        0,
        (processor._replayBindGroupBytes || 0) - evictedBytes
      );
      processor._replayBindGroupEvictions += 1;
      if (processor._replayAsyncActive && !processor._replayingResources) {
        processor._replayAsyncDeltaKeys.delete(victimKey);
      }
      if (processor._replayBindGroupEvictions >= processor._replayEvictionWarnNext) {
        processor._replayEvictionWarnNext =
          processor._replayEvictionWarnNext === 1 ? 64 : processor._replayEvictionWarnNext * 8;
        processor._logDiagnostic(
          'warn',
          `[wgpu_worker] replay log evicted oldest bindGroup (evictions=${processor._replayBindGroupEvictions}, liveBindGroups=${processor._replayBindGroupKeys.size}/${processor._replayLogMaxBindGroups}, replayEntries=${processor._replayLog.size}/${processor._replayLogMaxEntries})`
        );
      }
      return true;
    }

    /**
     * MemoryPressureController trim hook: evict oldest replay bind-group payloads until
     * `_replayBindGroupBytes <= targetBytes`. Strictly lossless (never touches live GPU state).
     */
    trimReplayBindGroupsToBytes(processor, targetBytes = 0) {
      const target =
        typeof targetBytes === 'number' && Number.isFinite(targetBytes) && targetBytes > 0
          ? Math.floor(targetBytes)
          : 0;
      bgStage.materialize(processor, this, 0);
      const bytesBefore = processor._replayBindGroupBytes || 0;
      let evictedCount = 0;
      while (
        (processor._replayBindGroupBytes || 0) > target &&
        processor._replayBindGroupKeys.size > 0
      ) {
        if (!this.evictOldestReplayBindGroup(processor)) {
          break;
        }
        evictedCount += 1;
      }
      const remainingBytes = processor._replayBindGroupBytes || 0;
      return {
        evictedCount,
        reclaimedBytes: Math.max(0, bytesBefore - remainingBytes),
        remainingBytes,
        remainingCount: processor._replayBindGroupKeys.size,
      };
    }

    applyReplayLogPerfProfile(processor) {
      const scaled = resolveReplayLogLimitsForProfile(
        processor._memoryProfile,
        processor._perfProfileName
      );
      if (!processor._hasExplicitReplayLogMaxEntries) {
        processor._replayLogMaxEntries = scaled.maxEntries;
      }
      if (!processor._hasExplicitReplayLogMaxBytes) {
        processor._replayLogMaxBytes = scaled.maxBytes;
      }
      if (!processor._hasExplicitReplayLogMaxBindGroups) {
        processor._replayLogMaxBindGroups = scaled.maxBindGroups;
      }
      bgStage.applyCap(processor, this);
      while (
        processor._replayBindGroupKeys.size > processor._replayLogMaxBindGroups ||
        (processor._replayBindGroupKeys.size > 0 &&
          processor._replayLogBytes > processor._replayLogMaxBytes)
      ) {
        if (!processor._evictOldestReplayBindGroup()) {
          break;
        }
      }
    }

    initReplayLogState(processor, options, memoryProfile) {
      const opts = options && typeof options === 'object' ? options : {};
      const limits = resolveReplayLogLimitsForProfile(memoryProfile, null);
      const rg = getRecoveryGenMod();
      if (rg) rg.initDeviceRecoveryGenState(processor, opts);
      const rl = getReplayLogMod();
      processor._bufferReplayMeta = new Map();
      processor._replayLog = rl ? rl.createReplayLogMap(processor._bufferReplayMeta) : new Map();
      processor._replayKeysById = new Map();
      processor._replayLogBytes = 0;
      processor._replayBindGroupBytes = 0;
      processor._hasExplicitReplayLogMaxEntries = opts.replayLogMaxEntries !== undefined;
      processor._hasExplicitReplayLogMaxBytes = opts.replayLogMaxBytes !== undefined;
      processor._hasExplicitReplayLogMaxBindGroups =
        opts.replayMaxBindGroups !== undefined || opts.replayLogMaxBindGroups !== undefined;
      processor._replayLogMaxEntries = resolvePositiveIntOption(opts.replayLogMaxEntries, limits.maxEntries);
      processor._replayLogMaxBytes = resolvePositiveIntOption(opts.replayLogMaxBytes, limits.maxBytes);
      processor._replayLogMaxBindGroups = resolvePositiveIntOption(
        opts.replayMaxBindGroups !== undefined ? opts.replayMaxBindGroups : opts.replayLogMaxBindGroups,
        limits.maxBindGroups
      );
      processor._replayBindGroupKeys = new Map();
      processor._replayBindGroupDeps = new Map();
      processor._replayDepToBindGroups = new Map();
      processor._replayBindGroupPrunedCount = 0;
      processor._replayBindGroupTailId = undefined;
      processor._replayLogOverflowCount = 0;
      if (!bgStageResolved) { bgStage = resolveBgStage(); bgStageResolved = true; }
      bgStage.init(processor, opts, collectReplayBindGroupDeps, replayDepScratch);
    }

    /**
     * Prune dead or superseded bind-group replay entries that depend on `resourceId`.
     * When `kind` is specified (e.g. `'buffer'`, `'texture'`, `'sampler'`, `'bindGroupLayout'`,
     * `'renderPipeline'`, `'computePipeline'`), only bind groups referencing that exact resource
     * kind + ID are pruned; when `kind` is omitted/null (full `DESTROY_RESOURCE`), all resource
     * kinds for `resourceId` are pruned cleanly in O(1 + dead_dependents).
     */
    pruneReplayBindGroupsForResource(processor, resourceId, kind = null) {
      if (
        !processor ||
        !processor._replayDepToBindGroups ||
        processor._replayDepToBindGroups.size === 0
      ) {
        return 0;
      }
      const id = resourceId >>> 0;
      if (id === 0) {
        return 0;
      }
      if (kind === 'buffer') {
        return pruneReplayBindGroupsForDepKey(
          processor,
          makeReplayDepKey(REPLAY_DEP_KIND_BUFFER, id)
        );
      }
      if (kind === 'texture') {
        return pruneReplayBindGroupsForDepKey(
          processor,
          makeReplayDepKey(REPLAY_DEP_KIND_TEXTURE, id)
        );
      }
      if (kind === 'sampler') {
        return pruneReplayBindGroupsForDepKey(
          processor,
          makeReplayDepKey(REPLAY_DEP_KIND_SAMPLER, id)
        );
      }
      if (kind === 'bindGroupLayout') {
        return (
          pruneReplayBindGroupsForDepKey(
            processor,
            makeReplayDepKey(REPLAY_DEP_KIND_LAYOUT, id)
          ) +
          pruneReplayBindGroupsForDepKey(
            processor,
            makeReplayDepKey(REPLAY_DEP_KIND_PIPELINE, id)
          )
        );
      }
      if (kind === 'renderPipeline' || kind === 'computePipeline' || kind === 'pipeline') {
        return pruneReplayBindGroupsForDepKey(
          processor,
          makeReplayDepKey(REPLAY_DEP_KIND_PIPELINE, id)
        );
      }
      return (
        pruneReplayBindGroupsForDepKey(processor, makeReplayDepKey(REPLAY_DEP_KIND_BUFFER, id)) +
        pruneReplayBindGroupsForDepKey(processor, makeReplayDepKey(REPLAY_DEP_KIND_TEXTURE, id)) +
        pruneReplayBindGroupsForDepKey(processor, makeReplayDepKey(REPLAY_DEP_KIND_SAMPLER, id)) +
        pruneReplayBindGroupsForDepKey(processor, makeReplayDepKey(REPLAY_DEP_KIND_LAYOUT, id)) +
        pruneReplayBindGroupsForDepKey(processor, makeReplayDepKey(REPLAY_DEP_KIND_PIPELINE, id))
      );
    }

    recordReplayPacket(processor, opcode, view, payloadOffset, payloadBytes) {
      if (!processor._resourceReplayEnabled || processor._replayingResources || payloadBytes < 4) {
        return;
      }
      if (opcode === OPCODES_LOCAL.WRITE_BUFFER) {
        if (processor._shadowBufferReplayEnabled) {
          processor._recordShadowBufferWrite(view, payloadOffset, payloadBytes);
        }
        return;
      }
      if (opcode === OPCODES_LOCAL.DESTROY_RESOURCE) {
        const destroyedId = readU32Local(view, payloadOffset);
        if (!bgStage.onDestroy(processor, destroyedId)) processor._forgetReplayResource(destroyedId);
        return;
      }
      const spec = REPLAY_CREATE_OPCODES.get(opcode);
      if (!spec) {
        return;
      }
      const kind = spec[0];
      const phase = spec[1];
      const kindCode = spec[2];
      const id = readU32Local(view, payloadOffset);
      if (kind === 'bindGroup' && bgStage.stageCreate(processor, this, kind, id, opcode, phase, view, payloadOffset, payloadBytes)) {
        return;
      }
      if ((kindCode === REPLAY_KIND_RENDER_PIPELINE || kindCode === REPLAY_KIND_COMPUTE_PIPELINE) && processor._releasedPipelines) {
        processor._releasedPipelines.delete(id); // the guest re-created a released id (pipeline_memory_budget.js)
      }
      const key = makeReplayDepKey(kindCode, id);
      const previous = processor._replayLog.get(key);
      if (previous) {
        processor._replayLog.delete(key);
        const prevBytes = previous.payload.byteLength;
        processor._replayLogBytes = Math.max(0, processor._replayLogBytes - prevBytes);
        removeReplayIdIndex(processor, id, key);
        if (kindCode === REPLAY_KIND_BIND_GROUP) {
          unlinkReplayBindGroupDeps(processor, id);
          processor._replayBindGroupKeys.delete(id);
          if (processor._replayBindGroupTailId === id) {
            processor._replayBindGroupTailId = undefined;
          }
          processor._replayBindGroupBytes = Math.max(
            0,
            (processor._replayBindGroupBytes || 0) - prevBytes
          );
        } else if (
          kindCode === REPLAY_KIND_BUFFER ||
          kindCode === REPLAY_KIND_TEXTURE ||
          kindCode === REPLAY_KIND_SAMPLER ||
          kindCode === REPLAY_KIND_BIND_GROUP_LAYOUT ||
          kindCode === REPLAY_KIND_RENDER_PIPELINE ||
          kindCode === REPLAY_KIND_COMPUTE_PIPELINE
        ) {
          // Re-creating a GPU resource invalidates the prior GPU object, so any recorded
          // bind groups referencing the superseded resource ID are dead and pruned cleanly.
          this.pruneReplayBindGroupsForResource(processor, id, kind);
          bgStage.onRecreate(processor, kind, id);
        }
      }
      if (kindCode === REPLAY_KIND_BUFFER) {
        // A re-created buffer starts zero-filled; its old contents & metadata must not be replayed.
        if (processor._bufferReplayMeta) {
          processor._bufferReplayMeta.delete(id);
        }
        processor._dropShadowBuffer(id);
        if (processor._replayAsyncActive && !processor._replayingResources && processor._replayAsyncShadowIds) {
          processor._replayAsyncShadowIds.delete(id);
        }
      }
      if (kindCode === REPLAY_KIND_BIND_GROUP) {
        while (processor._replayBindGroupKeys.size >= processor._replayLogMaxBindGroups) {
          if (!processor._evictOldestReplayBindGroup()) {
            break;
          }
        }
      }
      if (payloadBytes <= processor._replayLogMaxBytes) {
        while (
          processor._replayBindGroupKeys.size > 0 &&
          (processor._replayLog.size >= processor._replayLogMaxEntries ||
            processor._replayLogBytes + payloadBytes > processor._replayLogMaxBytes)
        ) {
          if (!processor._evictOldestReplayBindGroup()) {
            break;
          }
        }
      }
      if (
        processor._replayLog.size >= processor._replayLogMaxEntries ||
        processor._replayLogBytes + payloadBytes > processor._replayLogMaxBytes
      ) {
        processor._replayLogOverflowCount += 1;
        if (processor._replayLogOverflowCount >= processor._replayOverflowWarnNext) {
          processor._replayOverflowWarnNext =
            processor._replayOverflowWarnNext === 1 ? 64 : processor._replayOverflowWarnNext * 8;
          processor._logDiagnostic(
            'warn',
            `[wgpu_worker] replay log overflow dropped ${kind}:${id} (overflows=${processor._replayLogOverflowCount}, entries=${processor._replayLog.size}/${processor._replayLogMaxEntries}, bytes=${processor._replayLogBytes}/${processor._replayLogMaxBytes})`
          );
        }
        return;
      }
      const payload = new Uint8Array(
        view.buffer,
        (view.byteOffset || 0) + payloadOffset,
        payloadBytes
      ).slice();
      const entry = { kind, kindCode, key, id, opcode, phase, payload, touched: false };
      processor._replayLog.set(key, entry);
      addReplayIdIndex(processor, id, key);
      processor._replayLogBytes += payloadBytes;
      if (kindCode === REPLAY_KIND_BUFFER) {
        const rl = getReplayLogMod();
        if (rl) {
          rl.recordBufferReplayMeta(processor, id, view, payloadOffset, payloadBytes, entry);
        }
      } else if (kindCode === REPLAY_KIND_BIND_GROUP) {
        processor._replayBindGroupKeys.set(id, key);
        processor._replayBindGroupTailId = id;
        processor._replayBindGroupBytes = (processor._replayBindGroupBytes || 0) + payloadBytes;
        indexReplayBindGroupDeps(processor, id, opcode, view, payloadOffset, payloadBytes);
      }
      if (processor._replayAsyncActive && !processor._replayingResources) {
        processor._replayAsyncDeltaKeys.add(key);
        processor._replayAsyncDestroyedIds.delete(id);
      }
    }

    recordReplayPacketsFrom(processor, view, offset, endOffset = view.byteLength) {
      if (!processor._resourceReplayEnabled || processor._replayingResources) {
        return;
      }
      const limit = Math.min(view.byteLength, endOffset);
      let cursor = offset;
      while (cursor + 8 <= limit) {
        const opcode = readU16Local(view, cursor);
        const payloadBytes = readU32Local(view, cursor + 4);
        const payloadOffset = cursor + 8;
        if (payloadOffset + payloadBytes > limit) {
          break;
        }
        processor._recordReplayPacket(opcode, view, payloadOffset, payloadBytes);
        cursor = payloadOffset + payloadBytes;
      }
    }

    forgetReplayResource(processor, id) {
      const rl = getReplayLogMod();
      if (rl) {
        rl.forgetReplayEntriesById(processor, id);
      } else if (processor._replayLog) {
        for (let kindCode = 1; kindCode <= REPLAY_RESOURCE_KINDS.length; kindCode += 1) {
          const key = makeReplayDepKey(kindCode, id);
          const entry = processor._replayLog.get(key);
          if (entry) {
            processor._replayLog.delete(key);
            processor._replayLogBytes = Math.max(0, processor._replayLogBytes - entry.payload.byteLength);
          }
        }
        if (processor._bufferReplayMeta) processor._bufferReplayMeta.delete(id);
      }
      if (processor._replayBindGroupKeys.delete(id) && processor._replayBindGroupTailId === id) {
        processor._replayBindGroupTailId = undefined;
      }
      unlinkReplayBindGroupDeps(processor, id);
      this.pruneReplayBindGroupsForResource(processor, id, null);
      processor._dropShadowBuffer(id);
      if (processor._replayAsyncActive && !processor._replayingResources) {
        processor._replayAsyncDestroyedIds.add(id);
        processor._replayAsyncShadowIds.delete(id);
      }
    }

    dropShadowBuffer(processor, id) {
      if (processor.replayShadows && typeof processor.replayShadows.delete === 'function') {
        processor.replayShadows.delete(id);
      }
    }

    recordShadowBufferWrite(processor, view, payloadOffset, payloadBytes) {
      const rl = getReplayLogMod();
      if (rl) {
        rl.recordShadowBufferWrite(processor, view, payloadOffset, payloadBytes);
      }
    }

    shadowWriteLength(processor, shadow) {
      return processor.replayShadows && typeof processor.replayShadows.getWriteLength === 'function'
        ? processor.replayShadows.getWriteLength(shadow)
        : 0;
    }

    collectOrderedReplayEntries(processor) {
      bgStage.materialize(processor, this, 0);
      const phases = [];
      for (let p = 0; p < REPLAY_PHASE_COUNT; p += 1) {
        phases.push([]);
      }
      for (const entry of processor._replayLog.values()) {
        phases[entry.phase - 1].push(entry);
      }
      const ordered = [];
      for (let p = 0; p < phases.length; p += 1) {
        for (const entry of phases[p]) {
          ordered.push(entry);
        }
      }
      return ordered;
    }

    replayRecordedResources(processor) {
      const summary = { replayedResources: 0, failedResources: 0, replayedBufferWrites: 0 };
      if (
        processor._destroyed ||
        processor._replayingResources ||
        !processor.device ||
        (processor._replayLog.size === 0 && processor._replayBgPending.size === 0 && processor._shadowBuffers.size === 0)
      ) {
        return summary;
      }

      const ordered = processor._collectOrderedReplayEntries();
      const prevPendingHints = processor._pendingCommandStreamShaderProfiles;
      const prevPendingView = processor._pendingCommandStreamView;
      const prevPendingScanned = processor._pendingCommandStreamScanned;
      const prevPassCommands = processor._passCommands;
      processor._replayingResources = true;
      try {
        processor._pendingCommandStreamShaderProfiles = null;
        processor._pendingCommandStreamView = null;
        processor._pendingCommandStreamScanned = true;
        processor._passCommands = [];
        let shadowWritesDone = false;
        for (let i = 0; i < ordered.length; i += 1) {
          const entry = ordered[i];
          if (!shadowWritesDone && entry.phase > 1) {
            summary.replayedBufferWrites += processor._replayShadowBufferWrites();
            shadowWritesDone = true;
          }
          if (processor._replayOneEntry(entry)) {
            summary.replayedResources += 1;
          } else {
            summary.failedResources += 1;
          }
        }
        if (!shadowWritesDone) {
          summary.replayedBufferWrites += processor._replayShadowBufferWrites();
        }
      } finally {
        processor._passCommands = prevPassCommands;
        processor._pendingCommandStreamShaderProfiles = prevPendingHints;
        processor._pendingCommandStreamView = prevPendingView;
        processor._pendingCommandStreamScanned = prevPendingScanned;
        processor._replayingResources = false;
      }

      processor._replayedResourceCount += summary.replayedResources;
      processor._replayedBufferWriteCount += summary.replayedBufferWrites;
      processor._replayFailedCount += summary.failedResources;
      processor._lastResourceReplay = { ...summary, deviceGeneration: processor._deviceGeneration };
      processor._logDiagnostic(
        'info',
        `[wgpu_worker] replayed ${summary.replayedResources} GPU resources and ${summary.replayedBufferWrites} buffer writes after device recovery` +
          (summary.failedResources > 0 ? ` (${summary.failedResources} failed)` : '')
      );
      return summary;
    }

    collectOrderedReplayEntriesForKeys(processor, keys) {
      const phases = [];
      for (let p = 0; p < REPLAY_PHASE_COUNT; p += 1) {
        phases.push([]);
      }
      for (const key of keys) {
        const entry = processor._replayLog.get(key);
        if (entry) {
          phases[entry.phase - 1].push(entry);
        }
      }
      const ordered = [];
      for (let p = 0; p < phases.length; p += 1) {
        for (const entry of phases[p]) {
          ordered.push(entry);
        }
      }
      return ordered;
    }

    hasAnyLiveReplayEntryForId(processor, id) {
      if (processor._replayBgPending.size > 0 && processor._replayBgPending.has(id)) return true;
      const rl = getReplayLogMod();
      if (rl) return rl.hasAnyLiveReplayEntryForId(processor, id);
      if (processor._replayKeysById) {
        return processor._replayKeysById.has(id);
      }
      for (let kindCode = 1; kindCode <= REPLAY_RESOURCE_KINDS.length; kindCode += 1) {
        if (processor._replayLog.has(makeReplayDepKey(kindCode, id))) {
          return true;
        }
      }
      return false;
    }

    runSyncReplayChunk(processor, fn) {
      const prevPendingHints = processor._pendingCommandStreamShaderProfiles;
      const prevPendingView = processor._pendingCommandStreamView;
      const prevPendingScanned = processor._pendingCommandStreamScanned;
      const prevPassCommands = processor._passCommands;
      processor._replayingResources = true;
      try {
        processor._pendingCommandStreamShaderProfiles = null;
        processor._pendingCommandStreamView = null;
        processor._pendingCommandStreamScanned = true;
        processor._passCommands = [];
        fn();
      } finally {
        processor._passCommands = prevPassCommands;
        processor._pendingCommandStreamShaderProfiles = prevPendingHints;
        processor._pendingCommandStreamView = prevPendingView;
        processor._pendingCommandStreamScanned = prevPendingScanned;
        processor._replayingResources = false;
      }
    }

    async replayRecordedResourcesAsync(processor, opts = {}) {
      const summary = {
        replayedResources: 0,
        failedResources: 0,
        replayedBufferWrites: 0,
        aborted: false,
      };
      if (
        processor._destroyed ||
        processor._replayingResources ||
        (processor._replayAsyncActive && processor._replayAsyncStartGen === processor._deviceGeneration) ||
        !processor.device ||
        (processor._replayLog.size === 0 && processor._replayBgPending.size === 0 && processor._shadowBuffers.size === 0)
      ) {
        return summary;
      }

      const chunkSize = resolvePositiveIntOption(opts && opts.chunkSize, REPLAY_ASYNC_CHUNK_SIZE);
      const ordered = processor._collectOrderedReplayEntries();
      const startGen = processor._deviceGeneration;
      const myToken = (processor._replayAsyncToken || 0) + 1;
      processor._replayAsyncToken = myToken;
      processor._replayAsyncStartGen = startGen;
      const startMs = Date.now();
      const logMiB = (processor._replayLogBytes / (1024 * 1024)).toFixed(1);
      processor._logDiagnostic(
        'info',
        `[wgpu_worker] starting GPU resource replay (${ordered.length} entries, ${logMiB} MiB, ${processor._shadowBuffers.size} shadow buffers` +
          (processor._replayBindGroupEvictions > 0
            ? `, bindGroupEvictions=${processor._replayBindGroupEvictions}`
            : '') +
          (processor._replayLogOverflowCount > 0
            ? `, overflows=${processor._replayLogOverflowCount}`
            : '') +
          ')'
      );

      processor._replayAsyncActive = true;
      processor._replayAsyncDeltaKeys.clear();
      processor._replayAsyncDestroyedIds.clear();
      processor._replayAsyncShadowIds.clear();
      let shadowWritesDone = false;
      try {
        for (let chunkStart = 0; chunkStart < ordered.length; chunkStart += chunkSize) {
          if (processor._destroyed || !processor.device || processor._deviceGeneration !== startGen) {
            summary.aborted = true;
            break;
          }
          const chunkEnd = Math.min(ordered.length, chunkStart + chunkSize);
          processor._runSyncReplayChunk(() => {
            for (let i = chunkStart; i < chunkEnd; i += 1) {
              if (
                processor._destroyed ||
                !processor.device ||
                processor._deviceGeneration !== startGen
              ) {
                summary.aborted = true;
                break;
              }
              const entry = ordered[i];
              const entryKey = entry.key !== undefined ? entry.key : `${entry.kind}:${entry.id}`;
              if (processor._replayLog.get(entryKey) !== entry) {
                continue;
              }
              if (!shadowWritesDone && entry.phase > 1) {
                summary.replayedBufferWrites += processor._replayShadowBufferWrites();
                shadowWritesDone = true;
              }
              if (processor._replayOneEntry(entry)) {
                summary.replayedResources += 1;
              } else {
                summary.failedResources += 1;
              }
            }
          });
          if (summary.aborted) {
            break;
          }
          if (chunkEnd < ordered.length) {
            await new Promise((resolve) => setTimeout(resolve, 0));
          }
        }
        if (!shadowWritesDone && !summary.aborted) {
          processor._runSyncReplayChunk(() => {
            summary.replayedBufferWrites += processor._replayShadowBufferWrites();
          });
          shadowWritesDone = true;
        }

        // Catch up any resource creations, destroys, or shadow writes that arrived from the guest
        // while the async replay chunks above yielded. The final catch-up pass runs synchronously
        // with zero trailing `await` so no macrotask can slip between catch-up and `endDeviceRecovery`.
        const maxCatchUpPasses = 8;
        for (let pass = 0; pass < maxCatchUpPasses && !summary.aborted; pass += 1) {
          if (processor._destroyed || !processor.device || processor._deviceGeneration !== startGen) {
            summary.aborted = true;
            break;
          }
          if (
            processor._replayAsyncDestroyedIds.size === 0 &&
            processor._replayAsyncDeltaKeys.size === 0 &&
            processor._replayAsyncShadowIds.size === 0
          ) {
            break;
          }
          const destroyedIds = Array.from(processor._replayAsyncDestroyedIds);
          const deltaKeys = Array.from(processor._replayAsyncDeltaKeys);
          const shadowIds =
            processor._replayAsyncShadowIds.size > 0
              ? new Set(processor._replayAsyncShadowIds)
              : null;
          processor._replayAsyncDestroyedIds.clear();
          processor._replayAsyncDeltaKeys.clear();
          processor._replayAsyncShadowIds.clear();

          if (destroyedIds.length > 0) {
            processor._runSyncReplayChunk(() => {
              for (let i = 0; i < destroyedIds.length; i += 1) {
                const id = destroyedIds[i];
                if (!processor._hasAnyLiveReplayEntryForId(id)) {
                  processor._handleDestroyResource(id);
                }
              }
            });
          }

          const deltaOrdered = processor._collectOrderedReplayEntriesForKeys(deltaKeys);
          const allowYield = pass < maxCatchUpPasses - 1 && deltaOrdered.length > chunkSize;
          let deltaShadowDone = !shadowIds || shadowIds.size === 0;
          for (
            let start = 0;
            start < deltaOrdered.length;
            start += allowYield ? chunkSize : deltaOrdered.length
          ) {
            if (
              processor._destroyed ||
              !processor.device ||
              processor._deviceGeneration !== startGen
            ) {
              summary.aborted = true;
              break;
            }
            const end = allowYield
              ? Math.min(deltaOrdered.length, start + chunkSize)
              : deltaOrdered.length;
            processor._runSyncReplayChunk(() => {
              for (let i = start; i < end; i += 1) {
                if (
                  processor._destroyed ||
                  !processor.device ||
                  processor._deviceGeneration !== startGen
                ) {
                  summary.aborted = true;
                  break;
                }
                const entry = deltaOrdered[i];
                const entryKey = entry.key !== undefined ? entry.key : `${entry.kind}:${entry.id}`;
                if (processor._replayLog.get(entryKey) !== entry) {
                  continue;
                }
                if (!deltaShadowDone && entry.phase > 1) {
                  summary.replayedBufferWrites += processor._replayShadowBufferWrites(shadowIds);
                  deltaShadowDone = true;
                }
                if (processor._replayOneEntry(entry)) {
                  summary.replayedResources += 1;
                } else {
                  summary.failedResources += 1;
                }
              }
            });
            if (summary.aborted) {
              break;
            }
            if (allowYield && end < deltaOrdered.length) {
              await new Promise((resolve) => setTimeout(resolve, 0));
            }
          }
          if (!deltaShadowDone && !summary.aborted) {
            processor._runSyncReplayChunk(() => {
              summary.replayedBufferWrites += processor._replayShadowBufferWrites(shadowIds);
            });
          }
        }
      } finally {
        if (processor._replayAsyncToken === myToken) {
          processor._replayAsyncActive = false;
          processor._replayAsyncDeltaKeys.clear();
          processor._replayAsyncDestroyedIds.clear();
          processor._replayAsyncShadowIds.clear();
          processor._replayingResources = false;
        }
      }

      processor._replayedResourceCount += summary.replayedResources;
      processor._replayedBufferWriteCount += summary.replayedBufferWrites;
      processor._replayFailedCount += summary.failedResources;
      processor._lastResourceReplay = { ...summary, deviceGeneration: processor._deviceGeneration };
      const elapsedMs = Math.max(0, Date.now() - startMs);
      processor._logDiagnostic(
        'info',
        `[wgpu_worker] replayed ${summary.replayedResources} GPU resources and ${summary.replayedBufferWrites} buffer writes in ${elapsedMs}ms after device recovery` +
          (summary.failedResources > 0 ? ` (${summary.failedResources} failed)` : '') +
          (processor._replayBindGroupEvictions > 0
            ? ` (bindGroupEvictions=${processor._replayBindGroupEvictions})`
            : '') +
          (processor._replayLogOverflowCount > 0
            ? ` (overflows=${processor._replayLogOverflowCount})`
            : '') +
          (summary.aborted ? ' (aborted)' : '')
      );
      return summary;
    }

    replayOneEntry(processor, entry) {
      if (REPLAY_EXTENSION_OPCODES.has(entry.opcode) && !processor.extension) {
        return false;
      }
      const entryView = new DataView(
        entry.payload.buffer,
        entry.payload.byteOffset,
        entry.payload.byteLength
      );
      const errorsBefore = processor._validationErrorCount;
      try {
        processor._dispatchPacket(entry.opcode, entryView, 0, entry.payload.byteLength);
      } catch (_) {
        return false;
      }
      return processor._validationErrorCount === errorsBefore;
    }

    replayShadowBufferWrites(processor, onlyIds = null) {
      const queue = processor.device && processor.device.queue;
      if (!queue || typeof queue.writeBuffer !== 'function') {
        return 0;
      }
      let written = 0;
      if (onlyIds) {
        for (const id of onlyIds) {
          const shadow = processor.replayShadows
            ? processor.replayShadows.get(id)
            : processor._shadowBuffers.get(id);
          const buffer = processor.buffers.get(id);
          const writeLen = shadow ? processor._shadowWriteLength(shadow) : 0;
          const data = shadow instanceof Uint8Array ? shadow : shadow && shadow.data;
          if (!buffer || !data || writeLen <= 0) {
            continue;
          }
          try {
            queue.writeBuffer(buffer, 0, data, 0, writeLen);
            written += 1;
          } catch (_) {
            // A stale shadow never aborts the remaining replay.
          }
        }
        return written;
      }
      const entries = processor.replayShadows
        ? processor.replayShadows.entries()
        : processor._shadowBuffers.entries();
      for (const [id, shadow] of entries) {
        const buffer = processor.buffers.get(id);
        const writeLen = processor._shadowWriteLength(shadow);
        const data = shadow instanceof Uint8Array ? shadow : shadow && shadow.data;
        if (!buffer || !data || writeLen <= 0) {
          continue;
        }
        try {
          queue.writeBuffer(buffer, 0, data, 0, writeLen);
          written += 1;
        } catch (_) {
          // A stale shadow never aborts the remaining replay.
        }
      }
      return written;
    }

    getResourceReplayStats(processor) {
      bgStage.materialize(processor, this, 0);
      const shadowCount = processor.replayShadows
        ? processor.replayShadows.size
        : processor._shadowBuffers.size;
      return {
        enabled: processor._resourceReplayEnabled,
        recordedResourceCount: processor._replayLog.size,
        recordedResourceBytes: processor._replayLogBytes,
        replayBindGroupBytes: processor._replayBindGroupBytes || 0,
        replayLogMaxEntries: processor._replayLogMaxEntries,
        replayLogMaxBytes: processor._replayLogMaxBytes,
        replayLogMaxBindGroups: processor._replayLogMaxBindGroups,
        replayLogOverflowCount: processor._replayLogOverflowCount,
        replayBindGroupEvictions: processor._replayBindGroupEvictions,
        replayBindGroupPrunedCount: processor._replayBindGroupPrunedCount || 0,
        shadowBufferCount: shadowCount,
        shadowBufferBytes: processor._shadowBufferBytes,
        shadowBufferEvictions: processor._shadowBufferEvictions,
        replayedResourceCount: processor._replayedResourceCount,
        replayedBufferWriteCount: processor._replayedBufferWriteCount,
        replayFailedCount: processor._replayFailedCount,
      };
    }

    // -------------------------------------------------------------------------
    // Device teardown, owned subsystem rebuild, and rebind recovery (W100)
    // -------------------------------------------------------------------------

    resetDeviceResources(processor) {
      processor._destroySwapchainProbeBuffer();
      processor._swapchainProbeSupported = null;
      processor._swapchainProbeLastStartMs = -Infinity;
      processor._swapchainProbeConsecutiveErrors = 0;
      processor._swapchainProbeFallbackWarned = false;
      processor._pendingEncoder = null;
      processor._hasPendingUploadCommands = false;
      processor._hasPendingBatchedCopyOrClear = false;
      if (processor._bindGroupBudget && typeof processor._bindGroupBudget.reset === 'function') {
        processor._bindGroupBudget.reset();
      }
      if (
        processor._textureClearTracker &&
        typeof processor._textureClearTracker.reset === 'function'
      ) {
        processor._textureClearTracker.reset();
      }
      if (
        processor._textureTwins &&
        typeof processor._textureTwins.onDeviceLost === 'function'
      ) {
        try {
          processor._textureTwins.onDeviceLost();
        } catch (_) {
          // Ignore twin teardown errors during device reset.
        }
      }
      if (processor._textureReusePool && typeof processor._textureReusePool.onDeviceLost === 'function') { try { processor._textureReusePool.onDeviceLost(); } catch (_) {} }
      processor._clearPassCommands();
      processor._clearPresentPassBindings();
      processor._frameBegunForIndex = -1;
      processor._flushAllDeferredGpuDestroysImmediate();

      const safeDestroy = (resource) => {
        if (resource && typeof resource.destroy === 'function') {
          try {
            resource.destroy();
          } catch (_) {
            // Destroying objects of a lost device may throw; they are released either way.
          }
        }
      };

      if (processor.resourceRegistry && typeof processor.resourceRegistry.destroyAll === 'function') {
        try {
          processor.resourceRegistry.destroyAll();
        } catch (_) {
          // Ignore registry teardown failures on a lost device.
        }
      }
      for (const buffer of processor.buffers.values()) {
        safeDestroy(buffer);
      }
      for (const texture of processor.textures.values()) {
        safeDestroy(texture);
      }
      if (processor._presentSurface) {
        processor._presentSurface.resetForDeviceLoss(processor, safeDestroy);
      }
      if (processor._stagingHelper) {
        processor._stagingHelper.resetForDeviceLoss(safeDestroy);
      }
      if (
        processor._resourceOps &&
        typeof processor._resourceOps.resetForDeviceLoss === 'function'
      ) {
        processor._resourceOps.resetForDeviceLoss();
      }
      if (processor._transcodeScratchPool && typeof processor._transcodeScratchPool.reset === 'function') {
        processor._transcodeScratchPool.reset(safeDestroy);
      }
      processor._hasPendingGpuDetile = false;
      if (processor._gpuDetiler) {
        safeDestroy(processor._gpuDetiler);
        processor._gpuDetiler = null;
        processor._ownsGpuDetiler = false;
      }

      processor.buffers.clear();
      processor._bufferMeta.clear();
      processor.textures.clear();
      processor._textureMeta.clear();
      processor.textureViews.clear();
      processor._textureViewCache = new WeakMap();
      processor._clearBindGroupReuseCache();
      processor._liveBufferBytes = 0;
      processor._liveTextureBytes = 0;
      processor._directWriteScratch = null;
      processor.samplers.clear();
      processor.bindGroups.clear();
      processor._bindGroupKinds.clear();
      processor._bindGroupMeta.clear();
      processor._v2BindGroupLayouts.clear();
      processor._v2PipelineLayouts.clear();
      processor.shaderModules.clear();
      if (processor._shaderModuleLru) {
        processor._shaderModuleLru.clear();
      }
      processor._liveDeferredRangedShaderCount = 0;
      processor._cachedBuiltinShaderModules.clear();
      processor._shaderModuleGenerations.clear();
      processor._inFlightRangedShaders.clear();
      processor._clearRangedShaderCompileQueue();
      processor._pendingRangedPipelines.clear();
      if (processor._releasedPipelines) processor._releasedPipelines.clear(); // the replay recreates them
      if (processor._pipelineBudget) processor._pipelineBudget.reset();
      processor.pipelines.clear();
      processor._pipelineMeta.clear();
      processor._specializedFallbackPipelines.clear();
      processor._specializedFallbackBindGroups.clear();
      processor._specializedFallbackShaderModules.clear();
      processor._pendingCommandStreamShaderProfiles = null;
      processor._pendingCommandStreamView = null;
      processor._pendingCommandStreamStartOffset = 0;
      processor._pendingCommandStreamEndOffset = 0;
      processor._pendingCommandStreamScanned = true;
      processor._explicitFallbackDrawContext = null;
      processor.computePipelines.clear();
      if (processor._computePipelineMeta) {
        processor._computePipelineMeta.clear();
      }
      processor._pipelineBindGroupLayouts.clear();
      processor._computePipelineBindGroupLayouts.clear();
      processor._pipelineReflectionGroups.clear();
      processor._computePipelineReflectionGroups.clear();
      processor._defaultFallbackSamplers.clear();
      processor._shaderReflectionKeys.clear();
      processor._pendingTimerReadbacks.clear();
      processor._lastPassTimings = null;
      processor._deviceLostHookedDevice = null;
      processor._replayAsyncActive = false;
      if (processor._replayAsyncDeltaKeys) {
        processor._replayAsyncDeltaKeys.clear();
      }
      if (processor._replayAsyncDestroyedIds) {
        processor._replayAsyncDestroyedIds.clear();
      }
      if (processor._replayAsyncShadowIds) {
        processor._replayAsyncShadowIds.clear();
      }
      if (processor.passTimer && typeof processor.passTimer.onDeviceLost === 'function') {
        try {
          processor.passTimer.onDeviceLost();
        } catch (_) {
          // Ignore timer teardown failures on a lost device.
        }
      }
      if (
        processor._diagnosticsTracker &&
        processor._diagnosticsTracker._quarantine &&
        typeof processor._diagnosticsTracker._quarantine.resetRuntimeState === 'function'
      ) {
        try {
          processor._diagnosticsTracker._quarantine.resetRuntimeState();
        } catch (_) {
          // Ignore diagnostics teardown failures.
        }
      }

      // Packet ABI v2 extensions own device objects too; the worker handler reinstalls them.
      processor.extension = null;
      if (Object.prototype.hasOwnProperty.call(processor, '__playgta6RsActiveHandler')) {
        processor.__playgta6RsActiveHandler = null;
      }

      // Owned splash/Bink presenters are rebuilt lazily by `_ensureSplashBridge()`.
      if (processor.splashFrameBridge && processor._ownsSplashFrameBridge) {
        safeDestroy(processor.splashFrameBridge);
        processor.splashFrameBridge = null;
        processor._ownsSplashFrameBridge = false;
      }
      if (processor.binkPresenter && processor._ownsBinkPresenter) {
        safeDestroy(processor.binkPresenter);
        processor.binkPresenter = null;
        processor._ownsBinkPresenter = false;
      }
    }

    recreateOwnedSubsystems(processor, device) {
      const specs = [
        ['stagingPool', '_ownsStagingPool'],
        ['uniformRing', '_ownsUniformRing'],
        ['passTimer', '_ownsPassTimer'],
        ['rtPool', '_ownsRtPool'],
      ];
      for (let i = 0; i < specs.length; i += 1) {
        const [key, ownsKey] = specs[i];
        const factory = processor._ownedSubsystemFactories[key];
        if (!processor[ownsKey] || typeof factory !== 'function') {
          continue;
        }
        const prev = processor[key];
        if (prev && typeof prev.destroy === 'function') {
          try {
            prev.destroy();
          } catch (_) {
            // Ignore teardown failures of subsystems bound to the lost device.
          }
        }
        try {
          processor[key] = factory(device);
          if (
            key === 'rtPool' &&
            processor._perfProfile &&
            processor.rtPool &&
            typeof processor.rtPool.applyPerfProfile === 'function'
          ) {
            processor.rtPool.applyPerfProfile(processor._perfProfile);
          }
        } catch (err) {
          processor[key] = null;
          processor[ownsKey] = false;
          processor._logDiagnostic(
            'warn',
            `[wgpu_worker] ${key} unavailable after device recovery: ${sanitizeGpuErrorDetail(err)}`
          );
        }
      }
      processor._uniformRingFrameIndex = -1;
    }

    rebindDevice(processor, newDevice, newCtx, opts = {}) {
      if (processor._destroyed) {
        throw new Error('WgpuCommandProcessor has been destroyed');
      }
      if (!newDevice || typeof newDevice !== 'object') {
        throw new TypeError('rebindDevice requires a GPUDevice');
      }
      const options = opts && typeof opts === 'object' ? opts : {};
      processor._deviceGeneration += 1;
      processor._resetDeviceResources();
      // W167: update pipelineCache device so cached fallback samplers/layouts are invalidated cleanly.
      if (processor._textureTwins && typeof processor._textureTwins.setDevice === 'function') {
        try {
          processor._textureTwins.setDevice(newDevice);
        } catch (_) {
          // Ignore textureTwins device swap errors on custom mocks.
        }
      }
      if (processor.pipelineCache && typeof processor.pipelineCache.setDevice === 'function') {
        try {
          processor.pipelineCache.setDevice(newDevice);
        } catch (_) {
          // Ignore pipelineCache device swap errors on custom mocks.
        }
      }
      processor._syncPipelineCacheReflectionRegistry();
      processor._syncPipelineCacheWgslSourceProvider();
      // W103: drop in-flight compiles of the dead device; late results are discarded as stale.
      processor._resetAsyncPipelineCache(newDevice);
      if (newCtx && typeof newCtx === 'object') {
        processor.ctx = newCtx;
      }
      const swapchainRecovers = Boolean(
        processor._swapchain &&
          !processor._swapchain.isDestroyed &&
          typeof processor._swapchain.recover === 'function' &&
          options.recoverSwapchain !== false
      );
      const savedStreamFormat = processor._streamSwapchainFormat;
      const savedViewFormat = processor._swapchainViewFormat;
      const effectiveFormat = savedStreamFormat
        ? swapchainRecovers
          ? savedViewFormat
            ? processor.format
            : savedStreamFormat
          : processor.format
        : options.format;
      processor.bindDevice(newDevice, {
        format: effectiveFormat,
        recoverSwapchain: options.recoverSwapchain,
      });
      if (
        swapchainRecovers &&
        processor._swapchain &&
        typeof processor._swapchain.format === 'string' &&
        processor._swapchain.format.length > 0
      ) {
        processor.format = processor._swapchain.format;
      }
      if (swapchainRecovers && savedStreamFormat) {
        processor.setSwapchainFormat(savedStreamFormat);
      }
      if (!swapchainRecovers && processor.ctx && typeof processor.ctx.configure === 'function') {
        const cfg = {
          device: newDevice,
          format: processor.format,
          alphaMode:
            typeof options.alphaMode === 'string'
              ? this._normalizeSwapchainAlphaMode(options.alphaMode)
              : processor._alphaMode || 'opaque',
        };
        if (processor._swapchainViewFormat) {
          cfg.viewFormats = [processor._swapchainViewFormat];
        }
        this._configureCanvasContextWithCopySrc(processor.ctx, cfg);
      }
      processor._recreateOwnedSubsystems(newDevice);
      if (processor._stagingHelper && typeof processor._stagingHelper.setDevice === 'function') {
        processor._stagingHelper.setDevice(newDevice);
      }
      if (options.clearReplayShadows === true) {
        processor._clearShadowBuffers();
      }
      if (processor.memoryPressure && typeof processor.memoryPressure.reset === 'function') {
        try {
          processor.memoryPressure.reset();
        } catch (_) {
          // Ignore memory-pressure reset errors on custom injected controllers.
        }
      }
      processor._hookDeviceLost(newDevice);
      const nextSubgroupCaps = extractSubgroupCapabilities({
        adapter: options.adapter,
        device: newDevice,
        enabledFeatures: options.enabledFeatures,
        gpuAdapter: options.gpuAdapter || processor._gpuAdapter,
        hasSubgroups: options.hasSubgroups,
        subgroupMinSize: options.subgroupMinSize,
        subgroupMaxSize: options.subgroupMaxSize,
      });
      processor._hasSubgroups = nextSubgroupCaps.hasSubgroups;
      processor._subgroupMinSize = nextSubgroupCaps.subgroupMinSize;
      processor._subgroupMaxSize = nextSubgroupCaps.subgroupMaxSize;
      if (
        processor.wgslPackCache &&
        typeof processor.wgslPackCache.setSubgroupsSupport === 'function'
      ) {
        processor.wgslPackCache.setSubgroupsSupport(processor._hasSubgroups);
      }
      processor._deviceLost = false;
      return true;
    }
  }

  function createWgpuDeviceRecovery(options) {
    return new WgpuDeviceRecovery(options);
  }

  const api = {
    WgpuDeviceRecovery,
    createWgpuDeviceRecovery,
    DEFAULT_MAX_VALIDATION_ERROR_HISTORY,
    DEFAULT_MAX_VALIDATION_ERROR_POSTS,
    MAX_VALIDATION_ERROR_MESSAGE_LENGTH,
    MAX_GPU_ADAPTER_FIELD_LENGTH,
    MAX_VALIDATION_ERROR_DEDUP_ENTRIES,
    MAX_GPU_ERROR_DETAIL_CHARS,
    OPTIONAL_ADAPTER_FEATURES,
    OPTIONAL_ADAPTER_LIMIT_SPECS,
    SUBGROUPS_FEATURE_NAME,
    REPLAY_SHADOW_BUFFER_MAX_BYTES,
    REPLAY_SHADOW_TOTAL_MAX_BYTES,
    REPLAY_LOG_MAX_ENTRIES,
    REPLAY_LOG_MAX_BYTES,
    REPLAY_LOG_MAX_BIND_GROUPS,
    BALANCED_REPLAY_LOG_MAX_ENTRIES,
    BALANCED_REPLAY_LOG_MAX_BYTES,
    BALANCED_REPLAY_LOG_MAX_BIND_GROUPS,
    LOW_RAM_REPLAY_LOG_MAX_ENTRIES,
    LOW_RAM_REPLAY_LOG_MAX_BYTES,
    LOW_RAM_REPLAY_LOG_MAX_BIND_GROUPS,
    resolveReplayLogLimitsForProfile,
    REPLAY_ASYNC_CHUNK_SIZE,
    REPLAY_PHASE_COUNT,
    REPLAY_CREATE_OPCODES,
    REPLAY_RESOURCE_KINDS,
    REPLAY_EXTENSION_OPCODES,
    MAX_DEVICE_RECOVERY_ATTEMPTS,
    DEFAULT_DEVICE_RECOVERY_MIN_INTERVAL_MS,
    DEVICE_RECOVERY_RETRY_BASE_MS,
    DEVICE_LOST_ERROR_PATTERN,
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
    sanitizeSubgroupSize,
    readSafeProp,
    extractSubgroupCapabilities,
    requestNegotiatedDevice,
    resolvePositiveIntOption,
    isDeviceLostError,
    sanitizeDeviceLostInfo,
    resolveDeviceLossTelemetry,
    recoverGpuDeviceWithAdapter,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuDeviceRecovery = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
