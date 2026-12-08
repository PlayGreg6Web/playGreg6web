'use strict';

// Render/compute pass command pooling & encoding, zero-alloc pass state-diff tracking,
// indirect draw/dispatch, ABI v2 extension packet dispatch, present flush & intermediate-present
// coalescing, command-stream/ring draining, frame subsystem begin/end, and GPU stall profiling
// extracted from web/workers/wgpu_worker.js (Wave-13 Track 3 / Issue #2336).
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuPassDispatch) and Node.js CommonJS (module.exports).

(function (root) {
  const OPCODES = Object.freeze({
    NOP: 0,
    BEGIN_FRAME: 1,
    CLEAR_COLOR: 2,
    CREATE_BUFFER: 3,
    WRITE_BUFFER: 4,
    CREATE_SHADER_MODULE: 5,
    DRAW: 6,
    PRESENT: 7,
    CREATE_RENDER_PIPELINE: 8,
    SET_PIPELINE: 9,
    SET_VERTEX_BUFFER: 10,
    DESTROY_RESOURCE: 11,
    CREATE_TEXTURE: 12,
    WRITE_TEXTURE: 13,
    CREATE_SAMPLER: 14,
    CREATE_BIND_GROUP: 15,
    SET_BIND_GROUP: 16,
    SET_INDEX_BUFFER: 17,
    DRAW_INDEXED: 18,
    CREATE_COMPUTE_PIPELINE: 19,
    SET_COMPUTE_PIPELINE: 20,
    DISPATCH_COMPUTE: 21,
    CREATE_BIND_GROUP_LAYOUT: 22,
    CREATE_PIPELINE_LAYOUT: 23,
    CREATE_RENDER_PIPELINE2: 24,
    CREATE_COMPUTE_PIPELINE2: 25,
    BEGIN_RENDER_PASS: 26,
    END_RENDER_PASS: 27,
    SET_VIEWPORT: 28,
    SET_SCISSOR_RECT: 29,
    SET_BLEND_CONSTANT: 30,
    SET_STENCIL_REFERENCE: 31,
    CREATE_BIND_GROUP2: 32,
    SET_BIND_GROUP2: 33,
    CREATE_SAMPLER2: 34,
    CREATE_TEXTURE2: 35,
    DRAW_INDIRECT: 36,
    DRAW_INDEXED_INDIRECT: 37,
    DISPATCH_INDIRECT: 38,
    READBACK_BUFFER: 39,
    READBACK_TEXTURE: 40,
  });

  const OPCODE_COPY_TEXTURE = 62;
  const COPY_TEXTURE_PAYLOAD_BYTES = 56;
  const OPCODE_CLEAR_TEXTURE = 63;
  const CLEAR_TEXTURE_PAYLOAD_BYTES = 8;
  // kGpuOpcodeSubmitSplit (runtime/abi/playgta6_abi.h): submit the queued work before what follows.
  const OPCODE_SUBMIT_SPLIT = 58;
  // kGpuOpcodeCopyBuffer: copyBufferToBuffer in stream order (wgpu_pass_buffer_copy_ops.js).
  const OPCODE_COPY_BUFFER = 57;

  const BIND_RESOURCE_TYPE = Object.freeze({
    BUFFER: 0,
    TEXTURE_VIEW: 1,
    SAMPLER: 2,
  });

  // #2419: texture destroys issued while a frame is recorded wait for its submit (wgpu_submit_lifetime.js).
  let submitLifetimeMod = root && root.PlayGta6WgpuSubmitLifetime;
  if (!submitLifetimeMod && typeof importScripts === 'function') {
    try {
      importScripts('./wgpu_submit_lifetime.js');
      submitLifetimeMod = root.PlayGta6WgpuSubmitLifetime;
    } catch (_) {
      // Optional sibling module unavailable in isolated worker mock.
    }
  }
  if (!submitLifetimeMod && typeof require === 'function') {
    try {
      submitLifetimeMod = require('./wgpu_submit_lifetime.js');
    } catch (_) {
      // Optional sibling module unavailable in Node context.
    }
  }
  const ensureSubmitLifetimeGuard = (submitLifetimeMod && submitLifetimeMod.ensureSubmitLifetimeGuard) || null;
  const flushSubmitLifetimeGuard = (submitLifetimeMod && submitLifetimeMod.flushSubmitLifetimeGuard) || null;

  const SWAPCHAIN_TEXTURE_ID = 0xffffffff;
  const GPU_TEXTURE_USAGE_STORAGE_BINDING = 0x08;

  function readbackFlushNeedsSwapchain(processor, cmds) {
    if (!Array.isArray(cmds) || cmds.length === 0) return false;
    let inOffscreenRenderPass = false;
    let inComputePass = false;
    for (let i = 0, len = cmds.length; i < len; i += 1) {
      const cmd = cmds[i];
      if (!cmd) continue;
      const type = cmd.type;
      if (
        type === 'readback' ||
        type === 'copyBuffer' ||
        type === 'copyBufferToTexture' ||
        type === 'resolveQuerySet' ||
        type === 'queryResolve'
      ) {
        inOffscreenRenderPass = false;
        inComputePass = false;
        continue;
      }
      if (type === 'copyTexture') {
        inOffscreenRenderPass = false;
        inComputePass = false;
        const cp = cmd.copyParams;
        if (cp && (cp.srcId === SWAPCHAIN_TEXTURE_ID || cp.dstId === SWAPCHAIN_TEXTURE_ID)) {
          return true;
        }
        continue;
      }
      if (type === 'clearTexture') {
        inOffscreenRenderPass = false;
        inComputePass = false;
        if (cmd.textureId === SWAPCHAIN_TEXTURE_ID) return true;
        continue;
      }
      if (type === 'visualProbePendingSkip') {
        continue;
      }
      if (type === 'setComputePipeline' || type === 'dispatchCompute' || type === 'dispatchIndirect') {
        inOffscreenRenderPass = false;
        inComputePass = true;
        continue;
      }
      if (
        type === 'setPipeline' ||
        type === 'setVertexBuffer' ||
        type === 'setIndexBuffer' ||
        type === 'setViewport' ||
        type === 'setScissorRect' ||
        type === 'setBlendConstant' ||
        type === 'setStencilReference' ||
        type === 'draw' ||
        type === 'drawIndexed' ||
        type === 'drawIndirect' ||
        type === 'drawIndexedIndirect'
      ) {
        if (!inOffscreenRenderPass) return true;
        inComputePass = false;
        continue;
      }
      if (type === 'setBindGroup') {
        if (inOffscreenRenderPass || inComputePass) continue;
        if (processor._bindGroupKinds && processor._bindGroupKinds.get(cmd.bindGroupId) === 'compute') {
          inComputePass = true;
          continue;
        }
        return true;
      }
      if (type === 'renderState') {
        const passOp = (cmd._wgpuMeta && cmd._wgpuMeta.kind) || cmd._rsPassOp || null;
        if (passOp === 'beginRenderPass') {
          inComputePass = false;
          if (cmd._targetIsSwapchain === true) return true;
          const decoded = cmd._decoded;
          if (!decoded || !Array.isArray(decoded.colors)) return true;
          for (let ci = 0; ci < decoded.colors.length; ci += 1) {
            const c = decoded.colors[ci];
            if (c && c.textureId === SWAPCHAIN_TEXTURE_ID) return true;
          }
          if (decoded.depthStencil && decoded.depthStencil.textureId === SWAPCHAIN_TEXTURE_ID) {
            return true;
          }
          inOffscreenRenderPass = true;
          continue;
        }
        if (passOp === 'endRenderPass') {
          inOffscreenRenderPass = false;
          continue;
        }
        continue;
      }
      if (typeof cmd.run === 'function') {
        const metaKind = cmd._wgpuMeta && cmd._wgpuMeta.kind;
        if (
          metaKind === 'CopyTexture' ||
          metaKind === 'CopyTextureTranscode' ||
          metaKind === 'OrderedWriteTexture' ||
          metaKind === 'ClearTexture' ||
          metaKind === 'ResolveQuerySet' ||
          metaKind === 'CopyBuffer'
        ) {
          inOffscreenRenderPass = false;
          inComputePass = false;
          continue;
        }
        return true;
      }
    }
    return false;
  }

  const INDEX_FORMAT = Object.freeze({
    UINT16: 0,
    UINT32: 1,
  });

  const INDEX_FORMAT_NAMES = Object.freeze(['uint16', 'uint32']);

  const BUFFER_USAGE_COPY_SRC = 0x0004;
  const BUFFER_USAGE_COPY_DST = 0x0008;
  const BUFFER_USAGE_INDEX = 0x0010;
  const BUFFER_USAGE_VERTEX = 0x0020;
  const BUFFER_USAGE_INDIRECT = 0x0100;
  const INDIRECT_DRAW_BYTES = 16;
  const INDIRECT_DRAW_INDEXED_BYTES = 20;
  const INDIRECT_DISPATCH_BYTES = 12;
  const DEFAULT_MAX_BIND_GROUPS = 4;
  const DEFAULT_MAX_VERTEX_BUFFERS = 8;
  const MAX_RENDER_PASS_ATTACHMENTS = 9;
  // Windows WDDM TDR safety (#2419, #663, Chrome Iter 34): split giant 3D frames (~3,250 tiny
  // passes / ~9,288 compute dispatches) into bounded sequential queue.submit() chunks at clean
  // pass boundaries so a single ExecuteCommandLists never crosses the 2-second WDDM TDR limit.
  const DEFAULT_SUBMIT_CHUNK_MAX_PASSES = 32;
  const DEFAULT_SUBMIT_CHUNK_MAX_DISPATCHES = 64;
  const DEFAULT_SUBMIT_CHUNK_MAX_DRAWS = 128;
  const DEFAULT_MAX_DISPATCHES_PER_COMPUTE_PASS = 64;
  const DEFAULT_PENDING_UPLOAD_SPLIT_OPS = 32;
  const SKIP_TELEMETRY_SANITIZE_OPTS = Object.freeze({ skipTelemetry: true });

  const COMBINED_DEPTH_STENCIL_FORMATS = new Set([
    'depth24plus-stencil8',
    'depth32float-stencil8',
  ]);

  const DEFAULT_CLEAR_COLOR = Object.freeze({ r: 0.05, g: 0.07, b: 0.11, a: 1.0 });
  const OVER_LIMIT_BG_META = Object.freeze({ overLimits: true });
  const FORCED_ASPECT_DEPTH_ONLY = Object.freeze({ aspect: 'depth-only' });
  const FORCED_ASPECT_STENCIL_ONLY = Object.freeze({ aspect: 'stencil-only' });
  const MAX_SCISSOR_UINT32 = 0xffffffff;
  const MAX_BATCH_SLICE_POOL_SIZE = 64;

  function writeIndirectCheckResult(out, valid, reason, requiredBytes, usage, bufferSize) {
    if (out) {
      out.valid = valid;
      out.reason = reason;
      out.requiredBytes = requiredBytes;
      out.usage = usage;
      out.bufferSize = bufferSize;
      return out;
    }
    return { valid, reason, requiredBytes, usage, bufferSize };
  }

  /**
   * Pure, zero-alloc validator for WebGPU indirect draw/dispatch commands:
   * - live buffer (`buffer && buffer.destroyed !== true`)
   * - `GPUBufferUsage.INDIRECT` (0x0100) when usage metadata is known
   * - 4-byte aligned, finite, non-negative integer offset
   * - bounds `offset + stride <= bufferSize` (16B draw, 20B drawIndexed, 12B dispatch)
   */
  function validateIndirectBufferCommand(kind, buffer, offset, bufMeta = null, out = null) {
    const requiredBytes =
      kind === 'drawIndexedIndirect'
        ? INDIRECT_DRAW_INDEXED_BYTES
        : kind === 'dispatchIndirect'
          ? INDIRECT_DISPATCH_BYTES
          : INDIRECT_DRAW_BYTES;
    if (!buffer || buffer.destroyed === true) {
      return writeIndirectCheckResult(out, false, 'missing-or-destroyed', requiredBytes, null, null);
    }
    let usage = null;
    if (typeof buffer.usage === 'number') {
      usage = buffer.usage;
    } else if (bufMeta && typeof bufMeta.usage === 'number') {
      usage = bufMeta.usage;
    } else if (buffer.desc && typeof buffer.desc.usage === 'number') {
      usage = buffer.desc.usage;
    }
    if (usage !== null && (usage !== 0 || bufMeta !== null) && (usage & BUFFER_USAGE_INDIRECT) === 0) {
      return writeIndirectCheckResult(out, false, 'missing-indirect-usage', requiredBytes, usage, null);
    }
    if (
      typeof offset !== 'number' ||
      !Number.isFinite(offset) ||
      !Number.isInteger(offset) ||
      offset < 0 ||
      offset % 4 !== 0
    ) {
      return writeIndirectCheckResult(out, false, 'unaligned-or-invalid-offset', requiredBytes, usage, null);
    }
    let bufferSize = null;
    if (typeof buffer.size === 'number' && Number.isFinite(buffer.size) && buffer.size >= 0) {
      bufferSize = buffer.size;
    } else if (
      bufMeta &&
      typeof bufMeta.byteSize === 'number' &&
      Number.isFinite(bufMeta.byteSize) &&
      bufMeta.byteSize >= 0
    ) {
      bufferSize = bufMeta.byteSize;
    } else if (
      buffer.desc &&
      typeof buffer.desc.size === 'number' &&
      Number.isFinite(buffer.desc.size) &&
      buffer.desc.size >= 0
    ) {
      bufferSize = buffer.desc.size;
    }
    if (bufferSize !== null && offset + requiredBytes > bufferSize) {
      return writeIndirectCheckResult(out, false, 'offset-out-of-bounds', requiredBytes, usage, bufferSize);
    }
    return writeIndirectCheckResult(out, true, null, requiredBytes, usage, bufferSize);
  }

  function resolveMaxBindGroups(deviceOrLimits) {
    if (!deviceOrLimits || typeof deviceOrLimits !== 'object') {
      return null;
    }
    const limits =
      deviceOrLimits.limits && typeof deviceOrLimits.limits === 'object'
        ? deviceOrLimits.limits
        : deviceOrLimits;
    if (
      typeof limits.maxBindGroups === 'number' &&
      Number.isFinite(limits.maxBindGroups) &&
      limits.maxBindGroups > 0
    ) {
      return Math.floor(limits.maxBindGroups);
    }
    return null;
  }

  function resolveMaxVertexBuffers(deviceOrLimits) {
    if (perfHelpersMod && typeof perfHelpersMod.resolveCachedMaxVertexBuffers === 'function') {
      return perfHelpersMod.resolveCachedMaxVertexBuffers(deviceOrLimits, DEFAULT_MAX_VERTEX_BUFFERS);
    }
    if (!deviceOrLimits || typeof deviceOrLimits !== 'object') {
      return null;
    }
    const limits =
      deviceOrLimits.limits && typeof deviceOrLimits.limits === 'object'
        ? deviceOrLimits.limits
        : null;
    if (
      limits &&
      typeof limits.maxVertexBuffers === 'number' &&
      Number.isFinite(limits.maxVertexBuffers) &&
      limits.maxVertexBuffers > 0
    ) {
      return Math.floor(limits.maxVertexBuffers);
    }
    if (limits || (typeof GPUDevice !== 'undefined' && deviceOrLimits instanceof GPUDevice)) {
      return DEFAULT_MAX_VERTEX_BUFFERS;
    }
    return null;
  }

  function writeBindGroupCheckResult(out, valid, reason, maxBindGroups, badOffsetIndex) {
    if (out) {
      out.valid = valid;
      out.reason = reason;
      out.maxBindGroups = maxBindGroups;
      out.badOffsetIndex = badOffsetIndex;
      return out;
    }
    return { valid, reason, maxBindGroups, badOffsetIndex };
  }

  /**
   * Pure, zero-alloc validator for bind-group slot index against `device.limits.maxBindGroups`
   * (supporting groups 0..3 when `maxBindGroups >= 4`, including group-3 `{rt_arena, ro_pack,
   * st_spill}` combinations) and dynamic offset integer validity.
   */
  function validateBindGroupSlotAndOffsets(slot, dynamicOffsets, deviceOrLimits = null, out = null) {
    const maxBindGroups = resolveMaxBindGroups(deviceOrLimits);
    if (typeof slot !== 'number' || !Number.isFinite(slot) || !Number.isInteger(slot) || slot < 0) {
      return writeBindGroupCheckResult(out, false, 'invalid-group-index', maxBindGroups, -1);
    }
    if (maxBindGroups !== null && slot >= maxBindGroups) {
      return writeBindGroupCheckResult(out, false, 'group-index-exceeds-limit', maxBindGroups, -1);
    }
    if (
      dynamicOffsets !== undefined &&
      dynamicOffsets !== null &&
      (Array.isArray(dynamicOffsets) || ArrayBuffer.isView(dynamicOffsets))
    ) {
      for (let i = 0, len = dynamicOffsets.length; i < len; i += 1) {
        const off = dynamicOffsets[i];
        if (
          typeof off !== 'number' ||
          !Number.isFinite(off) ||
          !Number.isInteger(off) ||
          off < 0 ||
          off > 0xffffffff
        ) {
          return writeBindGroupCheckResult(out, false, 'invalid-dynamic-offset', maxBindGroups, i);
        }
      }
    }
    return writeBindGroupCheckResult(out, true, null, maxBindGroups, -1);
  }

  function finiteNumberOr(value, fallback) {
    return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
  }

  function clampViewportValues(x, y, w, h, minDepth, maxDepth, targetSize, out) {
    const rawX = finiteNumberOr(x, 0);
    const rawY = finiteNumberOr(y, 0);
    const rawW = finiteNumberOr(w, 0);
    const rawH = finiteNumberOr(h, 0);

    let minD = Math.min(1, Math.max(0, finiteNumberOr(minDepth, 0)));
    let maxD = Math.min(1, Math.max(0, finiteNumberOr(maxDepth, 1)));
    if (minD > maxD) {
      const tmp = minD;
      minD = maxD;
      maxD = tmp;
    }
    minD = minD || 0;
    maxD = maxD || 0;

    const hasTarget = Boolean(
      targetSize &&
        typeof targetSize.width === 'number' &&
        typeof targetSize.height === 'number' &&
        Number.isFinite(targetSize.width) &&
        Number.isFinite(targetSize.height) &&
        targetSize.width >= 1 &&
        targetSize.height >= 1
    );
    if (!hasTarget) {
      out.x = Number.isFinite(Math.fround(rawX)) ? Math.max(0, rawX) || 0 : 0;
      out.y = Number.isFinite(Math.fround(rawY)) ? Math.max(0, rawY) || 0 : 0;
      out.width = Number.isFinite(Math.fround(rawW)) ? Math.max(0, rawW) || 0 : 0;
      out.height = Number.isFinite(Math.fround(rawH)) ? Math.max(0, rawH) || 0 : 0;
      out.minDepth = minD;
      out.maxDepth = maxD;
      return out;
    }

    const targetW = Math.floor(targetSize.width);
    const targetH = Math.floor(targetSize.height);
    const f32X = Math.fround(rawX);
    const f32Y = Math.fround(rawY);
    const f32W = Math.fround(rawW);
    const f32H = Math.fround(rawH);
    if (
      rawX >= 0 &&
      rawY >= 0 &&
      rawW >= 0 &&
      rawH >= 0 &&
      rawX + rawW <= targetW &&
      rawY + rawH <= targetH &&
      f32X + f32W <= targetW &&
      f32Y + f32H <= targetH &&
      Math.fround(f32X + f32W) <= targetW &&
      Math.fround(f32Y + f32H) <= targetH
    ) {
      out.x = rawX || 0;
      out.y = rawY || 0;
      out.width = rawW || 0;
      out.height = rawH || 0;
      out.minDepth = minD;
      out.maxDepth = maxD;
      return out;
    }

    let cx = Math.min(Math.max(0, rawX), targetW) || 0;
    if (Math.fround(cx) > targetW) {
      cx = targetW;
    }
    let cy = Math.min(Math.max(0, rawY), targetH) || 0;
    if (Math.fround(cy) > targetH) {
      cy = targetH;
    }
    let cw = Math.min(Math.max(0, rawW), targetW - cx) || 0;
    let ch = Math.min(Math.max(0, rawH), targetH - cy) || 0;
    if (
      cx + cw > targetW ||
      Math.fround(cx) + Math.fround(cw) > targetW ||
      Math.fround(Math.fround(cx) + Math.fround(cw)) > targetW
    ) {
      cw = Math.max(0, Math.floor(targetW - Math.fround(cx))) || 0;
    }
    if (
      cy + ch > targetH ||
      Math.fround(cy) + Math.fround(ch) > targetH ||
      Math.fround(Math.fround(cy) + Math.fround(ch)) > targetH
    ) {
      ch = Math.max(0, Math.floor(targetH - Math.fround(cy))) || 0;
    }
    out.x = cx;
    out.y = cy;
    out.width = cw;
    out.height = ch;
    out.minDepth = minD;
    out.maxDepth = maxD;
    return out;
  }

  function clampScissorValues(x, y, w, h, targetSize, out) {
    const rawX = Math.min(MAX_SCISSOR_UINT32, Math.max(0, Math.floor(finiteNumberOr(x, 0)))) || 0;
    const rawY = Math.min(MAX_SCISSOR_UINT32, Math.max(0, Math.floor(finiteNumberOr(y, 0)))) || 0;
    const rawW = Math.min(MAX_SCISSOR_UINT32, Math.max(0, Math.floor(finiteNumberOr(w, 0)))) || 0;
    const rawH = Math.min(MAX_SCISSOR_UINT32, Math.max(0, Math.floor(finiteNumberOr(h, 0)))) || 0;

    const hasTarget = Boolean(
      targetSize &&
        typeof targetSize.width === 'number' &&
        typeof targetSize.height === 'number' &&
        Number.isFinite(targetSize.width) &&
        Number.isFinite(targetSize.height) &&
        targetSize.width >= 1 &&
        targetSize.height >= 1
    );
    if (!hasTarget) {
      out.x = rawX;
      out.y = rawY;
      out.width = rawW;
      out.height = rawH;
      return out;
    }
    const targetW = Math.floor(targetSize.width);
    const targetH = Math.floor(targetSize.height);
    if (rawX + rawW <= targetW && rawY + rawH <= targetH) {
      out.x = rawX;
      out.y = rawY;
      out.width = rawW;
      out.height = rawH;
      return out;
    }
    const cx = Math.min(rawX, targetW) || 0;
    const cy = Math.min(rawY, targetH) || 0;
    out.x = cx;
    out.y = cy;
    out.width = Math.min(rawW, targetW - cx) || 0;
    out.height = Math.min(rawH, targetH - cy) || 0;
    return out;
  }

  const MAX_PASS_COMMAND_POOL_SIZE = 16384;
  const MAX_ZERO_ALLOC_RING_DRAIN_BATCHES = 256;
  const DEFAULT_GPU_STALL_WARN_MS = 1000;
  const DEFAULT_GPU_STALL_WARN_MIN_INTERVAL_MS = 1000;

  // Static opcode lookup table for device-loss replay filtering:
  // 1 = always record (create/destroy), 2 = record only when shadow buffer replay is enabled.
  const REPLAY_OPCODE_MASK = new Uint8Array(64);
  REPLAY_OPCODE_MASK[OPCODES.CREATE_BUFFER] = 1;
  REPLAY_OPCODE_MASK[OPCODES.WRITE_BUFFER] = 2;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_SHADER_MODULE] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_RENDER_PIPELINE] = 1;
  REPLAY_OPCODE_MASK[OPCODES.DESTROY_RESOURCE] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_TEXTURE] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_SAMPLER] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_BIND_GROUP] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_COMPUTE_PIPELINE] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_BIND_GROUP_LAYOUT] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_PIPELINE_LAYOUT] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_RENDER_PIPELINE2] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_COMPUTE_PIPELINE2] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_BIND_GROUP2] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_SAMPLER2] = 1;
  REPLAY_OPCODE_MASK[OPCODES.CREATE_TEXTURE2] = 1;

  const WGPU_META_BEGIN_RENDER_PASS = Object.freeze({ kind: 'beginRenderPass' });
  const WGPU_META_END_RENDER_PASS = Object.freeze({ kind: 'endRenderPass' });
  const SENTINEL_BOUND_BIND_GROUP = Object.freeze({ bound: true });

  function isLiveBindGroup(bg) {
    return Boolean(bg && bg !== SENTINEL_BOUND_BIND_GROUP && bg.destroyed !== true);
  }
  const DRAIN_DEFERRED_OPTS_IMMEDIATE = Object.freeze({ immediate: true });
  const DRAIN_DEFERRED_OPTS_DEFERRED = Object.freeze({ immediate: false });
  const DRAIN_RING_REUSE_OPTS = Object.freeze({ reuseResult: true });
  const DRAIN_RING_REUSE_COALESCE_OPTS = Object.freeze({ reuseResult: true, coalescePresents: true });
  const DRAIN_RING_REUSE_NO_COALESCE_OPTS = Object.freeze({ reuseResult: true, coalescePresents: false });

  const DEFAULT_FALLBACK_PROFILE = Object.freeze({
    DEFAULT: 'default',
    FULLSCREEN_TRIANGLE_CBV: 'fullscreen_triangle_cbv',
    TEXTURED_QUAD_24B: 'textured_quad_24b',
    SPLASH_RECT_24B: 'splash_rect_24b',
  });

  const OPCODE_NAMES = Object.freeze({
    [OPCODES.NOP]: 'Nop',
    [OPCODES.BEGIN_FRAME]: 'BeginFrame',
    [OPCODES.CLEAR_COLOR]: 'ClearColor',
    [OPCODES.CREATE_BUFFER]: 'CreateBuffer',
    [OPCODES.WRITE_BUFFER]: 'WriteBuffer',
    [OPCODES.CREATE_SHADER_MODULE]: 'CreateShaderModule',
    [OPCODES.DRAW]: 'Draw',
    [OPCODES.PRESENT]: 'Present',
    [OPCODES.CREATE_RENDER_PIPELINE]: 'CreateRenderPipeline',
    [OPCODES.SET_PIPELINE]: 'SetPipeline',
    [OPCODES.SET_VERTEX_BUFFER]: 'SetVertexBuffer',
    [OPCODES.DESTROY_RESOURCE]: 'DestroyResource',
    [OPCODES.CREATE_TEXTURE]: 'CreateTexture',
    [OPCODES.WRITE_TEXTURE]: 'WriteTexture',
    [OPCODES.CREATE_SAMPLER]: 'CreateSampler',
    [OPCODES.CREATE_BIND_GROUP]: 'CreateBindGroup',
    [OPCODES.SET_BIND_GROUP]: 'SetBindGroup',
    [OPCODES.SET_INDEX_BUFFER]: 'SetIndexBuffer',
    [OPCODES.DRAW_INDEXED]: 'DrawIndexed',
    [OPCODES.CREATE_COMPUTE_PIPELINE]: 'CreateComputePipeline',
    [OPCODES.SET_COMPUTE_PIPELINE]: 'SetComputePipeline',
    [OPCODES.DISPATCH_COMPUTE]: 'DispatchCompute',
    [OPCODES.CREATE_BIND_GROUP_LAYOUT]: 'CreateBindGroupLayout',
    [OPCODES.CREATE_PIPELINE_LAYOUT]: 'CreatePipelineLayout',
    [OPCODES.CREATE_RENDER_PIPELINE2]: 'CreateRenderPipeline2',
    [OPCODES.CREATE_COMPUTE_PIPELINE2]: 'CreateComputePipeline2',
    [OPCODES.BEGIN_RENDER_PASS]: 'BeginRenderPass',
    [OPCODES.END_RENDER_PASS]: 'EndRenderPass',
    [OPCODES.SET_VIEWPORT]: 'SetViewport',
    [OPCODES.SET_SCISSOR_RECT]: 'SetScissorRect',
    [OPCODES.SET_BLEND_CONSTANT]: 'SetBlendConstant',
    [OPCODES.SET_STENCIL_REFERENCE]: 'SetStencilReference',
    [OPCODES.CREATE_BIND_GROUP2]: 'CreateBindGroup2',
    [OPCODES.SET_BIND_GROUP2]: 'SetBindGroup2',
    [OPCODES.CREATE_SAMPLER2]: 'CreateSampler2',
    [OPCODES.CREATE_TEXTURE2]: 'CreateTexture2',
    [OPCODES.DRAW_INDIRECT]: 'DrawIndirect',
    [OPCODES.DRAW_INDEXED_INDIRECT]: 'DrawIndexedIndirect',
    [OPCODES.DISPATCH_INDIRECT]: 'DispatchIndirect',
    [OPCODES.READBACK_BUFFER]: 'ReadbackBuffer',
    [OPCODES.READBACK_TEXTURE]: 'ReadbackTexture',
    [OPCODE_COPY_TEXTURE]: 'CopyTexture',
    [OPCODE_CLEAR_TEXTURE]: 'ClearTexture',
    [OPCODE_COPY_BUFFER]: 'CopyBuffer',
  });

  function opcodeLabel(opcode) {
    return OPCODE_NAMES[opcode] || `Opcode(${opcode})`;
  }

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

  function readUint64AsNumber(view, offset) {
    const lo = view.getUint32(offset, true);
    const hi = view.getUint32(offset + 4, true);
    return hi === 0 ? lo : hi * 4294967296 + lo;
  }

  function createPassCommandSlot() {
    return {
      type: '',
      pipelineId: 0,
      pipeline: null,
      slot: 0,
      bufferId: 0,
      offset: 0,
      size: undefined,
      indexFormat: 'uint16',
      groupIndex: 0,
      bindGroupId: 0,
      bindGroup: null,
      dynamicOffsets: null,
      vertexCount: 0,
      instanceCount: 0,
      firstVertex: 0,
      firstInstance: 0,
      indexCount: 0,
      firstIndex: 0,
      baseVertex: 0,
      workgroupX: 0,
      workgroupY: 0,
      workgroupZ: 0,
      x: 0,
      y: 0,
      width: 0,
      height: 0,
      minDepth: 0,
      maxDepth: 1,
      r: 0,
      g: 0,
      b: 0,
      a: 0,
      reference: 0,
      srcBufferId: 0,
      srcOffset: 0,
      _wgpuMeta: null,
    };
  }

  function createInitialActivePassState() {
    return {
      pipeline: null,
      bindGroups: [null, null, null, null],
      bindGroupDynamicOffsets: [
        { count: 0, values: [] },
        { count: 0, values: [] },
        { count: 0, values: [] },
        { count: 0, values: [] },
      ],
      extraBindGroups: new Map(),
      vertexBuffers: Array.from({ length: 8 }, () => ({
        valid: false,
        buffer: null,
        offset: 0,
        size: undefined,
      })),
      extraVertexBuffers: new Map(),
      indexBuffer: { valid: false, buffer: null, format: '', offset: 0, size: undefined },
      viewport: { valid: false, x: 0, y: 0, w: 0, h: 0, minDepth: 0, maxDepth: 1 },
      scissor: { valid: false, x: 0, y: 0, w: 0, h: 0 },
      hasStencilRef: false,
      stencilRef: 0,
      blendConstant: { valid: false, r: 0, g: 0, b: 0, a: 0 },
    };
  }

  function createInitialRedundantStateBreakdown() {
    return {
      pipeline: 0,
      bindGroup: 0,
      vertexBuffer: 0,
      indexBuffer: 0,
      viewport: 0,
      scissor: 0,
      stencilRef: 0,
      blendConstant: 0,
    };
  }

  function createRenderPassReloadScratch() {
    const colorSlots = Array.from({ length: 8 }, () => ({
      view: null,
      resolveTarget: undefined,
      loadOp: 'load',
      storeOp: 'store',
      depthSlice: undefined,
      textureId: undefined,
    }));
    const depthSlot = {
      view: null,
      depthReadOnly: undefined,
      depthLoadOp: undefined,
      depthStoreOp: undefined,
      stencilReadOnly: undefined,
      stencilLoadOp: undefined,
      stencilStoreOp: undefined,
      textureId: undefined,
    };
    const colorAttachments = [];
    const desc = {
      colorAttachments,
      depthStencilAttachment: undefined,
      occlusionQuerySet: undefined,
      maxDrawCount: undefined,
      label: undefined,
    };
    return { colorSlots, depthSlot, colorAttachments, desc };
  }

  function createRenderPassAttachmentSlot() {
    return {
      texture: null,
      textureId: 0,
      format: null,
      width: 0,
      height: 0,
      depthOrArrayLayers: 1,
      sampleCount: 1,
      baseMipLevel: 0,
      mipLevelCount: 1,
      baseArrayLayer: 0,
      arrayLayerCount: 1,
      isColor: false,
      writableDepth: false,
      writableStencil: false,
    };
  }

  function createRenderPassAttachmentPool() {
    return Array.from({ length: MAX_RENDER_PASS_ATTACHMENTS }, createRenderPassAttachmentSlot);
  }

  function createInitialPresentState() {
    return {
      encoder: null,
      lastFinishedEncoder: null,
      activeSwapchain: null,
      swapchainTexture: null,
      swapchainView: null,
      activePass: null,
      activePassKind: null,
      renderPassOpened: false,
      renderPassIdx: 0,
      computePassIdx: 0,
      timerSupported: false,
      activePipelineId: null,
      activePipeline: null,
      activeComputePipelineId: null,
      activeComputePipeline: null,
      computePassHasPipeline: false,
      specializedActiveKey: null,
      cachedFrameSummary: null,
      overLimitGroupsMask: 0,
      activePassFormats: null,
      activePassFormatsScratch: {
        colorFormats: [],
        depthFormat: null,
        sampleCount: 1,
        depthReadOnly: false,
        stencilReadOnly: false,
      },
      activeRenderPassDesc: null,
      activeRenderPassIsSwapchain: false,
      activeRenderPassReloadScratch: createRenderPassReloadScratch(),
      activeRenderPassAttachments: [],
      activeRenderPassAttachmentPool: createRenderPassAttachmentPool(),
      passHasAppliedAliasRemap: false,
      renderPassReadTex: new Set(),
      renderPassWriteTex: new Set(),
      renderPassReadBuf: new Set(),
      renderPassWriteBuf: new Set(),
      activePipelinePassPending: false,
      activePipelinePassIncompatible: false,
      activePipelinePassFormatsChecked: null,
      pendingPostPassMerges: null,
      pendingAliasRemappedBindGroups: null,
      pendingAliasRemappedDynamicOffsets: null,
      aliasResolvedGen: -1,
      bindGroupStateGen: 0,
      activeGroupDescs: [null, null, null, null],
      activeAliasGroupDescs: [null, null, null, null],
      activeGroupIds: [0, 0, 0, 0],
      activeGroupBindGroups: [null, null, null, null],
      activeGroupDynamicOffsets: [null, null, null, null],
      frameGroupIds: [0, 0, 0, 0],
      frameGroupBindGroups: [null, null, null, null],
      frameGroupDescs: [null, null, null, null],
      frameGroupDynamicOffsets: [null, null, null, null],
      frameGroupPassKinds: [null, null, null, null],
      autoLayoutBoundGroupsMask: 0,
      deferredRenderBindGroupsMask: 0,
      deferredRenderBindGroupFromV2Mask: 0,
      deferredRenderBindGroupIsRemappedMask: 0,
      verifiedComputePass: null,
      verifiedComputePassId: -1,
      verifiedComputePipe: null,
      verifiedComputeBgGen: -1,
      activePassId: 0,
      vbStateGen: 0,
      chunkStartMs: 0,
      verifiedRenderPass: null,
      verifiedRenderPassId: -1,
      verifiedRenderPipeId: null,
      verifiedRenderPipe: null,
      verifiedRenderBgGen: -1,
      verifiedRenderVbGen: -1,
      cachedPassTargetPass: null,
      cachedPassTargetW: 0,
      cachedPassTargetH: 0,
    };
  }

  /**
   * Zero-alloc header walk counting OPCODES.PRESENT packets in [startOffset, endOffset).
   */
  function scanCommandViewPresents(view, startOffset, endOffset, outScratch = null) {
    const out = outScratch || { count: 0, lastOffset: -1 };
    out.count = 0;
    out.lastOffset = -1;
    if (!view) {
      return out;
    }
    let offset = startOffset;
    while (offset + 8 <= endOffset) {
      const opcode = view.getUint16(offset, true);
      const payloadBytes = view.getUint32(offset + 4, true);
      const payloadOffset = offset + 8;
      if (payloadOffset + payloadBytes > endOffset) {
        break;
      }
      if (opcode === OPCODES.PRESENT) {
        out.count += 1;
        out.lastOffset = offset;
      }
      offset = payloadOffset + payloadBytes;
    }
    return out;
  }

  /**
   * Resolve an ArrayBuffer, SharedArrayBuffer, DataView, or TypedArray into { view, startOffset, endOffset }.
   * When `out` is supplied, writes directly into `out` with zero heap allocations.
   */
  function resolveCommandInputSlice(input, byteLengthOpt, getCachedDataView = null, out = null) {
    const makeView =
      typeof getCachedDataView === 'function' ? getCachedDataView : (buf) => new DataView(buf);
    if (input instanceof DataView) {
      if (out) {
        out.view = input;
        out.startOffset = 0;
        out.endOffset = input.byteLength;
        return out;
      }
      return { view: input, startOffset: 0, endOffset: input.byteLength };
    }
    if (
      input instanceof ArrayBuffer ||
      (typeof SharedArrayBuffer !== 'undefined' && input instanceof SharedArrayBuffer)
    ) {
      const view = makeView(input);
      const optLen = typeof byteLengthOpt === 'number' ? byteLengthOpt : -1;
      const endOffset =
        optLen >= 0 && optLen <= input.byteLength && Number.isInteger(optLen)
          ? optLen
          : input.byteLength;
      if (out) {
        out.view = view;
        out.startOffset = 0;
        out.endOffset = endOffset;
        return out;
      }
      return { view, startOffset: 0, endOffset };
    }
    if (ArrayBuffer.isView(input)) {
      const view = makeView(input.buffer);
      const startOffset = input.byteOffset;
      const endOffset = startOffset + input.byteLength;
      if (out) {
        out.view = view;
        out.startOffset = startOffset;
        out.endOffset = endOffset;
        return out;
      }
      return { view, startOffset, endOffset };
    }
    return null;
  }

  function defaultSanitizeGpuErrorDetail(err) {
    const raw =
      err && typeof err === 'object' && typeof err.message === 'string'
        ? err.message
        : String(err || 'unknown error');
    return raw.slice(0, 256);
  }

  function defaultSanitizeValidationErrorMessage(msg) {
    return String(msg || '').slice(0, 512);
  }

  function defaultWgslDeclaresGroup0(code) {
    return typeof code === 'string' && code.length > 0 && /@group\(\s*0\s*\)/.test(code);
  }

  // Ensures we never split an active render/compute pass when the resolver cannot encode copies
  // on the given encoder (e.g., unit-test mock encoders lacking copyBufferToBuffer/copyTextureToTexture).
  function canResolverHandleAliasOnEncoder(
    resolver,
    encoder,
    aliasMask,
    hasRenderAttachmentConflict = false
  ) {
    const effectiveMask = (aliasMask || 0) | (hasRenderAttachmentConflict ? 2 : 0);
    if (!resolver || !encoder || effectiveMask === 0 || resolver._destroyed === true) {
      return false;
    }
    if (resolver._device !== undefined) {
      if (!resolver._device) return false;
      const canCopyBuf = (effectiveMask & 1) !== 0 && typeof encoder.copyBufferToBuffer === 'function';
      const canCopyTex = (effectiveMask & 2) !== 0 && typeof encoder.copyTextureToTexture === 'function';
      if (!canCopyBuf && !canCopyTex) return false;
    }
    return true;
  }

  function passFormatsEqual(pipeFormats, passFormats) {
    if (!pipeFormats || !passFormats) return true;
    if (passFormats.depthReadOnly === true && pipeFormats.depthWriteEnabled === true) {
      return false;
    }
    if (passFormats.stencilReadOnly === true && pipeFormats.writesStencil === true) {
      return false;
    }
    const pipeSampleCount =
      typeof pipeFormats.sampleCount === 'number' && pipeFormats.sampleCount > 0
        ? pipeFormats.sampleCount
        : 1;
    const passSampleCount =
      typeof passFormats.sampleCount === 'number' && passFormats.sampleCount > 0
        ? passFormats.sampleCount
        : 1;
    if (pipeSampleCount !== passSampleCount) return false;
    const pipeDepth = pipeFormats.depthFormat || null;
    const passDepth = passFormats.depthFormat || null;
    if (pipeDepth !== passDepth) return false;
    const pipeColors = Array.isArray(pipeFormats.colorFormats) ? pipeFormats.colorFormats : null;
    const passColors = Array.isArray(passFormats.colorFormats) ? passFormats.colorFormats : null;
    if (pipeColors === null || passColors === null) return pipeColors === passColors;
    if (pipeColors.length !== passColors.length) return false;
    for (let i = 0; i < pipeColors.length; i += 1) {
      if ((pipeColors[i] || null) !== (passColors[i] || null)) return false;
    }
    return true;
  }

  class WgpuPassDispatch {
    constructor(options = {}) {
      const opts = options && typeof options === 'object' ? options : {};
      this._processorProto = opts.processorProto || null;
      this._sanitizeGpuErrorDetail =
        typeof opts.sanitizeGpuErrorDetail === 'function'
          ? opts.sanitizeGpuErrorDetail
          : defaultSanitizeGpuErrorDetail;
      this._sanitizeValidationErrorMessage =
        typeof opts.sanitizeValidationErrorMessage === 'function'
          ? opts.sanitizeValidationErrorMessage
          : defaultSanitizeValidationErrorMessage;
      this._wgslDeclaresGroup0 =
        typeof opts.wgslDeclaresGroup0 === 'function'
          ? opts.wgslDeclaresGroup0
          : defaultWgslDeclaresGroup0;
      this._resolveGpuRingBuffer =
        typeof opts.resolveGpuRingBuffer === 'function'
          ? opts.resolveGpuRingBuffer
          : (injected) => {
              if (typeof injected === 'function') return injected;
              throw new Error('GpuRingBuffer unavailable');
            };
      this._fallbackProfile = opts.FALLBACK_PROFILE || DEFAULT_FALLBACK_PROFILE;
      this._reusePassDescScratch = opts.reusePassDescriptorScratch === true;
      this._blendConstantScratch = { r: 0, g: 0, b: 0, a: 0 };
      this._scratchSwapchainAttachment = {
        view: null,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: undefined,
      };
      this._scratchSwapchainAttachments = [this._scratchSwapchainAttachment];
      this._scratchSwapchainPassDesc = {
        colorAttachments: this._scratchSwapchainAttachments,
        timestampWrites: undefined,
      };
      this._scratchComputePassDesc = {
        timestampWrites: undefined,
      };
      this._scratchTargetSize = { width: 0, height: 0 };
      this._scratchViewport = { x: 0, y: 0, width: 0, height: 0, minDepth: 0, maxDepth: 1 };
      this._scratchScissor = { x: 0, y: 0, width: 0, height: 0 };
      this._batchSlicePool = [];
      this._dummyViewCachesByDevice = new WeakMap();
      this._viewDimGuardTracker = {
        viewDimDummySubstitutions: 0,
        viewDimCoercions: 0,
        sampleTypeDummySubstitutions: 0,
        viewDimUnfixableKinds: new Map(),
        maxKinds: 64,
      };
      this._scratchTexCompat = {
        fit: 'same',
        compatible: true,
        useDummy: false,
        coercedDimension: null,
        coercedBaseArrayLayer: null,
        coercedArrayLayerCount: null,
        sourceViewDim: '2d',
        targetViewDim: '2d',
        mismatchKind: null,
        sampleTypeCompatible: true,
        actualSampleType: null,
        expectedSampleType: null,
        sampleTypeMismatchKind: null,
      };
      this._scratchCoercedViewDesc = {
        dimension: '2d',
        baseArrayLayer: 0,
        arrayLayerCount: 1,
      };
      this._scratchIndirectCheck = {
        valid: true,
        reason: null,
        requiredBytes: 0,
        usage: null,
        bufferSize: null,
      };
      this._scratchBindGroupCheck = {
        valid: true,
        reason: null,
        maxBindGroups: null,
        badOffsetIndex: -1,
      };
      this._overLimitDrawSkips = 0;
      this._overLimitDispatchSkips = 0;
      this._indirectValidationSkips = 0;
      this._bindGroupValidationSkips = 0;
      this._vertexBufferValidationSkips = 0;
      this._indexBufferValidationSkips = 0;
      this._everSawSetVertexBuffer = false;
      this._computePassHasPipeline = false;
      this._inCoalescedPresent = false;
      this._noPipelineDispatchSkips = 0;
      this._noPipelineDrawSkips = 0;
      this._passCompatPipelineSwaps = 0;
      this._passCompatPendingSkips = 0;
      this._passAliasResolutions = 0;
      this._crossDrawPassSplits = 0;
      this._midFrameSubmitChunks = 0;
      this._computePassChunkSplits = 0;
      this._submitSplits = 0;
      this._submitSplitFlushes = 0;
      this._scratchSavedChunkBgs = [null, null, null, null];
      this._scratchSubmitList = [null];
      this._scratchSubmitChunkLimits = {
        maxPasses: DEFAULT_SUBMIT_CHUNK_MAX_PASSES,
        maxDispatches: DEFAULT_SUBMIT_CHUNK_MAX_DISPATCHES,
        maxDraws: DEFAULT_SUBMIT_CHUNK_MAX_DRAWS,
        maxDispatchesPerComputePass: DEFAULT_MAX_DISPATCHES_PER_COMPUTE_PASS,
        maxEncodeMs: 250,
        isCold: true,
      };
      this._scratchPassCompatResult = { status: 'ok', pipeline: null };
      this._bglMismatchDispatchSkips = 0;
      this._bglMismatchDrawSkips = 0;
      this._explicitBgRebinds = 0;
      this._lastRenderDrawAliasApplied = false;
      this._warnedUnfixableTexMask = 0;
      this._scratchUnfixableBefore = new Int32Array(5);
      this._scratchSanitizeHandler = {
        device: null,
        processor: null,
        telemetry: { dynamicOffsetClamps: 0 },
        _recordTelemetryWarningOnce() {},
      };
      this._scratchAutoRemapResult = { status: 'empty', bindGroup: null };
      this._scratchApplyBgResult = {
        handled: true,
        remappedBg: null,
        overLimits: false,
        isNoop: false,
        deferred: false,
        unbound: false,
        ranDirectly: false,
      };
      this._scratchDeferredBindResolve = { bindGroup: null, bindGroupDesc: null, dynamicOffsets: null };
      this._scratchReopenResult = { pass: null, aliasRes: null };
      this._scratchSampleTypeStageInfo = {
        isCompute: false,
        csHash: null,
        csGroup0Shift: 0,
        vsHash: null,
        fsHash: null,
        vsGroup0Shift: 0,
        fsGroup0Shift: 0,
      };
      this._reopenSavedVbs = Array.from({ length: 8 }, () => ({
        slot: 0,
        buffer: null,
        offset: 0,
        size: undefined,
      }));
      this._reopenSavedExtraVbs = [];
      this._reopenSavedIb = { buffer: null, format: '', offset: 0, size: undefined };
      this._reopenSavedVp = { x: 0, y: 0, w: 0, h: 0, minDepth: 0, maxDepth: 1 };
      this._reopenSavedSc = { x: 0, y: 0, w: 0, h: 0 };
      this._reopenSavedBc = { r: 0, g: 0, b: 0, a: 0 };
      this._coalescePrePassVbs = Array.from({ length: 8 }, () => ({
        valid: false,
        bufferId: 0,
        offset: 0,
        size: undefined,
      }));
      this._coalescePrePassIb = {
        valid: false,
        bufferId: 0,
        indexFormat: 'uint16',
        offset: 0,
        size: undefined,
      };
      this._coalescePrePassBgs = Array.from({ length: 4 }, () => ({
        kind: 0,
        groupIndex: 0,
        bindGroupId: 0,
        bindGroup: null,
        dynamicOffsets: null,
        cmd: null,
      }));
      this._coalescePrePassViewport = {
        valid: false,
        x: 0,
        y: 0,
        width: 0,
        height: 0,
        minDepth: 0,
        maxDepth: 1,
      };
      this._coalescePrePassScissor = {
        valid: false,
        x: 0,
        y: 0,
        width: 0,
        height: 0,
      };
      this._coalescePrePassRunCmds = [];
      this._frameGraphTracer = null;
    }

    attachFrameGraphTracer(tracer) {
      this._frameGraphTracer = tracer && tracer.enabled ? tracer : null;
      return this._frameGraphTracer;
    }

    getGuardStats() {
      const kinds = {};
      this._viewDimGuardTracker.viewDimUnfixableKinds.forEach((v, k) => {
        kinds[k] = v;
      });
      return {
        viewDimDummySubstitutions: this._viewDimGuardTracker.viewDimDummySubstitutions,
        viewDimCoercions: this._viewDimGuardTracker.viewDimCoercions,
        sampleTypeDummySubstitutions: this._viewDimGuardTracker.sampleTypeDummySubstitutions,
        viewDimUnfixableKinds: kinds,
        overLimitDrawSkips: this._overLimitDrawSkips,
        overLimitDispatchSkips: this._overLimitDispatchSkips,
        indirectValidationSkips: this._indirectValidationSkips,
        bindGroupValidationSkips: this._bindGroupValidationSkips,
        vertexBufferValidationSkips: this._vertexBufferValidationSkips,
        indexBufferValidationSkips: this._indexBufferValidationSkips,
        noPipelineDispatchSkips: this._noPipelineDispatchSkips,
        noPipelineDrawSkips: this._noPipelineDrawSkips,
        passCompatPipelineSwaps: this._passCompatPipelineSwaps,
        passCompatPendingSkips: this._passCompatPendingSkips,
        passAliasResolutions: this._passAliasResolutions,
        crossDrawPassSplits: this._crossDrawPassSplits,
        midFrameSubmitChunks: this._midFrameSubmitChunks,
        computePassChunkSplits: this._computePassChunkSplits,
        submitSplits: this._submitSplits,
        submitSplitFlushes: this._submitSplitFlushes,
        bglMismatchDispatchSkips: this._bglMismatchDispatchSkips,
        bglMismatchDrawSkips: this._bglMismatchDrawSkips,
        explicitBgRebinds: this._explicitBgRebinds,
      };
    }
  }

  function resolveSiblingModule(globalKey, relPath) {
    let mod = root && root[globalKey];
    if (!mod && typeof importScripts === 'function') {
      try {
        importScripts(relPath);
        mod = root && root[globalKey];
      } catch (_) {
        // Optional sibling module unavailable in isolated worker mock.
      }
    }
    if (!mod && typeof require === 'function') {
      try {
        mod = require(relPath);
      } catch (_) {
        // Optional sibling module unavailable in Node context.
      }
    }
    return mod || null;
  }

  const perfHelpersMod = resolveSiblingModule('PlayGta6WgpuPassPerfHelpers', './wgpu_pass_perf_helpers.js') || {};
  const aliasHelpersMod = resolveSiblingModule('PlayGta6WgpuPassAliasHelpers', './wgpu_pass_alias_helpers.js') || {};
  function syncDeviceRecoveryGenerationOnRingAttach(processor, ring) {
    const rg = (root && root.PlayGta6WgpuRecoveryGen) || null;
    if (rg && typeof rg.syncDeviceRecoveryGenerationOnRingAttach === 'function') {
      return rg.syncDeviceRecoveryGenerationOnRingAttach(processor, ring);
    }
    return false;
  }

  const SHARED_PASS_DISPATCH_DEPS = Object.freeze({
    BIND_RESOURCE_TYPE,
    BUFFER_USAGE_COPY_DST,
    BUFFER_USAGE_COPY_SRC,
    BUFFER_USAGE_INDEX,
    BUFFER_USAGE_INDIRECT,
    BUFFER_USAGE_VERTEX,
    CLEAR_TEXTURE_PAYLOAD_BYTES,
    COMBINED_DEPTH_STENCIL_FORMATS,
    COPY_TEXTURE_PAYLOAD_BYTES,
    DEFAULT_CLEAR_COLOR,
    DEFAULT_MAX_DISPATCHES_PER_COMPUTE_PASS,
    DEFAULT_PENDING_UPLOAD_SPLIT_OPS,
    DEFAULT_SUBMIT_CHUNK_MAX_DISPATCHES,
    DEFAULT_SUBMIT_CHUNK_MAX_DRAWS,
    DEFAULT_SUBMIT_CHUNK_MAX_PASSES,
    DRAIN_DEFERRED_OPTS_DEFERRED,
    DRAIN_DEFERRED_OPTS_IMMEDIATE,
    DRAIN_RING_REUSE_OPTS,
    FORCED_ASPECT_DEPTH_ONLY,
    FORCED_ASPECT_STENCIL_ONLY,
    INDEX_FORMAT_NAMES,
    INDIRECT_DISPATCH_BYTES,
    MAX_BATCH_SLICE_POOL_SIZE,
    MAX_PASS_COMMAND_POOL_SIZE,
    MAX_ZERO_ALLOC_RING_DRAIN_BATCHES,
    OPCODES,
    OPCODE_CLEAR_TEXTURE,
    OPCODE_COPY_TEXTURE,
    OPCODE_NAMES,
    OPCODE_SUBMIT_SPLIT,
    OPCODE_COPY_BUFFER,
    OVER_LIMIT_BG_META,
    REPLAY_OPCODE_MASK,
    SENTINEL_BOUND_BIND_GROUP,
    SKIP_TELEMETRY_SANITIZE_OPTS,
    SWAPCHAIN_TEXTURE_ID,
    WGPU_META_BEGIN_RENDER_PASS,
    WGPU_META_END_RENDER_PASS,
    canResolverHandleAliasOnEncoder,
    clampScissorValues,
    clampViewportValues,
    createPassCommandSlot,
    ensureSubmitLifetimeGuard,
    flushSubmitLifetimeGuard,
    isLiveBindGroup,
    opcodeLabel,
    passFormatsEqual,
    readUint64AsNumber,
    readbackFlushNeedsSwapchain,
    resolveCommandInputSlice,
    resolveMaxVertexBuffers,
    scanCommandViewPresents,
    toNonNegativeInt,
    validateBindGroupSlotAndOffsets,
    validateIndirectBufferCommand,
    areBglEntriesCompatible: aliasHelpersMod.areBglEntriesCompatible,
    canEmitRenderBindGroupImmediately: aliasHelpersMod.canEmitRenderBindGroupImmediately,
    clearActiveRenderPassAttachments: aliasHelpersMod.clearActiveRenderPassAttachments,
    clearDeferredRenderBindGroups: aliasHelpersMod.clearDeferredRenderBindGroups,
    clearFrameGroupBindings: aliasHelpersMod.clearFrameGroupBindings,
    clearRenderPassReloadScratch: aliasHelpersMod.clearRenderPassReloadScratch,
    clearRenderPassUsageTracking: aliasHelpersMod.clearRenderPassUsageTracking,
    cloneRenderPassReloadDesc: aliasHelpersMod.cloneRenderPassReloadDesc,
    detectPotentialPassAliasMask: aliasHelpersMod.detectPotentialPassAliasMask,
    dynamicOffsetsEqual: aliasHelpersMod.dynamicOffsetsEqual,
    extractEntryBufferObj: aliasHelpersMod.extractEntryBufferObj,
    extractEntryTextureId: aliasHelpersMod.extractEntryTextureId,
    extractEntryTextureObj: aliasHelpersMod.extractEntryTextureObj,
    getRemappedBgForSlot: aliasHelpersMod.getRemappedBgForSlot,
    hasRenderAttachmentTextureConflictSafe: aliasHelpersMod.hasRenderAttachmentTextureConflictSafe,
    isEntryReadBuf: aliasHelpersMod.isEntryReadBuf,
    isEntryReadTex: aliasHelpersMod.isEntryReadTex,
    isEntryWritableBuf: aliasHelpersMod.isEntryWritableBuf,
    isEntryWritableTex: aliasHelpersMod.isEntryWritableTex,
    isSwapchainBeginRenderPass: aliasHelpersMod.isSwapchainBeginRenderPass,
    populateActiveAliasGroupDescs: aliasHelpersMod.populateActiveAliasGroupDescs,
    populateActiveRenderPassAttachmentsFromDecoded: aliasHelpersMod.populateActiveRenderPassAttachmentsFromDecoded,
    populateActiveRenderPassAttachmentsFromDescriptor: aliasHelpersMod.populateActiveRenderPassAttachmentsFromDescriptor,
    populateSwapchainRenderPassAttachment: aliasHelpersMod.populateSwapchainRenderPassAttachment,
    recordSingleBindGroupReadUsages: aliasHelpersMod.recordSingleBindGroupReadUsages,
    resolveBindGroupCodec: aliasHelpersMod.resolveBindGroupCodec,
    resolveLayoutGuards: aliasHelpersMod.resolveLayoutGuards,
    resolvePipelineCodec: aliasHelpersMod.resolvePipelineCodec,
    snapshotRenderPassReloadDesc: aliasHelpersMod.snapshotRenderPassReloadDesc,
    syncDeviceRecoveryGenerationOnRingAttach,
    shouldFlushSubmitChunkAtPassBoundary: perfHelpersMod.shouldFlushSubmitChunkAtPassBoundary,
    resolveAdaptiveMaxDispatchesPerComputePass: perfHelpersMod.resolveAdaptiveMaxDispatchesPerComputePass,
    submitSingleCommandBuffer: perfHelpersMod.submitSingleCommandBuffer,
    invalidateBglCompatMemoForId: perfHelpersMod.invalidateBglCompatMemoForId,
    clearBglCompatMemo: perfHelpersMod.clearBglCompatMemo,
    invalidateDrawWatermarks: perfHelpersMod.invalidateDrawWatermarks,
    notePassOpened: perfHelpersMod.notePassOpened,
    isRenderDrawWatermarkValid: perfHelpersMod.isRenderDrawWatermarkValid,
    stampRenderDrawWatermark: perfHelpersMod.stampRenderDrawWatermark,
    isComputeDispatchWatermarkValid: perfHelpersMod.isComputeDispatchWatermarkValid,
    stampComputeDispatchWatermark: perfHelpersMod.stampComputeDispatchWatermark,
    invalidateCachedMaxVertexBuffers: perfHelpersMod.invalidateCachedMaxVertexBuffers,
    clearCachedPassTargetSize: perfHelpersMod.clearCachedPassTargetSize,
    resolvePassTargetSizeFromSources: perfHelpersMod.resolvePassTargetSizeFromSources,
    cacheActivePassTargetSize: perfHelpersMod.cacheActivePassTargetSize,
  });

  const _installWgpuPassLifecycleOpsMod = resolveSiblingModule('PlayGta6WgpuPassLifecycleOps', './wgpu_pass_lifecycle_ops.js');
  if (_installWgpuPassLifecycleOpsMod && typeof _installWgpuPassLifecycleOpsMod.installWgpuPassLifecycleOps === 'function') {
    _installWgpuPassLifecycleOpsMod.installWgpuPassLifecycleOps(WgpuPassDispatch.prototype, SHARED_PASS_DISPATCH_DEPS);
  }
  const _installWgpuPassStateOpsMod = resolveSiblingModule('PlayGta6WgpuPassStateOps', './wgpu_pass_state_ops.js');
  if (_installWgpuPassStateOpsMod && typeof _installWgpuPassStateOpsMod.installWgpuPassStateOps === 'function') {
    _installWgpuPassStateOpsMod.installWgpuPassStateOps(WgpuPassDispatch.prototype, SHARED_PASS_DISPATCH_DEPS);
  }
  const _installWgpuPassPipelineCompatOpsMod = resolveSiblingModule('PlayGta6WgpuPassPipelineCompatOps', './wgpu_pass_pipeline_compat_ops.js');
  if (_installWgpuPassPipelineCompatOpsMod && typeof _installWgpuPassPipelineCompatOpsMod.installWgpuPassPipelineCompatOps === 'function') {
    _installWgpuPassPipelineCompatOpsMod.installWgpuPassPipelineCompatOps(WgpuPassDispatch.prototype, SHARED_PASS_DISPATCH_DEPS);
  }
  const _installWgpuPassBindGroupCompatOpsMod = resolveSiblingModule('PlayGta6WgpuPassBindGroupCompatOps', './wgpu_pass_bindgroup_compat_ops.js');
  if (_installWgpuPassBindGroupCompatOpsMod && typeof _installWgpuPassBindGroupCompatOpsMod.installWgpuPassBindGroupCompatOps === 'function') {
    _installWgpuPassBindGroupCompatOpsMod.installWgpuPassBindGroupCompatOps(WgpuPassDispatch.prototype, SHARED_PASS_DISPATCH_DEPS);
  }
  const _installWgpuPassAliasReopenOpsMod = resolveSiblingModule('PlayGta6WgpuPassAliasReopenOps', './wgpu_pass_alias_reopen_ops.js');
  if (_installWgpuPassAliasReopenOpsMod && typeof _installWgpuPassAliasReopenOpsMod.installWgpuPassAliasReopenOps === 'function') {
    _installWgpuPassAliasReopenOpsMod.installWgpuPassAliasReopenOps(WgpuPassDispatch.prototype, SHARED_PASS_DISPATCH_DEPS);
  }
  const _installWgpuPassDrawOpsMod = resolveSiblingModule('PlayGta6WgpuPassDrawOps', './wgpu_pass_draw_ops.js');
  if (_installWgpuPassDrawOpsMod && typeof _installWgpuPassDrawOpsMod.installWgpuPassDrawOps === 'function') {
    _installWgpuPassDrawOpsMod.installWgpuPassDrawOps(WgpuPassDispatch.prototype, SHARED_PASS_DISPATCH_DEPS);
  }
  const _installWgpuPassPresentFlushOpsMod = resolveSiblingModule('PlayGta6WgpuPassPresentFlushOps', './wgpu_pass_present_flush_ops.js');
  if (_installWgpuPassPresentFlushOpsMod && typeof _installWgpuPassPresentFlushOpsMod.installWgpuPassPresentFlushOps === 'function') {
    _installWgpuPassPresentFlushOpsMod.installWgpuPassPresentFlushOps(WgpuPassDispatch.prototype, SHARED_PASS_DISPATCH_DEPS);
  }
  const _installWgpuPassCoalesceOpsMod = resolveSiblingModule('PlayGta6WgpuPassCoalesceOps', './wgpu_pass_coalesce_ops.js');
  if (_installWgpuPassCoalesceOpsMod && typeof _installWgpuPassCoalesceOpsMod.installWgpuPassCoalesceOps === 'function') {
    _installWgpuPassCoalesceOpsMod.installWgpuPassCoalesceOps(WgpuPassDispatch.prototype, SHARED_PASS_DISPATCH_DEPS);
  }
  const _installWgpuPassBufferCopyOpsMod = resolveSiblingModule('PlayGta6WgpuPassBufferCopyOps', './wgpu_pass_buffer_copy_ops.js');
  if (_installWgpuPassBufferCopyOpsMod && typeof _installWgpuPassBufferCopyOpsMod.installWgpuPassBufferCopyOps === 'function') {
    _installWgpuPassBufferCopyOpsMod.installWgpuPassBufferCopyOps(WgpuPassDispatch.prototype);
  }
  const _installWgpuPassStreamOpsMod = resolveSiblingModule('PlayGta6WgpuPassStreamOps', './wgpu_pass_stream_ops.js');
  if (_installWgpuPassStreamOpsMod && typeof _installWgpuPassStreamOpsMod.installWgpuPassStreamOps === 'function') {
    _installWgpuPassStreamOpsMod.installWgpuPassStreamOps(WgpuPassDispatch.prototype, SHARED_PASS_DISPATCH_DEPS);
  }

  function createWgpuPassDispatch(options) {
    return new WgpuPassDispatch(options);
  }

  const api = {
    WgpuPassDispatch,
    createWgpuPassDispatch,
    INDEX_FORMAT,
    INDEX_FORMAT_NAMES,
    DEFAULT_CLEAR_COLOR,
    MAX_PASS_COMMAND_POOL_SIZE,
    MAX_ZERO_ALLOC_RING_DRAIN_BATCHES,
    DEFAULT_GPU_STALL_WARN_MS,
    DEFAULT_GPU_STALL_WARN_MIN_INTERVAL_MS,
    WGPU_META_BEGIN_RENDER_PASS,
    WGPU_META_END_RENDER_PASS,
    SENTINEL_BOUND_BIND_GROUP,
    DRAIN_DEFERRED_OPTS_IMMEDIATE,
    DRAIN_DEFERRED_OPTS_DEFERRED,
    DRAIN_RING_REUSE_OPTS,
    DRAIN_RING_REUSE_COALESCE_OPTS,
    DRAIN_RING_REUSE_NO_COALESCE_OPTS,
    OPCODE_NAMES,
    opcodeLabel,
    readUint64AsNumber,
    createPassCommandSlot,
    createInitialActivePassState,
    createInitialRedundantStateBreakdown,
    createInitialPresentState,
    scanCommandViewPresents,
    resolveCommandInputSlice,
    BUFFER_USAGE_INDEX,
    BUFFER_USAGE_VERTEX,
    BUFFER_USAGE_INDIRECT,
    INDIRECT_DRAW_BYTES,
    INDIRECT_DRAW_INDEXED_BYTES,
    INDIRECT_DISPATCH_BYTES,
    DEFAULT_MAX_BIND_GROUPS,
    DEFAULT_MAX_VERTEX_BUFFERS,
    validateIndirectBufferCommand,
    validateBindGroupSlotAndOffsets,
    passFormatsEqual,
    canResolverHandleAliasOnEncoder,
    clampViewportValues,
    clampScissorValues,
    readbackFlushNeedsSwapchain,
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassDispatch = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
