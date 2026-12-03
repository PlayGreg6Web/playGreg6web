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
      if (type === 'readback') {
        inOffscreenRenderPass = false;
        inComputePass = false;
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
  const MAX_ZERO_ALLOC_RING_DRAIN_BATCHES = 64;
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

  function clearRenderPassReloadScratch(ps) {
    if (!ps || !ps.activeRenderPassReloadScratch) return;
    const scratch = ps.activeRenderPassReloadScratch;
    scratch.colorAttachments.length = 0;
    const slots = scratch.colorSlots;
    for (let i = 0; i < slots.length; i += 1) {
      const slot = slots[i];
      slot.view = null;
      slot.resolveTarget = undefined;
      slot.depthSlice = undefined;
      slot.textureId = undefined;
    }
    const ds = scratch.depthSlot;
    ds.view = null;
    ds.depthReadOnly = undefined;
    ds.depthLoadOp = undefined;
    ds.depthStoreOp = undefined;
    ds.stencilReadOnly = undefined;
    ds.stencilLoadOp = undefined;
    ds.stencilStoreOp = undefined;
    ds.textureId = undefined;
    scratch.desc.depthStencilAttachment = undefined;
    scratch.desc.occlusionQuerySet = undefined;
    scratch.desc.maxDrawCount = undefined;
    scratch.desc.label = undefined;
  }

  function snapshotRenderPassReloadDesc(ps, descriptor) {
    if (!ps || !descriptor || typeof descriptor !== 'object') return null;
    const scratch =
      ps.activeRenderPassReloadScratch ||
      (ps.activeRenderPassReloadScratch = createRenderPassReloadScratch());
    clearRenderPassReloadScratch(ps);
    const srcColors = Array.isArray(descriptor.colorAttachments) ? descriptor.colorAttachments : null;
    const dstColors = scratch.colorAttachments;
    const slots = scratch.colorSlots;
    let hasAnyAttachment = false;
    if (srcColors) {
      dstColors.length = srcColors.length;
      for (let i = 0; i < srcColors.length; i += 1) {
        const att = srcColors[i];
        if (!att || !att.view) {
          dstColors[i] = null;
          continue;
        }
        hasAnyAttachment = true;
        let slot = i < slots.length ? slots[i] : null;
        if (!slot) {
          slot = {
            view: null,
            resolveTarget: undefined,
            loadOp: 'load',
            storeOp: 'store',
            depthSlice: undefined,
            textureId: undefined,
          };
          slots.push(slot);
        }
        slot.view = att.view;
        slot.resolveTarget = att.resolveTarget;
        slot.loadOp = 'load';
        slot.storeOp = att.storeOp === 'discard' || att.storeOp === 'store' ? att.storeOp : 'store';
        slot.depthSlice = att.depthSlice;
        slot.textureId = att.textureId;
        dstColors[i] = slot;
      }
    }
    const srcDs = descriptor.depthStencilAttachment;
    if (srcDs && srcDs.view) {
      hasAnyAttachment = true;
      const dstDs = scratch.depthSlot;
      dstDs.view = srcDs.view;
      dstDs.depthReadOnly = srcDs.depthReadOnly;
      dstDs.depthLoadOp = srcDs.depthLoadOp === 'clear' ? 'load' : srcDs.depthLoadOp;
      dstDs.depthStoreOp = srcDs.depthStoreOp;
      dstDs.stencilReadOnly = srcDs.stencilReadOnly;
      dstDs.stencilLoadOp = srcDs.stencilLoadOp === 'clear' ? 'load' : srcDs.stencilLoadOp;
      dstDs.stencilStoreOp = srcDs.stencilStoreOp;
      dstDs.textureId = srcDs.textureId;
      scratch.desc.depthStencilAttachment = dstDs;
    } else {
      scratch.desc.depthStencilAttachment = undefined;
    }
    if (!hasAnyAttachment) {
      clearRenderPassReloadScratch(ps);
      return null;
    }
    scratch.desc.occlusionQuerySet = descriptor.occlusionQuerySet;
    scratch.desc.maxDrawCount = descriptor.maxDrawCount;
    scratch.desc.label = typeof descriptor.label === 'string' ? descriptor.label : undefined;
    return scratch.desc;
  }

  function cloneRenderPassReloadDesc(reloadDesc) {
    const srcColors = Array.isArray(reloadDesc.colorAttachments) ? reloadDesc.colorAttachments : [];
    const colorAttachments = new Array(srcColors.length);
    for (let i = 0; i < srcColors.length; i += 1) {
      const att = srcColors[i];
      if (!att || !att.view) {
        colorAttachments[i] = null;
        continue;
      }
      const copy = {
        view: att.view,
        loadOp: 'load',
        storeOp: att.storeOp === 'discard' || att.storeOp === 'store' ? att.storeOp : 'store',
      };
      if (att.resolveTarget !== undefined) copy.resolveTarget = att.resolveTarget;
      if (att.depthSlice !== undefined) copy.depthSlice = att.depthSlice;
      if (att.textureId !== undefined) copy.textureId = att.textureId;
      colorAttachments[i] = copy;
    }
    const out = { colorAttachments };
    if (reloadDesc.label !== undefined) out.label = reloadDesc.label;
    if (reloadDesc.occlusionQuerySet !== undefined) out.occlusionQuerySet = reloadDesc.occlusionQuerySet;
    if (reloadDesc.maxDrawCount !== undefined) out.maxDrawCount = reloadDesc.maxDrawCount;
    const srcDs = reloadDesc.depthStencilAttachment;
    if (srcDs && srcDs.view) {
      const ds = { view: srcDs.view };
      if (srcDs.depthReadOnly !== undefined) ds.depthReadOnly = srcDs.depthReadOnly;
      if (srcDs.depthLoadOp !== undefined) {
        ds.depthLoadOp = srcDs.depthLoadOp === 'clear' ? 'load' : srcDs.depthLoadOp;
      }
      if (srcDs.depthStoreOp !== undefined) ds.depthStoreOp = srcDs.depthStoreOp;
      if (srcDs.stencilReadOnly !== undefined) ds.stencilReadOnly = srcDs.stencilReadOnly;
      if (srcDs.stencilLoadOp !== undefined) {
        ds.stencilLoadOp = srcDs.stencilLoadOp === 'clear' ? 'load' : srcDs.stencilLoadOp;
      }
      if (srcDs.stencilStoreOp !== undefined) ds.stencilStoreOp = srcDs.stencilStoreOp;
      if (srcDs.textureId !== undefined) ds.textureId = srcDs.textureId;
      out.depthStencilAttachment = ds;
    }
    return out;
  }

  function clearRenderPassUsageTracking(ps) {
    if (!ps) return;
    if (ps.renderPassReadTex && ps.renderPassReadTex.size > 0) ps.renderPassReadTex.clear();
    if (ps.renderPassWriteTex && ps.renderPassWriteTex.size > 0) ps.renderPassWriteTex.clear();
    if (ps.renderPassReadBuf && ps.renderPassReadBuf.size > 0) ps.renderPassReadBuf.clear();
    if (ps.renderPassWriteBuf && ps.renderPassWriteBuf.size > 0) ps.renderPassWriteBuf.clear();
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

  function clearActiveRenderPassAttachments(ps) {
    if (!ps) return;
    const atts = ps.activeRenderPassAttachments;
    if (Array.isArray(atts)) {
      atts.length = 0;
    }
    const pool = ps.activeRenderPassAttachmentPool;
    if (Array.isArray(pool)) {
      for (let i = 0; i < pool.length; i += 1) {
        const slot = pool[i];
        if (slot) {
          slot.texture = null;
          slot.textureId = 0;
          slot.format = null;
          slot.width = 0;
          slot.height = 0;
          slot.depthOrArrayLayers = 1;
          slot.sampleCount = 1;
          slot.baseMipLevel = 0;
          slot.mipLevelCount = 1;
          slot.baseArrayLayer = 0;
          slot.arrayLayerCount = 1;
          slot.isColor = false;
          slot.writableDepth = false;
          slot.writableStencil = false;
        }
      }
    }
  }

  function formatHasDepthAspect(fmt) {
    if (typeof fmt !== 'string' || fmt.length === 0) return true;
    return fmt !== 'stencil8';
  }

  function formatHasStencilAspect(fmt) {
    if (typeof fmt !== 'string' || fmt.length === 0) return false;
    return (
      fmt === 'stencil8' ||
      fmt === 'depth24plus-stencil8' ||
      fmt === 'depth32float-stencil8'
    );
  }

  function fillRenderPassAttachmentSlot(
    slot,
    processor,
    ps,
    texMetaMap,
    swapFmt,
    att,
    isColor,
    explicitTextureId,
    explicitViewDesc
  ) {
    let texId = 0;
    if (Number.isInteger(explicitTextureId) && explicitTextureId > 0) {
      texId = explicitTextureId;
    } else if (att && Number.isInteger(att.textureId) && att.textureId > 0) {
      texId = att.textureId;
    } else if (att && att.view && Number.isInteger(att.view.textureId) && att.view.textureId > 0) {
      texId = att.view.textureId;
    }
    let texObj = null;
    if (att && att.texture && typeof att.texture === 'object') {
      texObj = att.texture;
    } else if (att && att.view && att.view.texture && typeof att.view.texture === 'object') {
      texObj = att.view.texture;
    } else if (texId === SWAPCHAIN_TEXTURE_ID) {
      texObj = ps ? ps.swapchainTexture || null : null;
    } else if (texId > 0 && processor && processor.textures) {
      texObj = processor.textures.get(texId) || null;
    }
    const isSwap = Boolean(
      texId === SWAPCHAIN_TEXTURE_ID ||
        (ps && ps.swapchainTexture && texObj === ps.swapchainTexture)
    );
    const tm = !isSwap && texId > 0 && texMetaMap ? texMetaMap.get(texId) || null : null;
    const vd =
      explicitViewDesc ||
      (att && att.viewDesc) ||
      (att && att.view && att.view.viewDesc) ||
      (att && att.view && att.view.desc) ||
      (att && att.view) ||
      null;
    const descSize = texObj && texObj.desc && texObj.desc.size ? texObj.desc.size : null;

    const fmt =
      (att && typeof att.format === 'string' && att.format) ||
      (vd && typeof vd.format === 'string' && vd.format) ||
      (tm && typeof tm.format === 'string' && tm.format) ||
      (texObj && typeof texObj.format === 'string' && texObj.format) ||
      (texObj && texObj.desc && typeof texObj.desc.format === 'string' && texObj.desc.format) ||
      (isSwap ? swapFmt : null);

    const width =
      (att && typeof att.width === 'number' && att.width >= 1 && Math.floor(att.width)) ||
      (tm && typeof tm.width === 'number' && tm.width >= 1 && Math.floor(tm.width)) ||
      (texObj && typeof texObj.width === 'number' && texObj.width >= 1 && Math.floor(texObj.width)) ||
      (descSize && typeof descSize.width === 'number' && descSize.width >= 1 && Math.floor(descSize.width)) ||
      0;
    const height =
      (att && typeof att.height === 'number' && att.height >= 1 && Math.floor(att.height)) ||
      (tm && typeof tm.height === 'number' && tm.height >= 1 && Math.floor(tm.height)) ||
      (texObj && typeof texObj.height === 'number' && texObj.height >= 1 && Math.floor(texObj.height)) ||
      (descSize && typeof descSize.height === 'number' && descSize.height >= 1 && Math.floor(descSize.height)) ||
      0;
    const depthOrArrayLayers =
      (att && typeof att.depthOrArrayLayers === 'number' && att.depthOrArrayLayers >= 1 && Math.floor(att.depthOrArrayLayers)) ||
      (tm && typeof tm.depthOrArrayLayers === 'number' && tm.depthOrArrayLayers >= 1 && Math.floor(tm.depthOrArrayLayers)) ||
      (texObj && typeof texObj.depthOrArrayLayers === 'number' && texObj.depthOrArrayLayers >= 1 && Math.floor(texObj.depthOrArrayLayers)) ||
      (descSize && typeof descSize.depthOrArrayLayers === 'number' && descSize.depthOrArrayLayers >= 1 && Math.floor(descSize.depthOrArrayLayers)) ||
      1;
    const sampleCount =
      (att && typeof att.sampleCount === 'number' && att.sampleCount >= 1 && Math.floor(att.sampleCount)) ||
      (tm && typeof tm.sampleCount === 'number' && tm.sampleCount >= 1 && Math.floor(tm.sampleCount)) ||
      (texObj && typeof texObj.sampleCount === 'number' && texObj.sampleCount >= 1 && Math.floor(texObj.sampleCount)) ||
      (texObj && texObj.desc && typeof texObj.desc.sampleCount === 'number' && texObj.desc.sampleCount >= 1 && Math.floor(texObj.desc.sampleCount)) ||
      1;
    const baseMipLevel =
      att && typeof att.baseMipLevel === 'number' && att.baseMipLevel >= 0
        ? Math.floor(att.baseMipLevel)
        : vd && typeof vd.baseMipLevel === 'number' && vd.baseMipLevel >= 0
          ? Math.floor(vd.baseMipLevel)
          : 0;
    const mipLevelCount =
      att && typeof att.mipLevelCount === 'number' && att.mipLevelCount >= 1
        ? Math.floor(att.mipLevelCount)
        : vd && typeof vd.mipLevelCount === 'number' && vd.mipLevelCount >= 1
          ? Math.floor(vd.mipLevelCount)
          : 1;
    const baseArrayLayer =
      att && typeof att.baseArrayLayer === 'number' && att.baseArrayLayer >= 0
        ? Math.floor(att.baseArrayLayer)
        : vd && typeof vd.baseArrayLayer === 'number' && vd.baseArrayLayer >= 0
          ? Math.floor(vd.baseArrayLayer)
          : 0;
    const arrayLayerCount =
      att && typeof att.arrayLayerCount === 'number' && att.arrayLayerCount >= 1
        ? Math.floor(att.arrayLayerCount)
        : vd && typeof vd.arrayLayerCount === 'number' && vd.arrayLayerCount >= 1
          ? Math.floor(vd.arrayLayerCount)
          : 1;

    slot.texture = texObj;
    slot.textureId = texId;
    slot.format = fmt;
    slot.width = width;
    slot.height = height;
    slot.depthOrArrayLayers = depthOrArrayLayers;
    slot.sampleCount = sampleCount;
    slot.baseMipLevel = baseMipLevel;
    slot.mipLevelCount = mipLevelCount;
    slot.baseArrayLayer = baseArrayLayer;
    slot.arrayLayerCount = arrayLayerCount;
    slot.isColor = Boolean(isColor);
    if (isColor) {
      slot.writableDepth = false;
      slot.writableStencil = false;
    } else {
      const hasKnownFmt = typeof fmt === 'string' && fmt.length > 0;
      const hasDepth = hasKnownFmt ? formatHasDepthAspect(fmt) : true;
      const hasStencil = hasKnownFmt
        ? formatHasStencilAspect(fmt)
        : Boolean(
            att &&
              (att.stencilReadOnly === false ||
                (att.stencilLoadOp !== undefined && att.stencilLoadOp !== 0) ||
                (att.stencilStoreOp !== undefined && att.stencilStoreOp !== 0))
          );
      slot.writableDepth = Boolean(hasDepth && (!att || att.depthReadOnly !== true));
      slot.writableStencil = Boolean(hasStencil && (!att || att.stencilReadOnly !== true));
    }
    return slot;
  }

  function populateActiveRenderPassAttachmentsFromDescriptor(processor, ps, descriptor) {
    if (!ps) return null;
    const atts = ps.activeRenderPassAttachments || (ps.activeRenderPassAttachments = []);
    const pool =
      ps.activeRenderPassAttachmentPool ||
      (ps.activeRenderPassAttachmentPool = createRenderPassAttachmentPool());
    clearActiveRenderPassAttachments(ps);
    if (!descriptor || typeof descriptor !== 'object') return atts;
    const rsExt =
      processor && typeof processor._getRenderStateExtension === 'function'
        ? processor._getRenderStateExtension()
        : null;
    const texMetaMap =
      (rsExt && rsExt.textureMeta) || (processor && processor._textureMeta) || null;
    const swapFmt =
      (ps.swapchainTexture && ps.swapchainTexture.format) ||
      (processor && (processor._swapchainFormat || processor.format)) ||
      'bgra8unorm';
    let count = 0;
    const colors = Array.isArray(descriptor.colorAttachments) ? descriptor.colorAttachments : null;
    if (colors) {
      const maxColors = Math.min(colors.length, 8);
      for (let i = 0; i < maxColors; i += 1) {
        const att = colors[i];
        if (!att || !att.view) continue;
        const slot = pool[count];
        fillRenderPassAttachmentSlot(slot, processor, ps, texMetaMap, swapFmt, att, true, 0, null);
        if (slot.texture !== null || slot.textureId > 0) {
          atts.push(slot);
          count += 1;
        }
      }
    }
    const ds = descriptor.depthStencilAttachment;
    if (ds && ds.view && count < pool.length) {
      const slot = pool[count];
      fillRenderPassAttachmentSlot(slot, processor, ps, texMetaMap, swapFmt, ds, false, 0, null);
      if (slot.texture !== null || slot.textureId > 0) {
        atts.push(slot);
      }
    }
    return atts;
  }

  function populateActiveRenderPassAttachmentsFromDecoded(processor, ps, decoded) {
    if (!ps || !decoded || typeof decoded !== 'object') return null;
    const atts = ps.activeRenderPassAttachments || (ps.activeRenderPassAttachments = []);
    const pool =
      ps.activeRenderPassAttachmentPool ||
      (ps.activeRenderPassAttachmentPool = createRenderPassAttachmentPool());
    clearActiveRenderPassAttachments(ps);
    const rsExt =
      processor && typeof processor._getRenderStateExtension === 'function'
        ? processor._getRenderStateExtension()
        : null;
    const texMetaMap =
      (rsExt && rsExt.textureMeta) || (processor && processor._textureMeta) || null;
    const swapFmt =
      (ps.swapchainTexture && ps.swapchainTexture.format) ||
      (processor && (processor._swapchainFormat || processor.format)) ||
      'bgra8unorm';
    const reloadDesc = ps.activeRenderPassDesc || null;
    const reloadColors =
      reloadDesc && Array.isArray(reloadDesc.colorAttachments) ? reloadDesc.colorAttachments : null;
    let count = 0;
    if (Array.isArray(decoded.colors)) {
      const maxColors = Math.min(decoded.colors.length, 8);
      for (let i = 0; i < maxColors; i += 1) {
        const c = decoded.colors[i];
        if (!c || !c.textureId) continue;
        if (reloadColors && (!reloadColors[i] || !reloadColors[i].view)) continue;
        const slot = pool[count];
        fillRenderPassAttachmentSlot(
          slot,
          processor,
          ps,
          texMetaMap,
          swapFmt,
          reloadColors ? reloadColors[i] : null,
          true,
          c.textureId,
          c.view || null
        );
        if (slot.texture !== null || slot.textureId > 0) {
          atts.push(slot);
          count += 1;
        }
      }
    }
    const d = decoded.depthStencil;
    const reloadDs = reloadDesc ? reloadDesc.depthStencilAttachment : null;
    if (
      d &&
      d.textureId &&
      d.textureId !== SWAPCHAIN_TEXTURE_ID &&
      (!reloadDesc || (reloadDs && reloadDs.view)) &&
      count < pool.length
    ) {
      const slot = pool[count];
      fillRenderPassAttachmentSlot(
        slot,
        processor,
        ps,
        texMetaMap,
        swapFmt,
        d,
        false,
        d.textureId,
        d.view || null
      );
      if (slot.texture !== null || slot.textureId > 0) {
        atts.push(slot);
      }
    }
    return atts;
  }

  function populateSwapchainRenderPassAttachment(processor, ps) {
    if (!ps) return null;
    const atts = ps.activeRenderPassAttachments || (ps.activeRenderPassAttachments = []);
    const pool =
      ps.activeRenderPassAttachmentPool ||
      (ps.activeRenderPassAttachmentPool = createRenderPassAttachmentPool());
    clearActiveRenderPassAttachments(ps);
    const tex = ps.swapchainTexture || null;
    if (!tex && !ps.swapchainView) return atts;
    const slot = pool[0];
    const swapFmt =
      (tex && tex.format) ||
      (processor && (processor._swapchainFormat || processor.format)) ||
      'bgra8unorm';
    const descSize = tex && tex.desc && tex.desc.size ? tex.desc.size : null;
    const sw = ps.activeSwapchain || null;
    slot.texture = tex;
    slot.textureId = SWAPCHAIN_TEXTURE_ID;
    slot.format = swapFmt;
    slot.width =
      (tex && typeof tex.width === 'number' && tex.width >= 1 && Math.floor(tex.width)) ||
      (descSize && typeof descSize.width === 'number' && descSize.width >= 1 && Math.floor(descSize.width)) ||
      (sw && typeof sw.width === 'number' && sw.width >= 1 && Math.floor(sw.width)) ||
      (processor && typeof processor._viewportWidth === 'number' && processor._viewportWidth >= 1 && Math.floor(processor._viewportWidth)) ||
      0;
    slot.height =
      (tex && typeof tex.height === 'number' && tex.height >= 1 && Math.floor(tex.height)) ||
      (descSize && typeof descSize.height === 'number' && descSize.height >= 1 && Math.floor(descSize.height)) ||
      (sw && typeof sw.height === 'number' && sw.height >= 1 && Math.floor(sw.height)) ||
      (processor && typeof processor._viewportHeight === 'number' && processor._viewportHeight >= 1 && Math.floor(processor._viewportHeight)) ||
      0;
    slot.depthOrArrayLayers = 1;
    slot.sampleCount =
      (tex && typeof tex.sampleCount === 'number' && tex.sampleCount >= 1 && Math.floor(tex.sampleCount)) ||
      1;
    slot.baseMipLevel = 0;
    slot.mipLevelCount = 1;
    slot.baseArrayLayer = 0;
    slot.arrayLayerCount = 1;
    slot.isColor = true;
    slot.writableDepth = false;
    slot.writableStencil = false;
    atts.push(slot);
    return atts;
  }

  function createInitialPresentState() {
    return {
      encoder: null,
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

  const SWAPCHAIN_TEX_ID = 0xffffffff;

  // Lazy resolver for bind_group_layout_guards.js (zero load-time importScripts side effects).
  let cachedLayoutGuards = null;
  function resolveLayoutGuards() {
    if (cachedLayoutGuards !== null) {
      return cachedLayoutGuards;
    }
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) {
      cachedLayoutGuards = globalThis.PlayGta6BindGroupLayoutGuards;
      return cachedLayoutGuards;
    }
    if (root && root.PlayGta6BindGroupLayoutGuards) {
      cachedLayoutGuards = root.PlayGta6BindGroupLayoutGuards;
      return cachedLayoutGuards;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./bind_group_layout_guards.js');
        if (mod) {
          cachedLayoutGuards = mod;
          return cachedLayoutGuards;
        }
      } catch (_err) {
        // Optional sibling CommonJS module unavailable in isolated environments.
      }
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts('./bind_group_layout_guards.js');
        if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupLayoutGuards) {
          cachedLayoutGuards = globalThis.PlayGta6BindGroupLayoutGuards;
          return cachedLayoutGuards;
        }
        if (root && root.PlayGta6BindGroupLayoutGuards) {
          cachedLayoutGuards = root.PlayGta6BindGroupLayoutGuards;
          return cachedLayoutGuards;
        }
      } catch (_err) {
        // Optional sibling worker script unavailable in isolated environments.
      }
    }
    return null;
  }

  function resolveBindGroupCodec() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6BindGroupPacketCodec) {
      return globalThis.PlayGta6BindGroupPacketCodec;
    }
    if (root && root.PlayGta6BindGroupPacketCodec) {
      return root.PlayGta6BindGroupPacketCodec;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./bind_group_packet_codec.js');
        if (mod) return mod;
      } catch (_) {
        // Optional sibling unavailable in isolated environments.
      }
    }
    return null;
  }

  function resolvePipelineCodec() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6PipelinePacketCodec) {
      return globalThis.PlayGta6PipelinePacketCodec;
    }
    if (root && root.PlayGta6PipelinePacketCodec) {
      return root.PlayGta6PipelinePacketCodec;
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./pipeline_packet_codec.js');
        if (mod) return mod;
      } catch (_) {
        // Optional sibling unavailable in isolated environments.
      }
    }
    return null;
  }

  let cachedPassAliasResolverMod = null;
  function resolvePassAliasResolverModule() {
    if (cachedPassAliasResolverMod !== null) {
      return cachedPassAliasResolverMod;
    }
    if (typeof globalThis !== 'undefined') {
      if (globalThis.PlayGta6WgpuPassAliasResolver) {
        cachedPassAliasResolverMod = globalThis.PlayGta6WgpuPassAliasResolver;
        return cachedPassAliasResolverMod;
      }
      if (globalThis.PlayGta6PassAliasResolver) {
        cachedPassAliasResolverMod = globalThis.PlayGta6PassAliasResolver;
        return cachedPassAliasResolverMod;
      }
    }
    if (root) {
      if (root.PlayGta6WgpuPassAliasResolver) {
        cachedPassAliasResolverMod = root.PlayGta6WgpuPassAliasResolver;
        return cachedPassAliasResolverMod;
      }
      if (root.PlayGta6PassAliasResolver) {
        cachedPassAliasResolverMod = root.PlayGta6PassAliasResolver;
        return cachedPassAliasResolverMod;
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require('./wgpu_pass_alias_resolver.js');
        if (mod) {
          cachedPassAliasResolverMod = mod;
          return cachedPassAliasResolverMod;
        }
      } catch (_) {
        // Optional sibling unavailable in isolated environments.
      }
    }
    return null;
  }

  function hasRenderAttachmentTextureConflictSafe(activeGroupDescs, renderPassAttachments) {
    if (!Array.isArray(renderPassAttachments) || renderPassAttachments.length === 0) {
      return false;
    }
    const mod = resolvePassAliasResolverModule();
    if (mod && typeof mod.hasRenderAttachmentTextureConflict === 'function') {
      return Boolean(mod.hasRenderAttachmentTextureConflict(activeGroupDescs, renderPassAttachments));
    }
    return false;
  }

  function hasAnyActiveGroupDesc(activeGroupDescs) {
    if (!activeGroupDescs) return false;
    for (let g = 0; g < activeGroupDescs.length; g += 1) {
      if (activeGroupDescs[g]) return true;
    }
    return false;
  }

  // Zero-alloc view of effective bind group descriptors for PassAliasResolver (honoring
  // auto-layout remapped bind groups' auto BGL + subset of bound entries, and skipped slots).
  function populateActiveAliasGroupDescs(ps) {
    if (!ps || !ps.activeGroupDescs) return null;
    const out = ps.activeAliasGroupDescs || (ps.activeAliasGroupDescs = [null, null, null, null]);
    const bgs = ps.activeGroupBindGroups;
    const rawDescs = ps.activeGroupDescs;
    const autoMask = ps.autoLayoutBoundGroupsMask || 0;
    for (let g = 0; g < 4; g += 1) {
      const bg = bgs ? bgs[g] : null;
      if (bg && bg._aliasDesc) {
        out[g] = bg._aliasDesc;
      } else if (!bg && (autoMask & (1 << g)) !== 0) {
        out[g] = null;
      } else {
        out[g] = rawDescs[g] || null;
      }
    }
    return out;
  }

  function isEntryAliasDetached(e) {
    return !e || e.entryUsedDummy === true || e.isDummy === true || e.isTwinView === true;
  }

  function extractEntryBufferObj(e) {
    if (!e || e.entryUsedDummy === true || e.isDummy === true) return null;
    if (e.buffer && typeof e.buffer === 'object') return e.buffer;
    if (e.bufferObj && typeof e.bufferObj === 'object') return e.bufferObj;
    const br = e.boundResource;
    if (br && typeof br === 'object' && br.buffer && typeof br.buffer === 'object') return br.buffer;
    const res = e.resource;
    if (res && typeof res === 'object' && res.buffer && typeof res.buffer === 'object') return res.buffer;
    return null;
  }

  function extractEntryTextureObj(e) {
    if (isEntryAliasDetached(e)) return null;
    if (e.texture && typeof e.texture === 'object') return e.texture;
    if (e.textureObj && typeof e.textureObj === 'object') return e.textureObj;
    const br = e.boundResource;
    if (br && typeof br === 'object') {
      if (br.texture && typeof br.texture === 'object') return br.texture;
      if (br._wgpuOwnerTexture && typeof br._wgpuOwnerTexture === 'object') return br._wgpuOwnerTexture;
    }
    const res = e.resource;
    if (res && typeof res === 'object') {
      if (res.texture && typeof res.texture === 'object') return res.texture;
      if (res._wgpuOwnerTexture && typeof res._wgpuOwnerTexture === 'object') return res._wgpuOwnerTexture;
    }
    return null;
  }

  function extractEntryTextureId(e) {
    if (isEntryAliasDetached(e)) return 0;
    if (Number.isInteger(e.textureId) && e.textureId > 0) return e.textureId;
    if (Number.isInteger(e.planeTextureId) && e.planeTextureId > 0) return e.planeTextureId;
    return 0;
  }

  function isEntryWritableBuf(e) {
    if (!e || e.entryUsedDummy === true || e.isDummy === true) return false;
    if (typeof e.isWritableBuffer === 'boolean') return e.isWritableBuffer;
    const t = e.type || e.kind || e.bufferType;
    if (t === 'storage' || e.access === 'read-write') return true;
    return false;
  }

  function isEntryReadBuf(e, hasBufObj) {
    if (!e || e.entryUsedDummy === true || e.isDummy === true) return false;
    if (isEntryWritableBuf(e)) return false;
    if (e.isReadOnlyBuffer === true || e.isUniformBuffer === true) return true;
    if (e.isReadOnlyBuffer === false && e.isWritableBuffer === false) return false;
    const t = e.type || e.kind || e.bufferType;
    if (t === 'uniform' || t === 'read-only-storage' || e.access === 'read-only') return true;
    return hasBufObj;
  }

  function isEntryWritableTex(e) {
    if (isEntryAliasDetached(e)) return false;
    if (typeof e.isWritableTexture === 'boolean') return e.isWritableTexture;
    if (e.storageTextureAccess === 'write-only' || e.storageTextureAccess === 'read-write') return true;
    if (e.type === 'storage-texture' || e.type === 'write-only' || e.type === 'read-write') return true;
    if (e.kind === 'storage-texture' && e.access !== 'read-only') return true;
    return false;
  }

  function isEntryReadTex(e, hasTexIdentity) {
    if (isEntryAliasDetached(e)) return false;
    if (isEntryWritableTex(e)) return false;
    if (e.isSampledTexture === true) return true;
    if (e.isSampledTexture === false && e.isWritableTexture === false) return false;
    if (e.type === 'texture' || e.type === 'sampled-texture' || e.type === 'read-only-storage-texture') {
      return true;
    }
    if (e.storageTextureAccess === 'read-only') return true;
    if (e.kind === 'texture' || (e.kind === 'storage-texture' && e.access === 'read-only')) return true;
    return hasTexIdentity;
  }

  function bglSingleEntryCompatible(a, b) {
    if (!a || !b) return false;
    if (a.binding !== b.binding || a.visibility !== b.visibility) return false;
    if ((a.bindingArraySize || 0) !== (b.bindingArraySize || 0)) return false;
    const hasBufA = Boolean(a.buffer);
    const hasBufB = Boolean(b.buffer);
    if (hasBufA !== hasBufB) return false;
    if (hasBufA) {
      if ((a.buffer.type || 'uniform') !== (b.buffer.type || 'uniform')) return false;
      if (Boolean(a.buffer.hasDynamicOffset) !== Boolean(b.buffer.hasDynamicOffset)) return false;
      if ((a.buffer.minBindingSize || 0) !== (b.buffer.minBindingSize || 0)) return false;
    }
    const hasSmpA = Boolean(a.sampler);
    const hasSmpB = Boolean(b.sampler);
    if (hasSmpA !== hasSmpB) return false;
    if (hasSmpA) {
      if ((a.sampler.type || 'filtering') !== (b.sampler.type || 'filtering')) return false;
    }
    const hasTexA = Boolean(a.texture);
    const hasTexB = Boolean(b.texture);
    if (hasTexA !== hasTexB) return false;
    if (hasTexA) {
      if ((a.texture.sampleType || 'float') !== (b.texture.sampleType || 'float')) return false;
      if ((a.texture.viewDimension || '2d') !== (b.texture.viewDimension || '2d')) return false;
      if (Boolean(a.texture.multisampled) !== Boolean(b.texture.multisampled)) return false;
    }
    const hasStA = Boolean(a.storageTexture);
    const hasStB = Boolean(b.storageTexture);
    if (hasStA !== hasStB) return false;
    if (hasStA) {
      if ((a.storageTexture.access || 'write-only') !== (b.storageTexture.access || 'write-only')) {
        return false;
      }
      if (a.storageTexture.format !== b.storageTexture.format) return false;
      if ((a.storageTexture.viewDimension || '2d') !== (b.storageTexture.viewDimension || '2d')) {
        return false;
      }
    }
    return true;
  }

  function areBglEntriesCompatible(rsExt, actualBglId, expectedBglId) {
    if (actualBglId === expectedBglId) return true;
    if (!rsExt || !rsExt.bindGroupLayouts) return false;
    const recA = rsExt.bindGroupLayouts.get(actualBglId);
    const recB = rsExt.bindGroupLayouts.get(expectedBglId);
    if (!recA || !recB) return false;
    if (recA.layout && recB.layout && recA.layout === recB.layout) return true;
    const entriesA = recA.entries;
    const entriesB = recB.entries;
    if (!Array.isArray(entriesA) || !Array.isArray(entriesB)) return false;
    if (entriesA.length !== entriesB.length) return false;
    const mapB = recB.entryByBinding;
    for (let i = 0; i < entriesA.length; i += 1) {
      const ea = entriesA[i];
      if (!ea) return false;
      let eb = mapB ? mapB.get(ea.binding) : null;
      if (!eb && !mapB) {
        for (let j = 0; j < entriesB.length; j += 1) {
          if (entriesB[j] && entriesB[j].binding === ea.binding) {
            eb = entriesB[j];
            break;
          }
        }
      }
      if (!bglSingleEntryCompatible(ea, eb)) return false;
    }
    return true;
  }

  // Zero-alloc check for buffer/texture read+write aliasing across bound bind-group descriptors.
  // Returns bitmask: 0 = none, 1 = buffer alias, 2 = texture alias, 3 = both.
  function detectPotentialPassAliasMask(activeGroupDescs) {
    if (!activeGroupDescs) return 0;
    let hasAnyWritableBuf = false;
    let hasAnyWritableTex = false;
    for (let g = 0; g < activeGroupDescs.length; g += 1) {
      const desc = activeGroupDescs[g];
      if (!desc) continue;
      if (desc.hasWritableBuffer === true) hasAnyWritableBuf = true;
      if (desc.hasWritableTexture === true) hasAnyWritableTex = true;
      if (hasAnyWritableBuf && hasAnyWritableTex) break;
      if (desc.hasWritableBuffer === undefined || desc.hasWritableTexture === undefined) {
        const list = Array.isArray(desc.entries)
          ? desc.entries
          : Array.isArray(desc.resources)
            ? desc.resources
            : null;
        if (list) {
          for (let i = 0; i < list.length; i += 1) {
            const r = list[i];
            if (!r) continue;
            if (isEntryWritableBuf(r)) hasAnyWritableBuf = true;
            if (isEntryWritableTex(r)) hasAnyWritableTex = true;
            if (hasAnyWritableBuf && hasAnyWritableTex) break;
          }
        }
      }
    }
    if (!hasAnyWritableBuf && !hasAnyWritableTex) return 0;

    let mask = 0;
    for (let g = 0; g < activeGroupDescs.length; g += 1) {
      const desc = activeGroupDescs[g];
      if (!desc) continue;
      const list = Array.isArray(desc.entries)
        ? desc.entries
        : Array.isArray(desc.resources)
          ? desc.resources
          : null;
      if (!list) continue;
      for (let i = 0; i < list.length; i += 1) {
        const r = list[i];
        if (!r || r.entryUsedDummy === true || r.isDummy === true) continue;
        if ((mask & 1) === 0 && hasAnyWritableBuf && isEntryWritableBuf(r)) {
          const wBuf = extractEntryBufferObj(r);
          if (wBuf) {
            for (let g2 = 0; g2 < activeGroupDescs.length; g2 += 1) {
              const desc2 = activeGroupDescs[g2];
              if (!desc2) continue;
              const list2 = Array.isArray(desc2.entries)
                ? desc2.entries
                : Array.isArray(desc2.resources)
                  ? desc2.resources
                  : null;
              if (!list2) continue;
              for (let j = 0; j < list2.length; j += 1) {
                const o = list2[j];
                if (!o || o === r || o.entryUsedDummy === true || o.isDummy === true) continue;
                const oBuf = extractEntryBufferObj(o);
                if (oBuf === wBuf) {
                  mask |= 1;
                  break;
                }
              }
              if ((mask & 1) !== 0) break;
            }
          }
        } else if ((mask & 2) === 0 && hasAnyWritableTex && isEntryWritableTex(r)) {
          const wTex = extractEntryTextureObj(r);
          const wTexId = extractEntryTextureId(r);
          if (wTex || wTexId > 0) {
            for (let g2 = 0; g2 < activeGroupDescs.length; g2 += 1) {
              const desc2 = activeGroupDescs[g2];
              if (!desc2) continue;
              const list2 = Array.isArray(desc2.entries)
                ? desc2.entries
                : Array.isArray(desc2.resources)
                  ? desc2.resources
                  : null;
              if (!list2) continue;
              for (let j = 0; j < list2.length; j += 1) {
                const o = list2[j];
                if (!o || o === r || isEntryAliasDetached(o)) continue;
                const oTex = extractEntryTextureObj(o);
                const oTexId = extractEntryTextureId(o);
                if ((wTex && oTex === wTex) || (wTexId > 0 && oTexId === wTexId)) {
                  mask |= 2;
                  break;
                }
              }
              if ((mask & 2) !== 0) break;
            }
          }
        }
        if (mask === 3) return 3;
      }
    }
    return mask;
  }

  function hasPotentialPassAlias(activeGroupDescs) {
    return detectPotentialPassAliasMask(activeGroupDescs) !== 0;
  }

  function clearDeferredRenderBindGroups(ps) {
    if (!ps) return;
    ps.deferredRenderBindGroupsMask = 0;
    ps.deferredRenderBindGroupFromV2Mask = 0;
    ps.deferredRenderBindGroupIsRemappedMask = 0;
  }

  function clearFrameGroupBindings(ps) {
    if (!ps || !ps.frameGroupIds) return;
    for (let g = 0; g < 4; g += 1) {
      ps.frameGroupIds[g] = 0;
      ps.frameGroupBindGroups[g] = null;
      ps.frameGroupDescs[g] = null;
      ps.frameGroupDynamicOffsets[g] = null;
      ps.frameGroupPassKinds[g] = null;
    }
  }

  function dynamicOffsetsEqual(a, b) {
    const lenA = a && (Array.isArray(a) || ArrayBuffer.isView(a)) ? a.length : 0;
    const lenB = b && (Array.isArray(b) || ArrayBuffer.isView(b)) ? b.length : 0;
    if (lenA !== lenB) return false;
    for (let i = 0; i < lenA; i += 1) {
      if ((a[i] >>> 0) !== (b[i] >>> 0)) return false;
    }
    return true;
  }

  function isLikelySamplerResource(processor, res) {
    if (!res || typeof res !== 'object') return false;
    if (res.kind === 'GPUSampler') return true;
    if (res.desc && ('magFilter' in res.desc || 'compare' in res.desc || 'addressModeU' in res.desc)) {
      return true;
    }
    if (processor && processor.samplers && processor.samplers.size > 0) {
      for (const s of processor.samplers.values()) {
        if (s === res) return true;
      }
    }
    return false;
  }

  function resolveV1TextureViewOwner(processor, viewRes, outPair) {
    outPair.texObj = null;
    outPair.texId = 0;
    if (!viewRes || typeof viewRes !== 'object') return false;
    const ownerTex =
      (viewRes.texture && typeof viewRes.texture === 'object' && viewRes.texture) ||
      (viewRes._wgpuOwnerTexture && typeof viewRes._wgpuOwnerTexture === 'object' && viewRes._wgpuOwnerTexture) ||
      null;
    if (ownerTex) {
      outPair.texObj = ownerTex;
      if (Number.isInteger(viewRes.textureId) && viewRes.textureId > 0) {
        outPair.texId = viewRes.textureId;
      }
      return true;
    }
    if (processor && processor.textureViews && processor.textureViews.size > 0) {
      for (const [tid, v] of processor.textureViews.entries()) {
        if (v === viewRes) {
          outPair.texId = tid;
          outPair.texObj = processor.textures ? processor.textures.get(tid) || null : null;
          return true;
        }
      }
    }
    return false;
  }

  const _scratchV1TexOwner = { texObj: null, texId: 0 };

  // Zero-alloc WebGPU render-pass safety check: returns true ONLY when emitting pass.setBindGroup
  // immediately is provably incapable of causing any render-pass usage conflict (strictly read-only
  // bind group, no prior writes or pending deferred groups on this pass, no STORAGE_BINDING texture,
  // and no overlap with any active render-pass attachment). All other render-pass bind groups are
  // deferred until executePresentRenderDraw strictly after _prepareRenderDrawPassSyncAndAliases.
  function canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId = 0) {
    if (!ps) return false;
    if (ps.deferredRenderBindGroupsMask !== 0) return false;
    if (
      (ps.renderPassWriteTex && ps.renderPassWriteTex.size > 0) ||
      (ps.renderPassWriteBuf && ps.renderPassWriteBuf.size > 0)
    ) {
      return false;
    }
    const activeAtts = ps.activeRenderPassAttachments;
    const hasAtts = Boolean(activeAtts && activeAtts.length > 0);
    const texMap = processor && processor.textures ? processor.textures : null;
    const rsExt =
      processor && typeof processor._getRenderStateExtension === 'function'
        ? processor._getRenderStateExtension()
        : null;
    const texMetaMap = (rsExt && rsExt.textureMeta) || (processor && processor._textureMeta) || null;
    if (!effectiveDesc) {
      const v1Meta =
        bindGroupId > 0 && processor && processor._bindGroupMeta
          ? processor._bindGroupMeta.get(bindGroupId) || null
          : null;
      if (!v1Meta || !Array.isArray(v1Meta.entries)) return false;
      const entries = v1Meta.entries;
      for (let i = 0; i < entries.length; i += 1) {
        const e = entries[i];
        if (!e || !e.resource) continue;
        const res = e.resource;
        if (res.buffer && typeof res.buffer === 'object') {
          const buf = res.buffer;
          const bUsage =
            typeof buf.usage === 'number'
              ? buf.usage
              : buf.desc && typeof buf.desc.usage === 'number'
                ? buf.desc.usage
                : null;
          if (bUsage !== null && (bUsage & 0x80) !== 0 && (bUsage & 0x40) === 0) {
            return false;
          }
          continue;
        }
        if (isLikelySamplerResource(processor, res)) {
          continue;
        }
        if (resolveV1TextureViewOwner(processor, res, _scratchV1TexOwner)) {
          const texObj = _scratchV1TexOwner.texObj;
          const texId = _scratchV1TexOwner.texId;
          const tm = texId > 0 && texMetaMap ? texMetaMap.get(texId) || null : null;
          const usage =
            texObj && typeof texObj.usage === 'number'
              ? texObj.usage
              : texObj && texObj.desc && typeof texObj.desc.usage === 'number'
                ? texObj.desc.usage
                : tm && typeof tm.usage === 'number'
                  ? tm.usage
                  : null;
          _scratchV1TexOwner.texObj = null;
          _scratchV1TexOwner.texId = 0;
          if (usage === null || (usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0) {
            return false;
          }
          if (hasAtts) {
            for (let a = 0; a < activeAtts.length; a += 1) {
              const att = activeAtts[a];
              if (!att) continue;
              if (
                (texObj && att.texture && texObj === att.texture) ||
                (texId > 0 && att.textureId > 0 && texId === att.textureId)
              ) {
                return false;
              }
            }
          }
          continue;
        }
        return false;
      }
      return true;
    }
    if (effectiveDesc.hasWritableTexture !== false || effectiveDesc.hasWritableBuffer !== false) {
      return false;
    }
    const list = Array.isArray(effectiveDesc.entries)
      ? effectiveDesc.entries
      : Array.isArray(effectiveDesc.resources)
        ? effectiveDesc.resources
        : null;
    if (!list) return false;
    for (let i = 0; i < list.length; i += 1) {
      const e = list[i];
      if (!e || e.entryUsedDummy === true || e.isDummy === true) continue;
      if (isEntryWritableTex(e) || isEntryWritableBuf(e)) return false;
      if (e.isTwinView !== true) {
        let texId = extractEntryTextureId(e);
        let texObj = extractEntryTextureObj(e);
        if (!texObj && texId > 0 && texMap) {
          texObj = texMap.get(texId) || null;
        }
        const isTextureEntry = Boolean(
          texObj ||
            texId > 0 ||
            e.isSampledTexture === true ||
            e.isWritableTexture === true ||
            e.type === 'texture' ||
            e.type === 'sampled-texture' ||
            e.type === 'storage-texture' ||
            e.type === 'read-only-storage-texture' ||
            e.kind === 'texture' ||
            e.kind === 'storage-texture' ||
            e.texture ||
            e.textureObj
        );
        if (isTextureEntry) {
          if (!texObj && texId === 0) {
            const viewCand = e.boundResource || e.resource || null;
            if (viewCand && resolveV1TextureViewOwner(processor, viewCand, _scratchV1TexOwner)) {
              texObj = _scratchV1TexOwner.texObj;
              texId = _scratchV1TexOwner.texId;
              _scratchV1TexOwner.texObj = null;
              _scratchV1TexOwner.texId = 0;
            }
            if (!texObj && texId === 0) {
              return false;
            }
          }
          const tm = e.textureMeta || (texId > 0 && texMetaMap ? texMetaMap.get(texId) || null : null);
          const usage =
            texObj && typeof texObj.usage === 'number'
              ? texObj.usage
              : texObj && texObj.desc && typeof texObj.desc.usage === 'number'
                ? texObj.desc.usage
                : tm && typeof tm.usage === 'number'
                  ? tm.usage
                  : null;
          if (usage === null || (usage & GPU_TEXTURE_USAGE_STORAGE_BINDING) !== 0) {
            return false;
          }
          if (hasAtts) {
            for (let a = 0; a < activeAtts.length; a += 1) {
              const att = activeAtts[a];
              if (!att) continue;
              if (
                (texObj && att.texture && texObj === att.texture) ||
                (texId > 0 && att.textureId > 0 && texId === att.textureId)
              ) {
                return false;
              }
            }
          }
        }
      }
    }
    return true;
  }

  function recordSingleBindGroupReadUsages(processor, ps, desc, bindGroupId = 0) {
    if (!ps) return;
    const readTex = ps.renderPassReadTex || (ps.renderPassReadTex = new Set());
    const readBuf = ps.renderPassReadBuf || (ps.renderPassReadBuf = new Set());
    if (!desc) {
      const v1Meta =
        bindGroupId > 0 && processor && processor._bindGroupMeta
          ? processor._bindGroupMeta.get(bindGroupId) || null
          : null;
      if (!v1Meta || !Array.isArray(v1Meta.entries)) return;
      const entries = v1Meta.entries;
      for (let i = 0; i < entries.length; i += 1) {
        const e = entries[i];
        if (!e || !e.resource) continue;
        if (e.resource.buffer && typeof e.resource.buffer === 'object') {
          readBuf.add(e.resource.buffer);
        } else if (resolveV1TextureViewOwner(processor, e.resource, _scratchV1TexOwner)) {
          if (_scratchV1TexOwner.texObj) readTex.add(_scratchV1TexOwner.texObj);
          if (_scratchV1TexOwner.texId > 0) readTex.add(_scratchV1TexOwner.texId);
          _scratchV1TexOwner.texObj = null;
          _scratchV1TexOwner.texId = 0;
        }
      }
      return;
    }
    const list = Array.isArray(desc.entries)
      ? desc.entries
      : Array.isArray(desc.resources)
        ? desc.resources
        : null;
    if (!list) return;
    const texMap = processor && processor.textures ? processor.textures : null;
    for (let i = 0; i < list.length; i += 1) {
      const e = list[i];
      if (!e || e.entryUsedDummy === true || e.isDummy === true) continue;
      if (e.isTwinView !== true) {
        const texId = extractEntryTextureId(e);
        let texObj = extractEntryTextureObj(e);
        if (!texObj && texId > 0 && texMap) {
          texObj = texMap.get(texId) || null;
        }
        if ((texObj || texId > 0) && isEntryReadTex(e, true)) {
          if (texObj) readTex.add(texObj);
          if (texId > 0) readTex.add(texId);
        }
      }
      const bufObj = extractEntryBufferObj(e);
      if (bufObj && isEntryReadBuf(e, true)) {
        readBuf.add(bufObj);
      }
    }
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

  function getRemappedBgForSlot(remappedBindGroups, slot) {
    if (!remappedBindGroups) return null;
    if (remappedBindGroups instanceof Map) {
      return remappedBindGroups.get(slot) || null;
    }
    if (Array.isArray(remappedBindGroups)) {
      return remappedBindGroups[slot] || null;
    }
    if (typeof remappedBindGroups === 'object') {
      return remappedBindGroups[slot] || null;
    }
    return null;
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

  function isSwapchainBeginRenderPass(cmd) {
    if (!cmd) return false;
    if (cmd._targetIsSwapchain === true) return true;
    const decoded = cmd._decoded;
    if (decoded && Array.isArray(decoded.colors)) {
      for (let j = 0; j < decoded.colors.length; j += 1) {
        const c = decoded.colors[j];
        if (c && c.textureId === SWAPCHAIN_TEX_ID) return true;
      }
    }
    return false;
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
    }

    _canReusePassDescScratch(encoder) {
      if (this._reusePassDescScratch) return true;
      if (!encoder || typeof encoder !== 'object') return false;
      if (encoder._noRetainPassDescriptor === true) return true;
      return typeof GPUCommandEncoder !== 'undefined' && encoder instanceof GPUCommandEncoder;
    }

    _resolveActivePassTargetSize(processor, pass, out) {
      if (!processor) return null;
      const rsExt =
        typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : processor.extension || null;
      if (rsExt && rsExt._activePass !== null && rsExt._activePass === pass) {
        const ts = rsExt._activePassTargetSize;
        if (
          ts &&
          typeof ts.width === 'number' &&
          typeof ts.height === 'number' &&
          Number.isFinite(ts.width) &&
          Number.isFinite(ts.height) &&
          ts.width >= 1 &&
          ts.height >= 1
        ) {
          out.width = Math.floor(ts.width);
          out.height = Math.floor(ts.height);
          return out;
        }
      }
      const ps = processor._presentState;
      if (ps) {
        const tex = ps.swapchainTexture;
        if (
          tex &&
          typeof tex.width === 'number' &&
          typeof tex.height === 'number' &&
          Number.isFinite(tex.width) &&
          Number.isFinite(tex.height) &&
          tex.width >= 1 &&
          tex.height >= 1
        ) {
          out.width = Math.floor(tex.width);
          out.height = Math.floor(tex.height);
          return out;
        }
        const sw = ps.activeSwapchain;
        if (
          sw &&
          typeof sw.width === 'number' &&
          typeof sw.height === 'number' &&
          Number.isFinite(sw.width) &&
          Number.isFinite(sw.height) &&
          sw.width >= 1 &&
          sw.height >= 1
        ) {
          out.width = Math.floor(sw.width);
          out.height = Math.floor(sw.height);
          return out;
        }
      }
      if (
        typeof processor._viewportWidth === 'number' &&
        typeof processor._viewportHeight === 'number' &&
        Number.isFinite(processor._viewportWidth) &&
        Number.isFinite(processor._viewportHeight) &&
        processor._viewportWidth >= 1 &&
        processor._viewportHeight >= 1
      ) {
        out.width = Math.floor(processor._viewportWidth);
        out.height = Math.floor(processor._viewportHeight);
        return out;
      }
      const canvas = processor.ctx && processor.ctx.canvas ? processor.ctx.canvas : processor.canvas;
      if (
        canvas &&
        typeof canvas.width === 'number' &&
        typeof canvas.height === 'number' &&
        Number.isFinite(canvas.width) &&
        Number.isFinite(canvas.height) &&
        canvas.width >= 1 &&
        canvas.height >= 1
      ) {
        out.width = Math.floor(canvas.width);
        out.height = Math.floor(canvas.height);
        return out;
      }
      return null;
    }

    _getDummyViewCacheForDevice(device) {
      if (!device || typeof device !== 'object') return null;
      let cache = this._dummyViewCachesByDevice.get(device);
      if (cache !== undefined) {
        return cache;
      }
      const guards = resolveLayoutGuards();
      if (!guards || typeof guards.createDummyTextureViewCache !== 'function') {
        return null;
      }
      cache = guards.createDummyTextureViewCache({ device, maxEntries: 64 });
      this._dummyViewCachesByDevice.set(device, cache);
      return cache;
    }

    /**
     * Guard a texture/view candidate against `layoutEntry` (`viewDimension` + `sampleType`),
     * coercing compatible 2D-family slices or substituting a cached dimension- and sampleType-
     * matched dummy view on unfixable mismatch (#2401 parity). Zero-alloc on hot paths.
     */
    guardTextureViewForLayoutEntry(processor, textureOrMeta, viewDesc, layoutEntry) {
      const device = processor && processor.device ? processor.device : null;
      const guards = resolveLayoutGuards();
      if (!guards || typeof guards.evaluateTextureBindingCompatibility !== 'function') {
        if (textureOrMeta && typeof textureOrMeta.createView === 'function') {
          return viewDesc ? textureOrMeta.createView(viewDesc) : textureOrMeta.createView();
        }
        return textureOrMeta || null;
      }

      const compat = guards.evaluateTextureBindingCompatibility(
        textureOrMeta,
        viewDesc,
        layoutEntry,
        device,
        this._scratchTexCompat
      );

      if (compat.useDummy) {
        if (typeof guards.recordViewDimUnfixable === 'function') {
          guards.recordViewDimUnfixable(this._viewDimGuardTracker, compat.mismatchKind);
        } else {
          this._viewDimGuardTracker.viewDimDummySubstitutions += 1;
        }
        if (compat.sampleTypeCompatible === false) {
          this._viewDimGuardTracker.sampleTypeDummySubstitutions += 1;
        }
        const cache = this._getDummyViewCacheForDevice(device);
        return cache ? cache.getOrCreateViewForEntry(layoutEntry) : null;
      }

      const texObj = textureOrMeta && textureOrMeta.texObj ? textureOrMeta.texObj : textureOrMeta;
      const texMeta = textureOrMeta && textureOrMeta.texMeta ? textureOrMeta.texMeta : null;
      const texFormat =
        (texObj && typeof texObj.format === 'string' && texObj.format) ||
        (texMeta && typeof texMeta.format === 'string' && texMeta.format) ||
        (texObj && texObj.desc && typeof texObj.desc.format === 'string' && texObj.desc.format) ||
        null;
      const needsCombinedAspect = Boolean(
        texFormat &&
          COMBINED_DEPTH_STENCIL_FORMATS.has(texFormat) &&
          (!viewDesc || !viewDesc.aspect || viewDesc.aspect === 'all')
      );
      const forcedAspect = needsCombinedAspect
        ? layoutEntry && layoutEntry.texture && layoutEntry.texture.sampleType === 'uint'
          ? 'stencil-only'
          : 'depth-only'
        : null;

      if (compat.fit === guards.VIEW_FIT.COERCED && texObj && typeof texObj.createView === 'function') {
        let coercedDesc;
        const effDim = compat.coercedDimension || (viewDesc && viewDesc.dimension) || '2d';
        const is3D = effDim === '3d';
        if (
          forcedAspect !== null ||
          (viewDesc &&
            typeof viewDesc === 'object' &&
            (viewDesc.format !== undefined ||
              viewDesc.aspect !== undefined ||
              viewDesc.baseMipLevel !== undefined ||
              viewDesc.mipLevelCount !== undefined ||
              viewDesc.usage !== undefined))
        ) {
          coercedDesc = {
            ...(viewDesc || {}),
            dimension: effDim,
          };
          if (forcedAspect !== null) {
            coercedDesc.aspect = forcedAspect;
          }
          if (is3D) {
            coercedDesc.baseArrayLayer = 0;
            delete coercedDesc.arrayLayerCount;
          } else {
            if (compat.coercedBaseArrayLayer !== null) {
              coercedDesc.baseArrayLayer = compat.coercedBaseArrayLayer;
            }
            if (compat.coercedArrayLayerCount !== null) {
              coercedDesc.arrayLayerCount = compat.coercedArrayLayerCount;
            }
          }
        } else {
          coercedDesc = this._scratchCoercedViewDesc;
          coercedDesc.dimension = effDim;
          coercedDesc.baseArrayLayer = is3D
            ? 0
            : compat.coercedBaseArrayLayer !== null
              ? compat.coercedBaseArrayLayer
              : 0;
          coercedDesc.arrayLayerCount = is3D
            ? undefined
            : compat.coercedArrayLayerCount !== null
              ? compat.coercedArrayLayerCount
              : undefined;
        }
        try {
          const view = texObj.createView(coercedDesc);
          if (view) {
            this._viewDimGuardTracker.viewDimCoercions += 1;
            return view;
          }
        } catch (_err) {
          // Fall through to cached dummy view.
        }
        if (typeof guards.recordViewDimUnfixable === 'function') {
          guards.recordViewDimUnfixable(
            this._viewDimGuardTracker,
            `${compat.sourceViewDim}->${compat.targetViewDim}`
          );
        }
        const cache = this._getDummyViewCacheForDevice(device);
        return cache ? cache.getOrCreateViewForEntry(layoutEntry) : null;
      }

      if (texObj && typeof texObj.createView === 'function') {
        try {
          if (forcedAspect !== null) {
            if (!viewDesc || typeof viewDesc !== 'object') {
              return texObj.createView(
                forcedAspect === 'stencil-only' ? FORCED_ASPECT_STENCIL_ONLY : FORCED_ASPECT_DEPTH_ONLY
              );
            }
            const aspectDesc = { aspect: forcedAspect };
            if (viewDesc.label !== undefined) aspectDesc.label = viewDesc.label;
            if (viewDesc.format !== undefined) aspectDesc.format = viewDesc.format;
            if (viewDesc.dimension !== undefined) aspectDesc.dimension = viewDesc.dimension;
            if (viewDesc.baseMipLevel !== undefined) aspectDesc.baseMipLevel = viewDesc.baseMipLevel;
            if (viewDesc.mipLevelCount !== undefined) aspectDesc.mipLevelCount = viewDesc.mipLevelCount;
            if (viewDesc.baseArrayLayer !== undefined) aspectDesc.baseArrayLayer = viewDesc.baseArrayLayer;
            if (viewDesc.arrayLayerCount !== undefined) aspectDesc.arrayLayerCount = viewDesc.arrayLayerCount;
            if (viewDesc.usage !== undefined) aspectDesc.usage = viewDesc.usage;
            return texObj.createView(aspectDesc);
          }
          return viewDesc ? texObj.createView(viewDesc) : texObj.createView();
        } catch (_err) {
          const cache = this._getDummyViewCacheForDevice(device);
          return cache ? cache.getOrCreateViewForEntry(layoutEntry) : null;
        }
      }
      return texObj || null;
    }

    invalidateDeviceGuards(processorOrDevice) {
      const device =
        processorOrDevice && processorOrDevice.device
          ? processorOrDevice.device
          : processorOrDevice;
      if (device && typeof device === 'object') {
        const cache = this._dummyViewCachesByDevice.get(device);
        if (cache) {
          try {
            cache.destroy();
          } catch (_) {
            // Ignore teardown errors on a lost/mock device.
          }
          this._dummyViewCachesByDevice.delete(device);
        }
      }
    }

    reset(processor) {
      this._scratchSwapchainAttachment.view = null;
      this._scratchSwapchainAttachment.clearValue = undefined;
      this._scratchSwapchainPassDesc.timestampWrites = undefined;
      this._scratchComputePassDesc.timestampWrites = undefined;
      for (let i = 0; i < this._batchSlicePool.length; i += 1) {
        this._batchSlicePool[i].view = null;
      }
      this._computePassHasPipeline = false;
      this._inCoalescedPresent = false;
      this._everSawSetVertexBuffer = false;
      this._clearCoalescePrePassState();
      if (!processor || typeof processor !== 'object') {
        return;
      }
      const ps = processor._presentState;
      if (ps) {
        ps.encoder = null;
        ps.activeSwapchain = null;
        ps.swapchainTexture = null;
        ps.swapchainView = null;
        ps.activePass = null;
        ps.activePassKind = null;
        ps.renderPassOpened = false;
        ps.renderPassIdx = 0;
        ps.computePassIdx = 0;
        ps.activePipelineId = null;
        ps.activePipeline = null;
        ps.activePipelineMeta = null;
        ps.group0Entry = null;
        ps.activeComputePipelineId = null;
        ps.activeComputePipeline = null;
        ps.computePassHasPipeline = false;
        ps.specializedActiveKey = null;
        ps.cachedFrameSummary = null;
        ps.overLimitGroupsMask = 0;
        ps.activePassFormats = null;
        ps.activeRenderPassDesc = null;
        ps.activeRenderPassIsSwapchain = false;
        clearActiveRenderPassAttachments(ps);
        clearRenderPassReloadScratch(ps);
        clearRenderPassUsageTracking(ps);
        ps.activePipelinePassPending = false;
        ps.activePipelinePassIncompatible = false;
        ps.activePipelinePassFormatsChecked = null;
        ps.pendingPostPassMerges = null;
        ps.pendingAliasRemappedBindGroups = null;
        ps.pendingAliasRemappedDynamicOffsets = null;
        ps.aliasResolvedGen = -1;
        ps.bindGroupStateGen = 0;
        ps.autoLayoutBoundGroupsMask = 0;
        clearDeferredRenderBindGroups(ps);
        if (ps.activeGroupDescs) {
          for (let g = 0; g < 4; g += 1) {
            ps.activeGroupDescs[g] = null;
            if (ps.activeAliasGroupDescs) ps.activeAliasGroupDescs[g] = null;
            ps.activeGroupIds[g] = 0;
            ps.activeGroupBindGroups[g] = null;
            ps.activeGroupDynamicOffsets[g] = null;
          }
        }
        clearFrameGroupBindings(ps);
      }
      const pc = processor._passControl;
      if (pc) {
        pc.encoder = null;
        pc.swapchainTexture = null;
        pc.swapchainView = null;
      }
      if (processor._activePassState) {
        this.resetActivePassState(processor);
      }
      if (processor._boundBindGroups || processor._boundVertexBuffers) {
        this.clearPresentPassBindings(processor);
      }
      if (processor._boundBindGroupSlots && processor._boundBindGroupSlots.size > 0) {
        for (const entry of processor._boundBindGroupSlots.values()) {
          if (entry) {
            entry.bindGroup = null;
            entry.meta = null;
            entry.entries = null;
            entry.desc = null;
          }
        }
      }
      if (processor._boundVertexBufferSlots && processor._boundVertexBufferSlots.size > 0) {
        for (const entry of processor._boundVertexBufferSlots.values()) {
          if (entry) {
            entry.buffer = null;
          }
        }
      }
      if (Array.isArray(processor._passCommandPool)) {
        this.clearPassCommands(processor);
      }
    }

    onDeviceLost(processorOrDevice) {
      if (
        (this._midFrameSubmitChunks > 0 || this._computePassChunkSplits > 0) &&
        typeof console !== 'undefined' &&
        typeof console.warn === 'function'
      ) {
        try {
          console.warn(
            `[wgpu_pass_dispatch] device lost telemetry: midFrameSubmitChunks=${this._midFrameSubmitChunks}, computePassChunkSplits=${this._computePassChunkSplits}`
          );
        } catch (_) {
          // Ignore logging errors during device loss.
        }
      }
      if (this._indirectArgsScratchBuffer) {
        try {
          if (typeof this._indirectArgsScratchBuffer.destroy === 'function') {
            this._indirectArgsScratchBuffer.destroy();
          }
        } catch (_) {
          // Ignore destroy errors during device loss / teardown.
        }
        this._indirectArgsScratchBuffer = null;
        this._indirectArgsScratchDevice = null;
      }
      this.invalidateDeviceGuards(processorOrDevice);
      const isProcessor = Boolean(
        processorOrDevice &&
          typeof processorOrDevice === 'object' &&
          (processorOrDevice._presentState ||
            processorOrDevice._activePassState ||
            Array.isArray(processorOrDevice._passCommandPool))
      );
      if (!isProcessor) {
        this.reset(null);
        return;
      }
      const processor = processorOrDevice;
      this.reset(processor);
      processor._pendingEncoder = null;
      processor._hasPendingUploadCommands = false;
      processor._hasPendingGpuDetile = false;
      processor._cachedCmdBuffer = null;
      processor._cachedCmdView = null;
      if (
        processor._passAliasResolver &&
        typeof processor._passAliasResolver.onDeviceLost === 'function'
      ) {
        try {
          processor._passAliasResolver.onDeviceLost();
        } catch (_) {
          // Device-lost cleanup must never throw.
        }
      }
      let ext = processor.extension;
      while (ext) {
        try {
          if (typeof ext.onDeviceLost === 'function') {
            ext.onDeviceLost();
          } else if (typeof ext.reset === 'function') {
            ext.reset();
          }
        } catch (_) {
          // Device-lost cleanup must never throw.
        }
        ext = ext.next || null;
      }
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

    _validateIndirectForPass(processor, kind, opName, bufferId, offset, isRender) {
      const buffer = processor.buffers.get(bufferId);
      if (!buffer) {
        this._indirectValidationSkips += 1;
        if (isRender) {
          processor._skippedDrawCount += 1;
          if (processor._diagnosticsTracker && processor._presentState) {
            processor._diagnosticsTracker.recordDraw(processor._presentState.activePipelineId, true, 0);
          }
        }
        processor._recordOpValidationError(opName, `indirect buffer ${bufferId} not found`);
        return null;
      }
      const bufMeta = processor._bufferMeta ? processor._bufferMeta.get(bufferId) || null : null;
      const check = validateIndirectBufferCommand(
        kind,
        buffer,
        offset,
        bufMeta,
        this._scratchIndirectCheck
      );
      if (!check.valid) {
        this._indirectValidationSkips += 1;
        if (isRender) {
          processor._skippedDrawCount += 1;
          if (processor._diagnosticsTracker && processor._presentState) {
            processor._diagnosticsTracker.recordDraw(processor._presentState.activePipelineId, true, 0);
          }
        }
        let detail;
        if (check.reason === 'missing-or-destroyed') {
          detail = `indirect buffer ${bufferId} is destroyed`;
        } else if (check.reason === 'missing-indirect-usage') {
          detail = `indirect buffer ${bufferId} lacks GPUBufferUsage.INDIRECT (usage=0x${(check.usage >>> 0).toString(16)})`;
        } else if (check.reason === 'unaligned-or-invalid-offset') {
          detail = `indirect buffer ${bufferId} offset ${offset} is not a 4-byte-aligned non-negative integer`;
        } else {
          detail = `indirect buffer ${bufferId} range [${offset}, ${offset + check.requiredBytes}) exceeds buffer size ${check.bufferSize}`;
        }
        processor._recordOpValidationError(opName, detail);
        return null;
      }
      return buffer;
    }

    acquirePassCommand(processor, type) {
      const idx = processor._passCommandPoolUsed;
      processor._passCommandPoolUsed = idx + 1;
      let slot;
      if (idx < processor._passCommandPool.length) {
        slot = processor._passCommandPool[idx];
      } else {
        slot = createPassCommandSlot();
        processor._passCommandPool.push(slot);
      }
      slot.type = type;
      slot._wgpuMeta = null;
      return slot;
    }

    acquireSetBindGroup2Meta(processor, groupIndex, bindGroupId) {
      const idx = processor._setBindGroup2MetaPoolUsed;
      processor._setBindGroup2MetaPoolUsed = idx + 1;
      let meta;
      if (idx < processor._setBindGroup2MetaPool.length) {
        meta = processor._setBindGroup2MetaPool[idx];
        meta.groupIndex = groupIndex;
        meta.bindGroupId = bindGroupId;
      } else {
        meta = { kind: 'setBindGroup2', groupIndex, bindGroupId };
        processor._setBindGroup2MetaPool.push(meta);
      }
      return meta;
    }

    clearPassCommands(processor) {
      const used = processor._passCommandPoolUsed;
      const pool = processor._passCommandPool;
      for (let i = 0; i < used; i += 1) {
        const slot = pool[i];
        slot.pipeline = null;
        slot.bindGroup = null;
        slot.dynamicOffsets = null;
        slot.size = undefined;
        slot._wgpuMeta = null;
      }
      processor._passCommandPoolUsed = 0;
      processor._setBindGroup2MetaPoolUsed = 0;
      if (pool.length > MAX_PASS_COMMAND_POOL_SIZE) {
        pool.length = MAX_PASS_COMMAND_POOL_SIZE;
      }
      if (processor._setBindGroup2MetaPool.length > MAX_PASS_COMMAND_POOL_SIZE) {
        processor._setBindGroup2MetaPool.length = MAX_PASS_COMMAND_POOL_SIZE;
      }
      processor._reusablePassCommands.length = 0;
      if (processor._passCommands !== processor._reusablePassCommands) {
        if (Array.isArray(processor._passCommands)) {
          processor._passCommands.length = 0;
        }
        processor._passCommands = processor._reusablePassCommands;
      }
      let ext = processor.extension;
      while (ext) {
        if (typeof ext._releaseFramePools === 'function') {
          ext._releaseFramePools();
        }
        ext = ext.next || null;
      }
    }

    getCachedDataView(processor, buffer) {
      if (processor._cachedCmdBuffer === buffer && processor._cachedCmdView !== null) {
        return processor._cachedCmdView;
      }
      const view = new DataView(buffer);
      processor._cachedCmdBuffer = buffer;
      processor._cachedCmdView = view;
      return view;
    }

    resetFrameState(processor) {
      processor._earlyFlushedThisFrame = false;
      processor._readbackFlushWanted = false;
      processor._clearColor = DEFAULT_CLEAR_COLOR;
      if (
        processor._resourceOps &&
        typeof processor._resourceOps.clearQueuedCopyTextures === 'function'
      ) {
        processor._resourceOps.clearQueuedCopyTextures();
      }
      processor._clearPassCommands();
      processor._resetPerFrameDrawCounters();
      if (flushSubmitLifetimeGuard !== null) flushSubmitLifetimeGuard(processor);
    }

    ensurePendingEncoder(processor) {
      if (!processor._pendingEncoder && processor.device && typeof processor.device.createCommandEncoder === 'function') {
        processor._pendingEncoder = processor.device.createCommandEncoder();
        processor._hasPendingUploadCommands = false;
      }
      return processor._pendingEncoder;
    }

    advanceUniformRingForFrame(processor, frameIndex) {
      if (!processor.uniformRing || processor.uniformRing._destroyed) {
        return false;
      }
      if (processor._uniformRingFrameIndex === frameIndex) {
        return false;
      }
      if (typeof processor.uniformRing.advanceFrame === 'function') {
        try {
          processor.uniformRing.advanceFrame(frameIndex);
          processor._uniformRingFrameIndex = frameIndex;
          return true;
        } catch (_) {
          return false;
        }
      }
      if (typeof processor.uniformRing.beginFrame === 'function') {
        try {
          processor.uniformRing.beginFrame(frameIndex);
          processor._uniformRingFrameIndex = frameIndex;
          return true;
        } catch (_) {
          return false;
        }
      }
      return false;
    }

    beginSubsystemsForFrame(processor, frameIndex) {
      processor._frameStartMs = processor._getNowMs();
      if (ensureSubmitLifetimeGuard !== null) ensureSubmitLifetimeGuard(processor);
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.beginFrame === 'function'
      ) {
        processor.stagingPool.beginFrame(frameIndex);
      }
      processor._advanceUniformRingForFrame(frameIndex);
      if (
        processor.passTimer &&
        !processor.passTimer.isDestroyed &&
        typeof processor.passTimer.beginFrame === 'function'
      ) {
        processor.passTimer.beginFrame();
      }
      if (
        processor.gpuRecorder &&
        typeof processor.gpuRecorder.isSpikeTriggerEnabled === 'function' &&
        processor.gpuRecorder.isSpikeTriggerEnabled() &&
        typeof processor.gpuRecorder.beginFrame === 'function'
      ) {
        try {
          processor.gpuRecorder.beginFrame();
        } catch (_) {
          // Recorder telemetry must never break frame begin.
        }
      }
      if (
        processor.resourceRegistry &&
        typeof processor.resourceRegistry.beginFrame === 'function'
      ) {
        const current =
          typeof processor.resourceRegistry.getStats === 'function'
            ? processor.resourceRegistry.getStats().currentFrame
            : 0;
        const targetFrame = Math.max(frameIndex, current);
        processor.resourceRegistry.beginFrame(targetFrame);
      }
      if (
        processor.resourceTable &&
        !processor.resourceTable._destroyed &&
        typeof processor.resourceTable.beginFrame === 'function'
      ) {
        try {
          processor.resourceTable.beginFrame();
        } catch (_) {
          // ResourceTable beginFrame errors must not break frame begin.
        }
      }
      if (
        processor.drawExecutor &&
        typeof processor.drawExecutor.beginFrame === 'function'
      ) {
        processor.drawExecutor.beginFrame();
      }
      processor._resetPerFrameDrawCounters();
      processor._frameBegunForIndex = frameIndex;
    }

    ensureFrameBegun(processor) {
      if (processor._frameBegunForIndex !== processor.frameCount) {
        processor._beginSubsystemsForFrame(processor.frameCount);
      }
    }

    endSubsystemsForFrame(processor, workDoneFence = null, frameHints = null) {
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.endFrame === 'function'
      ) {
        processor.stagingPool.endFrame();
      }
      if (
        processor.uniformRing &&
        !processor.uniformRing._destroyed &&
        typeof processor.uniformRing.endFrame === 'function'
      ) {
        try {
          if (workDoneFence && typeof workDoneFence.then === 'function') {
            processor._uniformRingEndFrameOptsScratch.fence = workDoneFence;
            processor.uniformRing.endFrame(processor._uniformRingEndFrameOptsScratch);
            processor._uniformRingEndFrameOptsScratch.fence = null;
          } else {
            processor.uniformRing.endFrame();
          }
        } catch (_) {
          processor._uniformRingEndFrameOptsScratch.fence = null;
          // UniformRing endFrame errors must not break presentation.
        }
      }
      if (
        processor.resourceRegistry &&
        typeof processor.resourceRegistry.endFrame === 'function'
      ) {
        processor.resourceRegistry.endFrame(workDoneFence);
      }
      if (
        processor.resourceTable &&
        !processor.resourceTable._destroyed &&
        typeof processor.resourceTable.endFrame === 'function'
      ) {
        try {
          processor.resourceTable.endFrame(processor.device ? processor.device.queue : undefined);
        } catch (_) {
          // ResourceTable endFrame errors must not break presentation.
        }
      }
      if (
        processor.rtPool &&
        !processor.rtPool.isDestroyed &&
        typeof processor.rtPool.endFrame === 'function'
      ) {
        processor.rtPool.endFrame();
      }
      const hints = frameHints && typeof frameHints === 'object' ? frameHints : null;
      if (hints && (hints.sceneTransition || hints.resolutionChanged)) {
        processor.trimTransientMemory({ maxIdleFrames: processor._oversizedRtReclaimIdleFrames });
      } else if (
        processor.rtPool &&
        !processor.rtPool.isDestroyed &&
        typeof processor.rtPool.reclaimOversizedIdle === 'function'
      ) {
        const shouldReclaim = Boolean(
          (hints && hints.isIdleFrame) ||
            (processor.frameCount > 0 &&
              processor.frameCount % processor._oversizedRtReclaimIntervalFrames === 0)
        );
        if (shouldReclaim) {
          processor.reclaimOversizedRenderTargets(processor._oversizedRtReclaimIdleFrames);
        }
      }
      if (
        processor._passAliasResolver &&
        typeof processor._passAliasResolver.endFrame === 'function'
      ) {
        try {
          processor._passAliasResolver.endFrame();
        } catch (_) {
          // PassAliasResolver endFrame errors must not break presentation.
        }
      }
      processor._frameBegunForIndex = -1;
    }

    /**
     * Return a work-done fence for the most recent submission, or null when the queue fence is
     * unavailable. The returned promise never rejects: a torn-down/lost GPU instance
     * (`OperationError: A valid external Instance reference no longer exists.`) either throws
     * synchronously or rejects the fence, and both are recorded as a sanitized validation event
     * instead of escaping as an uncaught worker exception or unhandled rejection.
     *
     * @returns {Promise<void> | null}
     */
    getWorkDoneFence(processor) {
      let queue = null;
      try {
        queue = processor.device ? processor.device.queue : null;
      } catch (err) {
        processor._noteWorkDoneFenceFailure(err);
        return null;
      }
      if (!queue || typeof queue.onSubmittedWorkDone !== 'function') {
        return null;
      }
      let fence;
      try {
        fence = queue.onSubmittedWorkDone();
      } catch (err) {
        processor._noteWorkDoneFenceFailure(err);
        return null;
      }
      if (!fence || typeof fence.then !== 'function') {
        return null;
      }
      try {
        return Promise.resolve(fence).then(
          processor._onWorkDoneFenceResolved,
          processor._onWorkDoneFenceRejected
        );
      } catch (err) {
        processor._noteWorkDoneFenceFailure(err);
        return null;
      }
    }

    /**
     * Record a failed/rejected `onSubmittedWorkDone()` fence once per processor lifetime as a
     * sanitized validation event; subsequent failures only bump the counter.
     *
     * @param {unknown} err
     */
    noteWorkDoneFenceFailure(processor, err) {
      processor._workDoneFenceFailures += 1;
      if (processor._destroyed) {
        return;
      }
      // W100: a torn-down instance / lost device on the fence path triggers recovery.
      processor._maybeSignalDeviceLostFromError(err, 'work-done-fence');
      if (processor._workDoneFenceFailures !== 1) {
        return;
      }
      try {
        processor._recordOpValidationError('OnSubmittedWorkDone', this._sanitizeGpuErrorDetail(err));
      } catch (_) {
        // Never let telemetry recording escape from fence handling.
      }
    }

    /**
     * Record a failed present encode/submit (e.g. torn-down WebGPU instance) as a sanitized
     * `Present:` validation event without throwing.
     *
     * @param {unknown} err
     */
    notePresentSubmitFailure(processor, err) {
      processor._presentSubmitFailures += 1;
      try {
        processor._recordOpValidationError('Present', this._sanitizeGpuErrorDetail(err));
      } catch (_) {
        // Never let telemetry recording escape from the present path.
      }
      // W100: a torn-down instance / lost device on the present path triggers recovery.
      processor._maybeSignalDeviceLostFromError(err, 'present');
    }

    /**
     * W100: emit a concise diagnostic line through the configured logger (default `console`).
     *
     * @param {'info' | 'warn' | 'error'} level
     * @param {string} message
     */
    logDiagnostic(processor, level, message) {
      const logger = processor._logger;
      if (!logger) {
        return;
      }
      try {
        if (typeof logger === 'function') {
          logger(level, message);
        } else if (typeof logger[level] === 'function') {
          logger[level](message);
        } else if (typeof logger.log === 'function') {
          logger.log(message);
        }
      } catch (_) {
        // Logging must never break the render loop.
      }
    }

    resetStallProfileScratch(processor) {
      processor._stallOpCount.fill(0);
      processor._stallOpMs.fill(0);
      processor._stallOpMaxMs.fill(0);
      processor._stallOpBytes.fill(0);
      processor._stallBatchPackets = 0;
      processor._stallBatchBytes = 0;
      processor._stallReplayMs = 0;
      processor._stallSlowPacketLogs = 0;
      const pb = processor._stallPresentBreakdown;
      pb.count = 0;
      pb.getTexMs = 0;
      pb.cmdsMs = 0;
      pb.blitMs = 0;
      pb.probeMs = 0;
      pb.finishMs = 0;
      pb.submitMs = 0;
      pb.otherMs = 0;
    }

    formatStallProfileSummary(processor) {
      const counts = processor._stallOpCount;
      const ms = processor._stallOpMs;
      const maxMs = processor._stallOpMaxMs;
      const bytes = processor._stallOpBytes;
      const entries = [];
      for (let op = 0; op < 65; op += 1) {
        if (counts[op] > 0) {
          entries.push({
            op,
            count: counts[op],
            ms: ms[op],
            maxMs: maxMs[op],
            bytes: bytes[op],
          });
        }
      }
      entries.sort((a, b) => b.ms - a.ms || b.count - a.count);
      const topParts = [];
      const limit = Math.min(5, entries.length);
      for (let i = 0; i < limit; i += 1) {
        const e = entries[i];
        const name = e.op < 64 ? opcodeLabel(e.op) : 'Other';
        const mbPart = e.bytes >= 1024 * 1024 ? `,${(e.bytes / (1024 * 1024)).toFixed(1)}MB` : '';
        topParts.push(`${name}:${e.count}/${Math.round(e.ms)}ms(max=${Math.round(e.maxMs)}ms${mbPart})`);
      }
      const pb = processor._stallPresentBreakdown;
      const presentPart =
        pb.count > 0
          ? ` present(${pb.count})=[getTex=${Math.round(pb.getTexMs)}ms,cmds=${Math.round(pb.cmdsMs)}ms,blit=${Math.round(pb.blitMs)}ms,probe=${Math.round(pb.probeMs)}ms,finish=${Math.round(pb.finishMs)}ms,submit=${Math.round(pb.submitMs)}ms,other=${Math.round(pb.otherMs)}ms]`
          : '';
      return `packets=${processor._stallBatchPackets} bytes=${processor._stallBatchBytes} replayMs=${Math.round(processor._stallReplayMs)} topOps=[${topParts.join(',')}]${presentPart}`;
    }

    /**
     * Wave-5 (#663, #1077): Emit a rate-limited sanitized warning whenever a single GPU
     * operation (`executeCommandBuffer`, `queue.submit`, `createShaderModule`,
     * `createRenderPipeline`) exceeds `_gpuStallWarnMs` (default 1000ms).
     */
    maybeWarnGpuStall(processor, opName, startMs, shaderHash = null, drawsCount = null, dispatchesCount = null, detail = null) {
      if (processor._gpuStallWarnMs <= 0 || typeof startMs !== 'number') {
        return false;
      }
      const endMs = processor._getNowMs();
      const durationMs = endMs - startMs;
      if (!Number.isFinite(durationMs) || durationMs <= processor._gpuStallWarnMs) {
        return false;
      }
      const op = typeof opName === 'string' && opName.length > 0 ? opName : 'gpu';
      const lastWarnMs = processor._gpuStallWarnLastByOp.get(op);
      if (
        lastWarnMs !== undefined &&
        processor._gpuStallWarnMinIntervalMs > 0 &&
        endMs - lastWarnMs < processor._gpuStallWarnMinIntervalMs
      ) {
        return false;
      }
      processor._gpuStallWarnLastByOp.set(op, endMs);
      processor._gpuStallWarnCount += 1;
      const cleanShader =
        shaderHash !== null && shaderHash !== undefined && String(shaderHash).length > 0
          ? this._sanitizeValidationErrorMessage(String(shaderHash))
          : null;
      const draws =
        typeof drawsCount === 'number' && Number.isFinite(drawsCount)
          ? Math.max(0, Math.floor(drawsCount))
          : processor._frameDrawsThisFrame;
      const dispatches =
        typeof dispatchesCount === 'number' && Number.isFinite(dispatchesCount)
          ? Math.max(0, Math.floor(dispatchesCount))
          : processor._computeDispatchCount;
      const shaderPart = cleanShader ? ` shader=${cleanShader}` : '';
      const cleanDetail =
        typeof detail === 'string' && detail.length > 0 ? ` ${detail}` : '';
      processor._logDiagnostic(
        'warn',
        `[wgpu_worker] GPU stall: op=${op} durationMs=${Math.round(durationMs)} frame=${processor.frameCount}${shaderPart} draws=${draws} dispatches=${dispatches}${cleanDetail}`
      );
      return true;
    }

    dispatchExtensionPacket(processor, opcode, view, payloadOffset, payloadBytes) {
      if (!processor.extension || typeof processor.extension.handlePacket !== 'function') {
        return;
      }
      let pendingRangedPipeline = false;
      if (opcode === OPCODES.CREATE_RENDER_PIPELINE2 && payloadBytes >= 16 + 376) {
        const pipeId = view.getUint32(payloadOffset, true);
        const vsShaderId = view.getUint32(payloadOffset + 4, true);
        const fsShaderId = view.getUint32(payloadOffset + 8, true);
        const pendingRanged = processor._registerPendingRangedPipeline(
          pipeId,
          'render2',
          OPCODES.CREATE_RENDER_PIPELINE2,
          fsShaderId !== 0 ? [vsShaderId, fsShaderId] : [vsShaderId],
          view,
          payloadOffset,
          payloadBytes
        );
        pendingRangedPipeline = pendingRanged.pending;
        if (pendingRanged.deferredOnly) {
          return;
        }
      } else if (opcode === OPCODES.CREATE_COMPUTE_PIPELINE2 && payloadBytes >= 32) {
        const pipeId = view.getUint32(payloadOffset, true);
        const csShaderId = view.getUint32(payloadOffset + 4, true);
        const pendingRanged = processor._registerPendingRangedPipeline(
          pipeId,
          'compute2',
          OPCODES.CREATE_COMPUTE_PIPELINE2,
          [csShaderId],
          view,
          payloadOffset,
          payloadBytes
        );
        pendingRangedPipeline = pendingRanged.pending;
        if (pendingRanged.deferredOnly) {
          return;
        }
      }
      const renderStateExt = processor._getRenderStateExtension();
      const prevRsErrors =
        renderStateExt && renderStateExt.stats && typeof renderStateExt.stats.errors === 'number'
          ? renderStateExt.stats.errors
          : 0;
      const prevExtErrors =
        processor.extension.stats && typeof processor.extension.stats.errors === 'number'
          ? processor.extension.stats.errors
          : 0;
      const prevCmdLen = processor._passCommands.length;

      let handled = false;
      try {
        handled = Boolean(processor.extension.handlePacket(opcode, view, payloadOffset, payloadBytes));
      } catch (err) {
        if (!pendingRangedPipeline) {
          processor._recordOpValidationError(opcodeLabel(opcode), err);
        }
        return true;
      }

      if (
        renderStateExt &&
        renderStateExt.stats &&
        typeof renderStateExt.stats.errors === 'number' &&
        renderStateExt.stats.errors > prevRsErrors
      ) {
        if (!pendingRangedPipeline) {
          processor._recordOpValidationError(
            opcodeLabel(opcode),
            renderStateExt.lastError || 'malformed or invalid ABI v2 packet'
          );
        }
        return true;
      }

      if (
        processor.extension !== renderStateExt &&
        processor.extension.stats &&
        typeof processor.extension.stats.errors === 'number' &&
        processor.extension.stats.errors > prevExtErrors
      ) {
        if (!pendingRangedPipeline) {
          processor._recordOpValidationError(
            opcodeLabel(opcode),
            processor.extension.lastError || 'malformed or invalid extension packet'
          );
        }
        return true;
      }

      if (!handled) {
        return false;
      }

      switch (opcode) {
        case OPCODES.CREATE_TEXTURE2: {
          if (payloadBytes >= 32) {
            const id = view.getUint32(payloadOffset, true);
            processor._reconcileTrackedTextureAfterExternalCreate(id, view, payloadOffset, true);
          }
          break;
        }
        case OPCODES.CREATE_BIND_GROUP_LAYOUT: {
          if (payloadBytes >= 24) {
            const id = view.getUint32(payloadOffset, true);
            const count = view.getUint32(payloadOffset + 4, true);
            const flags = view.getUint32(payloadOffset + 8, true);
            processor._invalidateBindGroupReuseFor(`bgl:${id}`, null);
            const extBgl =
              renderStateExt && renderStateExt.bindGroupLayouts
                ? renderStateExt.bindGroupLayouts.get(id) || null
                : null;
            processor._v2BindGroupLayouts.set(id, {
              id,
              entryCount: count,
              isManifestRef: (flags & 0x1) !== 0,
              overLimits: Boolean(extBgl && extBgl.overLimits === true),
              overLimitsReason: extBgl && extBgl.overLimitsReason ? extBgl.overLimitsReason : null,
            });
          }
          break;
        }
        case OPCODES.CREATE_PIPELINE_LAYOUT: {
          if (payloadBytes >= 24) {
            const id = view.getUint32(payloadOffset, true);
            const count = view.getUint32(payloadOffset + 4, true);
            const flags = view.getUint32(payloadOffset + 8, true);
            const isManifestRef = (flags & 0x1) !== 0;
            let groupLayoutIds = null;
            if (!isManifestRef && 24 + count * 4 <= payloadBytes) {
              groupLayoutIds = [];
              for (let g = 0; g < count; g += 1) {
                groupLayoutIds.push(view.getUint32(payloadOffset + 24 + g * 4, true));
              }
            }
            const extPlMeta =
              renderStateExt && renderStateExt.pipelineLayoutMeta
                ? renderStateExt.pipelineLayoutMeta.get(id) || null
                : null;
            processor._v2PipelineLayouts.set(id, {
              id,
              groupLayoutIds,
              isManifestRef,
              overLimits: Boolean(extPlMeta && extPlMeta.overLimits === true),
              overLimitsReason:
                extPlMeta && extPlMeta.overLimitsReason ? extPlMeta.overLimitsReason : null,
            });
          }
          break;
        }
        case OPCODES.CREATE_RENDER_PIPELINE2: {
          if (payloadBytes >= 16 + 376) {
            const id = view.getUint32(payloadOffset, true);
            const vsShaderId = view.getUint32(payloadOffset + 4, true);
            const fsShaderId = view.getUint32(payloadOffset + 8, true);
            const layoutId = view.getUint32(payloadOffset + 12, true);
            const vsEntry = processor.shaderModules.get(vsShaderId) || null;
            const fsEntry = fsShaderId !== 0 ? processor.shaderModules.get(fsShaderId) || null : null;

            const isFallback = Boolean(
              (vsEntry && vsEntry.source === 'builtin') || (fsEntry && fsEntry.source === 'builtin')
            );
            const usesFallbackShader = Boolean(
              (vsEntry && (vsEntry.source === 'builtin' || vsEntry.source === 'fallback')) ||
                (fsEntry && (fsEntry.source === 'builtin' || fsEntry.source === 'fallback'))
            );
            const isRealPack = Boolean(
              vsEntry &&
                vsEntry.source === 'pack' &&
                (fsShaderId === 0 || (fsEntry && fsEntry.source === 'pack'))
            );
            const effectiveFallbackProfile =
              vsEntry && vsEntry.fallbackProfile && vsEntry.fallbackProfile !== this._fallbackProfile.DEFAULT
                ? vsEntry.fallbackProfile
                : fsEntry && fsEntry.fallbackProfile && fsEntry.fallbackProfile !== this._fallbackProfile.DEFAULT
                  ? fsEntry.fallbackProfile
                  : isFallback
                    ? this._fallbackProfile.DEFAULT
                    : null;

            let expectsGroup0 = Boolean(
              this._wgslDeclaresGroup0(vsEntry && vsEntry.code) || this._wgslDeclaresGroup0(fsEntry && fsEntry.code)
            );
            if (layoutId !== 0) {
              const plMeta = processor._v2PipelineLayouts.get(layoutId) || null;
              if (plMeta && Array.isArray(plMeta.groupLayoutIds)) {
                const resolvedBgls = plMeta.groupLayoutIds.map((bglId) => {
                  if (bglId === 0 || !renderStateExt) return null;
                  const rec = renderStateExt.bindGroupLayouts.get(bglId);
                  return rec ? rec.layout : null;
                });
                processor._pipelineBindGroupLayouts.set(id, resolvedBgls);
                const group0BglId = plMeta.groupLayoutIds.length > 0 ? plMeta.groupLayoutIds[0] : 0;
                if (group0BglId !== 0) {
                  const bglMeta = processor._v2BindGroupLayouts.get(group0BglId) || null;
                  const extBgl = renderStateExt
                    ? renderStateExt.bindGroupLayouts.get(group0BglId)
                    : null;
                  if (
                    (bglMeta && (bglMeta.entryCount > 0 || bglMeta.isManifestRef)) ||
                    (extBgl && Array.isArray(extBgl.entries) && extBgl.entries.length > 0)
                  ) {
                    expectsGroup0 = true;
                  }
                }
              }
            } else {
              processor._pipelineBindGroupLayouts.delete(id);
            }

            const keyBase = payloadOffset + 16;
            const bufferCount = Math.min(view.getUint32(keyBase + 172, true), 8);
            const vertexStride = bufferCount > 0 ? view.getUint32(keyBase + 180, true) : 0;

            const prevMeta = processor._pipelineMeta.get(id) || null;
            const nextMeta = {
              id,
              vsShaderId,
              fsShaderId,
              layoutId,
              vertexStride,
              topology: 'triangle-list',
              isV2: true,
              hasReflectedLayout: layoutId !== 0,
              isRealPack,
              isFallback,
              usesFallbackShader,
              expectsGroup0,
              fallbackProfile: effectiveFallbackProfile,
            };
            if (prevMeta) {
              if (prevMeta.interstagePatched) {
                nextMeta.interstagePatched = true;
              }
              if (prevMeta.isMeshDraw) {
                nextMeta.isMeshDraw = true;
              }
              const nonEnumMetaKeys = [
                'colorFormats',
                'depthFormat',
                'sampleCount',
                'depthWriteEnabled',
                'writesStencil',
                'vertexSlotMeta',
                'stripIndexFormat',
                'descriptorTemplate',
              ];
              for (let mk = 0; mk < nonEnumMetaKeys.length; mk += 1) {
                const prop = nonEnumMetaKeys[mk];
                if (Object.prototype.hasOwnProperty.call(prevMeta, prop)) {
                  Object.defineProperty(nextMeta, prop, {
                    value: prevMeta[prop],
                    enumerable: false,
                    configurable: true,
                    writable: true,
                  });
                }
              }
            }
            processor._pipelineMeta.set(id, nextMeta);
            processor._invalidateBindGroupReuseFor(`pipe:${id}`, null);
            processor._invalidateSpecializedPipelinesFor(id);
          }
          break;
        }
        case OPCODES.CREATE_COMPUTE_PIPELINE2: {
          if (payloadBytes >= 4) {
            const id = view.getUint32(payloadOffset, true);
            if (payloadBytes >= 12) {
              const csShaderId = view.getUint32(payloadOffset + 4, true);
              const layoutId = view.getUint32(payloadOffset + 8, true);
              if (layoutId !== 0) {
                const plMeta = processor._v2PipelineLayouts.get(layoutId) || null;
                if (plMeta && Array.isArray(plMeta.groupLayoutIds)) {
                  const resolvedBgls = plMeta.groupLayoutIds.map((bglId) => {
                    if (bglId === 0 || !renderStateExt) return null;
                    const rec = renderStateExt.bindGroupLayouts.get(bglId);
                    return rec ? rec.layout : null;
                  });
                  processor._computePipelineBindGroupLayouts.set(id, resolvedBgls);
                }
              } else {
                processor._computePipelineBindGroupLayouts.delete(id);
              }
              if (processor._computePipelineMeta) {
                processor._computePipelineMeta.set(id, {
                  csShaderId,
                  layoutId,
                  isV2: true,
                });
              }
            }
            processor._invalidateBindGroupReuseFor(`pipe:${id}`, null);
          }
          break;
        }
        case OPCODES.CREATE_SAMPLER2: {
          if (payloadBytes >= 4) {
            const id = view.getUint32(payloadOffset, true);
            processor._invalidateBindGroupReuseFor(`smp:${id}`, null);
          }
          break;
        }
        case OPCODES.CREATE_BIND_GROUP2: {
          if (payloadBytes >= 16) {
            const id = view.getUint32(payloadOffset, true);
            const lastMeta =
              renderStateExt &&
              renderStateExt._lastCreateBindGroup2Meta &&
              renderStateExt._lastCreateBindGroup2Meta.id === id
                ? renderStateExt._lastCreateBindGroup2Meta
                : null;
            let layoutId;
            let hasCbv = false;
            let hasTexture = false;
            let hasSampler = false;
            if (lastMeta) {
              layoutId = lastMeta.layoutId;
              hasCbv = lastMeta.hasCbv;
              hasTexture = lastMeta.hasTexture;
              hasSampler = lastMeta.hasSampler;
            } else {
              layoutId = view.getUint32(payloadOffset + 4, true);
              const count = view.getUint32(payloadOffset + 8, true);
              if (16 + count * 48 <= payloadBytes) {
                for (let i = 0; i < count; i += 1) {
                  const entryType = view.getUint32(payloadOffset + 16 + i * 48 + 4, true);
                  if (entryType === BIND_RESOURCE_TYPE.BUFFER) hasCbv = true;
                  else if (entryType === BIND_RESOURCE_TYPE.TEXTURE_VIEW) hasTexture = true;
                  else if (entryType === BIND_RESOURCE_TYPE.SAMPLER) hasSampler = true;
                }
              }
            }
            const extBgDesc =
              renderStateExt && renderStateExt.bindGroupDescriptors
                ? renderStateExt.bindGroupDescriptors.get(id) || null
                : null;
            const bgOverLimits = Boolean(extBgDesc && extBgDesc.overLimits === true);
            const existingMeta = processor._bindGroupMeta.get(id);
            if (existingMeta && existingMeta.isV2) {
              existingMeta.pipelineId = 0;
              existingMeta.layoutId = layoutId;
              existingMeta.groupIndex = 0;
              existingMeta.hasCbv = hasCbv;
              existingMeta.hasTexture = hasTexture;
              existingMeta.hasSampler = hasSampler;
              existingMeta.entries = null;
              existingMeta.overLimits = bgOverLimits;
            } else {
              processor._bindGroupMeta.set(id, {
                id,
                pipelineId: 0,
                layoutId,
                isV2: true,
                groupIndex: 0,
                hasCbv,
                hasTexture,
                hasSampler,
                entries: null,
                overLimits: bgOverLimits,
              });
            }
            processor._invalidateSpecializedBindGroupsFor(id);
          }
          break;
        }
        case OPCODES.SET_BIND_GROUP2: {
          if (payloadBytes >= 16 && processor._passCommands.length > prevCmdLen) {
            processor._passCommands[processor._passCommands.length - 1]._wgpuMeta =
              processor._acquireSetBindGroup2Meta(
                view.getUint32(payloadOffset, true),
                view.getUint32(payloadOffset + 4, true)
              );
          }
          break;
        }
        case OPCODES.BEGIN_RENDER_PASS: {
          if (processor._passCommands.length > prevCmdLen) {
            processor._passCommands[processor._passCommands.length - 1]._wgpuMeta = WGPU_META_BEGIN_RENDER_PASS;
          }
          break;
        }
        case OPCODES.END_RENDER_PASS: {
          if (processor._passCommands.length > prevCmdLen) {
            processor._passCommands[processor._passCommands.length - 1]._wgpuMeta = WGPU_META_END_RENDER_PASS;
          }
          break;
        }
        default:
          break;
      }
      return true;
    }

    /** W103: reflected bind group layout of a pipeline that is still compiling asynchronously. */
    pendingAsyncPipelineBindGroupLayout(processor, pipelineId, groupIndex) {
      if (!processor.isAsyncPipelinePending(pipelineId)) {
        return null;
      }
      const reflected =
        processor._pipelineBindGroupLayouts.get(pipelineId) ||
        processor._computePipelineBindGroupLayouts.get(pipelineId);
      return reflected && reflected[groupIndex] ? reflected[groupIndex] : null;
    }

    resetActivePassState(processor) {
      const s = processor._activePassState;
      s.pipeline = null;
      for (let i = 0; i < 4; i += 1) {
        s.bindGroups[i] = null;
        s.bindGroupDynamicOffsets[i].count = 0;
      }
      if (s.extraBindGroups.size > 0) {
        s.extraBindGroups.clear();
      }
      for (let i = 0; i < 8; i += 1) {
        const vb = s.vertexBuffers[i];
        vb.valid = false;
        vb.buffer = null;
        vb.offset = 0;
        vb.size = undefined;
      }
      if (s.extraVertexBuffers.size > 0) {
        s.extraVertexBuffers.clear();
      }
      const ib = s.indexBuffer;
      ib.valid = false;
      ib.buffer = null;
      ib.format = '';
      ib.offset = 0;
      ib.size = undefined;
      s.viewport.valid = false;
      s.scissor.valid = false;
      s.hasStencilRef = false;
      s.stencilRef = 0;
      s.blendConstant.valid = false;
    }

    invalidateActivePassBindGroup(processor, slot) {
      const s = processor._activePassState;
      if (slot >= 0 && slot < 4) {
        s.bindGroups[slot] = null;
        s.bindGroupDynamicOffsets[slot].count = 0;
      } else if (s.extraBindGroups.has(slot)) {
        s.extraBindGroups.delete(slot);
      }
    }

    passSetPipeline(processor, pass, pipeline) {
      const s = processor._activePassState;
      if (s.pipeline === pipeline && (!pipeline || pipeline.destroyed !== true)) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.pipeline += 1;
        return false;
      }
      pass.setPipeline(pipeline);
      s.pipeline = pipeline;
      return true;
    }

    passSetBindGroup(processor, pass, slot, bindGroup, dynamicOffsets) {
      const s = processor._activePassState;
      const isLiveBg = !bindGroup || bindGroup.destroyed !== true;
      const hasDyn =
        dynamicOffsets !== undefined &&
        dynamicOffsets !== null &&
        (Array.isArray(dynamicOffsets) || ArrayBuffer.isView(dynamicOffsets));
      const dynLen = hasDyn ? dynamicOffsets.length : 0;

      if (slot >= 0 && slot < 4) {
        const prevBg = s.bindGroups[slot];
        const prevDyn = s.bindGroupDynamicOffsets[slot];
        if (isLiveBg && prevBg === bindGroup && prevDyn.count === dynLen) {
          let sameOffsets = true;
          for (let k = 0; k < dynLen; k += 1) {
            if (prevDyn.values[k] !== (dynamicOffsets[k] >>> 0)) {
              sameOffsets = false;
              break;
            }
          }
          if (sameOffsets) {
            processor._redundantStateCallsSkipped += 1;
            processor._redundantStateSkippedBreakdown.bindGroup += 1;
            return false;
          }
        }
        if (dynamicOffsets !== undefined && dynamicOffsets !== null) {
          pass.setBindGroup(slot, bindGroup, dynamicOffsets);
        } else {
          pass.setBindGroup(slot, bindGroup);
        }
        s.bindGroups[slot] = bindGroup;
        prevDyn.count = dynLen;
        for (let k = 0; k < dynLen; k += 1) {
          prevDyn.values[k] = dynamicOffsets[k] >>> 0;
        }
        return true;
      }

      let extra = s.extraBindGroups.get(slot);
      if (isLiveBg && extra && extra.bindGroup === bindGroup && extra.count === dynLen) {
        let sameOffsets = true;
        for (let k = 0; k < dynLen; k += 1) {
          if (extra.values[k] !== (dynamicOffsets[k] >>> 0)) {
            sameOffsets = false;
            break;
          }
        }
        if (sameOffsets) {
          processor._redundantStateCallsSkipped += 1;
          processor._redundantStateSkippedBreakdown.bindGroup += 1;
          return false;
        }
      }
      if (dynamicOffsets !== undefined && dynamicOffsets !== null) {
        pass.setBindGroup(slot, bindGroup, dynamicOffsets);
      } else {
        pass.setBindGroup(slot, bindGroup);
      }
      if (!extra) {
        extra = { bindGroup: null, count: 0, values: [] };
        s.extraBindGroups.set(slot, extra);
      }
      extra.bindGroup = bindGroup;
      extra.count = dynLen;
      for (let k = 0; k < dynLen; k += 1) {
        extra.values[k] = dynamicOffsets[k] >>> 0;
      }
      return true;
    }

    passSetVertexBuffer(processor, pass, slot, buffer, offset, size) {
      this._everSawSetVertexBuffer = true;
      if (
        typeof slot !== 'number' ||
        !Number.isFinite(slot) ||
        !Number.isInteger(slot) ||
        slot < 0
      ) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      const maxVertexBuffers = resolveMaxVertexBuffers(processor && processor.device);
      if (maxVertexBuffers !== null && slot >= maxVertexBuffers) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      const s = processor._activePassState;
      let vb;
      if (slot >= 0 && slot < 8) {
        vb = s.vertexBuffers[slot];
      } else {
        vb = s.extraVertexBuffers.get(slot);
        if (!vb) {
          vb = { valid: false, buffer: null, offset: 0, size: undefined };
          s.extraVertexBuffers.set(slot, vb);
        }
      }
      if (!buffer || buffer.destroyed === true) {
        this._vertexBufferValidationSkips += 1;
        vb.valid = false;
        vb.buffer = null;
        return false;
      }
      if (typeof buffer.usage === 'number' && (buffer.usage & BUFFER_USAGE_VERTEX) === 0) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      const effOffset = offset === undefined ? 0 : offset;
      if (
        typeof effOffset !== 'number' ||
        !Number.isFinite(effOffset) ||
        !Number.isInteger(effOffset) ||
        effOffset < 0 ||
        effOffset % 4 !== 0
      ) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      const bufSize =
        typeof buffer.size === 'number' && Number.isFinite(buffer.size) && buffer.size >= 0
          ? buffer.size
          : null;
      if (bufSize !== null && effOffset > bufSize) {
        this._vertexBufferValidationSkips += 1;
        return false;
      }
      let effSize = size;
      if (effSize !== undefined) {
        if (typeof effSize !== 'number' || !Number.isFinite(effSize) || effSize < 0) {
          this._vertexBufferValidationSkips += 1;
          return false;
        }
        if (bufSize !== null && effOffset + effSize > bufSize) {
          effSize = bufSize - effOffset;
        }
      }
      if (
        vb.valid &&
        vb.buffer === buffer &&
        buffer.destroyed !== true &&
        vb.offset === effOffset &&
        vb.size === effSize
      ) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.vertexBuffer += 1;
        return false;
      }
      if (effSize !== undefined) {
        pass.setVertexBuffer(slot, buffer, effOffset, effSize);
      } else {
        pass.setVertexBuffer(slot, buffer, effOffset);
      }
      vb.valid = true;
      vb.buffer = buffer;
      vb.offset = effOffset;
      vb.size = effSize;
      return true;
    }

    passSetIndexBuffer(processor, pass, buffer, format, offset, size) {
      const ib = processor._activePassState.indexBuffer;
      if (!buffer || buffer.destroyed === true) {
        this._indexBufferValidationSkips += 1;
        ib.valid = false;
        ib.buffer = null;
        return false;
      }
      if (typeof buffer.usage === 'number' && (buffer.usage & BUFFER_USAGE_INDEX) === 0) {
        this._indexBufferValidationSkips += 1;
        return false;
      }
      const effFormat = format === 'uint32' ? 'uint32' : format === 'uint16' ? 'uint16' : null;
      if (!effFormat) {
        this._indexBufferValidationSkips += 1;
        return false;
      }
      const align = effFormat === 'uint32' ? 4 : 2;
      const effOffset = offset === undefined ? 0 : offset;
      if (
        typeof effOffset !== 'number' ||
        !Number.isFinite(effOffset) ||
        !Number.isInteger(effOffset) ||
        effOffset < 0 ||
        effOffset % align !== 0
      ) {
        this._indexBufferValidationSkips += 1;
        return false;
      }
      const bufSize =
        typeof buffer.size === 'number' && Number.isFinite(buffer.size) && buffer.size >= 0
          ? buffer.size
          : null;
      if (bufSize !== null && effOffset > bufSize) {
        this._indexBufferValidationSkips += 1;
        return false;
      }
      let effSize = size;
      if (effSize !== undefined) {
        if (typeof effSize !== 'number' || !Number.isFinite(effSize) || effSize < 0) {
          this._indexBufferValidationSkips += 1;
          return false;
        }
        if (bufSize !== null && effOffset + effSize > bufSize) {
          effSize = bufSize - effOffset;
        }
      }
      if (
        ib.valid &&
        ib.buffer === buffer &&
        buffer.destroyed !== true &&
        ib.format === effFormat &&
        ib.offset === effOffset &&
        ib.size === effSize
      ) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.indexBuffer += 1;
        return false;
      }
      if (effSize !== undefined) {
        pass.setIndexBuffer(buffer, effFormat, effOffset, effSize);
      } else {
        pass.setIndexBuffer(buffer, effFormat, effOffset);
      }
      ib.valid = true;
      ib.buffer = buffer;
      ib.format = effFormat;
      ib.offset = effOffset;
      ib.size = effSize;
      return true;
    }

    passSetViewport(processor, pass, x, y, w, h, minDepth, maxDepth) {
      const targetSize = this._resolveActivePassTargetSize(processor, pass, this._scratchTargetSize);
      const clamped = clampViewportValues(x, y, w, h, minDepth, maxDepth, targetSize, this._scratchViewport);
      const cx = clamped.x;
      const cy = clamped.y;
      const cw = clamped.width;
      const ch = clamped.height;
      const cMinD = clamped.minDepth;
      const cMaxD = clamped.maxDepth;
      const vp = processor._activePassState.viewport;
      if (
        vp.valid &&
        vp.x === cx &&
        vp.y === cy &&
        vp.w === cw &&
        vp.h === ch &&
        vp.minDepth === cMinD &&
        vp.maxDepth === cMaxD
      ) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.viewport += 1;
        return false;
      }
      pass.setViewport(cx, cy, cw, ch, cMinD, cMaxD);
      vp.valid = true;
      vp.x = cx;
      vp.y = cy;
      vp.w = cw;
      vp.h = ch;
      vp.minDepth = cMinD;
      vp.maxDepth = cMaxD;
      return true;
    }

    passSetScissorRect(processor, pass, x, y, w, h) {
      const targetSize = this._resolveActivePassTargetSize(processor, pass, this._scratchTargetSize);
      const clamped = clampScissorValues(x, y, w, h, targetSize, this._scratchScissor);
      const cx = clamped.x;
      const cy = clamped.y;
      const cw = clamped.width;
      const ch = clamped.height;
      const sc = processor._activePassState.scissor;
      if (sc.valid && sc.x === cx && sc.y === cy && sc.w === cw && sc.h === ch) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.scissor += 1;
        return false;
      }
      pass.setScissorRect(cx, cy, cw, ch);
      sc.valid = true;
      sc.x = cx;
      sc.y = cy;
      sc.w = cw;
      sc.h = ch;
      return true;
    }

    passSetStencilReference(processor, pass, ref) {
      const s = processor._activePassState;
      if (s.hasStencilRef && s.stencilRef === ref) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.stencilRef += 1;
        return false;
      }
      pass.setStencilReference(ref);
      s.hasStencilRef = true;
      s.stencilRef = ref;
      return true;
    }

    passSetBlendConstant(processor, pass, r, g, b, a) {
      const bc = processor._activePassState.blendConstant;
      if (bc.valid && bc.r === r && bc.g === g && bc.b === b && bc.a === a) {
        processor._redundantStateCallsSkipped += 1;
        processor._redundantStateSkippedBreakdown.blendConstant += 1;
        return false;
      }
      const scratch = this._blendConstantScratch;
      scratch.r = r;
      scratch.g = g;
      scratch.b = b;
      scratch.a = a;
      pass.setBlendConstant(scratch);
      bc.valid = true;
      bc.r = r;
      bc.g = g;
      bc.b = b;
      bc.a = a;
      return true;
    }

    clearPresentPassBindings(processor) {
      processor._resetActivePassState();
      this._computePassHasPipeline = false;
      const ps = processor._presentState;
      ps.activePipelineId = null;
      ps.activePipeline = null;
      ps.activePipelineMeta = null;
      ps.group0Entry = null;
      ps.activeComputePipelineId = null;
      ps.activeComputePipeline = null;
      ps.computePassHasPipeline = false;
      ps.specializedActiveKey = null;
      ps.overLimitGroupsMask = 0;
      ps.activePassFormats = null;
      ps.activeRenderPassDesc = null;
      ps.activeRenderPassIsSwapchain = false;
      ps.passHasAppliedAliasRemap = false;
      clearActiveRenderPassAttachments(ps);
      clearRenderPassReloadScratch(ps);
      clearRenderPassUsageTracking(ps);
      ps.activePipelinePassPending = false;
      ps.activePipelinePassIncompatible = false;
      ps.activePipelinePassFormatsChecked = null;
      ps.pendingPostPassMerges = null;
      ps.pendingAliasRemappedBindGroups = null;
      ps.pendingAliasRemappedDynamicOffsets = null;
      ps.aliasResolvedGen = -1;
      ps.autoLayoutBoundGroupsMask = 0;
      clearDeferredRenderBindGroups(ps);
      if (ps.activeGroupDescs) {
        for (let g = 0; g < 4; g += 1) {
          ps.activeGroupDescs[g] = null;
          if (ps.activeAliasGroupDescs) ps.activeAliasGroupDescs[g] = null;
          ps.activeGroupIds[g] = 0;
          ps.activeGroupBindGroups[g] = null;
          ps.activeGroupDynamicOffsets[g] = null;
        }
      }
      if (processor._boundBindGroups.size > 0) {
        for (const entry of processor._boundBindGroups.values()) {
          if (entry) {
            entry.bindGroup = null;
            entry.meta = null;
            entry.entries = null;
            entry.desc = null;
          }
        }
        processor._boundBindGroups.clear();
      }
      if (processor._boundVertexBuffers.size > 0) {
        for (const entry of processor._boundVertexBuffers.values()) {
          if (entry) {
            entry.buffer = null;
          }
        }
        processor._boundVertexBuffers.clear();
      }
    }

    bindPresentVertexBuffer(processor, slot, bufferId, buffer, offset) {
      let entry = processor._boundVertexBufferSlots.get(slot);
      if (!entry) {
        entry = { bufferId: 0, buffer: null, offset: 0, stride: undefined };
        processor._boundVertexBufferSlots.set(slot, entry);
      }
      entry.bufferId = bufferId;
      entry.buffer = buffer;
      entry.offset = offset;
      entry.stride =
        typeof buffer.stride === 'number'
          ? buffer.stride
          : typeof buffer.arrayStride === 'number'
            ? buffer.arrayStride
            : undefined;
      processor._boundVertexBuffers.set(slot, entry);
    }

    bindPresentBindGroup(processor, groupIndex, bindGroupId, bindGroup, bgMeta) {
      let entry = processor._boundBindGroupSlots.get(groupIndex);
      if (!entry) {
        entry = {
          bindGroupId: 0,
          bindGroup: null,
          meta: null,
          hasCbv: false,
          hasTexture: false,
          hasSampler: false,
          entries: null,
          desc: null,
        };
        processor._boundBindGroupSlots.set(groupIndex, entry);
      }
      entry.bindGroupId = bindGroupId;
      entry.bindGroup = bindGroup;
      entry.meta = bgMeta;
      entry.overLimits = Boolean(
        (bgMeta && bgMeta.overLimits === true) || (bindGroup && bindGroup.overLimits === true)
      );
      entry.hasCbv = Boolean(bgMeta && bgMeta.hasCbv);
      entry.hasTexture = Boolean(bgMeta && bgMeta.hasTexture);
      entry.hasSampler = Boolean(bgMeta && bgMeta.hasSampler);
      entry.entries = bgMeta ? bgMeta.entries : null;
      entry.desc = bindGroup && bindGroup.desc ? bindGroup.desc : null;
      processor._boundBindGroups.set(groupIndex, entry);
      if (processor._presentState) {
        if (groupIndex === 0) {
          processor._presentState.group0Entry = entry;
        }
        if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
          const bit = 1 << groupIndex;
          if (entry.overLimits === true && !entry.bindGroup) {
            processor._presentState.overLimitGroupsMask =
              (processor._presentState.overLimitGroupsMask | bit) >>> 0;
          } else {
            processor._presentState.overLimitGroupsMask =
              (processor._presentState.overLimitGroupsMask & ~bit) >>> 0;
          }
        }
      }
    }

    _flushPendingPostPassMerges(processor) {
      const ps = processor._presentState;
      if (!ps || !ps.pendingPostPassMerges) return;
      const merges = ps.pendingPostPassMerges;
      ps.pendingPostPassMerges = null;
      const resolver = processor._passAliasResolver;
      if (
        ps.encoder &&
        resolver &&
        typeof resolver.runPostPassMerges === 'function' &&
        (!Array.isArray(merges) || merges.length > 0)
      ) {
        try {
          resolver.runPostPassMerges(ps.encoder, merges);
        } catch (err) {
          processor._recordOpValidationError('PassAliasPostMerge', err);
        }
      }
    }

    _getFallbackSanitizeHandler(processor, rsExt = null) {
      const h = this._scratchSanitizeHandler;
      h.device = (rsExt && rsExt.device) || (processor && processor.device) || null;
      h.processor = processor || null;
      return h;
    }

    _sanitizeDynamicOffsetsForGroup(
      processor,
      rsExt,
      bindGroupId,
      bindGroupDesc,
      dynamicOffsets,
      options = null
    ) {
      if (
        !dynamicOffsets ||
        dynamicOffsets.length === 0 ||
        !bindGroupDesc ||
        !bindGroupDesc.dynamicSlotMeta
      ) {
        return dynamicOffsets;
      }
      const skipTelemetry = Boolean(options && options.skipTelemetry === true);
      if (!skipTelemetry && rsExt && typeof rsExt._sanitizeExplicitDynamicOffsets === 'function') {
        return rsExt._sanitizeExplicitDynamicOffsets(bindGroupId, bindGroupDesc, dynamicOffsets);
      }
      const bgCodec = resolveBindGroupCodec();
      if (bgCodec && typeof bgCodec.sanitizeExplicitDynamicOffsets === 'function') {
        const useRsExt = Boolean(
          !skipTelemetry &&
            rsExt &&
            rsExt.telemetry &&
            typeof rsExt._recordTelemetryWarningOnce === 'function'
        );
        const handler = useRsExt ? rsExt : this._getFallbackSanitizeHandler(processor, rsExt);
        return bgCodec.sanitizeExplicitDynamicOffsets(
          handler,
          bindGroupId,
          bindGroupDesc,
          dynamicOffsets
        );
      }
      return dynamicOffsets;
    }

    _recordActiveGroupSlot(
      processor,
      groupIndex,
      bindGroupId,
      bindGroup,
      bindGroupDesc,
      dynamicOffsets,
      options = null
    ) {
      const ps = processor._presentState;
      const rsExt =
        processor && typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : null;
      const resolvedDesc =
        bindGroupDesc ||
        (rsExt && rsExt.bindGroupDescriptors && bindGroupId
          ? rsExt.bindGroupDescriptors.get(bindGroupId) || null
          : null);
      const effectiveOffsets =
        dynamicOffsets && dynamicOffsets.length > 0 && resolvedDesc && resolvedDesc.dynamicSlotMeta
          ? this._sanitizeDynamicOffsetsForGroup(
              processor,
              rsExt,
              bindGroupId || 0,
              resolvedDesc,
              dynamicOffsets,
              options
            )
          : dynamicOffsets || null;
      if (!ps || !ps.activeGroupDescs) return effectiveOffsets;
      if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 4) {
        ps.activeGroupIds[groupIndex] = bindGroupId || 0;
        ps.activeGroupBindGroups[groupIndex] = bindGroup || null;
        ps.activeGroupDescs[groupIndex] = resolvedDesc || null;
        ps.activeGroupDynamicOffsets[groupIndex] = effectiveOffsets || null;
        if (
          ps.frameGroupIds &&
          isLiveBindGroup(bindGroup) &&
          !bindGroup._remappedForPipeline &&
          !bindGroup._aliasDesc
        ) {
          ps.frameGroupIds[groupIndex] = bindGroupId || 0;
          ps.frameGroupBindGroups[groupIndex] = bindGroup;
          ps.frameGroupDescs[groupIndex] = resolvedDesc || null;
          ps.frameGroupDynamicOffsets[groupIndex] = effectiveOffsets || null;
          ps.frameGroupPassKinds[groupIndex] = ps.activePassKind || 'prepass';
        }
        ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
        ps.passHasAppliedAliasRemap = false;
      }
      return effectiveOffsets;
    }

    _applyPendingAliasRemappedBindGroups(processor, pass) {
      const ps = processor._presentState;
      if (!ps || !pass || !ps.pendingAliasRemappedBindGroups) return;
      const remapped = ps.pendingAliasRemappedBindGroups;
      const remappedDyn = ps.pendingAliasRemappedDynamicOffsets || null;
      ps.pendingAliasRemappedBindGroups = null;
      ps.pendingAliasRemappedDynamicOffsets = null;
      const rsExt =
        processor && typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : null;
      let boundAny = false;
      for (let g = 0; g < 4; g += 1) {
        const bg = getRemappedBgForSlot(remapped, g);
        if (!bg) continue;
        const origBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        const isAutoRemapped = Boolean(origBg && (origBg._aliasDesc || origBg._remappedForPipeline));
        let dyn = isAutoRemapped
          ? null
          : getRemappedBgForSlot(remappedDyn, g) ||
            (ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[g] : null);
        if (!isAutoRemapped && dyn && dyn.length > 0) {
          const gId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
          const gDesc =
            (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
            (rsExt && rsExt.bindGroupDescriptors && gId
              ? rsExt.bindGroupDescriptors.get(gId) || null
              : null);
          dyn = this._sanitizeDynamicOffsetsForGroup(processor, rsExt, gId, gDesc, dyn);
        }
        try {
          processor._passSetBindGroup(pass, g, bg, dyn);
          ps.passHasAppliedAliasRemap = true;
          boundAny = true;
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(pass, g, bg, dyn, ps.activePassKind || null);
          }
        } catch (err) {
          processor._recordOpValidationError('SetBindGroup', err);
        }
      }
      if (boundAny && ps.activePassKind === 'render') {
        this._recordDrawPassResourceUsages(processor, populateActiveAliasGroupDescs(ps), true);
      }
    }

    _updatePassFormatsFromDescriptor(processor, descriptor) {
      const ps = processor._presentState;
      if (!ps) return null;
      const scratch =
        ps.activePassFormatsScratch ||
        (ps.activePassFormatsScratch = {
          colorFormats: [],
          depthFormat: null,
          sampleCount: 1,
          depthReadOnly: false,
          stencilReadOnly: false,
        });
      const colors = scratch.colorFormats;
      colors.length = 0;
      let sampleCount = 1;
      let foundSampleCount = false;
      const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
      const hasRsActiveFormats = Boolean(rsExt && rsExt._activePassFormatsValid === true);
      const rsColorFormats =
        hasRsActiveFormats && Array.isArray(rsExt._activePassColorFormats)
          ? rsExt._activePassColorFormats
          : null;
      const hasGetEffViewFmt = Boolean(rsExt && typeof rsExt.getEffectiveViewFormat === 'function');
      const texMetaMap = (rsExt && rsExt.textureMeta) || processor._textureMeta || null;
      const swapFmt =
        (ps.swapchainTexture && ps.swapchainTexture.format) ||
        processor._swapchainFormat ||
        processor.format ||
        'bgra8unorm';
      if (descriptor && Array.isArray(descriptor.colorAttachments)) {
        const atts = descriptor.colorAttachments;
        for (let i = 0; i < atts.length; i += 1) {
          const att = atts[i];
          if (!att || !att.view) {
            colors.push(null);
            continue;
          }
          const rsColorFmt = rsColorFormats && i < rsColorFormats.length ? rsColorFormats[i] || null : null;
          const viewEffFmt = hasGetEffViewFmt ? rsExt.getEffectiveViewFormat(att.view) : null;
          let fmt =
            rsColorFmt ||
            viewEffFmt ||
            att.format ||
            (att.view && att.view.format) ||
            (att.view && att.view.texture && att.view.texture.format) ||
            null;
          if (!fmt && Number.isInteger(att.textureId)) {
            if (att.textureId === SWAPCHAIN_TEXTURE_ID) {
              fmt = swapFmt;
            } else if (att.textureId > 0) {
              const tm = texMetaMap && texMetaMap.get(att.textureId);
              const tObj = processor.textures && processor.textures.get(att.textureId);
              fmt = (tm && tm.format) || (tObj && tObj.format) || null;
              if (!foundSampleCount) {
                const sc = (tm && tm.sampleCount) || (tObj && tObj.sampleCount) || 0;
                if (sc > 0) {
                  sampleCount = sc;
                  foundSampleCount = true;
                }
              }
            }
          }
          if (!foundSampleCount) {
            const sc =
              (typeof att.sampleCount === 'number' && att.sampleCount > 0 && att.sampleCount) ||
              (att.view && att.view.texture && typeof att.view.texture.sampleCount === 'number' && att.view.texture.sampleCount > 0 && att.view.texture.sampleCount) ||
              0;
            if (sc > 0) {
              sampleCount = sc;
              foundSampleCount = true;
            }
          }
          colors.push(fmt);
        }
      }
      let depthFormat = null;
      let depthReadOnly = false;
      let stencilReadOnly = false;
      const ds = descriptor && descriptor.depthStencilAttachment;
      if (ds && ds.view) {
        depthReadOnly = Boolean(ds.depthReadOnly === true);
        stencilReadOnly = Boolean(ds.stencilReadOnly === true);
        const rsDepthFmt = hasRsActiveFormats ? rsExt._activePassDepthFormat || null : null;
        const dsViewEffFmt = hasGetEffViewFmt ? rsExt.getEffectiveViewFormat(ds.view) : null;
        depthFormat =
          rsDepthFmt ||
          dsViewEffFmt ||
          ds.format ||
          (ds.view && ds.view.format) ||
          (ds.view && ds.view.texture && ds.view.texture.format) ||
          null;
        if (!depthFormat && Number.isInteger(ds.textureId) && ds.textureId > 0) {
          const tm = texMetaMap && texMetaMap.get(ds.textureId);
          const tObj = processor.textures && processor.textures.get(ds.textureId);
          depthFormat = (tm && tm.format) || (tObj && tObj.format) || null;
          if (!foundSampleCount) {
            const sc = (tm && tm.sampleCount) || (tObj && tObj.sampleCount) || 0;
            if (sc > 0) {
              sampleCount = sc;
              foundSampleCount = true;
            }
          }
        }
        if (!foundSampleCount) {
          const sc =
            (typeof ds.sampleCount === 'number' && ds.sampleCount > 0 && ds.sampleCount) ||
            (ds.view && ds.view.texture && typeof ds.view.texture.sampleCount === 'number' && ds.view.texture.sampleCount > 0 && ds.view.texture.sampleCount) ||
            0;
          if (sc > 0) {
            sampleCount = sc;
            foundSampleCount = true;
          }
        }
      }
      if (!foundSampleCount && hasRsActiveFormats && rsExt._activePassSampleCount > 0) {
        sampleCount = rsExt._activePassSampleCount;
      }
      scratch.depthFormat = depthFormat;
      scratch.sampleCount = sampleCount;
      scratch.depthReadOnly = depthReadOnly;
      scratch.stencilReadOnly = stencilReadOnly;
      ps.activePassFormats = scratch;
      ps.activePipelinePassFormatsChecked = null;
      return scratch;
    }

    _updatePassFormatsFromDecodedBeginRenderPass(processor, decoded) {
      const ps = processor._presentState;
      if (!ps || !decoded || ps.activePassKind !== 'render') return;
      const scratch =
        ps.activePassFormatsScratch ||
        (ps.activePassFormatsScratch = {
          colorFormats: [],
          depthFormat: null,
          sampleCount: 1,
          depthReadOnly: false,
          stencilReadOnly: false,
        });
      const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
      const hasRsActiveFormats = Boolean(rsExt && rsExt._activePassFormatsValid === true);
      const rsColorFormats =
        hasRsActiveFormats && Array.isArray(rsExt._activePassColorFormats)
          ? rsExt._activePassColorFormats
          : null;
      const reloadColors =
        ps.activeRenderPassDesc && Array.isArray(ps.activeRenderPassDesc.colorAttachments)
          ? ps.activeRenderPassDesc.colorAttachments
          : null;
      const texMetaMap = (rsExt && rsExt.textureMeta) || processor._textureMeta || null;
      const swapFmt =
        (ps.swapchainTexture && ps.swapchainTexture.format) ||
        processor._swapchainFormat ||
        processor.format ||
        'bgra8unorm';
      let sampleCount = scratch.sampleCount || 1;
      let foundSampleCount = false;
      if (Array.isArray(decoded.colors)) {
        const colors = scratch.colorFormats;
        const len = decoded.colors.length;
        if (colors.length < len) colors.length = len;
        for (let i = 0; i < len; i += 1) {
          const c = decoded.colors[i];
          const rsColorFmt = rsColorFormats && i < rsColorFormats.length ? rsColorFormats[i] || null : null;
          if (rsColorFmt) {
            colors[i] = rsColorFmt;
            continue;
          }
          if (
            hasRsActiveFormats &&
            reloadColors &&
            (i >= reloadColors.length || !reloadColors[i] || !reloadColors[i].view)
          ) {
            colors[i] = null;
            continue;
          }
          if (!c || (colors[i] !== null && colors[i] !== undefined)) {
            if (!c && i < colors.length && colors[i] === undefined) colors[i] = null;
            continue;
          }
          let fmt = (c.view && c.view.format) || null;
          if (c.textureId === SWAPCHAIN_TEXTURE_ID) {
            fmt = fmt || swapFmt;
          } else if (Number.isInteger(c.textureId) && c.textureId > 0) {
            const tm = texMetaMap && texMetaMap.get(c.textureId);
            const tObj = processor.textures && processor.textures.get(c.textureId);
            fmt = fmt || (tm && tm.format) || (tObj && tObj.format) || null;
            if (!foundSampleCount) {
              const sc = (tm && tm.sampleCount) || (tObj && tObj.sampleCount) || 0;
              if (sc > 0) {
                sampleCount = sc;
                foundSampleCount = true;
              }
            }
          }
          colors[i] = fmt;
        }
      }
      const d = decoded.depthStencil;
      const hasLiveDs = Boolean(
        d &&
          Number.isInteger(d.textureId) &&
          d.textureId > 0 &&
          d.textureId !== SWAPCHAIN_TEXTURE_ID &&
          (!ps.activeRenderPassDesc ||
            (ps.activeRenderPassDesc.depthStencilAttachment &&
              ps.activeRenderPassDesc.depthStencilAttachment.view))
      );
      if (hasLiveDs) {
        if (hasRsActiveFormats && rsExt._activePassDepthFormat) {
          scratch.depthFormat = rsExt._activePassDepthFormat;
        } else if (!scratch.depthFormat) {
          const tm = texMetaMap && texMetaMap.get(d.textureId);
          const tObj = processor.textures && processor.textures.get(d.textureId);
          scratch.depthFormat = (d.view && d.view.format) || (tm && tm.format) || (tObj && tObj.format) || null;
          if (!foundSampleCount) {
            const sc = (tm && tm.sampleCount) || (tObj && tObj.sampleCount) || 0;
            if (sc > 0) {
              sampleCount = sc;
              foundSampleCount = true;
            }
          }
        }
        if (hasRsActiveFormats) {
          scratch.depthReadOnly = Boolean(rsExt._activePassDepthReadOnly === true);
          scratch.stencilReadOnly = Boolean(rsExt._activePassStencilReadOnly === true);
        } else {
          scratch.depthReadOnly = Boolean(d.depthReadOnly === true);
          scratch.stencilReadOnly = Boolean(d.stencilReadOnly === true);
        }
      } else if (!d || !d.textureId || d.textureId === SWAPCHAIN_TEXTURE_ID) {
        scratch.depthReadOnly = false;
        scratch.stencilReadOnly = false;
      }
      if (!foundSampleCount && hasRsActiveFormats && rsExt._activePassSampleCount > 0) {
        sampleCount = rsExt._activePassSampleCount;
      }
      scratch.sampleCount = sampleCount;
      ps.activePassFormats = scratch;
      ps.activePipelinePassFormatsChecked = null;
      populateActiveRenderPassAttachmentsFromDecoded(processor, ps, decoded);
    }

    _resolvePassCompatibleRenderPipeline(processor, pipelineId, basePipeline, rsExt) {
      const ps = processor._presentState;
      const passFormats = ps && ps.activePassFormats;
      if (!passFormats || !pipelineId || !basePipeline || !rsExt) {
        return { status: 'ok', pipeline: basePipeline };
      }
      if (processor.pipelines && !processor.pipelines.get(pipelineId)) {
        return { status: 'ok', pipeline: basePipeline };
      }
      const pc = resolvePipelineCodec();
      if (!pc || typeof pc.getOrCreatePassCompatibleRenderPipeline !== 'function') {
        return { status: 'ok', pipeline: basePipeline };
      }
      const pipeMeta =
        ps.activePipelineMeta !== undefined && ps.activePipelineMeta !== null
          ? ps.activePipelineMeta
          : processor._pipelineMeta
            ? processor._pipelineMeta.get(pipelineId) || null
            : null;
      const hasKnownPipeFormats = Boolean(
        pipeMeta &&
          (Array.isArray(pipeMeta.colorFormats) ||
            pipeMeta.depthFormat !== undefined ||
            typeof pipeMeta.sampleCount === 'number')
      );
      if (pipeMeta && pipeMeta.isV2 === false && !hasKnownPipeFormats && !pipeMeta.descriptorTemplate) {
        return { status: 'ok', pipeline: basePipeline };
      }
      if (hasKnownPipeFormats && passFormatsEqual(pipeMeta, passFormats)) {
        return { status: 'ok', pipeline: basePipeline };
      }
      let compat = null;
      try {
        compat = pc.getOrCreatePassCompatibleRenderPipeline(
          rsExt,
          pipelineId,
          passFormats.colorFormats,
          passFormats.depthFormat,
          passFormats.sampleCount,
          Boolean(passFormats.depthReadOnly),
          Boolean(passFormats.stencilReadOnly)
        );
      } catch (err) {
        processor._recordOpValidationError('SetPipeline', err);
        return { status: 'incompatible', pipeline: null };
      }
      if (compat && typeof compat === 'object') {
        if (compat.pending === true || compat.status === 'pending' || compat.status === 'compiling') {
          this._passCompatPendingSkips += 1;
          return { status: 'pending', pipeline: null };
        }
        if (compat.incompatible === true || compat.status === 'incompatible' || compat.skip === true) {
          return { status: 'incompatible', pipeline: null };
        }
        if ('pipeline' in compat) {
          if (compat.pipeline) {
            if (compat.pipeline !== basePipeline) this._passCompatPipelineSwaps += 1;
            return { status: 'ok', pipeline: compat.pipeline };
          }
          this._passCompatPendingSkips += 1;
          return { status: 'pending', pipeline: null };
        }
        if (compat !== basePipeline) this._passCompatPipelineSwaps += 1;
        return { status: 'ok', pipeline: compat };
      }
      // getOrCreatePassCompatibleRenderPipeline explicitly returns null when the pipeline's
      // attachment state (tracked via _pipelineMeta OR internal sidecar) mismatches the active
      // pass and the compatible variant is still compiling or unavailable — never fall back to
      // injecting the incompatible basePipeline.
      this._passCompatPendingSkips += 1;
      return { status: 'pending', pipeline: null };
    }

    _resolveExplicitPipelineLayoutMeta(processor, isCompute, activeId, rsExt) {
      if (!rsExt || !rsExt.pipelineLayoutMeta || activeId === null || activeId === undefined) {
        return null;
      }
      let layoutId = 0;
      if (isCompute) {
        const cMeta = rsExt.computePipelineMeta ? rsExt.computePipelineMeta.get(activeId) || null : null;
        if (cMeta && typeof cMeta.layoutId === 'number' && cMeta.layoutId > 0) {
          layoutId = cMeta.layoutId;
        }
      } else {
        const ps = processor._presentState;
        const pMeta =
          (ps && ps.activePipelineMeta) ||
          (processor._pipelineMeta ? processor._pipelineMeta.get(activeId) || null : null);
        if (pMeta && typeof pMeta.layoutId === 'number' && pMeta.layoutId > 0) {
          layoutId = pMeta.layoutId;
        }
      }
      return layoutId > 0 ? rsExt.pipelineLayoutMeta.get(layoutId) || null : null;
    }

    _isBindGroupRemappedForActivePipeline(bindGroup, bindGroupId, isCompute, activeId, activePipe, rsExt) {
      if (!bindGroup || !activePipe) return false;
      if (bindGroup._remappedForPipeline === activePipe) return true;
      if (bindGroup._remappedForPipeline !== undefined && bindGroup._remappedForPipeline !== activePipe) {
        return false;
      }
      if (!bindGroup._aliasDesc) {
        return false;
      }
      if (rsExt && rsExt._remapFastIndex && activeId !== null && activeId !== undefined) {
        const fastHit = rsExt._remapFastIndex.get(Boolean(isCompute), activeId, bindGroupId || 0);
        if (fastHit && fastHit.value === bindGroup) {
          bindGroup._remappedForPipeline = activePipe;
          return true;
        }
      }
      if (bindGroup._aliasDesc.layout && typeof activePipe.getBindGroupLayout === 'function') {
        try {
          const bgl0 = activePipe.getBindGroupLayout(0);
          if (bgl0 && bindGroup._aliasDesc.layout === bgl0) {
            bindGroup._remappedForPipeline = activePipe;
            return true;
          }
        } catch (_) {
          // Ignore getBindGroupLayout errors and fall through to cache index lookup.
        }
      }
      if (
        rsExt &&
        rsExt._remappedBgByPipelineKey &&
        rsExt.remappedBindGroups &&
        activeId !== null &&
        activeId !== undefined
      ) {
        const pipeKey = `${isCompute ? 'c' : 'r'}:${activeId}`;
        const keySet = rsExt._remappedBgByPipelineKey.get(pipeKey);
        if (keySet && keySet.size > 0) {
          for (const k of keySet) {
            if (rsExt.remappedBindGroups.get(k) === bindGroup) {
              bindGroup._remappedForPipeline = activePipe;
              return true;
            }
          }
        }
      }
      return false;
    }

    _tryRebindRawExplicitBindGroup(
      processor,
      pass,
      groupIndex,
      bindGroupId,
      expectedBglId,
      rsExt,
      deferBind = false
    ) {
      if (!pass || !bindGroupId || !processor.bindGroups) return null;
      const rawBg = processor.bindGroups.get(bindGroupId) || null;
      if (!rawBg || rawBg.destroyed === true || rawBg._remappedForPipeline || rawBg._aliasDesc) {
        return null;
      }
      const rawDesc =
        rsExt && rsExt.bindGroupDescriptors ? rsExt.bindGroupDescriptors.get(bindGroupId) || null : null;
      if (expectedBglId > 0) {
        const rawLayoutId = rawDesc && typeof rawDesc.layoutId === 'number' ? rawDesc.layoutId : 0;
        if (rawLayoutId > 0 && !areBglEntriesCompatible(rsExt, rawLayoutId, expectedBglId)) {
          return null;
        }
      }
      const ps = processor._presentState;
      let dyn = ps && ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[groupIndex] : null;
      const requiredDynCount =
        rawDesc && Array.isArray(rawDesc.dynamicSlotMeta) ? rawDesc.dynamicSlotMeta.length : 0;
      if (requiredDynCount > 0) {
        if (!dyn || dyn.length !== requiredDynCount) {
          return null;
        }
        if (rsExt && typeof rsExt._sanitizeExplicitDynamicOffsets === 'function') {
          dyn = rsExt._sanitizeExplicitDynamicOffsets(bindGroupId, rawDesc, dyn);
        }
      } else {
        dyn = null;
      }
      if (deferBind && ps && groupIndex >= 0 && groupIndex < 4) {
        const bit = 1 << groupIndex;
        if (ps.activeGroupBindGroups) ps.activeGroupBindGroups[groupIndex] = rawBg;
        if (rawDesc && ps.activeGroupDescs) ps.activeGroupDescs[groupIndex] = rawDesc;
        if (ps.activeGroupDynamicOffsets) ps.activeGroupDynamicOffsets[groupIndex] = dyn;
        ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask | bit) >>> 0;
        ps.deferredRenderBindGroupIsRemappedMask = (ps.deferredRenderBindGroupIsRemappedMask & ~bit) >>> 0;
        ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
        ps.passHasAppliedAliasRemap = false;
        this._explicitBgRebinds += 1;
        return rawBg;
      }
      try {
        processor._passSetBindGroup(pass, groupIndex, rawBg, dyn);
      } catch (err) {
        processor._recordOpValidationError('SetBindGroup', err);
        return null;
      }
      if (ps && ps.activeGroupBindGroups && groupIndex >= 0 && groupIndex < 4) {
        const bit = 1 << groupIndex;
        ps.activeGroupBindGroups[groupIndex] = rawBg;
        if (rawDesc) ps.activeGroupDescs[groupIndex] = rawDesc;
        ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~bit) >>> 0;
        ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~bit) >>> 0;
        ps.deferredRenderBindGroupIsRemappedMask = (ps.deferredRenderBindGroupIsRemappedMask & ~bit) >>> 0;
        ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
        ps.passHasAppliedAliasRemap = false;
      }
      if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
        rsExt._recordPassBindGroup(pass, groupIndex, rawBg, dyn, ps ? ps.activePassKind : null);
      }
      this._explicitBgRebinds += 1;
      return rawBg;
    }

    _resolveExplicitRequiredGroupsMask(processor, isCompute, activeId, activePipe, rsExt) {
      let mask = 0;
      const plMeta = rsExt
        ? this._resolveExplicitPipelineLayoutMeta(processor, isCompute, activeId, rsExt)
        : null;
      if (plMeta) {
        const groupBglIds = Array.isArray(plMeta.groupBglIds) ? plMeta.groupBglIds : null;
        const reqMask = typeof plMeta.requiredGroupsMask === 'number' ? plMeta.requiredGroupsMask : 0;
        const bglMap = rsExt && rsExt.bindGroupLayouts ? rsExt.bindGroupLayouts : null;
        const maxGroup = groupBglIds ? Math.min(4, groupBglIds.length) : 4;
        for (let g = 0; g < maxGroup; g += 1) {
          const expectedBglId = groupBglIds && g < groupBglIds.length ? groupBglIds[g] || 0 : 0;
          const bglRec = expectedBglId > 0 && bglMap ? bglMap.get(expectedBglId) || null : null;
          const isEmptyBgl = Boolean(
            bglRec && Array.isArray(bglRec.entries) && bglRec.entries.length === 0
          );
          if ((reqMask & (1 << g)) !== 0 || (expectedBglId > 0 && !isEmptyBgl)) {
            mask |= 1 << g;
          }
        }
        return mask;
      }
      const bgls =
        activePipe &&
        activePipe.desc &&
        activePipe.desc.layout &&
        Array.isArray(activePipe.desc.layout.bindGroupLayouts)
          ? activePipe.desc.layout.bindGroupLayouts
          : null;
      if (bgls) {
        const maxGroup = Math.min(4, bgls.length);
        for (let g = 0; g < maxGroup; g += 1) {
          const bgl = bgls[g];
          if (bgl && Array.isArray(bgl.entries) && bgl.entries.length > 0) {
            mask |= 1 << g;
          }
        }
      }
      return mask;
    }

    _resolveAutoComputeRequiredGroupsMask(processor, activeId, activePipe, rsExt) {
      let mask = 0;
      const bgCodec = resolveBindGroupCodec();
      const cMeta =
        rsExt && rsExt.computePipelineMeta && activeId !== null && activeId !== undefined
          ? rsExt.computePipelineMeta.get(activeId) || null
          : null;
      const origPlMeta =
        cMeta &&
        typeof cMeta.layoutId === 'number' &&
        cMeta.layoutId > 0 &&
        rsExt &&
        rsExt.pipelineLayoutMeta
          ? rsExt.pipelineLayoutMeta.get(cMeta.layoutId) || null
          : null;
      for (let g = 0; g < 4; g += 1) {
        const wgslBindings =
          bgCodec && rsExt && typeof bgCodec.resolvePipelineWgslBindingsForGroup === 'function'
            ? bgCodec.resolvePipelineWgslBindingsForGroup(rsExt, true, activeId, g)
            : null;
        if (Array.isArray(wgslBindings)) {
          if (wgslBindings.length > 0) {
            mask |= 1 << g;
          }
          continue;
        }
        if (origPlMeta && ((origPlMeta.requiredGroupsMask || 0) & (1 << g)) !== 0) {
          mask |= 1 << g;
          continue;
        }
        if (activePipe && typeof activePipe.getBindGroupLayout === 'function') {
          try {
            const bgl = activePipe.getBindGroupLayout(g);
            if (bgl && Array.isArray(bgl.entries) && bgl.entries.length > 0) {
              mask |= 1 << g;
            }
          } catch (_) {
            // Unused group on layout:'auto' pipeline.
          }
        }
      }
      return mask;
    }

    _bindExplicitGroupOnPass(processor, pass, groupIndex, bg, bgId, bgDesc, rsExt, isCompute) {
      if (!pass || !isLiveBindGroup(bg) || bg._remappedForPipeline || bg._aliasDesc) {
        return false;
      }
      const ps = processor._presentState;
      let dyn =
        ps && ps.activeGroupDynamicOffsets && groupIndex >= 0 && groupIndex < 4
          ? ps.activeGroupDynamicOffsets[groupIndex]
          : null;
      const requiredDynCount =
        bgDesc && Array.isArray(bgDesc.dynamicSlotMeta) ? bgDesc.dynamicSlotMeta.length : 0;
      if (requiredDynCount > 0) {
        if (!dyn || dyn.length !== requiredDynCount) {
          return false;
        }
        dyn = this._sanitizeDynamicOffsetsForGroup(
          processor,
          rsExt,
          bgId || 0,
          bgDesc,
          dyn,
          SKIP_TELEMETRY_SANITIZE_OPTS
        );
      } else if (bgDesc && Array.isArray(bgDesc.dynamicSlotMeta)) {
        dyn = null;
      }
      try {
        processor._passSetBindGroup(pass, groupIndex, bg, dyn);
      } catch (err) {
        processor._recordOpValidationError('SetBindGroup', err);
        return false;
      }
      if (ps && ps.activeGroupBindGroups && groupIndex >= 0 && groupIndex < 4) {
        ps.activeGroupBindGroups[groupIndex] = bg;
        if (bgDesc) ps.activeGroupDescs[groupIndex] = bgDesc;
        ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
        ps.passHasAppliedAliasRemap = false;
      }
      if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
        rsExt._recordPassBindGroup(pass, groupIndex, bg, dyn, isCompute ? 'compute' : 'render');
      }
      this._explicitBgRebinds += 1;
      return true;
    }

    _rebindActiveComputeBindGroups(
      processor,
      pass,
      rsExt,
      remapped = null,
      remappedDyn = null,
      pipelineIdHint = null
    ) {
      const ps = processor._presentState;
      if (!ps || !pass) return;
      const targetPipeId =
        pipelineIdHint !== null && pipelineIdHint !== undefined
          ? pipelineIdHint
          : ps.activeComputePipelineId;
      const targetPipe =
        targetPipeId !== null && targetPipeId !== undefined
          ? ps.activeComputePipelineId === targetPipeId && ps.activeComputePipeline
            ? ps.activeComputePipeline
            : processor.computePipelines
              ? processor.computePipelines.get(targetPipeId) || null
              : null
          : null;
      const bgCodec = resolveBindGroupCodec();
      const isAuto = Boolean(
        targetPipe &&
          rsExt &&
          bgCodec &&
          typeof bgCodec.isPipelineAutoLayout === 'function' &&
          bgCodec.isPipelineAutoLayout(rsExt, true, targetPipeId, targetPipe)
      );
      const plMeta =
        targetPipe && !isAuto && rsExt
          ? this._resolveExplicitPipelineLayoutMeta(processor, true, targetPipeId, rsExt)
          : null;
      const groupBglIds = plMeta && Array.isArray(plMeta.groupBglIds) ? plMeta.groupBglIds : null;
      const requiredMask =
        plMeta && typeof plMeta.requiredGroupsMask === 'number' ? plMeta.requiredGroupsMask : 0;
      const bglMap = rsExt && rsExt.bindGroupLayouts ? rsExt.bindGroupLayouts : null;

      for (let g = 0; g < 4; g += 1) {
        const remappedBg = getRemappedBgForSlot(remapped, g);
        const origBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        let gId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        let gDesc =
          (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
          (rsExt && rsExt.bindGroupDescriptors && gId > 0
            ? rsExt.bindGroupDescriptors.get(gId) || null
            : null);
        let fallbackFrameBg = null;
        let fallbackFrameDyn = null;
        if (
          !isLiveBindGroup(origBg) &&
          gId === 0 &&
          g > 0 &&
          ps.frameGroupBindGroups
        ) {
          const fBg = ps.frameGroupBindGroups[g];
          if (isLiveBindGroup(fBg) && !fBg._remappedForPipeline && !fBg._aliasDesc) {
            fallbackFrameBg = fBg;
            gId = ps.frameGroupIds ? ps.frameGroupIds[g] : 0;
            gDesc =
              (ps.frameGroupDescs ? ps.frameGroupDescs[g] : null) ||
              (rsExt && rsExt.bindGroupDescriptors && gId > 0
                ? rsExt.bindGroupDescriptors.get(gId) || null
                : null);
            fallbackFrameDyn = ps.frameGroupDynamicOffsets ? ps.frameGroupDynamicOffsets[g] : null;
          }
        }

        let bg = null;
        let isAutoRemapped = false;
        let usedRemapped = false;

        if (isLiveBindGroup(remappedBg)) {
          const origIsAuto = Boolean(origBg && (origBg._aliasDesc || origBg._remappedForPipeline));
          if (!targetPipe || isAuto === origIsAuto || (!isAuto && !origIsAuto)) {
            bg = remappedBg;
            isAutoRemapped = origIsAuto;
            usedRemapped = true;
          }
        }

        if (!bg && targetPipe) {
          if (isAuto) {
            if (
              isLiveBindGroup(origBg) &&
              (origBg._remappedForPipeline === targetPipe || origBg._v1DirectForPipeline === targetPipe)
            ) {
              bg = origBg;
              isAutoRemapped = Boolean(origBg._remappedForPipeline === targetPipe);
            }
          } else {
            const expectedBglId = groupBglIds && g < groupBglIds.length ? groupBglIds[g] || 0 : 0;
            const bglRec = expectedBglId > 0 && bglMap ? bglMap.get(expectedBglId) || null : null;
            const isEmptyBgl = Boolean(
              bglRec && Array.isArray(bglRec.entries) && bglRec.entries.length === 0
            );
            const isRequired =
              (requiredMask & (1 << g)) !== 0 || (expectedBglId > 0 && !isEmptyBgl);
            if (!plMeta || isRequired || expectedBglId > 0) {
              let cand =
                isLiveBindGroup(origBg) && !origBg._remappedForPipeline && !origBg._aliasDesc
                  ? origBg
                  : fallbackFrameBg;
              if (!cand && gId > 0 && processor.bindGroups) {
                const rawBg = processor.bindGroups.get(gId) || null;
                if (isLiveBindGroup(rawBg) && !rawBg._remappedForPipeline && !rawBg._aliasDesc) {
                  cand = rawBg;
                }
              }
              if (cand) {
                let compat = true;
                if (expectedBglId > 0) {
                  const actualBglId =
                    gDesc && typeof gDesc.layoutId === 'number' ? gDesc.layoutId : 0;
                  if (actualBglId > 0 && !areBglEntriesCompatible(rsExt, actualBglId, expectedBglId)) {
                    compat = false;
                  }
                }
                if (compat) {
                  bg = cand;
                }
              }
            }
          }
        }

        if (!bg) continue;

        let dyn = isAutoRemapped
          ? null
          : getRemappedBgForSlot(remappedDyn, g) ||
            (fallbackFrameBg && bg === fallbackFrameBg
              ? fallbackFrameDyn
              : ps.activeGroupDynamicOffsets
                ? ps.activeGroupDynamicOffsets[g]
                : null);
        if (!isAutoRemapped) {
          const requiredDynCount =
            gDesc && Array.isArray(gDesc.dynamicSlotMeta) ? gDesc.dynamicSlotMeta.length : 0;
          if (requiredDynCount > 0) {
            if (!dyn || dyn.length !== requiredDynCount) {
              continue;
            }
            dyn = this._sanitizeDynamicOffsetsForGroup(
              processor,
              rsExt,
              gId,
              gDesc,
              dyn,
              SKIP_TELEMETRY_SANITIZE_OPTS
            );
          } else if (gDesc && Array.isArray(gDesc.dynamicSlotMeta)) {
            dyn = null;
          } else if (dyn && dyn.length > 0 && gDesc) {
            dyn = this._sanitizeDynamicOffsetsForGroup(
              processor,
              rsExt,
              gId,
              gDesc,
              dyn,
              SKIP_TELEMETRY_SANITIZE_OPTS
            );
          }
        }
        try {
          processor._passSetBindGroup(pass, g, bg, dyn);
          if (usedRemapped) {
            ps.passHasAppliedAliasRemap = true;
          } else if (ps.activeGroupBindGroups && !isLiveBindGroup(ps.activeGroupBindGroups[g])) {
            ps.activeGroupBindGroups[g] = bg;
            if (gId > 0 && ps.activeGroupIds && !ps.activeGroupIds[g]) {
              ps.activeGroupIds[g] = gId;
            }
            if (gDesc && ps.activeGroupDescs && !ps.activeGroupDescs[g]) {
              ps.activeGroupDescs[g] = gDesc;
            }
            if (dyn && ps.activeGroupDynamicOffsets && !ps.activeGroupDynamicOffsets[g]) {
              ps.activeGroupDynamicOffsets[g] = dyn;
            }
          }
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(pass, g, bg, dyn, 'compute');
          }
        } catch (err) {
          processor._recordOpValidationError('SetBindGroup', err);
        }
      }
    }

    _verifyComputePassBindGroupsBeforeDispatch(processor, pass, activeComputeId, opName, rsExt) {
      const ps = processor._presentState;
      if (!ps || !pass) return false;
      const activePipe =
        ps.activeComputePipeline ||
        (activeComputeId !== null && activeComputeId !== undefined && processor.computePipelines
          ? processor.computePipelines.get(activeComputeId) || null
          : null);
      if (!activePipe || activePipe.destroyed === true) return false;

      const bgCodec = resolveBindGroupCodec();
      const isAuto = Boolean(
        rsExt &&
          bgCodec &&
          typeof bgCodec.isPipelineAutoLayout === 'function' &&
          bgCodec.isPipelineAutoLayout(rsExt, true, activeComputeId, activePipe)
      );
      const requiredMask = isAuto
        ? this._resolveAutoComputeRequiredGroupsMask(processor, activeComputeId, activePipe, rsExt)
        : this._resolveExplicitRequiredGroupsMask(
            processor,
            true,
            activeComputeId,
            activePipe,
            rsExt
          );
      if (requiredMask === 0) return true;

      const passBgs = processor._activePassState ? processor._activePassState.bindGroups : null;
      const plMeta =
        !isAuto && rsExt
          ? this._resolveExplicitPipelineLayoutMeta(processor, true, activeComputeId, rsExt)
          : null;
      const groupBglIds = plMeta && Array.isArray(plMeta.groupBglIds) ? plMeta.groupBglIds : null;

      for (let g = 0; g < 4; g += 1) {
        if ((requiredMask & (1 << g)) === 0) continue;
        const curPassBg = passBgs ? passBgs[g] : null;
        if (isLiveBindGroup(curPassBg)) continue;

        // Last-chance physical recovery onto `pass` for slot `g`.
        if (!isAuto) {
          const expectedBglId = groupBglIds && g < groupBglIds.length ? groupBglIds[g] || 0 : 0;
          const curActiveBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
          const bgId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
          const bgDesc =
            (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
            (rsExt && rsExt.bindGroupDescriptors && bgId > 0
              ? rsExt.bindGroupDescriptors.get(bgId) || null
              : null);
          let bound = false;
          if (isLiveBindGroup(curActiveBg) && !curActiveBg._remappedForPipeline && !curActiveBg._aliasDesc) {
            const actualBglId = bgDesc && typeof bgDesc.layoutId === 'number' ? bgDesc.layoutId : 0;
            if (
              expectedBglId === 0 ||
              actualBglId === 0 ||
              areBglEntriesCompatible(rsExt, actualBglId, expectedBglId)
            ) {
              bound = this._bindExplicitGroupOnPass(
                processor,
                pass,
                g,
                curActiveBg,
                bgId,
                bgDesc,
                rsExt,
                true
              );
            }
          }
          if (!bound && bgId > 0) {
            bound = Boolean(
              this._tryRebindRawExplicitBindGroup(
                processor,
                pass,
                g,
                bgId,
                expectedBglId,
                rsExt,
                false
              )
            );
          }
        } else {
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask & ~(1 << g)) >>> 0;
          this._ensureAutoLayoutGroupsBound(processor, pass, true, rsExt, false);
        }

        const verifiedBg = passBgs
          ? passBgs[g]
          : ps.activeGroupBindGroups
            ? ps.activeGroupBindGroups[g]
            : null;
        if (!isLiveBindGroup(verifiedBg)) {
          this._bglMismatchDispatchSkips += 1;
          processor._unboundBindGroupCount += 1;
          processor._recordOpValidationError(
            opName,
            `skipped ${opName} on compute pipeline ${activeComputeId}: required @group(${g}) bind group is not bound on active compute pass`
          );
          return false;
        }
      }
      return true;
    }

    _ensureExplicitLayoutGroupsCompatible(processor, pass, isCompute, rsExt, deferBind = false) {
      const ps = processor._presentState;
      const bgCodec = resolveBindGroupCodec();
      if (!ps || !pass || !rsExt) return true;
      const activeId = isCompute ? ps.activeComputePipelineId : ps.activePipelineId;
      if (activeId === null || activeId === undefined) return true;
      const activePipe = isCompute
        ? ps.activeComputePipeline || (processor.computePipelines ? processor.computePipelines.get(activeId) || null : null)
        : ps.activePipeline || (processor.pipelines ? processor.pipelines.get(activeId) || null : null);
      if (!activePipe) return true;
      const isAuto = Boolean(
        bgCodec &&
          typeof bgCodec.isPipelineAutoLayout === 'function' &&
          bgCodec.isPipelineAutoLayout(rsExt, isCompute, activeId, activePipe)
      );
      if (isAuto) return true;

      const plMeta = this._resolveExplicitPipelineLayoutMeta(processor, isCompute, activeId, rsExt);
      const groupBglIds = plMeta && Array.isArray(plMeta.groupBglIds) ? plMeta.groupBglIds : null;
      const requiredMask = plMeta && typeof plMeta.requiredGroupsMask === 'number' ? plMeta.requiredGroupsMask : 0;
      const bglMap = rsExt.bindGroupLayouts || null;
      const maxGroup = groupBglIds ? Math.min(4, groupBglIds.length) : 4;
      const passBgs = processor._activePassState ? processor._activePassState.bindGroups : null;

      for (let g = 0; g < maxGroup; g += 1) {
        const expectedBglId = groupBglIds && g < groupBglIds.length ? groupBglIds[g] || 0 : 0;
        const bglRec = expectedBglId > 0 && bglMap ? bglMap.get(expectedBglId) || null : null;
        const isEmptyExplicitBgl = Boolean(
          bglRec && Array.isArray(bglRec.entries) && bglRec.entries.length === 0
        );
        const isRequired =
          (requiredMask & (1 << g)) !== 0 || (expectedBglId > 0 && !isEmptyExplicitBgl);
        const isDeferredSlot = Boolean(!isCompute && (ps.deferredRenderBindGroupsMask & (1 << g)) !== 0);
        const curPassBg = passBgs ? passBgs[g] : null;
        const curActiveBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        const effectiveBg = isDeferredSlot ? curActiveBg || null : curPassBg || curActiveBg || null;
        const bgId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        const bgDesc =
          (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
          (rsExt.bindGroupDescriptors && bgId > 0 ? rsExt.bindGroupDescriptors.get(bgId) || null : null);

        const isAutoRemappedBg = Boolean(
          effectiveBg && (effectiveBg._remappedForPipeline || effectiveBg._aliasDesc)
        );
        if (isAutoRemappedBg) {
          const recovered = this._tryRebindRawExplicitBindGroup(
            processor,
            pass,
            g,
            bgId,
            expectedBglId,
            rsExt,
            deferBind
          );
          if (recovered) {
            continue;
          }
          if (isRequired || !plMeta) {
            if (isCompute) processor._unboundBindGroupCount += 1;
            return false;
          }
          continue;
        }

        if (expectedBglId > 0 && effectiveBg) {
          const actualBglId = bgDesc && typeof bgDesc.layoutId === 'number' ? bgDesc.layoutId : 0;
          if (actualBglId > 0 && !areBglEntriesCompatible(rsExt, actualBglId, expectedBglId)) {
            const recovered = this._tryRebindRawExplicitBindGroup(
              processor,
              pass,
              g,
              bgId,
              expectedBglId,
              rsExt,
              deferBind
            );
            if (recovered) {
              continue;
            }
            return false;
          }
        }

        // For compute dispatches, every required group 0..3 MUST be physically bound on `pass`
        // (`processor._activePassState.bindGroups[g]`). Bind compatible `ps.activeGroupBindGroups[g]`
        // or recover from `processor.bindGroups` if missing; otherwise skip cleanly so Dawn never
        // encodes `No bind group set at group index g`.
        if (isCompute && isRequired) {
          const boundOnPass = passBgs ? isLiveBindGroup(passBgs[g]) : isLiveBindGroup(effectiveBg);
          if (!boundOnPass) {
            let recovered = false;
            if (isLiveBindGroup(curActiveBg) && !curActiveBg._remappedForPipeline && !curActiveBg._aliasDesc) {
              recovered = this._bindExplicitGroupOnPass(
                processor,
                pass,
                g,
                curActiveBg,
                bgId,
                bgDesc,
                rsExt,
                true
              );
            }
            if (!recovered && bgId > 0) {
              recovered = Boolean(
                this._tryRebindRawExplicitBindGroup(
                  processor,
                  pass,
                  g,
                  bgId,
                  expectedBglId,
                  rsExt,
                  false
                )
              );
            }
            if (
              !recovered &&
              ps.frameGroupBindGroups &&
              (g > 0 ||
                (ps.frameGroupPassKinds &&
                  (ps.frameGroupPassKinds[0] === 'compute' ||
                    ps.frameGroupPassKinds[0] === 'prepass')))
            ) {
              const fBg = ps.frameGroupBindGroups[g];
              const fId = ps.frameGroupIds ? ps.frameGroupIds[g] : 0;
              const fDesc =
                (ps.frameGroupDescs ? ps.frameGroupDescs[g] : null) ||
                (rsExt.bindGroupDescriptors && fId > 0
                  ? rsExt.bindGroupDescriptors.get(fId) || null
                  : null);
              if (isLiveBindGroup(fBg) && !fBg._remappedForPipeline && !fBg._aliasDesc) {
                const fLayoutId = fDesc && typeof fDesc.layoutId === 'number' ? fDesc.layoutId : 0;
                if (
                  expectedBglId === 0 ||
                  fLayoutId === 0 ||
                  areBglEntriesCompatible(rsExt, fLayoutId, expectedBglId)
                ) {
                  if (ps.activeGroupDynamicOffsets && ps.frameGroupDynamicOffsets) {
                    ps.activeGroupDynamicOffsets[g] = ps.frameGroupDynamicOffsets[g];
                  }
                  recovered = this._bindExplicitGroupOnPass(
                    processor,
                    pass,
                    g,
                    fBg,
                    fId,
                    fDesc,
                    rsExt,
                    true
                  );
                  if (recovered && fId > 0 && ps.activeGroupIds) {
                    ps.activeGroupIds[g] = fId;
                  }
                }
              }
            }
            const nowBound = passBgs
              ? isLiveBindGroup(passBgs[g])
              : isLiveBindGroup(ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null);
            if (!nowBound) {
              processor._unboundBindGroupCount += 1;
              return false;
            }
          }
        }
      }
      return true;
    }

    _applyBindGroupWithAutoLayoutGuard(
      processor,
      pass,
      isCompute,
      groupIndex,
      bindGroupId,
      bindGroup,
      bindGroupDesc,
      dynamicOffsets,
      isAlreadyRemapped,
      rsExt,
      runCmdFn,
      passControl,
      deferRenderCmd = null
    ) {
      const ps = processor._presentState;
      if (deferRenderCmd && deferRenderCmd._isNoopBindGroup === true) {
        return { handled: true, remappedBg: null, overLimits: false, isNoop: true };
      }
      const isRenderDeferSlot = Boolean(
        !isCompute && pass && ps && Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 4
      );
      const isFromV2 = Boolean(runCmdFn || deferRenderCmd);
      const prevBit = isRenderDeferSlot ? 1 << groupIndex : 0;
      const prevWasDeferred = Boolean(isRenderDeferSlot && (ps.deferredRenderBindGroupsMask & prevBit) !== 0);
      const prevActiveBg =
        isRenderDeferSlot && ps.activeGroupBindGroups ? ps.activeGroupBindGroups[groupIndex] : null;
      const prevActiveDyn =
        isRenderDeferSlot && ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[groupIndex] : null;
      const prevStateGen = ps ? ps.bindGroupStateGen || 0 : 0;

      const sanitizedOffsets = this._recordActiveGroupSlot(
        processor,
        groupIndex,
        bindGroupId,
        bindGroup,
        bindGroupDesc,
        dynamicOffsets,
        runCmdFn ? SKIP_TELEMETRY_SANITIZE_OPTS : null
      );
      const bgCodec = resolveBindGroupCodec();
      const activeId = isCompute ? ps.activeComputePipelineId : ps.activePipelineId;
      const activePipe = isCompute
        ? ps.activeComputePipeline || (activeId !== null ? processor.computePipelines.get(activeId) || null : null)
        : ps.activePipeline || (activeId !== null ? processor.pipelines.get(activeId) || null : null);
      const isAuto = Boolean(
        bgCodec &&
          typeof bgCodec.isPipelineAutoLayout === 'function' &&
          activePipe &&
          bgCodec.isPipelineAutoLayout(rsExt, isCompute, activeId, activePipe)
      );
      const recordDeferredSlot = (effBg, effDesc, effDyn, isRemappedFlag) => {
        if (!effBg) {
          ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
          return { handled: true, remappedBg: null, overLimits: false, deferred: true };
        }
        ps.activeGroupBindGroups[groupIndex] = effBg;
        if (effDesc) ps.activeGroupDescs[groupIndex] = effDesc;
        ps.activeGroupDynamicOffsets[groupIndex] = effDyn;
        if (
          prevWasDeferred &&
          prevActiveBg === effBg &&
          effBg.destroyed !== true &&
          dynamicOffsetsEqual(prevActiveDyn, effDyn)
        ) {
          if (isFromV2) {
            if (
              rsExt &&
              rsExt.elideRedundantState &&
              !rsExt._flushHasV1BindGroup &&
              (!isRemappedFlag || rsExt.elideRemappedBindGroups)
            ) {
              rsExt.telemetry.elidedBindGroupSets += 1;
            }
          } else {
            processor._redundantStateCallsSkipped += 1;
            processor._redundantStateSkippedBreakdown.bindGroup += 1;
          }
          ps.bindGroupStateGen = prevStateGen;
        }
        ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask | prevBit) >>> 0;
        if (isFromV2) {
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask | prevBit) >>> 0;
        } else {
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
        }
        if (isRemappedFlag) {
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask | prevBit) >>> 0;
        } else {
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
        }
        const writableTexIds =
          (effDesc && effDesc.writableStorageTexIds) ||
          (effBg && effBg._aliasDesc && effBg._aliasDesc.writableStorageTexIds) ||
          (bindGroupDesc && bindGroupDesc.writableStorageTexIds) ||
          null;
        if (writableTexIds) {
          const twins = (rsExt && rsExt._textureTwins) || processor._textureTwins || null;
          if (twins && typeof twins.markTextureWritten === 'function') {
            for (let ti = 0; ti < writableTexIds.length; ti += 1) {
              twins.markTextureWritten(writableTexIds[ti]);
            }
          }
        }
        return { handled: true, remappedBg: effBg, overLimits: false, deferred: true };
      };

      if (!isAuto) {
        // Never bind a bind group remapped for a layout:'auto' pipeline onto an explicit pipeline;
        // recover the raw explicit bind group if its layout matches, otherwise skip binding cleanly
        // so the dispatch/draw guard catches it without emitting a mismatched BGL WebGPU error.
        if (activePipe && bindGroup && (bindGroup._remappedForPipeline || bindGroup._aliasDesc)) {
          const plMeta = this._resolveExplicitPipelineLayoutMeta(processor, isCompute, activeId, rsExt);
          const expectedBglId =
            plMeta && Array.isArray(plMeta.groupBglIds) && groupIndex >= 0 && groupIndex < plMeta.groupBglIds.length
              ? plMeta.groupBglIds[groupIndex] || 0
              : 0;
          const recovered = this._tryRebindRawExplicitBindGroup(
            processor,
            pass,
            groupIndex,
            bindGroupId,
            expectedBglId,
            rsExt,
            isRenderDeferSlot
          );
          if (recovered) {
            if (isRenderDeferSlot) {
              if (isFromV2) {
                ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask | prevBit) >>> 0;
              } else {
                ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
              }
            }
            return { handled: true, remappedBg: recovered, overLimits: false, deferred: isRenderDeferSlot };
          }
          if (isRenderDeferSlot) {
            ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
            ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
            ps.deferredRenderBindGroupIsRemappedMask =
              (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
          }
          return { handled: true, remappedBg: null, overLimits: false, unbound: true };
        }
        const effectiveDesc =
          (bindGroup && bindGroup._aliasDesc) ||
          (ps && ps.activeGroupDescs && groupIndex >= 0 && groupIndex < 4 ? ps.activeGroupDescs[groupIndex] : null) ||
          bindGroupDesc ||
          null;
        if (isRenderDeferSlot && !canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId)) {
          let effBg = bindGroup || null;
          let effDesc = effectiveDesc;
          let effDyn = sanitizedOffsets;
          if (deferRenderCmd && typeof deferRenderCmd.resolveForDeferredBind === 'function') {
            const resolved = deferRenderCmd.resolveForDeferredBind(
              passControl,
              this._scratchDeferredBindResolve
            );
            effBg = resolved.bindGroup;
            effDesc = resolved.bindGroupDesc || effDesc;
            effDyn = resolved.dynamicOffsets;
          }
          return recordDeferredSlot(effBg, effDesc, effDyn, false);
        }
        if (runCmdFn) {
          runCmdFn(passControl);
        } else if (pass && bindGroup) {
          processor._passSetBindGroup(pass, groupIndex, bindGroup, sanitizedOffsets);
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(
              pass,
              groupIndex,
              bindGroup,
              sanitizedOffsets,
              isCompute ? 'compute' : 'render'
            );
          }
        }
        if (isRenderDeferSlot) {
          ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
          recordSingleBindGroupReadUsages(processor, ps, effectiveDesc, bindGroupId);
        }
        return { handled: true, remappedBg: bindGroup, overLimits: false };
      }
      const isPassCompatVariant = Boolean(
        !isCompute &&
          activeId !== null &&
          activePipe &&
          processor.pipelines &&
          activePipe !== processor.pipelines.get(activeId)
      );
      if (
        isAlreadyRemapped &&
        !isPassCompatVariant &&
        this._isBindGroupRemappedForActivePipeline(bindGroup, bindGroupId, isCompute, activeId, activePipe, rsExt)
      ) {
        bindGroup._remappedForPipeline = activePipe;
        const effectiveDesc =
          bindGroup._aliasDesc ||
          (ps && ps.activeGroupDescs && groupIndex >= 0 && groupIndex < 4 ? ps.activeGroupDescs[groupIndex] : null) ||
          bindGroupDesc ||
          null;
        if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | (1 << groupIndex)) >>> 0;
        }
        if (isRenderDeferSlot && !canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId)) {
          return recordDeferredSlot(bindGroup, bindGroupDesc || null, null, true);
        }
        if (runCmdFn) {
          runCmdFn(passControl);
        } else if (pass && bindGroup) {
          processor._passSetBindGroup(pass, groupIndex, bindGroup, null);
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(pass, groupIndex, bindGroup, null, isCompute ? 'compute' : 'render');
          }
        }
        if (isRenderDeferSlot) {
          ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
          recordSingleBindGroupReadUsages(processor, ps, effectiveDesc, bindGroupId);
        }
        return { handled: true, remappedBg: bindGroup, overLimits: false };
      }
      // For v1 bind groups (layoutId === 0) at group 0 on a non-remap v1 auto pipeline, preserve
      // direct bind if the bind group's layout already matches pipeline.getBindGroupLayout(0).
      if (
        groupIndex === 0 &&
        bindGroup &&
        (!bindGroupDesc || !bindGroupDesc.layoutId) &&
        !(isCompute
          ? rsExt && rsExt.computePipelineMeta && rsExt.computePipelineMeta.get(activeId)?.autoLayoutRemap
          : rsExt && rsExt.renderPipelineAutoLayoutMeta && rsExt.renderPipelineAutoLayoutMeta.get(activeId)?.autoLayoutRemap)
      ) {
        let bgl0 = null;
        try {
          bgl0 = typeof activePipe.getBindGroupLayout === 'function' ? activePipe.getBindGroupLayout(0) : null;
        } catch (_) {
          bgl0 = null;
        }
        const bgLayout = (bindGroup.desc && bindGroup.desc.layout) || (bindGroupDesc && bindGroupDesc.layout) || null;
        if (bgl0 && bgLayout === bgl0) {
          bindGroup._v1DirectForPipeline = activePipe;
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | 1) >>> 0;
          const effectiveDesc =
            bindGroup._aliasDesc ||
            (ps && ps.activeGroupDescs ? ps.activeGroupDescs[0] : null) ||
            bindGroupDesc ||
            null;
          if (isRenderDeferSlot && !canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId)) {
            let effBg = bindGroup;
            let effDesc = effectiveDesc;
            let effDyn = sanitizedOffsets;
            if (deferRenderCmd && typeof deferRenderCmd.resolveForDeferredBind === 'function') {
              const resolved = deferRenderCmd.resolveForDeferredBind(
                passControl,
                this._scratchDeferredBindResolve
              );
              effBg = resolved.bindGroup;
              effDesc = resolved.bindGroupDesc || effDesc;
              effDyn = resolved.dynamicOffsets;
            }
            return recordDeferredSlot(effBg, effDesc, effDyn, false);
          }
          if (runCmdFn) {
            runCmdFn(passControl);
          } else if (pass) {
            processor._passSetBindGroup(pass, 0, bindGroup, sanitizedOffsets);
            if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
              rsExt._recordPassBindGroup(
                pass,
                0,
                bindGroup,
                sanitizedOffsets,
                isCompute ? 'compute' : 'render'
              );
            }
          }
          if (isRenderDeferSlot) {
            ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
            ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
            ps.deferredRenderBindGroupIsRemappedMask =
              (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
            recordSingleBindGroupReadUsages(processor, ps, effectiveDesc, bindGroupId);
          }
          return { handled: true, remappedBg: bindGroup, overLimits: false };
        }
      }

      const resolvedDesc =
        bindGroupDesc ||
        (rsExt && typeof bgCodec.resolveBindGroupDescriptor === 'function'
          ? bgCodec.resolveBindGroupDescriptor(rsExt, bindGroupId)
          : null);
      const wgslBindings =
        typeof bgCodec.resolvePipelineWgslBindingsForGroup === 'function'
          ? bgCodec.resolvePipelineWgslBindingsForGroup(rsExt, isCompute, activeId, groupIndex)
          : null;
      const remapRes =
        rsExt && typeof bgCodec.remapBindGroupForAutoLayout === 'function'
          ? bgCodec.remapBindGroupForAutoLayout(
              rsExt,
              isCompute,
              activeId,
              activePipe,
              groupIndex,
              wgslBindings,
              bindGroupId,
              resolvedDesc,
              dynamicOffsets,
              this._scratchAutoRemapResult
            )
          : { status: 'empty', bindGroup: null };
      if (remapRes.status === 'ok' && remapRes.bindGroup) {
        remapRes.bindGroup._remappedForPipeline = activePipe;
        const effectiveDesc = remapRes.bindGroup._aliasDesc || resolvedDesc || null;
        if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | (1 << groupIndex)) >>> 0;
          if (groupIndex < 4) {
            ps.activeGroupBindGroups[groupIndex] = remapRes.bindGroup;
          }
        }
        if (isRenderDeferSlot && !canEmitRenderBindGroupImmediately(processor, ps, effectiveDesc, bindGroupId)) {
          return recordDeferredSlot(remapRes.bindGroup, resolvedDesc, null, true);
        }
        if (pass) {
          processor._passSetBindGroup(pass, groupIndex, remapRes.bindGroup, null);
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(
              pass,
              groupIndex,
              remapRes.bindGroup,
              null,
              isCompute ? 'compute' : 'render'
            );
          }
        }
        if (isRenderDeferSlot) {
          ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
          recordSingleBindGroupReadUsages(processor, ps, effectiveDesc, bindGroupId);
        }
        return { handled: true, remappedBg: remapRes.bindGroup, overLimits: false };
      }
      if (remapRes.status === 'over_limit') {
        if (isRenderDeferSlot) {
          ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
          ps.deferredRenderBindGroupIsRemappedMask =
            (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
        }
        if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
          ps.overLimitGroupsMask = (ps.overLimitGroupsMask | (1 << groupIndex)) >>> 0;
        }
        return { handled: true, remappedBg: null, overLimits: true };
      }
      // Unused group index on a layout:'auto' pipeline (or getBindGroupLayout threw): skip cleanly,
      // and unset any stale bind group left in that slot by a prior pipeline in the same pass.
      if (isRenderDeferSlot) {
        ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask & ~prevBit) >>> 0;
        ps.deferredRenderBindGroupFromV2Mask = (ps.deferredRenderBindGroupFromV2Mask & ~prevBit) >>> 0;
        ps.deferredRenderBindGroupIsRemappedMask = (ps.deferredRenderBindGroupIsRemappedMask & ~prevBit) >>> 0;
      }
      if (
        pass &&
        processor._activePassState &&
        Number.isInteger(groupIndex) &&
        groupIndex >= 0 &&
        groupIndex < 4 &&
        processor._activePassState.bindGroups[groupIndex] !== null
      ) {
        try {
          processor._passSetBindGroup(pass, groupIndex, null, null);
        } catch (_) {
          processor._activePassState.bindGroups[groupIndex] = null;
        }
        if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
          rsExt._recordPassBindGroup(pass, groupIndex, null, null, isCompute ? 'compute' : 'render');
        }
      }
      if (Number.isInteger(groupIndex) && groupIndex >= 0 && groupIndex < 31) {
        ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | (1 << groupIndex)) >>> 0;
        if (groupIndex < 4 && ps.activeGroupBindGroups) {
          ps.activeGroupBindGroups[groupIndex] = null;
        }
      }
      return { handled: true, remappedBg: null, overLimits: false, unbound: true };
    }

    _ensureAutoLayoutGroupsBound(processor, pass, isCompute, rsExt, deferBind = false) {
      const ps = processor._presentState;
      const bgCodec = resolveBindGroupCodec();
      if (!ps || !pass || !bgCodec || !rsExt || typeof bgCodec.isPipelineAutoLayout !== 'function') {
        return true;
      }
      const activeId = isCompute ? ps.activeComputePipelineId : ps.activePipelineId;
      const activePipe = isCompute
        ? ps.activeComputePipeline || (activeId !== null ? processor.computePipelines.get(activeId) || null : null)
        : ps.activePipeline || (activeId !== null ? processor.pipelines.get(activeId) || null : null);
      if (!activePipe || !bgCodec.isPipelineAutoLayout(rsExt, isCompute, activeId, activePipe)) {
        return true;
      }
      const passBgs = processor._activePassState ? processor._activePassState.bindGroups : null;
      const autoReqMask = isCompute
        ? this._resolveAutoComputeRequiredGroupsMask(processor, activeId, activePipe, rsExt)
        : 0;
      for (let g = 0; g < 4; g += 1) {
        const bit = 1 << g;
        const groupRequired = isCompute && (autoReqMask & bit) !== 0;
        const curBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        const curPassBg = passBgs ? passBgs[g] : null;
        if ((ps.autoLayoutBoundGroupsMask & bit) !== 0) {
          if (isCompute) {
            if (
              isLiveBindGroup(curBg) &&
              (curBg._remappedForPipeline === activePipe || curBg._v1DirectForPipeline === activePipe)
            ) {
              if (passBgs && curPassBg !== curBg) {
                const rebindDyn =
                  curBg._v1DirectForPipeline === activePipe && ps.activeGroupDynamicOffsets
                    ? ps.activeGroupDynamicOffsets[g]
                    : null;
                processor._passSetBindGroup(pass, g, curBg, rebindDyn);
                if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
                  rsExt._recordPassBindGroup(pass, g, curBg, rebindDyn, 'compute');
                }
              }
              continue;
            }
            if (!curBg && !groupRequired) {
              continue;
            }
          } else if (
            !curBg ||
            curBg._remappedForPipeline === activePipe ||
            curBg._v1DirectForPipeline === activePipe
          ) {
            continue;
          }
        }
        let bgId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        let bgDesc = ps.activeGroupDescs ? ps.activeGroupDescs[g] : null;
        let dynOff = ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[g] : null;
        if (
          isCompute &&
          !bgId &&
          !bgDesc &&
          ps.frameGroupIds &&
          (g > 0 ||
            (ps.frameGroupPassKinds &&
              (ps.frameGroupPassKinds[0] === 'compute' ||
                ps.frameGroupPassKinds[0] === 'prepass')))
        ) {
          bgId = ps.frameGroupIds[g] || 0;
          bgDesc = ps.frameGroupDescs ? ps.frameGroupDescs[g] : null;
          dynOff = ps.frameGroupDynamicOffsets ? ps.frameGroupDynamicOffsets[g] : null;
        }
        const wgslBindings =
          typeof bgCodec.resolvePipelineWgslBindingsForGroup === 'function'
            ? bgCodec.resolvePipelineWgslBindingsForGroup(rsExt, isCompute, activeId, g)
            : null;
        const shaderUsesGroup = (Array.isArray(wgslBindings) && wgslBindings.length > 0) || groupRequired;
        if (!shaderUsesGroup && !bgId && !bgDesc) {
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | bit) >>> 0;
          continue;
        }
        if (Array.isArray(wgslBindings) && wgslBindings.length === 0 && !groupRequired) {
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | bit) >>> 0;
          continue;
        }
        const res = bgCodec.remapBindGroupForAutoLayout(
          rsExt,
          isCompute,
          activeId,
          activePipe,
          g,
          wgslBindings,
          bgId,
          bgDesc,
          dynOff,
          this._scratchAutoRemapResult
        );
        if (res.status === 'over_limit') {
          ps.overLimitGroupsMask = (ps.overLimitGroupsMask | bit) >>> 0;
          return false;
        }
        if (res.status === 'ok' && isLiveBindGroup(res.bindGroup)) {
          res.bindGroup._remappedForPipeline = activePipe;
          const changed = res.bindGroup !== curBg;
          if (ps.activeGroupBindGroups) ps.activeGroupBindGroups[g] = res.bindGroup;
          if (deferBind && !isCompute) {
            ps.deferredRenderBindGroupsMask = (ps.deferredRenderBindGroupsMask | bit) >>> 0;
            ps.deferredRenderBindGroupIsRemappedMask =
              (ps.deferredRenderBindGroupIsRemappedMask | bit) >>> 0;
            ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
            ps.passHasAppliedAliasRemap = false;
          } else {
            processor._passSetBindGroup(pass, g, res.bindGroup, null);
            if (isCompute && changed) {
              ps.bindGroupStateGen = (ps.bindGroupStateGen || 0) + 1;
              ps.passHasAppliedAliasRemap = false;
            }
            if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
              rsExt._recordPassBindGroup(pass, g, res.bindGroup, null, isCompute ? 'compute' : 'render');
            }
          }
          ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | bit) >>> 0;
          continue;
        }
        if (isCompute && groupRequired) {
          // Check if a compatible direct bind group already matches pipeline.getBindGroupLayout(g).
          let matchedDirect = false;
          const candBg =
            isLiveBindGroup(curBg)
              ? curBg
              : bgId > 0 && processor.bindGroups
                ? processor.bindGroups.get(bgId) || null
                : null;
          if (isLiveBindGroup(candBg)) {
            let bgl = null;
            try {
              bgl = typeof activePipe.getBindGroupLayout === 'function' ? activePipe.getBindGroupLayout(g) : null;
            } catch (_) {
              bgl = null;
            }
            const candLayout =
              (candBg.desc && candBg.desc.layout) ||
              candBg.layout ||
              (bgDesc && bgDesc.layout) ||
              null;
            if (
              candBg._remappedForPipeline === activePipe ||
              candBg._v1DirectForPipeline === activePipe ||
              (bgl && candLayout === bgl)
            ) {
              if (bgl && candLayout === bgl && !candBg._remappedForPipeline) {
                candBg._v1DirectForPipeline = activePipe;
              }
              const useDyn = candBg._remappedForPipeline === activePipe ? null : dynOff;
              try {
                processor._passSetBindGroup(pass, g, candBg, useDyn);
                if (ps.activeGroupBindGroups) ps.activeGroupBindGroups[g] = candBg;
                if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
                  rsExt._recordPassBindGroup(pass, g, candBg, useDyn, 'compute');
                }
                matchedDirect = true;
              } catch (err) {
                processor._recordOpValidationError('SetBindGroup', err);
              }
            }
          }
          if (!matchedDirect) {
            return false;
          }
        }
        ps.autoLayoutBoundGroupsMask = (ps.autoLayoutBoundGroupsMask | bit) >>> 0;
      }
      return true;
    }

    _activePassBindGroupMatches(processor, slot, bg, dyn) {
      const aps = processor && processor._activePassState;
      if (!aps) return true;
      const hasDyn =
        dyn !== undefined && dyn !== null && (Array.isArray(dyn) || ArrayBuffer.isView(dyn));
      const dynLen = hasDyn ? dyn.length : 0;
      if (slot >= 0 && slot < 4) {
        if (aps.bindGroups[slot] !== bg) return false;
        const prevDyn = aps.bindGroupDynamicOffsets && aps.bindGroupDynamicOffsets[slot];
        if (!prevDyn || prevDyn.count !== dynLen) return false;
        for (let k = 0; k < dynLen; k += 1) {
          if (prevDyn.values[k] !== (dyn[k] >>> 0)) return false;
        }
        return true;
      }
      const extra = aps.extraBindGroups ? aps.extraBindGroups.get(slot) : null;
      if (!extra || extra.bindGroup !== bg || extra.count !== dynLen) return false;
      for (let k = 0; k < dynLen; k += 1) {
        if (extra.values[k] !== (dyn[k] >>> 0)) return false;
      }
      return true;
    }

    _captureUnfixableTexCounts(resolver) {
      const buf = this._scratchUnfixableBefore;
      const st = resolver && (resolver._stats || (typeof resolver.getStats === 'function' ? resolver.getStats() : null));
      if (!st) {
        buf[0] = 0;
        buf[1] = 0;
        buf[2] = 0;
        buf[3] = 0;
        buf[4] = 0;
        return false;
      }
      buf[0] = st.unfixableTexWriters || 0;
      buf[1] = st.unfixableTexCopySrc || 0;
      buf[2] = st.unfixableTexMs || 0;
      buf[3] = st.unfixableTexDepth || 0;
      buf[4] = st.unfixableTexCompressed || 0;
      return true;
    }

    _warnUnfixableTexAliases(processor, resolver, hadTexAlias, aliasRes, hadBefore) {
      if (!processor || typeof processor._logDiagnostic !== 'function' || !resolver) return;
      const st = resolver._stats || (typeof resolver.getStats === 'function' ? resolver.getStats() : null);
      const before = this._scratchUnfixableBefore;
      let newReasonsMask = 0;
      if (hadBefore && st) {
        if ((st.unfixableTexWriters || 0) > before[0]) newReasonsMask |= 1;
        if ((st.unfixableTexCopySrc || 0) > before[1]) newReasonsMask |= 2;
        if ((st.unfixableTexMs || 0) > before[2]) newReasonsMask |= 4;
        if ((st.unfixableTexDepth || 0) > before[3]) newReasonsMask |= 8;
        if ((st.unfixableTexCompressed || 0) > before[4]) newReasonsMask |= 16;
      }
      if (newReasonsMask === 0 && hadTexAlias && !aliasRes) {
        newReasonsMask |= 32;
      }
      const unwarned = newReasonsMask & ~this._warnedUnfixableTexMask;
      if (unwarned === 0) return;
      this._warnedUnfixableTexMask = (this._warnedUnfixableTexMask | unwarned) >>> 0;
      const reasons = [];
      if ((unwarned & 1) !== 0) reasons.push('unfixableTexWriters');
      if ((unwarned & 2) !== 0) reasons.push('unfixableTexCopySrc');
      if ((unwarned & 4) !== 0) reasons.push('unfixableTexMs');
      if ((unwarned & 8) !== 0) reasons.push('unfixableTexDepth');
      if ((unwarned & 16) !== 0) reasons.push('unfixableTexCompressed');
      if ((unwarned & 32) !== 0) reasons.push('nullAliasResult');
      let statsSummary = '';
      if (typeof resolver.getStats === 'function') {
        try {
          const full = resolver.getStats();
          if (full && typeof full === 'object') {
            statsSummary = ` stats={writers:${full.unfixableTexWriters || 0},copySrc:${full.unfixableTexCopySrc || 0},ms:${full.unfixableTexMs || 0},depth:${full.unfixableTexDepth || 0},compressed:${full.unfixableTexCompressed || 0},texCopies:${full.texCopies || 0},remapped:${full.remappedBindGroups || 0}}`;
          }
        } catch (_) {
          statsSummary = '';
        }
      }
      processor._logDiagnostic(
        'warn',
        `[wgpu_pass_dispatch] PassAliasResolver could not fix render-pass texture alias (${reasons.join(',')})${statsSummary}`
      );
    }

    _flushDeferredRenderBindGroups(processor, pass, rsExt) {
      const ps = processor._presentState;
      if (!ps || !pass || !ps.deferredRenderBindGroupsMask) return;
      const mask = ps.deferredRenderBindGroupsMask;
      const fromV2Mask = ps.deferredRenderBindGroupFromV2Mask || 0;
      const remappedMask = ps.deferredRenderBindGroupIsRemappedMask || 0;
      clearDeferredRenderBindGroups(ps);
      const pendingRemapped = ps.pendingAliasRemappedBindGroups || null;
      const pendingRemappedDyn = ps.pendingAliasRemappedDynamicOffsets || null;
      if (pendingRemapped) {
        ps.pendingAliasRemappedBindGroups = null;
        ps.pendingAliasRemappedDynamicOffsets = null;
      }
      const twins = (rsExt && rsExt._textureTwins) || processor._textureTwins || null;
      const trackTwins = Boolean(twins && typeof twins.markTextureWritten === 'function');
      for (let g = 0; g < 4; g += 1) {
        const bit = 1 << g;
        if ((mask & bit) === 0) continue;
        const origBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        const aliasBg = pendingRemapped ? getRemappedBgForSlot(pendingRemapped, g) : null;
        const bg = aliasBg || origBg;
        if (!bg) continue;
        const isAutoRemapped = Boolean(
          (remappedMask & bit) !== 0 || (origBg && (origBg._aliasDesc || origBg._remappedForPipeline))
        );
        let dyn = isAutoRemapped
          ? null
          : (pendingRemappedDyn ? getRemappedBgForSlot(pendingRemappedDyn, g) : null) ||
            (ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[g] : null);
        const gId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        const gDesc =
          (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
          (rsExt && rsExt.bindGroupDescriptors && gId
            ? rsExt.bindGroupDescriptors.get(gId) || null
            : null);
        if (!isAutoRemapped && dyn && dyn.length > 0 && gDesc && gDesc.dynamicSlotMeta) {
          dyn = this._sanitizeDynamicOffsetsForGroup(
            processor,
            rsExt,
            gId,
            gDesc,
            dyn,
            SKIP_TELEMETRY_SANITIZE_OPTS
          );
        }
        const isFromV2 = (fromV2Mask & bit) !== 0;
        if (isFromV2 && rsExt) {
          const allowElide = Boolean(
            rsExt.elideRedundantState &&
              !rsExt._flushHasV1BindGroup &&
              (!isAutoRemapped || rsExt.elideRemappedBindGroups)
          );
          if (
            allowElide &&
            typeof rsExt._isPassBindGroupRedundant === 'function' &&
            rsExt._isPassBindGroupRedundant(pass, g, bg, dyn, 'render') &&
            this._activePassBindGroupMatches(processor, g, bg, dyn)
          ) {
            rsExt.telemetry.elidedBindGroupSets += 1;
            continue;
          }
          processor._invalidateActivePassBindGroup(g);
        }
        try {
          processor._passSetBindGroup(pass, g, bg, dyn);
          if (aliasBg) {
            ps.passHasAppliedAliasRemap = true;
          }
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(pass, g, bg, dyn, 'render');
          }
          if (trackTwins) {
            const writableTexIds = gDesc && gDesc.writableStorageTexIds;
            if (writableTexIds) {
              for (let ti = 0; ti < writableTexIds.length; ti += 1) {
                twins.markTextureWritten(writableTexIds[ti]);
              }
            }
          }
        } catch (err) {
          processor._recordOpValidationError('SetBindGroup', err);
        }
      }
    }

    _resolveAliasesBeforeComputeDispatch(processor) {
      const ps = processor._presentState;
      const resolver = processor._passAliasResolver;
      if (
        !ps ||
        !ps.encoder ||
        !resolver ||
        typeof resolver.resolvePassAliases !== 'function' ||
        ps.aliasResolvedGen === ps.bindGroupStateGen
      ) {
        return ps ? ps.activePass : null;
      }
      const descs = populateActiveAliasGroupDescs(ps);
      const aliasMask = detectPotentialPassAliasMask(descs);
      if (aliasMask === 0 || !canResolverHandleAliasOnEncoder(resolver, ps.encoder, aliasMask)) {
        ps.aliasResolvedGen = ps.bindGroupStateGen;
        return ps.activePass;
      }
      const savedPipe = ps.activeComputePipeline;
      const savedPipeId = ps.activeComputePipelineId;
      const savedHadPipe = Boolean(this._computePassHasPipeline && ps.computePassHasPipeline && savedPipe);
      if (ps.activePass) {
        try {
          ps.activePass.end();
        } catch (err) {
          processor._recordOpValidationError('EndComputePass', err);
        }
        ps.activePass = null;
        ps.activePassKind = null;
        ps.activeRenderPassDesc = null;
        ps.activeRenderPassIsSwapchain = false;
        ps.passHasAppliedAliasRemap = false;
        clearActiveRenderPassAttachments(ps);
        clearRenderPassReloadScratch(ps);
        clearRenderPassUsageTracking(ps);
        clearDeferredRenderBindGroups(ps);
        this._computePassHasPipeline = false;
        ps.computePassHasPipeline = false;
        this._flushPendingPostPassMerges(processor);
        ps.activeComputePassDispatches = 0;
        ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
        this._maybeFlushSubmitChunkAtPassBoundary(processor);
      }
      let aliasRes = null;
      try {
        aliasRes = resolver.resolvePassAliases(ps.encoder, descs, ps.activeGroupDynamicOffsets);
        this._passAliasResolutions += 1;
      } catch (err) {
        processor._recordOpValidationError('PassAliasResolve', err);
      }
      ps.aliasResolvedGen = ps.bindGroupStateGen;
      if (aliasRes && aliasRes.postPassMerges) {
        ps.pendingPostPassMerges = aliasRes.postPassMerges;
      }
      const newPass = ps.encoder.beginComputePass();
      if (!newPass) {
        ps.activePass = null;
        ps.activePassKind = null;
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = newPass;
      ps.activePassKind = 'compute';
      processor._resetActivePassState();
      if (savedHadPipe && savedPipe && savedPipe.destroyed !== true) {
        try {
          processor._passSetPipeline(newPass, savedPipe);
          ps.activeComputePipelineId = savedPipeId;
          ps.activeComputePipeline = savedPipe;
          this._computePassHasPipeline = true;
          ps.computePassHasPipeline = true;
        } catch (err) {
          this._computePassHasPipeline = false;
          ps.computePassHasPipeline = false;
          processor._recordOpValidationError('SetComputePipeline', err);
        }
      }
      const rsExt =
        processor && typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : null;
      const remapped = aliasRes && aliasRes.remappedBindGroups ? aliasRes.remappedBindGroups : null;
      const remappedDyn = aliasRes && aliasRes.remappedDynamicOffsets ? aliasRes.remappedDynamicOffsets : null;
      this._rebindActiveComputeBindGroups(processor, newPass, rsExt, remapped, remappedDyn, savedPipeId);
      return newPass;
    }

    _acquireIndirectArgsScratchBuffer(processor) {
      const device = processor && processor.device;
      if (!device || typeof device.createBuffer !== 'function') return null;
      if (
        this._indirectArgsScratchBuffer &&
        this._indirectArgsScratchDevice === device &&
        this._indirectArgsScratchBuffer.destroyed !== true
      ) {
        return this._indirectArgsScratchBuffer;
      }
      if (this._indirectArgsScratchBuffer) {
        try {
          if (typeof this._indirectArgsScratchBuffer.destroy === 'function') {
            this._indirectArgsScratchBuffer.destroy();
          }
        } catch (_) {
          // Ignore stale buffer destroy errors.
        }
        this._indirectArgsScratchBuffer = null;
        this._indirectArgsScratchDevice = null;
      }
      try {
        const buf = device.createBuffer({
          label: 'playgta6-indirect-alias-scratch',
          size: 32,
          usage: BUFFER_USAGE_INDIRECT | BUFFER_USAGE_COPY_DST,
        });
        this._indirectArgsScratchBuffer = buf;
        this._indirectArgsScratchDevice = device;
        return buf;
      } catch (_) {
        return null;
      }
    }

    // Ends the active compute pass, runs `between(encoder)` outside any pass (false aborts), and opens
    // a new compute pass with the same pipeline and bind groups. Returns the new pass, or null.
    _reopenComputePassAround(processor, rsExt, between) {
      const ps = processor._presentState;
      const savedPipe = ps.activeComputePipeline;
      const savedPipeId = ps.activeComputePipelineId;
      const savedHadPipe = Boolean(this._computePassHasPipeline && ps.computePassHasPipeline && savedPipe);
      const activePassBgs =
        processor._activePassState && Array.isArray(processor._activePassState.bindGroups)
          ? processor._activePassState.bindGroups
          : null;
      const savedBgs = this._scratchSavedIndirectBgs || (this._scratchSavedIndirectBgs = [null, null, null, null]);
      for (let g = 0; g < 4; g += 1) {
        savedBgs[g] = activePassBgs ? activePassBgs[g] : null;
      }
      if (ps.activePass) {
        try {
          ps.activePass.end();
        } catch (err) {
          processor._recordOpValidationError('EndComputePass', err);
        }
        ps.activePass = null;
        ps.activePassKind = null;
        ps.activeRenderPassDesc = null;
        ps.activeRenderPassIsSwapchain = false;
        ps.passHasAppliedAliasRemap = false;
        clearActiveRenderPassAttachments(ps);
        clearRenderPassReloadScratch(ps);
        clearRenderPassUsageTracking(ps);
        clearDeferredRenderBindGroups(ps);
        this._computePassHasPipeline = false;
        ps.computePassHasPipeline = false;
        this._flushPendingPostPassMerges(processor);
        ps.activeComputePassDispatches = 0;
        ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
        this._maybeFlushSubmitChunkAtPassBoundary(processor);
      }
      if (!ps.encoder || !between(ps.encoder) || !ps.encoder) {
        for (let g = 0; g < 4; g += 1) savedBgs[g] = null;
        return null;
      }
      const newPass = ps.encoder.beginComputePass();
      if (!newPass) {
        ps.activePass = null;
        ps.activePassKind = null;
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = newPass;
      ps.activePassKind = 'compute';
      processor._resetActivePassState();
      if (savedHadPipe && savedPipe && savedPipe.destroyed !== true) {
        try {
          processor._passSetPipeline(newPass, savedPipe);
          ps.activeComputePipelineId = savedPipeId;
          ps.activeComputePipeline = savedPipe;
          this._computePassHasPipeline = true;
          ps.computePassHasPipeline = true;
        } catch (err) {
          this._computePassHasPipeline = false;
          ps.computePassHasPipeline = false;
          processor._recordOpValidationError('SetComputePipeline', err);
        }
      }
      this._rebindActiveComputeBindGroups(processor, newPass, rsExt, savedBgs, null, savedPipeId);
      for (let g = 0; g < 4; g += 1) {
        savedBgs[g] = null;
      }
      return newPass;
    }

    // GPU breadcrumbs (#2419): reads back an indirect dispatch's arguments. The copy goes in its own
    // submit ahead of the dispatch, so a dispatch that hangs the GPU still reports what it read.
    _captureIndirectArgsForBreadcrumbs(processor, indirectBuf, indirectOffset, rsExt) {
      const bc = processor._gpuBreadcrumbs;
      const ps = processor._presentState;
      if (!bc || !ps || !ps.encoder || !ps.activePass || ps.activePassKind !== 'compute' || !bc.canCaptureIndirectArgs(indirectBuf)) {
        return null;
      }
      // The pass is reopened either way: the caller's pass has ended.
      return this._reopenComputePassAround(processor, rsExt, (encoder) => {
        if (bc.captureIndirectArgs(encoder, indirectBuf, indirectOffset)) {
          this._maybeFlushSubmitChunkAtPassBoundary(processor, true);
        }
        return true;
      });
    }

    // Resolves WebGPU `usage (Indirect|Storage(read-write))` validation conflicts when a compute
    // dispatchWorkgroupsIndirect reads args from a buffer that is simultaneously bound as writable
    // storage in one of the dispatch's active bind groups (0..3) (#2419, Chrome Iter 33).
    _resolveIndirectBufferAliasForComputeDispatch(processor, indirectBuf, indirectOffset, rsExt) {
      const ps = processor && processor._presentState;
      if (
        !ps ||
        !ps.encoder ||
        !indirectBuf ||
        typeof ps.encoder.copyBufferToBuffer !== 'function'
      ) {
        return null;
      }
      const descs = populateActiveAliasGroupDescs(ps);
      let hasConflict = false;
      for (let g = 0; g < descs.length; g += 1) {
        const desc = descs[g];
        if (!desc) continue;
        const list = Array.isArray(desc.entries)
          ? desc.entries
          : Array.isArray(desc.resources)
            ? desc.resources
            : null;
        if (!list) continue;
        for (let i = 0; i < list.length; i += 1) {
          const r = list[i];
          if (!r || r.entryUsedDummy === true || r.isDummy === true) continue;
          if (!isEntryWritableBuf(r)) continue;
          if (extractEntryBufferObj(r) === indirectBuf) {
            hasConflict = true;
            break;
          }
        }
        if (hasConflict) break;
      }
      if (!hasConflict) {
        return null;
      }
      if (
        typeof indirectBuf.usage === 'number' &&
        indirectBuf.usage !== 0 &&
        (indirectBuf.usage & BUFFER_USAGE_COPY_SRC) === 0
      ) {
        return null;
      }
      if (
        !Number.isFinite(indirectOffset) ||
        indirectOffset < 0 ||
        (indirectOffset & 3) !== 0 ||
        (typeof indirectBuf.size === 'number' &&
          indirectOffset + INDIRECT_DISPATCH_BYTES > indirectBuf.size)
      ) {
        return null;
      }
      const scratchBuf = this._acquireIndirectArgsScratchBuffer(processor);
      if (!scratchBuf) {
        return null;
      }
      const newPass = this._reopenComputePassAround(processor, rsExt, (encoder) => {
        try {
          encoder.copyBufferToBuffer(indirectBuf, indirectOffset, scratchBuf, 0, INDIRECT_DISPATCH_BYTES);
        } catch (err) {
          processor._recordOpValidationError('CopyIndirectArgs', err);
          return false;
        }
        return true;
      });
      if (!newPass) {
        return null;
      }
      const out = this._scratchIndirectAliasResult || (this._scratchIndirectAliasResult = { pass: null, buffer: null, offset: 0 });
      out.pass = newPass;
      out.buffer = scratchBuf;
      out.offset = 0;
      return out;
    }

    // Flush the open GPUCommandEncoder as a bounded mid-frame queue.submit() chunk at a clean
    // pass boundary (ps.activePass === null) to prevent Windows WDDM 2-second TDR hangs on
    // heavy 3D frames with thousands of passes/dispatches (100% lossless FIFO queue order).
    _maybeFlushSubmitChunkAtPassBoundary(processor, force = false) {
      const ps = processor && processor._presentState;
      if (
        !ps ||
        ps.allowMidFrameSubmitSplit !== true ||
        !ps.encoder ||
        ps.activePass !== null ||
        processor._deviceLost === true ||
        processor._destroyed === true
      ) {
        return false;
      }
      const device = processor.device;
      if (
        !device ||
        typeof device.createCommandEncoder !== 'function' ||
        !device.queue ||
        typeof device.queue.submit !== 'function'
      ) {
        return false;
      }
      const maxPasses =
        typeof processor._submitChunkMaxPasses === 'number'
          ? processor._submitChunkMaxPasses
          : DEFAULT_SUBMIT_CHUNK_MAX_PASSES;
      const maxDispatches =
        typeof processor._submitChunkMaxDispatches === 'number'
          ? processor._submitChunkMaxDispatches
          : DEFAULT_SUBMIT_CHUNK_MAX_DISPATCHES;
      const maxDraws =
        typeof processor._submitChunkMaxDraws === 'number'
          ? processor._submitChunkMaxDraws
          : DEFAULT_SUBMIT_CHUNK_MAX_DRAWS;
      const hitPasses = maxPasses > 0 && (ps.chunkPassCount || 0) >= maxPasses;
      const hitDispatches = maxDispatches > 0 && (ps.chunkDispatchCount || 0) >= maxDispatches;
      const hitDraws = maxDraws > 0 && (ps.chunkDrawCount || 0) >= maxDraws;
      if (!force && !hitPasses && !hitDispatches && !hitDraws) {
        return false;
      }

      if (
        processor.uniformRing &&
        !processor.uniformRing._destroyed &&
        typeof processor.uniformRing.flush === 'function'
      ) {
        processor.uniformRing.flush();
      }
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.prepareSubmit === 'function'
      ) {
        processor.stagingPool.prepareSubmit();
      }

      let chunkCb = null;
      try {
        chunkCb = ps.encoder.finish();
      } catch (err) {
        processor._notePresentSubmitFailure(err);
      }
      if (chunkCb !== null) {
        try {
          if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.markPassSubmit('chunk');
          device.queue.submit([chunkCb]);
          this._midFrameSubmitChunks += 1;
        } catch (err) {
          processor._notePresentSubmitFailure(err);
        }
      }
      let nextEncoder = null;
      try {
        nextEncoder = device.createCommandEncoder();
      } catch (err) {
        processor._notePresentSubmitFailure(err);
      }
      ps.encoder = nextEncoder;
      if (processor._passControl) {
        processor._passControl.encoder = nextEncoder;
      }
      ps.chunkPassCount = 0;
      ps.chunkDispatchCount = 0;
      ps.chunkDrawCount = 0;
      return nextEncoder !== null;
    }

    // Split overly long compute passes (> DEFAULT_MAX_DISPATCHES_PER_COMPUTE_PASS dispatches) so
    // a mid-frame submit cut can fall inside a monolithic compute pass (parity with native #2627).
    _noteComputeDispatchAndMaybeSplitPass(processor, rsExt) {
      const ps = processor && processor._presentState;
      if (!ps) return false;
      ps.chunkDispatchCount = (ps.chunkDispatchCount || 0) + 1;
      ps.activeComputePassDispatches = (ps.activeComputePassDispatches || 0) + 1;
      if (
        ps.allowMidFrameSubmitSplit !== true ||
        !ps.activePass ||
        ps.activePassKind !== 'compute' ||
        !ps.encoder
      ) {
        return false;
      }
      const maxPerPass =
        typeof processor._maxDispatchesPerComputePass === 'number'
          ? processor._maxDispatchesPerComputePass
          : DEFAULT_MAX_DISPATCHES_PER_COMPUTE_PASS;
      if (maxPerPass <= 0 || ps.activeComputePassDispatches < maxPerPass) {
        return false;
      }
      const savedPipe = ps.activeComputePipeline;
      const savedPipeId = ps.activeComputePipelineId;
      const savedHadPipe = Boolean(this._computePassHasPipeline && ps.computePassHasPipeline && savedPipe);
      const activePassBgs =
        processor._activePassState && Array.isArray(processor._activePassState.bindGroups)
          ? processor._activePassState.bindGroups
          : null;
      const savedBgs = this._scratchSavedChunkBgs;
      for (let g = 0; g < 4; g += 1) {
        savedBgs[g] = activePassBgs ? activePassBgs[g] : null;
      }
      try {
        ps.activePass.end();
      } catch (err) {
        processor._recordOpValidationError('EndComputePass', err);
      }
      ps.activePass = null;
      ps.activePassKind = null;
      ps.activeRenderPassDesc = null;
      ps.activeRenderPassIsSwapchain = false;
      ps.passHasAppliedAliasRemap = false;
      clearActiveRenderPassAttachments(ps);
      clearRenderPassReloadScratch(ps);
      clearRenderPassUsageTracking(ps);
      clearDeferredRenderBindGroups(ps);
      this._computePassHasPipeline = false;
      ps.computePassHasPipeline = false;
      this._flushPendingPostPassMerges(processor);
      ps.activeComputePassDispatches = 0;
      ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
      this._maybeFlushSubmitChunkAtPassBoundary(processor);
      if (!ps.encoder) {
        for (let g = 0; g < 4; g += 1) savedBgs[g] = null;
        processor._resetActivePassState();
        return false;
      }
      const newPass = ps.encoder.beginComputePass();
      if (!newPass) {
        for (let g = 0; g < 4; g += 1) savedBgs[g] = null;
        processor._resetActivePassState();
        return false;
      }
      ps.activePass = newPass;
      ps.activePassKind = 'compute';
      processor._resetActivePassState();
      if (savedHadPipe && savedPipe && savedPipe.destroyed !== true) {
        try {
          processor._passSetPipeline(newPass, savedPipe);
          ps.activeComputePipelineId = savedPipeId;
          ps.activeComputePipeline = savedPipe;
          this._computePassHasPipeline = true;
          ps.computePassHasPipeline = true;
        } catch (err) {
          this._computePassHasPipeline = false;
          ps.computePassHasPipeline = false;
          processor._recordOpValidationError('SetComputePipeline', err);
        }
      }
      this._rebindActiveComputeBindGroups(processor, newPass, rsExt, savedBgs, null, savedPipeId);
      for (let g = 0; g < 4; g += 1) {
        savedBgs[g] = null;
      }
      this._computePassChunkSplits += 1;
      return true;
    }

    // Separate heavy pre-pass upload/detile bursts (pendingEncoder) from the frame's 3D render/
    // compute passes so the first queue.submit() never combines a >1s upload burst with 3D passes.
    _maybeFlushHeavyPendingEncoderBeforePasses(processor, pendingEncoder, hadUploads, hadDetile, uploadOps) {
      if (
        !pendingEncoder ||
        !hadUploads ||
        !processor ||
        processor._deviceLost === true ||
        processor._destroyed === true ||
        !processor._passCommands ||
        processor._passCommands.length === 0
      ) {
        return pendingEncoder;
      }
      const splitOps =
        typeof processor._pendingUploadSplitOps === 'number'
          ? processor._pendingUploadSplitOps
          : DEFAULT_PENDING_UPLOAD_SPLIT_OPS;
      if (!hadDetile && !(splitOps > 0 && uploadOps >= splitOps)) {
        return pendingEncoder;
      }
      const device = processor.device;
      if (!device || !device.queue || typeof device.queue.submit !== 'function') {
        return pendingEncoder;
      }
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        !processor.stagingPool._deviceLost &&
        typeof processor.stagingPool.prepareSubmit === 'function'
      ) {
        processor.stagingPool.prepareSubmit();
      }
      try {
        const uploadCb = pendingEncoder.finish();
        if (uploadCb !== null) {
          device.queue.submit([uploadCb]);
          this._midFrameSubmitChunks += 1;
        }
        return null;
      } catch (err) {
        processor._notePresentSubmitFailure(err);
        return null;
      }
    }

    _hasCrossDrawRenderPassConflict(processor, descs) {
      const ps = processor._presentState;
      if (!ps || !descs) return false;
      const readTex = ps.renderPassReadTex;
      const writeTex = ps.renderPassWriteTex;
      const readBuf = ps.renderPassReadBuf;
      const writeBuf = ps.renderPassWriteBuf;
      const hasReadTex = Boolean(readTex && readTex.size > 0);
      const hasWriteTex = Boolean(writeTex && writeTex.size > 0);
      const hasReadBuf = Boolean(readBuf && readBuf.size > 0);
      const hasWriteBuf = Boolean(writeBuf && writeBuf.size > 0);
      if (!hasReadTex && !hasWriteTex && !hasReadBuf && !hasWriteBuf) {
        return false;
      }
      if (!hasWriteTex && !hasWriteBuf) {
        let curMayWrite = false;
        for (let g = 0; g < descs.length; g += 1) {
          const d = descs[g];
          if (!d) continue;
          if (
            d.hasWritableTexture === true ||
            d.hasWritableBuffer === true ||
            d.hasWritableTexture === undefined ||
            d.hasWritableBuffer === undefined
          ) {
            curMayWrite = true;
            break;
          }
        }
        if (!curMayWrite) return false;
      }
      const texMap = processor.textures || null;
      for (let g = 0; g < descs.length; g += 1) {
        const desc = descs[g];
        if (!desc) continue;
        const list = Array.isArray(desc.entries)
          ? desc.entries
          : Array.isArray(desc.resources)
            ? desc.resources
            : null;
        if (!list) continue;
        for (let i = 0; i < list.length; i += 1) {
          const e = list[i];
          if (!e || e.entryUsedDummy === true || e.isDummy === true) continue;
          if (e.isTwinView !== true) {
            const texId = extractEntryTextureId(e);
            let texObj = extractEntryTextureObj(e);
            if (!texObj && texId > 0 && texMap) {
              texObj = texMap.get(texId) || null;
            }
            if (texObj || texId > 0) {
              if (isEntryWritableTex(e)) {
                if (
                  (hasReadTex && ((texObj && readTex.has(texObj)) || (texId > 0 && readTex.has(texId)))) ||
                  (hasWriteTex && ((texObj && writeTex.has(texObj)) || (texId > 0 && writeTex.has(texId))))
                ) {
                  return true;
                }
              } else if (isEntryReadTex(e, true)) {
                if (
                  hasWriteTex &&
                  ((texObj && writeTex.has(texObj)) || (texId > 0 && writeTex.has(texId)))
                ) {
                  return true;
                }
              }
            }
          }
          const bufObj = extractEntryBufferObj(e);
          if (bufObj) {
            if (isEntryWritableBuf(e)) {
              if (hasReadBuf && readBuf.has(bufObj)) {
                return true;
              }
            } else if (isEntryReadBuf(e, true)) {
              if (hasWriteBuf && writeBuf.has(bufObj)) {
                return true;
              }
            }
          }
        }
      }
      return false;
    }

    _recordDrawPassResourceUsages(processor, descs, aliasApplied) {
      const ps = processor._presentState;
      if (!ps || !descs) return;
      const readTex = ps.renderPassReadTex || (ps.renderPassReadTex = new Set());
      const writeTex = ps.renderPassWriteTex || (ps.renderPassWriteTex = new Set());
      const readBuf = ps.renderPassReadBuf || (ps.renderPassReadBuf = new Set());
      const writeBuf = ps.renderPassWriteBuf || (ps.renderPassWriteBuf = new Set());
      const texMap = processor.textures || null;
      const recordEntry = (e, writesOnly, readsOnly) => {
        if (!e || e.entryUsedDummy === true || e.isDummy === true) return;
        if (e.isTwinView !== true) {
          const texId = extractEntryTextureId(e);
          let texObj = extractEntryTextureObj(e);
          if (!texObj && texId > 0 && texMap) {
            texObj = texMap.get(texId) || null;
          }
          if (texObj || texId > 0) {
            if (isEntryWritableTex(e)) {
              if (!readsOnly) {
                if (texObj) writeTex.add(texObj);
                if (texId > 0) writeTex.add(texId);
              }
            } else if (isEntryReadTex(e, true)) {
              if (!writesOnly) {
                const swappedByAlias =
                  aliasApplied &&
                  ((texObj && writeTex.has(texObj)) || (texId > 0 && writeTex.has(texId)));
                if (!swappedByAlias) {
                  if (texObj) readTex.add(texObj);
                  if (texId > 0) readTex.add(texId);
                }
              }
            }
          }
        }
        const bufObj = extractEntryBufferObj(e);
        if (bufObj) {
          if (isEntryWritableBuf(e)) {
            if (!readsOnly) {
              writeBuf.add(bufObj);
            }
          } else if (isEntryReadBuf(e, true)) {
            if (!writesOnly) {
              if (!(aliasApplied && writeBuf.has(bufObj))) {
                readBuf.add(bufObj);
              }
            }
          }
        }
      };

      if (aliasApplied) {
        for (let passIdx = 0; passIdx < 2; passIdx += 1) {
          const writesOnly = passIdx === 0;
          const readsOnly = passIdx === 1;
          for (let g = 0; g < descs.length; g += 1) {
            const desc = descs[g];
            if (!desc) continue;
            const list = Array.isArray(desc.entries)
              ? desc.entries
              : Array.isArray(desc.resources)
                ? desc.resources
                : null;
            if (!list) continue;
            for (let i = 0; i < list.length; i += 1) {
              recordEntry(list[i], writesOnly, readsOnly);
            }
          }
        }
        return;
      }

      for (let g = 0; g < descs.length; g += 1) {
        const desc = descs[g];
        if (!desc) continue;
        const list = Array.isArray(desc.entries)
          ? desc.entries
          : Array.isArray(desc.resources)
            ? desc.resources
            : null;
        if (!list) continue;
        for (let i = 0; i < list.length; i += 1) {
          recordEntry(list[i], false, false);
        }
      }
    }

    _reopenActiveRenderPass(processor, resolveAliases = false, aliasDescs = null) {
      const ps = processor._presentState;
      const out = this._scratchReopenResult;
      out.pass = null;
      out.aliasRes = null;
      if (!ps || !ps.encoder) {
        return out;
      }
      const canReopenExtension = Boolean(ps.activePassKind === 'render' && ps.activeRenderPassDesc);
      const isSwapchainPass = Boolean(
        ps.activePassKind === 'render' &&
          ps.activeRenderPassIsSwapchain === true &&
          !ps.activeRenderPassDesc &&
          ps.swapchainView
      );
      if (ps.activePass && !canReopenExtension && !isSwapchainPass) {
        out.pass = ps.activePass;
        return out;
      }

      const oldPass = ps.activePass;
      const savedPipe = ps.activePipeline;
      const savedPassState = processor._activePassState;
      const savedVbs = this._reopenSavedVbs;
      const savedExtraVbs = this._reopenSavedExtraVbs;
      savedExtraVbs.length = 0;
      let savedVbCount = 0;
      if (savedPassState && Array.isArray(savedPassState.vertexBuffers)) {
        for (let s = 0; s < savedPassState.vertexBuffers.length; s += 1) {
          const vb = savedPassState.vertexBuffers[s];
          if (vb && vb.valid && vb.buffer) {
            const dst = savedVbs[savedVbCount];
            dst.slot = s;
            dst.buffer = vb.buffer;
            dst.offset = vb.offset;
            dst.size = vb.size;
            savedVbCount += 1;
          }
        }
      }
      if (savedPassState && savedPassState.extraVertexBuffers && savedPassState.extraVertexBuffers.size > 0) {
        savedPassState.extraVertexBuffers.forEach((vb, slot) => {
          if (vb && vb.valid && vb.buffer) {
            savedExtraVbs.push({ slot, buffer: vb.buffer, offset: vb.offset, size: vb.size });
          }
        });
      }
      const savedHasIb = Boolean(savedPassState && savedPassState.indexBuffer && savedPassState.indexBuffer.valid && savedPassState.indexBuffer.buffer);
      const savedIb = this._reopenSavedIb;
      if (savedHasIb) {
        savedIb.buffer = savedPassState.indexBuffer.buffer;
        savedIb.format = savedPassState.indexBuffer.format;
        savedIb.offset = savedPassState.indexBuffer.offset;
        savedIb.size = savedPassState.indexBuffer.size;
      }
      const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
      const rsPs = rsExt && rsExt._passState && rsExt._passState.pass === oldPass ? rsExt._passState : null;
      const savedHasVp = Boolean(
        (savedPassState && savedPassState.viewport && savedPassState.viewport.valid) ||
          (rsPs && rsPs.hasViewport)
      );
      const savedVp = this._reopenSavedVp;
      if (savedPassState && savedPassState.viewport && savedPassState.viewport.valid) {
        savedVp.x = savedPassState.viewport.x;
        savedVp.y = savedPassState.viewport.y;
        savedVp.w = savedPassState.viewport.w;
        savedVp.h = savedPassState.viewport.h;
        savedVp.minDepth = savedPassState.viewport.minDepth;
        savedVp.maxDepth = savedPassState.viewport.maxDepth;
      } else if (rsPs && rsPs.hasViewport) {
        savedVp.x = rsPs.vpX;
        savedVp.y = rsPs.vpY;
        savedVp.w = rsPs.vpW;
        savedVp.h = rsPs.vpH;
        savedVp.minDepth = rsPs.vpMinD;
        savedVp.maxDepth = rsPs.vpMaxD;
      }
      const savedHasSc = Boolean(
        (savedPassState && savedPassState.scissor && savedPassState.scissor.valid) ||
          (rsPs && rsPs.hasScissor)
      );
      const savedSc = this._reopenSavedSc;
      if (savedPassState && savedPassState.scissor && savedPassState.scissor.valid) {
        savedSc.x = savedPassState.scissor.x;
        savedSc.y = savedPassState.scissor.y;
        savedSc.w = savedPassState.scissor.w;
        savedSc.h = savedPassState.scissor.h;
      } else if (rsPs && rsPs.hasScissor) {
        savedSc.x = rsPs.scX;
        savedSc.y = rsPs.scY;
        savedSc.w = rsPs.scW;
        savedSc.h = rsPs.scH;
      }
      const savedHasBc = Boolean(
        (savedPassState && savedPassState.blendConstant && savedPassState.blendConstant.valid) ||
          (rsPs && rsPs.hasBlend)
      );
      const savedBc = this._reopenSavedBc;
      if (savedPassState && savedPassState.blendConstant && savedPassState.blendConstant.valid) {
        savedBc.r = savedPassState.blendConstant.r;
        savedBc.g = savedPassState.blendConstant.g;
        savedBc.b = savedPassState.blendConstant.b;
        savedBc.a = savedPassState.blendConstant.a;
      } else if (rsPs && rsPs.hasBlend) {
        savedBc.r = rsPs.bcR;
        savedBc.g = rsPs.bcG;
        savedBc.b = rsPs.bcB;
        savedBc.a = rsPs.bcA;
      }
      const savedHasStencilRef = Boolean(
        (savedPassState && savedPassState.hasStencilRef) || (rsPs && rsPs.hasStencil)
      );
      const savedStencilRef =
        savedPassState && savedPassState.hasStencilRef
          ? savedPassState.stencilRef
          : rsPs && rsPs.hasStencil
            ? rsPs.stencilRef
            : 0;
      const savedExtDesc = ps.activeRenderPassDesc;
      const savedIsSwapchain = isSwapchainPass;
      const savedFormats = ps.activePassFormats;
      let savedRsTargetW = 0;
      let savedRsTargetH = 0;
      let savedRsTargetSizeObj = null;
      if (canReopenExtension && rsExt && rsExt._activePassTargetSize) {
        const ts = rsExt._activePassTargetSize;
        if (
          typeof ts.width === 'number' &&
          typeof ts.height === 'number' &&
          Number.isFinite(ts.width) &&
          Number.isFinite(ts.height) &&
          ts.width >= 1 &&
          ts.height >= 1
        ) {
          savedRsTargetW = Math.floor(ts.width);
          savedRsTargetH = Math.floor(ts.height);
          savedRsTargetSizeObj = ts;
        }
      }

      if (oldPass) {
        try {
          oldPass.end();
        } catch (err) {
          processor._recordOpValidationError('EndRenderPass', err);
        }
        ps.activePass = null;
        ps.activePassKind = null;
        this._flushPendingPostPassMerges(processor);
        ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
        this._maybeFlushSubmitChunkAtPassBoundary(processor);
      }
      clearRenderPassUsageTracking(ps);
      ps.passHasAppliedAliasRemap = false;

      let aliasRes = null;
      if (resolveAliases && processor._passAliasResolver && typeof processor._passAliasResolver.resolvePassAliases === 'function') {
        const resolver = processor._passAliasResolver;
        const hadBefore = this._captureUnfixableTexCounts(resolver);
        const activeAtts =
          ps.activeRenderPassAttachments && ps.activeRenderPassAttachments.length > 0
            ? ps.activeRenderPassAttachments
            : null;
        const hadTexAlias = Boolean(
          (detectPotentialPassAliasMask(aliasDescs) & 2) !== 0 ||
            hasRenderAttachmentTextureConflictSafe(aliasDescs, activeAtts)
        );
        try {
          aliasRes = resolver.resolvePassAliases(
            ps.encoder,
            aliasDescs,
            ps.activeGroupDynamicOffsets,
            activeAtts
          );
          this._passAliasResolutions += 1;
        } catch (err) {
          processor._recordOpValidationError('PassAliasResolve', err);
        }
        this._warnUnfixableTexAliases(processor, resolver, hadTexAlias, aliasRes, hadBefore);
        ps.aliasResolvedGen = ps.bindGroupStateGen;
        if (aliasRes && aliasRes.postPassMerges) {
          ps.pendingPostPassMerges = aliasRes.postPassMerges;
        }
      } else {
        ps.aliasResolvedGen = -1;
      }

      const reuseScratch = this._canReusePassDescScratch(ps.encoder);
      let newPass = null;
      try {
        if (canReopenExtension && savedExtDesc) {
          const reloadDesc = reuseScratch ? savedExtDesc : cloneRenderPassReloadDesc(savedExtDesc);
          newPass = ps.encoder.beginRenderPass(reloadDesc);
        } else if (savedIsSwapchain && ps.swapchainView) {
          if (reuseScratch) {
            const att = this._scratchSwapchainAttachment;
            att.view = ps.swapchainView;
            att.loadOp = 'load';
            att.storeOp = 'store';
            att.clearValue = undefined;
            const passDesc = this._scratchSwapchainPassDesc;
            passDesc.timestampWrites = undefined;
            try {
              newPass = ps.encoder.beginRenderPass(passDesc);
            } finally {
              att.view = null;
              att.clearValue = undefined;
              passDesc.timestampWrites = undefined;
            }
          } else {
            newPass = ps.encoder.beginRenderPass({
              colorAttachments: [{ view: ps.swapchainView, loadOp: 'load', storeOp: 'store' }],
            });
          }
        }
      } catch (err) {
        processor._recordOpValidationError('BeginRenderPass', err);
        newPass = null;
      }

      if (!newPass) {
        for (let i = 0; i < savedVbCount; i += 1) savedVbs[i].buffer = null;
        savedExtraVbs.length = 0;
        savedIb.buffer = null;
        ps.activePass = null;
        ps.activePassKind = null;
        clearActiveRenderPassAttachments(ps);
        clearDeferredRenderBindGroups(ps);
        processor._resetActivePassState();
        return out;
      }

      ps.activePass = newPass;
      ps.activePassKind = 'render';
      ps.activeRenderPassDesc = canReopenExtension ? savedExtDesc : null;
      ps.activeRenderPassIsSwapchain = canReopenExtension ? false : savedIsSwapchain;
      ps.activePassFormats = savedFormats;
      processor._resetActivePassState();

      if (rsExt) {
        if (canReopenExtension) {
          rsExt._activePass = newPass;
          if (savedRsTargetW > 0 && savedRsTargetH > 0) {
            if (rsExt._activePassTargetSizeSlot) {
              rsExt._activePassTargetSizeSlot.width = savedRsTargetW;
              rsExt._activePassTargetSizeSlot.height = savedRsTargetH;
              rsExt._activePassTargetSize = rsExt._activePassTargetSizeSlot;
            } else {
              rsExt._activePassTargetSize = savedRsTargetSizeObj;
            }
          }
        } else if (rsExt._activePass === oldPass) {
          rsExt._activePass = newPass;
        }
        if (typeof rsExt._resetPassState === 'function') {
          rsExt._resetPassState(null);
        } else if (rsExt._passState) {
          rsExt._passState.pass = null;
        }
      }

      if (savedPipe && savedPipe.destroyed !== true) {
        try {
          processor._passSetPipeline(newPass, savedPipe);
        } catch (err) {
          processor._recordOpValidationError('SetPipeline', err);
        }
      }
      for (let i = 0; i < savedVbCount; i += 1) {
        const vb = savedVbs[i];
        try {
          processor._passSetVertexBuffer(newPass, vb.slot, vb.buffer, vb.offset, vb.size);
        } catch (err) {
          processor._recordOpValidationError('SetVertexBuffer', err);
        }
        vb.buffer = null;
      }
      for (let i = 0; i < savedExtraVbs.length; i += 1) {
        const vb = savedExtraVbs[i];
        try {
          processor._passSetVertexBuffer(newPass, vb.slot, vb.buffer, vb.offset, vb.size);
        } catch (err) {
          processor._recordOpValidationError('SetVertexBuffer', err);
        }
      }
      savedExtraVbs.length = 0;
      if (savedHasIb && savedIb.buffer) {
        try {
          processor._passSetIndexBuffer(newPass, savedIb.buffer, savedIb.format, savedIb.offset, savedIb.size);
        } catch (err) {
          processor._recordOpValidationError('SetIndexBuffer', err);
        }
      }
      savedIb.buffer = null;
      if (savedHasVp) {
        try {
          processor._passSetViewport(
            newPass,
            savedVp.x,
            savedVp.y,
            savedVp.w,
            savedVp.h,
            savedVp.minDepth,
            savedVp.maxDepth
          );
        } catch (err) {
          processor._recordOpValidationError('SetViewport', err);
        }
      }
      if (savedHasSc) {
        try {
          processor._passSetScissorRect(newPass, savedSc.x, savedSc.y, savedSc.w, savedSc.h);
        } catch (err) {
          processor._recordOpValidationError('SetScissorRect', err);
        }
      }
      if (savedHasBc) {
        try {
          processor._passSetBlendConstant(newPass, savedBc.r, savedBc.g, savedBc.b, savedBc.a);
        } catch (err) {
          processor._recordOpValidationError('SetBlendConstant', err);
        }
      }
      if (savedHasStencilRef) {
        try {
          processor._passSetStencilReference(newPass, savedStencilRef);
        } catch (err) {
          processor._recordOpValidationError('SetStencilReference', err);
        }
      }

      const remapped = aliasRes && aliasRes.remappedBindGroups ? aliasRes.remappedBindGroups : null;
      const remappedDyn = aliasRes && aliasRes.remappedDynamicOffsets ? aliasRes.remappedDynamicOffsets : null;
      const twins = (rsExt && rsExt._textureTwins) || processor._textureTwins || null;
      const trackTwins = Boolean(twins && typeof twins.markTextureWritten === 'function');
      for (let g = 0; g < 4; g += 1) {
        const origBg = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[g] : null;
        const remappedBg = getRemappedBgForSlot(remapped, g);
        const bg = remappedBg || origBg;
        if (!bg) continue;
        const isAutoRemapped = Boolean(origBg && (origBg._aliasDesc || origBg._remappedForPipeline));
        let dyn = isAutoRemapped
          ? null
          : getRemappedBgForSlot(remappedDyn, g) ||
            (ps.activeGroupDynamicOffsets ? ps.activeGroupDynamicOffsets[g] : null);
        const gId = ps.activeGroupIds ? ps.activeGroupIds[g] : 0;
        const gDesc =
          (ps.activeGroupDescs ? ps.activeGroupDescs[g] : null) ||
          (rsExt && rsExt.bindGroupDescriptors && gId
            ? rsExt.bindGroupDescriptors.get(gId) || null
            : null);
        if (!isAutoRemapped && dyn && dyn.length > 0) {
          dyn = this._sanitizeDynamicOffsetsForGroup(processor, rsExt, gId, gDesc, dyn);
        }
        try {
          processor._passSetBindGroup(newPass, g, bg, dyn);
          if (remappedBg) {
            ps.passHasAppliedAliasRemap = true;
          }
          if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
            rsExt._recordPassBindGroup(newPass, g, bg, dyn, 'render');
          }
          if (trackTwins) {
            const writableTexIds = gDesc && gDesc.writableStorageTexIds;
            if (writableTexIds) {
              for (let ti = 0; ti < writableTexIds.length; ti += 1) {
                twins.markTextureWritten(writableTexIds[ti]);
              }
            }
          }
        } catch (err) {
          processor._recordOpValidationError('SetBindGroup', err);
        }
      }
      clearDeferredRenderBindGroups(ps);
      this._recordDrawPassResourceUsages(
        processor,
        populateActiveAliasGroupDescs(ps),
        Boolean(aliasRes)
      );
      out.pass = newPass;
      out.aliasRes = aliasRes;
      return out;
    }

    _prepareRenderDrawPassSyncAndAliases(processor) {
      const ps = processor._presentState;
      this._lastRenderDrawAliasApplied = Boolean(ps && ps.passHasAppliedAliasRemap === true);
      if (!ps || !ps.encoder || ps.activePassKind !== 'render') {
        return ps ? ps.activePass : null;
      }
      const descs = populateActiveAliasGroupDescs(ps);
      const needsCrossDrawSplit = this._hasCrossDrawRenderPassConflict(processor, descs);
      const resolver = processor._passAliasResolver;
      const hasResolver = Boolean(resolver && typeof resolver.resolvePassAliases === 'function');
      let needsWithinDrawAlias = false;
      if (hasResolver && (needsCrossDrawSplit || ps.aliasResolvedGen !== ps.bindGroupStateGen)) {
        const aliasMask = detectPotentialPassAliasMask(descs);
        const hasAttConflict = hasRenderAttachmentTextureConflictSafe(
          descs,
          ps.activeRenderPassAttachments
        );
        if (
          (aliasMask !== 0 || hasAttConflict) &&
          canResolverHandleAliasOnEncoder(resolver, ps.encoder, aliasMask, hasAttConflict)
        ) {
          needsWithinDrawAlias = true;
        } else if (!needsCrossDrawSplit) {
          ps.aliasResolvedGen = ps.bindGroupStateGen;
        }
      }

      if (needsWithinDrawAlias) {
        const reopen = this._reopenActiveRenderPass(processor, true, descs);
        if (reopen.aliasRes) {
          this._lastRenderDrawAliasApplied = true;
        }
        return reopen.pass || ps.activePass;
      }
      if (needsCrossDrawSplit) {
        const canReopen = Boolean(
          ps.activeRenderPassDesc || (ps.activeRenderPassIsSwapchain === true && ps.swapchainView)
        );
        if (canReopen) {
          const reopen = this._reopenActiveRenderPass(processor, false, null);
          if (reopen.pass) {
            this._crossDrawPassSplits += 1;
            ps.aliasResolvedGen = ps.bindGroupStateGen;
            this._lastRenderDrawAliasApplied = false;
            return reopen.pass;
          }
        }
      }
      return ps.activePass;
    }

    _resolveAliasesBeforeRenderDraw(processor) {
      const ps = processor._presentState;
      const resolver = processor._passAliasResolver;
      if (
        !ps ||
        !ps.encoder ||
        !resolver ||
        typeof resolver.resolvePassAliases !== 'function' ||
        ps.aliasResolvedGen === ps.bindGroupStateGen
      ) {
        return ps ? ps.activePass : null;
      }
      const descs = populateActiveAliasGroupDescs(ps);
      const aliasMask = detectPotentialPassAliasMask(descs);
      const hasAttConflict = hasRenderAttachmentTextureConflictSafe(
        descs,
        ps.activeRenderPassAttachments
      );
      if (
        (aliasMask === 0 && !hasAttConflict) ||
        !canResolverHandleAliasOnEncoder(resolver, ps.encoder, aliasMask, hasAttConflict)
      ) {
        ps.aliasResolvedGen = ps.bindGroupStateGen;
        return ps.activePass;
      }
      const reopen = this._reopenActiveRenderPass(processor, true, descs);
      return reopen.pass;
    }

    endPresentActivePass(processor) {
      const ps = processor._presentState;
      if (ps.activePass || ps.activePassKind !== null) {
        const activePass = ps.activePass;
        const wasRender = ps.activePassKind === 'render';
        if (activePass) {
          try {
            activePass.end();
          } catch (err) {
            processor._recordOpValidationError('EndRenderPass', err);
          }
        }
        ps.activePass = null;
        ps.activePassKind = null;
        ps.activeRenderPassDesc = null;
        ps.activeRenderPassIsSwapchain = false;
        ps.passHasAppliedAliasRemap = false;
        clearActiveRenderPassAttachments(ps);
        clearRenderPassReloadScratch(ps);
        clearRenderPassUsageTracking(ps);
        clearDeferredRenderBindGroups(ps);
        this._computePassHasPipeline = false;
        ps.computePassHasPipeline = false;
        this._flushPendingPostPassMerges(processor);
        processor._clearPresentPassBindings();
        const rsExt = processor._getRenderStateExtension();
        if (rsExt && typeof rsExt._resetPassState === 'function') {
          rsExt._resetPassState(null);
        }
        if (
          wasRender &&
          rsExt &&
          typeof rsExt._clearActivePassFormats === 'function' &&
          activePass &&
          rsExt._activePass === activePass
        ) {
          rsExt._clearActivePassFormats();
        }
        if (wasRender && ps.encoder) {
          if (rsExt && typeof rsExt._flushActivePassProxies === 'function') {
            try {
              rsExt._flushActivePassProxies(ps.encoder);
            } catch (err) {
              processor._recordOpValidationError('EndRenderPass', err);
            }
          }
        }
        ps.activeComputePassDispatches = 0;
        ps.chunkPassCount = (ps.chunkPassCount || 0) + 1;
        this._maybeFlushSubmitChunkAtPassBoundary(processor);
      }
    }

    ensurePresentRenderPass(processor, pipelineIdHint = null) {
      const ps = processor._presentState;
      if (ps.activePassKind === 'render' && ps.activePass) return ps.activePass;
      processor._endPresentActivePass();
      if (
        processor._textureTwins &&
        typeof processor._textureTwins.refreshPendingTwins === 'function'
      ) {
        processor._textureTwins.refreshPendingTwins(ps.encoder);
      }
      populateSwapchainRenderPassAttachment(processor, ps);
      if (
        processor._passAliasResolver &&
        typeof processor._passAliasResolver.resolvePassAliases === 'function' &&
        ps.encoder
      ) {
        const aliasDescs = populateActiveAliasGroupDescs(ps);
        const aliasMask = detectPotentialPassAliasMask(aliasDescs);
        const hasAttConflict = hasRenderAttachmentTextureConflictSafe(
          aliasDescs,
          ps.activeRenderPassAttachments
        );
        if (
          canResolverHandleAliasOnEncoder(
            processor._passAliasResolver,
            ps.encoder,
            aliasMask,
            hasAttConflict
          )
        ) {
          const resolver = processor._passAliasResolver;
          const hadBefore = this._captureUnfixableTexCounts(resolver);
          let aliasRes = null;
          try {
            const activeAtts =
              ps.activeRenderPassAttachments && ps.activeRenderPassAttachments.length > 0
                ? ps.activeRenderPassAttachments
                : null;
            aliasRes = resolver.resolvePassAliases(
              ps.encoder,
              aliasDescs,
              ps.activeGroupDynamicOffsets,
              activeAtts
            );
            this._passAliasResolutions += 1;
            ps.aliasResolvedGen = ps.bindGroupStateGen;
            if (aliasRes && aliasRes.remappedBindGroups) {
              ps.pendingAliasRemappedBindGroups = aliasRes.remappedBindGroups;
              ps.pendingAliasRemappedDynamicOffsets = aliasRes.remappedDynamicOffsets || null;
            }
            if (aliasRes && aliasRes.postPassMerges) {
              ps.pendingPostPassMerges = aliasRes.postPassMerges;
            }
          } catch (err) {
            processor._recordOpValidationError('PassAliasResolve', err);
          }
          this._warnUnfixableTexAliases(
            processor,
            resolver,
            Boolean((aliasMask & 2) !== 0 || hasAttConflict),
            aliasRes,
            hadBefore
          );
        }
      }
      const reuseScratch = this._canReusePassDescScratch(ps.encoder);
      let attachment;
      let passDesc;
      if (reuseScratch) {
        attachment = this._scratchSwapchainAttachment;
        attachment.view = ps.swapchainView;
        attachment.loadOp = ps.renderPassOpened ? 'load' : 'clear';
        attachment.storeOp = 'store';
        attachment.clearValue = ps.renderPassOpened ? undefined : processor._clearColor;
        passDesc = this._scratchSwapchainPassDesc;
        passDesc.timestampWrites = undefined;
      } else {
        attachment = {
          view: ps.swapchainView,
          loadOp: ps.renderPassOpened ? 'load' : 'clear',
          storeOp: 'store',
        };
        if (!ps.renderPassOpened) {
          attachment.clearValue = processor._clearColor;
        }
        passDesc = {
          colorAttachments: [attachment],
        };
      }
      if (ps.timerSupported && typeof processor.passTimer.getPassTimestampWrites === 'function') {
        const pid = pipelineIdHint !== null ? pipelineIdHint : ps.activePipelineId;
        const shaderHash = processor._resolveShaderHashForPipeline(pid, 'render');
        const tsWrites = processor.passTimer.getPassTimestampWrites(
          `render_${ps.renderPassIdx}`,
          'render',
          shaderHash
        );
        if (tsWrites) {
          passDesc.timestampWrites = tsWrites;
        }
      }
      ps.renderPassIdx += 1;
      let pass = null;
      try {
        pass = ps.encoder.beginRenderPass(passDesc);
      } finally {
        if (reuseScratch) {
          attachment.view = null;
          attachment.clearValue = undefined;
          passDesc.timestampWrites = undefined;
        }
      }
      if (!pass) {
        ps.activePass = null;
        ps.activePassKind = null;
        clearActiveRenderPassAttachments(ps);
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = pass;
      ps.activePassKind = 'render';
      ps.renderPassOpened = true;
      ps.activeRenderPassDesc = null;
      ps.activeRenderPassIsSwapchain = true;
      ps.passHasAppliedAliasRemap = false;
      clearRenderPassReloadScratch(ps);
      clearRenderPassUsageTracking(ps);
      clearDeferredRenderBindGroups(ps);
      const swapFmt =
        (ps.swapchainTexture && ps.swapchainTexture.format) ||
        processor._swapchainFormat ||
        processor.format ||
        'bgra8unorm';
      const fmtScratch =
        ps.activePassFormatsScratch ||
        (ps.activePassFormatsScratch = {
          colorFormats: [],
          depthFormat: null,
          sampleCount: 1,
          depthReadOnly: false,
          stencilReadOnly: false,
        });
      fmtScratch.colorFormats.length = 1;
      fmtScratch.colorFormats[0] = swapFmt;
      fmtScratch.depthFormat = null;
      fmtScratch.sampleCount = 1;
      fmtScratch.depthReadOnly = false;
      fmtScratch.stencilReadOnly = false;
      ps.activePassFormats = fmtScratch;
      ps.activePipelinePassFormatsChecked = null;
      processor._resetActivePassState();
      this._applyPendingAliasRemappedBindGroups(processor, pass);
      return ps.activePass;
    }

    ensurePresentComputePass(processor, pipelineIdHint = null) {
      const ps = processor._presentState;
      if (ps.activePassKind === 'compute' && ps.activePass) return ps.activePass;
      processor._endPresentActivePass();
      this._computePassHasPipeline = false;
      ps.computePassHasPipeline = false;
      if (
        processor._textureTwins &&
        typeof processor._textureTwins.refreshPendingTwins === 'function'
      ) {
        processor._textureTwins.refreshPendingTwins(ps.encoder);
      }
      if (
        processor._passAliasResolver &&
        typeof processor._passAliasResolver.resolvePassAliases === 'function' &&
        ps.encoder
      ) {
        const aliasDescs = populateActiveAliasGroupDescs(ps);
        const aliasMask = detectPotentialPassAliasMask(aliasDescs);
        if (canResolverHandleAliasOnEncoder(processor._passAliasResolver, ps.encoder, aliasMask)) {
          try {
            const aliasRes = processor._passAliasResolver.resolvePassAliases(
              ps.encoder,
              aliasDescs,
              ps.activeGroupDynamicOffsets
            );
            this._passAliasResolutions += 1;
            ps.aliasResolvedGen = ps.bindGroupStateGen;
            if (aliasRes && aliasRes.remappedBindGroups) {
              ps.pendingAliasRemappedBindGroups = aliasRes.remappedBindGroups;
              ps.pendingAliasRemappedDynamicOffsets = aliasRes.remappedDynamicOffsets || null;
            }
            if (aliasRes && aliasRes.postPassMerges) {
              ps.pendingPostPassMerges = aliasRes.postPassMerges;
            }
          } catch (err) {
            processor._recordOpValidationError('PassAliasResolve', err);
          }
        }
      }
      const reuseScratch = this._canReusePassDescScratch(ps.encoder);
      let pass = null;
      if (ps.timerSupported && typeof processor.passTimer.getPassTimestampWrites === 'function') {
        const pid = pipelineIdHint !== null ? pipelineIdHint : ps.activeComputePipelineId;
        const shaderHash = processor._resolveShaderHashForPipeline(pid, 'compute');
        const tsWrites = processor.passTimer.getPassTimestampWrites(
          `compute_${ps.computePassIdx}`,
          'compute',
          shaderHash
        );
        ps.computePassIdx += 1;
        if (tsWrites) {
          if (reuseScratch) {
            const cDesc = this._scratchComputePassDesc;
            cDesc.timestampWrites = tsWrites;
            try {
              pass = ps.encoder.beginComputePass(cDesc);
            } finally {
              cDesc.timestampWrites = undefined;
            }
          } else {
            pass = ps.encoder.beginComputePass({ timestampWrites: tsWrites });
          }
        } else {
          pass = ps.encoder.beginComputePass();
        }
      } else {
        ps.computePassIdx += 1;
        pass = ps.encoder.beginComputePass();
      }
      if (!pass) {
        ps.activePass = null;
        ps.activePassKind = null;
        ps.activeRenderPassDesc = null;
        ps.activeRenderPassIsSwapchain = false;
        ps.passHasAppliedAliasRemap = false;
        clearActiveRenderPassAttachments(ps);
        clearRenderPassReloadScratch(ps);
        clearRenderPassUsageTracking(ps);
        clearDeferredRenderBindGroups(ps);
        this._computePassHasPipeline = false;
        ps.computePassHasPipeline = false;
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = pass;
      ps.activePassKind = 'compute';
      clearActiveRenderPassAttachments(ps);
      this._computePassHasPipeline = false;
      ps.computePassHasPipeline = false;
      processor._resetActivePassState();
      const pendingRemapped = ps.pendingAliasRemappedBindGroups || null;
      const pendingRemappedDyn = ps.pendingAliasRemappedDynamicOffsets || null;
      ps.pendingAliasRemappedBindGroups = null;
      ps.pendingAliasRemappedDynamicOffsets = null;
      const rsExt =
        processor && typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : null;
      this._rebindActiveComputeBindGroups(
        processor,
        pass,
        rsExt,
        pendingRemapped,
        pendingRemappedDyn,
        pipelineIdHint
      );
      return ps.activePass;
    }

    beginExtensionRenderPass(processor, descriptor) {
      const ps = processor._presentState;
      processor._endPresentActivePass();
      const twins = processor._textureTwins || null;
      if (twins && typeof twins.refreshPendingTwins === 'function') {
        twins.refreshPendingTwins(ps.encoder);
      }
      populateActiveRenderPassAttachmentsFromDescriptor(processor, ps, descriptor);
      if (
        processor._passAliasResolver &&
        typeof processor._passAliasResolver.resolvePassAliases === 'function' &&
        ps.encoder
      ) {
        const aliasDescs = populateActiveAliasGroupDescs(ps);
        const aliasMask = detectPotentialPassAliasMask(aliasDescs);
        const hasAttConflict = hasRenderAttachmentTextureConflictSafe(
          aliasDescs,
          ps.activeRenderPassAttachments
        );
        if (
          canResolverHandleAliasOnEncoder(
            processor._passAliasResolver,
            ps.encoder,
            aliasMask,
            hasAttConflict
          )
        ) {
          const resolver = processor._passAliasResolver;
          const hadBefore = this._captureUnfixableTexCounts(resolver);
          let aliasRes = null;
          try {
            const activeAtts =
              ps.activeRenderPassAttachments && ps.activeRenderPassAttachments.length > 0
                ? ps.activeRenderPassAttachments
                : null;
            aliasRes = resolver.resolvePassAliases(
              ps.encoder,
              aliasDescs,
              ps.activeGroupDynamicOffsets,
              activeAtts
            );
            this._passAliasResolutions += 1;
            ps.aliasResolvedGen = ps.bindGroupStateGen;
            if (aliasRes && aliasRes.remappedBindGroups) {
              ps.pendingAliasRemappedBindGroups = aliasRes.remappedBindGroups;
              ps.pendingAliasRemappedDynamicOffsets = aliasRes.remappedDynamicOffsets || null;
            }
            if (aliasRes && aliasRes.postPassMerges) {
              ps.pendingPostPassMerges = aliasRes.postPassMerges;
            }
          } catch (err) {
            processor._recordOpValidationError('PassAliasResolve', err);
          }
          this._warnUnfixableTexAliases(
            processor,
            resolver,
            Boolean((aliasMask & 2) !== 0 || hasAttConflict),
            aliasRes,
            hadBefore
          );
        }
      }
      let appliedScratchTsWrites = false;
      if (
        ps.timerSupported &&
        typeof processor.passTimer.getPassTimestampWrites === 'function' &&
        descriptor &&
        descriptor.timestampWrites === undefined
      ) {
        const passLabel =
          typeof descriptor.label === 'string' && descriptor.label.length > 0
            ? descriptor.label
            : `render_${ps.renderPassIdx}`;
        const shaderHash = processor._resolveShaderHashForPipeline(ps.activePipelineId, 'render');
        const tsWrites = processor.passTimer.getPassTimestampWrites(passLabel, 'render', shaderHash);
        if (tsWrites) {
          descriptor.timestampWrites = tsWrites;
          appliedScratchTsWrites = Boolean(descriptor._isScratchPassDescriptor === true);
        }
      }
      ps.renderPassIdx += 1;
      let pass = null;
      try {
        pass = ps.encoder.beginRenderPass(descriptor);
      } finally {
        if (appliedScratchTsWrites) {
          descriptor.timestampWrites = undefined;
        }
      }
      if (!pass) {
        ps.activePass = null;
        ps.activePassKind = null;
        clearActiveRenderPassAttachments(ps);
        processor._resetActivePassState();
        return null;
      }
      ps.activePass = pass;
      ps.activePassKind = 'render';
      ps.renderPassOpened = true;
      ps.activeRenderPassDesc = snapshotRenderPassReloadDesc(ps, descriptor);
      ps.activeRenderPassIsSwapchain = false;
      ps.passHasAppliedAliasRemap = false;
      clearRenderPassUsageTracking(ps);
      clearDeferredRenderBindGroups(ps);
      this._updatePassFormatsFromDescriptor(processor, descriptor);
      if (twins && descriptor && typeof twins.hasAnyTwins === 'function' && twins.hasAnyTwins()) {
        const colors = descriptor.colorAttachments;
        if (Array.isArray(colors)) {
          for (let i = 0; i < colors.length; i += 1) {
            const att = colors[i];
            if (!att || !att.view) continue;
            if (Number.isInteger(att.textureId) && att.textureId > 0) {
              twins.markTextureWritten(att.textureId);
            } else if (att.view.texture && typeof twins.markTextureObjectWritten === 'function') {
              twins.markTextureObjectWritten(att.view.texture);
            }
          }
        }
        const ds = descriptor.depthStencilAttachment;
        if (ds && ds.view && !ds.depthReadOnly && ds.depthLoadOp !== undefined) {
          if (Number.isInteger(ds.textureId) && ds.textureId > 0) {
            twins.markTextureWritten(ds.textureId);
          } else if (ds.view.texture && typeof twins.markTextureObjectWritten === 'function') {
            twins.markTextureObjectWritten(ds.view.texture);
          }
        }
      }
      processor._resetActivePassState();
      this._applyPendingAliasRemappedBindGroups(processor, pass);
      return ps.activePass;
    }

    _promotePendingAsyncPipeline(processor, pipelineId, kind) {
      const targetKind = kind === 'compute' ? 'compute' : 'render';
      // If the pipeline is still waiting in _pendingRangedPipelines for its ranged shader module(s)
      // to compile, record demand promotion so: (a) its shader jumps ahead in _rangedShaderCompileQueue,
      // and (b) onRangedShaderSettled immediately promotes the newly-enqueued AsyncPipelineCache job
      // to DEMAND instead of letting actively-dispatched 3D compute pipelines starve behind renders.
      const pendingRec =
        processor && processor._pendingRangedPipelines
          ? processor._pendingRangedPipelines.get(pipelineId) || null
          : null;
      if (pendingRec && pendingRec.promotedDemand !== true) {
        pendingRec.promotedDemand = true;
        const q = processor._rangedShaderCompileQueue;
        const sids = pendingRec.shaderIds;
        if (Array.isArray(q) && q.length > 0 && Array.isArray(sids) && sids.length > 0) {
          for (let i = 0; i < q.length; i += 1) {
            const job = q[i];
            if (job && job.shaderId !== undefined && sids.includes(job.shaderId)) {
              job.demandPromoted = true;
            }
          }
        }
      }
      const asyncCache = processor && processor.asyncPipelineCache;
      if (!asyncCache) {
        return;
      }
      // Elevate actively-dispatched compute pipelines (deferred lighting, visibility buffer,
      // tonemapping) to the same DEMAND/CRITICAL priority as actively-drawn render pipelines
      // so 3D compute passes never starve behind hundreds of DEMAND material render pipelines.
      if (typeof asyncCache.promoteOnDraw === 'function') {
        asyncCache.promoteOnDraw(pipelineId, targetKind);
      } else if (typeof asyncCache.promote === 'function') {
        asyncCache.promote(pipelineId, 'critical', targetKind);
      }
    }

    executePresentRenderDraw(processor, drawOpName, cmd, isIndexed, indirectBuffer = null) {
      const ps = processor._presentState;
      let pass = processor._ensurePresentRenderPass();
      if (!pass) return;
      const rsExt = processor._getRenderStateExtension ? processor._getRenderStateExtension() : null;
      const isIndirect = indirectBuffer !== null;
      const count = isIndirect ? 1 : isIndexed ? cmd.indexCount : cmd.vertexCount;
      const instanceCount = isIndirect ? 1 : cmd.instanceCount;
      processor._maybeSpecializeFallbackPipeline(pass, count, instanceCount);
      const activePipelineId = ps.activePipelineId;
      const pipeMeta =
        activePipelineId !== null
          ? ps.activePipelineMeta !== undefined
            ? ps.activePipelineMeta
            : processor._pipelineMeta.get(activePipelineId) || null
          : null;
      let activePipeline =
        activePipelineId !== null
          ? ps.activePipeline || processor.pipelines.get(activePipelineId) || null
          : null;
      if (
        activePipelineId !== null &&
        ps.specializedActiveKey === null &&
        ps.activePassFormats &&
        (ps.activePipelinePassPending ||
          ps.activePipelinePassIncompatible ||
          ps.activePipelinePassFormatsChecked !== ps.activePassFormats)
      ) {
        const basePipe = processor.pipelines.get(activePipelineId) || activePipeline || null;
        if (basePipe) {
          const compatRes = this._resolvePassCompatibleRenderPipeline(
            processor,
            activePipelineId,
            basePipe,
            rsExt
          );
          ps.activePipelinePassFormatsChecked = ps.activePassFormats;
          if (compatRes.status === 'pending') {
            ps.activePipelinePassPending = true;
            ps.activePipelinePassIncompatible = false;
            ps.activePipeline = null;
            this._promotePendingAsyncPipeline(processor, activePipelineId, 'render');
            processor._pendingAsyncPipelineSkips += 1;
            return;
          }
          if (compatRes.status === 'incompatible' || !compatRes.pipeline) {
            ps.activePipelinePassPending = false;
            ps.activePipelinePassIncompatible = true;
            ps.activePipeline = null;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            return;
          }
          ps.activePipelinePassPending = false;
          ps.activePipelinePassIncompatible = false;
          const activePassState = processor._activePassState || null;
          if (
            compatRes.pipeline !== ps.activePipeline ||
            (activePassState && activePassState.pipeline !== compatRes.pipeline)
          ) {
            try {
              if (typeof processor._passSetPipeline === 'function') {
                processor._passSetPipeline(pass, compatRes.pipeline);
              }
              ps.activePipeline = compatRes.pipeline;
              activePipeline = compatRes.pipeline;
              ps.autoLayoutBoundGroupsMask = 0;
            } catch (err) {
              ps.activePipeline = null;
              processor._recordOpValidationError('SetPipeline', err);
              return;
            }
          }
        }
      }
      if (
        activePipeline &&
        activePipeline.destroyed !== true &&
        ps.specializedActiveKey === null &&
        processor._activePassState &&
        processor._activePassState.pipeline !== activePipeline &&
        typeof processor._passSetPipeline === 'function'
      ) {
        try {
          processor._passSetPipeline(pass, activePipeline);
          ps.activePipeline = activePipeline;
        } catch (err) {
          ps.activePipeline = null;
          processor._recordOpValidationError('SetPipeline', err);
          return;
        }
      }
      const requireBoundRenderPipeline = Boolean(
        (typeof GPUDevice !== 'undefined' && processor.device instanceof GPUDevice) ||
          this._inCoalescedPresent ||
          rsExt !== null ||
          ps.activeRenderPassDesc !== null ||
          (processor.pipelines && processor.pipelines.size > 0) ||
          (processor._pipelineMeta && processor._pipelineMeta.size > 0)
      );
      if (requireBoundRenderPipeline && activePipelineId === null && ps.specializedActiveKey === null) {
        this._noPipelineDrawSkips += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(null, true, 0);
        }
        return;
      }
      if (activePipelineId !== null && !activePipeline && ps.specializedActiveKey === null) {
        if (ps.activePipelinePassPending || processor.isAsyncPipelinePending(activePipelineId)) {
          // W103 / #2419 / #663: still compiling; immediately promote actively-drawn render
          // pipeline to CRITICAL/DEMAND priority (zero-alloc) so it preempts queued compiles.
          this._promotePendingAsyncPipeline(processor, activePipelineId, 'render');
          processor._pendingAsyncPipelineSkips += 1;
          return;
        }
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        }
        processor._recordOpValidationError(
          drawOpName,
          `skipped draw: render pipeline ${activePipelineId} is unavailable`
        );
        return;
      }
      if (!this._ensureAutoLayoutGroupsBound(processor, pass, false, rsExt, true)) {
        this._overLimitDrawSkips += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        }
        return;
      }
      if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, false, rsExt, true)) {
        this._bglMismatchDrawSkips += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        }
        return;
      }
      if (isIndexed && !isIndirect && processor._activePassState) {
        const ib = processor._activePassState.indexBuffer;
        if (ib && ib.valid) {
          if (!ib.buffer || ib.buffer.destroyed === true) {
            this._indexBufferValidationSkips += 1;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            processor._recordOpValidationError(
              drawOpName,
              `skipped ${drawOpName}: bound index buffer is destroyed`
            );
            return;
          }
          if (pipeMeta && pipeMeta.stripIndexFormat && ib.format !== pipeMeta.stripIndexFormat) {
            this._indexBufferValidationSkips += 1;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            processor._recordOpValidationError(
              drawOpName,
              `skipped ${drawOpName}: stripIndexFormat '${pipeMeta.stripIndexFormat}' does not match bound index buffer format '${ib.format}'`
            );
            return;
          }
          if (typeof ib.buffer.size === 'number' && Number.isFinite(ib.buffer.size)) {
            const elemBytes = ib.format === 'uint32' ? 4 : 2;
            const ibOff = typeof ib.offset === 'number' && ib.offset >= 0 ? ib.offset : 0;
            const availFromBuf = Math.max(0, ib.buffer.size - ibOff);
            const effectiveIbSize =
              typeof ib.size === 'number' && Number.isFinite(ib.size) && ib.size >= 0
                ? Math.min(ib.size, availFromBuf)
                : availFromBuf;
            const requiredIbBytes = (cmd.firstIndex + cmd.indexCount) * elemBytes;
            if (requiredIbBytes > effectiveIbSize) {
              this._indexBufferValidationSkips += 1;
              processor._skippedDrawCount += 1;
              if (processor._diagnosticsTracker) {
                processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
              }
              processor._recordOpValidationError(
                drawOpName,
                `skipped ${drawOpName}: index range [${cmd.firstIndex}, ${cmd.firstIndex + cmd.indexCount}) (${requiredIbBytes}B) exceeds bound index buffer size ${effectiveIbSize}B`
              );
              return;
            }
          }
        }
      }
      if (
        ps.specializedActiveKey === null &&
        pipeMeta &&
        Array.isArray(pipeMeta.vertexSlotMeta) &&
        pipeMeta.vertexSlotMeta.length > 0 &&
        processor._activePassState
      ) {
        const aps = processor._activePassState;
        const vSlots = pipeMeta.vertexSlotMeta;
        const requireBoundVertexSlots = Boolean(
          this._everSawSetVertexBuffer ||
            (typeof GPUDevice !== 'undefined' && processor.device instanceof GPUDevice) ||
            (processor.device && typeof processor.device.pushErrorScope === 'function')
        );
        for (let vi = 0; vi < vSlots.length; vi += 1) {
          const sm = vSlots[vi];
          if (!sm) continue;
          const slotIdx = sm.slot;
          const vbEntry =
            slotIdx >= 0 && slotIdx < 8
              ? aps.vertexBuffers[slotIdx]
              : aps.extraVertexBuffers
                ? aps.extraVertexBuffers.get(slotIdx)
                : null;
          const isDestroyed = Boolean(vbEntry && vbEntry.buffer && vbEntry.buffer.destroyed === true);
          const isMissing = !vbEntry || !vbEntry.valid || !vbEntry.buffer;
          if (isDestroyed || (isMissing && requireBoundVertexSlots)) {
            this._vertexBufferValidationSkips += 1;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            processor._recordOpValidationError(
              drawOpName,
              `skipped ${drawOpName} on pipeline ${activePipelineId}: required vertex buffer slot ${slotIdx} is unbound or destroyed`
            );
            return;
          }
        }
      }
      const syncedPass = this._prepareRenderDrawPassSyncAndAliases(processor);
      if (syncedPass) pass = syncedPass;
      const group0Entry =
        ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
      if (
        (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
        (group0Entry && group0Entry.overLimits === true && !group0Entry.bindGroup)
      ) {
        this._overLimitDrawSkips += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        }
        return;
      }
      const activeBg0 =
        (ps.activeGroupBindGroups && ps.activeGroupBindGroups[0]) ||
        (processor._activePassState &&
          processor._activePassState.bindGroups &&
          processor._activePassState.bindGroups[0]) ||
        null;
      const hasLiveGroup0 = Boolean(
        (group0Entry && group0Entry.bindGroup) ||
          (activeBg0 && activeBg0 !== SENTINEL_BOUND_BIND_GROUP && activeBg0.destroyed !== true)
      );
      if (pipeMeta && pipeMeta.expectsGroup0 && !hasLiveGroup0) {
        processor._unboundBindGroupCount += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        }
        processor._recordOpValidationError(
          drawOpName,
          `skipped draw on pipeline ${activePipelineId}: expected @group(0) bind group is not bound`
        );
        return;
      }
      if (
        requireBoundRenderPipeline &&
        ps.specializedActiveKey === null &&
        processor._activePassState &&
        !processor._activePassState.pipeline
      ) {
        this._noPipelineDrawSkips += 1;
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        }
        return;
      }
      this._flushDeferredRenderBindGroups(processor, pass, rsExt);
      // Hard pre-draw @group(0) verification: guarantee slot 0 is physically bound on `pass`
      // before Draw / DrawIndexed / DrawIndirect / DrawIndexedIndirect, or cleanly skip if
      // the active render pipeline expects @group(0) and no compatible bind group is available.
      if (processor._activePassState && !processor._activePassState.bindGroups[0]) {
        const bg0 = ps.activeGroupBindGroups ? ps.activeGroupBindGroups[0] : null;
        const activePipeForCheck =
          activePipeline ||
          (activePipelineId !== null
            ? ps.activePipeline || (processor.pipelines ? processor.pipelines.get(activePipelineId) || null : null)
            : null);
        const bgCodec = resolveBindGroupCodec();
        const isAutoForCheck = Boolean(
          bgCodec &&
            typeof bgCodec.isPipelineAutoLayout === 'function' &&
            activePipeForCheck &&
            bgCodec.isPipelineAutoLayout(rsExt, false, activePipelineId, activePipeForCheck)
        );
        const plMetaForCheck =
          !isAutoForCheck && activePipelineId !== null && rsExt
            ? this._resolveExplicitPipelineLayoutMeta(processor, false, activePipelineId, rsExt)
            : null;
        if (
          bg0 &&
          bg0 !== SENTINEL_BOUND_BIND_GROUP &&
          bg0.destroyed !== true &&
          ps.specializedActiveKey === null
        ) {
          let bg0Compat = false;
          if (isAutoForCheck) {
            bg0Compat = Boolean(
              bg0._remappedForPipeline === activePipeForCheck ||
                bg0._v1DirectForPipeline === activePipeForCheck
            );
          } else {
            bg0Compat = Boolean(!bg0._remappedForPipeline && !bg0._aliasDesc);
            if (
              bg0Compat &&
              plMetaForCheck &&
              Array.isArray(plMetaForCheck.groupBglIds) &&
              plMetaForCheck.groupBglIds[0] > 0
            ) {
              const g0Id = ps.activeGroupIds ? ps.activeGroupIds[0] : 0;
              const g0Desc =
                (ps.activeGroupDescs ? ps.activeGroupDescs[0] : null) ||
                (rsExt && rsExt.bindGroupDescriptors && g0Id > 0
                  ? rsExt.bindGroupDescriptors.get(g0Id) || null
                  : null);
              const actualBglId = g0Desc && typeof g0Desc.layoutId === 'number' ? g0Desc.layoutId : 0;
              if (actualBglId > 0 && !areBglEntriesCompatible(rsExt, actualBglId, plMetaForCheck.groupBglIds[0])) {
                bg0Compat = false;
              }
            }
          }
          if (bg0Compat) {
            const isAutoRemapped0 = Boolean(bg0._aliasDesc || bg0._remappedForPipeline);
            let dyn0 = isAutoRemapped0
              ? null
              : ps.activeGroupDynamicOffsets
                ? ps.activeGroupDynamicOffsets[0]
                : null;
            if (!isAutoRemapped0 && dyn0 && dyn0.length > 0) {
              const g0Id = ps.activeGroupIds ? ps.activeGroupIds[0] : 0;
              const g0Desc =
                (ps.activeGroupDescs ? ps.activeGroupDescs[0] : null) ||
                (rsExt && rsExt.bindGroupDescriptors && g0Id > 0
                  ? rsExt.bindGroupDescriptors.get(g0Id) || null
                  : null);
              if (g0Desc && g0Desc.dynamicSlotMeta) {
                dyn0 = this._sanitizeDynamicOffsetsForGroup(
                  processor,
                  rsExt,
                  g0Id,
                  g0Desc,
                  dyn0,
                  SKIP_TELEMETRY_SANITIZE_OPTS
                );
              }
            }
            try {
              processor._passSetBindGroup(pass, 0, bg0, dyn0);
              if (rsExt && typeof rsExt._recordPassBindGroup === 'function') {
                rsExt._recordPassBindGroup(pass, 0, bg0, dyn0, 'render');
              }
            } catch (err) {
              processor._recordOpValidationError('SetBindGroup', err);
            }
          }
        }
        if (
          !processor._activePassState.bindGroups[0] &&
          requireBoundRenderPipeline &&
          ps.specializedActiveKey === null
        ) {
          const autoMeta =
            rsExt && rsExt.renderPipelineAutoLayoutMeta && activePipelineId !== null
              ? rsExt.renderPipelineAutoLayoutMeta.get(activePipelineId) || null
              : null;
          const autoExpectsG0 = Boolean(
            autoMeta &&
              autoMeta.expectsGroup0 !== false &&
              (autoMeta.expectsGroup0 === true ||
                !Array.isArray(autoMeta.wgslBindings) ||
                autoMeta.wgslBindings.length > 0 ||
                (autoMeta._wgslBindingsByGroup instanceof Map &&
                  Array.isArray(autoMeta._wgslBindingsByGroup.get(0)) &&
                  autoMeta._wgslBindingsByGroup.get(0).length > 0))
          );
          const explicitExpectsG0 = Boolean(
            plMetaForCheck &&
              Array.isArray(plMetaForCheck.groupBglIds) &&
              plMetaForCheck.groupBglIds[0] > 0
          );
          const expectsG0 = Boolean(
            (pipeMeta && pipeMeta.expectsGroup0) || explicitExpectsG0 || autoExpectsG0
          );
          if (expectsG0) {
            processor._unboundBindGroupCount += 1;
            processor._skippedDrawCount += 1;
            if (processor._diagnosticsTracker) {
              processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
            }
            processor._recordOpValidationError(
              drawOpName,
              `skipped ${drawOpName} on pipeline ${activePipelineId}: @group(0) bind group is not bound on active render pass`
            );
            return;
          }
        }
      }
      this._recordDrawPassResourceUsages(
        processor,
        populateActiveAliasGroupDescs(ps),
        this._lastRenderDrawAliasApplied
      );
      try {
        if (isIndirect) {
          if (isIndexed) {
            pass.drawIndexedIndirect(indirectBuffer, cmd.offset);
          } else {
            pass.drawIndirect(indirectBuffer, cmd.offset);
          }
        } else if (isIndexed) {
          pass.drawIndexed(
            cmd.indexCount,
            cmd.instanceCount,
            cmd.firstIndex,
            cmd.baseVertex,
            cmd.firstInstance
          );
        } else {
          pass.draw(cmd.vertexCount, cmd.instanceCount, cmd.firstVertex, cmd.firstInstance);
        }
      } catch (err) {
        processor._skippedDrawCount += 1;
        if (processor._diagnosticsTracker) {
          processor._diagnosticsTracker.recordDraw(activePipelineId, true, 0);
        }
        if (/\b(?:group|bind\s*group)\b/i.test(String(err))) {
          processor._unboundBindGroupCount += 1;
        }
        processor._recordOpValidationError(drawOpName, err);
        return;
      }
      processor._drawCallCount += 1;
      processor._frameDrawsThisFrame += 1;
      if (ps) {
        ps.chunkDrawCount = (ps.chunkDrawCount || 0) + 1;
      }
      if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDraw(activePipelineId);
      if (ps.specializedActiveKey === null && activePipelineId !== null) {
        this._noteSampleTypeHintsForActivePass(processor, false, activePipelineId, rsExt);
      }
      if (
        processor._diagnosticsTracker &&
        typeof processor._diagnosticsTracker.recordDraw === 'function' &&
        activePipelineId !== null
      ) {
        const g0Id =
          group0Entry && typeof group0Entry.bindGroupId === 'number' ? group0Entry.bindGroupId : 0;
        let g0Flags =
          g0Id > 0 && typeof processor._diagnosticsTracker.getBindGroupFlags === 'function'
            ? processor._diagnosticsTracker.getBindGroupFlags(g0Id) || 0
            : 0;
        if (group0Entry && group0Entry.bindGroup) {
          if (group0Entry.bindGroup._hasDummyBindings) g0Flags |= 1;
          if (group0Entry.bindGroup._hasZeroPadCbv) g0Flags |= 2;
        }
        processor._diagnosticsTracker.recordDraw(activePipelineId, false, g0Flags);
      }
      const isClearPipe = Boolean(pipeMeta && pipeMeta.isClear === true);
      if (pipeMeta && pipeMeta.isRealPack && ps.specializedActiveKey === null) {
        processor._realPackDrawCount += 1;
        processor._frameRealPackDrawsThisFrame += 1;
      } else if (
        (pipeMeta && (pipeMeta.isFallback || pipeMeta.usesFallbackShader)) ||
        ps.specializedActiveKey !== null
      ) {
        processor._fallbackDrawCount += 1;
        processor._frameFallbackDrawsThisFrame += 1;
      }
      if (!isClearPipe) {
        processor._frameNonClearDrawsThisFrame += 1;
      }
    }

    _noteSampleTypeHintsForActivePass(processor, isCompute, pipelineId, rsExt) {
      if (!rsExt || pipelineId === null || pipelineId === undefined) return;
      const hints =
        rsExt.sampleTypeHints ||
        (typeof rsExt.getSampleTypeHints === 'function' ? rsExt.getSampleTypeHints() : null);
      if (!hints || typeof hints.noteFromBindGroup !== 'function' || hints.size >= hints.maxHints) {
        return;
      }
      const ps = processor._presentState;
      if (!ps) return;
      const bgs = ps.activeGroupBindGroups;
      const rawDescs = ps.activeGroupDescs;
      const activeIds = ps.activeGroupIds;
      const passBgs = processor._activePassState ? processor._activePassState.bindGroups : null;
      if (!bgs && !rawDescs && !passBgs) return;
      const autoMask = ps.autoLayoutBoundGroupsMask || 0;
      const descMap = rsExt.bindGroupDescriptors || null;

      // Zero-alloc hot-path fast scan: exit immediately when no active group has sampleTypeDummies.
      let anyDummies = false;
      for (let g = 0; g < 4; g += 1) {
        const bg = (passBgs && passBgs[g]) || (bgs && bgs[g]) || null;
        if (!bg && (autoMask & (1 << g)) !== 0) continue;
        if (bg && bg._remappedForPipeline) {
          if (bg._sampleTypeDummies && bg._sampleTypeDummies.length > 0) {
            anyDummies = true;
            break;
          }
          continue;
        }
        if (bg) {
          if (bg._sampleTypeDummies && bg._sampleTypeDummies.length > 0) {
            anyDummies = true;
            break;
          }
          if (
            bg._aliasDesc &&
            bg._aliasDesc.sampleTypeDummies &&
            bg._aliasDesc.sampleTypeDummies.length > 0
          ) {
            anyDummies = true;
            break;
          }
        }
        const desc =
          (rawDescs && rawDescs[g]) ||
          (descMap && activeIds && activeIds[g] > 0 ? descMap.get(activeIds[g]) || null : null);
        if (desc && desc.sampleTypeDummies && desc.sampleTypeDummies.length > 0) {
          anyDummies = true;
          break;
        }
      }
      if (!anyDummies) return;

      const stageInfo = this._scratchSampleTypeStageInfo;
      const shaderModules = processor.shaderModules || null;
      const diagTracker = processor._diagnosticsTracker || null;
      if (isCompute) {
        let csHash = null;
        let csShift = 0;
        const cMeta = rsExt.computePipelineMeta ? rsExt.computePipelineMeta.get(pipelineId) || null : null;
        if (cMeta) {
          if (cMeta.csHash) csHash = cMeta.csHash;
          if (typeof cMeta.csGroup0Shift === 'number' && cMeta.csGroup0Shift > 0) {
            csShift = cMeta.csGroup0Shift;
          } else if (typeof cMeta.group0Shift === 'number' && cMeta.group0Shift > 0) {
            csShift = cMeta.group0Shift;
          }
          if ((!csHash || csShift === 0) && cMeta.csId && shaderModules) {
            const csMod = shaderModules.get(cMeta.csId) || null;
            if (csMod) {
              if (!csHash) csHash = csMod.resolvedHash || csMod.requestedHash || csMod.hashHex || null;
              if (csShift === 0) {
                const s = csMod.group0Shift || csMod.group0_binding_shift || 0;
                if (typeof s === 'number' && s > 0) csShift = s;
              }
            }
          }
        }
        if (!csHash && diagTracker && diagTracker._computePipelines) {
          const diagRec = diagTracker._computePipelines.get(pipelineId) || null;
          if (diagRec && diagRec.csHash) csHash = diagRec.csHash;
        }
        if (!csHash) return;
        stageInfo.isCompute = true;
        stageInfo.csHash = csHash;
        stageInfo.csGroup0Shift = csShift;
        stageInfo.vsHash = null;
        stageInfo.fsHash = null;
        stageInfo.vsGroup0Shift = 0;
        stageInfo.fsGroup0Shift = 0;
      } else {
        let vsHash = null;
        let fsHash = null;
        let vsShift = 0;
        let fsShift = 0;
        const pMeta = processor._pipelineMeta ? processor._pipelineMeta.get(pipelineId) || null : null;
        if (pMeta) {
          if (pMeta.vsHash) vsHash = pMeta.vsHash;
          if (pMeta.fsHash) fsHash = pMeta.fsHash;
          if (typeof pMeta.vsGroup0Shift === 'number' && pMeta.vsGroup0Shift > 0) vsShift = pMeta.vsGroup0Shift;
          if (typeof pMeta.fsGroup0Shift === 'number' && pMeta.fsGroup0Shift > 0) fsShift = pMeta.fsGroup0Shift;
          if (shaderModules) {
            if ((!vsHash || vsShift === 0) && pMeta.vsShaderId) {
              const vsMod = shaderModules.get(pMeta.vsShaderId) || null;
              if (vsMod) {
                if (!vsHash) vsHash = vsMod.resolvedHash || vsMod.requestedHash || vsMod.hashHex || null;
                if (vsShift === 0) {
                  const s = vsMod.group0Shift || vsMod.group0_binding_shift || 0;
                  if (typeof s === 'number' && s > 0) vsShift = s;
                }
              }
            }
            if ((!fsHash || fsShift === 0) && pMeta.fsShaderId) {
              const fsMod = shaderModules.get(pMeta.fsShaderId) || null;
              if (fsMod) {
                if (!fsHash) fsHash = fsMod.resolvedHash || fsMod.requestedHash || fsMod.hashHex || null;
                if (fsShift === 0) {
                  const s = fsMod.group0Shift || fsMod.group0_binding_shift || 0;
                  if (typeof s === 'number' && s > 0) fsShift = s;
                }
              }
            }
          }
        }
        if ((!vsHash || !fsHash) && diagTracker && diagTracker._renderPipelines) {
          const diagRec = diagTracker._renderPipelines.get(pipelineId) || null;
          if (diagRec) {
            if (!vsHash && diagRec.vsHash) vsHash = diagRec.vsHash;
            if (!fsHash && diagRec.fsHash) fsHash = diagRec.fsHash;
          }
        }
        if (!vsHash && !fsHash) return;
        stageInfo.isCompute = false;
        stageInfo.csHash = null;
        stageInfo.csGroup0Shift = 0;
        stageInfo.vsHash = vsHash;
        stageInfo.fsHash = fsHash;
        stageInfo.vsGroup0Shift = vsShift;
        stageInfo.fsGroup0Shift = fsShift;
      }

      for (let g = 0; g < 4; g += 1) {
        const bg = (passBgs && passBgs[g]) || (bgs && bgs[g]) || null;
        if (!bg && (autoMask & (1 << g)) !== 0) continue;
        let dummies = null;
        if (bg && bg._remappedForPipeline) {
          dummies = bg._sampleTypeDummies || null;
        } else if (bg && bg._sampleTypeDummies && bg._sampleTypeDummies.length > 0) {
          dummies = bg._sampleTypeDummies;
        } else if (
          bg &&
          bg._aliasDesc &&
          bg._aliasDesc.sampleTypeDummies &&
          bg._aliasDesc.sampleTypeDummies.length > 0
        ) {
          dummies = bg._aliasDesc.sampleTypeDummies;
        } else {
          const desc =
            (rawDescs && rawDescs[g]) ||
            (descMap && activeIds && activeIds[g] > 0 ? descMap.get(activeIds[g]) || null : null);
          dummies = desc ? desc.sampleTypeDummies || null : null;
        }
        if (dummies && dummies.length > 0) {
          hints.noteFromBindGroup(dummies, g, stageInfo);
        }
      }
    }

    ensurePresentFrameDrawSummary(processor) {
      const ps = processor._presentState;
      if (ps.cachedFrameSummary !== null) {
        return ps.cachedFrameSummary;
      }
      let rawSummary = null;
      if (processor.drawExecutor && typeof processor.drawExecutor.getFrameDrawSummary === 'function') {
        try {
          rawSummary = processor.drawExecutor.getFrameDrawSummary(processor._frameDrawSummaryOpts);
        } catch (_) {
          rawSummary = processor.drawExecutor.getFrameDrawSummary();
        }
      }
      const summary = processor._frameSummaryScratch;
      if (rawSummary && typeof rawSummary === 'object') {
        summary.hasNonClearDraw =
          Boolean(rawSummary.hasNonClearDraw === true) ||
          processor._frameNonClearDrawsThisFrame > 0;
        summary.realPackDrawsThisFrame =
          toNonNegativeInt(rawSummary.realPackDrawsThisFrame, 0) +
          processor._frameRealPackDrawsThisFrame;
        summary.fallbackDrawsThisFrame =
          toNonNegativeInt(rawSummary.fallbackDrawsThisFrame, 0) +
          processor._frameFallbackDrawsThisFrame;
        summary.drawsThisFrame =
          toNonNegativeInt(rawSummary.drawsThisFrame, 0) + processor._frameDrawsThisFrame;
      } else {
        summary.hasNonClearDraw = processor._frameNonClearDrawsThisFrame > 0;
        summary.realPackDrawsThisFrame = processor._frameRealPackDrawsThisFrame;
        summary.fallbackDrawsThisFrame = processor._frameFallbackDrawsThisFrame;
        summary.drawsThisFrame = processor._frameDrawsThisFrame;
      }
      ps.cachedFrameSummary = summary;
      return summary;
    }

    /**
     * @param {{ readbackOnly?: boolean }} [opts] G66: `readbackOnly` submits the recorded work up to
     *   the last read-back without presenting (no frame accounting, no frame reset), so the staging
     *   maps can start while the title waits on the fence that guards the read-back.
     */
    flushPresent(processor, opts) {
      const readbackOnly = Boolean(opts && opts.readbackOnly === true);
      let pendingEncoder = processor._pendingEncoder;
      const hadPendingUploads = processor._hasPendingUploadCommands === true;
      const hadPendingDetile = processor._hasPendingGpuDetile === true;
      const pendingUploadOps = processor._pendingUploadOpCount || 0;
      processor._pendingEncoder = null;
      processor._hasPendingUploadCommands = false;
      processor._hasPendingGpuDetile = false;
      processor._pendingUploadOpCount = 0;
      if (pendingEncoder) {
        if (
          processor._stagingHelper &&
          typeof processor._stagingHelper.clearPendingEncoderTextureWrites === 'function'
        ) {
          processor._stagingHelper.clearPendingEncoderTextureWrites(pendingEncoder);
        }
        if (
          processor._resourceOps &&
          typeof processor._resourceOps.clearPendingEncoderTextureWrites === 'function'
        ) {
          processor._resourceOps.clearPendingEncoderTextureWrites(processor, pendingEncoder);
        }
        const tpExt =
          typeof processor._getTexturePacketsExtension === 'function'
            ? processor._getTexturePacketsExtension()
            : null;
        if (tpExt && tpExt._pendingStagedTextures && typeof tpExt._pendingStagedTextures.clear === 'function') {
          tpExt._pendingStagedTextures.clear();
        }
        pendingEncoder = this._maybeFlushHeavyPendingEncoderBeforePasses(
          processor,
          pendingEncoder,
          hadPendingUploads,
          hadPendingDetile,
          pendingUploadOps
        );
      }

      const profilePresent = processor._stallProfileActive === true && processor._stallProfileDetailed === true;
      const pStartMs = profilePresent ? processor._getNowMs() : 0;
      const needsSwapchainTarget = !readbackOnly || readbackFlushNeedsSwapchain(processor, processor._passCommands);
      let encoder;
      let activeSwapchain = null;
      let useSwapchainBlitFallback = false;
      let swapchainTexture = null;
      let swapchainView = null;
      let canvasTexture = null;
      let canvasView = null;
      try {
        encoder = pendingEncoder || processor.device.createCommandEncoder();
        if (needsSwapchainTarget) {
          const getTexStartMs = profilePresent ? processor._getNowMs() : 0;
          const presentTarget = processor._presentSurface.acquirePresentTarget(
            processor.ctx,
            processor,
            processor._presentTargetScratch
          );
          if (profilePresent) {
            processor._stallPresentBreakdown.getTexMs += processor._getNowMs() - getTexStartMs;
          }
          activeSwapchain = presentTarget.activeSwapchain;
          useSwapchainBlitFallback = presentTarget.useSwapchainBlitFallback;
          canvasTexture = presentTarget.canvasTexture;
          canvasView = presentTarget.canvasView;
          swapchainTexture = presentTarget.swapchainTexture;
          swapchainView = presentTarget.swapchainView;
        }
      } catch (err) {
        processor._notePresentSubmitFailure(err);
        if (readbackOnly) {
          processor._startRecordedReadbacks(false);
          return;
        }
        processor._drainDeferredGpuDestroys(null, DRAIN_DEFERRED_OPTS_IMMEDIATE);
        processor._endSubsystemsForFrame(null);
        processor._resetFrameState();
        return;
      }

      const ps = processor._presentState;
      ps.encoder = encoder;
      ps.activeSwapchain = activeSwapchain;
      ps.swapchainTexture = swapchainTexture;
      ps.swapchainView = swapchainView;
      ps.activePass = null;
      ps.activePassKind = null;
      // After an early read-back flush the canvas already holds this frame's work: keep it.
      ps.renderPassOpened = readbackOnly || processor._earlyFlushedThisFrame === true;
      ps.renderPassIdx = 0;
      ps.computePassIdx = 0;
      ps.chunkPassCount = 0;
      ps.chunkDispatchCount = 0;
      ps.chunkDrawCount = 0;
      ps.activeComputePassDispatches = 0;
      ps.allowMidFrameSubmitSplit = true;
      ps.timerSupported = Boolean(processor.passTimer && processor.passTimer.supported);
      ps.activePipelineId = null;
      ps.activePipeline = null;
      ps.activeComputePipelineId = null;
      ps.specializedActiveKey = null;
      ps.cachedFrameSummary = null;
      clearFrameGroupBindings(ps);
      processor._clearPresentPassBindings();

      const passControl = processor._passControl;
      passControl.encoder = encoder;
      passControl.swapchainTexture = swapchainTexture;
      passControl.swapchainView = swapchainView;
      passControl.canvasWidth = processor._viewportWidth > 0 ? processor._viewportWidth : undefined;
      passControl.canvasHeight = processor._viewportHeight > 0 ? processor._viewportHeight : undefined;
      passControl.swapchainWidth =
        activeSwapchain && activeSwapchain.width > 0 ? activeSwapchain.width : undefined;
      passControl.swapchainHeight =
        activeSwapchain && activeSwapchain.height > 0 ? activeSwapchain.height : undefined;

      let submitted = false;
      let timerResolved = false;
      let presentSceneTransition = false;
      let presentResolutionChanged = false;
      let presentIsIdleFrame = false;
      try {
      const cmdsStartMs = profilePresent ? processor._getNowMs() : 0;
      const rsExt = processor._getRenderStateExtension();
      const hasRsPipelineLayoutHook = Boolean(
        rsExt && typeof rsExt._onPassPipelineLayoutChange === 'function'
      );
      const cmds = processor._passCommands;
      for (let i = 0, cmdLen = cmds.length; i < cmdLen; i += 1) {
        const cmd = cmds[i];
        switch (cmd.type) {
          case 'setPipeline': {
            const pass = processor._ensurePresentRenderPass(cmd.pipelineId);
            ps.activePipelineId = cmd.pipelineId;
            ps.activePipelineMeta = processor._pipelineMeta.get(cmd.pipelineId) || null;
            ps.specializedActiveKey = null;
            ps.autoLayoutBoundGroupsMask = 0;
            ps.activePipelinePassPending = false;
            ps.activePipelinePassIncompatible = false;
            ps.activePipelinePassFormatsChecked = null;
            if (hasRsPipelineLayoutHook) {
              const isAutoRender = Boolean(
                rsExt.renderPipelineAutoLayoutMeta &&
                  rsExt.renderPipelineAutoLayoutMeta.has(cmd.pipelineId)
              );
              const rLayoutId =
                !isAutoRender && ps.activePipelineMeta && ps.activePipelineMeta.layoutId
                  ? ps.activePipelineMeta.layoutId
                  : 0;
              rsExt._onPassPipelineLayoutChange(
                pass,
                rLayoutId > 0 ? rLayoutId : -(cmd.pipelineId || 1),
                'render'
              );
            }
            const basePipeline = processor.pipelines.get(cmd.pipelineId) || cmd.pipeline || null;
            if (basePipeline) {
              const compatRes = this._resolvePassCompatibleRenderPipeline(
                processor,
                cmd.pipelineId,
                basePipeline,
                rsExt
              );
              ps.activePipelinePassFormatsChecked = ps.activePassFormats;
              if (compatRes.status === 'pending') {
                ps.activePipeline = null;
                ps.activePipelinePassPending = true;
              } else if (compatRes.status === 'incompatible' || !compatRes.pipeline) {
                ps.activePipeline = null;
                ps.activePipelinePassIncompatible = true;
              } else {
                try {
                  processor._passSetPipeline(pass, compatRes.pipeline);
                  ps.activePipeline = compatRes.pipeline;
                } catch (err) {
                  ps.activePipeline = null;
                  processor._recordOpValidationError('SetPipeline', err);
                }
              }
            } else {
              ps.activePipeline = null;
              if (!processor.isAsyncPipelinePending(cmd.pipelineId)) {
                processor._recordOpValidationError(
                  'SetPipeline',
                  `render pipeline ${cmd.pipelineId} not found`
                );
              }
            }
            break;
          }
          case 'setVertexBuffer': {
            const pass = processor._ensurePresentRenderPass();
            const buffer = processor.buffers.get(cmd.bufferId);
            if (buffer) {
              processor._bindPresentVertexBuffer(cmd.slot, cmd.bufferId, buffer, cmd.offset);
              try {
                processor._passSetVertexBuffer(pass, cmd.slot, buffer, cmd.offset, cmd.size);
              } catch (err) {
                processor._recordOpValidationError('SetVertexBuffer', err);
              }
            }
            break;
          }
          case 'setIndexBuffer': {
            const pass = processor._ensurePresentRenderPass();
            const buffer = processor.buffers.get(cmd.bufferId);
            if (buffer) {
              try {
                processor._passSetIndexBuffer(pass, buffer, cmd.indexFormat, cmd.offset, cmd.size);
              } catch (err) {
                processor._recordOpValidationError('SetIndexBuffer', err);
              }
            }
            break;
          }
          case 'setBindGroup': {
            const bgCheck = validateBindGroupSlotAndOffsets(
              cmd.groupIndex,
              cmd.dynamicOffsets,
              processor.device,
              this._scratchBindGroupCheck
            );
            if (!bgCheck.valid) {
              this._bindGroupValidationSkips += 1;
              processor._recordOpValidationError(
                'SetBindGroup',
                bgCheck.reason === 'group-index-exceeds-limit'
                  ? `@group(${cmd.groupIndex}) exceeds device limit maxBindGroups=${bgCheck.maxBindGroups}`
                  : bgCheck.reason === 'invalid-dynamic-offset'
                    ? `invalid dynamic offset at index ${bgCheck.badOffsetIndex} for @group(${cmd.groupIndex})`
                    : `invalid group index ${cmd.groupIndex}`
              );
              break;
            }
            const bindGroup = processor.bindGroups.get(cmd.bindGroupId) || cmd.bindGroup || null;
            const bgMeta = processor._bindGroupMeta.get(cmd.bindGroupId) || null;
            const isOverLimitBg = Boolean(
              (bgMeta && bgMeta.overLimits === true) || (bindGroup && bindGroup.overLimits === true)
            );
            if (isOverLimitBg && !bindGroup) {
              processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta);
              break;
            }
            if (bindGroup || bgMeta) {
              processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bindGroup || null, bgMeta);
            } else {
              processor._recordOpValidationError(
                'SetBindGroup',
                `bind group ${cmd.bindGroupId} not found for @group(${cmd.groupIndex})`
              );
            }
            if (bindGroup && !isOverLimitBg) {
              const pass =
                ps.activePass ||
                (processor._bindGroupKinds.get(cmd.bindGroupId) === 'compute'
                  ? processor._ensurePresentComputePass()
                  : processor._ensurePresentRenderPass());
              const extBgDesc =
                rsExt && rsExt.bindGroupDescriptors
                  ? rsExt.bindGroupDescriptors.get(cmd.bindGroupId) || null
                  : null;
              try {
                const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                  processor,
                  pass,
                  ps.activePassKind === 'compute',
                  cmd.groupIndex,
                  cmd.bindGroupId,
                  bindGroup,
                  extBgDesc,
                  cmd.dynamicOffsets,
                  false,
                  rsExt,
                  null,
                  passControl
                );
                if (bgRes.overLimits) {
                  processor._bindPresentBindGroup(
                    cmd.groupIndex,
                    cmd.bindGroupId,
                    null,
                    bgMeta || OVER_LIMIT_BG_META
                  );
                } else if (bgRes.remappedBg && bgRes.remappedBg !== bindGroup) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bgRes.remappedBg, bgMeta);
                }
              } catch (err) {
                processor._recordOpValidationError('SetBindGroup', err);
              }
            }
            break;
          }
          case 'setViewport': {
            const pass = processor._ensurePresentRenderPass();
            try {
              processor._passSetViewport(
                pass,
                cmd.x,
                cmd.y,
                cmd.width,
                cmd.height,
                cmd.minDepth,
                cmd.maxDepth
              );
            } catch (err) {
              processor._recordOpValidationError('SetViewport', err);
            }
            break;
          }
          case 'setScissorRect': {
            const pass = processor._ensurePresentRenderPass();
            try {
              processor._passSetScissorRect(pass, cmd.x, cmd.y, cmd.width, cmd.height);
            } catch (err) {
              processor._recordOpValidationError('SetScissorRect', err);
            }
            break;
          }
          case 'setBlendConstant': {
            const pass = processor._ensurePresentRenderPass();
            try {
              processor._passSetBlendConstant(pass, cmd.r, cmd.g, cmd.b, cmd.a);
            } catch (err) {
              processor._recordOpValidationError('SetBlendConstant', err);
            }
            break;
          }
          case 'setStencilReference': {
            const pass = processor._ensurePresentRenderPass();
            try {
              processor._passSetStencilReference(pass, cmd.reference);
            } catch (err) {
              processor._recordOpValidationError('SetStencilReference', err);
            }
            break;
          }
          case 'draw': {
            processor._executePresentRenderDraw('Draw', cmd, false);
            break;
          }
          case 'drawIndexed': {
            processor._executePresentRenderDraw('DrawIndexed', cmd, true);
            break;
          }
          case 'setComputePipeline': {
            const pass = processor._ensurePresentComputePass(cmd.pipelineId);
            ps.activeComputePipelineId = cmd.pipelineId;
            ps.activeComputePipeline = null;
            ps.autoLayoutBoundGroupsMask = 0;
            this._computePassHasPipeline = false;
            ps.computePassHasPipeline = false;
            if (hasRsPipelineLayoutHook) {
              const cMeta = rsExt.computePipelineMeta
                ? rsExt.computePipelineMeta.get(cmd.pipelineId) || null
                : null;
              const cLayoutId =
                cMeta && !cMeta.autoLayoutRemap && cMeta.layoutId ? cMeta.layoutId : 0;
              rsExt._onPassPipelineLayoutChange(
                pass,
                cLayoutId > 0 ? cLayoutId : -(cmd.pipelineId || 1),
                'compute'
              );
            }
            const pipeline = processor.computePipelines.get(cmd.pipelineId);
            if (pipeline && pipeline.destroyed !== true && pass) {
              try {
                processor._passSetPipeline(pass, pipeline);
                ps.activeComputePipeline = pipeline;
                this._computePassHasPipeline = true;
                ps.computePassHasPipeline = true;
              } catch (err) {
                if (processor._activePassState) processor._activePassState.pipeline = null;
                ps.activeComputePipeline = null;
                this._computePassHasPipeline = false;
                ps.computePassHasPipeline = false;
                processor._recordOpValidationError('SetComputePipeline', err);
              }
            } else {
              if (processor._activePassState) processor._activePassState.pipeline = null;
              if (!processor.isAsyncPipelinePending(cmd.pipelineId)) {
                processor._recordOpValidationError(
                  'SetComputePipeline',
                  `compute pipeline ${cmd.pipelineId} not found`
                );
              }
            }
            break;
          }
          case 'dispatchCompute': {
            const activeComputeId = ps.activeComputePipelineId;
            if (activeComputeId !== null && !processor.computePipelines.get(activeComputeId)) {
              if (processor.isAsyncPipelinePending(activeComputeId)) {
                this._promotePendingAsyncPipeline(processor, activeComputeId, 'compute');
                processor._pendingAsyncPipelineSkips += 1;
                break;
              }
              processor._recordOpValidationError(
                'DispatchCompute',
                `skipped dispatch: compute pipeline ${activeComputeId} is unavailable`
              );
              break;
            }
            if (!this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            const computeG0 =
              ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
            if (
              (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
              (computeG0 && computeG0.overLimits === true && !computeG0.bindGroup)
            ) {
              this._overLimitDispatchSkips += 1;
              break;
            }
            let pass = processor._ensurePresentComputePass();
            if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            if (!this._ensureAutoLayoutGroupsBound(processor, pass, true, rsExt)) {
              if (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) {
                this._overLimitDispatchSkips += 1;
              } else {
                this._bglMismatchDispatchSkips += 1;
                processor._unboundBindGroupCount += 1;
              }
              break;
            }
            if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, true, rsExt)) {
              this._bglMismatchDispatchSkips += 1;
              break;
            }
            const aliasedComputePass = this._resolveAliasesBeforeComputeDispatch(processor);
            if (aliasedComputePass) pass = aliasedComputePass;
            if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            if (
              !this._verifyComputePassBindGroupsBeforeDispatch(
                processor,
                pass,
                activeComputeId,
                'DispatchCompute',
                rsExt
              )
            ) {
              break;
            }
            try {
              pass.dispatchWorkgroups(cmd.workgroupX, cmd.workgroupY, cmd.workgroupZ);
              processor._computeDispatchCount += 1;
              if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDispatch(processor, activeComputeId, cmd);
              this._noteSampleTypeHintsForActivePass(processor, true, activeComputeId, rsExt);
              this._noteComputeDispatchAndMaybeSplitPass(processor, rsExt);
            } catch (err) {
              processor._recordOpValidationError('DispatchCompute', err);
            }
            break;
          }
          case 'drawIndirect':
          case 'drawIndexedIndirect': {
            const indexed = cmd.type === 'drawIndexedIndirect';
            const opName = indexed ? 'DrawIndexedIndirect' : 'DrawIndirect';
            const buffer = this._validateIndirectForPass(
              processor,
              cmd.type,
              opName,
              cmd.bufferId,
              cmd.offset,
              true
            );
            if (!buffer) {
              break;
            }
            processor._executePresentRenderDraw(opName, cmd, indexed, buffer);
            break;
          }
          case 'dispatchIndirect': {
            const activeComputeId = ps.activeComputePipelineId;
            if (activeComputeId !== null && !processor.computePipelines.get(activeComputeId)) {
              if (processor.isAsyncPipelinePending(activeComputeId)) {
                this._promotePendingAsyncPipeline(processor, activeComputeId, 'compute');
                processor._pendingAsyncPipelineSkips += 1;
                break;
              }
              processor._recordOpValidationError(
                'DispatchIndirect',
                `skipped dispatch: compute pipeline ${activeComputeId} is unavailable`
              );
              break;
            }
            if (!this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            const computeIndG0 =
              ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
            if (
              (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
              (computeIndG0 && computeIndG0.overLimits === true && !computeIndG0.bindGroup)
            ) {
              this._overLimitDispatchSkips += 1;
              break;
            }
            const buffer = this._validateIndirectForPass(
              processor,
              'dispatchIndirect',
              'DispatchIndirect',
              cmd.bufferId,
              cmd.offset,
              false
            );
            if (!buffer) {
              break;
            }
            let pass = processor._ensurePresentComputePass();
            if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            if (!this._ensureAutoLayoutGroupsBound(processor, pass, true, rsExt)) {
              if (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) {
                this._overLimitDispatchSkips += 1;
              } else {
                this._bglMismatchDispatchSkips += 1;
                processor._unboundBindGroupCount += 1;
              }
              break;
            }
            if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, true, rsExt)) {
              this._bglMismatchDispatchSkips += 1;
              break;
            }
            const aliasedIndPass = this._resolveAliasesBeforeComputeDispatch(processor);
            if (aliasedIndPass) pass = aliasedIndPass;
            if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
              this._noPipelineDispatchSkips += 1;
              break;
            }
            if (
              !this._verifyComputePassBindGroupsBeforeDispatch(
                processor,
                pass,
                activeComputeId,
                'DispatchIndirect',
                rsExt
              )
            ) {
              break;
            }
            let dispatchBuf = buffer;
            let dispatchOff = cmd.offset;
            const indirectAliasRes = this._resolveIndirectBufferAliasForComputeDispatch(
              processor,
              buffer,
              cmd.offset,
              rsExt
            );
            if (indirectAliasRes) {
              if (indirectAliasRes.pass) pass = indirectAliasRes.pass;
              dispatchBuf = indirectAliasRes.buffer;
              dispatchOff = indirectAliasRes.offset;
            }
            if (processor._gpuBreadcrumbs) {
              const capturePass = this._captureIndirectArgsForBreadcrumbs(processor, dispatchBuf, dispatchOff, rsExt);
              if (capturePass) pass = capturePass;
            }
            try {
              pass.dispatchWorkgroupsIndirect(dispatchBuf, dispatchOff);
              processor._computeDispatchCount += 1;
              if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDispatch(processor, activeComputeId, cmd);
              this._noteSampleTypeHintsForActivePass(processor, true, activeComputeId, rsExt);
              this._noteComputeDispatchAndMaybeSplitPass(processor, rsExt);
            } catch (err) {
              processor._recordOpValidationError('DispatchIndirect', err);
            }
            break;
          }
          default:
            if (typeof cmd.run === 'function') {
              const meta = cmd._wgpuMeta || null;
              try {
                if (meta && meta.kind === 'setBindGroup2') {
                  const bg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
                  const bgMeta = processor._bindGroupMeta.get(meta.bindGroupId) || null;
                  const extBgDesc =
                    cmd.bindGroupDesc ||
                    (rsExt && rsExt.bindGroupDescriptors
                      ? rsExt.bindGroupDescriptors.get(meta.bindGroupId) || null
                      : null);
                  const isAlreadyRemapped = Boolean(!cmd._rsSetBindGroup && meta.groupIndex === 0);
                  let ranDirectly = false;
                  const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                    processor,
                    ps.activePass,
                    ps.activePassKind === 'compute',
                    meta.groupIndex,
                    meta.bindGroupId,
                    bg,
                    extBgDesc,
                    cmd.offsets || null,
                    isAlreadyRemapped,
                    rsExt,
                    (ctl) => {
                      ranDirectly = true;
                      cmd.run(ctl);
                    },
                    passControl,
                    cmd
                  );
                  if (ps.activePass) {
                    if (ranDirectly && !cmd.bindGroup) {
                      processor._invalidateActivePassBindGroup(meta.groupIndex);
                    }
                    if (!bgRes.isNoop) {
                      const effectiveBg = bgRes.unbound ? null : bgRes.remappedBg || bg;
                      const isOverLimitBg = Boolean(
                        bgRes.overLimits ||
                          (!effectiveBg &&
                            !bgRes.unbound &&
                            ((bgMeta && bgMeta.overLimits === true) ||
                              (extBgDesc && extBgDesc.overLimits === true)))
                      );
                      processor._bindPresentBindGroup(
                        meta.groupIndex,
                        meta.bindGroupId,
                        isOverLimitBg || bgRes.unbound ? null : effectiveBg || SENTINEL_BOUND_BIND_GROUP,
                        isOverLimitBg ? bgMeta || OVER_LIMIT_BG_META : bgMeta
                      );
                    }
                  }
                } else {
                  cmd.run(passControl);
                  if (meta && meta.kind === 'beginRenderPass' && ps.activePassKind === 'render') {
                    this._updatePassFormatsFromDecodedBeginRenderPass(processor, cmd._decoded);
                  }
                }
              } catch (err) {
                processor._recordOpValidationError(
                  meta && meta.kind ? meta.kind : 'RenderStatePassCommand',
                  err
                );
              }
            }
            break;
        }
      }

      ps.allowMidFrameSubmitSplit = false;
      processor._endPresentActivePass();
      if (ps.encoder) {
        encoder = ps.encoder;
      }
      if (!ps.renderPassOpened && !readbackOnly) {
        try {
          processor._ensurePresentRenderPass();
        } catch (err) {
          processor._recordOpValidationError('BeginRenderPass', this._sanitizeGpuErrorDetail(err));
        }
        processor._endPresentActivePass();
      }
      if (profilePresent) {
        processor._stallPresentBreakdown.cmdsMs += processor._getNowMs() - cmdsStartMs;
      }

      // W112 / W121: Blit the offscreen intermediate render-target texture onto the canvas
      // right before finishing and submitting when blit fallback is active (zero overhead
      // when usesBlitFallback === false).
      const blitStartMs = profilePresent ? processor._getNowMs() : 0;
      if (!readbackOnly && useSwapchainBlitFallback) {
        processor._presentSurface.encodeBlitIfNeeded(encoder, canvasView, activeSwapchain, (err) => {
          processor._recordOpValidationError('SwapchainBlit', this._sanitizeGpuErrorDetail(err));
        });
      }
      if (profilePresent) {
        processor._stallPresentBreakdown.blitMs += processor._getNowMs() - blitStartMs;
      }

      // W338 / W348: While waiting for first-visible-frame on a real WebGPU device with COPY_SRC
      // swapchain readback support, encode 8 small horizontal strip copies before encoder.finish()
      // (throttled to >= 250 ms and strictly non-overlapping; zero work once first-visible-frame fires).
      // Once swapchain probe capability is established on this device (`_swapchainProbeSupported === true`),
      // keep `swapchainProbeActive = true` for EVERY frame (including clear-only frames, throttled frames,
      // frames while a readback is in flight, and transient resize frames) so nothing can fall through to
      // the unverified fallback path until real non-black pixels are read back.
      const swapchainAlreadyVisible = Boolean(
        activeSwapchain &&
          (activeSwapchain.hasVisibleContent === true ||
            activeSwapchain.hasFirstVisibleFrame === true)
      );
      if (swapchainAlreadyVisible && processor._swapchainProbeBuffer) {
        processor._destroySwapchainProbeBuffer();
      }
      let swapchainProbeActive = Boolean(
        !processor._firstVisibleFrameNotified &&
          !swapchainAlreadyVisible &&
          processor._requireNonBlackFrameExplicit !== false &&
          processor._swapchainProbeSupported === true
      );
      let pendingSwapchainProbe = null;
      if (
        !readbackOnly &&
        !processor._firstVisibleFrameNotified &&
        !swapchainAlreadyVisible &&
        processor._requireNonBlackFrameExplicit !== false &&
        processor._swapchainProbeSupported !== false &&
        encoder &&
        typeof encoder.copyTextureToBuffer === 'function'
      ) {
        const preSummary = processor._ensurePresentFrameDrawSummary();
        const hasDrawCandidate =
          processor._realPackDrawCount > 0 ||
          preSummary.realPackDrawsThisFrame > 0 ||
          preSummary.hasNonClearDraw;
        if (swapchainProbeActive || hasDrawCandidate) {
          if (
            activeSwapchain &&
            typeof activeSwapchain.ensureCopySrcUsage === 'function' &&
            activeSwapchain.hasCopySrcUsage === false &&
            processor._swapchainProbeSupported !== false
          ) {
            try {
              activeSwapchain.ensureCopySrcUsage();
            } catch (_) {
              // Ignore best-effort COPY_SRC restore errors.
            }
          }
          const probeCap = processor._resolveSwapchainProbeCapability(encoder, canvasTexture);
          if (probeCap !== null) {
            swapchainProbeActive = true;
            if (processor._pendingFrameLuminance === null && !processor._swapchainProbeInFlight) {
              const probeNowMs = processor._getNowMs();
              const intervalElapsed =
                !Number.isFinite(processor._swapchainProbeLastStartMs) ||
                probeNowMs - processor._swapchainProbeLastStartMs >= processor._swapchainProbeIntervalMs;
              if (intervalElapsed) {
                pendingSwapchainProbe = processor._encodeSwapchainProbeCopies(
                  encoder,
                  canvasTexture,
                  probeCap,
                  probeNowMs,
                  preSummary
                );
                if (processor._swapchainProbeSupported === false) {
                  swapchainProbeActive = false;
                }
              }
            }
          }
        }
      }

      if (!readbackOnly && ps.timerSupported && typeof processor.passTimer.resolveFrame === 'function') {
        timerResolved = Boolean(processor.passTimer.resolveFrame(encoder));
      }

      // Flush batched per-draw dynamic uniform constants once before queue submission.
      if (
        processor.uniformRing &&
        !processor.uniformRing._destroyed &&
        typeof processor.uniformRing.flush === 'function'
      ) {
        processor.uniformRing.flush();
      }

      // Unmap any mapped staging chunks before queue submission.
      if (
        processor.stagingPool &&
        !processor.stagingPool._destroyed &&
        typeof processor.stagingPool.prepareSubmit === 'function'
      ) {
        processor.stagingPool.prepareSubmit();
      }

      // W99: guard encoder.finish() and queue.submit() separately so a torn-down WebGPU instance
      // (`OperationError`) is recorded as a sanitized Present event without crashing the worker.
      let commandBuffer = null;
      const finishStartMs = profilePresent ? processor._getNowMs() : 0;
      try {
        commandBuffer = encoder.finish();
      } catch (err) {
        processor._notePresentSubmitFailure(err);
      }
      if (profilePresent) {
        processor._stallPresentBreakdown.finishMs += processor._getNowMs() - finishStartMs;
      }
      if (commandBuffer !== null) {
        const submitStartMs = processor._gpuStallWarnMs > 0 || profilePresent ? processor._getNowMs() : 0;
        try {
          if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.markPassSubmit('present');
          processor.device.queue.submit([commandBuffer]);
          submitted = true;
        } catch (err) {
          processor._notePresentSubmitFailure(err);
        }
        if (profilePresent) {
          processor._stallPresentBreakdown.submitMs += processor._getNowMs() - submitStartMs;
          processor._stallPresentBreakdown.count += 1;
          const totalPresentMs = processor._getNowMs() - pStartMs;
          const accountedMs =
            processor._stallPresentBreakdown.getTexMs +
            processor._stallPresentBreakdown.cmdsMs +
            processor._stallPresentBreakdown.blitMs +
            processor._stallPresentBreakdown.finishMs +
            processor._stallPresentBreakdown.submitMs;
          if (totalPresentMs > accountedMs) {
            processor._stallPresentBreakdown.otherMs += totalPresentMs - accountedMs;
          }
        }
        if (processor._gpuStallWarnMs > 0) {
          processor._maybeWarnGpuStall(
            'queue.submit',
            submitStartMs,
            null,
            processor._frameDrawsThisFrame,
            processor._computeDispatchCount
          );
        }
      }
      processor._startRecordedReadbacks(submitted);
      if (readbackOnly) {
        if (submitted && needsSwapchainTarget) processor._earlyFlushedThisFrame = true;
        return;
      }

      if (submitted) {
        const presentTs = processor._getNowMs();
        processor.frameCount += 1;
        processor._presentCount += 1;
        const curWidth =
          (swapchainTexture &&
            typeof swapchainTexture.width === 'number' &&
            swapchainTexture.width > 0 &&
            Math.floor(swapchainTexture.width)) ||
          (activeSwapchain &&
            typeof activeSwapchain.width === 'number' &&
            activeSwapchain.width > 0 &&
            Math.floor(activeSwapchain.width)) ||
          processor._viewportWidth ||
          0;
        const curHeight =
          (swapchainTexture &&
            typeof swapchainTexture.height === 'number' &&
            swapchainTexture.height > 0 &&
            Math.floor(swapchainTexture.height)) ||
          (activeSwapchain &&
            typeof activeSwapchain.height === 'number' &&
            activeSwapchain.height > 0 &&
            Math.floor(activeSwapchain.height)) ||
          processor._viewportHeight ||
          0;
        presentSceneTransition =
          processor._pendingSceneTransition ||
          (processor._lastPresentSource !== null && processor._lastPresentSource !== 'command-buffer');
        presentResolutionChanged =
          processor._lastPresentWidth > 0 &&
          curWidth > 0 &&
          (curWidth !== processor._lastPresentWidth || curHeight !== processor._lastPresentHeight);
        processor._pendingSceneTransition = false;
        processor._lastPresentSource = 'command-buffer';
        if (curWidth > 0 && curHeight > 0) {
          processor._lastPresentWidth = curWidth;
          processor._lastPresentHeight = curHeight;
        }

        if (processor.frameCount === 1) {
          processor._notifyFirstPresent({
            frameIndex: 0,
            framesPresented: 1,
            source: 'command-buffer',
            timestampMs: presentTs,
            gpuAdapter: processor._gpuAdapter,
          });
        }

        const summary = processor._ensurePresentFrameDrawSummary();
        presentIsIdleFrame = summary.drawsThisFrame === 0;

        // W348: While a non-black pixel gate is active (async swapchain luminance probe OR
        // explicit requireNonBlackFrame), NEVER mark activeSwapchain as having visible content
        // on an unverified / black frame. Doing so would leak hasVisibleContent=true and
        // visiblePresentsTotal>0 into swapchain stats & gpu-telemetry and let
        // swapchainReportedFirstVisible bypass the pixel probe.
        const pixelGateActive =
          !processor._firstVisibleFrameNotified &&
          (swapchainProbeActive || processor._requireNonBlackFrame);

        let syncGate = null;
        let syncVisibleConfirmed = false;
        if (pixelGateActive) {
          const shouldEvalSyncGate =
            processor._pendingFrameLuminance !== null ||
            processor._nonBlackPixelProbe !== null ||
            (processor._requireNonBlackFrame && summary.hasNonClearDraw);
          if (shouldEvalSyncGate) {
            syncGate = processor._evaluateCommandBufferNonBlackGate(
              null,
              activeSwapchain,
              curWidth,
              curHeight,
              summary
            );
            if (syncGate.evaluated) {
              processor._lastSampledMaxLuma = Math.max(
                0,
                Math.min(255, Math.floor(syncGate.maxLuma || 0))
              );
              syncVisibleConfirmed = syncGate.visible === true;
            }
          }
        }

        const swapchainFrameVisible = pixelGateActive
          ? syncVisibleConfirmed
          : summary.hasNonClearDraw;

        let swapchainReportedFirstVisible = false;
        let markResult = null;
        if (activeSwapchain && typeof activeSwapchain.markFrameContent === 'function') {
          const prevSwapVisible = Boolean(
            activeSwapchain.hasFirstVisibleFrame === true ||
              activeSwapchain.hasVisibleContent === true
          );
          const markPayload = processor._markFrameContentScratch;
          markPayload.hasNonClearDraw = swapchainFrameVisible;
          markPayload.nonClearDraw = swapchainFrameVisible;
          markPayload.hasVisibleContent = swapchainFrameVisible;
          markPayload.hasDraws = swapchainFrameVisible;
          markPayload.realPackDraws = swapchainFrameVisible ? summary.realPackDrawsThisFrame : 0;
          markPayload.fallbackDraws = swapchainFrameVisible ? summary.fallbackDrawsThisFrame : 0;
          markPayload.drawsThisFrame = summary.drawsThisFrame;
          markPayload.timestampMs = presentTs;
          try {
            markResult = activeSwapchain.markFrameContent(markPayload);
          } catch (_) {
            markResult = null;
          }
          if (typeof activeSwapchain.recordFramePresented === 'function') {
            try {
              activeSwapchain.recordFramePresented(presentTs);
            } catch (_) {
              // Swapchain telemetry must never break frame presentation.
            }
          }
          if (!pixelGateActive) {
            const nextSwapVisible = Boolean(
              activeSwapchain.hasFirstVisibleFrame === true ||
                activeSwapchain.hasVisibleContent === true
            );
            if (
              (!prevSwapVisible && nextSwapVisible) ||
              (markResult &&
                typeof markResult === 'object' &&
                (markResult.firstVisible === true ||
                  markResult.firstVisibleFrame === true ||
                  markResult.isFirstVisibleFrame === true ||
                  markResult.hasFirstVisibleFrame === true))
            ) {
              swapchainReportedFirstVisible = true;
            }
          }
        } else if (activeSwapchain && typeof activeSwapchain.recordFramePresented === 'function') {
          try {
            activeSwapchain.recordFramePresented(presentTs);
          } catch (_) {
            // Swapchain telemetry must never break frame presentation.
          }
        }

        if (pixelGateActive && !processor._firstVisibleFrameNotified) {
          if (syncVisibleConfirmed) {
            const firstPresentMs =
              processor._firstPresentMs !== null ? processor._firstPresentMs : presentTs;
            const blackLoadingMs = Math.max(0, presentTs - firstPresentMs);
            processor._firstVisibleFrameMs = presentTs;
            processor._blackLoadingMs = blackLoadingMs;
            processor._notifyFirstVisibleFrame({
              type: 'first-visible-frame',
              firstVisibleFrame: true,
              firstVisibleFrameMs: presentTs,
              firstPresentMs,
              blackLoadingMs,
              presentCount: processor._presentCount,
              realPackDrawsThisFrame: summary.realPackDrawsThisFrame,
              fallbackDrawsThisFrame: summary.fallbackDrawsThisFrame,
              drawsThisFrame: summary.drawsThisFrame,
              maxLuma: processor._lastSampledMaxLuma,
              suppressedBlackFrames: processor._suppressedBlackFrames,
              gpuAdapter: processor._gpuAdapter,
            });
          } else {
            if (syncGate && syncGate.evaluated && !syncGate.visible) {
              processor._suppressedBlackFrames += 1;
            } else if (
              !swapchainProbeActive &&
              processor._requireNonBlackFrame &&
              summary.hasNonClearDraw
            ) {
              processor._suppressedBlackFrames += 1;
            }
            if (
              swapchainProbeActive &&
              !processor._firstVisibleFrameNotified &&
              pendingSwapchainProbe !== null
            ) {
              processor._startSwapchainProbeReadback(pendingSwapchainProbe);
            }
          }
        } else if (
          (summary.hasNonClearDraw || swapchainReportedFirstVisible) &&
          !processor._firstVisibleFrameNotified
        ) {
          const firstVisibleFrameMs =
            activeSwapchain &&
            typeof activeSwapchain.firstVisibleFrameMs === 'number' &&
            Number.isFinite(activeSwapchain.firstVisibleFrameMs)
              ? activeSwapchain.firstVisibleFrameMs
              : activeSwapchain &&
                  typeof activeSwapchain.firstVisiblePresentMs === 'number' &&
                  Number.isFinite(activeSwapchain.firstVisiblePresentMs)
                ? activeSwapchain.firstVisiblePresentMs
                : presentTs;
          const firstPresentMs =
            processor._firstPresentMs !== null ? processor._firstPresentMs : firstVisibleFrameMs;
          const blackLoadingMs = Math.max(0, firstVisibleFrameMs - firstPresentMs);
          processor._firstVisibleFrameMs = firstVisibleFrameMs;
          processor._blackLoadingMs = blackLoadingMs;
          processor._notifyFirstVisibleFrame({
            type: 'first-visible-frame',
            firstVisibleFrame: true,
            firstVisibleFrameMs,
            firstPresentMs,
            blackLoadingMs,
            presentCount: processor._presentCount,
            realPackDrawsThisFrame: summary.realPackDrawsThisFrame,
            fallbackDrawsThisFrame: summary.fallbackDrawsThisFrame,
            drawsThisFrame: summary.drawsThisFrame,
            gpuAdapter: processor._gpuAdapter,
          });
        }

        if (
          processor.gpuRecorder &&
          typeof processor.gpuRecorder.isSpikeTriggerEnabled === 'function' &&
          processor.gpuRecorder.isSpikeTriggerEnabled() &&
          typeof processor.gpuRecorder.endFrame === 'function'
        ) {
          try {
            const frameDurationMs =
              typeof processor._frameStartMs === 'number' && Number.isFinite(processor._frameStartMs)
                ? Math.max(0, presentTs - processor._frameStartMs)
                : 0;
            processor.gpuRecorder.endFrame(frameDurationMs);
          } catch (_) {
            // Recorder spike auto-capture errors must never break presentation.
          }
        }
        processor._frameStartMs = null;
      }

      } finally {
        ps.allowMidFrameSubmitSplit = false;
        // Release per-frame GPU object references held by presentState / passControl even on error.
        if (ps.activePass || ps.activePassKind !== null) {
          processor._endPresentActivePass();
        } else {
          processor._clearPresentPassBindings();
        }
        ps.encoder = null;
        ps.activeSwapchain = null;
        ps.swapchainTexture = null;
        ps.swapchainView = null;
        ps.activePass = null;
        ps.activePassKind = null;
        ps.cachedFrameSummary = null;
        passControl.encoder = null;
        passControl.swapchainTexture = null;
        passControl.swapchainView = null;
      }

      const hasDeferredDestroys = processor._deferredGpuDestroys.length > 0;
      const needsWorkDoneFence =
        submitted &&
        (hasDeferredDestroys ||
          Boolean(
            processor.uniformRing &&
              !processor.uniformRing._destroyed &&
              typeof processor.uniformRing.endFrame === 'function'
          ) ||
          Boolean(
            processor.resourceRegistry &&
              !processor.resourceRegistry._destroyed &&
              typeof processor.resourceRegistry.endFrame === 'function'
          ));
      const workDoneFence = needsWorkDoneFence ? processor._getWorkDoneFence() : null;
      if (hasDeferredDestroys) {
        processor._drainDeferredGpuDestroys(
          workDoneFence,
          !submitted || workDoneFence === null
            ? DRAIN_DEFERRED_OPTS_IMMEDIATE
            : DRAIN_DEFERRED_OPTS_DEFERRED
        );
      }
      const frameHints = processor._frameHintsScratch;
      frameHints.sceneTransition = presentSceneTransition;
      frameHints.resolutionChanged = presentResolutionChanged;
      frameHints.isIdleFrame = presentIsIdleFrame;
      processor._endSubsystemsForFrame(workDoneFence, frameHints);

      if (submitted) {
        processor._advanceUniformRingForFrame(processor.frameCount);
      }

      if (
        submitted &&
        timerResolved &&
        processor.passTimer &&
        (typeof processor.passTimer.flushReadbacks === 'function' ||
          typeof processor.passTimer.collectCompletedReadback === 'function')
      ) {
        const readbackPromise =
          typeof processor.passTimer.flushReadbacks === 'function'
            ? Promise.resolve(processor.passTimer.flushReadbacks()).then(
                (results) => {
                  if (Array.isArray(results) && results.length > 0 && !processor._destroyed) {
                    const latest = results[results.length - 1];
                    if (latest) {
                      processor._lastPassTimings = latest;
                    }
                    return latest || null;
                  }
                  return null;
                },
                () => null
              )
            : Promise.resolve(processor.passTimer.collectCompletedReadback()).then(
                (timing) => {
                  if (timing && !processor._destroyed) {
                    processor._lastPassTimings = timing;
                  }
                  return timing;
                },
                () => null
              );
        if (processor._pendingTimerReadbacks.size >= 64) {
          const oldestPromise = processor._pendingTimerReadbacks.values().next().value;
          if (oldestPromise !== undefined) {
            processor._pendingTimerReadbacks.delete(oldestPromise);
          }
        }
        processor._pendingTimerReadbacks.add(readbackPromise);
        readbackPromise.finally(() => {
          processor._pendingTimerReadbacks.delete(readbackPromise);
        });
      }

      processor._resetFrameState();
      processor._pumpPrewarmBridge();
    }

    dispatchSingleRingPacket(processor, view, pktStart, opcode, payloadBytes) {
      const payloadOffset = pktStart + 8;
      const totalPktBytes = 8 + payloadBytes;
      if (processor._deviceRecovering) {
        processor._droppedWhileRecoveringCount += 1;
        if (processor._resourceReplayEnabled && !processor._replayingResources) {
          processor._recordReplayPacket(opcode, view, payloadOffset, payloadBytes);
        }
        return true;
      }
      processor._packetCount += 1;
      processor._bytesProcessed += totalPktBytes;
      if (processor._resourceReplayEnabled && !processor._replayingResources) {
        processor._recordReplayPacket(opcode, view, payloadOffset, payloadBytes);
      }
      processor._drainIntoPresents += processor._dispatchPacket(opcode, view, payloadOffset, payloadBytes);
      if (processor._deviceRecovering) {
        return false;
      }
      return true;
    }

    attachRing(processor, ringOrSab, options = {}) {
      if (options && typeof options.preferDrainInto === 'boolean') {
        processor._preferDrainInto = options.preferDrainInto;
      }
      if (
        ringOrSab &&
        (typeof ringOrSab.drainInto === 'function' ||
          typeof ringOrSab.drainBatchZeroAlloc === 'function' ||
          typeof ringOrSab.drainTo === 'function')
      ) {
        processor.ring = ringOrSab;
        return processor.ring;
      }
      const RingCtor = this._resolveGpuRingBuffer(options.GpuRingBuffer || processor._GpuRingBuffer);
      const ctorOptions = {};
      if (options.byteOffset !== undefined) {
        ctorOptions.byteOffset = options.byteOffset;
      }
      if (options.initialize !== undefined) {
        ctorOptions.initialize = options.initialize;
      }
      if (options.capacityBytes !== undefined) {
        ctorOptions.capacityBytes = options.capacityBytes;
      }
      processor.ring = new RingCtor(ringOrSab, ctorOptions);
      return processor.ring;
    }

    drainRing(processor, options = null) {
      const reuseResult = Boolean(options && options.reuseResult === true);
      if (processor._destroyed || !processor.ring || !processor.device || !processor.ctx) {
        if (reuseResult) {
          const out = processor._drainRingResultScratch;
          out.frameCount = processor.frameCount;
          out.presents = 0;
          out.bytesDrained = 0;
          return out;
        }
        return { frameCount: processor.frameCount, presents: 0, bytesDrained: 0 };
      }
      let presents = 0;
      const hasDrainInto = typeof processor.ring.drainInto === 'function';
      const hasDrainBatchZeroAlloc = typeof processor.ring.drainBatchZeroAlloc === 'function';
      const useDrainInto =
        hasDrainInto &&
        (options && options.useDrainInto === true
          ? true
          : options && options.useDrainInto === false
            ? false
            : !hasDrainBatchZeroAlloc || processor._preferDrainInto === true);

      // Wave-5/6 (#2191): Single-pass zero-copy per-packet ring draining via `drainInto`.
      if (useDrainInto) {
        let bytesDrained = 0;
        for (let batch = 0; batch < MAX_ZERO_ALLOC_RING_DRAIN_BATCHES; batch += 1) {
          processor._drainIntoPresents = 0;
          const res = processor.ring.drainInto(processor._onDrainIntoPacket, processor._drainIntoOpts);
          presents += processor._drainIntoPresents;
          const batchBytes =
            res && typeof res === 'object' && typeof res.bytes === 'number'
              ? res.bytes
              : typeof res === 'number' && Number.isFinite(res)
                ? res
                : 0;
          if (batchBytes > 0) {
            bytesDrained += batchBytes;
            processor._zeroAllocDrains += 1;
            processor._drainIntoDrains += 1;
          }
          const remainingBytes =
            res && typeof res === 'object' && typeof res.remainingBytes === 'number'
              ? res.remainingBytes
              : 0;
          if (batchBytes <= 0 || remainingBytes <= 0) {
            break;
          }
        }
        if (processor._readbackFlushWanted) {
          processor._flushReadbacksNow();
        }
        if (reuseResult) {
          const out = processor._drainRingResultScratch;
          out.frameCount = processor.frameCount;
          out.presents = presents;
          out.bytesDrained = bytesDrained;
          return out;
        }
        return { frameCount: processor.frameCount, presents, bytesDrained };
      }

      // W284 / W359: Prefer zero-alloc direct-view span draining when supported by the attached ring.
      if (hasDrainBatchZeroAlloc) {
        let bytesDrained = 0;
        for (let batch = 0; batch < MAX_ZERO_ALLOC_RING_DRAIN_BATCHES; batch += 1) {
          processor._zeroAllocDrainPresents = 0;
          processor._zeroAllocDrainSpanBytes = 0;
          const res = processor.ring.drainBatchZeroAlloc(
            processor._onZeroAllocDrainSpan,
            processor._zeroAllocDrainOpts
          );
          presents += processor._zeroAllocDrainPresents;
          const batchBytes =
            res && typeof res === 'object' && typeof res.bytes === 'number'
              ? res.bytes
              : typeof res === 'number' && Number.isFinite(res)
                ? res
                : processor._zeroAllocDrainSpanBytes;
          if (batchBytes > 0) {
            bytesDrained += batchBytes;
            processor._zeroAllocDrains += 1;
          }
          const remainingBytes =
            res && typeof res === 'object' && typeof res.remainingBytes === 'number'
              ? res.remainingBytes
              : 0;
          if (batchBytes <= 0 || remainingBytes <= 0) {
            break;
          }
        }
        if (processor._readbackFlushWanted) {
          processor._flushReadbacksNow();
        }
        if (reuseResult) {
          const out = processor._drainRingResultScratch;
          out.frameCount = processor.frameCount;
          out.presents = presents;
          out.bytesDrained = bytesDrained;
          return out;
        }
        return { frameCount: processor.frameCount, presents, bytesDrained };
      }
      const coalesceRing = processor._coalescePresentsEnabled !== false;
      const bytesDrained = processor.ring.drainTo((bytes) => {
        if (processor.executeCommandBuffer !== (this._processorProto ? this._processorProto.executeCommandBuffer : Object.getPrototypeOf(processor).executeCommandBuffer)) {
          const result = processor.executeCommandBuffer(bytes, DRAIN_RING_REUSE_OPTS);
          presents += result.presents;
          return;
        }
        const view = processor._getCachedDataView(bytes.buffer);
        presents += processor._executeCommandView(
          view,
          bytes.byteOffset,
          bytes.byteOffset + bytes.byteLength,
          coalesceRing,
          false
        );
      });
      if (processor._readbackFlushWanted) {
        processor._flushReadbacksNow();
      }
      if (reuseResult) {
        const out = processor._drainRingResultScratch;
        out.frameCount = processor.frameCount;
        out.presents = presents;
        out.bytesDrained = bytesDrained;
        return out;
      }
      return { frameCount: processor.frameCount, presents, bytesDrained };
    }

    /**
     * Wave-4 (#663): Zero-alloc header walk counting OPCODES.PRESENT packets in [startOffset, endOffset).
     */
    scanCommandViewPresents(processor, view, startOffset, endOffset) {
      const out = processor._presentScanScratch;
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

    _clearCoalescePrePassState() {
      const vbs = this._coalescePrePassVbs;
      for (let s = 0; s < 8; s += 1) {
        vbs[s].valid = false;
      }
      this._coalescePrePassIb.valid = false;
      const bgs = this._coalescePrePassBgs;
      for (let g = 0; g < 4; g += 1) {
        bgs[g].kind = 0;
        bgs[g].bindGroup = null;
        bgs[g].dynamicOffsets = null;
        bgs[g].cmd = null;
      }
      this._coalescePrePassViewport.valid = false;
      this._coalescePrePassScissor.valid = false;
      this._coalescePrePassRunCmds.length = 0;
    }

    _bindRenderPipelineOnPass(processor, pass, pipelineId, fallbackPipeline, renderStateExt) {
      const ps = processor._presentState;
      ps.activePipelineId = pipelineId;
      ps.activePipelineMeta = processor._pipelineMeta.get(pipelineId) || null;
      ps.specializedActiveKey = null;
      ps.autoLayoutBoundGroupsMask = 0;
      ps.activePipelinePassPending = false;
      ps.activePipelinePassIncompatible = false;
      ps.activePipelinePassFormatsChecked = null;
      if (renderStateExt && typeof renderStateExt._onPassPipelineLayoutChange === 'function') {
        const isAutoRender = Boolean(
          renderStateExt.renderPipelineAutoLayoutMeta &&
            renderStateExt.renderPipelineAutoLayoutMeta.has(pipelineId)
        );
        const rLayoutId =
          !isAutoRender && ps.activePipelineMeta && ps.activePipelineMeta.layoutId
            ? ps.activePipelineMeta.layoutId
            : 0;
        renderStateExt._onPassPipelineLayoutChange(
          pass,
          rLayoutId > 0 ? rLayoutId : -(pipelineId || 1),
          'render'
        );
      }
      const basePipeline = processor.pipelines.get(pipelineId) || fallbackPipeline || null;
      if (basePipeline) {
        const compatRes = this._resolvePassCompatibleRenderPipeline(
          processor,
          pipelineId,
          basePipeline,
          renderStateExt
        );
        ps.activePipelinePassFormatsChecked = ps.activePassFormats;
        if (compatRes.status === 'pending') {
          ps.activePipeline = null;
          ps.activePipelinePassPending = true;
        } else if (compatRes.status === 'incompatible' || !compatRes.pipeline) {
          ps.activePipeline = null;
          ps.activePipelinePassIncompatible = true;
        } else {
          try {
            processor._passSetPipeline(pass, compatRes.pipeline);
            ps.activePipeline = compatRes.pipeline;
          } catch (err) {
            ps.activePipeline = null;
            processor._recordOpValidationError('SetPipeline', err);
          }
        }
      } else {
        ps.activePipeline = null;
      }
    }

    _applyCoalescePrePassState(processor, pass, renderStateExt, passControl) {
      const vbs = this._coalescePrePassVbs;
      for (let s = 0; s < 8; s += 1) {
        const slot = vbs[s];
        if (!slot.valid) continue;
        const buffer = processor.buffers.get(slot.bufferId);
        if (buffer) {
          processor._bindPresentVertexBuffer(s, slot.bufferId, buffer, slot.offset);
          try {
            processor._passSetVertexBuffer(pass, s, buffer, slot.offset, slot.size);
          } catch (err) {
            processor._recordOpValidationError('SetVertexBuffer', err);
          }
        }
      }
      const ib = this._coalescePrePassIb;
      if (ib.valid) {
        const buffer = processor.buffers.get(ib.bufferId);
        if (buffer) {
          try {
            processor._passSetIndexBuffer(pass, buffer, ib.indexFormat, ib.offset, ib.size);
          } catch (err) {
            processor._recordOpValidationError('SetIndexBuffer', err);
          }
        }
      }
      const vp = this._coalescePrePassViewport;
      if (vp.valid) {
        try {
          processor._passSetViewport(pass, vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth);
        } catch (err) {
          processor._recordOpValidationError('SetViewport', err);
        }
      }
      const sc = this._coalescePrePassScissor;
      if (sc.valid) {
        try {
          processor._passSetScissorRect(pass, sc.x, sc.y, sc.width, sc.height);
        } catch (err) {
          processor._recordOpValidationError('SetScissorRect', err);
        }
      }
      const runCmds = this._coalescePrePassRunCmds;
      for (let r = 0, rLen = runCmds.length; r < rLen; r += 1) {
        const rCmd = runCmds[r];
        if (!rCmd || typeof rCmd.run !== 'function') continue;
        try {
          rCmd.run(passControl);
        } catch (err) {
          const rMeta = rCmd._wgpuMeta || null;
          processor._recordOpValidationError(
            rMeta && rMeta.kind ? rMeta.kind : 'RenderStatePassCommand',
            err
          );
        }
      }
      const bgs = this._coalescePrePassBgs;
      for (let g = 0; g < 4; g += 1) {
        const slot = bgs[g];
        if (slot.kind === 1) {
          const bg = processor.bindGroups.get(slot.bindGroupId) || slot.bindGroup || null;
          const bgMeta = processor._bindGroupMeta.get(slot.bindGroupId) || null;
          const isOverLimitBg = Boolean(
            (bgMeta && bgMeta.overLimits === true) || (bg && bg.overLimits === true)
          );
          if (isOverLimitBg && !bg) {
            processor._bindPresentBindGroup(slot.groupIndex, slot.bindGroupId, null, bgMeta);
            continue;
          }
          if (bg || bgMeta) {
            processor._bindPresentBindGroup(slot.groupIndex, slot.bindGroupId, bg || null, bgMeta);
          }
          if (bg && !isOverLimitBg) {
            const extBgDesc =
              renderStateExt && renderStateExt.bindGroupDescriptors
                ? renderStateExt.bindGroupDescriptors.get(slot.bindGroupId) || null
                : null;
            try {
              const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                processor,
                pass,
                false,
                slot.groupIndex,
                slot.bindGroupId,
                bg,
                extBgDesc,
                slot.dynamicOffsets,
                false,
                renderStateExt,
                null,
                passControl
              );
              if (bgRes.overLimits) {
                processor._bindPresentBindGroup(slot.groupIndex, slot.bindGroupId, null, bgMeta || OVER_LIMIT_BG_META);
              } else if (bgRes.remappedBg && bgRes.remappedBg !== bg) {
                processor._bindPresentBindGroup(slot.groupIndex, slot.bindGroupId, bgRes.remappedBg, bgMeta);
              }
            } catch (err) {
              processor._recordOpValidationError('SetBindGroup', err);
            }
          }
        } else if (slot.kind === 2 && slot.cmd && typeof slot.cmd.run === 'function') {
          const cmd = slot.cmd;
          const meta = cmd._wgpuMeta || null;
          if (meta && meta.kind === 'setBindGroup2') {
            const bg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
            const bgMeta = processor._bindGroupMeta.get(meta.bindGroupId) || null;
            const extBgDesc =
              cmd.bindGroupDesc ||
              (renderStateExt && renderStateExt.bindGroupDescriptors
                ? renderStateExt.bindGroupDescriptors.get(meta.bindGroupId) || null
                : null);
            const isAlreadyRemapped = Boolean(!cmd._rsSetBindGroup && meta.groupIndex === 0);
            let ranDirectly = false;
            try {
              const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                processor,
                pass,
                false,
                meta.groupIndex,
                meta.bindGroupId,
                bg,
                extBgDesc,
                cmd.offsets || null,
                isAlreadyRemapped,
                renderStateExt,
                (ctl) => {
                  ranDirectly = true;
                  cmd.run(ctl);
                },
                passControl,
                cmd
              );
              if (ranDirectly && !cmd.bindGroup) {
                processor._invalidateActivePassBindGroup(meta.groupIndex);
              }
              if (!bgRes.isNoop) {
                const effectiveBg = bgRes.unbound ? null : bgRes.remappedBg || bg;
                const isOverLimitBg = Boolean(
                  bgRes.overLimits ||
                    (!effectiveBg &&
                      !bgRes.unbound &&
                      ((bgMeta && bgMeta.overLimits === true) ||
                        (extBgDesc && extBgDesc.overLimits === true)))
                );
                processor._bindPresentBindGroup(
                  meta.groupIndex,
                  meta.bindGroupId,
                  isOverLimitBg || bgRes.unbound ? null : effectiveBg || SENTINEL_BOUND_BIND_GROUP,
                  isOverLimitBg ? bgMeta || OVER_LIMIT_BG_META : bgMeta
                );
              }
            } catch (err) {
              processor._recordOpValidationError('setBindGroup2', err);
            }
          }
        }
      }
    }

    /**
     * Wave-4 (#663) + Render-Parity Fix A: Coalesce a superseded intermediate Present without
     * acquiring the swapchain texture or issuing a redundant swapchain blit. Preserves all staging
     * uploads, compute dispatches, texture copies, and OFFSCREEN render passes (skipping only
     * swapchain-targeting render passes), then resets per-frame pass state.
     */
    coalesceIntermediatePresent(processor) {
      const renderStateExt =
        typeof processor._getRenderStateExtension === 'function'
          ? processor._getRenderStateExtension()
          : processor.extension || null;
      if (
        processor._passCommands &&
        processor._passCommands.length > 0 &&
        renderStateExt &&
        typeof renderStateExt._preparePassCommandsForFlush === 'function'
      ) {
        renderStateExt._preparePassCommandsForFlush();
      }

      const cmds = processor._passCommands;

      let hasCoalescedGpuWork = false;
      for (let i = 0, n = cmds.length; i < n; i += 1) {
        const cmd = cmds[i];
        if (!cmd) continue;
        const t = cmd.type;
        if (
          t === 'dispatchCompute' ||
          t === 'dispatchIndirect' ||
          t === 'copyTexture' ||
          t === 'copyBufferToTexture'
        ) {
          hasCoalescedGpuWork = true;
          break;
        }
        const passOpKind = (cmd._wgpuMeta && cmd._wgpuMeta.kind) || cmd._rsPassOp || null;
        if (passOpKind === 'beginRenderPass' && !isSwapchainBeginRenderPass(cmd)) {
          hasCoalescedGpuWork = true;
          break;
        }
      }

      if (!hasCoalescedGpuWork) {
        if (processor._pendingEncoder && processor._hasPendingUploadCommands) {
          processor._flushPendingUploads(false);
        } else if (processor._pendingEncoder) {
          const clearedEnc = processor._pendingEncoder;
          processor._pendingEncoder = null;
          processor._hasPendingUploadCommands = false;
          processor._hasPendingGpuDetile = false;
          if (
            processor._stagingHelper &&
            typeof processor._stagingHelper.clearPendingEncoderTextureWrites === 'function'
          ) {
            processor._stagingHelper.clearPendingEncoderTextureWrites(clearedEnc);
          }
          if (
            processor._resourceOps &&
            typeof processor._resourceOps.clearPendingEncoderTextureWrites === 'function'
          ) {
            processor._resourceOps.clearPendingEncoderTextureWrites(processor, clearedEnc);
          }
        }
      } else if (processor.device && typeof processor.device.createCommandEncoder === 'function') {
        let pendingEncoder = processor._pendingEncoder;
        const hadPendingUploads = processor._hasPendingUploadCommands === true;
        const hadPendingDetile = processor._hasPendingGpuDetile === true;
        const pendingUploadOps = processor._pendingUploadOpCount || 0;
        processor._pendingEncoder = null;
        processor._hasPendingUploadCommands = false;
        processor._hasPendingGpuDetile = false;
        processor._pendingUploadOpCount = 0;
        if (pendingEncoder) {
          if (
            processor._stagingHelper &&
            typeof processor._stagingHelper.clearPendingEncoderTextureWrites === 'function'
          ) {
            processor._stagingHelper.clearPendingEncoderTextureWrites(pendingEncoder);
          }
          if (
            processor._resourceOps &&
            typeof processor._resourceOps.clearPendingEncoderTextureWrites === 'function'
          ) {
            processor._resourceOps.clearPendingEncoderTextureWrites(processor, pendingEncoder);
          }
          const tpExt =
            typeof processor._getTexturePacketsExtension === 'function'
              ? processor._getTexturePacketsExtension()
              : null;
          if (tpExt && tpExt._pendingStagedTextures && typeof tpExt._pendingStagedTextures.clear === 'function') {
            tpExt._pendingStagedTextures.clear();
          }
          pendingEncoder = this._maybeFlushHeavyPendingEncoderBeforePasses(
            processor,
            pendingEncoder,
            hadPendingUploads,
            hadPendingDetile,
            pendingUploadOps
          );
        }
        try {
          const encoder = pendingEncoder || processor.device.createCommandEncoder();
          const ps = processor._presentState;
          const passControl = processor._passControl;
          ps.encoder = encoder;
          ps.activeSwapchain = null;
          ps.swapchainTexture = null;
          ps.swapchainView = null;
          ps.activePass = null;
          ps.activePassKind = null;
          ps.renderPassOpened = false;
          ps.renderPassIdx = 0;
          ps.computePassIdx = 0;
          ps.chunkPassCount = 0;
          ps.chunkDispatchCount = 0;
          ps.chunkDrawCount = 0;
          ps.activeComputePassDispatches = 0;
          ps.allowMidFrameSubmitSplit = true;
          ps.timerSupported = Boolean(processor.passTimer && processor.passTimer.supported);
          ps.activePipelineId = null;
          ps.activePipeline = null;
          ps.activeComputePipelineId = null;
          ps.specializedActiveKey = null;
          ps.cachedFrameSummary = null;
          clearFrameGroupBindings(ps);
          processor._clearPresentPassBindings();

          passControl.encoder = encoder;
          passControl.swapchainTexture = null;
          passControl.swapchainView = null;
          passControl.canvasWidth =
            processor._viewportWidth > 0 ? processor._viewportWidth : undefined;
          passControl.canvasHeight =
            processor._viewportHeight > 0 ? processor._viewportHeight : undefined;
          passControl.swapchainWidth = undefined;
          passControl.swapchainHeight = undefined;

          let inOffscreenRenderPass = false;
          let inSwapchainRenderPass = false;
          let pendingPrePassPipelineId = null;
          let pendingPrePassPipeline = null;
          let hasPrePassState = false;
          this._inCoalescedPresent = true;
          this._clearCoalescePrePassState();
          for (let i = 0, n = cmds.length; i < n; i += 1) {
            const cmd = cmds[i];
            if (!cmd) continue;
            const passOpKind = (cmd._wgpuMeta && cmd._wgpuMeta.kind) || cmd._rsPassOp || null;

            if (passOpKind === 'beginRenderPass') {
              if (isSwapchainBeginRenderPass(cmd)) {
                processor._endPresentActivePass();
                inOffscreenRenderPass = false;
                inSwapchainRenderPass = true;
                pendingPrePassPipelineId = null;
                pendingPrePassPipeline = null;
                if (hasPrePassState) {
                  this._clearCoalescePrePassState();
                  hasPrePassState = false;
                }
                continue;
              }
              inSwapchainRenderPass = false;
              inOffscreenRenderPass = false;
              const prePassPipelineId = pendingPrePassPipelineId;
              const prePassPipeline = pendingPrePassPipeline;
              const replayPrePassState = hasPrePassState;
              pendingPrePassPipelineId = null;
              pendingPrePassPipeline = null;
              hasPrePassState = false;
              if (typeof cmd.run === 'function') {
                try {
                  cmd.run(passControl);
                  inOffscreenRenderPass = ps.activePassKind === 'render' && ps.activePass !== null;
                  if (inOffscreenRenderPass) {
                    this._updatePassFormatsFromDecodedBeginRenderPass(processor, cmd._decoded);
                    if (prePassPipelineId !== null) {
                      this._bindRenderPipelineOnPass(
                        processor,
                        ps.activePass,
                        prePassPipelineId,
                        prePassPipeline,
                        renderStateExt
                      );
                    }
                    if (replayPrePassState) {
                      this._applyCoalescePrePassState(processor, ps.activePass, renderStateExt, passControl);
                    }
                  }
                } catch (err) {
                  processor._recordOpValidationError('BeginRenderPass', err);
                  inOffscreenRenderPass = false;
                }
              }
              if (replayPrePassState) {
                this._clearCoalescePrePassState();
              }
              continue;
            }

            if (passOpKind === 'endRenderPass') {
              if (inOffscreenRenderPass) {
                if (typeof cmd.run === 'function') {
                  try {
                    cmd.run(passControl);
                  } catch (err) {
                    processor._recordOpValidationError('EndRenderPass', err);
                  }
                } else {
                  processor._endPresentActivePass();
                }
                inOffscreenRenderPass = false;
              }
              inSwapchainRenderPass = false;
              pendingPrePassPipelineId = null;
              pendingPrePassPipeline = null;
              if (hasPrePassState) {
                this._clearCoalescePrePassState();
                hasPrePassState = false;
              }
              continue;
            }

            if (cmd.type === 'copyTexture' && cmd.copyParams) {
              processor._endPresentActivePass();
              inOffscreenRenderPass = false;
              inSwapchainRenderPass = false;
              processor._encodeCopyTextureOnEncoder(encoder, cmd.copyParams);
              continue;
            }

            if (cmd.type === 'copyBufferToTexture' && typeof cmd.run === 'function') {
              processor._endPresentActivePass();
              inOffscreenRenderPass = false;
              inSwapchainRenderPass = false;
              cmd.run(passControl);
              continue;
            }

            if (cmd.type === 'setComputePipeline') {
              inOffscreenRenderPass = false;
              inSwapchainRenderPass = false;
              const pass = processor._ensurePresentComputePass(cmd.pipelineId);
              ps.activeComputePipelineId = cmd.pipelineId;
              ps.activeComputePipeline = null;
              ps.autoLayoutBoundGroupsMask = 0;
              this._computePassHasPipeline = false;
              ps.computePassHasPipeline = false;
              if (renderStateExt && typeof renderStateExt._onPassPipelineLayoutChange === 'function') {
                const cMeta = renderStateExt.computePipelineMeta
                  ? renderStateExt.computePipelineMeta.get(cmd.pipelineId) || null
                  : null;
                const cLayoutId =
                  cMeta && !cMeta.autoLayoutRemap && cMeta.layoutId ? cMeta.layoutId : 0;
                renderStateExt._onPassPipelineLayoutChange(
                  pass,
                  cLayoutId > 0 ? cLayoutId : -(cmd.pipelineId || 1),
                  'compute'
                );
              }
              const pipeline = processor.computePipelines.get(cmd.pipelineId);
              if (pipeline && pipeline.destroyed !== true && pass) {
                try {
                  processor._passSetPipeline(pass, pipeline);
                  ps.activeComputePipeline = pipeline;
                  this._computePassHasPipeline = true;
                  ps.computePassHasPipeline = true;
                } catch (err) {
                  if (processor._activePassState) processor._activePassState.pipeline = null;
                  ps.activeComputePipeline = null;
                  this._computePassHasPipeline = false;
                  ps.computePassHasPipeline = false;
                  processor._recordOpValidationError('SetComputePipeline', err);
                }
              } else if (processor._activePassState) {
                processor._activePassState.pipeline = null;
              }
              continue;
            }

            if (cmd.type === 'dispatchCompute') {
              inOffscreenRenderPass = false;
              const activeComputeId = ps.activeComputePipelineId;
              if (
                activeComputeId !== null &&
                processor.computePipelines.get(activeComputeId) &&
                this._computePassHasPipeline &&
                ps.computePassHasPipeline
              ) {
                const computeG0 =
                  ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
                if (
                  (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
                  (computeG0 && computeG0.overLimits === true && !computeG0.bindGroup)
                ) {
                  this._overLimitDispatchSkips += 1;
                  continue;
                }
                let pass = processor._ensurePresentComputePass();
                if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                  this._noPipelineDispatchSkips += 1;
                  continue;
                }
                if (!this._ensureAutoLayoutGroupsBound(processor, pass, true, renderStateExt)) {
                  if (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) {
                    this._overLimitDispatchSkips += 1;
                  } else {
                    this._bglMismatchDispatchSkips += 1;
                    processor._unboundBindGroupCount += 1;
                  }
                  continue;
                }
                if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, true, renderStateExt)) {
                  this._bglMismatchDispatchSkips += 1;
                  continue;
                }
                const aliasedPass = this._resolveAliasesBeforeComputeDispatch(processor);
                if (aliasedPass) pass = aliasedPass;
                if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                  this._noPipelineDispatchSkips += 1;
                  continue;
                }
                if (
                  !this._verifyComputePassBindGroupsBeforeDispatch(
                    processor,
                    pass,
                    activeComputeId,
                    'DispatchCompute',
                    renderStateExt
                  )
                ) {
                  continue;
                }
                try {
                  pass.dispatchWorkgroups(cmd.workgroupX, cmd.workgroupY, cmd.workgroupZ);
                  processor._computeDispatchCount += 1;
                  if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDispatch(processor, activeComputeId, cmd);
                  this._noteSampleTypeHintsForActivePass(processor, true, activeComputeId, renderStateExt);
                  this._noteComputeDispatchAndMaybeSplitPass(processor, renderStateExt);
                } catch (err) {
                  processor._recordOpValidationError('DispatchCompute', err);
                }
              } else {
                this._noPipelineDispatchSkips += 1;
              }
              continue;
            }

            if (cmd.type === 'dispatchIndirect') {
              inOffscreenRenderPass = false;
              const activeComputeId = ps.activeComputePipelineId;
              if (
                activeComputeId !== null &&
                processor.computePipelines.get(activeComputeId) &&
                this._computePassHasPipeline &&
                ps.computePassHasPipeline
              ) {
                const computeIndG0 =
                  ps.group0Entry !== undefined ? ps.group0Entry : processor._boundBindGroups.get(0);
                if (
                  (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) ||
                  (computeIndG0 && computeIndG0.overLimits === true && !computeIndG0.bindGroup)
                ) {
                  this._overLimitDispatchSkips += 1;
                  continue;
                }
                const buf = this._validateIndirectForPass(
                  processor,
                  'dispatchIndirect',
                  'DispatchIndirect',
                  cmd.bufferId,
                  cmd.offset,
                  false
                );
                if (!buf) {
                  continue;
                }
                let pass = processor._ensurePresentComputePass();
                if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                  this._noPipelineDispatchSkips += 1;
                  continue;
                }
                if (!this._ensureAutoLayoutGroupsBound(processor, pass, true, renderStateExt)) {
                  if (ps.overLimitGroupsMask && ps.overLimitGroupsMask !== 0) {
                    this._overLimitDispatchSkips += 1;
                  } else {
                    this._bglMismatchDispatchSkips += 1;
                    processor._unboundBindGroupCount += 1;
                  }
                  continue;
                }
                if (!this._ensureExplicitLayoutGroupsCompatible(processor, pass, true, renderStateExt)) {
                  this._bglMismatchDispatchSkips += 1;
                  continue;
                }
                const aliasedPass = this._resolveAliasesBeforeComputeDispatch(processor);
                if (aliasedPass) pass = aliasedPass;
                if (!pass || !this._computePassHasPipeline || !ps.computePassHasPipeline) {
                  this._noPipelineDispatchSkips += 1;
                  continue;
                }
                if (
                  !this._verifyComputePassBindGroupsBeforeDispatch(
                    processor,
                    pass,
                    activeComputeId,
                    'DispatchIndirect',
                    renderStateExt
                  )
                ) {
                  continue;
                }
                let dispatchBuf = buf;
                let dispatchOff = cmd.offset;
                const indirectAliasRes = this._resolveIndirectBufferAliasForComputeDispatch(
                  processor,
                  buf,
                  cmd.offset,
                  renderStateExt
                );
                if (indirectAliasRes) {
                  if (indirectAliasRes.pass) pass = indirectAliasRes.pass;
                  dispatchBuf = indirectAliasRes.buffer;
                  dispatchOff = indirectAliasRes.offset;
                }
                if (processor._gpuBreadcrumbs) {
                  const capturePass = this._captureIndirectArgsForBreadcrumbs(processor, dispatchBuf, dispatchOff, renderStateExt);
                  if (capturePass) pass = capturePass;
                }
                try {
                  pass.dispatchWorkgroupsIndirect(dispatchBuf, dispatchOff);
                  processor._computeDispatchCount += 1;
                  if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.noteDispatch(processor, activeComputeId, cmd);
                  this._noteSampleTypeHintsForActivePass(processor, true, activeComputeId, renderStateExt);
                  this._noteComputeDispatchAndMaybeSplitPass(processor, renderStateExt);
                } catch (err) {
                  processor._recordOpValidationError('DispatchIndirect', err);
                }
              } else {
                this._noPipelineDispatchSkips += 1;
              }
              continue;
            }

            if (cmd.type === 'setBindGroup') {
              const bgCheck = validateBindGroupSlotAndOffsets(
                cmd.groupIndex,
                cmd.dynamicOffsets,
                processor.device,
                this._scratchBindGroupCheck
              );
              if (!bgCheck.valid) {
                this._bindGroupValidationSkips += 1;
                processor._recordOpValidationError(
                  'SetBindGroup',
                  bgCheck.reason === 'group-index-exceeds-limit'
                    ? `@group(${cmd.groupIndex}) exceeds device limit maxBindGroups=${bgCheck.maxBindGroups}`
                    : bgCheck.reason === 'invalid-dynamic-offset'
                      ? `invalid dynamic offset at index ${bgCheck.badOffsetIndex} for @group(${cmd.groupIndex})`
                      : `invalid group index ${cmd.groupIndex}`
                );
                continue;
              }
              if (inOffscreenRenderPass && ps.activePassKind === 'render' && ps.activePass) {
                const bg = processor.bindGroups.get(cmd.bindGroupId) || cmd.bindGroup || null;
                const bgMeta = processor._bindGroupMeta.get(cmd.bindGroupId) || null;
                const isOverLimitBg = Boolean(
                  (bgMeta && bgMeta.overLimits === true) || (bg && bg.overLimits === true)
                );
                if (isOverLimitBg && !bg) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta);
                  continue;
                }
                if (bg || bgMeta) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bg || null, bgMeta);
                }
                if (bg && !isOverLimitBg) {
                  const extBgDesc =
                    renderStateExt && renderStateExt.bindGroupDescriptors
                      ? renderStateExt.bindGroupDescriptors.get(cmd.bindGroupId) || null
                      : null;
                  try {
                    const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                      processor,
                      ps.activePass,
                      false,
                      cmd.groupIndex,
                      cmd.bindGroupId,
                      bg,
                      extBgDesc,
                      cmd.dynamicOffsets,
                      false,
                      renderStateExt,
                      null,
                      passControl
                    );
                    if (bgRes.overLimits) {
                      processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta || OVER_LIMIT_BG_META);
                    } else if (bgRes.remappedBg && bgRes.remappedBg !== bg) {
                      processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bgRes.remappedBg, bgMeta);
                    }
                  } catch (err) {
                    processor._recordOpValidationError('SetBindGroup', err);
                  }
                }
              } else if (
                ps.activePassKind === 'compute' ||
                processor._bindGroupKinds.get(cmd.bindGroupId) === 'compute'
              ) {
                const bg = processor.bindGroups.get(cmd.bindGroupId) || cmd.bindGroup || null;
                const bgMeta = processor._bindGroupMeta.get(cmd.bindGroupId) || null;
                const isOverLimitBg = Boolean(
                  (bgMeta && bgMeta.overLimits === true) || (bg && bg.overLimits === true)
                );
                if (isOverLimitBg && !bg) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta);
                  continue;
                }
                if (bg || bgMeta) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bg || null, bgMeta);
                }
                if (bg && !isOverLimitBg) {
                  const extBgDesc =
                    renderStateExt && renderStateExt.bindGroupDescriptors
                      ? renderStateExt.bindGroupDescriptors.get(cmd.bindGroupId) || null
                      : null;
                  try {
                    const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                      processor,
                      processor._ensurePresentComputePass(),
                      true,
                      cmd.groupIndex,
                      cmd.bindGroupId,
                      bg,
                      extBgDesc,
                      cmd.dynamicOffsets,
                      false,
                      renderStateExt,
                      null,
                      passControl
                    );
                    if (bgRes.overLimits) {
                      processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta || OVER_LIMIT_BG_META);
                    } else if (bgRes.remappedBg && bgRes.remappedBg !== bg) {
                      processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bgRes.remappedBg, bgMeta);
                    }
                  } catch (err) {
                    processor._recordOpValidationError('SetBindGroup', err);
                  }
                }
              } else if (!inSwapchainRenderPass) {
                const bg = processor.bindGroups.get(cmd.bindGroupId) || cmd.bindGroup || null;
                const bgMeta = processor._bindGroupMeta.get(cmd.bindGroupId) || null;
                const isOverLimitBg = Boolean(
                  (bgMeta && bgMeta.overLimits === true) || (bg && bg.overLimits === true)
                );
                if (isOverLimitBg && !bg) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, null, bgMeta);
                } else if (bg || bgMeta) {
                  processor._bindPresentBindGroup(cmd.groupIndex, cmd.bindGroupId, bg || null, bgMeta);
                }
                if (cmd.groupIndex >= 0 && cmd.groupIndex < 4) {
                  if (bg && !isOverLimitBg) {
                    const extBgDesc =
                      renderStateExt && renderStateExt.bindGroupDescriptors
                        ? renderStateExt.bindGroupDescriptors.get(cmd.bindGroupId) || null
                        : null;
                    this._recordActiveGroupSlot(
                      processor,
                      cmd.groupIndex,
                      cmd.bindGroupId,
                      bg,
                      extBgDesc,
                      cmd.dynamicOffsets || null
                    );
                  }
                  const slot = this._coalescePrePassBgs[cmd.groupIndex];
                  slot.kind = 1;
                  slot.groupIndex = cmd.groupIndex;
                  slot.bindGroupId = cmd.bindGroupId;
                  slot.bindGroup = cmd.bindGroup || null;
                  slot.dynamicOffsets = cmd.dynamicOffsets || null;
                  slot.cmd = null;
                  hasPrePassState = true;
                }
              }
              continue;
            }

            if (inOffscreenRenderPass && ps.activePassKind === 'render' && ps.activePass) {
              switch (cmd.type) {
                case 'setPipeline': {
                  this._bindRenderPipelineOnPass(
                    processor,
                    ps.activePass,
                    cmd.pipelineId,
                    cmd.pipeline || null,
                    renderStateExt
                  );
                  break;
                }
                case 'setVertexBuffer': {
                  const buffer = processor.buffers.get(cmd.bufferId);
                  if (buffer) {
                    processor._bindPresentVertexBuffer(cmd.slot, cmd.bufferId, buffer, cmd.offset);
                    try {
                      processor._passSetVertexBuffer(
                        ps.activePass,
                        cmd.slot,
                        buffer,
                        cmd.offset,
                        cmd.size
                      );
                    } catch (err) {
                      processor._recordOpValidationError('SetVertexBuffer', err);
                    }
                  }
                  break;
                }
                case 'setIndexBuffer': {
                  const buffer = processor.buffers.get(cmd.bufferId);
                  if (buffer) {
                    try {
                      processor._passSetIndexBuffer(
                        ps.activePass,
                        buffer,
                        cmd.indexFormat,
                        cmd.offset,
                        cmd.size
                      );
                    } catch (err) {
                      processor._recordOpValidationError('SetIndexBuffer', err);
                    }
                  }
                  break;
                }
                case 'setViewport': {
                  try {
                    processor._passSetViewport(
                      ps.activePass,
                      cmd.x,
                      cmd.y,
                      cmd.width,
                      cmd.height,
                      cmd.minDepth,
                      cmd.maxDepth
                    );
                  } catch (err) {
                    processor._recordOpValidationError('SetViewport', err);
                  }
                  break;
                }
                case 'setScissorRect': {
                  try {
                    processor._passSetScissorRect(ps.activePass, cmd.x, cmd.y, cmd.width, cmd.height);
                  } catch (err) {
                    processor._recordOpValidationError('SetScissorRect', err);
                  }
                  break;
                }
                case 'setBlendConstant': {
                  try {
                    processor._passSetBlendConstant(ps.activePass, cmd.r, cmd.g, cmd.b, cmd.a);
                  } catch (err) {
                    processor._recordOpValidationError('SetBlendConstant', err);
                  }
                  break;
                }
                case 'setStencilReference': {
                  try {
                    processor._passSetStencilReference(ps.activePass, cmd.reference);
                  } catch (err) {
                    processor._recordOpValidationError('SetStencilReference', err);
                  }
                  break;
                }
                case 'draw':
                  processor._executePresentRenderDraw('Draw', cmd, false);
                  break;
                case 'drawIndexed':
                  processor._executePresentRenderDraw('DrawIndexed', cmd, true);
                  break;
                case 'drawIndirect':
                case 'drawIndexedIndirect': {
                  const indexed = cmd.type === 'drawIndexedIndirect';
                  const opName = indexed ? 'DrawIndexedIndirect' : 'DrawIndirect';
                  const buffer = this._validateIndirectForPass(
                    processor,
                    cmd.type,
                    opName,
                    cmd.bufferId,
                    cmd.offset,
                    true
                  );
                  if (buffer) {
                    processor._executePresentRenderDraw(opName, cmd, indexed, buffer);
                  }
                  break;
                }
                default:
                  if (typeof cmd.run === 'function') {
                    const meta = cmd._wgpuMeta || null;
                    try {
                      if (meta && meta.kind === 'setBindGroup2' && ps.activePass) {
                        const bg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
                        const bgMeta = processor._bindGroupMeta.get(meta.bindGroupId) || null;
                        const extBgDesc =
                          cmd.bindGroupDesc ||
                          (renderStateExt && renderStateExt.bindGroupDescriptors
                            ? renderStateExt.bindGroupDescriptors.get(meta.bindGroupId) || null
                            : null);
                        const isAlreadyRemapped = Boolean(!cmd._rsSetBindGroup && meta.groupIndex === 0);
                        let ranDirectly = false;
                        const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                          processor,
                          ps.activePass,
                          false,
                          meta.groupIndex,
                          meta.bindGroupId,
                          bg,
                          extBgDesc,
                          cmd.offsets || null,
                          isAlreadyRemapped,
                          renderStateExt,
                          (ctl) => {
                            ranDirectly = true;
                            cmd.run(ctl);
                          },
                          passControl,
                          cmd
                        );
                        if (ranDirectly && !cmd.bindGroup) {
                          processor._invalidateActivePassBindGroup(meta.groupIndex);
                        }
                        if (!bgRes.isNoop) {
                          const effectiveBg = bgRes.unbound ? null : bgRes.remappedBg || bg;
                          const isOverLimitBg = Boolean(
                            bgRes.overLimits ||
                              (!effectiveBg &&
                                !bgRes.unbound &&
                                ((bgMeta && bgMeta.overLimits === true) ||
                                  (extBgDesc && extBgDesc.overLimits === true)))
                          );
                          processor._bindPresentBindGroup(
                            meta.groupIndex,
                            meta.bindGroupId,
                            isOverLimitBg || bgRes.unbound ? null : effectiveBg || SENTINEL_BOUND_BIND_GROUP,
                            isOverLimitBg ? bgMeta || OVER_LIMIT_BG_META : bgMeta
                          );
                        }
                      } else {
                        cmd.run(passControl);
                      }
                    } catch (err) {
                      processor._recordOpValidationError(
                        meta && meta.kind ? meta.kind : 'RenderStatePassCommand',
                        err
                      );
                    }
                  }
                  break;
              }
              continue;
            }

            if (ps.activePassKind === 'compute' && typeof cmd.run === 'function') {
              const meta = cmd._wgpuMeta || null;
              try {
                if (meta && meta.kind === 'setBindGroup2' && ps.activePass) {
                  const bg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
                  const bgMeta = processor._bindGroupMeta.get(meta.bindGroupId) || null;
                  const extBgDesc =
                    cmd.bindGroupDesc ||
                    (renderStateExt && renderStateExt.bindGroupDescriptors
                      ? renderStateExt.bindGroupDescriptors.get(meta.bindGroupId) || null
                      : null);
                  const isAlreadyRemapped = Boolean(!cmd._rsSetBindGroup && meta.groupIndex === 0);
                  let ranDirectly = false;
                  const bgRes = this._applyBindGroupWithAutoLayoutGuard(
                    processor,
                    ps.activePass,
                    true,
                    meta.groupIndex,
                    meta.bindGroupId,
                    bg,
                    extBgDesc,
                    cmd.offsets || null,
                    isAlreadyRemapped,
                    renderStateExt,
                    (ctl) => {
                      ranDirectly = true;
                      cmd.run(ctl);
                    },
                    passControl,
                    cmd
                  );
                  if (ranDirectly && !cmd.bindGroup) {
                    processor._invalidateActivePassBindGroup(meta.groupIndex);
                  }
                  if (!bgRes.isNoop) {
                    const effectiveBg = bgRes.unbound ? null : bgRes.remappedBg || bg;
                    const isOverLimitBg = Boolean(
                      bgRes.overLimits ||
                        (!effectiveBg &&
                          !bgRes.unbound &&
                          ((bgMeta && bgMeta.overLimits === true) ||
                            (extBgDesc && extBgDesc.overLimits === true)))
                    );
                    processor._bindPresentBindGroup(
                      meta.groupIndex,
                      meta.bindGroupId,
                      isOverLimitBg || bgRes.unbound ? null : effectiveBg || SENTINEL_BOUND_BIND_GROUP,
                      isOverLimitBg ? bgMeta || OVER_LIMIT_BG_META : bgMeta
                    );
                  }
                } else {
                  cmd.run(passControl);
                }
              } catch (err) {
                processor._recordOpValidationError(
                  meta && meta.kind ? meta.kind : 'RenderStatePassCommand',
                  err
                );
              }
              continue;
            }

            if (!inSwapchainRenderPass) {
              if (cmd.type === 'setPipeline') {
                if (ps.activePassKind === 'compute') {
                  processor._endPresentActivePass();
                }
                pendingPrePassPipelineId = cmd.pipelineId;
                pendingPrePassPipeline = cmd.pipeline || null;
                ps.activePipelineId = cmd.pipelineId;
                ps.activePipelineMeta = processor._pipelineMeta.get(cmd.pipelineId) || null;
                ps.activePipeline = null;
                ps.specializedActiveKey = null;
                ps.autoLayoutBoundGroupsMask = 0;
                ps.activePipelinePassPending = false;
                ps.activePipelinePassIncompatible = false;
                ps.activePipelinePassFormatsChecked = null;
                continue;
              }
              if (cmd.type === 'setVertexBuffer') {
                const buffer = processor.buffers.get(cmd.bufferId);
                if (buffer) {
                  processor._bindPresentVertexBuffer(cmd.slot, cmd.bufferId, buffer, cmd.offset);
                  if (cmd.slot >= 0 && cmd.slot < 8) {
                    const slot = this._coalescePrePassVbs[cmd.slot];
                    slot.valid = true;
                    slot.bufferId = cmd.bufferId;
                    slot.offset = cmd.offset;
                    slot.size = cmd.size;
                    hasPrePassState = true;
                  }
                }
                continue;
              }
              if (cmd.type === 'setIndexBuffer') {
                const buffer = processor.buffers.get(cmd.bufferId);
                if (buffer) {
                  const ib = this._coalescePrePassIb;
                  ib.valid = true;
                  ib.bufferId = cmd.bufferId;
                  ib.indexFormat = cmd.indexFormat;
                  ib.offset = cmd.offset;
                  ib.size = cmd.size;
                  hasPrePassState = true;
                }
                continue;
              }
              if (cmd.type === 'setViewport') {
                const vp = this._coalescePrePassViewport;
                vp.valid = true;
                vp.x = cmd.x;
                vp.y = cmd.y;
                vp.width = cmd.width;
                vp.height = cmd.height;
                vp.minDepth = cmd.minDepth;
                vp.maxDepth = cmd.maxDepth;
                hasPrePassState = true;
                continue;
              }
              if (cmd.type === 'setScissorRect') {
                const sc = this._coalescePrePassScissor;
                sc.valid = true;
                sc.x = cmd.x;
                sc.y = cmd.y;
                sc.width = cmd.width;
                sc.height = cmd.height;
                hasPrePassState = true;
                continue;
              }
              if (
                cmd.type === 'draw' ||
                cmd.type === 'drawIndexed' ||
                cmd.type === 'drawIndirect' ||
                cmd.type === 'drawIndexedIndirect'
              ) {
                if (hasPrePassState) {
                  this._clearCoalescePrePassState();
                  hasPrePassState = false;
                }
                continue;
              }
              if (typeof cmd.run === 'function') {
                const meta = cmd._wgpuMeta || null;
                if (meta && meta.kind === 'setBindGroup2' && meta.groupIndex >= 0 && meta.groupIndex < 4) {
                  if (!cmd._isNoopBindGroup) {
                    const preBg = cmd.bindGroup || processor.bindGroups.get(meta.bindGroupId) || null;
                    const preBgDesc =
                      cmd.bindGroupDesc ||
                      (renderStateExt && renderStateExt.bindGroupDescriptors
                        ? renderStateExt.bindGroupDescriptors.get(meta.bindGroupId) || null
                        : null);
                    this._recordActiveGroupSlot(
                      processor,
                      meta.groupIndex,
                      meta.bindGroupId,
                      preBg,
                      preBgDesc,
                      cmd.offsets || null,
                      SKIP_TELEMETRY_SANITIZE_OPTS
                    );
                  }
                  const slot = this._coalescePrePassBgs[meta.groupIndex];
                  slot.kind = 2;
                  slot.groupIndex = meta.groupIndex;
                  slot.bindGroupId = meta.bindGroupId;
                  slot.bindGroup = null;
                  slot.dynamicOffsets = null;
                  slot.cmd = cmd;
                  hasPrePassState = true;
                } else if (!meta && cmd.type === 'renderState' && this._coalescePrePassRunCmds.length < 16) {
                  this._coalescePrePassRunCmds.push(cmd);
                  hasPrePassState = true;
                }
              }
            }
          }

          ps.allowMidFrameSubmitSplit = false;
          processor._endPresentActivePass();
          const finalEncoder = ps.encoder || encoder;
          passControl.encoder = null;
          ps.encoder = null;

          let timerResolved = false;
          if (ps.timerSupported && typeof processor.passTimer.resolveFrame === 'function') {
            timerResolved = Boolean(processor.passTimer.resolveFrame(finalEncoder));
          }
          const cb = finalEncoder ? finalEncoder.finish() : null;
          if (cb && processor.device.queue && typeof processor.device.queue.submit === 'function') {
            const submitStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
            if (processor._gpuBreadcrumbs) processor._gpuBreadcrumbs.markPassSubmit('present');
            processor.device.queue.submit([cb]);
            if (processor._gpuStallWarnMs > 0) {
              processor._maybeWarnGpuStall(
                'queue.submit',
                submitStartMs,
                null,
                processor._frameDrawsThisFrame,
                processor._computeDispatchCount
              );
            }
            if (
              timerResolved &&
              processor.passTimer &&
              typeof processor.passTimer.flushReadbacks === 'function'
            ) {
              const rp = Promise.resolve(processor.passTimer.flushReadbacks()).then(
                (results) => {
                  if (Array.isArray(results) && results.length > 0 && !processor._destroyed) {
                    const latest = results[results.length - 1];
                    if (latest) processor._lastPassTimings = latest;
                    return latest || null;
                  }
                  return null;
                },
                () => null
              );
              processor._pendingTimerReadbacks.add(rp);
              rp.finally(() => {
                processor._pendingTimerReadbacks.delete(rp);
              });
            }
          }
        } catch (err) {
          processor._notePresentSubmitFailure(err);
        } finally {
          const ps = processor._presentState;
          const passControl = processor._passControl;
          if (ps) {
            ps.allowMidFrameSubmitSplit = false;
          }
          if (ps && (ps.activePass || ps.activePassKind !== null)) {
            processor._endPresentActivePass();
          } else {
            processor._clearPresentPassBindings();
          }
          if (ps) {
            ps.encoder = null;
            ps.activeSwapchain = null;
            ps.swapchainTexture = null;
            ps.swapchainView = null;
            ps.activePass = null;
            ps.activePassKind = null;
            ps.cachedFrameSummary = null;
          }
          if (passControl) {
            passControl.encoder = null;
            passControl.swapchainTexture = null;
            passControl.swapchainView = null;
          }
          this._inCoalescedPresent = false;
          this._clearCoalescePrePassState();
        }
      }

      if (processor._deferredGpuDestroys.length > 0) {
        processor._drainDeferredGpuDestroys(null, DRAIN_DEFERRED_OPTS_DEFERRED);
      }
      processor._resetFrameState();
      processor._coalescedPresents += 1;
      processor._pumpPrewarmBridge();
    }

    executeCommandView(
      processor,
      view,
      startOffset,
      endOffset,
      coalescePresents = false,
      deferFinalPresent = false,
      preScannedPresents = null
    ) {
      if (processor._deviceRecovering) {
        // W100: drop submissions for the lost device while recovery is in flight.
        processor._droppedWhileRecoveringCount += 1;
        // W104 / W346: resources the guest creates meanwhile are still recorded for replay
        // only when resource replay is enabled.
        if (view && processor._resourceReplayEnabled && !processor._replayingResources) {
          processor._recordReplayPacketsFrom(view, startOffset, endOffset);
        }
        return 0;
      }

      let offset = startOffset;
      let presents = 0;

      let lastPresentOffset = -1;
      let shouldCoalesceIntermediate = false;
      if (deferFinalPresent || coalescePresents) {
        const scan =
          preScannedPresents !== null
            ? preScannedPresents
            : processor._scanCommandViewPresents(view, startOffset, endOffset);
        if (deferFinalPresent) {
          shouldCoalesceIntermediate = scan.count >= 1;
          lastPresentOffset = -1;
        } else if (scan.count > 1) {
          shouldCoalesceIntermediate = true;
          lastPresentOffset = scan.lastOffset;
        }
      }

      const prevPendingHints = processor._pendingCommandStreamShaderProfiles;
      const prevPendingView = processor._pendingCommandStreamView;
      const prevPendingStart = processor._pendingCommandStreamStartOffset;
      const prevPendingEnd = processor._pendingCommandStreamEndOffset;
      const prevPendingScanned = processor._pendingCommandStreamScanned;
      // W346: Defer fallback profile lookahead scanning until a CreateShaderModule packet
      // actually misses the WGSL pack; steady-state & pack-backed submissions walk once.
      processor._pendingCommandStreamShaderProfiles = null;
      processor._pendingCommandStreamView = view;
      processor._pendingCommandStreamStartOffset = startOffset;
      processor._pendingCommandStreamEndOffset = endOffset;
      processor._pendingCommandStreamScanned = false;
      const profileOps = processor._stallProfileActive === true;
      let detailedTiming = profileOps && processor._stallProfileDetailed === true;
      try {
        while (offset + 8 <= endOffset) {
          const opcode = view.getUint16(offset, true);
          const payloadBytes = view.getUint32(offset + 4, true);
          const payloadOffset = offset + 8;
          if (payloadOffset + payloadBytes > endOffset) {
            processor._recordOpValidationError(
              'CommandStream',
              `truncated packet ${opcodeLabel(opcode)} (need ${payloadBytes}B, remaining ${endOffset - payloadOffset}B)`
            );
            break;
          }

          const totalPktBytes = 8 + payloadBytes;
          processor._packetCount += 1;
          processor._bytesProcessed += totalPktBytes;

          const slot = opcode <= 63 ? opcode : 64;
          if (profileOps) {
            processor._stallBatchPackets += 1;
            processor._stallBatchBytes += totalPktBytes;
            processor._stallOpCount[slot] += 1;
            processor._stallOpBytes[slot] += totalPktBytes;
            if (!detailedTiming && (processor._stallBatchPackets & 127) === 0) {
              if (processor._getNowMs() - processor._stallExecStartMs >= 250) {
                detailedTiming = true;
                processor._stallProfileDetailed = true;
              }
            }
          }

          const tPktStart = detailedTiming ? processor._getNowMs() : 0;
          if (processor._resourceReplayEnabled && !processor._replayingResources) {
            const replayKind = opcode < 64 ? REPLAY_OPCODE_MASK[opcode] : 0;
            if (replayKind === 1 || (replayKind === 2 && processor._shadowBufferReplayEnabled)) {
              processor._recordReplayPacket(opcode, view, payloadOffset, payloadBytes);
            }
          }
          if (
            opcode === OPCODES.PRESENT &&
            shouldCoalesceIntermediate &&
            (deferFinalPresent || offset < lastPresentOffset) &&
            (!Array.isArray(processor._recordedReadbacks) || processor._recordedReadbacks.length === 0)
          ) {
            processor._coalesceIntermediatePresent();
          } else {
            presents += processor._dispatchPacket(opcode, view, payloadOffset, payloadBytes);
          }
          if (detailedTiming) {
            const tPktEnd = processor._getNowMs();
            const opDur = tPktEnd - tPktStart;
            processor._stallOpMs[slot] += opDur;
            if (opDur > processor._stallOpMaxMs[slot]) {
              processor._stallOpMaxMs[slot] = opDur;
            }
            if (opDur > processor._gpuStallWarnMs && processor._stallSlowPacketLogs < 10) {
              processor._stallSlowPacketLogs += 1;
              const resId = payloadBytes >= 4 ? view.getUint32(payloadOffset, true) : 0;
              let extra = '';
              if (opcode === OPCODES.WRITE_TEXTURE && payloadBytes >= 48) {
                const wtW = view.getUint32(payloadOffset + 20, true);
                const wtH = view.getUint32(payloadOffset + 24, true);
                const wtD = view.getUint32(payloadOffset + 28, true);
                const wtBpr = view.getUint32(payloadOffset + 32, true);
                const wtRpi = view.getUint32(payloadOffset + 36, true);
                const wtLen = view.getUint32(payloadOffset + 40, true);
                const tMeta = processor._textureMeta.get(resId);
                const fmt = tMeta ? tMeta.format : '?';
                const aPipe = processor.asyncPipelineCache;
                const pIn = aPipe && typeof aPipe._inFlight === 'number' ? aPipe._inFlight : 0;
                const pQ = aPipe && Array.isArray(aPipe._queue) ? aPipe._queue.length : 0;
                extra = ` tex=${wtW}x${wtH}x${wtD} fmt=${fmt} bpr=${wtBpr} rpi=${wtRpi} dataLen=${wtLen} pipeInFlight=${pIn} pipeQ=${pQ} shActive=${processor._activeRangedShaderCompiles} shQ=${processor._rangedShaderCompileQueue.length}`;
              }
              processor._logDiagnostic(
                'warn',
                `[wgpu_worker] slow packet: op=${opcodeLabel(opcode)} durMs=${Math.round(opDur)} payloadBytes=${payloadBytes} id=${resId} pktIdx=${processor._stallBatchPackets} frame=${processor.frameCount}${extra}`
              );
            }
            if (tPktEnd - processor._stallLastProgressMs >= Math.max(5000, processor._gpuStallWarnMs * 5)) {
              processor._stallLastProgressMs = tPktEnd;
              processor._logDiagnostic(
                'warn',
                `[wgpu_worker] GPU stall progress: elapsedMs=${Math.round(tPktEnd - processor._stallExecStartMs)} offset=${offset}/${endOffset} curOp=${opcodeLabel(opcode)} ${processor._formatStallProfileSummary()}`
              );
            }
          }

          offset = payloadOffset + payloadBytes;
          if (processor._deviceRecovering) {
            // W100: device loss detected mid-buffer; skip the remaining packets cleanly.
            // W104 / W346: still record the skipped resource packets when replay is enabled.
            if (processor._resourceReplayEnabled && !processor._replayingResources) {
              processor._recordReplayPacketsFrom(view, offset, endOffset);
            }
            break;
          }
        }
      } finally {
        processor._pendingCommandStreamShaderProfiles = prevPendingHints;
        processor._pendingCommandStreamView = prevPendingView;
        processor._pendingCommandStreamStartOffset = prevPendingStart;
        processor._pendingCommandStreamEndOffset = prevPendingEnd;
        processor._pendingCommandStreamScanned = prevPendingScanned;
      }
      if (processor._readbackFlushWanted) {
        processor._flushReadbacksNow();
      }

      return presents;
    }

    resolveCommandInputSlice(processor, input, byteLengthOpt, out = null) {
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
        const view = processor._getCachedDataView(input);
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
        const view = processor._getCachedDataView(input.buffer);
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

    executeCommandBuffer(processor, input, options = null) {
      const reuseResult = Boolean(options && options.reuseResult === true);
      if (processor._destroyed || !processor.device || !processor.ctx) {
        if (reuseResult) {
          const out = processor._executeResultScratch;
          out.frameCount = processor.frameCount;
          out.presents = 0;
          return out;
        }
        return { frameCount: processor.frameCount, presents: 0 };
      }
      let view;
      let startOffset = 0;
      let endOffset = 0;
      if (input instanceof DataView) {
        view = input;
        startOffset = 0;
        endOffset = input.byteLength;
      } else if (
        input instanceof ArrayBuffer ||
        (typeof SharedArrayBuffer !== 'undefined' && input instanceof SharedArrayBuffer)
      ) {
        view = processor._getCachedDataView(input);
        startOffset = 0;
        const optLen =
          options && typeof options.byteLength === 'number' ? options.byteLength : -1;
        endOffset =
          optLen >= 0 && optLen <= input.byteLength && Number.isInteger(optLen)
            ? optLen
            : input.byteLength;
      } else if (ArrayBuffer.isView(input)) {
        view = processor._getCachedDataView(input.buffer);
        startOffset = input.byteOffset;
        endOffset = startOffset + input.byteLength;
      } else if (processor._deviceRecovering) {
        view = null;
      } else {
        throw new TypeError(
          'WgpuCommandProcessor.executeCommandBuffer expects an ArrayBuffer, SharedArrayBuffer, or ArrayBufferView'
        );
      }

      const deferFinalPresent = Boolean(options && options.deferFinalPresent === true);
      let coalescePresents = false;
      let preScannedPresents = null;
      if (options && typeof options.coalescePresents === 'boolean') {
        coalescePresents = options.coalescePresents;
      } else if (options && typeof options.coalescePresent === 'boolean') {
        coalescePresents = options.coalescePresent;
      } else if (!deferFinalPresent && processor._coalescePresentsEnabled && view && endOffset - startOffset >= 24) {
        // Coalesce stall backlogs of >= 3 Presents packed into a single buffer while keeping
        // explicit 2-frame command-buffer unit tests intact.
        preScannedPresents = processor._scanCommandViewPresents(view, startOffset, endOffset);
        if (preScannedPresents.count >= 3) {
          coalescePresents = true;
        }
      }

      const execStartMs = processor._gpuStallWarnMs > 0 ? processor._getNowMs() : 0;
      const drawsBefore = processor._drawCallCount;
      const dispatchesBefore = processor._computeDispatchCount;
      const prevProfileActive = processor._stallProfileActive;
      const prevProfileDetailed = processor._stallProfileDetailed;
      const shouldProfileStall = processor._gpuStallWarnMs > 0 && !prevProfileActive;
      if (shouldProfileStall) {
        processor._resetStallProfileScratch();
        processor._stallProfileActive = true;
        // Never force per-packet performance.now() eagerly on >= 512 KiB Bink/render batches;
        // rely on lazy slow-batch promotion (>= 250 ms elapsed) inside executeCommandView.
        processor._stallProfileDetailed = false;
        processor._stallExecStartMs = execStartMs;
        processor._stallLastProgressMs = execStartMs;
      }
      let presents = 0;
      try {
        presents = processor._executeCommandView(
          view,
          startOffset,
          endOffset,
          coalescePresents,
          deferFinalPresent,
          preScannedPresents
        );
      } finally {
        processor._stallProfileActive = prevProfileActive;
        processor._stallProfileDetailed = prevProfileDetailed;
      }
      if (processor._gpuStallWarnMs > 0) {
        const execElapsedMs = processor._getNowMs() - execStartMs;
        if (execElapsedMs > processor._gpuStallWarnMs) {
          const detail = shouldProfileStall ? processor._formatStallProfileSummary() : null;
          processor._maybeWarnGpuStall(
            'executeCommandBuffer',
            execStartMs,
            null,
            processor._drawCallCount - drawsBefore,
            processor._computeDispatchCount - dispatchesBefore,
            detail
          );
        }
      }
      if (reuseResult) {
        const out = processor._executeResultScratch;
        out.frameCount = processor.frameCount;
        out.presents = presents;
        return out;
      }
      return { frameCount: processor.frameCount, presents };
    }

    /**
     * Wave-4 (#663): Execute a backlog of queued command batches in order while coalescing all
     * redundant intermediate Presents across the queue into at most one final swapchain Present.
     * All non-Present resource/state commands from every batch execute in exact order.
     */
    executeCommandBatches(processor, batches, options = null) {
      if (processor._destroyed || !processor.device || !processor.ctx || !Array.isArray(batches) || batches.length === 0) {
        return { frameCount: processor.frameCount, presents: 0, coalescedPresents: 0 };
      }
      const coalesce =
        options && typeof options.coalescePresents === 'boolean'
          ? options.coalescePresents
          : processor._coalescePresentsEnabled !== false;
      const beforeCoalesced = processor._coalescedPresents;

      const batchCount = batches.length;
      const pool = this._batchSlicePool;
      const slices = batchCount <= MAX_BATCH_SLICE_POOL_SIZE ? pool : new Array(batchCount);
      while (pool.length < Math.min(batchCount, MAX_BATCH_SLICE_POOL_SIZE)) {
        pool.push({ view: null, startOffset: 0, endOffset: 0 });
      }
      const useOwnResolver =
        processor._resolveCommandInputSlice ===
        (this._processorProto
          ? this._processorProto._resolveCommandInputSlice
          : Object.getPrototypeOf(processor)._resolveCommandInputSlice);
      let lastPresentBatchIdx = -1;
      let totalPresents = 0;
      try {
        for (let i = 0; i < batchCount; i += 1) {
          const item = batches[i];
          const raw =
            item && typeof item === 'object' && !(item instanceof ArrayBuffer) && !ArrayBuffer.isView(item)
              ? item.cmdBuffer || item.buffer || item.commands || item.data || null
              : item;
          const byteLen =
            item && typeof item === 'object' && typeof item.byteLength === 'number'
              ? item.byteLength
              : -1;
          let resolved = null;
          if (raw) {
            if (useOwnResolver && i < pool.length) {
              resolved = this.resolveCommandInputSlice(processor, raw, byteLen, pool[i]);
              if (!resolved) {
                pool[i].view = null;
              }
            } else {
              resolved = processor._resolveCommandInputSlice(raw, byteLen);
              if (slices === pool) {
                if (resolved) {
                  pool[i].view = resolved.view;
                  pool[i].startOffset = resolved.startOffset;
                  pool[i].endOffset = resolved.endOffset;
                  resolved = pool[i];
                } else {
                  pool[i].view = null;
                }
              } else {
                slices[i] = resolved;
              }
            }
          } else if (slices === pool) {
            pool[i].view = null;
          } else {
            slices[i] = null;
          }
          if (coalesce && resolved && resolved.view) {
            const scan = processor._scanCommandViewPresents(
              resolved.view,
              resolved.startOffset,
              resolved.endOffset
            );
            if (scan.count > 0) {
              lastPresentBatchIdx = i;
            }
          }
        }

        for (let i = 0; i < batchCount; i += 1) {
          const s = slices[i];
          if (!s || !s.view) {
            continue;
          }
          const deferFinal = coalesce && lastPresentBatchIdx >= 0 && i < lastPresentBatchIdx;
          const coalesceInternal = coalesce && lastPresentBatchIdx >= 0 && i <= lastPresentBatchIdx;
          totalPresents += processor._executeCommandView(
            s.view,
            s.startOffset,
            s.endOffset,
            coalesceInternal,
            deferFinal
          );
        }
      } finally {
        const clearLimit = Math.min(batchCount, pool.length);
        for (let i = 0; i < clearLimit; i += 1) {
          pool[i].view = null;
        }
      }

      return {
        frameCount: processor.frameCount,
        presents: totalPresents,
        coalescedPresents: Math.max(0, processor._coalescedPresents - beforeCoalesced),
      };
    }

    /**
     * #2419: a WriteBuffer is applied when its packet arrives, ahead of the passes queued before it.
     * The runtime emits a submit split between command lists whose root-constant ring writes would
     * reuse an offset inside one span (runtime/gpu/ring_span_guard.h): submit the queued passes
     * now, without presenting, so the writes that follow land after them.
     */
    submitSplit(processor) {
      this._submitSplits += 1;
      if (processor._destroyed || !processor.device || !processor.ctx || processor._deviceRecovering) return;
      if (!processor._passCommands || processor._passCommands.length === 0) return;
      try {
        processor._flushPresent({ readbackOnly: true });
      } finally {
        processor._clearPassCommands();
      }
      this._submitSplitFlushes += 1;
    }

    /**
     * Dispatch one packet of a command stream. Returns the number of presents (0 or 1).
     */
    dispatchPacket(processor, opcode, view, payloadOffset, payloadBytes) {
      switch (opcode) {
        case OPCODES.NOP:
          break;
        case OPCODES.BEGIN_FRAME:
          if (processor._pendingEncoder && processor._frameBegunForIndex === -1) {
            processor._flushPendingUploads(true);
          }
          processor._resetFrameState();
          if (processor._frameBegunForIndex === processor.frameCount) {
            if (processor.drawExecutor && typeof processor.drawExecutor.beginFrame === 'function') {
              processor.drawExecutor.beginFrame();
            }
          } else {
            processor._ensureFrameBegun();
          }
          break;
        case OPCODES.CLEAR_COLOR:
          if (payloadBytes >= 16) {
            const r = view.getFloat32(payloadOffset, true);
            const g = view.getFloat32(payloadOffset + 4, true);
            const b = view.getFloat32(payloadOffset + 8, true);
            const a = view.getFloat32(payloadOffset + 12, true);
            if (
              r === DEFAULT_CLEAR_COLOR.r &&
              g === DEFAULT_CLEAR_COLOR.g &&
              b === DEFAULT_CLEAR_COLOR.b &&
              a === DEFAULT_CLEAR_COLOR.a
            ) {
              processor._clearColor = DEFAULT_CLEAR_COLOR;
            } else if (
              processor._lastCustomClearColor !== null &&
              r === processor._lastCustomClearColor.r &&
              g === processor._lastCustomClearColor.g &&
              b === processor._lastCustomClearColor.b &&
              a === processor._lastCustomClearColor.a
            ) {
              processor._clearColor = processor._lastCustomClearColor;
            } else {
              processor._lastCustomClearColor = Object.freeze({ r, g, b, a });
              processor._clearColor = processor._lastCustomClearColor;
            }
          } else {
            processor._recordOpValidationError('ClearColor', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.CREATE_BUFFER:
          if (payloadBytes >= 16) {
            processor._handleCreateBuffer(view, payloadOffset);
          } else {
            processor._recordOpValidationError('CreateBuffer', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.WRITE_BUFFER:
          if (payloadBytes >= 16) {
            processor._handleWriteBuffer(view, payloadOffset, payloadBytes);
          } else {
            processor._recordOpValidationError('WriteBuffer', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.CREATE_SHADER_MODULE:
          if (payloadBytes >= 16) {
            processor._handleCreateShaderModule(view, payloadOffset, payloadBytes);
          } else {
            processor._recordOpValidationError(
              'CreateShaderModule',
              `truncated payload (${payloadBytes}B < 16B)`
            );
          }
          break;
        case OPCODES.CREATE_RENDER_PIPELINE:
          if (payloadBytes >= 24) {
            processor._handleCreateRenderPipeline(view, payloadOffset);
          } else {
            processor._recordOpValidationError(
              'CreateRenderPipeline',
              `truncated payload (${payloadBytes}B < 24B)`
            );
          }
          break;
        case OPCODES.SET_PIPELINE:
          if (payloadBytes >= 4) {
            const pipelineId = view.getUint32(payloadOffset, true);
            const cmd = processor._acquirePassCommand('setPipeline');
            cmd.pipelineId = pipelineId;
            cmd.pipeline = processor.pipelines.get(pipelineId) || null;
            if (!cmd.pipeline && processor.isAsyncPipelinePending(pipelineId)) {
              this._promotePendingAsyncPipeline(processor, pipelineId, 'render');
            }
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('SetPipeline', `truncated payload (${payloadBytes}B < 4B)`);
          }
          break;
        case OPCODES.SET_VERTEX_BUFFER:
          if (payloadBytes >= 16) {
            const cmd = processor._acquirePassCommand('setVertexBuffer');
            cmd.slot = view.getUint32(payloadOffset, true);
            cmd.bufferId = view.getUint32(payloadOffset + 4, true);
            cmd.offset = readUint64AsNumber(view, payloadOffset + 8);
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('SetVertexBuffer', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.DRAW:
          if (payloadBytes >= 16) {
            const cmd = processor._acquirePassCommand('draw');
            cmd.vertexCount = view.getUint32(payloadOffset, true);
            cmd.instanceCount = view.getUint32(payloadOffset + 4, true);
            cmd.firstVertex = view.getUint32(payloadOffset + 8, true);
            cmd.firstInstance = view.getUint32(payloadOffset + 12, true);
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('Draw', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.PRESENT:
          processor._flushPresent();
          return 1;
        case OPCODES.DESTROY_RESOURCE:
          if (payloadBytes >= 4) {
            processor._handleDestroyResource(view.getUint32(payloadOffset, true));
          }
          break;
        case OPCODES.CREATE_TEXTURE:
          if (payloadBytes >= 32) {
            processor._handleCreateTexture(view, payloadOffset);
            if (processor._handleCreateTexture !== (this._processorProto ? this._processorProto._handleCreateTexture : Object.getPrototypeOf(processor)._handleCreateTexture)) {
              const texId = view.getUint32(payloadOffset, true);
              processor._reconcileTrackedTextureAfterExternalCreate(texId, view, payloadOffset, false);
            }
          } else {
            processor._recordOpValidationError('CreateTexture', `truncated payload (${payloadBytes}B < 32B)`);
          }
          break;
        case OPCODES.CREATE_TEXTURE2:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 40) {
            processor._handleCreateTexture2(view, payloadOffset);
          } else {
            processor._recordOpValidationError('CreateTexture2', `truncated payload (${payloadBytes}B < 40B)`);
          }
          break;
        case OPCODES.WRITE_TEXTURE:
          if (payloadBytes >= 48) {
            processor._handleWriteTexture(view, payloadOffset, payloadBytes);
          } else {
            processor._recordOpValidationError('WriteTexture', `truncated payload (${payloadBytes}B < 48B)`);
          }
          break;
        case OPCODE_COPY_TEXTURE:
          if (payloadBytes >= COPY_TEXTURE_PAYLOAD_BYTES) {
            if (processor.extension) {
              const handled = processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
              if (!handled) {
                processor._handleCopyTexture(view, payloadOffset);
              }
            } else {
              processor._handleCopyTexture(view, payloadOffset);
            }
          } else {
            processor._recordOpValidationError(
              'CopyTexture',
              `truncated payload (${payloadBytes}B < ${COPY_TEXTURE_PAYLOAD_BYTES}B)`
            );
          }
          break;
        case OPCODE_CLEAR_TEXTURE:
          if (payloadBytes >= CLEAR_TEXTURE_PAYLOAD_BYTES) {
            if (processor.extension) {
              const handled = processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
              if (!handled) {
                processor._handleClearTexture(view, payloadOffset);
              }
            } else {
              processor._handleClearTexture(view, payloadOffset);
            }
          } else {
            processor._recordOpValidationError(
              'ClearTexture',
              `truncated payload (${payloadBytes}B < ${CLEAR_TEXTURE_PAYLOAD_BYTES}B)`
            );
          }
          break;
        case OPCODES.CREATE_SAMPLER:
          if (payloadBytes >= 32) {
            processor._handleCreateSampler(view, payloadOffset);
          } else {
            processor._recordOpValidationError('CreateSampler', `truncated payload (${payloadBytes}B < 32B)`);
          }
          break;
        case OPCODES.CREATE_BIND_GROUP:
          if (payloadBytes >= 16) {
            processor._handleCreateBindGroup(view, payloadOffset, payloadBytes);
          } else {
            processor._recordOpValidationError(
              'CreateBindGroup',
              `truncated payload (${payloadBytes}B < 16B)`
            );
          }
          break;
        case OPCODES.SET_BIND_GROUP:
          if (payloadBytes >= 8) {
            const groupIndex = view.getUint32(payloadOffset, true);
            const bindGroupId = view.getUint32(payloadOffset + 4, true);
            processor._touchReplayBindGroup(bindGroupId);
            const cmd = processor._acquirePassCommand('setBindGroup');
            cmd.groupIndex = groupIndex;
            cmd.bindGroupId = bindGroupId;
            cmd.bindGroup = processor.bindGroups.get(bindGroupId) || null;
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('SetBindGroup', `truncated payload (${payloadBytes}B < 8B)`);
          }
          break;
        case OPCODES.SET_INDEX_BUFFER:
          if (payloadBytes >= 16) {
            const formatCode = view.getUint32(payloadOffset + 4, true);
            const cmd = processor._acquirePassCommand('setIndexBuffer');
            cmd.bufferId = view.getUint32(payloadOffset, true);
            cmd.indexFormat = INDEX_FORMAT_NAMES[formatCode] || 'uint16';
            cmd.offset = readUint64AsNumber(view, payloadOffset + 8);
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('SetIndexBuffer', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.DRAW_INDEXED:
          if (payloadBytes >= 20) {
            const cmd = processor._acquirePassCommand('drawIndexed');
            cmd.indexCount = view.getUint32(payloadOffset, true);
            cmd.instanceCount = view.getUint32(payloadOffset + 4, true);
            cmd.firstIndex = view.getUint32(payloadOffset + 8, true);
            cmd.baseVertex = view.getInt32(payloadOffset + 12, true);
            cmd.firstInstance = view.getUint32(payloadOffset + 16, true);
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('DrawIndexed', `truncated payload (${payloadBytes}B < 20B)`);
          }
          break;
        case OPCODES.CREATE_COMPUTE_PIPELINE:
          if (payloadBytes >= 16) {
            const cpId = view.getUint32(payloadOffset, true);
            const csShaderId = view.getUint32(payloadOffset + 4, true);
            const pendingRanged = processor._registerPendingRangedPipeline(
              cpId,
              'compute',
              OPCODES.CREATE_COMPUTE_PIPELINE,
              [csShaderId],
              view,
              payloadOffset,
              16
            );
            if (!pendingRanged.deferredOnly) {
              processor._handleCreateComputePipeline(view, payloadOffset);
            }
          } else {
            processor._recordOpValidationError(
              'CreateComputePipeline',
              `truncated payload (${payloadBytes}B < 16B)`
            );
          }
          break;
        case OPCODES.SET_COMPUTE_PIPELINE:
          if (payloadBytes >= 4) {
            const pipelineId = view.getUint32(payloadOffset, true);
            const cmd = processor._acquirePassCommand('setComputePipeline');
            cmd.pipelineId = pipelineId;
            if (
              !processor.computePipelines.has(pipelineId) &&
              processor.isAsyncPipelinePending(pipelineId)
            ) {
              this._promotePendingAsyncPipeline(processor, pipelineId, 'compute');
            }
            processor._passCommands.push(cmd);
          }
          break;
        case OPCODES.READBACK_BUFFER:
        case OPCODES.READBACK_TEXTURE:
          processor._handleReadback(opcode, view, payloadOffset, payloadBytes);
          break;
        case OPCODES.DISPATCH_COMPUTE:
          if (payloadBytes >= 12) {
            const cmd = processor._acquirePassCommand('dispatchCompute');
            cmd.workgroupX = view.getUint32(payloadOffset, true);
            cmd.workgroupY = view.getUint32(payloadOffset + 4, true);
            cmd.workgroupZ = view.getUint32(payloadOffset + 8, true);
            processor._passCommands.push(cmd);
          }
          break;
        case OPCODES.DRAW_INDIRECT:
        case OPCODES.DRAW_INDEXED_INDIRECT:
        case OPCODES.DISPATCH_INDIRECT:
          // G66 ExecuteIndirect: GpuIndirectPayload { u32 buffer_id, u32 reserved, u64 offset }.
          if (payloadBytes >= 16) {
            const cmd = processor._acquirePassCommand(
              opcode === OPCODES.DRAW_INDIRECT
                ? 'drawIndirect'
                : opcode === OPCODES.DRAW_INDEXED_INDIRECT
                  ? 'drawIndexedIndirect'
                  : 'dispatchIndirect'
            );
            cmd.bufferId = view.getUint32(payloadOffset, true);
            cmd.offset = readUint64AsNumber(view, payloadOffset + 8);
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError(OPCODE_NAMES[opcode], `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.SET_VIEWPORT:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 24) {
            const cmd = processor._acquirePassCommand('setViewport');
            cmd.x = view.getFloat32(payloadOffset, true);
            cmd.y = view.getFloat32(payloadOffset + 4, true);
            cmd.width = view.getFloat32(payloadOffset + 8, true);
            cmd.height = view.getFloat32(payloadOffset + 12, true);
            cmd.minDepth = view.getFloat32(payloadOffset + 16, true);
            cmd.maxDepth = view.getFloat32(payloadOffset + 20, true);
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('SetViewport', `truncated payload (${payloadBytes}B < 24B)`);
          }
          break;
        case OPCODES.SET_SCISSOR_RECT:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 16) {
            const cmd = processor._acquirePassCommand('setScissorRect');
            cmd.x = view.getUint32(payloadOffset, true);
            cmd.y = view.getUint32(payloadOffset + 4, true);
            cmd.width = view.getUint32(payloadOffset + 8, true);
            cmd.height = view.getUint32(payloadOffset + 12, true);
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('SetScissorRect', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.SET_BLEND_CONSTANT:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 16) {
            const rawR = view.getFloat32(payloadOffset, true);
            const rawG = view.getFloat32(payloadOffset + 4, true);
            const rawB = view.getFloat32(payloadOffset + 8, true);
            const rawA = view.getFloat32(payloadOffset + 12, true);
            const cmd = processor._acquirePassCommand('setBlendConstant');
            cmd.r = Number.isFinite(rawR) ? rawR || 0 : 0;
            cmd.g = Number.isFinite(rawG) ? rawG || 0 : 0;
            cmd.b = Number.isFinite(rawB) ? rawB || 0 : 0;
            cmd.a = Number.isFinite(rawA) ? rawA || 0 : 0;
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('SetBlendConstant', `truncated payload (${payloadBytes}B < 16B)`);
          }
          break;
        case OPCODES.SET_STENCIL_REFERENCE:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          } else if (payloadBytes >= 4) {
            const cmd = processor._acquirePassCommand('setStencilReference');
            cmd.reference = view.getUint32(payloadOffset, true);
            processor._passCommands.push(cmd);
          } else {
            processor._recordOpValidationError('SetStencilReference', `truncated payload (${payloadBytes}B < 4B)`);
          }
          break;
        case OPCODE_SUBMIT_SPLIT:
          this.submitSplit(processor);
          break;
        default:
          if (processor.extension) {
            processor._dispatchExtensionPacket(opcode, view, payloadOffset, payloadBytes);
          }
          break;
      }
      return 0;
    }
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
  };

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuPassDispatch = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
