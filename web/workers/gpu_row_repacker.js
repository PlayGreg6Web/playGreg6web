// Cross-GPU WebGPU compute-shader buffer row-pitch repacker (unaligned srcRowPitch -> 256B dstRowPitch).
// Replaces up to 2,160 per-row encoder.copyBufferToBuffer() commands with a single compute dispatch.
// 100% lossless bit-exact; standard WebGPU WGSL v1.0 only (zero vendor extensions; NVIDIA/AMD/Intel/Apple/WARP).
// Zero external dependencies; runs in classic Web Workers (importScripts) and Node.js CommonJS.

(function (root) {
  'use strict';

  const WEBGPU_BYTES_PER_ROW_ALIGNMENT = 256;
  const REPACK_WORKGROUP_SIZE_X = 16;
  const REPACK_WORKGROUP_SIZE_Y = 4;
  const REPACK_UNIFORM_U32_COUNT = 8;
  const REPACK_UNIFORM_BYTE_SIZE = REPACK_UNIFORM_U32_COUNT * 4; // 32 bytes (16-byte aligned)
  const DEFAULT_UNIFORM_RING_STRIDE = 256;
  const DEFAULT_UNIFORM_RING_SLOTS = 128; // 128 * 256 = 32 KiB
  const DEFAULT_MAX_WORKGROUPS_PER_DIM = 65535;
  const DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES = 64;
  const MAX_RETIRED_UNIFORM_BUFFERS = 4;

  const BUFFER_USAGE = Object.freeze({
    COPY_SRC: typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_SRC === 'number' ? GPUBufferUsage.COPY_SRC : 0x0004,
    COPY_DST: typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.COPY_DST === 'number' ? GPUBufferUsage.COPY_DST : 0x0008,
    UNIFORM: typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.UNIFORM === 'number' ? GPUBufferUsage.UNIFORM : 0x0040,
    STORAGE: typeof GPUBufferUsage !== 'undefined' && typeof GPUBufferUsage.STORAGE === 'number' ? GPUBufferUsage.STORAGE : 0x0080,
  });

  const SHADER_STAGE = Object.freeze({
    COMPUTE: typeof GPUShaderStage !== 'undefined' && typeof GPUShaderStage.COMPUTE === 'number' ? GPUShaderStage.COMPUTE : 0x0004,
  });

  const ROW_REPACK_WGSL = /* wgsl */ `
// Standard WebGPU WGSL v1.0 race-free row-pitch repacker (srcRowPitch -> 256B-aligned dstRowPitch).
// Each thread writes one 4-byte word in dstWords; trailing padding bytes are deterministically zeroed.

struct RowRepackParams {
  srcByteOffset: u32,
  dstByteOffset: u32,
  srcRowPitch: u32,
  dstRowPitch: u32,
  copyRowBytes: u32,
  totalRows: u32,
  srcByteLimit: u32,
  flags: u32,
}

@group(0) @binding(0) var<uniform> params: RowRepackParams;
@group(0) @binding(1) var<storage, read> srcWords: array<u32>;
@group(0) @binding(2) var<storage, read_write> dstWords: array<u32>;

fn readSrcByte(absOff: u32) -> u32 {
  if (absOff >= params.srcByteLimit) { return 0u; }
  let wordIdx = absOff >> 2u;
  if (wordIdx >= arrayLength(&srcWords)) { return 0u; }
  return (srcWords[wordIdx] >> ((absOff & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.y;
  let dstRowWords = params.dstRowPitch >> 2u;
  if (row >= params.totalRows || gid.x >= dstRowWords) { return; }

  let dstWordIdx = (params.dstByteOffset >> 2u) + row * dstRowWords + gid.x;
  if (dstWordIdx >= arrayLength(&dstWords)) { return; }

  let byteInRow = gid.x << 2u;
  if (byteInRow >= params.copyRowBytes) {
    dstWords[dstWordIdx] = 0u;
    return;
  }

  let absSrcByte = params.srcByteOffset + row * params.srcRowPitch + byteInRow;
  if ((params.flags & 1u) != 0u && byteInRow + 4u <= params.copyRowBytes &&
      params.srcByteLimit >= 4u && absSrcByte <= params.srcByteLimit - 4u) {
    let srcWordIdx = absSrcByte >> 2u;
    dstWords[dstWordIdx] = select(0u, srcWords[srcWordIdx], srcWordIdx < arrayLength(&srcWords));
    return;
  }

  var packed: u32 = 0u;
  let remBytes = min(4u, params.copyRowBytes - byteInRow);
  for (var b: u32 = 0u; b < remBytes; b = b + 1u) {
    packed = packed | (readSrcByte(absSrcByte + b) << (b * 8u));
  }
  dstWords[dstWordIdx] = packed;
}
`.trim();

  function buildRowRepackWgsl() {
    return ROW_REPACK_WGSL;
  }

  function alignUp(value, alignment) {
    if (!Number.isFinite(value) || value <= 0) return 0;
    if (!Number.isInteger(alignment) || alignment <= 1 || (alignment & (alignment - 1)) !== 0) {
      return Math.ceil(value);
    }
    const rem = value % alignment;
    return rem === 0 ? value : value + (alignment - rem);
  }

  function computeRowRepackDispatchGrid(dstRowPitch, totalRows) {
    const dstRowWords = dstRowPitch >>> 2;
    return {
      dstRowWords,
      workgroupsX: Math.ceil(dstRowWords / REPACK_WORKGROUP_SIZE_X),
      workgroupsY: Math.ceil(totalRows / REPACK_WORKGROUP_SIZE_Y),
    };
  }

  function hasComputeCapabilities(device) {
    return Boolean(
      device &&
        typeof device === 'object' &&
        typeof device.createShaderModule === 'function' &&
        typeof device.createBindGroupLayout === 'function' &&
        typeof device.createPipelineLayout === 'function' &&
        typeof device.createComputePipeline === 'function' &&
        typeof device.createBuffer === 'function' &&
        typeof device.createBindGroup === 'function' &&
        device.queue &&
        typeof device.queue.writeBuffer === 'function'
    );
  }

  function resolveUniformStride(device) {
    const raw =
      device && device.limits && typeof device.limits.minUniformBufferOffsetAlignment === 'number' &&
      device.limits.minUniformBufferOffsetAlignment >= 32 &&
      (device.limits.minUniformBufferOffsetAlignment & (device.limits.minUniformBufferOffsetAlignment - 1)) === 0
        ? device.limits.minUniformBufferOffsetAlignment
        : DEFAULT_UNIFORM_RING_STRIDE;
    return Math.max(DEFAULT_UNIFORM_RING_STRIDE, alignUp(REPACK_UNIFORM_BYTE_SIZE, raw));
  }

  function safeDestroy(buf) {
    if (buf && typeof buf.destroy === 'function') {
      try { buf.destroy(); } catch (_) { /* ignore cleanup error */ }
    }
  }

  function copyRowsFallback(encoder, params, out) {
    const srcBuffer = params.srcBuffer;
    const dstBuffer = params.dstBuffer;
    const srcOffset = params.srcOffset || 0;
    const dstOffset = params.dstOffset || 0;
    const srcRowPitch = params.srcRowPitch;
    const dstRowPitch = params.dstRowPitch;
    const copyRowBytes =
      Number.isInteger(params.copyRowBytes) && params.copyRowBytes > 0
        ? Math.min(srcRowPitch, params.copyRowBytes)
        : srcRowPitch;
    const totalRows = params.totalRows;

    if (
      !encoder || typeof encoder.copyBufferToBuffer !== 'function' ||
      !srcBuffer || !dstBuffer ||
      (srcOffset & 3) !== 0 || (dstOffset & 3) !== 0 ||
      (srcRowPitch & 3) !== 0 || (dstRowPitch & 3) !== 0 || (copyRowBytes & 3) !== 0
    ) {
      out.ok = false; out.usedCompute = false; out.fallback = true; out.rowCopies = 0;
      out.reason = 'copyBufferToBuffer fallback requires 4-byte aligned offsets and row pitches';
      return out;
    }

    const rawBufSize = typeof srcBuffer.size === 'number' && Number.isFinite(srcBuffer.size) && srcBuffer.size > 0
      ? srcBuffer.size : Infinity;
    const srcLimit = Number.isInteger(params.srcByteLimit) && params.srcByteLimit >= 0
      ? Math.min(rawBufSize, params.srcByteLimit) : rawBufSize;

    let rowCopies = 0;
    for (let row = 0; row < totalRows; row += 1) {
      const rowSrcOff = srcOffset + row * srcRowPitch;
      if (rowSrcOff >= srcLimit) break;
      let copySize = copyRowBytes;
      if (rowSrcOff + copySize > srcLimit) {
        copySize = Math.floor(Math.max(0, srcLimit - rowSrcOff) / 4) * 4;
      }
      if (copySize > 0) {
        encoder.copyBufferToBuffer(srcBuffer, rowSrcOff, dstBuffer, dstOffset + row * dstRowPitch, copySize);
        rowCopies += 1;
      }
    }

    out.ok = true; out.usedCompute = false; out.fallback = true;
    out.rowCopies = rowCopies; out.workgroupsX = 0; out.workgroupsY = 0;
    out.dynamicOffset = 0; out.reason = null;
    return out;
  }

  class GpuRowRepacker {
    constructor(deviceOrOptions) {
      const opts = deviceOrOptions && typeof deviceOrOptions === 'object' ? deviceOrOptions : null;
      const hasDevProp = Boolean(opts && 'device' in opts);
      const device = hasDevProp ? opts.device || null : opts;
      const maxBg = hasDevProp && Number.isInteger(opts.maxBindGroupCacheEntries) && opts.maxBindGroupCacheEntries > 0
        ? opts.maxBindGroupCacheEntries : DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES;

      this._device = device;
      this._labelPrefix = hasDevProp && typeof opts.labelPrefix === 'string' && opts.labelPrefix ? opts.labelPrefix : 'playgta6-row-repack';
      this._maxBindGroupCacheEntries = maxBg;
      this._ringSlots = hasDevProp && Number.isInteger(opts.ringSlots) && opts.ringSlots >= 1 ? opts.ringSlots : DEFAULT_UNIFORM_RING_SLOTS;
      this._ringStride = resolveUniformStride(device);
      this._destroyed = false;

      this._shaderModule = null; this._bindGroupLayout = null; this._pipelineLayout = null;
      this._pipeline = null; this._uniformBuffer = null; this._uniformRingSlot = 0;
      this._retiredUniformBuffers = []; this._pipelineCompiled = false; this._pipelineFailed = false;

      this._bgSrc = new Array(maxBg).fill(null); this._bgSrcSize = new Float64Array(maxBg).fill(-1);
      this._bgDst = new Array(maxBg).fill(null); this._bgDstSize = new Float64Array(maxBg).fill(-1);
      this._bgGroup = new Array(maxBg).fill(null);
      this._bgPrev = new Int32Array(maxBg).fill(-1); this._bgNext = new Int32Array(maxBg).fill(-1);
      this._bgHead = -1; this._bgTail = -1; this._bgCount = 0;

      this._uniformScratch = new Uint32Array(REPACK_UNIFORM_U32_COUNT);
      this._dynamicOffsetScratch = [0];
      this._computePassDesc = { label: `${this._labelPrefix}-pass` };
      this._bgEntry0 = { binding: 0, resource: { buffer: null, offset: 0, size: REPACK_UNIFORM_BYTE_SIZE } };
      this._bgEntry1 = { binding: 1, resource: { buffer: null } };
      this._bgEntry2 = { binding: 2, resource: { buffer: null } };
      this._bgDesc = { label: `${this._labelPrefix}-bg`, layout: null, entries: [this._bgEntry0, this._bgEntry1, this._bgEntry2] };
      this._resultScratch = { ok: false, usedCompute: false, fallback: false, rowCopies: 0, workgroupsX: 0, workgroupsY: 0, dynamicOffset: 0, reason: null };

      this._computeDispatches = 0; this._fallbackCopies = 0; this._rowsRepacked = 0;
      this._uniformRingOverflows = 0; this._bgCacheHits = 0; this._bgCacheMisses = 0;
      this._bgCacheEvictions = 0; this._deviceLostResets = 0;
    }

    get isDestroyed() { return this._destroyed; }
    get pipelineCompiled() { return this._pipelineCompiled; }
    get uniformRingStride() { return this._ringStride; }
    get uniformRingSlots() { return this._ringSlots; }
    get uniformRingBytes() { return this._ringStride * this._ringSlots; }

    _getMaxWorkgroupsPerDim() {
      const lim = this._device && this._device.limits && this._device.limits.maxComputeWorkgroupsPerDimension;
      return typeof lim === 'number' && lim > 0 ? lim : DEFAULT_MAX_WORKGROUPS_PER_DIM;
    }

    _ensurePipeline() {
      if (this._pipelineCompiled) return true;
      if (this._destroyed || this._pipelineFailed || !hasComputeCapabilities(this._device)) return false;

      const device = this._device;
      this._ringStride = resolveUniformStride(device);
      let uniformBuffer = null;
      try {
        const shaderModule = device.createShaderModule({ label: `${this._labelPrefix}-wgsl`, code: ROW_REPACK_WGSL });
        const bindGroupLayout = device.createBindGroupLayout({
          label: `${this._labelPrefix}-bgl`,
          entries: [
            { binding: 0, visibility: SHADER_STAGE.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: REPACK_UNIFORM_BYTE_SIZE } },
            { binding: 1, visibility: SHADER_STAGE.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: SHADER_STAGE.COMPUTE, buffer: { type: 'storage' } },
          ],
        });
        const pipelineLayout = device.createPipelineLayout({ label: `${this._labelPrefix}-layout`, bindGroupLayouts: [bindGroupLayout] });
        const pipeline = device.createComputePipeline({
          label: `${this._labelPrefix}-pipeline`,
          layout: pipelineLayout,
          compute: { module: shaderModule, entryPoint: 'main' },
        });
        uniformBuffer = device.createBuffer({
          label: `${this._labelPrefix}-uniform-ring`,
          size: this._ringStride * this._ringSlots,
          usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST,
        });
        if (!shaderModule || !bindGroupLayout || !pipelineLayout || !pipeline || !uniformBuffer) {
          throw new Error('empty compute pipeline resource');
        }
        this._shaderModule = shaderModule;
        this._bindGroupLayout = bindGroupLayout;
        this._pipelineLayout = pipelineLayout;
        this._pipeline = pipeline;
        this._uniformBuffer = uniformBuffer;
        this._uniformRingSlot = 0;
        this._bgEntry0.resource.buffer = uniformBuffer;
        this._bgDesc.layout = bindGroupLayout;
        this._pipelineCompiled = true;
        return true;
      } catch (_) {
        this._pipelineFailed = true;
        safeDestroy(uniformBuffer);
        return false;
      }
    }

    _destroyRetiredUniformBuffers() {
      for (let i = 0; i < this._retiredUniformBuffers.length; i += 1) {
        safeDestroy(this._retiredUniformBuffers[i]);
      }
      this._retiredUniformBuffers.length = 0;
    }

    _allocateUniformSlot() {
      if (this._uniformRingSlot < this._ringSlots) {
        const offset = this._uniformRingSlot * this._ringStride;
        this._uniformRingSlot += 1;
        return offset;
      }
      this._uniformRingOverflows += 1;
      let nextBuf = null;
      try {
        nextBuf = this._device.createBuffer({
          label: `${this._labelPrefix}-uniform-ring`,
          size: this._ringStride * this._ringSlots,
          usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST,
        });
      } catch (_) {
        return -1;
      }
      if (!nextBuf) return -1;
      if (this._uniformBuffer) {
        if (this._retiredUniformBuffers.length >= MAX_RETIRED_UNIFORM_BUFFERS) {
          safeDestroy(this._retiredUniformBuffers.shift());
        }
        this._retiredUniformBuffers.push(this._uniformBuffer);
      }
      this._uniformBuffer = nextBuf;
      this._bgEntry0.resource.buffer = nextBuf;
      this._clearBindGroupCache();
      this._uniformRingSlot = 1;
      return 0;
    }

    flushUniformRing() {
      this._uniformRingSlot = 0;
      this._destroyRetiredUniformBuffers();
    }

    _bgPromoteToHead(idx) {
      if (this._bgHead === idx) return;
      const prev = this._bgPrev[idx], next = this._bgNext[idx];
      if (prev !== -1) this._bgNext[prev] = next;
      if (next !== -1) this._bgPrev[next] = prev;
      if (this._bgTail === idx) this._bgTail = prev;
      this._bgPrev[idx] = -1;
      this._bgNext[idx] = this._bgHead;
      if (this._bgHead !== -1) this._bgPrev[this._bgHead] = idx;
      else this._bgTail = idx;
      this._bgHead = idx;
    }

    _bgUnlinkSlot(idx) {
      const prev = this._bgPrev[idx], next = this._bgNext[idx];
      if (prev !== -1) this._bgNext[prev] = next;
      else if (this._bgHead === idx) this._bgHead = next;
      if (next !== -1) this._bgPrev[next] = prev;
      else if (this._bgTail === idx) this._bgTail = prev;
      this._bgPrev[idx] = -1;
      this._bgNext[idx] = -1;
      this._bgSrc[idx] = null; this._bgSrcSize[idx] = -1;
      this._bgDst[idx] = null; this._bgDstSize[idx] = -1;
      this._bgGroup[idx] = null;
      this._bgCount -= 1;
    }

    _clearBindGroupCache() {
      this._bgSrc.fill(null); this._bgSrcSize.fill(-1);
      this._bgDst.fill(null); this._bgDstSize.fill(-1);
      this._bgGroup.fill(null);
      this._bgPrev.fill(-1); this._bgNext.fill(-1);
      this._bgHead = -1; this._bgTail = -1; this._bgCount = 0;
    }

    invalidateBuffer(buffer) {
      if (!buffer || this._bgCount === 0) return 0;
      let evicted = 0, idx = this._bgHead;
      while (idx !== -1) {
        const next = this._bgNext[idx];
        if (this._bgSrc[idx] === buffer || this._bgDst[idx] === buffer) {
          this._bgUnlinkSlot(idx);
          evicted += 1;
        }
        idx = next;
      }
      return evicted;
    }

    _getOrCreateBindGroup(srcBuffer, dstBuffer) {
      const srcSize = typeof srcBuffer.size === 'number' ? srcBuffer.size : -1;
      const dstSize = typeof dstBuffer.size === 'number' ? dstBuffer.size : -1;
      let idx = this._bgHead;
      while (idx !== -1) {
        const next = this._bgNext[idx];
        const s = this._bgSrc[idx], d = this._bgDst[idx], g = this._bgGroup[idx];
        if (g === null || g.destroyed === true || (s && s.destroyed === true) || (d && d.destroyed === true)) {
          this._bgUnlinkSlot(idx);
          idx = next;
          continue;
        }
        if (s === srcBuffer && d === dstBuffer && this._bgSrcSize[idx] === srcSize && this._bgDstSize[idx] === dstSize) {
          this._bgPromoteToHead(idx);
          this._bgCacheHits += 1;
          return g;
        }
        idx = next;
      }

      this._bgCacheMisses += 1;
      this._bgEntry1.resource.buffer = srcBuffer;
      this._bgEntry2.resource.buffer = dstBuffer;
      let bindGroup = null;
      try { bindGroup = this._device.createBindGroup(this._bgDesc); } catch (_) { bindGroup = null; }
      finally { this._bgEntry1.resource.buffer = null; this._bgEntry2.resource.buffer = null; }
      if (!bindGroup) return null;

      const cap = this._maxBindGroupCacheEntries;
      let slot = -1;
      if (this._bgCount < cap) {
        for (let i = 0; i < cap; i += 1) { if (this._bgGroup[i] === null) { slot = i; break; } }
      } else {
        slot = this._bgTail;
        if (slot !== -1) { this._bgUnlinkSlot(slot); this._bgCacheEvictions += 1; }
      }
      if (slot !== -1) {
        this._bgSrc[slot] = srcBuffer; this._bgSrcSize[slot] = srcSize;
        this._bgDst[slot] = dstBuffer; this._bgDstSize[slot] = dstSize;
        this._bgGroup[slot] = bindGroup;
        this._bgPrev[slot] = -1; this._bgNext[slot] = this._bgHead;
        if (this._bgHead !== -1) this._bgPrev[this._bgHead] = slot;
        else this._bgTail = slot;
        this._bgHead = slot; this._bgCount += 1;
      }
      return bindGroup;
    }

    canUseCompute(params) {
      if (this._destroyed || this._pipelineFailed || !hasComputeCapabilities(this._device)) return false;
      if (!params || typeof params !== 'object') return false;
      const srcBuffer = params.srcBuffer, dstBuffer = params.dstBuffer;
      const srcOffset = params.srcOffset !== undefined ? params.srcOffset : 0;
      const dstOffset = params.dstOffset !== undefined ? params.dstOffset : 0;
      const srcRowPitch = params.srcRowPitch, dstRowPitch = params.dstRowPitch, totalRows = params.totalRows;
      if (
        !srcBuffer || !dstBuffer || srcBuffer.destroyed === true || dstBuffer.destroyed === true ||
        !Number.isInteger(srcOffset) || srcOffset < 0 || !Number.isInteger(dstOffset) || dstOffset < 0 ||
        (dstOffset & 3) !== 0 || !Number.isInteger(srcRowPitch) || srcRowPitch < 1 ||
        !Number.isInteger(dstRowPitch) || dstRowPitch < srcRowPitch || (dstRowPitch & 3) !== 0 ||
        !Number.isInteger(totalRows) || totalRows < 1
      ) return false;
      if (typeof srcBuffer.usage === 'number' && srcBuffer.usage !== 0 && (srcBuffer.usage & BUFFER_USAGE.STORAGE) === 0) return false;
      if (typeof dstBuffer.usage === 'number' && dstBuffer.usage !== 0 && (dstBuffer.usage & BUFFER_USAGE.STORAGE) === 0) return false;
      const dstRequired = dstOffset + dstRowPitch * totalRows;
      if (typeof srcBuffer.size === 'number' && srcBuffer.size < 4) return false;
      if (typeof dstBuffer.size === 'number' && (dstBuffer.size < 4 || dstBuffer.size < dstRequired)) return false;
      if (srcOffset + srcRowPitch * totalRows > 0xffffffff || dstRequired > 0xffffffff) return false;
      const maxStorage = this._device.limits && typeof this._device.limits.maxStorageBufferBindingSize === 'number'
        ? this._device.limits.maxStorageBufferBindingSize : 0;
      if (maxStorage > 0 && ((typeof srcBuffer.size === 'number' && srcBuffer.size > maxStorage) ||
          (typeof dstBuffer.size === 'number' && dstBuffer.size > maxStorage))) return false;
      const maxWg = this._getMaxWorkgroupsPerDim();
      return Math.ceil((dstRowPitch >>> 2) / REPACK_WORKGROUP_SIZE_X) <= maxWg &&
        Math.ceil(totalRows / REPACK_WORKGROUP_SIZE_Y) <= maxWg;
    }

    repackBufferRows(encoder, params, out = null) {
      const target = out && typeof out === 'object' ? out : this._resultScratch;
      if (!params || typeof params !== 'object') {
        target.ok = false; target.usedCompute = false; target.fallback = true;
        target.rowCopies = 0; target.reason = 'missing params';
        return out ? target : { ...target };
      }

      if (encoder && typeof encoder.beginComputePass === 'function' && this.canUseCompute(params) && this._ensurePipeline()) {
        const srcBuffer = params.srcBuffer, dstBuffer = params.dstBuffer;
        const srcOffset = params.srcOffset !== undefined ? params.srcOffset : 0;
        const dstOffset = params.dstOffset !== undefined ? params.dstOffset : 0;
        const srcRowPitch = params.srcRowPitch, dstRowPitch = params.dstRowPitch, totalRows = params.totalRows;
        const copyRowBytes = Number.isInteger(params.copyRowBytes) && params.copyRowBytes > 0
          ? Math.min(srcRowPitch, params.copyRowBytes) : srcRowPitch;
        const srcBufSize = typeof srcBuffer.size === 'number' && Number.isInteger(srcBuffer.size) && srcBuffer.size >= 0
          ? srcBuffer.size : srcOffset + srcRowPitch * totalRows;
        const srcByteLimit = Number.isInteger(params.srcByteLimit) && params.srcByteLimit >= 0
          ? Math.min(params.srcByteLimit, srcBufSize) : srcBufSize;

        const dynamicOffset = this._allocateUniformSlot();
        const bindGroup = dynamicOffset >= 0 ? this._getOrCreateBindGroup(srcBuffer, dstBuffer) : null;
        if (dynamicOffset >= 0 && bindGroup) {
          const u = this._uniformScratch;
          u[0] = srcOffset >>> 0; u[1] = dstOffset >>> 0;
          u[2] = srcRowPitch >>> 0; u[3] = dstRowPitch >>> 0;
          u[4] = copyRowBytes >>> 0; u[5] = totalRows >>> 0;
          u[6] = srcByteLimit >>> 0;
          u[7] = (srcOffset & 3) === 0 && (srcRowPitch & 3) === 0 ? 1 : 0;
          this._device.queue.writeBuffer(this._uniformBuffer, dynamicOffset, u);

          const wgX = Math.ceil((dstRowPitch >>> 2) / REPACK_WORKGROUP_SIZE_X);
          const wgY = Math.ceil(totalRows / REPACK_WORKGROUP_SIZE_Y);
          this._dynamicOffsetScratch[0] = dynamicOffset;
          const pass = encoder.beginComputePass(this._computePassDesc);
          pass.setPipeline(this._pipeline);
          pass.setBindGroup(0, bindGroup, this._dynamicOffsetScratch);
          pass.dispatchWorkgroups(wgX, wgY, 1);
          pass.end();

          this._computeDispatches += 1;
          this._rowsRepacked += totalRows;
          target.ok = true; target.usedCompute = true; target.fallback = false;
          target.rowCopies = 0; target.workgroupsX = wgX; target.workgroupsY = wgY;
          target.dynamicOffset = dynamicOffset; target.reason = null;
          return out ? target : { ...target };
        }
      }

      copyRowsFallback(encoder, params, target);
      if (target.ok) {
        this._fallbackCopies += 1;
        this._rowsRepacked += params.totalRows || 0;
      }
      return out ? target : { ...target };
    }

    getStats() {
      return {
        computeDispatches: this._computeDispatches, fallbackCopies: this._fallbackCopies,
        rowsRepacked: this._rowsRepacked, pipelineCompiled: this._pipelineCompiled,
        pipelineFailed: this._pipelineFailed, uniformRingSlot: this._uniformRingSlot,
        uniformRingSlots: this._ringSlots, uniformRingStride: this._ringStride,
        uniformRingOverflows: this._uniformRingOverflows, bindGroupCacheSize: this._bgCount,
        maxBindGroupCacheEntries: this._maxBindGroupCacheEntries, bindGroupCacheHits: this._bgCacheHits,
        bindGroupCacheMisses: this._bgCacheMisses, bindGroupCacheEvictions: this._bgCacheEvictions,
        deviceLostResets: this._deviceLostResets, destroyed: this._destroyed,
      };
    }

    resetStats() {
      this._computeDispatches = 0; this._fallbackCopies = 0; this._rowsRepacked = 0;
      this._uniformRingOverflows = 0; this._bgCacheHits = 0;
      this._bgCacheMisses = 0; this._bgCacheEvictions = 0;
    }

    _releaseGpuResources() {
      safeDestroy(this._uniformBuffer);
      this._destroyRetiredUniformBuffers();
      this._shaderModule = null; this._bindGroupLayout = null;
      this._pipelineLayout = null; this._pipeline = null;
      this._uniformBuffer = null; this._uniformRingSlot = 0;
      this._pipelineCompiled = false; this._pipelineFailed = false;
      this._clearBindGroupCache();
      this._bgEntry0.resource.buffer = null; this._bgEntry1.resource.buffer = null;
      this._bgEntry2.resource.buffer = null; this._bgDesc.layout = null;
    }

    onDeviceLost(newDevice) {
      this._releaseGpuResources();
      this._deviceLostResets += 1;
      this._device = arguments.length > 0 ? newDevice || null : null;
      this._ringStride = resolveUniformStride(this._device);
      this._destroyed = false;
    }

    reset(newDevice) {
      this._releaseGpuResources();
      this.resetStats();
      if (arguments.length > 0) {
        this._device = newDevice || null;
        this._ringStride = resolveUniformStride(this._device);
        this._destroyed = false;
      }
    }

    destroy() {
      if (this._destroyed) return;
      this._destroyed = true;
      this._releaseGpuResources();
      this._device = null;
    }
  }

  const exportedApi = {
    WEBGPU_BYTES_PER_ROW_ALIGNMENT, REPACK_WORKGROUP_SIZE_X, REPACK_WORKGROUP_SIZE_Y,
    REPACK_UNIFORM_U32_COUNT, REPACK_UNIFORM_BYTE_SIZE,
    DEFAULT_UNIFORM_RING_STRIDE, DEFAULT_UNIFORM_RING_SLOTS, DEFAULT_MAX_BIND_GROUP_CACHE_ENTRIES,
    BUFFER_USAGE, SHADER_STAGE, alignUp, computeRowRepackDispatchGrid, buildRowRepackWgsl, GpuRowRepacker,
  };

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6GpuRowRepacker = exportedApi;
  else if (root) root.PlayGta6GpuRowRepacker = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
