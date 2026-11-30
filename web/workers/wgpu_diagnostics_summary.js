'use strict';

// Bounded, zero-alloc-on-hot-path WebGPU render-state & per-pipeline diagnostic census for
// WgpuCommandProcessor so browser diagnostic reports and `tools/run_browser_boot.py` expose
// Native-Dawn-grade pipeline, bind-group, interstage, and warning observability.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6WgpuDiagnosticsSummary) and Node.js CommonJS (module.exports).

(function (root) {
  function resolveFrameBreakdownModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6WgpuFrameBreakdown) {
      return globalThis.PlayGta6WgpuFrameBreakdown;
    }
    if (root && typeof root === 'object' && root.PlayGta6WgpuFrameBreakdown) {
      return root.PlayGta6WgpuFrameBreakdown;
    }
    if (typeof require === 'function') {
      try {
        return require('./wgpu_frame_breakdown.js');
      } catch (_) {
        // Optional sibling module unavailable in isolated VM test context.
      }
    }
    return null;
  }

  const MAX_LIVE_RENDER_PIPELINES = 512;
  const MAX_LIVE_COMPUTE_PIPELINES = 256;
  const MAX_RETIRED_PIPELINES = 256;
  const MAX_BIND_GROUP_FLAGS = 4096;
  const MAX_WARNINGS = 32;
  const MAX_WARNING_LENGTH = 240;

  const FULL_RENDER_STATE_INT_KEYS = Object.freeze([
    'computeDispatchCount',
    'computePipelineCount',
    'skippedComputeDispatchCount',
    'clampedComputeDispatchCount',
    'autoLayoutFallbacks',
    'rootSigGroup0Layouts',
    'legacyEntryPointRemaps',
    'depthCompareDefaults',
    'bindGroupKindMismatches',
    'bindGroupValidationFallbacks',
    'missingResourceFallbacks',
    'fallbackSamplersBound',
    'dynamicOffsetRemaps',
    'dynamicOffsetClamps',
    'skippedInvalidIndirectOps',
    'interstagePatchedPipelines',
    'interstageLocationRemapFixes',
    'interstageRemapCacheHits',
    'undersizedBufferZeroPads',
    'paddedBufferWriteSyncs',
    'asyncPipelineCompiles',
    'asyncPipelineFailures',
    'pendingAsyncPipelineSkips',
  ]);

  function toNonNegInt(value, fallback = 0) {
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      return Math.floor(value);
    }
    return fallback;
  }

  function sanitizeHashHex(value) {
    if (typeof value !== 'string' || value.length === 0) return null;
    const trimmed = value.trim();
    if (/^0x[0-9a-fA-F]{1,16}$/.test(trimmed)) {
      return trimmed.toLowerCase();
    }
    if (/^[0-9a-fA-F]{8,16}$/.test(trimmed)) {
      return `0x${trimmed.toLowerCase()}`;
    }
    return null;
  }

  function sanitizeShortToken(value, maxLen = 40) {
    if (typeof value !== 'string' || value.length === 0) return null;
    const cleaned = value.replace(/[^A-Za-z0-9_.:/-]/g, '').slice(0, maxLen);
    return cleaned.length > 0 ? cleaned : null;
  }

  function sanitizeWarningText(value) {
    if (typeof value !== 'string') return null;
    // Redact any accidental Windows or POSIX local file paths.
    let s = value
      .replace(/[A-Za-z]:\\[^\s"'`]+/g, '<path>')
      .replace(/\/(?:Users|home|var|tmp|opt|mnt)\/[^\s"'`]+/g, '<path>')
      .replace(/[\r\n\t]+/g, ' ')
      .trim();
    if (s.length === 0) return null;
    if (s.length > MAX_WARNING_LENGTH) {
      s = `${s.slice(0, MAX_WARNING_LENGTH - 3)}...`;
    }
    return s;
  }

  function extractFullRenderStateStats(renderStateTelemetry) {
    const src =
      renderStateTelemetry && typeof renderStateTelemetry === 'object' ? renderStateTelemetry : null;
    const out = {};
    for (let i = 0; i < FULL_RENDER_STATE_INT_KEYS.length; i += 1) {
      const k = FULL_RENDER_STATE_INT_KEYS[i];
      out[k] = src ? toNonNegInt(src[k], 0) : 0;
    }
    const rawWarnings = src && Array.isArray(src.warnings) ? src.warnings : null;
    if (rawWarnings && rawWarnings.length > 0) {
      const warnings = [];
      for (let i = 0; i < rawWarnings.length && warnings.length < MAX_WARNINGS; i += 1) {
        const clean = sanitizeWarningText(rawWarnings[i]);
        if (clean) warnings.push(clean);
      }
      out.warnings = warnings;
    } else {
      out.warnings = [];
    }
    return out;
  }

  function evictOldestIfFull(map, limit) {
    while (map.size >= limit) {
      const oldestKey = map.keys().next().value;
      if (oldestKey === undefined) break;
      map.delete(oldestKey);
    }
  }

  function formatRenderPipelineRecord(rec) {
    return {
      id: rec.id,
      vsHash: rec.vsHash,
      fsHash: rec.fsHash,
      draws: rec.draws,
      skippedDraws: rec.skippedDraws,
      drawsWithDummyBindings: rec.drawsWithDummyBindings,
      drawsWithZeroPadCbv: rec.drawsWithZeroPadCbv,
      isRealPack: rec.isRealPack,
      isFallback: rec.isFallback,
      fallbackProfile: rec.fallbackProfile,
      autoLayoutRemap: rec.autoLayoutRemap,
      interstagePatched: rec.interstagePatched,
      colorTargetCount: rec.colorTargetCount,
      format: rec.format,
      hasDepth: rec.hasDepth,
      topology: rec.topology,
    };
  }

  function formatComputePipelineRecord(rec) {
    return {
      id: rec.id,
      csHash: rec.csHash,
      dispatches: rec.dispatches,
      skippedDispatches: rec.skippedDispatches,
      autoLayoutRemap: rec.autoLayoutRemap,
    };
  }

  class WgpuDiagnosticsTracker {
    constructor(options = {}) {
      this._maxRender = toNonNegInt(options.maxRenderPipelines, MAX_LIVE_RENDER_PIPELINES) || MAX_LIVE_RENDER_PIPELINES;
      this._maxCompute = toNonNegInt(options.maxComputePipelines, MAX_LIVE_COMPUTE_PIPELINES) || MAX_LIVE_COMPUTE_PIPELINES;
      this._maxRetired = toNonNegInt(options.maxRetiredPipelines, MAX_RETIRED_PIPELINES) || MAX_RETIRED_PIPELINES;
      this._maxBgFlags = toNonNegInt(options.maxBindGroupFlags, MAX_BIND_GROUP_FLAGS) || MAX_BIND_GROUP_FLAGS;

      this._renderPipelines = new Map();
      this._computePipelines = new Map();
      this._retiredRender = new Map();
      this._retiredCompute = new Map();
      // Packed integer flags per bind group id: bit 0 = hasDummyBindings, bit 1 = hasZeroPadCbv
      this._bindGroupFlags = new Map();

      const fbMod =
        options.frameBreakdownModule && typeof options.frameBreakdownModule === 'object'
          ? options.frameBreakdownModule
          : resolveFrameBreakdownModule();
      this._fbMod = fbMod;
      this._quarantine =
        options.shaderQuarantine && typeof options.shaderQuarantine === 'object'
          ? options.shaderQuarantine
          : fbMod && typeof fbMod.ShaderQuarantine === 'function'
            ? new fbMod.ShaderQuarantine({
                skipShaders: options.skipShaders,
                safeSkips: options.safeSkips === true,
              })
            : null;
      this._frameBreakdown =
        options.frameBreakdown && typeof options.frameBreakdown === 'object'
          ? options.frameBreakdown
          : fbMod && typeof fbMod.FrameBreakdownTracker === 'function'
            ? new fbMod.FrameBreakdownTracker(options.frameBreakdownOptions || {})
            : null;
      this._memoryTimeline =
        options.memoryTimeline && typeof options.memoryTimeline === 'object'
          ? options.memoryTimeline
          : fbMod && typeof fbMod.MemoryTimeline === 'function'
            ? new fbMod.MemoryTimeline(options.memoryTimelineOptions || {})
            : null;
      this._activeComputePipelineId = null;
      this._timelineOriginMs = null;
    }

    configureShaderQuarantine(options = {}) {
      if (!this._quarantine) return;
      this._quarantine.configure(options);
      for (const rec of this._renderPipelines.values()) {
        this._quarantine.registerRenderPipeline(rec.id, rec.vsHash, rec.fsHash);
      }
      for (const rec of this._computePipelines.values()) {
        this._quarantine.registerComputePipeline(rec.id, rec.csHash);
      }
    }

    isShaderQuarantined(hash) {
      return Boolean(this._quarantine && this._quarantine.isShaderQuarantined(hash));
    }

    isPipelineQuarantined(vsHash, fsHash, csHash) {
      return Boolean(this._quarantine && this._quarantine.isPipelineQuarantined(vsHash, fsHash, csHash));
    }

    shouldSkipRenderDraw(pipelineId) {
      if (!this._quarantine || !this._quarantine.isRenderPipelineIdQuarantined(pipelineId)) {
        return false;
      }
      this._quarantine.recordSkippedDrawByPipelineId(pipelineId);
      this.recordDraw(pipelineId, true, 0);
      return true;
    }

    recordPassCmdDraw(durationMs) {
      if (!this._frameBreakdown) return;
      const kind = this._fbMod && this._fbMod.PASS_CMD_KIND ? this._fbMod.PASS_CMD_KIND.DRAWS : 0;
      this._frameBreakdown.recordPassCmd(kind, durationMs, 1);
    }

    // Zero-alloc per-packet hook: tracks active compute pipeline for quarantine skipping.
    beforePacket(opcode, view, payloadOffset, payloadBytes) {
      if (opcode === 20) {
        // SET_COMPUTE_PIPELINE
        if (view && payloadBytes >= 4) {
          this._activeComputePipelineId = view.getUint32(payloadOffset, true);
        }
        return false;
      }
      if (opcode === 21 || opcode === 38) {
        // DISPATCH_COMPUTE / DISPATCH_INDIRECT
        const cid = this._activeComputePipelineId;
        if (this._quarantine && cid !== null && this._quarantine.isComputePipelineIdQuarantined(cid)) {
          this._quarantine.recordSkippedDispatchByPipelineId(cid);
          this.recordComputeDispatch(cid, true);
          return true;
        }
      }
      return false;
    }

    // Only time heavy packet categories to avoid per-packet clock overhead on hot NOP/state loops.
    needsPacketTiming(opcode) {
      return (
        opcode === 4 || // WRITE_BUFFER
        opcode === 13 || // WRITE_TEXTURE
        opcode === 15 || // CREATE_BIND_GROUP
        opcode === 21 || // DISPATCH_COMPUTE
        opcode === 22 || // CREATE_BIND_GROUP_LAYOUT
        opcode === 32 || // CREATE_BIND_GROUP2
        opcode === 38 || // DISPATCH_INDIRECT
        opcode === 62 || // COPY_TEXTURE
        opcode === 63 // CLEAR_TEXTURE
      );
    }

    // Zero-alloc per-packet timing/count accumulator for frame_breakdown & pass_cmd_ms.
    afterPacket(opcode, durationMs) {
      if (!this._frameBreakdown) return;
      switch (opcode) {
        case 7: // PRESENT (timed in recordPresentFlush)
          return;
        case 15: // CREATE_BIND_GROUP
        case 22: // CREATE_BIND_GROUP_LAYOUT
        case 32: // CREATE_BIND_GROUP2
          this._frameBreakdown.recordPhase(1, durationMs); // BIND_GROUPS
          return;
        case 2: // CLEAR_COLOR
        case 4: // WRITE_BUFFER
        case 13: // WRITE_TEXTURE
        case 62: // COPY_TEXTURE
        case 63: // CLEAR_TEXTURE
          this._frameBreakdown.recordPhase(2, durationMs); // UPLOADS_AND_CLEARS
          this._frameBreakdown.recordPassCmd(4, durationMs, 1); // COPIES_AND_CLEARS
          return;
        case 16: // SET_BIND_GROUP
        case 33: // SET_BIND_GROUP2
          this._frameBreakdown.recordPassCmd(2, durationMs, 1); // BIND_GROUPS
          return;
        case 9: // SET_PIPELINE
        case 20: // SET_COMPUTE_PIPELINE
          this._frameBreakdown.recordPassCmd(3, durationMs, 1); // PIPELINE_SETS
          return;
        case 21: // DISPATCH_COMPUTE
        case 38: // DISPATCH_INDIRECT
          this._frameBreakdown.recordPhase(3, durationMs); // PASS_ENCODE
          this._frameBreakdown.recordPassCmd(1, durationMs, 1); // DISPATCHES
          return;
        default:
          if (durationMs > 0) {
            this._frameBreakdown.recordPhase(0, durationMs); // PACKET_DECODE
          }
          return;
      }
    }

    // Zero-alloc on non-sampled frames; records present flush breakdown + throttled memory_timeline.
    recordPresentFlush(processor, startMs, endMs) {
      const flushMs =
        typeof startMs === 'number' && typeof endMs === 'number' && endMs >= startMs
          ? endMs - startMs
          : 0;
      const frame =
        processor && typeof processor.frameCount === 'number' && Number.isFinite(processor.frameCount)
          ? Math.floor(processor.frameCount)
          : 0;
      if (this._frameBreakdown) {
        if (flushMs > 0) {
          this._frameBreakdown.recordPhase(3, flushMs); // PASS_ENCODE
        }
        this._frameBreakdown.endFrame(frame, endMs);
      }
      if (this._memoryTimeline && this._fbMod && typeof this._fbMod.sampleProcessorMemory === 'function') {
        const nowMs = typeof endMs === 'number' && Number.isFinite(endMs) ? endMs : 0;
        if (this._timelineOriginMs === null) {
          this._timelineOriginMs = nowMs;
        }
        const elapsedMs = nowMs >= this._timelineOriginMs ? nowMs - this._timelineOriginMs : 0;
        if (this._memoryTimeline.shouldSample(frame, elapsedMs)) {
          this._memoryTimeline.recordSample(
            this._fbMod.sampleProcessorMemory(processor, frame, elapsedMs)
          );
        }
      }
    }

    recordRenderPipeline(id, info = {}) {
      if (!Number.isInteger(id) || id <= 0) return;
      if (!this._renderPipelines.has(id)) {
        evictOldestIfFull(this._renderPipelines, this._maxRender);
      }
      const vsHash = sanitizeHashHex(info.vsHash);
      const fsHash = sanitizeHashHex(info.fsHash);
      this._renderPipelines.set(id, {
        id,
        vsHash,
        fsHash,
        isRealPack: Boolean(info.isRealPack),
        isFallback: Boolean(info.isFallback),
        fallbackProfile: sanitizeShortToken(info.fallbackProfile, 40),
        autoLayoutRemap: Boolean(info.autoLayoutRemap),
        interstagePatched: Boolean(info.interstagePatched),
        colorTargetCount: toNonNegInt(info.colorTargetCount, 0),
        format: sanitizeShortToken(info.format, 32),
        hasDepth: Boolean(info.hasDepth),
        topology: sanitizeShortToken(info.topology, 24),
        draws: 0,
        skippedDraws: 0,
        drawsWithDummyBindings: 0,
        drawsWithZeroPadCbv: 0,
      });
      if (this._quarantine) {
        this._quarantine.registerRenderPipeline(id, vsHash, fsHash);
      }
    }

    recordComputePipeline(id, info = {}) {
      if (!Number.isInteger(id) || id <= 0) return;
      if (!this._computePipelines.has(id)) {
        evictOldestIfFull(this._computePipelines, this._maxCompute);
      }
      const csHash = sanitizeHashHex(info.csHash);
      this._computePipelines.set(id, {
        id,
        csHash,
        autoLayoutRemap: Boolean(info.autoLayoutRemap),
        dispatches: 0,
        skippedDispatches: 0,
      });
      if (this._quarantine) {
        this._quarantine.registerComputePipeline(id, csHash);
      }
    }

    recordBindGroupFlags(bindGroupId, dummyBindingCount, zeroPadCount) {
      if (!Number.isInteger(bindGroupId) || bindGroupId <= 0) return;
      const flags = (dummyBindingCount > 0 ? 1 : 0) | (zeroPadCount > 0 ? 2 : 0);
      if (flags === 0) {
        this._bindGroupFlags.delete(bindGroupId);
        return;
      }
      if (!this._bindGroupFlags.has(bindGroupId)) {
        evictOldestIfFull(this._bindGroupFlags, this._maxBgFlags);
      }
      this._bindGroupFlags.set(bindGroupId, flags);
    }

    getBindGroupFlags(bindGroupId) {
      if (!Number.isInteger(bindGroupId) || bindGroupId <= 0 || this._bindGroupFlags.size === 0) {
        return 0;
      }
      return this._bindGroupFlags.get(bindGroupId) || 0;
    }

    // Zero-alloc hot path: single Map lookup + integer increments.
    recordDraw(pipelineId, skipped, group0Flags) {
      if (pipelineId === null || pipelineId === undefined) return;
      const rec = this._renderPipelines.get(pipelineId);
      if (!rec) return;
      if (skipped) {
        rec.skippedDraws += 1;
        return;
      }
      rec.draws += 1;
      if (group0Flags & 1) {
        rec.drawsWithDummyBindings += 1;
      }
      if (group0Flags & 2) {
        rec.drawsWithZeroPadCbv += 1;
      }
    }

    // Zero-alloc hot path: single Map lookup + integer increment.
    recordComputeDispatch(pipelineId, skipped) {
      if (pipelineId === null || pipelineId === undefined) return;
      const rec = this._computePipelines.get(pipelineId);
      if (!rec) return;
      if (skipped) {
        rec.skippedDispatches += 1;
      } else {
        rec.dispatches += 1;
      }
    }

    removeResource(id) {
      this._bindGroupFlags.delete(id);
      if (this._quarantine) {
        this._quarantine.removePipeline(id);
      }
      if (this._activeComputePipelineId === id) {
        this._activeComputePipelineId = null;
      }
      const rRec = this._renderPipelines.get(id);
      if (rRec) {
        this._renderPipelines.delete(id);
        if (rRec.draws > 0 || rRec.skippedDraws > 0) {
          evictOldestIfFull(this._retiredRender, this._maxRetired);
          this._retiredRender.set(`${id}:${rRec.vsHash || ''}:${rRec.fsHash || ''}`, rRec);
        }
      }
      const cRec = this._computePipelines.get(id);
      if (cRec) {
        this._computePipelines.delete(id);
        if (cRec.dispatches > 0 || cRec.skippedDispatches > 0) {
          evictOldestIfFull(this._retiredCompute, this._maxRetired);
          this._retiredCompute.set(`${id}:${cRec.csHash || ''}`, cRec);
        }
      }
    }

    reset() {
      this._renderPipelines.clear();
      this._computePipelines.clear();
      this._retiredRender.clear();
      this._retiredCompute.clear();
      this._bindGroupFlags.clear();
      this._activeComputePipelineId = null;
      if (this._quarantine) {
        this._quarantine.resetRuntimeState();
      }
    }

    buildSummary(options = {}) {
      const topRenderLimit = toNonNegInt(options.topRenderLimit, 20) || 20;
      const topIssueLimit = toNonNegInt(options.topIssueLimit, 16) || 16;
      const topComputeLimit = toNonNegInt(options.topComputeLimit, 12) || 12;

      const allRender = [];
      let autoLayoutRenderPipelines = 0;
      let interstagePatchedPipelines = 0;
      let fallbackRenderPipelines = 0;
      let pipelinesWithDummyDraws = 0;
      let pipelinesWithZeroPadDraws = 0;
      let pipelinesWithSkippedDraws = 0;

      const collectRender = (rec) => {
        if (rec.autoLayoutRemap) autoLayoutRenderPipelines += 1;
        if (rec.interstagePatched) interstagePatchedPipelines += 1;
        if (rec.isFallback) fallbackRenderPipelines += 1;
        if (rec.drawsWithDummyBindings > 0) pipelinesWithDummyDraws += 1;
        if (rec.drawsWithZeroPadCbv > 0) pipelinesWithZeroPadDraws += 1;
        if (rec.skippedDraws > 0) pipelinesWithSkippedDraws += 1;
        if (rec.draws > 0 || rec.skippedDraws > 0) {
          allRender.push(rec);
        }
      };

      for (const rec of this._renderPipelines.values()) collectRender(rec);
      for (const rec of this._retiredRender.values()) collectRender(rec);

      allRender.sort((a, b) => (b.draws - a.draws) || (b.skippedDraws - a.skippedDraws) || (a.id - b.id));
      const topRenderPipelines = allRender.slice(0, topRenderLimit).map(formatRenderPipelineRecord);

      const issueCandidates = [];
      for (let i = 0; i < allRender.length; i += 1) {
        const r = allRender[i];
        if (
          r.skippedDraws > 0 ||
          r.drawsWithDummyBindings > 0 ||
          r.drawsWithZeroPadCbv > 0 ||
          r.autoLayoutRemap ||
          r.isFallback
        ) {
          issueCandidates.push(r);
        }
      }
      issueCandidates.sort((a, b) => {
        const scoreA = a.skippedDraws * 8 + a.drawsWithDummyBindings * 4 + a.drawsWithZeroPadCbv * 2 + a.draws;
        const scoreB = b.skippedDraws * 8 + b.drawsWithDummyBindings * 4 + b.drawsWithZeroPadCbv * 2 + b.draws;
        return (scoreB - scoreA) || (a.id - b.id);
      });
      const topIssuePipelines = issueCandidates.slice(0, topIssueLimit).map(formatRenderPipelineRecord);

      const allCompute = [];
      for (const rec of this._computePipelines.values()) {
        if (rec.dispatches > 0 || rec.skippedDispatches > 0) allCompute.push(rec);
      }
      for (const rec of this._retiredCompute.values()) {
        if (rec.dispatches > 0 || rec.skippedDispatches > 0) allCompute.push(rec);
      }
      allCompute.sort((a, b) => (b.dispatches - a.dispatches) || (b.skippedDispatches - a.skippedDispatches) || (a.id - b.id));
      const topComputePipelines = allCompute.slice(0, topComputeLimit).map(formatComputePipelineRecord);

      const summary = {
        liveRenderPipelines: this._renderPipelines.size,
        liveComputePipelines: this._computePipelines.size,
        drawnRenderPipelines: allRender.length,
        dispatchedComputePipelines: allCompute.length,
        autoLayoutRenderPipelines,
        interstagePatchedPipelines,
        fallbackRenderPipelines,
        pipelinesWithDummyDraws,
        pipelinesWithZeroPadDraws,
        pipelinesWithSkippedDraws,
        topRenderPipelines,
        topIssuePipelines,
        topComputePipelines,
      };
      if (this._frameBreakdown) {
        summary.frame_breakdown = this._frameBreakdown.getFrameBreakdownSummary();
        summary.pass_cmd_ms = this._frameBreakdown.getPassCmdSummary();
      }
      if (this._memoryTimeline) {
        summary.memory_timeline = this._memoryTimeline.getSummary();
      }
      if (this._quarantine) {
        summary.shader_quarantine = this._quarantine.getSummary();
      }
      return summary;
    }
  }

  const exportedApi = Object.freeze({
    FULL_RENDER_STATE_INT_KEYS,
    WgpuDiagnosticsTracker,
    extractFullRenderStateStats,
    sanitizeWarningText,
    sanitizeHashHex,
  });

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6WgpuDiagnosticsSummary = exportedApi;
  } else if (root && typeof root === 'object') {
    root.PlayGta6WgpuDiagnosticsSummary = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
