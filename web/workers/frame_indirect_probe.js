'use strict';

// Standalone, opt-in indirect argument & mesh-output (`ms_out`) GPU readback probe (#2419).
// Zero overhead when visualProbe is disabled; read-only copyBufferToBuffer inside an isolated
// validation error scope on visual-probe capture frames only.
// UMD dual-compatible: classic Web Workers (importScripts -> globalThis.PlayGta6FrameIndirectProbe)
// and Node CommonJS (module.exports). Zero top-level lexical declarations (idempotent double-load).
(function (root) {
  if (root && typeof root === 'object' && root.PlayGta6FrameIndirectProbe) {
    if (typeof module !== 'undefined' && module.exports) module.exports = root.PlayGta6FrameIndirectProbe;
    return;
  }

  const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
  const GPU_BUFFER_USAGE_COPY_SRC = 0x0004;
  const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
  const GPU_MAP_MODE_READ = 0x0001;

  const MAX_INDIRECT_SAMPLES = 48;
  const MAX_CONFIGURABLE_READS = 1024;
  const INDIRECT_SLOT_BYTES = 32;
  const MAX_SAMPLES_PER_PIPELINE = 4;
  const MAX_MS_OUT_BUFFERS = 4;
  const MS_OUT_READ_BYTES = 64 * 1024; // 16,384 u32 words (~12 meshlet records)
  const MAX_PIPE_COUNTS = 64;
  const COMMON_INDEX_BASES = Object.freeze([260, 516, 772, 1028, 1284, 1540, 1796, 2052]);

  function defaultLogFn(line) {
    if (typeof console !== 'undefined' && typeof console.log === 'function') console.log(line);
  }

  function formatHash(h) {
    if (h === null || h === undefined) return null;
    if (typeof h === 'string') return h.length > 0 ? h : null;
    if (typeof h === 'bigint') return '0x' + h.toString(16).padStart(16, '0');
    if (typeof h === 'number' && Number.isFinite(h)) return '0x' + (h >>> 0).toString(16);
    return null;
  }

  function resolvePipelineHashes(processor, isCompute, pid) {
    if (!processor || pid === null || pid === undefined) return { cs: null, vs: null, fs: null };
    const tracker = processor._diagnosticsTracker || null;
    if (isCompute) {
      const c = tracker && tracker._computePipelines ? tracker._computePipelines.get(pid) : null;
      if (c && c.csHash !== undefined && c.csHash !== null) {
        return { cs: formatHash(c.csHash), vs: null, fs: null };
      }
      const pm = processor._computePipelineMeta ? processor._computePipelineMeta.get(pid) : null;
      if (pm && (pm.csHash || pm.shaderHash)) {
        return { cs: formatHash(pm.csHash || pm.shaderHash), vs: null, fs: null };
      }
      return { cs: null, vs: null, fs: null };
    }
    const r = tracker && tracker._renderPipelines ? tracker._renderPipelines.get(pid) : null;
    if (r && (r.vsHash || r.fsHash)) {
      return { cs: null, vs: formatHash(r.vsHash), fs: formatHash(r.fsHash) };
    }
    const pm = processor._pipelineMeta ? processor._pipelineMeta.get(pid) : null;
    if (pm) {
      return {
        cs: null,
        vs: formatHash(pm.vertexShaderHash || pm.vsHash),
        fs: formatHash(pm.fragmentShaderHash || pm.fsHash),
      };
    }
    return { cs: null, vs: null, fs: null };
  }

  function findGroup3Binding0Buffer(ps) {
    if (!ps) return null;
    const descs = ps.activeGroupDescs;
    const g3Desc =
      (descs && descs[3]) ||
      (ps.activeGroupBindGroups && ps.activeGroupBindGroups[3] && ps.activeGroupBindGroups[3]._aliasDesc) ||
      null;
    const entries = g3Desc && Array.isArray(g3Desc.entries) ? g3Desc.entries : null;
    if (!entries) return null;
    for (let i = 0; i < entries.length; i += 1) {
      const e = entries[i];
      if (!e || e.binding !== 0) continue;
      const buf = e.buffer || (e.resource && e.resource.buffer) || null;
      if (buf && typeof buf === 'object' && buf.destroyed !== true) {
        return {
          buffer: buf,
          offset: typeof e.offset === 'number' && e.offset >= 0 ? e.offset : 0,
          size: typeof e.size === 'number' && e.size > 0 ? e.size : buf.size || 0,
        };
      }
    }
    return null;
  }

  function canCopyFromBuffer(buf, offset, byteLength) {
    if (!buf || typeof buf !== 'object' || buf.destroyed === true) return false;
    if (typeof buf.usage === 'number' && (buf.usage & GPU_BUFFER_USAGE_COPY_SRC) === 0) return false;
    const off = Number(offset);
    const len = Number(byteLength);
    if (!Number.isFinite(off) || !Number.isFinite(len) || off < 0 || len <= 0) return false;
    if ((off & 3) !== 0 || (len & 3) !== 0) return false;
    if (typeof buf.size === 'number' && off + len > buf.size) return false;
    return true;
  }

  function safeFloat(v) {
    if (Number.isNaN(v)) return 'NaN';
    if (!Number.isFinite(v)) return v > 0 ? 'Inf' : '-Inf';
    return Math.round(v * 10000) / 10000;
  }

  function summarizeMsOutWords(u32, f32) {
    const totalWords = u32.length;
    let nonZeroWords = 0;
    let firstNonZeroWord = -1;
    let lastNonZeroWord = -1;
    for (let i = 0; i < totalWords; i += 1) {
      if (u32[i] !== 0) {
        nonZeroWords += 1;
        if (firstNonZeroWord < 0) firstNonZeroWord = i;
        lastNonZeroWord = i;
      }
    }
    const header0 = totalWords >= 4 ? [u32[0], u32[1], u32[2], u32[3]] : [];
    const v0 = totalWords >= 8 ? [safeFloat(f32[4]), safeFloat(f32[5]), safeFloat(f32[6]), safeFloat(f32[7])] : [];
    const v1 = totalWords >= 12 ? [safeFloat(f32[8]), safeFloat(f32[9]), safeFloat(f32[10]), safeFloat(f32[11])] : [];
    const firstWordsLen = Math.min(24, totalWords);
    const firstWords = new Array(firstWordsLen);
    for (let i = 0; i < firstWordsLen; i += 1) firstWords[i] = u32[i];

    const indexProbes = {};
    for (let p = 0; p < COMMON_INDEX_BASES.length; p += 1) {
      const base = COMMON_INDEX_BASES[p];
      if (base + 12 > totalWords) continue;
      let any = false;
      for (let k = 0; k < 12; k += 1) {
        if (u32[base + k] !== 0) {
          any = true;
          break;
        }
      }
      if (any) {
        const vals = new Array(12);
        for (let k = 0; k < 12; k += 1) vals[k] = u32[base + k];
        indexProbes[String(base)] = vals;
      }
    }

    let firstNonZeroSlice = null;
    if (firstNonZeroWord >= 0 && firstNonZeroWord >= 24) {
      const end = Math.min(totalWords, firstNonZeroWord + 12);
      const uSlice = [];
      const fSlice = [];
      for (let i = firstNonZeroWord; i < end; i += 1) {
        uSlice.push(u32[i]);
        fSlice.push(safeFloat(f32[i]));
      }
      firstNonZeroSlice = { word: firstNonZeroWord, u32: uSlice, f32: fSlice };
    }

    return {
      totalWords,
      nonZeroWords,
      firstNonZeroWord,
      lastNonZeroWord,
      verts0: totalWords >= 1 ? u32[0] : 0,
      prims0: totalWords >= 2 ? u32[1] : 0,
      header0,
      v0,
      v1,
      firstWords,
      indexProbes,
      firstNonZeroSlice,
    };
  }

  function topCountsFromMap(map, limit) {
    const arr = [];
    for (const v of map.values()) arr.push(v);
    arr.sort((a, b) => b.count - a.count);
    return arr.length > limit ? arr.slice(0, limit) : arr;
  }

  function createFrameIndirectProbe(opts) {
    const logFnDefault = opts && typeof opts.logFn === 'function' ? opts.logFn : defaultLogFn;
    const maxReads =
      opts && Number.isFinite(opts.maxReads) && opts.maxReads > 0
        ? Math.min(Math.floor(opts.maxReads), MAX_CONFIGURABLE_READS)
        : MAX_INDIRECT_SAMPLES;
    let dispatchDirectCount = 0;
    let dispatchIndirectCount = 0;
    let drawIndirectCount = 0;
    let drawIndexedIndirectCount = 0;
    const indirectSamples = [];
    const seenIndirectKeys = new Set();
    const samplesPerPipe = new Map();
    const msOutSamples = [];
    const msOutByBuf = new Map();
    const directPipeCounts = new Map();
    const indirectPipeCounts = new Map();
    const bufferIds = new WeakMap();
    let nextBufferId = 1;
    let probeCaptureBuf = null;
    let probeCaptureDevice = null;
    let boundLostDevice = null;
    let probeCaptureSlotCount = 0;
    const pendingIndirectCopies = [];

    function getBufferTag(buf) {
      let id = bufferIds.get(buf);
      if (id === undefined) {
        id = nextBufferId++;
        bufferIds.set(buf, id);
      }
      return id;
    }

    function destroyProbeCaptureBuf() {
      if (probeCaptureBuf && typeof probeCaptureBuf.destroy === 'function') {
        try {
          probeCaptureBuf.destroy();
        } catch (_) {}
      }
      probeCaptureBuf = null;
      probeCaptureDevice = null;
    }

    function acquireProbeCaptureBuf(device) {
      if (!device || typeof device.createBuffer !== 'function') return null;
      if (probeCaptureBuf && probeCaptureDevice === device && probeCaptureBuf.destroyed !== true) {
        return probeCaptureBuf;
      }
      destroyProbeCaptureBuf();
      try {
        probeCaptureBuf = device.createBuffer({
          size: maxReads * INDIRECT_SLOT_BYTES,
          usage: GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_COPY_SRC,
          label: 'frame_indirect_probe_capture',
        });
        probeCaptureDevice = device;
        if (boundLostDevice !== device && device.lost && typeof device.lost.then === 'function') {
          boundLostDevice = device;
          device.lost.then(
            () => {
              if (probeCaptureDevice === device) destroyProbeCaptureBuf();
            },
            () => {}
          );
        }
        return probeCaptureBuf;
      } catch (_) {
        probeCaptureBuf = null;
        probeCaptureDevice = null;
        return null;
      }
    }

    function encodeCopyToCaptureBuf(encoder, buffer, offset, captureBuf, slotOffset, byteLength) {
      if (
        !encoder ||
        typeof encoder.copyBufferToBuffer !== 'function' ||
        !captureBuf ||
        captureBuf.destroyed === true ||
        !canCopyFromBuffer(buffer, offset, byteLength)
      ) {
        return false;
      }
      try {
        encoder.copyBufferToBuffer(buffer, offset, captureBuf, slotOffset, byteLength);
        return true;
      } catch (_) {
        return false;
      }
    }

    function flushPendingIndirectCopies(ps) {
      if (pendingIndirectCopies.length === 0) return 0;
      const encoder = ps && ps.encoder;
      if (!encoder || typeof encoder.copyBufferToBuffer !== 'function') return 0;
      if (ps && ps.activePass) return 0;
      let flushed = 0;
      for (let i = 0; i < pendingIndirectCopies.length; i += 1) {
        const job = pendingIndirectCopies[i];
        const s = job.sample;
        if (
          encodeCopyToCaptureBuf(
            encoder,
            job.buffer,
            job.offset,
            job.captureBuf,
            job.slotOffset,
            job.byteLength
          )
        ) {
          s.captured = true;
          s.captureBuf = job.captureBuf;
          s.captureOffset = job.slotOffset;
          s.captureDevice = job.device;
          flushed += 1;
        }
      }
      pendingIndirectCopies.length = 0;
      return flushed;
    }

    function captureSampleInStream(sample, ps, processor) {
      if (!ps || probeCaptureSlotCount >= maxReads) return false;
      const encoder = ps.encoder;
      if (!encoder || typeof encoder.copyBufferToBuffer !== 'function') return false;
      const device = (processor && processor.device) || ps.device || null;
      if (!device) return false;
      if (!canCopyFromBuffer(sample.buffer, sample.offset, sample.byteLength)) return false;
      const captureBuf = acquireProbeCaptureBuf(device);
      if (!captureBuf) return false;
      const slotOffset = probeCaptureSlotCount * INDIRECT_SLOT_BYTES;
      probeCaptureSlotCount += 1;

      if (!ps.activePass) {
        if (
          encodeCopyToCaptureBuf(
            encoder,
            sample.buffer,
            sample.offset,
            captureBuf,
            slotOffset,
            sample.byteLength
          )
        ) {
          sample.captured = true;
          sample.captureBuf = captureBuf;
          sample.captureOffset = slotOffset;
          sample.captureDevice = device;
          return true;
        }
        return false;
      }

      if (ps.activePassKind === 'compute') {
        const passDispatch = processor && processor._passDispatch;
        if (passDispatch && typeof passDispatch._reopenComputePassAround === 'function') {
          const rsExt =
            typeof processor._getRenderStateExtension === 'function'
              ? processor._getRenderStateExtension()
              : null;
          let copied = false;
          passDispatch._reopenComputePassAround(processor, rsExt, (enc) => {
            copied = encodeCopyToCaptureBuf(
              enc,
              sample.buffer,
              sample.offset,
              captureBuf,
              slotOffset,
              sample.byteLength
            );
            return true;
          });
          if (copied) {
            sample.captured = true;
            sample.captureBuf = captureBuf;
            sample.captureOffset = slotOffset;
            sample.captureDevice = device;
            return true;
          }
          return false;
        }
      }

      // Active render pass (or compute pass without a reopen helper): queue copy to run
      // immediately once the active pass ends and before any subsequent compute pass overwrites clamp.ring.
      pendingIndirectCopies.push({
        sample,
        buffer: sample.buffer,
        offset: sample.offset,
        captureBuf,
        slotOffset,
        byteLength: sample.byteLength,
        device,
      });
      return false;
    }

    function reset() {
      dispatchDirectCount = 0;
      dispatchIndirectCount = 0;
      drawIndirectCount = 0;
      drawIndexedIndirectCount = 0;
      indirectSamples.length = 0;
      seenIndirectKeys.clear();
      samplesPerPipe.clear();
      msOutSamples.length = 0;
      msOutByBuf.clear();
      directPipeCounts.clear();
      indirectPipeCounts.clear();
      probeCaptureSlotCount = 0;
      pendingIndirectCopies.length = 0;
    }

    function destroy() {
      reset();
      destroyProbeCaptureBuf();
      boundLostDevice = null;
    }

    function noteMsOutFromPass(ps, hashLabel, isCompute) {
      const g3 = findGroup3Binding0Buffer(ps);
      if (!g3 || !g3.buffer) return;
      const existing = msOutByBuf.get(g3.buffer);
      if (existing) {
        existing.uses += 1;
        if (isCompute && hashLabel) existing.lastComputeHash = hashLabel;
        if (!isCompute && hashLabel) existing.lastRenderHash = hashLabel;
        return;
      }
      if (msOutSamples.length >= MAX_MS_OUT_BUFFERS) return;
      const rec = {
        buffer: g3.buffer,
        offset: g3.offset,
        bindingSize: g3.size,
        bufferSize: typeof g3.buffer.size === 'number' ? g3.buffer.size : g3.size,
        uses: 1,
        lastComputeHash: isCompute ? hashLabel : null,
        lastRenderHash: !isCompute ? hashLabel : null,
      };
      msOutByBuf.set(g3.buffer, rec);
      msOutSamples.push(rec);
    }

    function recordIndirectSample(kind, pid, hashes, buffer, offset, byteLength, ps, processor) {
      if (!buffer || indirectSamples.length >= maxReads) return;
      if (!canCopyFromBuffer(buffer, offset, byteLength)) return;
      const pipeKey = kind + ':' + String(pid);
      const pCount = samplesPerPipe.get(pipeKey) || 0;
      if (pCount >= MAX_SAMPLES_PER_PIPELINE) return;
      const bufTag = getBufferTag(buffer);
      const dedupKey = pipeKey + ':' + String(bufTag) + ':' + String(offset);
      if (seenIndirectKeys.has(dedupKey)) return;
      seenIndirectKeys.add(dedupKey);
      samplesPerPipe.set(pipeKey, pCount + 1);
      const sample = {
        kind,
        pid,
        bufTag,
        cs: hashes.cs,
        vs: hashes.vs,
        fs: hashes.fs,
        buffer,
        offset: Number(offset) || 0,
        byteLength,
        captured: false,
        captureBuf: null,
        captureOffset: 0,
        captureDevice: null,
      };
      indirectSamples.push(sample);
      captureSampleInStream(sample, ps, processor);
    }

    function noteIndirectDispatch(kind, pid, buffer, offset, ps, processor, gx, gy, gz) {
      if (kind === 'flushPendingCopies') {
        flushPendingIndirectCopies(ps);
        return;
      }
      const hashes = resolvePipelineHashes(processor, true, pid);
      if (kind === 'dispatch') {
        dispatchDirectCount += 1;
        const entry = directPipeCounts.get(pid);
        if (entry) {
          entry.count += 1;
          entry.lastGrid[0] = gx | 0;
          entry.lastGrid[1] = gy | 0;
          entry.lastGrid[2] = gz | 0;
        } else if (directPipeCounts.size < MAX_PIPE_COUNTS) {
          directPipeCounts.set(pid, {
            pid,
            cs: hashes.cs,
            count: 1,
            lastGrid: [gx | 0, gy | 0, gz | 0],
          });
        }
        noteMsOutFromPass(ps, hashes.cs, true);
        return;
      }
      dispatchIndirectCount += 1;
      const entry = indirectPipeCounts.get(pid);
      if (entry) {
        entry.count += 1;
      } else if (indirectPipeCounts.size < MAX_PIPE_COUNTS) {
        indirectPipeCounts.set(pid, { pid, cs: hashes.cs, count: 1 });
      }
      noteMsOutFromPass(ps, hashes.cs, true);
      recordIndirectSample('dispatchIndirect', pid, hashes, buffer, offset, 12, ps, processor);
    }

    function noteIndirectDraw(kind, pid, buffer, offset, ps, processor) {
      const indexed = kind === 'drawIndexedIndirect';
      if (indexed) drawIndexedIndirectCount += 1;
      else drawIndirectCount += 1;
      const hashes = resolvePipelineHashes(processor, false, pid);
      const renderTag = hashes.vs || hashes.fs || null;
      noteMsOutFromPass(ps, renderTag, false);
      recordIndirectSample(kind, pid, hashes, buffer, offset, indexed ? 20 : 16, ps, processor);
    }

    async function captureFrameIndirect(device, captureOpts) {
      const co = captureOpts && typeof captureOpts === 'object' ? captureOpts : {};
      const logFn = typeof co.logFn === 'function' ? co.logFn : logFnDefault;
      const frameIndex = Number.isFinite(co.frameIndex) ? co.frameIndex : null;
      const snapshotIndirect = indirectSamples.slice();
      const snapshotMsOut = msOutSamples.slice();
      const counts = {
        dispatchDirect: dispatchDirectCount,
        dispatchIndirect: dispatchIndirectCount,
        drawIndirect: drawIndirectCount,
        drawIndexedIndirect: drawIndexedIndirectCount,
      };
      const topDirectDispatch = topCountsFromMap(directPipeCounts, 16);
      const topIndirectDispatch = topCountsFromMap(indirectPipeCounts, 16);
      reset();

      if (!device || typeof device.createBuffer !== 'function' || typeof device.createCommandEncoder !== 'function') {
        return null;
      }
      if (!device.queue || typeof device.queue.submit !== 'function') return null;

      const copyJobs = [];
      let totalBytes = 0;
      for (let i = 0; i < snapshotIndirect.length; i += 1) {
        const s = snapshotIndirect[i];
        const useCaptured = Boolean(
          s.captured === true &&
            s.captureBuf &&
            s.captureBuf.destroyed !== true &&
            (!s.captureDevice || s.captureDevice === device)
        );
        const srcBuffer = useCaptured ? s.captureBuf : s.buffer;
        const srcOffset = useCaptured ? s.captureOffset : s.offset;
        if (!canCopyFromBuffer(srcBuffer, srcOffset, s.byteLength)) continue;
        copyJobs.push({
          role: 'indirect',
          meta: s,
          srcBuffer,
          srcOffset,
          dstOffset: totalBytes,
          byteLength: s.byteLength,
        });
        totalBytes += s.byteLength;
      }
      for (let i = 0; i < snapshotMsOut.length; i += 1) {
        const m = snapshotMsOut[i];
        const avail = typeof m.buffer.size === 'number' ? m.buffer.size - m.offset : m.bindingSize;
        const readLen = Math.min(MS_OUT_READ_BYTES, Math.max(0, avail & ~3));
        if (readLen <= 0 || !canCopyFromBuffer(m.buffer, m.offset, readLen)) continue;
        copyJobs.push({
          role: 'msOut',
          meta: m,
          srcBuffer: m.buffer,
          srcOffset: m.offset,
          dstOffset: totalBytes,
          byteLength: readLen,
        });
        totalBytes += readLen;
      }

      const indirectResults = [];
      const msOutResults = [];
      const summary = {
        nonZeroDispatchIndirect: 0,
        zeroDispatchIndirect: 0,
        nonZeroDrawIndirect: 0,
        zeroDrawIndirect: 0,
        nonZeroDrawIndexedIndirect: 0,
        zeroDrawIndexedIndirect: 0,
      };

      if (totalBytes > 0) {
        const hasErrorScope =
          typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
        let staging = null;
        let scopePushed = false;
        let scopePromise = null;
        let submitted = false;
        try {
          if (hasErrorScope) {
            device.pushErrorScope('validation');
            scopePushed = true;
          }
          staging = device.createBuffer({
            size: totalBytes,
            usage: GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_MAP_READ,
            label: 'frame_indirect_probe_staging',
          });
          const enc = device.createCommandEncoder({ label: 'frame_indirect_probe_readback' });
          for (let i = 0; i < copyJobs.length; i += 1) {
            const j = copyJobs[i];
            enc.copyBufferToBuffer(j.srcBuffer, j.srcOffset, staging, j.dstOffset, j.byteLength);
          }
          device.queue.submit([enc.finish()]);
          submitted = true;
        } catch (_) {
          submitted = false;
        } finally {
          if (scopePushed) {
            try {
              const popped = device.popErrorScope();
              if (submitted) {
                scopePromise =
                  popped && typeof popped.then === 'function'
                    ? popped.then((e) => e || null, () => ({ message: 'popErrorScope rejected' }))
                    : popped || null;
              } else if (popped && typeof popped.catch === 'function') {
                popped.catch(() => null);
              }
            } catch (_e) {
              scopePromise = null;
            }
          }
        }

        let mapped = false;
        try {
          if (submitted && staging) {
            const valErr = scopePromise ? await scopePromise : null;
            if (!valErr) {
              await staging.mapAsync(GPU_MAP_MODE_READ);
              mapped = true;
              const ab = staging.getMappedRange(0, totalBytes);
              for (let i = 0; i < copyJobs.length; i += 1) {
                const j = copyJobs[i];
                const u32 = new Uint32Array(ab, j.dstOffset, j.byteLength >>> 2);
                if (j.role === 'indirect') {
                  const s = j.meta;
                  const args = Array.from(u32);
                  let nonZero = false;
                  if (s.kind === 'dispatchIndirect') {
                    nonZero = u32[0] > 0 && u32[1] > 0 && u32[2] > 0;
                    if (nonZero) summary.nonZeroDispatchIndirect += 1;
                    else summary.zeroDispatchIndirect += 1;
                  } else if (s.kind === 'drawIndirect') {
                    nonZero = u32[0] > 0 && u32[1] > 0;
                    if (nonZero) summary.nonZeroDrawIndirect += 1;
                    else summary.zeroDrawIndirect += 1;
                  } else {
                    nonZero = u32[0] > 0 && u32[1] > 0;
                    if (nonZero) summary.nonZeroDrawIndexedIndirect += 1;
                    else summary.zeroDrawIndexedIndirect += 1;
                  }
                  const item = { kind: s.kind, pid: s.pid, buf: s.bufTag, offset: s.offset, nonZero, args };
                  if (s.cs) item.cs = s.cs;
                  if (s.vs) item.vs = s.vs;
                  if (s.fs) item.fs = s.fs;
                  indirectResults.push(item);
                } else {
                  const m = j.meta;
                  const f32 = new Float32Array(ab, j.dstOffset, j.byteLength >>> 2);
                  msOutResults.push({
                    offset: m.offset,
                    bufferSize: m.bufferSize,
                    uses: m.uses,
                    lastComputeHash: m.lastComputeHash,
                    lastRenderHash: m.lastRenderHash,
                    stats: summarizeMsOutWords(u32, f32),
                  });
                }
              }
            }
          }
        } catch (_) {
          // Non-fatal: indirect probe readback must never disrupt presentation.
        } finally {
          if (mapped && staging && typeof staging.unmap === 'function') {
            try { staging.unmap(); } catch (_e) {}
          }
          if (staging && typeof staging.destroy === 'function') {
            try { staging.destroy(); } catch (_e) {}
          }
        }
      }

      const payload = {
        frameIndex,
        counts,
        summary,
        topDirectDispatch,
        topIndirectDispatch,
        indirectSamples: indirectResults,
        msOut: msOutResults,
      };
      if (typeof logFn === 'function') {
        logFn('[visual_probe_indirect] ' + JSON.stringify(payload));
      }
      return payload;
    }

    return {
      noteIndirectDispatch,
      noteIndirectDraw,
      flushPendingIndirectCopies,
      captureFrameIndirect,
      reset,
      destroy,
    };
  }

  const exportedApi = Object.freeze({
    MAX_INDIRECT_SAMPLES,
    INDIRECT_SLOT_BYTES,
    MAX_SAMPLES_PER_PIPELINE,
    MAX_MS_OUT_BUFFERS,
    MS_OUT_READ_BYTES,
    summarizeMsOutWords,
    createFrameIndirectProbe,
  });

  if (typeof globalThis !== 'undefined') globalThis.PlayGta6FrameIndirectProbe = exportedApi;
  else if (root && typeof root === 'object') root.PlayGta6FrameIndirectProbe = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
