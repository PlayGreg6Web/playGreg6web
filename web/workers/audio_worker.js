'use strict';

// Dedicated audio mixer worker controller managing initialization, SAB ring I/O,
// bounded headless/autoplay-suspended draining, active guest PCM ring pumping,
// master volume/mute state, and sanitized BroadcastChannel `audio-stats` telemetry.
//
// Pure zero-alloc DSP kernels live in web/workers/audio_dsp_kernels.js
// (globalThis.PlayGta6AudioDspKernels); SAB ring readers/buffers, telemetry
// snapshot builders, and message protocol codecs live in
// web/workers/audio_ring_protocol.js (globalThis.PlayGta6AudioRingProtocol).

(function (root) {
  function resolveAudioSiblingModule(globalKey, relPath) {
    if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
      return globalThis[globalKey];
    }
    if (root && root[globalKey]) {
      return root[globalKey];
    }
    if (typeof importScripts === 'function') {
      try {
        importScripts(relPath);
        if (typeof globalThis !== 'undefined' && globalThis[globalKey]) {
          return globalThis[globalKey];
        }
        if (root && root[globalKey]) {
          return root[globalKey];
        }
      } catch (_err) {
        // Optional sibling script unavailable in isolated VM sandbox.
      }
    }
    if (typeof require === 'function') {
      try {
        const mod = require(relPath);
        if (mod) return mod;
      } catch (_err) {
        // Optional sibling module unavailable in isolated context.
      }
    }
    return null;
  }

  const dspMod = resolveAudioSiblingModule('PlayGta6AudioDspKernels', './audio_dsp_kernels.js');
  const ringMod = resolveAudioSiblingModule('PlayGta6AudioRingProtocol', './audio_ring_protocol.js');

  // Minimal bare-VM fallback used ONLY when audio_worker.js is evaluated in an
  // isolated vm sandbox with neither require(), importScripts(), nor preloaded
  // PlayGta6AudioDspKernels / PlayGta6AudioRingProtocol globals.
  function createBareVmFallback() {
    const _OUTPUT_STATES = Object.freeze({
      ACTIVE: 'active',
      SUSPENDED: 'suspended',
      HEADLESS_DRAIN: 'headless-drain',
    });
    const _OVERFLOW_POLICIES = Object.freeze({
      DROP_TAIL: 'drop-tail',
      DROP_NEWEST: 'drop-newest',
      DROP_OLDEST: 'drop-oldest',
    });
    const _isSab = (b) => typeof SharedArrayBuffer !== 'undefined' && b instanceof SharedArrayBuffer;
    const _isDetached = (b) => {
      if (!(b instanceof ArrayBuffer)) return false;
      if (b.detached === true) return true;
      try { void b.byteLength; return false; } catch (_e) { return true; }
    };
    const _sNonNeg = (v, fb = 0) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.floor(v) : fb);
    const _sPos = (v, fb, lo, hi) => {
      if (typeof v !== 'number' || !Number.isFinite(v)) return fb;
      const n = Math.floor(v);
      if (n < lo) return fb;
      return hi !== undefined && n > hi ? hi : n;
    };
    const _clampVol = (v) => (typeof v !== 'number' || !Number.isFinite(v) ? 1.0 : v < 0 ? 0.0 : v > 1 ? 1.0 : v);
    const _sRate = (v) => (typeof v !== 'number' || !Number.isFinite(v) || v <= 0 ? 48000 : v < 8000 ? 8000 : v > 384000 ? 384000 : Math.floor(v));
    const _normState = (v, fb = _OUTPUT_STATES.HEADLESS_DRAIN) => {
      if (typeof v !== 'string') return fb;
      const n = v.trim().toLowerCase();
      if (n === 'active' || n === 'running' || n === 'worklet' || n === 'live' || n === 'playing') return 'active';
      if (n === 'suspended' || n === 'interrupted') return 'suspended';
      if (n === 'headless-drain' || n === 'headless' || n === 'unavailable' || n === 'unsupported' || n === 'closed' || n === 'error') return 'headless-drain';
      return fb;
    };
    const _normPol = (v, fb = 'drop-tail') => {
      if (typeof v !== 'string') return fb;
      const n = v.trim().toLowerCase();
      if (n === 'drop-tail' || n === 'tail' || n === 'partial') return 'drop-tail';
      if (n === 'drop-newest' || n === 'newest' || n === 'drop-packet') return 'drop-newest';
      if (n === 'drop-oldest' || n === 'oldest' || n === 'evict-oldest') return 'drop-oldest';
      return fb;
    };
    class BareScratchPool {
      constructor(o = {}) { this._maxSamples = _sPos(o.maxSamples, 1048576, 1, 16 * 1024 * 1024); this._slots = Object.create(null); this._allocations = 0; this._reuses = 0; }
      get allocations() { return this._allocations; }
      get reuses() { return this._reuses; }
      acquireFloat32(name, n) { const b = this.acquireFloat32Backing(name, n); return b.length === n ? b : b.subarray(0, n); }
      acquireFloat32Backing(name, n) {
        let s = this._slots[name];
        if (!s || s.length < n) { s = new Float32Array(Math.max(1, n)); this._slots[name] = s; this._allocations += 1; } else { this._reuses += 1; }
        return s;
      }
      resetStats() { this._allocations = 0; this._reuses = 0; }
      clear() { this._slots = Object.create(null); this._allocations = 0; this._reuses = 0; }
      getStats() { return { allocations: this._allocations, reuses: this._reuses, planarChannels: 0, planarCapacityFrames: 0, slotCount: 0 }; }
    }
    function bareExtract(samples, opts = {}) {
      const out = opts && opts.outResult ? opts.outResult : null;
      const ok = (pcm, copiedFromSab, sanitizedSamples) => out ? (out.ok = true, out.pcm = pcm, out.copiedFromSab = copiedFromSab, out.sanitizedSamples = sanitizedSamples, out.error = '', out) : { ok: true, pcm, copiedFromSab, sanitizedSamples };
      const err = (e) => out ? (out.ok = false, out.pcm = null, out.copiedFromSab = false, out.sanitizedSamples = 0, out.error = e, out) : { ok: false, error: e };
      if (!samples) return err('PCM samples missing or null');
      if (ArrayBuffer.isView(samples) && samples.buffer) {
        const fromSab = _isSab(samples.buffer);
        if (!fromSab && _isDetached(samples.buffer)) return err('PCM TypedArray backing ArrayBuffer is detached');
        const n = Math.floor(samples.byteLength / 4);
        const src = samples instanceof Float32Array ? samples : new Float32Array(samples.buffer, samples.byteOffset, n);
        const dst = fromSab ? (opts.scratch ? opts.scratch.acquireFloat32('extract', n) : new Float32Array(n)) : src;
        let san = 0;
        if (fromSab) { for (let i = 0; i < n; i++) { const v = src[i]; if (Number.isFinite(v)) dst[i] = v; else { dst[i] = 0; san += 1; } } }
        return ok(dst, fromSab, san);
      }
      return err('Unsupported PCM payload');
    }
    class BareGuestReader {
      constructor(d) {
        const sab = d.sab || d.buffer || (d.memory && d.memory.buffer);
        if (!_isSab(sab)) throw new TypeError('Guest PCM ring requires a SharedArrayBuffer');
        this._sab = sab;
        this._capacitySamples = d.capacitySamples || d.capacity || (d.capacityFrames * 2);
        this._capacityFrames = this._capacitySamples >>> 1;
        this._mask = this._capacitySamples - 1;
        this._channels = 2;
        this._sampleRate = _sRate(d.sampleRate !== undefined ? d.sampleRate : d.sample_rate);
        const dataOff = Number(d.dataByteOffset !== undefined ? d.dataByteOffset : d.base !== undefined ? d.base : d.dataOffset);
        const rOff = Number(d.readIndexByteOffset !== undefined ? d.readIndexByteOffset : d.read_index_ptr !== undefined ? d.read_index_ptr : d.readIndexOffset);
        const wOff = Number(d.writeIndexByteOffset !== undefined ? d.writeIndexByteOffset : d.write_index_ptr !== undefined ? d.write_index_ptr : d.writeIndexOffset);
        this._data = new Float32Array(sab, dataOff, this._capacitySamples);
        this._readCtrl = new Int32Array(sab, rOff, 1);
        this._writeCtrl = new Int32Array(sab, wOff, 1);
        this._fastCosineRamps = 0;
      }
      get sampleRate() { return this._sampleRate; }
      get channels() { return this._channels; }
      get capacitySamples() { return this._capacitySamples; }
      get capacityFrames() { return this._capacityFrames; }
      get fastCosineRamps() { return this._fastCosineRamps; }
      resetFadeState() {}
      destroy() { this._sab = null; this._data = null; this._readCtrl = null; this._writeCtrl = null; }
      availableFrames() {
        const w = Atomics.load(this._writeCtrl, 0) >>> 0;
        const r = Atomics.load(this._readCtrl, 0) >>> 0;
        const d = (w - r) >>> 0;
        return d >= 0x80000000 ? 0 : Math.min(d, this._capacitySamples) >>> 1;
      }
      trimToFrames(target) {
        const avail = this.availableFrames();
        if (avail <= target) return 0;
        const skip = avail - target;
        const r = Atomics.load(this._readCtrl, 0) >>> 0;
        Atomics.store(this._readCtrl, 0, ((r + skip * 2) >>> 0) | 0);
        return skip;
      }
      readInto(out, req, _opts, res) {
        const r0 = res || {};
        let r = Atomics.load(this._readCtrl, 0) >>> 0;
        const w = Atomics.load(this._writeCtrl, 0) >>> 0;
        const avail = Math.min((w - r) >>> 0, this._capacitySamples) >>> 1;
        const take = Math.min(req, avail);
        let peak = 0;
        for (let i = 0; i < take * 2; i++) {
          const v = this._data[(r + i) & this._mask];
          const s = Number.isFinite(v) ? v : 0;
          out[i] = s;
          const a = s < 0 ? -s : s;
          if (a > peak) peak = a;
        }
        if (take > 0) Atomics.store(this._readCtrl, 0, ((r + take * 2) >>> 0) | 0);
        r0.framesRead = take; r0.underrun = take < req; r0.underrunFrames = req - take;
        r0.overrun = false; r0.overrunDroppedFrames = 0; r0.clippedSamples = 0;
        r0.softClippedSamples = 0; r0.sanitizedSamples = 0; r0.underrunFade = false;
        r0.recoveryFade = false; r0.peakLevel = peak;
        return r0;
      }
    }
    class BareAudioRing {
      static create(cap = 16384, ch = 2, opts = {}) {
        const sab = new SharedArrayBuffer(32 + cap * ch * 4);
        return new BareAudioRing(sab, { ...opts, capacityFrames: cap, channels: ch, initialize: true });
      }
      constructor(sab, opts = {}) {
        this._sab = sab;
        this._ctrl = new Int32Array(sab, 0, 8);
        const cap = opts.capacityFrames || Atomics.load(this._ctrl, 2) || Math.floor((sab.byteLength - 32) / ((opts.channels || 2) * 4));
        const ch = opts.channels || Atomics.load(this._ctrl, 3) || 2;
        if (opts.initialize || Atomics.load(this._ctrl, 2) === 0) {
          Atomics.store(this._ctrl, 0, 0); Atomics.store(this._ctrl, 1, 0);
          Atomics.store(this._ctrl, 2, cap); Atomics.store(this._ctrl, 3, ch);
        }
        this._capacityFrames = cap; this._channels = ch; this._modulus = cap * 2;
        this._samples = new Float32Array(sab, 32, cap * ch);
        this._lastPushDroppedFrames = 0; this._lastPushOverflowed = false;
      }
      get sab() { return this._sab; }
      get capacityFrames() { return this._capacityFrames; }
      get channels() { return this._channels; }
      setVolume() {} setMuted() {} setDeclickFrames() {} setFadeCurve() {} setOverflowPolicy() {} setMaxFillRatio() {} setUnderrunRecoveryFrames() {}
      availableFrames() {
        let u = Atomics.load(this._ctrl, 0) - Atomics.load(this._ctrl, 1);
        if (u < 0) u += this._modulus;
        return Math.min(this._capacityFrames, Math.max(0, u));
      }
      freeFrames() { return this._capacityFrames - this.availableFrames(); }
      pushSamples(pcm, opts) {
        const req = typeof opts === 'number' ? opts : (opts && opts.frameCount !== undefined ? opts.frameCount : Math.floor(pcm.length / this._channels));
        const take = Math.min(req, this.freeFrames());
        const w = Atomics.load(this._ctrl, 0);
        const nw = (w + take) % this._modulus;
        Atomics.store(this._ctrl, 0, nw);
        this._lastPushDroppedFrames = req - take;
        this._lastPushOverflowed = this._lastPushDroppedFrames > 0;
        return take;
      }
      discardFrames(maxF) {
        const u = this.availableFrames();
        const d = maxF !== undefined ? Math.min(u, Math.max(0, Math.floor(maxF))) : u;
        const r = Atomics.load(this._ctrl, 1);
        Atomics.store(this._ctrl, 1, (r + d) % this._modulus);
        return d;
      }
      reset() { if (this._ctrl) { Atomics.store(this._ctrl, 0, 0); Atomics.store(this._ctrl, 1, 0); } }
      destroy() { this.reset(); this._samples = null; this._ctrl = null; this._sab = null; }
      getStats() {
        const av = this.availableFrames();
        return { capacityFrames: this._capacityFrames, channels: this._channels, availableFrames: av, freeFrames: this._capacityFrames - av, bufferFillPct: 0, volume: 1, muted: false, effectiveGain: 1, underruns: 0, underrunCount: 0, underrunFrames: 0, underrunRecoveries: 0, fadeOutCount: 0, fadeInCount: 0, fastCosineRamps: 0, scratchBufferReuses: 0, peakFillFrames: 0, minFillFrames: 0, avgFillRatio: 0, overflows: 0, overruns: 0, droppedFrames: 0 };
      }
    }
    return {
      OUTPUT_STATES: _OUTPUT_STATES,
      OVERFLOW_POLICIES: _OVERFLOW_POLICIES,
      isSharedArrayBuffer: _isSab,
      isDetachedArrayBuffer: _isDetached,
      sanitizeNonNegInt: _sNonNeg,
      sanitizePositiveInt: _sPos,
      clampVolume: _clampVol,
      sanitizeSampleRate: _sRate,
      normalizeOutputState: _normState,
      normalizeOverflowPolicy: _normPol,
      sanitizeDeclickFrames: (v, fb) => _sPos(v, fb, 0, 4096),
      sanitizeFadeCurve: (v, fb = 'linear') => (v === 'cosine' || v === 'linear' ? v : fb),
      clampTargetLatencyMs: (v, fb = 30) => (typeof v !== 'number' || !Number.isFinite(v) ? fb : Math.min(120, Math.max(10, v))),
      sanitizeMessageId: (id) => (typeof id === 'number' && Number.isFinite(id) ? id : typeof id === 'string' ? id.slice(0, 128) : undefined),
      sanitizeFillRatio: (v, fb = 1.0) => (typeof v !== 'number' || !Number.isFinite(v) || v <= 0 ? fb : Math.min(1, v)),
      sanitizeErrorMessage: (e) => String(e && e.message ? e.message : e || 'Unknown audio worker error').slice(0, 200),
      sanitizeTransferList: (t) => (Array.isArray(t) ? t.filter((x) => x && typeof x === 'object' && !_isSab(x) && !ArrayBuffer.isView(x) && !(x instanceof ArrayBuffer && _isDetached(x))) : []),
      detectDefaultOutputState: () => _OUTPUT_STATES.HEADLESS_DRAIN,
      PcmScratchPool: BareScratchPool,
      extractSafePcmSamples: bareExtract,
      GuestPcmRingReader: BareGuestReader,
      AudioRingBuffer: BareAudioRing,
      buildAudioTelemetrySnapshot: (src, o = {}) => {
        const s = src && typeof src.getStats === 'function' ? src.getStats() : src || {};
        return { type: 'audio-stats', timestamp: o.timestamp !== undefined ? o.timestamp : Date.now(), stats: { ...s, outputState: _normState(s.outputState) } };
      },
      buildEmptyRingStats: (w) => ({ capacityFrames: 0, channels: w.channels, availableFrames: 0, freeFrames: 0, bufferFillPct: 0, volume: w.volume, muted: w.muted, effectiveGain: w.effectiveGain(), underruns: 0, underrunCount: 0, underrunFrames: 0, underrunRecoveries: 0, fadeOutCount: 0, fadeInCount: 0, fastCosineRamps: 0, scratchBufferReuses: 0, peakFillFrames: 0, minFillFrames: 0, avgFillRatio: 0, overflows: 0, overruns: 0, droppedFrames: 0 }),
      extractRingSabFromMessage: (m) => (m && (m.ringSab != null ? m.ringSab : m.audioSab != null ? m.audioSab : m.sab != null ? m.sab : null)) || null,
      extractGuestRingDescriptor: (m) => (m && (m.ring || m.descriptor || (typeof m.attachGuestPcmRing === 'object' && m.attachGuestPcmRing) || m)),
      formatFirstGuestDrainMilestoneLabel: (f, r, p) => `[audio] first_guest_pcm_drain guest_frames_drained=${f} sampleRate=${r} peak=${Number.isFinite(p) ? p.toFixed(4) : '0.0000'}`,
    };
  }

  const fb = !dspMod || !ringMod ? createBareVmFallback() : null;

  // Bind extracted DSP constants & kernels with exact === identity when loaded.
  const DEFAULT_SAMPLE_RATE = dspMod ? dspMod.DEFAULT_SAMPLE_RATE : 48000;
  const MIN_SAMPLE_RATE = dspMod ? dspMod.MIN_SAMPLE_RATE : 8000;
  const MAX_SAMPLE_RATE = dspMod ? dspMod.MAX_SAMPLE_RATE : 384000;
  const DEFAULT_CHANNELS = dspMod ? dspMod.DEFAULT_CHANNELS : 2;
  const MAX_CHANNELS = dspMod ? dspMod.MAX_CHANNELS : 8;
  const DEFAULT_MAX_PCM_BYTES = dspMod ? dspMod.DEFAULT_MAX_PCM_BYTES : 4 * 1024 * 1024;
  const DEFAULT_DECLICK_FRAMES = dspMod ? dspMod.DEFAULT_DECLICK_FRAMES : 32;
  const MAX_DECLICK_FRAMES = dspMod ? dspMod.MAX_DECLICK_FRAMES : 4096;
  const DEFAULT_FADE_CURVE = dspMod ? dspMod.DEFAULT_FADE_CURVE : 'linear';
  const DEFAULT_SOFT_CLIP_KNEE = dspMod ? dspMod.DEFAULT_SOFT_CLIP_KNEE : 1.0;
  const ITU_BS775_CENTER_GAIN = dspMod ? dspMod.ITU_BS775_CENTER_GAIN : Math.SQRT1_2;
  const ITU_BS775_SURROUND_GAIN = dspMod ? dspMod.ITU_BS775_SURROUND_GAIN : Math.SQRT1_2;
  const ITU_BS775_LFE_GAIN = dspMod ? dspMod.ITU_BS775_LFE_GAIN : 0.0;
  const MAX_RESAMPLE_RATIO = dspMod ? dspMod.MAX_RESAMPLE_RATIO : 16;
  const DEFAULT_MAX_RESAMPLE_FRAMES = dspMod ? dspMod.DEFAULT_MAX_RESAMPLE_FRAMES : 524288;
  const SUPPORTED_DOWNMIX_CHANNELS = dspMod
    ? dspMod.SUPPORTED_DOWNMIX_CHANNELS
    : Object.freeze([1, 2, 4, 6, 8]);

  const clampVolume = dspMod ? dspMod.clampVolume : fb.clampVolume;
  const sanitizeNonNegInt = dspMod ? dspMod.sanitizeNonNegInt : fb.sanitizeNonNegInt;
  const sanitizePositiveInt = dspMod ? dspMod.sanitizePositiveInt : fb.sanitizePositiveInt;
  const sanitizeDeclickFrames = dspMod ? dspMod.sanitizeDeclickFrames : fb.sanitizeDeclickFrames;
  const sanitizeFadeCurve = dspMod ? dspMod.sanitizeFadeCurve : fb.sanitizeFadeCurve;
  const sanitizeSampleRate = dspMod ? dspMod.sanitizeSampleRate : fb.sanitizeSampleRate;
  const isSharedArrayBuffer = dspMod ? dspMod.isSharedArrayBuffer : fb.isSharedArrayBuffer;
  const isDetachedArrayBuffer = dspMod ? dspMod.isDetachedArrayBuffer : fb.isDetachedArrayBuffer;

  const PcmScratchPool = dspMod ? dspMod.PcmScratchPool : fb.PcmScratchPool;
  const deinterleavePcm = dspMod ? dspMod.deinterleavePcm : undefined;
  const interleavePcm = dspMod ? dspMod.interleavePcm : undefined;
  const extractSafePcmSamples = dspMod ? dspMod.extractSafePcmSamples : fb.extractSafePcmSamples;
  const extractPlanarPcmPayload = dspMod ? dspMod.extractPlanarPcmPayload : undefined;
  const clonePcmForTransfer = dspMod ? dspMod.clonePcmForTransfer : undefined;
  const softClipSample = dspMod ? dspMod.softClipSample : undefined;
  const applyFadeRamp = dspMod ? dspMod.applyFadeRamp : undefined;
  const applyHalfCosineFadeIn = dspMod ? dspMod.applyHalfCosineFadeIn : undefined;
  const applyLinearFadeIn = dspMod ? dspMod.applyLinearFadeIn : undefined;
  const applyHalfCosineTailFadeOut = dspMod ? dspMod.applyHalfCosineTailFadeOut : undefined;
  const applyLinearTailFadeOut = dspMod ? dspMod.applyLinearTailFadeOut : undefined;
  const sanitizeAndSoftLimitBuffer = dspMod ? dspMod.sanitizeAndSoftLimitBuffer : undefined;
  const downmixToStereo = dspMod ? dspMod.downmixToStereo : undefined;
  const resampleLinear = dspMod ? dspMod.resampleLinear : undefined;

  // Bind extracted SAB ring & protocol constants/helpers with exact === identity when loaded.
  const DEFAULT_CAPACITY_FRAMES = ringMod ? ringMod.DEFAULT_CAPACITY_FRAMES : 16384;
  const MAX_CAPACITY_FRAMES = ringMod ? ringMod.MAX_CAPACITY_FRAMES : 1048576;
  const DEFAULT_DRAIN_INTERVAL_MS = ringMod ? ringMod.DEFAULT_DRAIN_INTERVAL_MS : 20;
  const DEFAULT_ACTIVE_PUMP_INTERVAL_MS = ringMod ? ringMod.DEFAULT_ACTIVE_PUMP_INTERVAL_MS : 8;
  const MIN_DRAIN_INTERVAL_MS = ringMod ? ringMod.MIN_DRAIN_INTERVAL_MS : 4;
  const MAX_DRAIN_INTERVAL_MS = ringMod ? ringMod.MAX_DRAIN_INTERVAL_MS : 250;
  const MAX_DRAIN_ELAPSED_MS = ringMod ? ringMod.MAX_DRAIN_ELAPSED_MS : 100;
  const DEFAULT_TARGET_LATENCY_MS = ringMod ? ringMod.DEFAULT_TARGET_LATENCY_MS : 30;
  const MIN_TARGET_LATENCY_MS = ringMod ? ringMod.MIN_TARGET_LATENCY_MS : 10;
  const MAX_TARGET_LATENCY_MS = ringMod ? ringMod.MAX_TARGET_LATENCY_MS : 120;
  const OUTPUT_STATES = ringMod ? ringMod.OUTPUT_STATES : fb.OUTPUT_STATES;
  const OVERFLOW_POLICIES = ringMod ? ringMod.OVERFLOW_POLICIES : fb.OVERFLOW_POLICIES;
  const DEFAULT_OVERFLOW_POLICY = ringMod ? ringMod.DEFAULT_OVERFLOW_POLICY : OVERFLOW_POLICIES.DROP_TAIL;
  const DEFAULT_MAX_FILL_RATIO = ringMod ? ringMod.DEFAULT_MAX_FILL_RATIO : 1.0;
  const DEFAULT_UNDERRUN_RECOVERY_FRAMES = ringMod ? ringMod.DEFAULT_UNDERRUN_RECOVERY_FRAMES : 0;
  const GUEST_PCM_RING_DEFAULT_SAMPLE_RATE = ringMod ? ringMod.GUEST_PCM_RING_DEFAULT_SAMPLE_RATE : 48000;
  const GUEST_PCM_RING_CHANNELS = ringMod ? ringMod.GUEST_PCM_RING_CHANNELS : 2;
  const GUEST_PCM_RING_DEFAULT_CAPACITY_SAMPLES = ringMod ? ringMod.GUEST_PCM_RING_DEFAULT_CAPACITY_SAMPLES : 1 << 17;
  const GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES = ringMod ? ringMod.GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES : 480;
  const GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES = ringMod ? ringMod.GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES : 4096;
  const GUEST_PCM_RING_MAX_QUANTUM_FRAMES = ringMod ? ringMod.GUEST_PCM_RING_MAX_QUANTUM_FRAMES : 65536;
  const GUEST_TRIM_CROSSFADE_FRAMES = ringMod ? ringMod.GUEST_TRIM_CROSSFADE_FRAMES : 64;
  const GUEST_HIGH_WATERMARK_MS = ringMod ? ringMod.GUEST_HIGH_WATERMARK_MS : 250;
  const GUEST_TARGET_WATERMARK_MS = ringMod ? ringMod.GUEST_TARGET_WATERMARK_MS : 96;
  const GUEST_RESUME_HIGH_WATERMARK_MS = ringMod ? ringMod.GUEST_RESUME_HIGH_WATERMARK_MS : 120;
  const GUEST_RESUME_TARGET_WATERMARK_MS = ringMod ? ringMod.GUEST_RESUME_TARGET_WATERMARK_MS : 80;
  const GUEST_THROTTLED_DRAIN_HIGH_WATERMARK_MS = ringMod ? ringMod.GUEST_THROTTLED_DRAIN_HIGH_WATERMARK_MS : 200;
  const ACTIVE_STALL_EVICT_MS = ringMod ? ringMod.ACTIVE_STALL_EVICT_MS : 60;
  const ACTIVE_STALL_EVICT_MAX_TICKS = ringMod ? ringMod.ACTIVE_STALL_EVICT_MAX_TICKS : 16;
  const PROGRESS_CHANNEL_NAME = ringMod ? ringMod.PROGRESS_CHANNEL_NAME : 'game-progress';
  const DEFAULT_TELEMETRY_BROADCAST_INTERVAL_MS = ringMod ? ringMod.DEFAULT_TELEMETRY_BROADCAST_INTERVAL_MS : 1000;
  const MIN_TELEMETRY_BROADCAST_INTERVAL_MS = ringMod ? ringMod.MIN_TELEMETRY_BROADCAST_INTERVAL_MS : 50;
  const MAX_TELEMETRY_BROADCAST_INTERVAL_MS = ringMod ? ringMod.MAX_TELEMETRY_BROADCAST_INTERVAL_MS : 60000;
  const HDR_READ_CURSOR = ringMod ? ringMod.HDR_READ_CURSOR : 1;
  const RING_HEADER_BYTES = ringMod ? ringMod.RING_HEADER_BYTES : 32;

  const clampTargetLatencyMs = ringMod ? ringMod.clampTargetLatencyMs : fb.clampTargetLatencyMs;
  const sanitizeMessageId = ringMod ? ringMod.sanitizeMessageId : fb.sanitizeMessageId;
  const normalizeOutputState = ringMod ? ringMod.normalizeOutputState : fb.normalizeOutputState;
  const detectDefaultOutputState = ringMod ? ringMod.detectDefaultOutputState : fb.detectDefaultOutputState;
  const normalizeOverflowPolicy = ringMod ? ringMod.normalizeOverflowPolicy : fb.normalizeOverflowPolicy;
  const sanitizeFillRatio = ringMod ? ringMod.sanitizeFillRatio : fb.sanitizeFillRatio;
  const sanitizeErrorMessage = ringMod ? ringMod.sanitizeErrorMessage : fb.sanitizeErrorMessage;
  const sanitizeTransferList = ringMod ? ringMod.sanitizeTransferList : fb.sanitizeTransferList;
  const buildAudioTelemetrySnapshot = ringMod ? ringMod.buildAudioTelemetrySnapshot : fb.buildAudioTelemetrySnapshot;
  const buildEmptyRingStats = ringMod ? ringMod.buildEmptyRingStats : fb.buildEmptyRingStats;
  const extractRingSabFromMessage = ringMod ? ringMod.extractRingSabFromMessage : fb.extractRingSabFromMessage;
  const extractGuestRingDescriptor = ringMod ? ringMod.extractGuestRingDescriptor : fb.extractGuestRingDescriptor;
  const formatFirstGuestDrainMilestoneLabel = ringMod
    ? ringMod.formatFirstGuestDrainMilestoneLabel
    : fb.formatFirstGuestDrainMilestoneLabel;
  const GuestPcmRingReader = ringMod ? ringMod.GuestPcmRingReader : fb.GuestPcmRingReader;
  const AudioRingBuffer = ringMod ? ringMod.AudioRingBuffer : fb.AudioRingBuffer;

  const DRAIN_FORCE_TRUE = Object.freeze({ force: true });
  const DRAIN_FORCE_FALSE = Object.freeze({ force: false });
  const EMPTY_CHANNELS_ARRAY = Object.freeze([]);

  /**
   * Audio mixer worker controller managing initialization, SAB ring buffer I/O,
   * bounded headless/autoplay-suspended draining, payload hardening, master
   * volume/mute state, and sanitized `audio-stats` telemetry.
   */
  class AudioMixerWorker {
    constructor(postMessageFn = null, options = {}) {
      this._postMessage =
        typeof postMessageFn === 'function' ? postMessageFn : () => {};
      const opts = options && typeof options === 'object' ? options : {};

      this._now = typeof opts.now === 'function' ? opts.now : () => Date.now();
      this._setInterval =
        typeof opts.setIntervalFn === 'function'
          ? opts.setIntervalFn
          : typeof setInterval === 'function'
            ? (fn, ms) => setInterval(fn, ms)
            : null;
      this._clearInterval =
        typeof opts.clearIntervalFn === 'function'
          ? opts.clearIntervalFn
          : typeof clearInterval === 'function'
            ? (id) => clearInterval(id)
            : null;

      this._maxPcmBytes = sanitizePositiveInt(
        opts.maxPcmBytes,
        DEFAULT_MAX_PCM_BYTES,
        Float32Array.BYTES_PER_ELEMENT,
        64 * 1024 * 1024
      );
      this._declickFrames = sanitizeDeclickFrames(
        opts.declickFrames,
        DEFAULT_DECLICK_FRAMES
      );
      this._fadeCurve = sanitizeFadeCurve(
        opts.fadeCurve,
        opts.cosineRamp === true ? 'cosine' : DEFAULT_FADE_CURVE
      );
      this._guestFadeCurve = sanitizeFadeCurve(
        opts.guestFadeCurve !== undefined ? opts.guestFadeCurve : opts.fadeCurve,
        'cosine'
      );
      this._targetLatencyMs = clampTargetLatencyMs(
        opts.targetLatencyMs,
        DEFAULT_TARGET_LATENCY_MS
      );
      this._targetLatencyConfigured = opts.targetLatencyMs !== undefined;
      this._autoDrain = opts.autoDrain !== undefined ? Boolean(opts.autoDrain) : true;
      const defaultDrainInterval = this._targetLatencyConfigured
        ? sanitizePositiveInt(
            Math.floor(this._targetLatencyMs / 2),
            DEFAULT_DRAIN_INTERVAL_MS,
            MIN_DRAIN_INTERVAL_MS,
            MAX_DRAIN_INTERVAL_MS
          )
        : DEFAULT_DRAIN_INTERVAL_MS;
      this._drainIntervalMs = sanitizePositiveInt(
        opts.drainIntervalMs,
        defaultDrainInterval,
        MIN_DRAIN_INTERVAL_MS,
        MAX_DRAIN_INTERVAL_MS
      );
      this._explicitDrainInterval = opts.drainIntervalMs !== undefined;
      this._activeTimerIntervalMs = null;
      this._explicitMaxDrainFramesPerTick =
        typeof opts.maxDrainFramesPerTick === 'number' &&
        Number.isFinite(opts.maxDrainFramesPerTick) &&
        opts.maxDrainFramesPerTick > 0
          ? Math.floor(opts.maxDrainFramesPerTick)
          : null;

      this._hasExplicitOutputState =
        opts.outputState !== undefined || opts.headless !== undefined;
      if (opts.outputState !== undefined) {
        this.outputState = normalizeOutputState(opts.outputState, OUTPUT_STATES.HEADLESS_DRAIN);
      } else if (opts.headless === true) {
        this.outputState = OUTPUT_STATES.HEADLESS_DRAIN;
      } else {
        this.outputState = detectDefaultOutputState();
      }

      this._softClip = opts.softClip !== undefined ? Boolean(opts.softClip) : false;
      const rawKnee =
        opts.limiterKnee !== undefined
          ? opts.limiterKnee
          : opts.softClipKnee !== undefined
            ? opts.softClipKnee
            : DEFAULT_SOFT_CLIP_KNEE;
      this._limiterKnee =
        typeof rawKnee === 'number' && Number.isFinite(rawKnee) && rawKnee >= 0 && rawKnee <= 1.0
          ? rawKnee
          : DEFAULT_SOFT_CLIP_KNEE;

      this._overflowPolicy = normalizeOverflowPolicy(
        opts.overflowPolicy,
        DEFAULT_OVERFLOW_POLICY
      );
      this._maxFillRatio = sanitizeFillRatio(opts.maxFillRatio, DEFAULT_MAX_FILL_RATIO);
      this._underrunRecoveryFrames = sanitizeNonNegInt(
        opts.underrunRecoveryFrames,
        DEFAULT_UNDERRUN_RECOVERY_FRAMES
      );

      this._scratchPool = new PcmScratchPool({
        maxSamples: Math.max(1, Math.floor(this._maxPcmBytes / Float32Array.BYTES_PER_ELEMENT)),
      });
      this._extractResult = {
        ok: false,
        pcm: null,
        copiedFromSab: false,
        sanitizedSamples: 0,
        channels: 0,
        error: '',
      };
      this._extractOpts = {
        maxPcmBytes: this._maxPcmBytes,
        scratch: this._scratchPool,
        outResult: this._extractResult,
      };
      this._dmStats = {
        downmixedFrames: 0,
        clippedSamples: 0,
        nanSanitizedSamples: 0,
        peakLevel: 0.0,
      };
      this._downmixOpts = {
        centerGain: undefined,
        surroundGain: undefined,
        lfeGain: undefined,
        softClip: true,
        limiterKnee: this._limiterKnee,
        scratch: this._scratchPool,
        stats: this._dmStats,
      };
      this._rsStats = {
        resampledFrames: 0,
        nanSanitizedSamples: 0,
        clippedSamples: 0,
      };
      this._pushOpts = {
        frameCount: 0,
        overflowPolicy: this._overflowPolicy,
        maxFillFrames: undefined,
      };
      this._pullPlanarResult = {
        framesRead: 0,
        channels: [],
        frameCount: 0,
      };

      this.initialized = false;
      this.sampleRate = DEFAULT_SAMPLE_RATE;
      this.channels = DEFAULT_CHANNELS;
      this.volume = 1.0;
      this.muted = false;
      this.ring = null;
      this._hasExternalRingSab = false;
      this._stalledFullTicks = 0;
      this._stalledFullSinceMs = null;
      this._lastObservedReadCursor = null;
      this.totalPushedFrames = 0;
      this.totalPulledFrames = 0;
      this.framesDrained = 0;
      this._packetsReceived = 0;
      this._framesDecoded = 0;
      this._droppedPackets = 0;
      this._drainTicks = 0;
      this._overruns = 0;
      this._rejectedPackets = 0;
      this._sabCopiedPackets = 0;
      this._sanitizedSamples = 0;
      this._downmixedFrames = 0;
      this._resampledFrames = 0;
      this._clippedSamples = 0;
      this._softClippedSamples = 0;
      this._zeroAllocDrains = 0;
      this._fastCosineRamps = 0;
      this._activeVoicePeak = 0;
      this._resamplerState = {
        phase: 0.0,
        prevCount: 0,
        prevChannels: 0,
        prevFrames: new Float32Array(2 * MAX_CHANNELS),
      };
      this._lastResampleSrcRate = null;
      this._drainTimer = null;
      this._lastDrainMs = null;

      // W235: Attached R40 host stereo PCM ring reader state & telemetry.
      this._guestRing = null;
      this._guestRingSoftClip = false;
      this._guestRingLimiterKnee = this._limiterKnee;
      this._guestRingQuantumFrames = GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES;
      this._guestRingExplicitQuantum = false;
      this._guestRingAutoPump = false;
      this._guestResamplerState = {
        phase: 0.0,
        prevCount: 0,
        prevChannels: 0,
        prevFrames: new Float32Array(2 * GUEST_PCM_RING_CHANNELS),
      };
      this._guestFramesDrained = 0;
      this._guestUnderruns = 0;
      this._guestUnderrunFrames = 0;
      this._guestOverruns = 0;
      this._guestOverrunFrames = 0;
      this._guestPeakLevel = 0.0;
      this._guestUnderrunFadeCount = 0;
      this._guestRecoveryFadeCount = 0;
      this._guestTrimmedFrames = 0;
      this._guestTrimCount = 0;
      this._guestHighWatermarkFrames = 0;
      this._guestTargetWatermarkFrames = 0;
      this._guestResumeHighWatermarkFrames = 0;
      this._guestResumeTargetWatermarkFrames = 0;
      this._directResampleLastFrame = new Float32Array(GUEST_PCM_RING_CHANNELS);
      this._directResampleHasActive = false;
      this._directResampleInUnderrun = false;
      this._directResampleFadeOutPos = 0;
      this._directResampleFadeOutTotal = 0;
      this._directResampleFadeInPos = 0;
      this._directResampleFadeInTotal = 0;
      this._inDrainTick = false;

      // O43 (#1028/#663): Live BroadcastChannel audio-stats telemetry state.
      this._telemetryBroadcast =
        opts.telemetryBroadcast !== undefined
          ? Boolean(opts.telemetryBroadcast)
          : opts.BroadcastChannelCtor !== undefined || opts.broadcastChannelName !== undefined;
      this._broadcastChannelName =
        typeof opts.broadcastChannelName === 'string' && opts.broadcastChannelName.length > 0
          ? opts.broadcastChannelName
          : PROGRESS_CHANNEL_NAME;
      this._BroadcastChannelCtor =
        typeof opts.BroadcastChannelCtor === 'function' ? opts.BroadcastChannelCtor : null;
      this._telemetryBroadcastIntervalMs = sanitizePositiveInt(
        opts.telemetryBroadcastIntervalMs,
        DEFAULT_TELEMETRY_BROADCAST_INTERVAL_MS,
        MIN_TELEMETRY_BROADCAST_INTERVAL_MS,
        MAX_TELEMETRY_BROADCAST_INTERVAL_MS
      );
      this._lastTelemetryBroadcastMs = null;
      this._lastBroadcastFramesDrained = -1;
      this._lastBroadcastGuestFramesDrained = -1;
      this._firstGuestDrainBroadcasted = false;
      this._telemetryBroadcastCount = 0;
      // W365 (#663): Reuse one persistent BroadcastChannel('game-progress') instead of
      // constructing/closing a new Mojo IPC channel on every audio-stats broadcast.
      this._telemetryChannel = null;
      this._telemetryChannelCtor = null;
      this._telemetryChannelName = null;
      this._snapshotOpts = { timestamp: 0 };
      this._nowOpts = { now: this._now };
      this._stateOptsScratch = { sampleRate: undefined, resyncBacklog: false };
      this._broadcastStatsScratch = {};
      this._statsScratch = null;
      this._drainGuestOutResult = {
        framesDrained: 0,
        requestedFrames: 0,
        pushedFrames: 0,
        droppedFrames: 0,
        underrun: false,
        underrunFrames: 0,
        overrun: false,
        overrunDroppedFrames: 0,
        peakLevel: 0.0,
        zeroAlloc: true,
        sanitizedNonFiniteSamples: 0,
        softClippedSamples: 0,
      };
      this._resampleOpts = {
        srcFrames: 0,
        state: null,
        maxOutputFrames: 0,
        targetOutputFrames: 0,
        scratch: this._scratchPool,
        stats: this._rsStats,
        softClip: false,
        limiterKnee: this._limiterKnee,
      };
      this._onDrainTimerTick = () => {
        try {
          if (
            this.outputState === OUTPUT_STATES.HEADLESS_DRAIN ||
            this.outputState === OUTPUT_STATES.SUSPENDED
          ) {
            this.drainTick();
          } else if (this._guestRing !== null && this._guestRingAutoPump) {
            this._pumpActiveGuestTick();
          }
        } catch (_err) {
          // Never throw from background drain timer.
        }
      };
      this._guestReadOpts = {
        softClip: false,
        limiterKnee: this._limiterKnee,
        fillSilence: true,
        declickFrames: this._declickFrames,
        fadeCurve: this._guestFadeCurve,
      };
      this._guestReadScratch = {
        framesRead: 0,
        underrun: false,
        underrunFrames: 0,
        overrun: false,
        overrunDroppedFrames: 0,
        clippedSamples: 0,
        softClippedSamples: 0,
        sanitizedSamples: 0,
        underrunFade: false,
        recoveryFade: false,
        peakLevel: 0.0,
      };

      if (typeof opts.initialScratchFrames === 'number' && opts.initialScratchFrames > 0) {
        const initFrames = sanitizeNonNegInt(opts.initialScratchFrames, 0);
        if (initFrames > 0) {
          this._scratchPool.acquirePlanar(this.channels, initFrames);
        }
      }
    }

    _safePostMessage(payload, transfer) {
      const hasTransfer = Array.isArray(transfer) && transfer.length > 0;
      const safeTransfer = hasTransfer ? sanitizeTransferList(transfer) : null;
      try {
        if (safeTransfer !== null && safeTransfer.length > 0) {
          this._postMessage(payload, safeTransfer);
        } else {
          this._postMessage(payload);
        }
      } catch (_err) {
        if (safeTransfer !== null && safeTransfer.length > 0) {
          try {
            this._postMessage(payload);
          } catch (_fallbackErr) {
            // Never allow postMessage errors to crash the audio worker.
          }
        }
      }
    }

    _defaultMaxDrainFramesPerTick() {
      return Math.max(128, Math.ceil((this.sampleRate * MAX_DRAIN_ELAPSED_MS) / 1000));
    }

    _effectiveMaxDrainFramesPerTick() {
      if (this._explicitMaxDrainFramesPerTick !== null) {
        return this._explicitMaxDrainFramesPerTick;
      }
      return this._defaultMaxDrainFramesPerTick();
    }

    _shouldDrain() {
      return (
        this.outputState === OUTPUT_STATES.HEADLESS_DRAIN ||
        this.outputState === OUTPUT_STATES.SUSPENDED
      );
    }

    _shouldRunTimer() {
      return this._shouldDrain() || (this._guestRing !== null && this._guestRingAutoPump);
    }

    _resolveBroadcastChannelCtor() {
      if (typeof this._BroadcastChannelCtor === 'function') {
        return this._BroadcastChannelCtor;
      }
      if (typeof self !== 'undefined' && typeof self.BroadcastChannel === 'function') {
        return self.BroadcastChannel;
      }
      if (typeof BroadcastChannel === 'function') {
        return BroadcastChannel;
      }
      return null;
    }

    _getTelemetryChannel() {
      const ctor = this._resolveBroadcastChannelCtor();
      if (
        !ctor ||
        typeof this._broadcastChannelName !== 'string' ||
        this._broadcastChannelName.length === 0
      ) {
        return null;
      }
      if (
        this._telemetryChannel !== null &&
        this._telemetryChannelCtor === ctor &&
        this._telemetryChannelName === this._broadcastChannelName
      ) {
        return this._telemetryChannel;
      }
      this._closeTelemetryChannel();
      try {
        const ch = new ctor(this._broadcastChannelName);
        if (!ch || typeof ch.postMessage !== 'function') {
          if (ch && typeof ch.close === 'function') {
            try {
              ch.close();
            } catch (_closeErr) {
              // Ignore BroadcastChannel close errors.
            }
          }
          return null;
        }
        this._telemetryChannel = ch;
        this._telemetryChannelCtor = ctor;
        this._telemetryChannelName = this._broadcastChannelName;
        return ch;
      } catch (_err) {
        return null;
      }
    }

    _closeTelemetryChannel() {
      const ch = this._telemetryChannel;
      this._telemetryChannel = null;
      this._telemetryChannelCtor = null;
      this._telemetryChannelName = null;
      if (ch && typeof ch.close === 'function') {
        try {
          ch.close();
        } catch (_err) {
          // Ignore BroadcastChannel close errors during teardown/reset.
        }
      }
    }

    _postTelemetryMessage(payload) {
      const ch = this._getTelemetryChannel();
      if (!ch) {
        return false;
      }
      try {
        ch.postMessage(payload);
        return true;
      } catch (_err) {
        this._closeTelemetryChannel();
        return false;
      }
    }

    _publishAudioStatsInternal(force, milestone, nowMs) {
      if (!this._telemetryBroadcast) {
        return false;
      }
      const framesChanged =
        this.framesDrained !== this._lastBroadcastFramesDrained ||
        this._guestFramesDrained !== this._lastBroadcastGuestFramesDrained;
      if (!force && !milestone) {
        if (!framesChanged) {
          return false;
        }
        if (
          this._lastTelemetryBroadcastMs !== null &&
          nowMs - this._lastTelemetryBroadcastMs < this._telemetryBroadcastIntervalMs
        ) {
          return false;
        }
      }
      if (!this._getTelemetryChannel()) {
        return false;
      }
      this._snapshotOpts.timestamp = nowMs;
      const snapshot = buildAudioTelemetrySnapshot(
        this._fillStatsInto(this._broadcastStatsScratch),
        this._snapshotOpts
      );
      const sent = this._postTelemetryMessage(snapshot);
      if (!sent) {
        return false;
      }
      if (milestone && this._guestFramesDrained > 0) {
        const rate = this._guestRing ? this._guestRing.sampleRate : this.sampleRate;
        this._postTelemetryMessage({
          label: formatFirstGuestDrainMilestoneLabel(
            this._guestFramesDrained,
            rate,
            this._guestPeakLevel
          ),
        });
      }
      this._lastTelemetryBroadcastMs = nowMs;
      this._lastBroadcastFramesDrained = this.framesDrained;
      this._lastBroadcastGuestFramesDrained = this._guestFramesDrained;
      this._telemetryBroadcastCount += 1;
      return true;
    }

    _publishAudioStats(options) {
      if (!this._telemetryBroadcast) {
        return false;
      }
      const force = Boolean(options && options.force);
      const milestone = Boolean(options && options.milestone);
      const nowMs =
        options && typeof options.nowMs === 'number' && Number.isFinite(options.nowMs)
          ? options.nowMs
          : this._now();
      return this._publishAudioStatsInternal(force, milestone, nowMs);
    }

    _maybeBroadcastAudioStats(nowMs) {
      if (!this._telemetryBroadcast) {
        return false;
      }
      if (this._guestFramesDrained > 0 && !this._firstGuestDrainBroadcasted) {
        this._firstGuestDrainBroadcasted = true;
        return this._publishAudioStatsInternal(true, true, nowMs);
      }
      if (
        this.framesDrained === this._lastBroadcastFramesDrained &&
        this._guestFramesDrained === this._lastBroadcastGuestFramesDrained
      ) {
        return false;
      }
      if (
        this._lastTelemetryBroadcastMs !== null &&
        nowMs - this._lastTelemetryBroadcastMs < this._telemetryBroadcastIntervalMs
      ) {
        return false;
      }
      return this._publishAudioStatsInternal(false, false, nowMs);
    }

    _effectiveTimerIntervalMs() {
      if (this._explicitDrainInterval) {
        return this._drainIntervalMs;
      }
      if (
        this.outputState === OUTPUT_STATES.ACTIVE &&
        this._guestRing !== null &&
        this._guestRingAutoPump
      ) {
        if (this._targetLatencyConfigured) {
          return this._drainIntervalMs < DEFAULT_ACTIVE_PUMP_INTERVAL_MS
            ? this._drainIntervalMs
            : DEFAULT_ACTIVE_PUMP_INTERVAL_MS;
        }
        return DEFAULT_ACTIVE_PUMP_INTERVAL_MS;
      }
      return this._drainIntervalMs;
    }

    _startDrainTimer() {
      this._stopDrainTimer();
      if (!this.initialized || !this.ring || !this._autoDrain || !this._shouldRunTimer()) {
        return;
      }
      if (!this._setInterval) {
        return;
      }
      const intervalMs = this._effectiveTimerIntervalMs();
      this._lastDrainMs = this._now();
      const handle = this._setInterval(this._onDrainTimerTick, intervalMs);
      if (handle && typeof handle.unref === 'function') {
        handle.unref();
      }
      this._drainTimer = handle;
      this._activeTimerIntervalMs = intervalMs;
    }

    _stopDrainTimer() {
      if (this._drainTimer !== null && this._clearInterval) {
        try {
          this._clearInterval(this._drainTimer);
        } catch (_err) {
          // Ignore clearInterval failures during teardown.
        }
      }
      this._drainTimer = null;
      this._activeTimerIntervalMs = null;
    }

    _resetDirectResampleState() {
      this._guestResamplerState.phase = 0.0;
      this._guestResamplerState.prevCount = 0;
      this._guestResamplerState.prevChannels = 0;
      this._directResampleFadeOutPos = 0;
      this._directResampleFadeOutTotal = 0;
      this._directResampleFadeInPos = 0;
      this._directResampleFadeInTotal = 0;
      this._directResampleHasActive = false;
      this._directResampleInUnderrun = false;
      this._directResampleLastFrame[0] = 0.0;
      this._directResampleLastFrame[1] = 0.0;
    }

    setSampleRate(sampleRate) {
      if (
        typeof sampleRate !== 'number' ||
        !Number.isFinite(sampleRate) ||
        sampleRate < MIN_SAMPLE_RATE ||
        sampleRate > MAX_SAMPLE_RATE
      ) {
        return this.sampleRate;
      }
      const nextRate = Math.floor(sampleRate);
      if (this._guestRing) {
        const rateRatio = this._guestRing.sampleRate / nextRate;
        if (rateRatio > MAX_RESAMPLE_RATIO || 1.0 / rateRatio > MAX_RESAMPLE_RATIO) {
          throw new RangeError(
            `Guest PCM ring sampleRate ratio (${this._guestRing.sampleRate} -> ${nextRate}) exceeds ${MAX_RESAMPLE_RATIO}x guard`
          );
        }
      }
      if (nextRate !== this.sampleRate) {
        this.sampleRate = nextRate;
        this._resetDirectResampleState();
        this._resamplerState.phase = 0.0;
        this._resamplerState.prevCount = 0;
        this._resamplerState.prevChannels = 0;
        this._lastResampleSrcRate = null;
        if (this._guestRing && this._guestRing.sampleRate !== nextRate) {
          const maxScratchFrames = Math.max(
            1,
            Math.floor(this._scratchPool._maxSamples / GUEST_PCM_RING_CHANNELS)
          );
          const quantumCap = Math.min(GUEST_PCM_RING_MAX_QUANTUM_FRAMES, maxScratchFrames);
          const basePrewarmFrames = Math.min(
            Math.max(this._guestRingQuantumFrames, GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES),
            quantumCap
          );
          const resampledPrewarmFrames = Math.min(
            Math.max(
              basePrewarmFrames,
              Math.ceil((basePrewarmFrames * nextRate) / this._guestRing.sampleRate) + 4
            ),
            quantumCap
          );
          this._scratchPool.acquireFloat32Backing(
            'resample',
            resampledPrewarmFrames * GUEST_PCM_RING_CHANNELS
          );
        }
      }
      return this.sampleRate;
    }

    /**
     * Attaches (or swaps) the shared AudioRingBuffer SAB shared with the main-thread
     * AudioEngine / AudioWorkletProcessor WITHOUT losing an already-attached guest
     * PCM ring (`playgta6_audio_ring`) or wiping guest drain telemetry.
     *
     * @param {SharedArrayBuffer} ringSab
     * @param {object} [options]
     */
    attachRingSab(ringSab, options = {}) {
      if (typeof SharedArrayBuffer === 'undefined' || !isSharedArrayBuffer(ringSab)) {
        throw new TypeError('Invalid ringSab: expected SharedArrayBuffer');
      }
      const opts = options && typeof options === 'object' ? options : {};
      const nextChannels = sanitizePositiveInt(
        opts.channels,
        this.channels || DEFAULT_CHANNELS,
        1,
        MAX_CHANNELS
      );
      let nextRing;
      if (
        this.ring &&
        this.ring.sab === ringSab &&
        this.ring.channels === nextChannels
      ) {
        nextRing = this.ring;
        nextRing.setVolume(this.volume);
        nextRing.setMuted(this.muted);
        nextRing.setDeclickFrames(this._declickFrames);
        nextRing.setFadeCurve(this._fadeCurve);
        nextRing.setOverflowPolicy(this._overflowPolicy);
        nextRing.setMaxFillRatio(this._maxFillRatio);
        nextRing.setUnderrunRecoveryFrames(this._underrunRecoveryFrames);
      } else {
        nextRing = new AudioRingBuffer(ringSab, {
          channels: nextChannels,
          volume: this.volume,
          muted: this.muted,
          declickFrames: this._declickFrames,
          fadeCurve: this._fadeCurve,
          overflowPolicy: this._overflowPolicy,
          maxFillRatio: this._maxFillRatio,
          underrunRecoveryFrames: this._underrunRecoveryFrames,
        });
      }

      if (opts.sampleRate !== undefined) {
        this.setSampleRate(opts.sampleRate);
      }

      const prevState = this.outputState;
      this.ring = nextRing;
      this.channels = nextRing.channels;
      this.initialized = true;
      this._hasExternalRingSab = true;
      this._stalledFullTicks = 0;
      this._stalledFullSinceMs = null;
      this._lastObservedReadCursor = null;

      if (typeof opts.outputState === 'string') {
        this.outputState = normalizeOutputState(opts.outputState, OUTPUT_STATES.ACTIVE);
      } else if (typeof opts.state === 'string') {
        this.outputState = normalizeOutputState(opts.state, OUTPUT_STATES.ACTIVE);
      } else if (typeof opts.audioContextState === 'string') {
        this.outputState = normalizeOutputState(opts.audioContextState, OUTPUT_STATES.ACTIVE);
      } else if (opts.headless === true) {
        this.outputState = OUTPUT_STATES.HEADLESS_DRAIN;
      } else if (this.outputState === OUTPUT_STATES.HEADLESS_DRAIN) {
        this.outputState = OUTPUT_STATES.ACTIVE;
      }

      if (
        this.outputState === OUTPUT_STATES.ACTIVE &&
        (prevState !== OUTPUT_STATES.ACTIVE || opts.resyncBacklog === true) &&
        this._guestRing
      ) {
        this._resetDirectResampleState();
        this._trimGuestBacklog(
          this._guestResumeHighWatermarkFrames,
          this._guestResumeTargetWatermarkFrames,
          false
        );
      }

      if (this._shouldRunTimer()) {
        const desiredInterval = this._effectiveTimerIntervalMs();
        if (this._drainTimer === null || this._activeTimerIntervalMs !== desiredInterval) {
          this._startDrainTimer();
        }
      } else {
        this._stopDrainTimer();
      }

      if (
        this.outputState === OUTPUT_STATES.ACTIVE &&
        this.ring &&
        this._guestRing &&
        this._guestRingAutoPump &&
        this._guestRing.availableFrames() > 0
      ) {
        this._pumpActiveGuestTick(this._now());
      }

      this._publishAudioStatsInternal(true, false, this._now());

      return {
        attached: true,
        ringSabAttached: true,
        outputState: this.outputState,
        sampleRate: this.sampleRate,
        channels: this.channels,
        capacityFrames: this.ring.capacityFrames,
        guestRingAttached: this._guestRing !== null,
      };
    }

    _trimGuestBacklog(highWatermarkFrames, targetFrames, withCrossfade = true) {
      if (!this._guestRing) {
        return 0;
      }
      const avail = this._guestRing.availableFrames();
      if (avail <= highWatermarkFrames) {
        return 0;
      }
      const safeTarget = targetFrames < highWatermarkFrames ? targetFrames : highWatermarkFrames;
      const trimmed = this._guestRing.trimToFrames(
        safeTarget,
        withCrossfade ? GUEST_TRIM_CROSSFADE_FRAMES : 0
      );
      if (trimmed > 0) {
        this._guestTrimmedFrames += trimmed;
        this._guestTrimCount += 1;
      }
      return trimmed;
    }

    setOutputState(state, options = null) {
      if (options && typeof options === 'object' && options.sampleRate !== undefined) {
        this.setSampleRate(options.sampleRate);
      }
      const prevState = this.outputState;
      this.outputState = normalizeOutputState(state, OUTPUT_STATES.HEADLESS_DRAIN);
      const resyncRequested = Boolean(options && typeof options === 'object' && options.resyncBacklog);
      if (this.outputState !== prevState) {
        this._stalledFullTicks = 0;
        this._stalledFullSinceMs = null;
        this._lastObservedReadCursor = null;
      }
      let shouldPumpNow = false;
      if (
        this.outputState === OUTPUT_STATES.ACTIVE &&
        (prevState !== OUTPUT_STATES.ACTIVE || resyncRequested) &&
        this._guestRing
      ) {
        this._resetDirectResampleState();
        this._trimGuestBacklog(
          this._guestResumeHighWatermarkFrames,
          this._guestResumeTargetWatermarkFrames,
          false
        );
        shouldPumpNow = Boolean(this.ring && this._guestRingAutoPump);
      }
      if (this._shouldRunTimer()) {
        const desiredInterval = this._effectiveTimerIntervalMs();
        if (this._drainTimer === null || this._activeTimerIntervalMs !== desiredInterval) {
          this._startDrainTimer();
        }
      } else {
        this._stopDrainTimer();
      }
      if (shouldPumpNow && this._guestRing && this._guestRing.availableFrames() > 0) {
        this._pumpActiveGuestTick(this._now());
      }
      return this.outputState;
    }

    /**
     * Executes one time-paced bounded drain step in headless or suspended mode.
     * Advances the SAB ring read cursor by at most the real-time frame budget
     * for the elapsed interval (capped by maxDrainFramesPerTick).
     *
     * @param {number} [nowMs] Optional monotonic timestamp in ms.
     * @returns {number} Number of frames drained.
     */
    drainTick(nowMs) {
      if (!this.ring || !this._shouldDrain()) {
        return 0;
      }
      const now =
        typeof nowMs === 'number' && Number.isFinite(nowMs) ? nowMs : this._now();
      let rawElapsedMs;
      let elapsedMs;
      if (this._lastDrainMs === null) {
        rawElapsedMs = this._drainIntervalMs;
        elapsedMs = this._drainIntervalMs;
      } else {
        rawElapsedMs = now - this._lastDrainMs;
        elapsedMs = rawElapsedMs;
        if (!Number.isFinite(elapsedMs) || elapsedMs < 0) {
          rawElapsedMs = this._drainIntervalMs;
          elapsedMs = this._drainIntervalMs;
        } else if (elapsedMs > MAX_DRAIN_ELAPSED_MS) {
          elapsedMs = MAX_DRAIN_ELAPSED_MS;
        }
      }
      this._lastDrainMs = now;

      let timeBudgetFrames = Math.floor((this.sampleRate * elapsedMs) / 1000);
      if (elapsedMs > 0 && timeBudgetFrames <= 0) {
        timeBudgetFrames = 1;
      }
      const maxFrames = Math.min(timeBudgetFrames, this._effectiveMaxDrainFramesPerTick());
      let drained = 0;
      const prevInDrainTick = this._inDrainTick;
      this._inDrainTick = true;
      try {
        if (this._guestRing && this._guestRingAutoPump && maxFrames > 0) {
          const guestRate = this._guestRing.sampleRate;
          if (rawElapsedMs > MAX_DRAIN_ELAPSED_MS) {
            const trimmed = this._trimGuestBacklog(
              Math.round((guestRate * GUEST_THROTTLED_DRAIN_HIGH_WATERMARK_MS) / 1000),
              Math.round((guestRate * GUEST_RESUME_TARGET_WATERMARK_MS) / 1000),
              false
            );
            drained += trimmed;
          }
          const targetRate = this.sampleRate;
          const guestBudget =
            guestRate !== targetRate
              ? Math.min(
                  Math.max(elapsedMs > 0 ? 1 : 0, Math.floor((guestRate * elapsedMs) / 1000)),
                  this._effectiveMaxDrainFramesPerTick()
                )
              : maxFrames;
          const chunkCap =
            guestRate !== targetRate
              ? Math.max(
                  1,
                  Math.floor(this.ring.capacityFrames * Math.min(1, guestRate / targetRate))
                )
              : Math.max(1, this.ring.capacityFrames);
          const availGuestFrames = this._guestRing.availableFrames();
          let remaining = Math.min(guestBudget, availGuestFrames);
          while (remaining > 0) {
            const step = remaining <= chunkCap ? remaining : chunkCap;
            const pumpRes = this._drainGuestPcmRingInto(step, null, this._drainGuestOutResult);
            const discardLimit =
              pumpRes.pushedFrames > 0 ? pumpRes.pushedFrames : step;
            const stepDrained = this.ring.discardFrames(discardLimit);
            drained += stepDrained;
            remaining -= step;
            if (pumpRes.framesDrained < step && this.ring.availableFrames() === 0) {
              break;
            }
          }
        } else if (maxFrames > 0) {
          drained = this.ring.discardFrames(maxFrames);
        }
      } finally {
        this._inDrainTick = prevInDrainTick;
      }
      this._drainTicks += 1;
      this.framesDrained += drained;
      this._maybeBroadcastAudioStats(now);
      return drained;
    }

    /**
     * Active-mode guest PCM ring pump: drains available stereo frames (including
     * post-hitch bursts) from `playgta6_audio_ring` into `this.ring` up to free
     * space without discarding unread samples or throttling to 1x elapsed wall-clock
     * time, so AudioWorkletProcessor maintains a healthy jitter cushion.
     *
     * @param {number} [nowMs] Optional monotonic timestamp in ms.
     * @returns {number} Number of guest stereo frames pumped.
     */
    _pumpActiveGuestTick(nowMs) {
      if (!this.ring || !this._guestRing || !this._guestRingAutoPump || this._shouldDrain()) {
        return 0;
      }
      const now =
        typeof nowMs === 'number' && Number.isFinite(nowMs) ? nowMs : this._now();
      const timerIntervalMs = this._effectiveTimerIntervalMs();
      let elapsedMs;
      if (this._lastDrainMs === null) {
        elapsedMs = timerIntervalMs;
      } else {
        elapsedMs = now - this._lastDrainMs;
        if (!Number.isFinite(elapsedMs) || elapsedMs < 0) {
          elapsedMs = timerIntervalMs;
        } else if (elapsedMs > MAX_DRAIN_ELAPSED_MS) {
          elapsedMs = MAX_DRAIN_ELAPSED_MS;
        }
      }
      this._lastDrainMs = now;

      const guestRate = this._guestRing.sampleRate;
      this._trimGuestBacklog(
        this._guestHighWatermarkFrames,
        this._guestTargetWatermarkFrames,
        true
      );

      const availGuestFrames = this._guestRing.availableFrames();
      if (availGuestFrames <= 0) {
        return 0;
      }

      const targetRate = this.sampleRate;
      const needsResample = guestRate !== targetRate;
      const tickCap = this._effectiveMaxDrainFramesPerTick();
      const maxScratchFrames = Math.max(
        1,
        Math.floor(this._scratchPool._maxSamples / GUEST_PCM_RING_CHANNELS)
      );
      const burstCap =
        this._explicitMaxDrainFramesPerTick !== null
          ? tickCap
          : Math.min(
              Math.max(tickCap, this.ring.capacityFrames),
              GUEST_PCM_RING_MAX_QUANTUM_FRAMES,
              maxScratchFrames
            );

      const maxFillFrames = this._effectiveMaxFillFrames();
      const currentUsed = this.ring.availableFrames();
      let free =
        maxFillFrames !== undefined
          ? Math.max(0, maxFillFrames - currentUsed)
          : this.ring.freeFrames();
      const curRead = this.ring._ctrl
        ? Atomics.load(this.ring._ctrl, HDR_READ_CURSOR)
        : null;
      if (free <= 0) {
        let shouldEvictOldest = false;
        if (this._overflowPolicy === OVERFLOW_POLICIES.DROP_OLDEST) {
          shouldEvictOldest = true;
        } else {
          if (this._lastObservedReadCursor === curRead) {
            this._stalledFullTicks += 1;
            if (this._stalledFullSinceMs === null) {
              this._stalledFullSinceMs = now;
            }
          } else {
            this._stalledFullTicks = 1;
            this._stalledFullSinceMs = now;
            this._lastObservedReadCursor = curRead;
          }
          const stalledMs =
            this._stalledFullSinceMs !== null ? now - this._stalledFullSinceMs : 0;
          if (
            stalledMs >= ACTIVE_STALL_EVICT_MS ||
            this._stalledFullTicks >= ACTIVE_STALL_EVICT_MAX_TICKS
          ) {
            shouldEvictOldest = true;
          }
        }
        if (!shouldEvictOldest) {
          return 0;
        }
        const outputStep = Math.min(
          this.ring.capacityFrames,
          Math.max(1, Math.floor((targetRate * Math.max(elapsedMs, 1)) / 1000)),
          tickCap
        );
        // Require expectedReadCursor === curRead for stall eviction so a concurrent
        // AudioWorklet wakeup immediately aborts producer-side read-cursor mutation.
        const evicted =
          this._overflowPolicy === OVERFLOW_POLICIES.DROP_OLDEST
            ? this.ring.discardFrames(outputStep)
            : this.ring.discardFrames(outputStep, curRead);
        if (evicted > 0) {
          this.framesDrained += evicted;
          this._lastObservedReadCursor = this.ring._ctrl
            ? Atomics.load(this.ring._ctrl, HDR_READ_CURSOR)
            : null;
        } else if (this._overflowPolicy !== OVERFLOW_POLICIES.DROP_OLDEST) {
          this._stalledFullTicks = 0;
          this._stalledFullSinceMs = null;
          this._lastObservedReadCursor = this.ring._ctrl
            ? Atomics.load(this.ring._ctrl, HDR_READ_CURSOR)
            : null;
        }
        const nextUsed = this.ring.availableFrames();
        free =
          maxFillFrames !== undefined
            ? Math.max(0, maxFillFrames - nextUsed)
            : this.ring.freeFrames();
        if (free <= 0) {
          return 0;
        }
      } else {
        this._stalledFullTicks = 0;
        this._stalledFullSinceMs = null;
        this._lastObservedReadCursor = curRead;
      }

      const maxGuestForFree = needsResample
        ? free > 2
          ? Math.floor((free - 2) * (guestRate / targetRate))
          : 0
        : free;
      if (maxGuestForFree <= 0) {
        return 0;
      }
      const totalTarget = Math.min(availGuestFrames, maxGuestForFree, burstCap);
      if (totalTarget <= 0) {
        return 0;
      }

      const chunkCap = Math.min(
        Math.max(this._guestRingQuantumFrames, GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES),
        GUEST_PCM_RING_MAX_QUANTUM_FRAMES,
        maxScratchFrames
      );
      const prevInDrainTick = this._inDrainTick;
      this._inDrainTick = true;
      let pumped = 0;
      let remaining = totalTarget;
      try {
        while (remaining > 0) {
          const step = remaining <= chunkCap ? remaining : chunkCap;
          const pumpRes = this._drainGuestPcmRingInto(step, null, this._drainGuestOutResult);
          pumped += pumpRes.framesDrained;
          remaining -= step;
          if (pumpRes.framesDrained < step || pumpRes.droppedFrames > 0) {
            break;
          }
        }
      } finally {
        this._inDrainTick = prevInDrainTick;
      }
      if (pumped > 0) {
        this._maybeBroadcastAudioStats(now);
      }
      return pumped;
    }

    /**
     * Drains up to `maxFrames` available frames from the SAB ring while in
     * headless-drain or suspended mode.
     *
     * @param {number} [maxFrames]
     * @param {{ force?: boolean }} [options]
     * @returns {number} Number of frames drained.
     */
    drain(maxFrames, options) {
      if (!this.ring) {
        return 0;
      }
      const force = Boolean(options && options.force);
      if (!force && !this._shouldDrain()) {
        return 0;
      }

      const capBound = this._effectiveMaxDrainFramesPerTick();
      let limit;
      if (typeof maxFrames === 'number' && Number.isFinite(maxFrames) && maxFrames > 0) {
        const requested = Math.floor(maxFrames);
        const upperBound =
          this._explicitMaxDrainFramesPerTick !== null
            ? capBound
            : Math.max(capBound, this.ring.capacityFrames);
        limit = Math.min(requested, upperBound);
      } else {
        limit = capBound;
      }

      const drained = this.ring.discardFrames(limit);
      this._drainTicks += 1;
      this.framesDrained += drained;
      return drained;
    }

    get declickFrames() {
      return this._declickFrames;
    }

    get fadeCurve() {
      return this._fadeCurve;
    }

    setDeclickFrames(frames) {
      this._declickFrames = sanitizeDeclickFrames(frames, this._declickFrames);
      if (this.ring) {
        this.ring.setDeclickFrames(this._declickFrames);
      }
      return this._declickFrames;
    }

    setFadeCurve(curve) {
      const next = sanitizeFadeCurve(curve, this._fadeCurve);
      this._fadeCurve = next;
      this._guestFadeCurve = next;
      if (this.ring) {
        this.ring.setFadeCurve(next);
      }
      return this._fadeCurve;
    }

    get targetLatencyMs() {
      return this._targetLatencyMs;
    }

    get targetLatencyFrames() {
      return Math.max(1, Math.round((this._targetLatencyMs / 1000) * this.sampleRate));
    }

    get drainWatermarkFrames() {
      const targetFrames = this.targetLatencyFrames;
      if (this.ring && this.ring.capacityFrames > 0) {
        return targetFrames < this.ring.capacityFrames ? targetFrames : this.ring.capacityFrames;
      }
      return targetFrames;
    }

    get drainIntervalMs() {
      return this._drainIntervalMs;
    }

    /**
     * Tunes the jitter/latency target in milliseconds (clamped to [10, 120] ms,
     * default 30 ms), updating the ring drain watermark, refill cadence, and
     * pre-allocated guest stereo drain scratch capacity cleanly.
     *
     * @param {number} ms
     * @returns {number} Active clamped target latency in ms.
     */
    setTargetLatencyMs(ms) {
      if (typeof ms !== 'number' || !Number.isFinite(ms)) {
        return this._targetLatencyMs;
      }
      const clamped = clampTargetLatencyMs(ms, this._targetLatencyMs);
      this._targetLatencyMs = clamped;
      this._targetLatencyConfigured = true;

      const nextInterval = sanitizePositiveInt(
        Math.floor(clamped / 2),
        DEFAULT_DRAIN_INTERVAL_MS,
        MIN_DRAIN_INTERVAL_MS,
        MAX_DRAIN_INTERVAL_MS
      );
      this._drainIntervalMs = nextInterval;

      const targetFrames = this.targetLatencyFrames;
      const maxScratchFrames = Math.max(
        1,
        Math.floor(this._scratchPool._maxSamples / GUEST_PCM_RING_CHANNELS)
      );
      const quantumCap = Math.min(GUEST_PCM_RING_MAX_QUANTUM_FRAMES, maxScratchFrames);

      if (!this._guestRingExplicitQuantum) {
        this._guestRingQuantumFrames = Math.min(
          Math.max(128, Math.floor(targetFrames / 2)),
          quantumCap
        );
      }

      if (this._guestRing) {
        const prewarmFrames = Math.min(
          Math.max(this._guestRingQuantumFrames, this.drainWatermarkFrames),
          quantumCap
        );
        this._scratchPool.acquireFloat32Backing(
          'guestDrain',
          prewarmFrames * GUEST_PCM_RING_CHANNELS
        );
      }

      if (this._drainTimer !== null) {
        this._startDrainTimer();
      }

      return this._targetLatencyMs;
    }

    get overflowPolicy() {
      return this._overflowPolicy;
    }

    setOverflowPolicy(policy) {
      this._overflowPolicy = normalizeOverflowPolicy(policy, this._overflowPolicy);
      if (this.ring) {
        this.ring.setOverflowPolicy(this._overflowPolicy);
      }
      return this._overflowPolicy;
    }

    get maxFillRatio() {
      return this._maxFillRatio;
    }

    setMaxFillRatio(ratio) {
      this._maxFillRatio = sanitizeFillRatio(ratio, this._maxFillRatio);
      if (this.ring) {
        this.ring.setMaxFillRatio(this._maxFillRatio);
      }
      return this._maxFillRatio;
    }

    get underrunRecoveryFrames() {
      return this._underrunRecoveryFrames;
    }

    setUnderrunRecoveryFrames(frames) {
      this._underrunRecoveryFrames = sanitizeNonNegInt(frames, this._underrunRecoveryFrames);
      if (this.ring) {
        this.ring.setUnderrunRecoveryFrames(this._underrunRecoveryFrames);
      }
      return this._underrunRecoveryFrames;
    }

    _effectiveMaxFillFrames() {
      if (!this.ring) {
        return undefined;
      }
      if (this._maxFillRatio >= 1.0) {
        return this.ring.capacityFrames;
      }
      const scaled = Math.floor(this.ring.capacityFrames * this._maxFillRatio);
      return scaled < 1 ? 1 : scaled > this.ring.capacityFrames ? this.ring.capacityFrames : scaled;
    }

    /**
     * Converts interleaved PCM into the worker's reusable planar scratch buffers
     * (`Float32Array[]`) with zero per-packet TypedArray allocation in steady state.
     */
    interleavedToPlanar(samples, channels = this.channels, frameCount) {
      return this._scratchPool.deinterleave(samples, channels, frameCount);
    }

    /**
     * Converts planar channel buffers into the worker's reusable interleaved
     * scratch buffer (`Float32Array`) with zero per-packet TypedArray allocation
     * in steady state.
     */
    planarToInterleaved(planarChannels, frameCount) {
      return this._scratchPool.interleave(planarChannels, frameCount);
    }

    /**
     * Pulls `frameCount` frames from the ring into reusable planar scratch buffers
     * (`Float32Array[]`) with zero per-call TypedArray allocation in steady state.
     */
    pullPlanar(frameCount, gainOverride) {
      const frames = sanitizeNonNegInt(frameCount, 0);
      const channels = this.channels;
      const planar = this._scratchPool.acquirePlanar(channels, frames);
      if (frames <= 0) {
        this._pullPlanarResult.framesRead = 0;
        this._pullPlanarResult.channels = planar;
        this._pullPlanarResult.frameCount = 0;
        return this._pullPlanarResult;
      }
      if (!this.ring) {
        for (let c = 0; c < channels; c++) {
          planar[c].fill(0);
        }
        this._pullPlanarResult.framesRead = 0;
        this._pullPlanarResult.channels = planar;
        this._pullPlanarResult.frameCount = frames;
        return this._pullPlanarResult;
      }
      const scratchInterleaved = this._scratchPool.acquireFloat32Backing('pull', frames * channels);
      const framesRead = this.ring.pullSamples(scratchInterleaved, gainOverride, frames);
      this.totalPulledFrames += framesRead;
      deinterleavePcm(scratchInterleaved, channels, frames, planar);
      this._pullPlanarResult.framesRead = framesRead;
      this._pullPlanarResult.channels = planar;
      this._pullPlanarResult.frameCount = frames;
      return this._pullPlanarResult;
    }

    getScratchStats() {
      return this._scratchPool.getStats();
    }

    recordActiveVoices(count) {
      const sanitized = sanitizeNonNegInt(count, -1);
      if (sanitized > this._activeVoicePeak) {
        this._activeVoicePeak = sanitized;
      }
      return this._activeVoicePeak;
    }

    /**
     * Attaches the runtime's stereo interleaved float32 PCM ring (`Playgta6AudioRing`)
     * backed by a SharedArrayBuffer. Pre-warms reusable scratch memory so steady-state
     * `drainGuestPcmRing` calls perform zero per-quantum heap allocations.
     */
    attachGuestPcmRing(descriptor) {
      const reader = new GuestPcmRingReader(descriptor);

      const rateRatio = reader.sampleRate / this.sampleRate;
      if (rateRatio > MAX_RESAMPLE_RATIO || 1.0 / rateRatio > MAX_RESAMPLE_RATIO) {
        throw new RangeError(
          `Guest PCM ring sampleRate ratio (${reader.sampleRate} -> ${this.sampleRate}) exceeds ${MAX_RESAMPLE_RATIO}x guard`
        );
      }

      const softClip =
        descriptor.softClip !== undefined ? Boolean(descriptor.softClip) : false;
      const rawKnee =
        descriptor.limiterKnee !== undefined
          ? descriptor.limiterKnee
          : descriptor.softClipKnee !== undefined
            ? descriptor.softClipKnee
            : this._limiterKnee;
      if (typeof rawKnee !== 'number' || !Number.isFinite(rawKnee) || rawKnee < 0 || rawKnee > 1.0) {
        throw new RangeError(`Guest PCM ring limiterKnee must be in [0, 1], got ${rawKnee}`);
      }

      const maxScratchFrames = Math.max(
        1,
        Math.floor(this._scratchPool._maxSamples / GUEST_PCM_RING_CHANNELS)
      );
      const quantumCap = Math.min(GUEST_PCM_RING_MAX_QUANTUM_FRAMES, maxScratchFrames);
      const hasExplicitQuantum =
        descriptor.quantumFrames !== undefined || descriptor.defaultQuantumFrames !== undefined;
      const defaultQuantum = this._targetLatencyConfigured
        ? Math.min(Math.max(128, Math.floor(this.targetLatencyFrames / 2)), quantumCap)
        : Math.min(GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES, quantumCap);
      const quantumFrames = sanitizePositiveInt(
        descriptor.quantumFrames !== undefined
          ? descriptor.quantumFrames
          : descriptor.defaultQuantumFrames,
        defaultQuantum,
        1,
        quantumCap
      );

      this._guestRing = reader;
      this._guestHighWatermarkFrames = Math.max(
        1,
        Math.round((reader.sampleRate * GUEST_HIGH_WATERMARK_MS) / 1000)
      );
      this._guestTargetWatermarkFrames = Math.max(
        1,
        Math.round((reader.sampleRate * GUEST_TARGET_WATERMARK_MS) / 1000)
      );
      this._guestResumeHighWatermarkFrames = Math.round(
        (reader.sampleRate * GUEST_RESUME_HIGH_WATERMARK_MS) / 1000
      );
      this._guestResumeTargetWatermarkFrames = Math.round(
        (reader.sampleRate * GUEST_RESUME_TARGET_WATERMARK_MS) / 1000
      );
      this._guestRingSoftClip = softClip;
      this._guestRingLimiterKnee = rawKnee;
      this._guestRingQuantumFrames = quantumFrames;
      this._guestRingExplicitQuantum = hasExplicitQuantum;
      this._guestRingAutoPump = Boolean(descriptor.autoPump);
      if (descriptor.fadeCurve !== undefined) {
        this._guestFadeCurve = sanitizeFadeCurve(descriptor.fadeCurve, this._guestFadeCurve);
      }
      this._resetDirectResampleState();

      if (descriptor.resetStats === true) {
        this._guestFramesDrained = 0;
        this._guestUnderruns = 0;
        this._guestUnderrunFrames = 0;
        this._guestOverruns = 0;
        this._guestOverrunFrames = 0;
        this._guestPeakLevel = 0.0;
        this._guestUnderrunFadeCount = 0;
        this._guestRecoveryFadeCount = 0;
      }

      const basePrewarmFrames = Math.min(
        Math.max(quantumFrames, GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES),
        quantumCap
      );
      const prewarmFrames = this._targetLatencyConfigured
        ? Math.min(Math.max(basePrewarmFrames, this.drainWatermarkFrames), quantumCap)
        : basePrewarmFrames;
      this._scratchPool.acquireFloat32Backing(
        'guestDrain',
        prewarmFrames * GUEST_PCM_RING_CHANNELS
      );
      if (reader.sampleRate !== this.sampleRate) {
        const resampledPrewarmFrames = Math.min(
          Math.max(
            prewarmFrames,
            Math.ceil((prewarmFrames * this.sampleRate) / reader.sampleRate) + 4
          ),
          quantumCap
        );
        this._scratchPool.acquireFloat32Backing(
          'resample',
          resampledPrewarmFrames * GUEST_PCM_RING_CHANNELS
        );
      }

      if (this.initialized && this.ring && this._autoDrain && this._shouldRunTimer()) {
        const desiredInterval = this._effectiveTimerIntervalMs();
        if (this._drainTimer === null || this._activeTimerIntervalMs !== desiredInterval) {
          this._startDrainTimer();
        }
      }

      if (
        this.initialized &&
        this.ring &&
        this.outputState === OUTPUT_STATES.ACTIVE &&
        this._guestRingAutoPump &&
        this._guestRing.availableFrames() > 0
      ) {
        this._pumpActiveGuestTick(this._now());
      }

      this._publishAudioStatsInternal(true, false, this._now());

      return {
        attached: true,
        guestRingAttached: true,
        sampleRate: reader.sampleRate,
        channels: reader.channels,
        capacitySamples: reader.capacitySamples,
        capacityFrames: reader.capacityFrames,
        quantumFrames,
      };
    }

    /**
     * Detaches the currently attached guest PCM ring, releasing SAB views cleanly.
     */
    detachGuestPcmRing() {
      const prevGuestRing = this._guestRing;
      const wasAttached = prevGuestRing !== null;
      this._guestRing = null;
      if (prevGuestRing && typeof prevGuestRing.destroy === 'function') {
        prevGuestRing.destroy();
      }
      this._guestHighWatermarkFrames = 0;
      this._guestTargetWatermarkFrames = 0;
      this._guestResumeHighWatermarkFrames = 0;
      this._guestResumeTargetWatermarkFrames = 0;
      this._guestRingExplicitQuantum = false;
      this._guestRingAutoPump = false;
      this._resetDirectResampleState();
      if (!this._shouldRunTimer()) {
        this._stopDrainTimer();
      }
      if (wasAttached) {
        this._publishAudioStatsInternal(true, false, this._now());
      }
      return {
        detached: true,
        wasAttached,
        guestRingAttached: false,
      };
    }

    /**
     * Reads stereo interleaved float32 PCM frames from the attached guest PCM ring
     * with atomic cursor handling, soft-clipping into [-1, 1], optional resampling,
     * graceful underrun silence fill, and overrun drop accounting.
     */
    drainGuestPcmRing(targetOrOptions, maybeOptions) {
      let outResult = null;
      const optSrc =
        maybeOptions && typeof maybeOptions === 'object'
          ? maybeOptions
          : targetOrOptions &&
              typeof targetOrOptions === 'object' &&
              !(targetOrOptions instanceof Float32Array)
            ? targetOrOptions
            : null;
      if (optSrc) {
        if (optSrc.out && typeof optSrc.out === 'object') {
          outResult = optSrc.out;
        } else if (optSrc.reuse === true) {
          outResult = this._drainGuestOutResult;
        }
      }
      return this._drainGuestPcmRingInto(targetOrOptions, maybeOptions, outResult);
    }

    _drainGuestPcmRingInto(targetOrOptions, maybeOptions, outResult) {
      let output = null;
      let opts = null;
      let maxFramesOpt;

      if (targetOrOptions instanceof Float32Array) {
        output = targetOrOptions;
        opts = maybeOptions && typeof maybeOptions === 'object' ? maybeOptions : null;
        if (opts && opts.maxFrames !== undefined) {
          maxFramesOpt = opts.maxFrames;
        }
      } else if (typeof targetOrOptions === 'number') {
        maxFramesOpt = targetOrOptions;
        opts = maybeOptions && typeof maybeOptions === 'object' ? maybeOptions : null;
      } else if (targetOrOptions && typeof targetOrOptions === 'object') {
        opts = targetOrOptions;
        if (opts.output instanceof Float32Array) {
          output = opts.output;
        }
        if (opts.maxFrames !== undefined) {
          maxFramesOpt = opts.maxFrames;
        } else if (opts.frameCount !== undefined) {
          maxFramesOpt = opts.frameCount;
        }
      }

      if (output !== null && !isSharedArrayBuffer(output.buffer) && isDetachedArrayBuffer(output.buffer)) {
        throw new TypeError('drainGuestPcmRing output buffer is detached');
      }

      const maxScratchFrames = Math.max(
        1,
        Math.floor(this._scratchPool._maxSamples / GUEST_PCM_RING_CHANNELS)
      );
      let requestedFrames;
      if (output !== null) {
        const outputMaxFrames = Math.floor(output.length / GUEST_PCM_RING_CHANNELS);
        requestedFrames =
          maxFramesOpt !== undefined
            ? Math.min(sanitizeNonNegInt(maxFramesOpt, outputMaxFrames), outputMaxFrames)
            : outputMaxFrames;
      } else {
        const upper = Math.min(GUEST_PCM_RING_MAX_QUANTUM_FRAMES, maxScratchFrames);
        if (maxFramesOpt !== undefined) {
          requestedFrames = sanitizePositiveInt(maxFramesOpt, this._guestRingQuantumFrames, 1, upper);
        } else if (this._targetLatencyConfigured && this.ring) {
          const watermark = this.drainWatermarkFrames;
          const buffered = this.ring.availableFrames();
          const deficit = watermark > buffered ? watermark - buffered : 0;
          requestedFrames = deficit > 0 ? Math.min(deficit, upper) : 0;
        } else {
          requestedFrames = Math.min(this._guestRingQuantumFrames, upper);
        }
      }

      if (!this._guestRing || requestedFrames <= 0) {
        if (output !== null && requestedFrames > 0) {
          const fillSil = opts && opts.fillSilence !== undefined ? Boolean(opts.fillSilence) : true;
          if (fillSil) {
            output.fill(0, 0, requestedFrames * GUEST_PCM_RING_CHANNELS);
          }
        }
        if (outResult) {
          outResult.framesDrained = 0;
          outResult.requestedFrames = requestedFrames;
          outResult.pushedFrames = 0;
          outResult.droppedFrames = 0;
          outResult.underrun = false;
          outResult.underrunFrames = 0;
          outResult.overrun = false;
          outResult.overrunDroppedFrames = 0;
          outResult.peakLevel = 0.0;
          outResult.zeroAlloc = true;
          outResult.sanitizedNonFiniteSamples = 0;
          outResult.softClippedSamples = 0;
          return outResult;
        }
        return {
          framesDrained: 0,
          requestedFrames,
          pushedFrames: 0,
          droppedFrames: 0,
          underrun: false,
          underrunFrames: 0,
          overrun: false,
          overrunDroppedFrames: 0,
          peakLevel: 0.0,
          zeroAlloc: true,
          sanitizedNonFiniteSamples: 0,
          softClippedSamples: 0,
        };
      }

      const reader = this._guestRing;
      const softClip =
        opts && opts.softClip !== undefined ? Boolean(opts.softClip) : this._guestRingSoftClip;
      const rawKnee =
        opts && opts.limiterKnee !== undefined
          ? opts.limiterKnee
          : opts && opts.softClipKnee !== undefined
            ? opts.softClipKnee
            : this._guestRingLimiterKnee;
      const limiterKnee =
        typeof rawKnee === 'number' && Number.isFinite(rawKnee) && rawKnee >= 0 && rawKnee <= 1.0
          ? rawKnee
          : this._guestRingLimiterKnee;
      const fillSilence =
        opts && opts.fillSilence !== undefined
          ? Boolean(opts.fillSilence)
          : output !== null;
      const drainDeclickFrames =
        opts && opts.declickFrames !== undefined
          ? sanitizeDeclickFrames(opts.declickFrames, this._declickFrames)
          : this._declickFrames;
      const drainFadeCurve =
        opts && opts.fadeCurve !== undefined
          ? sanitizeFadeCurve(opts.fadeCurve, this._guestFadeCurve)
          : this._guestFadeCurve;

      const guestRate = reader.sampleRate;
      const targetRate = this.sampleRate;
      const needsResample = guestRate !== targetRate;
      const readOpts = this._guestReadOpts;
      readOpts.softClip = softClip;
      readOpts.limiterKnee = limiterKnee;
      readOpts.declickFrames = drainDeclickFrames;
      readOpts.fadeCurve = drainFadeCurve;

      const allocsBefore = this._scratchPool.allocations;

      if (output !== null) {
        if (!needsResample) {
          readOpts.fillSilence = fillSilence;
          const readRes = reader.readInto(output, requestedFrames, readOpts, this._guestReadScratch);
          this._guestFramesDrained += readRes.framesRead;
          if (readRes.underrun) {
            this._guestUnderruns += 1;
            this._guestUnderrunFrames += readRes.underrunFrames;
          }
          if (readRes.overrun) {
            this._guestOverruns += 1;
            this._guestOverrunFrames += readRes.overrunDroppedFrames;
          }
          if (readRes.peakLevel > this._guestPeakLevel) {
            this._guestPeakLevel = readRes.peakLevel;
          }
          if (readRes.underrunFade) {
            this._guestUnderrunFadeCount += 1;
          }
          if (readRes.recoveryFade) {
            this._guestRecoveryFadeCount += 1;
          }
          this._clippedSamples += readRes.clippedSamples;
          this._softClippedSamples += readRes.softClippedSamples;
          this._sanitizedSamples += readRes.sanitizedSamples;
          this._zeroAllocDrains += 1;
          if (readRes.framesRead > 0) {
            this.recordActiveVoices(1);
          }
          if (outResult) {
            outResult.framesDrained = readRes.framesRead;
            outResult.requestedFrames = requestedFrames;
            outResult.pushedFrames = 0;
            outResult.droppedFrames = 0;
            outResult.underrun = readRes.underrun;
            outResult.underrunFrames = readRes.underrunFrames;
            outResult.overrun = readRes.overrun;
            outResult.overrunDroppedFrames = readRes.overrunDroppedFrames;
            outResult.peakLevel = readRes.peakLevel;
            outResult.zeroAlloc = true;
            outResult.sanitizedNonFiniteSamples = readRes.sanitizedSamples;
            outResult.softClippedSamples = readRes.softClippedSamples;
            return outResult;
          }
          return {
            framesDrained: readRes.framesRead,
            requestedFrames,
            pushedFrames: 0,
            droppedFrames: 0,
            underrun: readRes.underrun,
            underrunFrames: readRes.underrunFrames,
            overrun: readRes.overrun,
            overrunDroppedFrames: readRes.overrunDroppedFrames,
            peakLevel: readRes.peakLevel,
            zeroAlloc: true,
            sanitizedNonFiniteSamples: readRes.sanitizedSamples,
            softClippedSamples: readRes.softClippedSamples,
          };
        }

        // Direct output mode with sample-rate conversion (reuses pre-allocated stereo scratch).
        const step = guestRate / targetRate;
        const startPhase = this._guestResamplerState.phase || 0.0;
        const neededSrcFrames = Math.min(
          maxScratchFrames,
          Math.max(1, Math.ceil(startPhase + (requestedFrames - 1) * step - 1e-9) + 1)
        );
        const srcScratch = this._scratchPool.acquireFloat32Backing(
          'guestDrain',
          neededSrcFrames * GUEST_PCM_RING_CHANNELS
        );
        readOpts.fillSilence = false;
        readOpts.declickFrames = 0;
        const readRes = reader.readInto(srcScratch, neededSrcFrames, readOpts, this._guestReadScratch);

        this._guestFramesDrained += readRes.framesRead;
        if (readRes.overrun) {
          this._guestOverruns += 1;
          this._guestOverrunFrames += readRes.overrunDroppedFrames;
        }
        this._clippedSamples += readRes.clippedSamples;
        this._softClippedSamples += readRes.softClippedSamples;
        this._sanitizedSamples += readRes.sanitizedSamples;

        let outFramesWritten = 0;
        let peakLevel = readRes.peakLevel;
        let totalSanitized = readRes.sanitizedSamples;
        let totalSoftClipped = readRes.softClippedSamples;
        if (readRes.framesRead > 0) {
          const rsStats = this._rsStats;
          rsStats.resampledFrames = 0;
          rsStats.nanSanitizedSamples = 0;
          rsStats.clippedSamples = 0;
          const rsOpts = this._resampleOpts;
          rsOpts.srcFrames = readRes.framesRead;
          rsOpts.state = this._guestResamplerState;
          rsOpts.maxOutputFrames = maxScratchFrames;
          rsOpts.targetOutputFrames = requestedFrames;
          rsOpts.scratch = this._scratchPool;
          rsOpts.stats = rsStats;
          rsOpts.softClip = softClip;
          rsOpts.limiterKnee = limiterKnee;
          const resampled = resampleLinear(
            srcScratch,
            GUEST_PCM_RING_CHANNELS,
            guestRate,
            targetRate,
            rsOpts
          );
          this._resampledFrames += rsStats.resampledFrames;
          this._sanitizedSamples += rsStats.nanSanitizedSamples;
          this._clippedSamples += rsStats.clippedSamples;
          if (softClip) {
            this._softClippedSamples += rsStats.clippedSamples;
            totalSoftClipped += rsStats.clippedSamples;
          }
          totalSanitized += rsStats.nanSanitizedSamples;

          const resampledFrames = Math.floor(resampled.length / GUEST_PCM_RING_CHANNELS);
          outFramesWritten =
            resampledFrames <= requestedFrames ? resampledFrames : requestedFrames;
          const samplesToCopy = outFramesWritten * GUEST_PCM_RING_CHANNELS;
          for (let i = 0; i < samplesToCopy; i++) {
            let v = resampled[i];
            if (v - v !== 0) {
              v = 0.0;
              totalSanitized += 1;
              this._sanitizedSamples += 1;
            }
            output[i] = v;
            const absV = v < 0 ? -v : v;
            if (absV > peakLevel) {
              peakLevel = absV;
            }
          }
          if (outFramesWritten > 0) {
            this.recordActiveVoices(1);
          }
        }

        if (peakLevel > this._guestPeakLevel) {
          this._guestPeakLevel = peakLevel;
        }

        const useCosine = drainFadeCurve !== 'linear';
        if (outFramesWritten > 0 && drainDeclickFrames > 0 && fillSilence) {
          this._directResampleFadeOutPos = 0;
          this._directResampleFadeOutTotal = 0;
          if (this._directResampleInUnderrun) {
            this._directResampleInUnderrun = false;
            this._directResampleFadeInPos = 0;
            this._directResampleFadeInTotal = drainDeclickFrames;
            this._guestRecoveryFadeCount += 1;
          }
          if (
            this._directResampleFadeInTotal > 0 &&
            this._directResampleFadeInPos < this._directResampleFadeInTotal
          ) {
            const rem = this._directResampleFadeInTotal - this._directResampleFadeInPos;
            const rampCount = outFramesWritten < rem ? outFramesWritten : rem;
            if (useCosine) {
              applyHalfCosineFadeIn(
                output,
                GUEST_PCM_RING_CHANNELS,
                rampCount,
                this._directResampleFadeInPos,
                this._directResampleFadeInTotal
              );
              this._fastCosineRamps += 1;
            } else {
              applyLinearFadeIn(
                output,
                GUEST_PCM_RING_CHANNELS,
                rampCount,
                this._directResampleFadeInPos,
                this._directResampleFadeInTotal
              );
            }
            this._directResampleFadeInPos += rampCount;
            if (this._directResampleFadeInPos >= this._directResampleFadeInTotal) {
              this._directResampleFadeInPos = 0;
              this._directResampleFadeInTotal = 0;
            }
          }
        }

        let underrun = false;
        let underrunFrames = 0;
        if (outFramesWritten < requestedFrames) {
          underrun = true;
          underrunFrames = requestedFrames - outFramesWritten;
          if (drainDeclickFrames > 0 && fillSilence) {
            this._directResampleFadeInPos = 0;
            this._directResampleFadeInTotal = 0;
            if (
              this._directResampleFadeOutTotal === 0 &&
              (outFramesWritten > 0 || this._directResampleHasActive)
            ) {
              if (outFramesWritten > 0) {
                const lastBase = (outFramesWritten - 1) * GUEST_PCM_RING_CHANNELS;
                this._directResampleLastFrame[0] = output[lastBase];
                this._directResampleLastFrame[1] = output[lastBase + 1];
              }
              this._directResampleFadeOutPos = 0;
              this._directResampleFadeOutTotal = drainDeclickFrames;
              this._guestUnderrunFadeCount += 1;
              this._directResampleHasActive = false;
            }

            if (this._directResampleFadeOutTotal > 0) {
              const total = this._directResampleFadeOutTotal;
              const startPos = this._directResampleFadeOutPos;
              const remainingFade = total - startPos;
              const fadeCount = underrunFrames < remainingFade ? underrunFrames : remainingFade;

              if (startPos === 0 && fadeCount === total) {
                if (useCosine) {
                  if (
                    applyHalfCosineTailFadeOut(
                      output,
                      GUEST_PCM_RING_CHANNELS,
                      outFramesWritten,
                      fadeCount,
                      this._directResampleLastFrame,
                      true
                    )
                  ) {
                    this._fastCosineRamps += 1;
                  }
                } else {
                  applyLinearTailFadeOut(
                    output,
                    GUEST_PCM_RING_CHANNELS,
                    outFramesWritten,
                    fadeCount,
                    this._directResampleLastFrame,
                    true
                  );
                }
              } else {
                const lastL = this._directResampleLastFrame[0];
                const lastR = this._directResampleLastFrame[1];
                let cosVal = 1.0;
                let cosDelta = 0.0;
                let k = 0.0;
                if (useCosine && fadeCount > 0) {
                  const fadeStep = Math.PI / total;
                  const sinHalf = Math.sin(0.5 * fadeStep);
                  const twoSinHalfSq = 2.0 * sinHalf * sinHalf;
                  k = 2.0 * twoSinHalfSq;
                  if (startPos === 0) {
                    cosVal = 1.0 - twoSinHalfSq;
                    cosDelta = -twoSinHalfSq - k * cosVal;
                  } else {
                    cosVal = Math.cos((startPos + 1) * fadeStep);
                    cosDelta = Math.cos((startPos + 2) * fadeStep) - cosVal;
                  }
                  this._fastCosineRamps += 1;
                }
                for (let i = 0; i < fadeCount; i++) {
                  const stepIdx = startPos + i;
                  const scale = useCosine
                    ? stepIdx === total - 1
                      ? 0.0
                      : 0.5 * (1.0 + cosVal)
                    : (total - 1 - stepIdx) / total;
                  const base = (outFramesWritten + i) * GUEST_PCM_RING_CHANNELS;
                  output[base] = scale === 0.0 ? 0.0 : lastL * scale;
                  output[base + 1] = scale === 0.0 ? 0.0 : lastR * scale;
                  if (useCosine && i + 1 < fadeCount) {
                    cosVal += cosDelta;
                    cosDelta -= k * cosVal;
                  }
                }
              }

              this._directResampleFadeOutPos = startPos + fadeCount;
              if (this._directResampleFadeOutPos >= total) {
                this._directResampleFadeOutPos = 0;
                this._directResampleFadeOutTotal = 0;
                this._directResampleLastFrame[0] = 0.0;
                this._directResampleLastFrame[1] = 0.0;
              }
              if (outFramesWritten + fadeCount < requestedFrames) {
                output.fill(
                  0,
                  (outFramesWritten + fadeCount) * GUEST_PCM_RING_CHANNELS,
                  requestedFrames * GUEST_PCM_RING_CHANNELS
                );
              }
            } else {
              output.fill(
                0,
                outFramesWritten * GUEST_PCM_RING_CHANNELS,
                requestedFrames * GUEST_PCM_RING_CHANNELS
              );
            }
            this._directResampleInUnderrun = true;
          } else if (fillSilence) {
            output.fill(
              0,
              outFramesWritten * GUEST_PCM_RING_CHANNELS,
              requestedFrames * GUEST_PCM_RING_CHANNELS
            );
          }
          this._guestUnderruns += 1;
          this._guestUnderrunFrames += underrunFrames;
        } else if (outFramesWritten > 0) {
          const lastBase = (outFramesWritten - 1) * GUEST_PCM_RING_CHANNELS;
          this._directResampleLastFrame[0] = output[lastBase];
          this._directResampleLastFrame[1] = output[lastBase + 1];
          this._directResampleHasActive = true;
        }

        const zeroAlloc = this._scratchPool.allocations === allocsBefore;
        if (zeroAlloc) {
          this._zeroAllocDrains += 1;
        }

        if (outResult) {
          outResult.framesDrained = readRes.framesRead;
          outResult.requestedFrames = requestedFrames;
          outResult.outputFrames = outFramesWritten;
          outResult.pushedFrames = 0;
          outResult.droppedFrames = 0;
          outResult.underrun = underrun;
          outResult.underrunFrames = underrunFrames;
          outResult.overrun = readRes.overrun;
          outResult.overrunDroppedFrames = readRes.overrunDroppedFrames;
          outResult.peakLevel = peakLevel;
          outResult.zeroAlloc = zeroAlloc;
          outResult.sanitizedNonFiniteSamples = totalSanitized;
          outResult.softClippedSamples = totalSoftClipped;
          return outResult;
        }

        return {
          framesDrained: readRes.framesRead,
          requestedFrames,
          outputFrames: outFramesWritten,
          pushedFrames: 0,
          droppedFrames: 0,
          underrun,
          underrunFrames,
          overrun: readRes.overrun,
          overrunDroppedFrames: readRes.overrunDroppedFrames,
          peakLevel,
          zeroAlloc,
          sanitizedNonFiniteSamples: totalSanitized,
          softClippedSamples: totalSoftClipped,
        };
      }

      // Pump mode: drain from guest PCM ring into worker output ring (`this.ring`)
      // using the pre-allocated stereo scratch buffer with zero per-drain allocations.
      if (this.ring && this.ring.channels !== GUEST_PCM_RING_CHANNELS) {
        throw new RangeError(
          `Cannot pump stereo guest PCM ring into ${this.ring.channels}-channel worker ring`
        );
      }

      const scratchBuf = this._scratchPool.acquireFloat32Backing(
        'guestDrain',
        requestedFrames * GUEST_PCM_RING_CHANNELS
      );
      readOpts.fillSilence = fillSilence;
      const readRes = reader.readInto(scratchBuf, requestedFrames, readOpts, this._guestReadScratch);

      this._guestFramesDrained += readRes.framesRead;
      if (readRes.underrun) {
        this._guestUnderruns += 1;
        this._guestUnderrunFrames += readRes.underrunFrames;
      }
      if (readRes.overrun) {
        this._guestOverruns += 1;
        this._guestOverrunFrames += readRes.overrunDroppedFrames;
      }
      if (readRes.peakLevel > this._guestPeakLevel) {
        this._guestPeakLevel = readRes.peakLevel;
      }
      if (readRes.underrunFade) {
        this._guestUnderrunFadeCount += 1;
      }
      if (readRes.recoveryFade) {
        this._guestRecoveryFadeCount += 1;
      }
      this._clippedSamples += readRes.clippedSamples;
      this._softClippedSamples += readRes.softClippedSamples;
      this._sanitizedSamples += readRes.sanitizedSamples;

      let totalSanitized = readRes.sanitizedSamples;
      let totalSoftClipped = readRes.softClippedSamples;
      const sourceFramesToPump = fillSilence ? requestedFrames : readRes.framesRead;
      let pcmToPush = scratchBuf;
      let framesToPush = sourceFramesToPump;

      if (needsResample && sourceFramesToPump > 0) {
        const rsStats = this._rsStats;
        rsStats.resampledFrames = 0;
        rsStats.nanSanitizedSamples = 0;
        rsStats.clippedSamples = 0;
        const rsOpts = this._resampleOpts;
        rsOpts.srcFrames = sourceFramesToPump;
        rsOpts.state = this._guestResamplerState;
        rsOpts.maxOutputFrames = maxScratchFrames;
        rsOpts.targetOutputFrames = 0;
        rsOpts.scratch = this._scratchPool;
        rsOpts.stats = rsStats;
        rsOpts.softClip = softClip;
        rsOpts.limiterKnee = limiterKnee;
        pcmToPush = resampleLinear(
          scratchBuf,
          GUEST_PCM_RING_CHANNELS,
          guestRate,
          targetRate,
          rsOpts
        );
        framesToPush = Math.floor(pcmToPush.length / GUEST_PCM_RING_CHANNELS);
        this._resampledFrames += rsStats.resampledFrames;
        this._sanitizedSamples += rsStats.nanSanitizedSamples;
        this._clippedSamples += rsStats.clippedSamples;
        if (softClip) {
          this._softClippedSamples += rsStats.clippedSamples;
          totalSoftClipped += rsStats.clippedSamples;
        }
        totalSanitized += rsStats.nanSanitizedSamples;
      }

      let pushedFrames = 0;
      let droppedFrames = 0;
      let overrun = readRes.overrun;
      let overrunDroppedFrames = readRes.overrunDroppedFrames;

      if (this.ring && framesToPush > 0) {
        this._packetsReceived += 1;
        this._framesDecoded += framesToPush;
        this.recordActiveVoices(1);

        if (this._shouldDrain()) {
          const free = this.ring.freeFrames();
          if (framesToPush > free) {
            const deficit = framesToPush - free;
            const drainCap = this._effectiveMaxDrainFramesPerTick();
            const drainBudget =
              this._explicitMaxDrainFramesPerTick !== null
                ? Math.min(deficit, drainCap)
                : Math.min(deficit, Math.max(drainCap, this.ring.capacityFrames));
            const preDrained = this.ring.discardFrames(drainBudget);
            if (preDrained > 0) {
              this.framesDrained += preDrained;
            }
          }
        }

        this._pushOpts.frameCount = framesToPush;
        this._pushOpts.overflowPolicy = this._overflowPolicy;
        this._pushOpts.maxFillFrames = this._effectiveMaxFillFrames();

        pushedFrames = this.ring.pushSamples(pcmToPush, this._pushOpts);
        droppedFrames = this.ring._lastPushDroppedFrames;
        const pushOverflowed = this.ring._lastPushOverflowed;
        this.totalPushedFrames += pushedFrames;

        if (pushOverflowed || droppedFrames > 0) {
          this._droppedPackets += 1;
          this._guestOverruns += 1;
          this._guestOverrunFrames += droppedFrames;
          overrun = true;
          overrunDroppedFrames += droppedFrames;
        }
      }

      const zeroAlloc = this._scratchPool.allocations === allocsBefore;
      if (zeroAlloc) {
        this._zeroAllocDrains += 1;
      }

      if (!this._inDrainTick && readRes.framesRead > 0) {
        this._maybeBroadcastAudioStats(this._now());
      }

      if (outResult) {
        outResult.framesDrained = readRes.framesRead;
        outResult.requestedFrames = requestedFrames;
        outResult.pushedFrames = pushedFrames;
        outResult.droppedFrames = droppedFrames;
        outResult.underrun = readRes.underrun;
        outResult.underrunFrames = readRes.underrunFrames;
        outResult.overrun = overrun;
        outResult.overrunDroppedFrames = overrunDroppedFrames;
        outResult.peakLevel = readRes.peakLevel;
        outResult.zeroAlloc = zeroAlloc;
        outResult.sanitizedNonFiniteSamples = totalSanitized;
        outResult.softClippedSamples = totalSoftClipped;
        return outResult;
      }

      return {
        framesDrained: readRes.framesRead,
        requestedFrames,
        pushedFrames,
        droppedFrames,
        underrun: readRes.underrun,
        underrunFrames: readRes.underrunFrames,
        overrun,
        overrunDroppedFrames,
        peakLevel: readRes.peakLevel,
        zeroAlloc,
        sanitizedNonFiniteSamples: totalSanitized,
        softClippedSamples: totalSoftClipped,
      };
    }

    _resetTelemetryAndCounters() {
      this.totalPushedFrames = 0;
      this.totalPulledFrames = 0;
      this.framesDrained = 0;
      this._packetsReceived = 0;
      this._framesDecoded = 0;
      this._droppedPackets = 0;
      this._drainTicks = 0;
      this._overruns = 0;
      this._rejectedPackets = 0;
      this._sabCopiedPackets = 0;
      this._sanitizedSamples = 0;
      this._downmixedFrames = 0;
      this._resampledFrames = 0;
      this._clippedSamples = 0;
      this._softClippedSamples = 0;
      this._zeroAllocDrains = 0;
      this._fastCosineRamps = 0;
      this._activeVoicePeak = 0;
      this._resamplerState.phase = 0.0;
      this._resamplerState.prevCount = 0;
      this._resamplerState.prevChannels = 0;
      this._lastResampleSrcRate = null;
      this._lastDrainMs = null;
      this._stalledFullTicks = 0;
      this._stalledFullSinceMs = null;
      this._lastObservedReadCursor = null;
      this._resetDirectResampleState();
      this._guestFramesDrained = 0;
      this._guestUnderruns = 0;
      this._guestUnderrunFrames = 0;
      this._guestOverruns = 0;
      this._guestOverrunFrames = 0;
      this._guestPeakLevel = 0.0;
      this._guestUnderrunFadeCount = 0;
      this._guestRecoveryFadeCount = 0;
      this._guestTrimmedFrames = 0;
      this._guestTrimCount = 0;
      this._lastTelemetryBroadcastMs = null;
      this._lastBroadcastFramesDrained = -1;
      this._lastBroadcastGuestFramesDrained = -1;
      this._firstGuestDrainBroadcasted = false;
      this._telemetryBroadcastCount = 0;
      if (this._guestRing) {
        this._guestRing.resetFadeState();
      }
      this._scratchPool.resetStats();
    }

    reset() {
      if (this.ring) {
        this.ring.reset();
      }
      this._closeTelemetryChannel();
      this._resetTelemetryAndCounters();
    }

    stop() {
      this._stopDrainTimer();
      if (
        this.framesDrained !== this._lastBroadcastFramesDrained ||
        this._guestFramesDrained !== this._lastBroadcastGuestFramesDrained
      ) {
        this._publishAudioStatsInternal(true, false, this._now());
      }
      this.reset();
    }

    destroy() {
      this._stopDrainTimer();
      if (
        this.framesDrained !== this._lastBroadcastFramesDrained ||
        this._guestFramesDrained !== this._lastBroadcastGuestFramesDrained
      ) {
        this._publishAudioStatsInternal(true, false, this._now());
      }
      this.detachGuestPcmRing();
      const prevRing = this.ring;
      this.ring = null;
      this.initialized = false;
      this._hasExternalRingSab = false;
      if (prevRing) {
        if (typeof prevRing.destroy === 'function') {
          prevRing.destroy();
        } else if (typeof prevRing.reset === 'function') {
          prevRing.reset();
        }
      }
      this._closeTelemetryChannel();
      this._resetTelemetryAndCounters();
      this._extractResult.pcm = null;
      this._pullPlanarResult.framesRead = 0;
      this._pullPlanarResult.frameCount = 0;
      this._pullPlanarResult.channels = EMPTY_CHANNELS_ARRAY;
      this._statsScratch = null;
      if (this._scratchPool && typeof this._scratchPool.clear === 'function') {
        this._scratchPool.clear();
      }
    }

    effectiveGain() {
      return this.muted ? 0.0 : this.volume;
    }

    pullSamples(output, gainOverride) {
      if (
        !(output instanceof Float32Array) ||
        (!isSharedArrayBuffer(output.buffer) && isDetachedArrayBuffer(output.buffer))
      ) {
        return 0;
      }
      if (!this.ring) {
        output.fill(0);
        return 0;
      }
      const framesRead = this.ring.pullSamples(output, gainOverride);
      this.totalPulledFrames += framesRead;
      return framesRead;
    }

    _fillStatsInto(out) {
      const ring = this.ring;
      let capacityFrames = 0;
      let availableFrames = 0;
      let freeFrames = 0;
      let bufferFillPct = 0.0;
      let underruns = 0;
      let underrunCount = 0;
      let underrunFrames = 0;
      let underrunRecoveries = 0;
      let fadeOutCount = 0;
      let fadeInCount = 0;
      let peakFillFrames = 0;
      let minFillFrames = 0;
      let avgFillRatio = 0.0;
      let overflows = 0;
      let droppedFrames = 0;
      let ringScratchReuses = 0;
      let ringFastCosineRamps = 0;

      if (ring) {
        if (ringMod && ring instanceof AudioRingBuffer) {
          capacityFrames = ring._capacityFrames;
          availableFrames = ring.availableFrames();
          freeFrames = capacityFrames - availableFrames;
          bufferFillPct =
            capacityFrames > 0
              ? Math.min(100, Math.max(0, (availableFrames / capacityFrames) * 100))
              : 0.0;
          overflows = ring.overflows;
          underruns = ring.underruns;
          underrunCount = underruns;
          underrunFrames = ring.underrunFrames;
          underrunRecoveries = ring._underrunRecoveries;
          fadeOutCount = ring._fadeOutCount;
          fadeInCount = ring._fadeInCount;
          peakFillFrames = ring.peakFillFrames;
          minFillFrames = ring.minFillFrames;
          avgFillRatio = ring.avgFillRatio;
          droppedFrames = ring.droppedFrames;
          ringScratchReuses =
            ring._pullScratchReuses + (ring._pushScratch ? ring._pushScratch.reuses : 0);
          ringFastCosineRamps = ring._fastCosineRamps;
        } else {
          const ringStats = ring.getStats();
          capacityFrames = ringStats.capacityFrames;
          availableFrames = ringStats.availableFrames;
          freeFrames = ringStats.freeFrames;
          bufferFillPct = ringStats.bufferFillPct;
          overflows = ringStats.overflows;
          underruns = ringStats.underruns;
          underrunCount = ringStats.underrunCount;
          underrunFrames = ringStats.underrunFrames;
          underrunRecoveries = ringStats.underrunRecoveries;
          fadeOutCount = ringStats.fadeOutCount;
          fadeInCount = ringStats.fadeInCount;
          peakFillFrames = ringStats.peakFillFrames;
          minFillFrames = ringStats.minFillFrames;
          avgFillRatio = ringStats.avgFillRatio;
          droppedFrames = ringStats.droppedFrames;
          ringScratchReuses = ringStats.scratchBufferReuses || 0;
          ringFastCosineRamps = ringStats.fastCosineRamps || 0;
        }
      }

      const overruns = overflows + this._overruns;
      out.initialized = this.initialized;
      out.outputState = this.outputState;
      out.sampleRate = this.sampleRate;
      out.channels = this.channels;
      out.capacityFrames = capacityFrames;
      out.availableFrames = availableFrames;
      out.freeFrames = freeFrames;
      out.bufferFillPct = bufferFillPct;
      out.volume = this.volume;
      out.muted = this.muted;
      out.effectiveGain = this.effectiveGain();
      out.declickFrames = this._declickFrames;
      out.fadeCurve = this._fadeCurve;
      out.overflowPolicy = this._overflowPolicy;
      out.maxFillRatio = this._maxFillRatio;
      out.targetLatencyMs = this._targetLatencyMs;
      out.underrunRecoveryFrames = this._underrunRecoveryFrames;
      out.framesDrained = this.framesDrained;
      out.packetsReceived = this._packetsReceived;
      out.framesDecoded = this._framesDecoded;
      out.droppedPackets = this._droppedPackets;
      out.underruns = underruns;
      out.underrunCount = underrunCount;
      out.underrunFrames = underrunFrames;
      out.underrunRecoveries = underrunRecoveries;
      out.fadeOutCount = fadeOutCount;
      out.fadeInCount = fadeInCount;
      out.underrunFadeCount = fadeOutCount + this._guestUnderrunFadeCount;
      out.recoveryFadeCount = fadeInCount + this._guestRecoveryFadeCount;
      out.peakFillFrames = peakFillFrames;
      out.minFillFrames = minFillFrames;
      out.avgFillRatio = avgFillRatio;
      out.overruns = overruns;
      out.overflows = overflows;
      out.droppedFrames = droppedFrames;
      out.totalPushedFrames = this.totalPushedFrames;
      out.totalPulledFrames = this.totalPulledFrames;
      out.drainTicks = this._drainTicks;
      out.rejectedPackets = this._rejectedPackets;
      out.sabCopiedPackets = this._sabCopiedPackets;
      out.sanitizedSamples = this._sanitizedSamples;
      out.nanSanitizedSamples = this._sanitizedSamples;
      out.sanitizedNonFiniteSamples = this._sanitizedSamples;
      out.downmixedFrames = this._downmixedFrames;
      out.resampledFrames = this._resampledFrames;
      out.clippedSamples = this._clippedSamples;
      out.softClippedSamples = this._softClippedSamples;
      out.activeVoicePeak = this._activeVoicePeak;
      out.scratchAllocations = this._scratchPool.allocations;
      out.scratchReuses = this._scratchPool.reuses;
      out.scratchBufferReuses = this._scratchPool.reuses + ringScratchReuses;
      out.fastCosineRamps =
        ringFastCosineRamps +
        (this._guestRing ? this._guestRing.fastCosineRamps : 0) +
        this._fastCosineRamps;
      out.zeroAllocDrains = this._zeroAllocDrains;
      out.guestRingAttached = this._guestRing !== null;
      out.guestFramesDrained = this._guestFramesDrained;
      out.guestUnderruns = this._guestUnderruns;
      out.guestOverruns = this._guestOverruns;
      out.guestPeakLevel = this._guestPeakLevel;
      out.guestTrimmedFrames = this._guestTrimmedFrames;
      out.guestTrimCount = this._guestTrimCount;
      return out;
    }

    getStats(optionsOrOut = null) {
      let target = null;
      if (optionsOrOut && typeof optionsOrOut === 'object') {
        if (typeof optionsOrOut.reuse === 'boolean' || 'out' in optionsOrOut) {
          if (optionsOrOut.out && typeof optionsOrOut.out === 'object') {
            target = optionsOrOut.out;
          } else if (optionsOrOut.reuse === true) {
            if (!this._statsScratch) {
              this._statsScratch = {};
            }
            target = this._statsScratch;
          }
        } else {
          target = optionsOrOut;
        }
      }
      return this._fillStatsInto(target || {});
    }

    getSanitizedStats() {
      return buildAudioTelemetrySnapshot(
        this._fillStatsInto(this._broadcastStatsScratch),
        this._nowOpts
      ).stats;
    }

    _resolveInitOutputState(msg) {
      if (typeof msg.outputState === 'string') {
        return normalizeOutputState(msg.outputState, OUTPUT_STATES.HEADLESS_DRAIN);
      }
      if (msg.headless === true || msg.audioAvailable === false || msg.workletAvailable === false) {
        return OUTPUT_STATES.HEADLESS_DRAIN;
      }
      if (typeof msg.audioContextState === 'string') {
        return normalizeOutputState(msg.audioContextState, OUTPUT_STATES.HEADLESS_DRAIN);
      }
      if (this._hasExplicitOutputState) {
        return this.outputState;
      }
      const providedRingSab = extractRingSabFromMessage(msg);
      if (isSharedArrayBuffer(providedRingSab)) {
        return OUTPUT_STATES.ACTIVE;
      }
      return detectDefaultOutputState();
    }

    handleMessage(msg) {
      if (!msg || typeof msg !== 'object' || Array.isArray(msg)) {
        this._rejectedPackets += 1;
        return;
      }

      let safeId;
      try {
        safeId = sanitizeMessageId(msg.id);
      } catch (_err) {
        this._rejectedPackets += 1;
        return;
      }

      try {
        if (msg.init || msg.type === 'init') {
          this._stopDrainTimer();

          if (msg.autoDrain !== undefined) {
            this._autoDrain = Boolean(msg.autoDrain);
          }
          if (msg.drainIntervalMs !== undefined) {
            this._drainIntervalMs = sanitizePositiveInt(
              msg.drainIntervalMs,
              this._drainIntervalMs,
              MIN_DRAIN_INTERVAL_MS,
              MAX_DRAIN_INTERVAL_MS
            );
            this._explicitDrainInterval = true;
          }
          if (
            typeof msg.maxDrainFramesPerTick === 'number' &&
            Number.isFinite(msg.maxDrainFramesPerTick) &&
            msg.maxDrainFramesPerTick > 0
          ) {
            this._explicitMaxDrainFramesPerTick = Math.floor(msg.maxDrainFramesPerTick);
          }
          if (msg.maxPcmBytes !== undefined) {
            this._maxPcmBytes = sanitizePositiveInt(
              msg.maxPcmBytes,
              this._maxPcmBytes,
              Float32Array.BYTES_PER_ELEMENT,
              64 * 1024 * 1024
            );
          }
          if (msg.declickFrames !== undefined) {
            this._declickFrames = sanitizeDeclickFrames(
              msg.declickFrames,
              this._declickFrames
            );
          }
          if (msg.fadeCurve !== undefined || msg.cosineRamp !== undefined) {
            const nextCurve = sanitizeFadeCurve(
              msg.fadeCurve,
              msg.cosineRamp === true ? 'cosine' : this._fadeCurve
            );
            this._fadeCurve = nextCurve;
            this._guestFadeCurve = nextCurve;
          }
          if (msg.targetLatencyMs !== undefined) {
            this._targetLatencyMs = clampTargetLatencyMs(
              msg.targetLatencyMs,
              this._targetLatencyMs
            );
            this._targetLatencyConfigured = true;
            if (msg.drainIntervalMs === undefined) {
              this._drainIntervalMs = sanitizePositiveInt(
                Math.floor(this._targetLatencyMs / 2),
                DEFAULT_DRAIN_INTERVAL_MS,
                MIN_DRAIN_INTERVAL_MS,
                MAX_DRAIN_INTERVAL_MS
              );
            }
          }
          if (msg.overflowPolicy !== undefined) {
            this._overflowPolicy = normalizeOverflowPolicy(
              msg.overflowPolicy,
              this._overflowPolicy
            );
          }
          if (msg.maxFillRatio !== undefined) {
            this._maxFillRatio = sanitizeFillRatio(msg.maxFillRatio, this._maxFillRatio);
          }
          if (msg.underrunRecoveryFrames !== undefined) {
            this._underrunRecoveryFrames = sanitizeNonNegInt(
              msg.underrunRecoveryFrames,
              this._underrunRecoveryFrames
            );
          }
          if (msg.softClip !== undefined) {
            this._softClip = Boolean(msg.softClip);
          }
          if (msg.limiterKnee !== undefined || msg.softClipKnee !== undefined) {
            const rawKnee =
              msg.limiterKnee !== undefined ? msg.limiterKnee : msg.softClipKnee;
            if (typeof rawKnee === 'number' && Number.isFinite(rawKnee) && rawKnee >= 0 && rawKnee <= 1.0) {
              this._limiterKnee = rawKnee;
            }
          }

          const nextSampleRate = sanitizeSampleRate(msg.sampleRate);
          const nextChannels = sanitizePositiveInt(
            msg.channels,
            DEFAULT_CHANNELS,
            1,
            MAX_CHANNELS
          );

          let nextRing;
          if (typeof SharedArrayBuffer === 'undefined') {
            this._rejectedPackets += 1;
            const errReply = {
              ready: false,
              outputState: OUTPUT_STATES.HEADLESS_DRAIN,
              error: 'SharedArrayBuffer is unavailable',
            };
            if (safeId !== undefined) errReply.id = safeId;
            this._safePostMessage(errReply);
            return;
          }
          const rawInitSab = extractRingSabFromMessage(msg);
          if (rawInitSab !== null) {
            if (!isSharedArrayBuffer(rawInitSab)) {
              this._rejectedPackets += 1;
              const errReply = {
                ready: false,
                error: 'Invalid ringSab: expected SharedArrayBuffer',
              };
              if (safeId !== undefined) errReply.id = safeId;
              this._safePostMessage(errReply);
              return;
            }
            const reconfiguringSameSab = Boolean(
              this.ring && this.ring.sab === rawInitSab
            );
            nextRing = new AudioRingBuffer(rawInitSab, {
              channels: nextChannels,
              volume: this.volume,
              muted: this.muted,
              declickFrames: this._declickFrames,
              fadeCurve: this._fadeCurve,
              overflowPolicy: this._overflowPolicy,
              maxFillRatio: this._maxFillRatio,
              underrunRecoveryFrames: this._underrunRecoveryFrames,
            });
            if (reconfiguringSameSab) {
              nextRing.reset();
            }
            this._hasExternalRingSab = true;
          } else {
            const cap = sanitizePositiveInt(
              msg.capacityFrames,
              DEFAULT_CAPACITY_FRAMES,
              1,
              MAX_CAPACITY_FRAMES
            );
            nextRing = AudioRingBuffer.create(cap, nextChannels, {
              declickFrames: this._declickFrames,
              fadeCurve: this._fadeCurve,
              overflowPolicy: this._overflowPolicy,
              maxFillRatio: this._maxFillRatio,
              underrunRecoveryFrames: this._underrunRecoveryFrames,
            });
            nextRing.setVolume(this.volume);
            nextRing.setMuted(this.muted);
            this._hasExternalRingSab = false;
          }

          this.sampleRate = nextSampleRate;
          this.ring = nextRing;
          this.channels = nextRing.channels;
          this.outputState = this._resolveInitOutputState(msg);
          this.initialized = true;
          if (msg.preserveGuestStats === true) {
            this._stalledFullTicks = 0;
            this._stalledFullSinceMs = null;
            this._lastObservedReadCursor = null;
          } else {
            this._resetTelemetryAndCounters();
          }

          if (this._shouldRunTimer()) {
            this._startDrainTimer();
          }

          this._safePostMessage({
            ready: true,
            sampleRate: this.sampleRate,
            channels: this.channels,
            capacityFrames: this.ring.capacityFrames,
          });
          return;
        }

        if (
          msg.attachRingSab ||
          msg.type === 'attach-ring-sab' ||
          msg.type === 'attachRingSab' ||
          msg.type === 'attach-sab'
        ) {
          const sab = extractRingSabFromMessage(msg);
          try {
            const info = this.attachRingSab(sab, msg);
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                attached: true,
                ringSabAttached: true,
                outputState: info.outputState,
                sampleRate: info.sampleRate,
                channels: info.channels,
                capacityFrames: info.capacityFrames,
                guestRingAttached: info.guestRingAttached,
              });
            }
          } catch (attachErr) {
            this._rejectedPackets += 1;
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                attached: false,
                ringSabAttached: this._hasExternalRingSab,
                error: sanitizeErrorMessage(attachErr),
              });
            }
          }
          return;
        }

        if (msg.pushPcm) {
          if (!this.ring) {
            this._rejectedPackets += 1;
            this._safePostMessage({
              id: safeId,
              error: 'AudioMixerWorker not initialized',
            });
            return;
          }

          let extracted;
          let inferredChannels = this.channels;
          const isPlanarPayload =
            msg.planar === true || Array.isArray(msg.channelData);
          this._extractOpts.maxPcmBytes = this._maxPcmBytes;
          if (isPlanarPayload) {
            const planarArr = Array.isArray(msg.channelData) ? msg.channelData : msg.samples;
            extracted = extractPlanarPcmPayload(planarArr, this._extractOpts);
            if (extracted.ok) {
              inferredChannels = extracted.channels;
            }
          } else {
            extracted = extractSafePcmSamples(msg.samples, this._extractOpts);
          }

          if (!extracted.ok) {
            const extractErr = extracted.error;
            this._extractResult.pcm = null;
            this._rejectedPackets += 1;
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                error: extractErr,
              });
            }
            return;
          }

          const extractedPcm = extracted.pcm;
          const extractedCopiedFromSab = extracted.copiedFromSab;
          const extractedSanitizedSamples = extracted.sanitizedSamples;
          this._extractResult.pcm = null;

          const srcChannels = msg.channels !== undefined ? msg.channels : inferredChannels;
          if (!Number.isInteger(srcChannels) || srcChannels < 1 || srcChannels > MAX_CHANNELS) {
            this._rejectedPackets += 1;
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                error: `Unsupported PCM channel count: ${srcChannels}`,
              });
            }
            return;
          }
          if (
            srcChannels !== this.channels &&
            !(this.channels === 2 && SUPPORTED_DOWNMIX_CHANNELS.includes(srcChannels))
          ) {
            this._rejectedPackets += 1;
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                error: `Cannot convert ${srcChannels}-channel PCM into ${this.channels}-channel ring`,
              });
            }
            return;
          }

          const srcSampleRate = msg.sampleRate !== undefined ? msg.sampleRate : this.sampleRate;
          if (
            typeof srcSampleRate !== 'number' ||
            !Number.isFinite(srcSampleRate) ||
            srcSampleRate < MIN_SAMPLE_RATE ||
            srcSampleRate > MAX_SAMPLE_RATE
          ) {
            this._rejectedPackets += 1;
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                error: `Invalid PCM sampleRate: ${srcSampleRate}`,
              });
            }
            return;
          }
          const rateRatio = srcSampleRate / this.sampleRate;
          if (rateRatio > MAX_RESAMPLE_RATIO || 1.0 / rateRatio > MAX_RESAMPLE_RATIO) {
            this._rejectedPackets += 1;
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                error: `PCM sampleRate ratio (${srcSampleRate} -> ${this.sampleRate}) exceeds ${MAX_RESAMPLE_RATIO}x guard`,
              });
            }
            return;
          }

          this._packetsReceived += 1;

          if (extractedCopiedFromSab) {
            this._sabCopiedPackets += 1;
          }
          if (extractedSanitizedSamples > 0) {
            this._sanitizedSamples += extractedSanitizedSamples;
          }

          let pcm = extractedPcm;
          let pcmFrames = Math.floor(pcm.length / srcChannels);

          // Step 1: ITU-R BS.775 multi-channel (5.1 / 7.1 / 4ch) or mono -> stereo downmix/adapt.
          if (srcChannels !== this.channels) {
            const dmStats = this._dmStats;
            dmStats.downmixedFrames = 0;
            dmStats.clippedSamples = 0;
            dmStats.nanSanitizedSamples = 0;
            dmStats.peakLevel = 0.0;
            const dmSoftClip = msg.softClip !== undefined ? Boolean(msg.softClip) : true;
            const dmKnee =
              msg.limiterKnee !== undefined
                ? msg.limiterKnee
                : msg.softClipKnee !== undefined
                  ? msg.softClipKnee
                  : this._limiterKnee;
            const dmOpts = this._downmixOpts;
            dmOpts.centerGain = msg.centerGain;
            dmOpts.surroundGain = msg.surroundGain;
            dmOpts.lfeGain = msg.lfeGain;
            dmOpts.softClip = dmSoftClip;
            dmOpts.limiterKnee = dmKnee;
            pcm = downmixToStereo(pcm, srcChannels, dmOpts);
            pcmFrames = Math.floor(pcm.length / this.channels);
            this._downmixedFrames += dmStats.downmixedFrames;
            this._clippedSamples += dmStats.clippedSamples;
            if (dmSoftClip) {
              this._softClippedSamples += dmStats.clippedSamples;
            }
            this._sanitizedSamples += dmStats.nanSanitizedSamples;
          } else if (msg.softClip === true || (msg.softClip === undefined && this._softClip)) {
            const rawKnee =
              msg.limiterKnee !== undefined
                ? msg.limiterKnee
                : msg.softClipKnee !== undefined
                  ? msg.softClipKnee
                  : this._limiterKnee;
            const knee =
              typeof rawKnee === 'number' &&
              Number.isFinite(rawKnee) &&
              rawKnee >= 0 &&
              rawKnee <= 1.0
                ? rawKnee
                : this._limiterKnee;
            const negKnee = -knee;
            const headroom = 1.0 - knee;
            const sampleCount = pcmFrames * this.channels;
            const limited = this._scratchPool.acquireFloat32Backing('limit', sampleCount);
            let clipped = 0;
            let sanitized = 0;
            for (let i = 0; i < sampleCount; i++) {
              const v = pcm[i];
              if (v - v !== 0) {
                limited[i] = 0.0;
                sanitized += 1;
              } else if (v > knee) {
                clipped += 1;
                if (headroom <= 0.0) {
                  limited[i] = 1.0;
                } else {
                  const c = knee + headroom * Math.tanh((v - knee) / headroom);
                  limited[i] = c > 1.0 ? 1.0 : c;
                }
              } else if (v < negKnee) {
                clipped += 1;
                if (headroom <= 0.0) {
                  limited[i] = -1.0;
                } else {
                  const c = knee + headroom * Math.tanh((-v - knee) / headroom);
                  limited[i] = c > 1.0 ? -1.0 : -c;
                }
              } else {
                limited[i] = v;
              }
            }
            this._clippedSamples += clipped;
            this._softClippedSamples += clipped;
            if (sanitized > 0) {
              this._sanitizedSamples += sanitized;
            }
            pcm = limited;
          }

          // Step 2: Smooth 44.1 kHz <-> 48 kHz (and general) linear resampling with phase continuity.
          if (srcSampleRate !== this.sampleRate) {
            if (this._lastResampleSrcRate !== srcSampleRate) {
              this._resamplerState.phase = 0.0;
              this._resamplerState.prevCount = 0;
              this._resamplerState.prevChannels = 0;
              this._lastResampleSrcRate = srcSampleRate;
            }
            const maxOutputFrames = Math.max(
              1,
              Math.floor(this._maxPcmBytes / (this.channels * Float32Array.BYTES_PER_ELEMENT))
            );
            const rsStats = this._rsStats;
            rsStats.resampledFrames = 0;
            rsStats.nanSanitizedSamples = 0;
            rsStats.clippedSamples = 0;
            const rsOpts = this._resampleOpts;
            rsOpts.srcFrames = pcmFrames;
            rsOpts.state = this._resamplerState;
            rsOpts.maxOutputFrames = maxOutputFrames;
            rsOpts.targetOutputFrames = 0;
            rsOpts.scratch = this._scratchPool;
            rsOpts.stats = rsStats;
            rsOpts.softClip = false;
            rsOpts.limiterKnee = this._limiterKnee;
            pcm = resampleLinear(pcm, this.channels, srcSampleRate, this.sampleRate, rsOpts);
            pcmFrames = Math.floor(pcm.length / this.channels);
            this._resampledFrames += rsStats.resampledFrames;
            this._sanitizedSamples += rsStats.nanSanitizedSamples;
            this._clippedSamples += rsStats.clippedSamples;
          } else if (this._lastResampleSrcRate !== null) {
            this._resamplerState.phase = 0.0;
            this._resamplerState.prevCount = 0;
            this._resamplerState.prevChannels = 0;
            this._lastResampleSrcRate = null;
          }

          const inputFrames = pcmFrames;
          this._framesDecoded += inputFrames;

          if (msg.convertToPlanar === true && inputFrames > 0) {
            this._scratchPool.deinterleave(pcm, this.channels, inputFrames);
          }

          if (
            typeof msg.activeVoices === 'number' &&
            Number.isFinite(msg.activeVoices) &&
            msg.activeVoices >= 0
          ) {
            this.recordActiveVoices(msg.activeVoices);
          } else if (inputFrames > 0) {
            this.recordActiveVoices(1);
          }

          if (inputFrames > 0 && this._shouldDrain()) {
            const free = this.ring.freeFrames();
            if (inputFrames > free) {
              const deficit = inputFrames - free;
              const drainCap = this._effectiveMaxDrainFramesPerTick();
              const drainBudget =
                this._explicitMaxDrainFramesPerTick !== null
                  ? Math.min(deficit, drainCap)
                  : Math.min(deficit, Math.max(drainCap, this.ring.capacityFrames));
              const preDrained = this.ring.discardFrames(drainBudget);
              if (preDrained > 0) {
                this.framesDrained += preDrained;
              }
            }
          }

          const pktPolicy =
            msg.overflowPolicy !== undefined
              ? normalizeOverflowPolicy(msg.overflowPolicy, this._overflowPolicy)
              : this._overflowPolicy;
          this._pushOpts.frameCount = inputFrames;
          this._pushOpts.overflowPolicy = pktPolicy;
          this._pushOpts.maxFillFrames = this._effectiveMaxFillFrames();

          const pushedFrames =
            inputFrames > 0 ? this.ring.pushSamples(pcm, this._pushOpts) : 0;
          const droppedFrames = inputFrames > 0 ? this.ring._lastPushDroppedFrames : 0;
          const overflowed = inputFrames > 0 ? this.ring._lastPushOverflowed : false;
          this.totalPushedFrames += pushedFrames;
          if (overflowed || droppedFrames > 0) {
            this._droppedPackets += 1;
          }

          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              pushedFrames,
              droppedFrames,
              availableFrames: this.ring.availableFrames(),
            });
          }
          return;
        }

        if (msg.pullPlanar) {
          if (!this.ring) {
            this._rejectedPackets += 1;
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                error: 'AudioMixerWorker not initialized',
              });
            }
            return;
          }
          const reqFrames = sanitizeNonNegInt(msg.frameCount, 128);
          const pulled = this.pullPlanar(reqFrames, msg.gainOverride);
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              framesRead: pulled.framesRead,
              frameCount: pulled.frameCount,
              channels: this.channels,
              availableFrames: this.ring.availableFrames(),
              bufferFillPct: this.ring.bufferFillPct,
            });
          }
          return;
        }

        if (msg.attachGuestPcmRing || msg.type === 'attach-guest-pcm-ring') {
          const desc = extractGuestRingDescriptor(msg);
          try {
            const info = this.attachGuestPcmRing(desc);
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                attached: true,
                guestRingAttached: true,
                sampleRate: info.sampleRate,
                channels: info.channels,
                capacitySamples: info.capacitySamples,
                capacityFrames: info.capacityFrames,
                quantumFrames: info.quantumFrames,
              });
            }
          } catch (attachErr) {
            this._rejectedPackets += 1;
            if (safeId !== undefined) {
              this._safePostMessage({
                id: safeId,
                attached: false,
                guestRingAttached: this._guestRing !== null,
                error: sanitizeErrorMessage(attachErr),
              });
            }
          }
          return;
        }

        if (msg.drainGuestPcmRing || msg.type === 'drain-guest-pcm-ring') {
          const drainArg =
            typeof msg.drainGuestPcmRing === 'object' && msg.drainGuestPcmRing !== null
              ? msg.drainGuestPcmRing
              : msg;
          const res = this.drainGuestPcmRing(drainArg);
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              guestRingAttached: this._guestRing !== null,
              framesDrained: res.framesDrained,
              requestedFrames: res.requestedFrames,
              pushedFrames: res.pushedFrames,
              droppedFrames: res.droppedFrames,
              underrun: res.underrun,
              underrunFrames: res.underrunFrames,
              overrun: res.overrun,
              overrunDroppedFrames: res.overrunDroppedFrames,
              peakLevel: res.peakLevel,
              guestFramesDrained: this._guestFramesDrained,
              guestUnderruns: this._guestUnderruns,
              guestOverruns: this._guestOverruns,
              guestPeakLevel: this._guestPeakLevel,
              zeroAlloc: res.zeroAlloc,
              zeroAllocDrains: this._zeroAllocDrains,
              sanitizedNonFiniteSamples: this._sanitizedSamples,
              softClippedSamples: this._softClippedSamples,
              availableFrames: this.ring ? this.ring.availableFrames() : 0,
            });
          }
          return;
        }

        if (msg.detachGuestPcmRing || msg.type === 'detach-guest-pcm-ring') {
          const res = this.detachGuestPcmRing();
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              detached: true,
              wasAttached: res.wasAttached,
              guestRingAttached: false,
            });
          }
          return;
        }

        if (msg.drain || msg.drainRing) {
          const drainedFrames = this.drain(
            msg.maxFrames,
            msg.force ? DRAIN_FORCE_TRUE : DRAIN_FORCE_FALSE
          );
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              drainedFrames,
              framesDrained: this.framesDrained,
              outputState: this.outputState,
              availableFrames: this.ring ? this.ring.availableFrames() : 0,
            });
          }
          return;
        }

        if (
          msg.type === 'set-target-latency' ||
          msg.type === 'setTargetLatencyMs' ||
          msg.type === 'setTargetLatency' ||
          msg.setTargetLatency ||
          msg.setTargetLatencyMs
        ) {
          const rawMs =
            msg.targetLatencyMs !== undefined
              ? msg.targetLatencyMs
              : msg.latencyMs !== undefined
                ? msg.latencyMs
                : msg.ms;
          const appliedMs = this.setTargetLatencyMs(rawMs);
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              type: 'target-latency',
              targetLatencyMs: appliedMs,
              targetLatencyFrames: this.targetLatencyFrames,
              drainWatermarkFrames: this.drainWatermarkFrames,
              drainIntervalMs: this._drainIntervalMs,
            });
          }
          return;
        }

        if (
          msg.type === 'setFadeCurve' ||
          msg.type === 'set-fade-curve' ||
          msg.setFadeCurve
        ) {
          const appliedCurve = this.setFadeCurve(
            msg.fadeCurve !== undefined ? msg.fadeCurve : msg.curve
          );
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              type: 'fade-curve',
              fadeCurve: appliedCurve,
            });
          }
          return;
        }

        if (
          msg.setSampleRate ||
          msg.type === 'set-sample-rate' ||
          msg.type === 'setSampleRate'
        ) {
          const appliedRate = this.setSampleRate(msg.sampleRate);
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              type: 'sample-rate',
              sampleRate: appliedRate,
            });
          }
          return;
        }

        if (msg.setOutputState || msg.type === 'output-state' || msg.type === 'audio-context-state') {
          const attachedSab =
            msg.ringSab !== undefined && msg.ringSab !== null
              ? msg.ringSab
              : msg.audioSab !== undefined && msg.audioSab !== null
                ? msg.audioSab
                : null;
          if (isSharedArrayBuffer(attachedSab) && (!this.ring || this.ring.sab !== attachedSab)) {
            this.attachRingSab(attachedSab, msg);
          }
          const stateOpts = this._stateOptsScratch;
          stateOpts.sampleRate = undefined;
          stateOpts.resyncBacklog = false;
          let hasStateOpts = false;
          if (msg.sampleRate !== undefined) {
            stateOpts.sampleRate = msg.sampleRate;
            hasStateOpts = true;
          }
          if (msg.resyncBacklog !== undefined) {
            stateOpts.resyncBacklog = Boolean(msg.resyncBacklog);
            hasStateOpts = true;
          }
          const nextState = this.setOutputState(
            msg.outputState !== undefined
              ? msg.outputState
              : msg.state !== undefined
                ? msg.state
                : msg.audioContextState,
            hasStateOpts ? stateOpts : null
          );
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              outputState: nextState,
              sampleRate: this.sampleRate,
            });
          }
          return;
        }

        if (msg.setVolume || msg.type === 'setVolume' || msg.type === 'setMasterGain') {
          const rawVol = msg.volume !== undefined ? msg.volume : msg.gain;
          if (typeof rawVol === 'number' && Number.isFinite(rawVol)) {
            this.volume = clampVolume(rawVol);
          }
          if (typeof msg.muted === 'boolean') {
            this.muted = msg.muted;
          }
          if (this.ring) {
            this.ring.setVolume(this.volume);
            this.ring.setMuted(this.muted);
          }
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              volume: this.volume,
              muted: this.muted,
              effectiveGain: this.effectiveGain(),
            });
          }
          return;
        }

        if (msg.setMute || msg.type === 'setMuted' || msg.type === 'setMute') {
          this.muted = Boolean(msg.muted);
          if (this.ring) {
            this.ring.setMuted(this.muted);
          }
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              volume: this.volume,
              muted: this.muted,
              effectiveGain: this.effectiveGain(),
            });
          }
          return;
        }

        if (msg.reset || msg.type === 'reset') {
          this.reset();
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              reset: true,
              outputState: this.outputState,
            });
          }
          return;
        }

        if (msg.destroy || msg.type === 'destroy') {
          this.destroy();
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              stopped: true,
              destroyed: true,
              outputState: this.outputState,
            });
          }
          return;
        }

        if (msg.stop || msg.type === 'stop') {
          this.stop();
          if (safeId !== undefined) {
            this._safePostMessage({
              id: safeId,
              stopped: true,
              outputState: this.outputState,
            });
          }
          return;
        }

        if (
          msg.stats ||
          msg.type === 'audio-stats' ||
          msg.type === 'request-audio-stats'
        ) {
          const snapshot = buildAudioTelemetrySnapshot(
            this._fillStatsInto(this._broadcastStatsScratch),
            this._nowOpts
          );
          const reply = {
            type: 'audio-stats',
            id: safeId,
            stats: snapshot.stats,
            timestamp: snapshot.timestamp,
          };
          this._safePostMessage(reply);
          return;
        }
      } catch (err) {
        this._rejectedPackets += 1;
        if (safeId !== undefined) {
          this._safePostMessage({
            id: safeId,
            error: sanitizeErrorMessage(err),
          });
        }
      }
    }
  }

  const exportsObj = {
    AudioRingBuffer,
    AudioMixerWorker,
    GuestPcmRingReader,
    PcmScratchPool,
    OUTPUT_STATES,
    OVERFLOW_POLICIES,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_CHANNELS,
    DEFAULT_CAPACITY_FRAMES,
    MAX_CAPACITY_FRAMES,
    MAX_CHANNELS,
    DEFAULT_DRAIN_INTERVAL_MS,
    DEFAULT_ACTIVE_PUMP_INTERVAL_MS,
    DEFAULT_TARGET_LATENCY_MS,
    MIN_TARGET_LATENCY_MS,
    MAX_TARGET_LATENCY_MS,
    DEFAULT_MAX_PCM_BYTES,
    DEFAULT_DECLICK_FRAMES,
    MAX_DECLICK_FRAMES,
    DEFAULT_FADE_CURVE,
    DEFAULT_SOFT_CLIP_KNEE,
    DEFAULT_OVERFLOW_POLICY,
    DEFAULT_MAX_FILL_RATIO,
    DEFAULT_UNDERRUN_RECOVERY_FRAMES,
    GUEST_PCM_RING_DEFAULT_SAMPLE_RATE,
    GUEST_PCM_RING_CHANNELS,
    GUEST_PCM_RING_DEFAULT_CAPACITY_SAMPLES,
    GUEST_PCM_RING_DEFAULT_QUANTUM_FRAMES,
    GUEST_PCM_RING_ACTIVE_BURST_CHUNK_FRAMES,
    PROGRESS_CHANNEL_NAME,
    DEFAULT_TELEMETRY_BROADCAST_INTERVAL_MS,
    ITU_BS775_CENTER_GAIN,
    ITU_BS775_SURROUND_GAIN,
    ITU_BS775_LFE_GAIN,
    MAX_RESAMPLE_RATIO,
    DEFAULT_MAX_RESAMPLE_FRAMES,
    SUPPORTED_DOWNMIX_CHANNELS,
    RING_HEADER_BYTES,
    clampTargetLatencyMs,
    deinterleavePcm,
    interleavePcm,
    extractSafePcmSamples,
    clonePcmForTransfer,
    sanitizeTransferList,
    softClipSample,
    applyFadeRamp,
    sanitizeAndSoftLimitBuffer,
    downmixToStereo,
    resampleLinear,
    buildAudioTelemetrySnapshot,
  };

  // UMD-style exports for browser globals and Node.js tests.
  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6Audio = exportsObj;
  } else if (root) {
    root.PlayGta6Audio = exportsObj;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  }

  // Classic Dedicated Worker execution path.
  const isDedicatedWorker =
    typeof self !== 'undefined' &&
    typeof self.postMessage === 'function' &&
    typeof window === 'undefined';

  if (isDedicatedWorker) {
    const worker = new AudioMixerWorker(
      (payload, transfer) => {
        if (Array.isArray(transfer) && transfer.length > 0) {
          const safeTransfer = sanitizeTransferList(transfer);
          if (safeTransfer.length > 0) {
            self.postMessage(payload, safeTransfer);
            return;
          }
        }
        self.postMessage(payload);
      },
      { telemetryBroadcast: true }
    );
    self.playGta6AudioWorker = worker;
    self.onmessage = (ev) => {
      try {
        worker.handleMessage(ev ? ev.data : null);
      } catch (_err) {
        // Never allow an uncaught worker error to disrupt game boot.
      }
    };
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
