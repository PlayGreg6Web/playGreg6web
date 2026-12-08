'use strict';

// Shared-slab GPU->CPU readback batcher & zero-alloc delivery (#2419).
// Packs multiple ReadbackBuffer (4B-aligned) and ReadbackTexture (256B-aligned)
// copies into pooled MAP_READ | COPY_DST slabs, issuing ONE mapAsync() and ONE
// getMappedRange() per slab, copying rows directly into cached guest-memory views
// with zero per-row allocations, and coalescing Atomics.add / Atomics.notify per doneAddr.
//
// Zero external dependencies; UMD export for classic Web Workers
// (importScripts + globalThis.PlayGta6ReadbackSlabBatcher) and Node CommonJS (module.exports).

(function (root) {
  const MIN_SLAB_BYTES = 256 * 1024;
  const MID_SLAB_BYTES = 1024 * 1024;
  const MAX_SLAB_BYTES = 4 * 1024 * 1024;
  const DEFAULT_MAX_TOTAL_SLAB_BYTES = 32 * 1024 * 1024;
  const DEFAULT_MAX_SLABS_PER_TIER = 16;
  const BUFFER_OFFSET_ALIGNMENT = 4;
  const TEXTURE_OFFSET_ALIGNMENT = 256;
  const READBACK_DONE_SEQ_MAGIC = 0x51534252;

  function defaultSafeDestroy(obj) {
    if (obj && typeof obj.destroy === 'function') {
      try { obj.destroy(); } catch (_) {}
    }
  }

  function resolveReadbackUsage() {
    return typeof GPUBufferUsage !== 'undefined'
      ? (GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)
      : (0x0001 | 0x0008);
  }

  function resolveStagingPoolModule() {
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6ReadbackStagingPool) {
      return globalThis.PlayGta6ReadbackStagingPool;
    }
    try {
      if (typeof importScripts === 'function') {
        importScripts('./readback_staging_pool.js');
        return (typeof globalThis !== 'undefined' && globalThis.PlayGta6ReadbackStagingPool) || null;
      }
      if (typeof require === 'function') return require('./readback_staging_pool.js');
    } catch (_) {}
    return null;
  }

  function alignUp(value, alignment) {
    const rem = value % alignment;
    return rem === 0 ? value : value + (alignment - rem);
  }

  function selectSlabSize(requiredBytes, minSlabBytes = MIN_SLAB_BYTES, maxSlabBytes = MAX_SLAB_BYTES) {
    if (typeof requiredBytes !== 'number' || !Number.isFinite(requiredBytes) || requiredBytes <= 0) return 0;
    const req = Math.ceil(requiredBytes);
    if (req > maxSlabBytes) return 0;
    if (minSlabBytes === MIN_SLAB_BYTES && maxSlabBytes === MAX_SLAB_BYTES) {
      return req <= MIN_SLAB_BYTES ? MIN_SLAB_BYTES : req <= MID_SLAB_BYTES ? MID_SLAB_BYTES : MAX_SLAB_BYTES;
    }
    let size = minSlabBytes;
    while (size < req) size *= 2;
    return size <= maxSlabBytes ? size : 0;
  }

  class GuestMemoryViewCache {
    constructor() { this.clear(); }

    resolve(memory) {
      if (!memory || typeof memory.byteLength !== 'number') { this.clear(); return null; }
      const byteLength = memory.byteLength;
      if (this._buffer !== memory || !this._u8 || this._u8.byteLength !== byteLength) {
        this._buffer = memory;
        this._u8 = new Uint8Array(memory);
        const wordLen = Math.floor(byteLength / 4);
        this._u32 = new Uint32Array(memory, 0, wordLen);
        this._i32 = new Int32Array(memory, 0, wordLen);
        this._shared = typeof SharedArrayBuffer !== 'undefined' && memory instanceof SharedArrayBuffer;
      }
      return this;
    }

    clear() {
      this._buffer = null; this._u8 = null; this._u32 = null; this._i32 = null; this._shared = false;
    }
  }

  function copyEntryToGuestMemory(views, req, layout, mapped, slabOffset) {
    if (!views || !views._u8 || !mapped || !layout || !req) return false;
    if (!(req.dstAddr >= 0) || req.dstAddr + req.size > views._u8.byteLength) return false;
    const dst = views._u8;
    if (req.kind === 'buffer') {
      const srcStart = slabOffset + layout.skip;
      const srcEnd = srcStart + req.size;
      if (srcStart < 0 || srcEnd > mapped.byteLength) return false;
      dst.set(mapped.subarray(srcStart, srcEnd), req.dstAddr);
      return true;
    }
    const rowBytes = layout.rowBytes;
    if (!(rowBytes > 0) || rowBytes > req.bytesPerRow) return false;
    const { depth, rows, stagingRowsPerImage, stagingRow } = layout;
    const dstRowsPerImage = req.rowsPerImage;
    const dstPitch = req.bytesPerRow;
    const dstBase = req.dstAddr;
    const reqSize = req.size;
    for (let z = 0; z < depth; z += 1) {
      const srcZBase = slabOffset + z * stagingRowsPerImage * stagingRow;
      const dstZBase = z * dstRowsPerImage * dstPitch;
      for (let r = 0; r < rows; r += 1) {
        const dstRel = dstZBase + r * dstPitch;
        if (dstRel + rowBytes > reqSize) return true;
        const srcRow = srcZBase + r * stagingRow;
        if (srcRow + rowBytes > mapped.byteLength) return false;
        dst.set(mapped.subarray(srcRow, srcRow + rowBytes), dstBase + dstRel);
      }
    }
    return true;
  }

  function reportReadbackSeqCached(views, req) {
    const doneAddr = req.doneAddr;
    if (!(doneAddr >= 0) || doneAddr % 4 !== 0 || doneAddr + 16 > views._u8.byteLength) return;
    const baseIdx = doneAddr / 4;
    const u32 = views._u32;
    const slots = u32[baseIdx + 2];
    if (u32[baseIdx + 1] !== READBACK_DONE_SEQ_MAGIC || !(slots > 0) || slots > 65536 || (slots & (slots - 1)) !== 0) return;
    const slotAddr = doneAddr + 16 + ((req.seq >>> 0) & (slots - 1)) * 4;
    if (slotAddr + 4 > views._u8.byteLength) return;
    const slotIdx = slotAddr / 4;
    if (views._shared) { Atomics.store(u32, baseIdx + 3, 1); Atomics.store(u32, slotIdx, req.seq >>> 0); }
    else { u32[baseIdx + 3] = 1; u32[slotIdx] = req.seq >>> 0; }
  }

  function hasInFlightBlockingReadbackMaps(host) {
    if (!host || typeof host !== 'object') return false;
    const blocking = host._inFlightBlockingReadbackMaps;
    if (typeof blocking === 'number') {
      if (blocking > 0) return true;
      if (typeof host._inFlightNonBlockingReadbackMaps === 'number') {
        return (host._inFlightReadbackMaps || 0) > host._inFlightNonBlockingReadbackMaps;
      }
      return false;
    }
    return (host._inFlightReadbackMaps || 0) > 0;
  }

  function hasPendingBlockingRecordedReadbacks(host) {
    const list = host && host._recordedReadbacks;
    if (!Array.isArray(list) || list.length === 0) return false;
    for (let i = 0, len = list.length; i < len; i += 1) {
      const entry = list[i];
      if (entry && !(entry.req && entry.req.nonBlocking === true)) return true;
    }
    return false;
  }

  function hasBlockingReadbacks(host) {
    if (!host || typeof host !== 'object') return false;
    return Boolean(
      hasInFlightBlockingReadbackMaps(host) ||
        host._readbackFlushWanted === true ||
        hasPendingBlockingRecordedReadbacks(host)
    );
  }

  function wakeReadbackWaiters(host) {
    if (!host || hasInFlightBlockingReadbackMaps(host)) return;
    if (host.asyncPipelineCache && typeof host.asyncPipelineCache.notifyExternalReady === 'function') {
      host.asyncPipelineCache.notifyExternalReady();
    }
    if (host._rangedShaderWaitingForReadbacks === true && typeof host._scheduleRangedShaderCompilePump === 'function') {
      host._rangedShaderWaitingForReadbacks = false;
      host._rangedShaderReadbackYieldStartMs = 0;
      host._scheduleRangedShaderCompilePump(true, 0);
    }
  }

  function bumpDoneAddr(views, doneAddr, delta) {
    const baseIdx = doneAddr / 4;
    if (views._shared) { Atomics.add(views._u32, baseIdx, delta); Atomics.notify(views._i32, baseIdx); }
    else { views._u32[baseIdx] += delta; }
  }

  function deliverSlabEntryPhase(host, views, entries, mapped, doneAddrsScratch, doneCountsScratch, filterNonBlocking) {
    const memLen = views && views._u8 ? views._u8.byteLength : 0;
    const stats = host && host.readbackStats ? host.readbackStats : null;
    let uniqueDoneCount = 0;
    let liveDelivered = 0;
    for (let i = 0, len = entries.length; i < len; i += 1) {
      const se = entries[i];
      if (!se || se.evicted) continue;
      const req = se.req;
      if (filterNonBlocking !== null && Boolean(req && req.nonBlocking === true) !== filterNonBlocking) continue;
      liveDelivered += 1;
      let ok = false;
      if (mapped && views) {
        try { ok = copyEntryToGuestMemory(views, req, se.layout, mapped, se.slabOffset); } catch (_) { ok = false; }
      }
      if (views && req && req.doneAddr >= 0 && req.doneAddr % 4 === 0 && req.doneAddr + 4 <= memLen) {
        try {
          reportReadbackSeqCached(views, req);
          const doneAddr = req.doneAddr;
          let idx = uniqueDoneCount > 0 && doneAddrsScratch[0] === doneAddr ? 0 : -1;
          if (idx < 0) {
            for (let k = 0; k < uniqueDoneCount; k += 1) {
              if (doneAddrsScratch[k] === doneAddr) { idx = k; break; }
            }
          }
          if (idx >= 0) doneCountsScratch[idx] += 1;
          else { doneAddrsScratch[uniqueDoneCount] = doneAddr; doneCountsScratch[uniqueDoneCount] = 1; uniqueDoneCount += 1; }
        } catch (_) {}
      }
      if (stats) {
        if (ok) { stats.delivered += 1; stats.bytes += req.size; } else { stats.failed += 1; }
      }
    }
    if (views && uniqueDoneCount > 0) {
      try { for (let i = 0; i < uniqueDoneCount; i += 1) bumpDoneAddr(views, doneAddrsScratch[i], doneCountsScratch[i]); } catch (_) {}
    }
    return liveDelivered;
  }

  function deliverSlabEntries(host, views, entries, mapped, doneAddrsScratch, doneCountsScratch) {
    let hasBlocking = false;
    let hasNonBlocking = false;
    for (let i = 0, len = entries.length; i < len; i += 1) {
      const se = entries[i];
      if (!se || se.evicted) continue;
      if (se.req && se.req.nonBlocking === true) hasNonBlocking = true;
      else hasBlocking = true;
      if (hasBlocking && hasNonBlocking) break;
    }
    let liveDelivered = 0;
    if (hasBlocking && hasNonBlocking) {
      // Deliver & notify blocking entries first so guest waiters wake before non-blocking copies run.
      liveDelivered += deliverSlabEntryPhase(host, views, entries, mapped, doneAddrsScratch, doneCountsScratch, false);
      liveDelivered += deliverSlabEntryPhase(host, views, entries, mapped, doneAddrsScratch, doneCountsScratch, true);
    } else {
      liveDelivered = deliverSlabEntryPhase(host, views, entries, mapped, doneAddrsScratch, doneCountsScratch, null);
    }
    const rbTrace = host && host._rbTrace ? host._rbTrace : null;
    if (rbTrace) {
      for (let i = 0; i < liveDelivered; i += 1) rbTrace.noteDelivered();
    }
    return liveDelivered;
  }

  function deliverSingleEntry(host, views, req, layout, mapped) {
    let ok = false;
    if (views && views._u8 && req) {
      if (mapped && layout) {
        try { ok = copyEntryToGuestMemory(views, req, layout, mapped, 0); } catch (_) { ok = false; }
      }
      const doneAddr = req.doneAddr;
      if (doneAddr >= 0 && doneAddr % 4 === 0 && doneAddr + 4 <= views._u8.byteLength) {
        try { reportReadbackSeqCached(views, req); bumpDoneAddr(views, doneAddr, 1); } catch (_) {}
      }
    }
    if (host && host.readbackStats) {
      if (ok) { host.readbackStats.delivered += 1; host.readbackStats.bytes += req.size; }
      else { host.readbackStats.failed += 1; }
    }
    if (host && host._rbTrace) host._rbTrace.noteDelivered();
    return ok;
  }

  class ReadbackSlabBatcher {
    constructor(options = null) {
      const opts = options && typeof options === 'object' ? options : null;
      this._minSlabBytes = opts && typeof opts.minSlabBytes === 'number' && opts.minSlabBytes >= 256 ? opts.minSlabBytes : MIN_SLAB_BYTES;
      this._maxSlabBytes = opts && typeof opts.maxSlabBytes === 'number' && opts.maxSlabBytes >= this._minSlabBytes ? opts.maxSlabBytes : MAX_SLAB_BYTES;
      this._maxTotalBytes = opts && typeof opts.maxTotalBytes === 'number' && opts.maxTotalBytes >= 0 ? opts.maxTotalBytes : DEFAULT_MAX_TOTAL_SLAB_BYTES;
      this._maxSlabsPerTier = opts && typeof opts.maxSlabsPerTier === 'number' && opts.maxSlabsPerTier >= 0 ? opts.maxSlabsPerTier : DEFAULT_MAX_SLABS_PER_TIER;
      if (opts && opts.slabPool) {
        this._pool = opts.slabPool;
      } else {
        const poolMod = resolveStagingPoolModule();
        const factory = poolMod && (poolMod.createReadbackSlabPool || poolMod.createReadbackStagingPool);
        this._pool = typeof factory === 'function'
          ? factory({
              minBucketBytes: this._minSlabBytes, maxBufferBytes: this._maxSlabBytes,
              maxTotalBytes: this._maxTotalBytes, maxBuffersPerBucket: this._maxSlabsPerTier,
            })
          : null;
      }
      this._device = null;
      this._generation = 1;
      this._activeBlockingSlab = null;
      this._activeNonBlockingSlab = null;
      this._sealedSlabs = [];
      this._pendingBlockingCount = 0;
      this._guestViews = new GuestMemoryViewCache();
      this._doneAddrsScratch = [];
      this._doneCountsScratch = [];
      this._slabsOpened = 0; this._batchedEntries = 0; this._batchedBytes = 0;
      this._slabMapCalls = 0; this._singleBufferFallbacks = 0; this._oversizeFallbacks = 0;
    }

    hasBlockingPending() {
      return this._pendingBlockingCount > 0;
    }

    hasActiveSlabFor(encoder, nonBlocking) {
      if (nonBlocking === true) {
        return Boolean(this._activeNonBlockingSlab && this._activeNonBlockingSlab.encoder === encoder && this._activeNonBlockingSlab.buffer);
      }
      if (nonBlocking === false) {
        return Boolean(this._activeBlockingSlab && this._activeBlockingSlab.encoder === encoder && this._activeBlockingSlab.buffer);
      }
      return Boolean(
        (this._activeBlockingSlab && this._activeBlockingSlab.encoder === encoder && this._activeBlockingSlab.buffer) ||
          (this._activeNonBlockingSlab && this._activeNonBlockingSlab.encoder === encoder && this._activeNonBlockingSlab.buffer)
      );
    }

    shouldUseSlab(host, encoder, stagingSize) {
      if (!(stagingSize > 0) || stagingSize > this._maxSlabBytes) return false;
      if (this.hasActiveSlabFor(encoder)) return true;
      if (Array.isArray(host._recordedReadbacks) && host._recordedReadbacks.length > 1) return true;
      const cmds = host._passCommands;
      if (Array.isArray(cmds) && cmds.length >= 2) {
        let rbCount = 0;
        for (let i = 0, len = cmds.length; i < len; i += 1) {
          if (cmds[i] && cmds[i].type === 'readback' && ++rbCount >= 2) return true;
        }
      }
      return false;
    }

    _sealSlabSlot(nonBlocking) {
      const slab = nonBlocking ? this._activeNonBlockingSlab : this._activeBlockingSlab;
      if (!slab) return;
      slab.sealed = true;
      slab.encoder = null;
      this._sealedSlabs.push(slab);
      if (nonBlocking) this._activeNonBlockingSlab = null;
      else this._activeBlockingSlab = null;
    }

    sealActiveSlab(nonBlocking) {
      if (nonBlocking === true) { this._sealSlabSlot(true); return; }
      if (nonBlocking === false) { this._sealSlabSlot(false); return; }
      this._sealSlabSlot(false);
      this._sealSlabSlot(true);
    }

    allocate(device, encoder, req, layout, alignment = BUFFER_OFFSET_ALIGNMENT) {
      if (!device || !encoder || !req || !layout) return null;
      const copyBytes = layout.stagingSize;
      if (!(copyBytes > 0) || copyBytes > this._maxSlabBytes) {
        if (copyBytes > this._maxSlabBytes) this._oversizeFallbacks += 1;
        return null;
      }
      if (this._device !== null && this._device !== device) this.destroyAll();
      this._device = device;
      const align = alignment >= TEXTURE_OFFSET_ALIGNMENT ? TEXTURE_OFFSET_ALIGNMENT : BUFFER_OFFSET_ALIGNMENT;
      const isNonBlocking = Boolean(req.nonBlocking);
      let slab = isNonBlocking ? this._activeNonBlockingSlab : this._activeBlockingSlab;
      if (slab) {
        const offset = slab.encoder === encoder && slab.nonBlocking === isNonBlocking ? alignUp(slab.usedBytes, align) : -1;
        if (offset >= 0 && offset + copyBytes <= slab.capacity) {
          slab.usedBytes = alignUp(offset + copyBytes, BUFFER_OFFSET_ALIGNMENT);
          const slabEntry = { req, layout, slabOffset: offset, evicted: false };
          slab.entries.push(slabEntry);
          slab.liveCount += 1;
          if (!isNonBlocking) {
            slab.blockingLiveCount += 1;
            this._pendingBlockingCount += 1;
          }
          this._batchedEntries += 1;
          this._batchedBytes += copyBytes;
          return { slab, buffer: slab.buffer, offset, slabEntry };
        }
        this._sealSlabSlot(isNonBlocking);
      }
      const slabSize = selectSlabSize(copyBytes, this._minSlabBytes, this._maxSlabBytes);
      if (slabSize <= 0) { this._oversizeFallbacks += 1; return null; }
      const buffer = this._pool
        ? this._pool.acquire(device, slabSize)
        : typeof device.createBuffer === 'function'
          ? device.createBuffer({ size: slabSize, usage: resolveReadbackUsage() })
          : null;
      if (!buffer) return null;
      const capacity = typeof buffer.size === 'number' && buffer.size >= slabSize ? buffer.size : slabSize;
      const slabEntry = { req, layout, slabOffset: 0, evicted: false };
      slab = {
        buffer, capacity, usedBytes: alignUp(copyBytes, BUFFER_OFFSET_ALIGNMENT), encoder,
        nonBlocking: isNonBlocking, entries: [slabEntry], liveCount: 1,
        blockingLiveCount: isNonBlocking ? 0 : 1,
        generation: this._generation, sealed: false, _started: false,
      };
      if (isNonBlocking) this._activeNonBlockingSlab = slab;
      else {
        this._activeBlockingSlab = slab;
        this._pendingBlockingCount += 1;
      }
      this._slabsOpened += 1;
      this._batchedEntries += 1;
      this._batchedBytes += copyBytes;
      return { slab, buffer, offset: 0, slabEntry };
    }

    evictEntry(slab, slabEntry, safeDestroy = defaultSafeDestroy) {
      if (!slab || !slabEntry || slabEntry.evicted) return;
      slabEntry.evicted = true;
      slab.liveCount = Math.max(0, slab.liveCount - 1);
      if (!(slabEntry.req && slabEntry.req.nonBlocking === true)) {
        slab.blockingLiveCount = Math.max(0, (slab.blockingLiveCount || 0) - 1);
        this._pendingBlockingCount = Math.max(0, this._pendingBlockingCount - 1);
      }
      if (slab.liveCount === 0) {
        const destroyFn = typeof safeDestroy === 'function' ? safeDestroy : defaultSafeDestroy;
        if (this._activeBlockingSlab === slab) this._activeBlockingSlab = null;
        else if (this._activeNonBlockingSlab === slab) this._activeNonBlockingSlab = null;
        else { const idx = this._sealedSlabs.indexOf(slab); if (idx >= 0) this._sealedSlabs.splice(idx, 1); }
        destroyFn(slab.buffer);
        slab.buffer = null; slab.encoder = null;
      }
    }

    startBatch(host, entries, submitted, stagingPool, safeDestroy = defaultSafeDestroy) {
      if (!Array.isArray(entries) || entries.length === 0) return;
      const destroyFn = typeof safeDestroy === 'function' ? safeDestroy : defaultSafeDestroy;
      const mapRead = typeof GPUMapMode !== 'undefined' ? GPUMapMode.READ : 0x0001;
      this.sealActiveSlab();
      // Pass 0: start blocking slabs & single-buffer readbacks first so their mapAsync IPCs lead.
      for (let i = 0, len = entries.length; i < len; i += 1) {
        const entry = entries[i];
        if (!entry) continue;
        const slab = entry.slab;
        if (slab) {
          if (slab.nonBlocking === true) continue;
          if (!slab._started) { slab._started = true; this._launchSlab(host, slab, submitted, mapRead, destroyFn); }
          continue;
        }
        if (entry.req && entry.req.nonBlocking === true) continue;
        entry.encoder = null;
        this._launchSingleEntry(host, entry, submitted, mapRead, stagingPool, destroyFn);
      }
      // Pass 1: start non-blocking slabs & single-buffer readbacks and detach all slab references.
      for (let i = 0, len = entries.length; i < len; i += 1) {
        const entry = entries[i];
        if (!entry) continue;
        const slab = entry.slab;
        if (slab) {
          entry.encoder = null;
          entry.slab = null; entry.slabEntry = null;
          if (!slab._started) { slab._started = true; this._launchSlab(host, slab, submitted, mapRead, destroyFn); }
          continue;
        }
        if (!(entry.req && entry.req.nonBlocking === true)) continue;
        entry.encoder = null;
        this._launchSingleEntry(host, entry, submitted, mapRead, stagingPool, destroyFn);
      }
      this._sealedSlabs.length = 0;
    }

    _mapAndDeliver(host, buffer, mapRead, mapSize, releasePool, releaseBucket, slabGen, onDeliver, destroyFn, blockingCount = 1) {
      const bCount = blockingCount > 0 ? blockingCount : 0;
      host._inFlightReadbackMaps = (host._inFlightReadbackMaps || 0) + 1;
      if (bCount > 0) {
        host._inFlightBlockingReadbackMaps = (host._inFlightBlockingReadbackMaps || 0) + bCount;
      } else {
        host._inFlightNonBlockingReadbackMaps = (host._inFlightNonBlockingReadbackMaps || 0) + 1;
      }
      let settled = false;
      const finish = (mapped) => {
        if (settled) return;
        settled = true;
        if (slabGen === 0 || slabGen === this._generation) {
          host._inFlightReadbackMaps = Math.max(0, (host._inFlightReadbackMaps || 0) - 1);
          if (bCount > 0) {
            host._inFlightBlockingReadbackMaps = Math.max(0, (host._inFlightBlockingReadbackMaps || 0) - bCount);
          } else {
            host._inFlightNonBlockingReadbackMaps = Math.max(0, (host._inFlightNonBlockingReadbackMaps || 0) - 1);
          }
        }
        onDeliver(mapped);
        wakeReadbackWaiters(host);
      };
      let mapPromise;
      try { mapPromise = mapSize > 0 ? buffer.mapAsync(mapRead, 0, mapSize) : buffer.mapAsync(mapRead); }
      catch (_) { destroyFn(buffer); finish(null); return; }
      Promise.resolve(mapPromise).then(
        () => {
          let mapped = null;
          try { mapped = new Uint8Array(mapSize > 0 ? buffer.getMappedRange(0, mapSize) : buffer.getMappedRange()); }
          catch (err) { if (host && typeof host._recordOpValidationError === 'function') host._recordOpValidationError('Readback', err); }
          finish(mapped);
          let unmapped = false;
          try { buffer.unmap(); unmapped = true; } catch (_) {}
          if (unmapped && releasePool && (slabGen === 0 || slabGen === this._generation)) releasePool.release(buffer, releaseBucket);
          else destroyFn(buffer);
        },
        () => { destroyFn(buffer); finish(null); }
      );
    }

    _launchSlab(host, slab, submitted, mapRead, destroyFn) {
      const { buffer, usedBytes, capacity, generation: slabGen, entries: slabEntries } = slab;
      if (slab.blockingLiveCount > 0) {
        this._pendingBlockingCount = Math.max(0, this._pendingBlockingCount - slab.blockingLiveCount);
        slab.blockingLiveCount = 0;
      }
      slab.buffer = null; slab.encoder = null;
      if (slab.liveCount <= 0) { if (buffer) destroyFn(buffer); return; }
      if (!submitted || !buffer || usedBytes <= 0 || typeof buffer.mapAsync !== 'function') {
        if (buffer) destroyFn(buffer);
        deliverSlabEntries(host, this._guestViews.resolve(host && host._guestMemory), slabEntries, null, this._doneAddrsScratch, this._doneCountsScratch);
        return;
      }
      let blockingCount = 0;
      for (let i = 0, len = slabEntries.length; i < len; i += 1) {
        const se = slabEntries[i];
        if (se && !se.evicted && !(se.req && se.req.nonBlocking === true)) blockingCount += 1;
      }
      this._slabMapCalls += 1;
      this._mapAndDeliver(host, buffer, mapRead, usedBytes, this._pool, capacity, slabGen, (mapped) => {
        deliverSlabEntries(host, this._guestViews.resolve(host && host._guestMemory), slabEntries, mapped, this._doneAddrsScratch, this._doneCountsScratch);
      }, destroyFn, blockingCount);
    }

    _launchSingleEntry(host, entry, submitted, mapRead, stagingPool, destroyFn) {
      const { staging, layout, req } = entry;
      const bucketSize = entry.stagingBucketSize || 0;
      entry.staging = null; entry.stagingBucketSize = 0; entry.layout = null;
      if (!submitted || !staging || typeof staging.mapAsync !== 'function') {
        deliverSingleEntry(host, this._guestViews.resolve(host && host._guestMemory), req, null, null);
        if (staging) destroyFn(staging);
        return;
      }
      const blockingCount = req && req.nonBlocking === true ? 0 : 1;
      this._singleBufferFallbacks += 1;
      this._mapAndDeliver(host, staging, mapRead, 0, stagingPool, bucketSize, 0, (mapped) => {
        deliverSingleEntry(host, this._guestViews.resolve(host && host._guestMemory), req, layout, mapped);
      }, destroyFn, blockingCount);
    }

    destroyAll(safeDestroy = defaultSafeDestroy) {
      const destroyFn = typeof safeDestroy === 'function' ? safeDestroy : defaultSafeDestroy;
      if (this._activeBlockingSlab) {
        destroyFn(this._activeBlockingSlab.buffer);
        this._activeBlockingSlab.buffer = null; this._activeBlockingSlab.encoder = null; this._activeBlockingSlab = null;
      }
      if (this._activeNonBlockingSlab) {
        destroyFn(this._activeNonBlockingSlab.buffer);
        this._activeNonBlockingSlab.buffer = null; this._activeNonBlockingSlab.encoder = null; this._activeNonBlockingSlab = null;
      }
      for (let i = 0; i < this._sealedSlabs.length; i += 1) {
        const s = this._sealedSlabs[i];
        if (s && s.buffer) { destroyFn(s.buffer); s.buffer = null; s.encoder = null; }
      }
      this._sealedSlabs.length = 0;
      this._pendingBlockingCount = 0;
      if (this._pool && typeof this._pool.destroyAll === 'function') this._pool.destroyAll(destroyFn);
      this._guestViews.clear(); this._device = null; this._generation += 1;
    }

    reset(safeDestroy = defaultSafeDestroy) { this.destroyAll(safeDestroy); }

    getStats() {
      return {
        slabsOpened: this._slabsOpened, batchedEntries: this._batchedEntries, batchedBytes: this._batchedBytes,
        slabMapCalls: this._slabMapCalls, singleBufferFallbacks: this._singleBufferFallbacks,
        oversizeFallbacks: this._oversizeFallbacks, generation: this._generation,
        poolStats: this._pool && typeof this._pool.getStats === 'function' ? this._pool.getStats() : null,
      };
    }
  }

  function createReadbackSlabBatcher(options) { return new ReadbackSlabBatcher(options); }

  const exportedApi = Object.freeze({
    ReadbackSlabBatcher, createReadbackSlabBatcher, GuestMemoryViewCache, alignUp, selectSlabSize,
    copyEntryToGuestMemory, reportReadbackSeqCached, deliverSlabEntries, deliverSingleEntry,
    hasInFlightBlockingReadbackMaps, hasPendingBlockingRecordedReadbacks, hasBlockingReadbacks,
    MIN_SLAB_BYTES, MID_SLAB_BYTES, MAX_SLAB_BYTES, DEFAULT_MAX_TOTAL_SLAB_BYTES,
    DEFAULT_MAX_SLABS_PER_TIER, BUFFER_OFFSET_ALIGNMENT, TEXTURE_OFFSET_ALIGNMENT,
  });

  if (root && typeof root === 'object') root.PlayGta6ReadbackSlabBatcher = exportedApi;
  if (typeof module !== 'undefined' && module.exports) module.exports = exportedApi;
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
