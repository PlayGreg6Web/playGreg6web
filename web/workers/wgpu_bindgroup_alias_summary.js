'use strict';

// Precomputed immutable bind-group alias & resource summary (#2419).
// Computed once at CreateBindGroup2 (and stale bind-group rebuild) time so
// canEmitRenderBindGroupImmediately, recordSingleBindGroupReadUsages,
// detectPotentialPassAliasMask, hasRenderAttachmentTextureConflict, and
// PassAliasResolver.resolvePassAliases skip O(N) / O(N^2) entry scans in O(1)
// for buffer-only and read-only bind groups.
//
// Zero external dependencies; dual classic Web Worker
// (importScripts -> globalThis.PlayGta6WgpuBindGroupAliasSummary) and Node CommonJS.
(function initPlayGta6WgpuBindGroupAliasSummary(root) {
  const EMPTY_INDICES = Object.freeze([]);
  const FLAG_HAS_WRITABLE_BUF = 1;
  const FLAG_HAS_WRITABLE_TEX = 2;
  const FLAG_HAS_TEX_ENTRIES = 4;
  const FLAG_ALL_SUMMARIZED = 8;

  function isEntryDummy(e) {
    return !e || e.entryUsedDummy === true || e.isDummy === true;
  }

  function isEntryAliasDetached(e) {
    return !e || e.entryUsedDummy === true || e.isDummy === true || e.isTwinView === true;
  }

  function hasBufferObject(e) {
    if (e.buffer && typeof e.buffer === 'object') return true;
    if (e.bufferObj && typeof e.bufferObj === 'object') return true;
    const br = e.boundResource;
    if (br && typeof br === 'object' && br.buffer && typeof br.buffer === 'object') return true;
    const res = e.resource;
    if (res && typeof res === 'object' && res.buffer && typeof res.buffer === 'object') return true;
    return false;
  }

  function hasTextureObject(e) {
    if (e.texture && typeof e.texture === 'object') return true;
    if (e.textureObj && typeof e.textureObj === 'object') return true;
    const br = e.boundResource;
    if (br && typeof br === 'object') {
      if (br.texture && typeof br.texture === 'object') return true;
      if (br._wgpuOwnerTexture && typeof br._wgpuOwnerTexture === 'object') return true;
    }
    const res = e.resource;
    if (res && typeof res === 'object') {
      if (res.texture && typeof res.texture === 'object') return true;
      if (res._wgpuOwnerTexture && typeof res._wgpuOwnerTexture === 'object') return true;
    }
    return false;
  }

  function isEntryWritableBuf(e) {
    if (isEntryDummy(e)) return false;
    if (typeof e.isWritableBuffer === 'boolean') return e.isWritableBuffer;
    const t = e.type || e.kind || e.bufferType;
    return t === 'storage' || e.access === 'read-write';
  }

  function isEntryReadBuf(e, hasBufObj) {
    if (isEntryDummy(e) || isEntryWritableBuf(e)) return false;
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

  function isEntryTextureLike(e) {
    if (isEntryAliasDetached(e)) return false;
    if (e.isSampledTexture === true || e.isWritableTexture === true) return true;
    if (e.isSampledTexture === false && e.isWritableTexture === false) return false;
    if (hasTextureObject(e)) return true;
    if ((Number.isInteger(e.textureId) && e.textureId > 0) || (Number.isInteger(e.planeTextureId) && e.planeTextureId > 0)) {
      return true;
    }
    const t = e.type;
    const k = e.kind;
    return (
      t === 'texture' || t === 'sampled-texture' || t === 'storage-texture' ||
      t === 'read-only-storage-texture' || t === 'write-only' || t === 'read-write' ||
      k === 'texture' || k === 'storage-texture' || typeof e.storageTextureAccess === 'string'
    );
  }

  function getDescriptorEntryList(desc) {
    if (!desc || typeof desc !== 'object') return null;
    if (Array.isArray(desc.entries)) return desc.entries;
    if (Array.isArray(desc.resources)) return desc.resources;
    return null;
  }

  function buildBindGroupAliasSummary(desc) {
    const list = getDescriptorEntryList(desc);
    if (!list) return null;
    let texIndices = null;
    let writableTexIndices = null;
    let bufIndices = null;
    let readBufIndices = null;
    let writableBufIndices = null;
    for (let i = 0, len = list.length; i < len; i += 1) {
      const e = list[i];
      if (isEntryDummy(e)) continue;
      const wBuf = isEntryWritableBuf(e);
      if (wBuf) {
        if (!writableBufIndices) writableBufIndices = [];
        writableBufIndices.push(i);
        if (!bufIndices) bufIndices = [];
        bufIndices.push(i);
        continue;
      }
      const hasBuf = hasBufferObject(e);
      const rBuf = isEntryReadBuf(e, hasBuf);
      if (rBuf || hasBuf || (Number.isInteger(e.bufferId) && e.bufferId > 0)) {
        if (!bufIndices) bufIndices = [];
        bufIndices.push(i);
        if (rBuf) {
          if (!readBufIndices) readBufIndices = [];
          readBufIndices.push(i);
        }
        continue;
      }
      if (isEntryAliasDetached(e)) continue;
      const wTex = isEntryWritableTex(e);
      if (wTex || isEntryTextureLike(e)) {
        if (!texIndices) texIndices = [];
        texIndices.push(i);
        if (wTex) {
          if (!writableTexIndices) writableTexIndices = [];
          writableTexIndices.push(i);
        }
      }
    }
    const texEntryIndices = texIndices ? Object.freeze(texIndices) : EMPTY_INDICES;
    const writableTexEntryIndices = writableTexIndices ? Object.freeze(writableTexIndices) : EMPTY_INDICES;
    const bufEntryIndices = bufIndices ? Object.freeze(bufIndices) : EMPTY_INDICES;
    const readBufEntryIndices = readBufIndices ? Object.freeze(readBufIndices) : EMPTY_INDICES;
    const writableBufEntryIndices = writableBufIndices ? Object.freeze(writableBufIndices) : EMPTY_INDICES;
    const hasWritableBuffer = writableBufEntryIndices.length > 0;
    const hasWritableTexture = writableTexEntryIndices.length > 0;
    return Object.freeze({
      texEntryIndices,
      writableTexEntryIndices,
      bufEntryIndices,
      readBufEntryIndices,
      writableBufEntryIndices,
      hasWritableBuffer,
      hasWritableTexture,
      hasWritableResource: hasWritableBuffer || hasWritableTexture,
      entriesRef: list,
      entriesLen: list.length,
    });
  }

  function attachBindGroupAliasSummary(desc) {
    const summary = buildBindGroupAliasSummary(desc);
    if (!summary || !desc || typeof desc !== 'object') return summary;
    try {
      desc._aliasSummary = summary;
      desc.texEntryIndices = summary.texEntryIndices;
      desc.hasWritableResource = summary.hasWritableResource;
      desc.hasWritableBuffer = summary.hasWritableBuffer;
      desc.hasWritableTexture = summary.hasWritableTexture;
    } catch (_) {
      // Frozen mock descriptor: callers can still use the returned summary.
    }
    return summary;
  }

  function getBindGroupAliasSummary(desc) {
    const list = getDescriptorEntryList(desc);
    if (!list) return null;
    const cached = desc._aliasSummary;
    if (cached && cached.entriesRef === list && cached.entriesLen === list.length) {
      return cached;
    }
    const summary = buildBindGroupAliasSummary(desc);
    if (summary) {
      try {
        desc._aliasSummary = summary;
      } catch (_) {
        // Frozen descriptor.
      }
    }
    return summary;
  }

  function wrapCreateBindGroup(createBindGroupFn) {
    if (typeof createBindGroupFn !== 'function') return createBindGroupFn;
    return function createBindGroupWithAliasSummary(handler, view, offset, payloadBytes) {
      const ok = createBindGroupFn.call(this, handler, view, offset, payloadBytes);
      if (ok && handler && handler.bindGroupDescriptors && view && typeof view.getUint32 === 'function') {
        const id = view.getUint32(offset, true);
        const desc = handler.bindGroupDescriptors.get(id) || null;
        if (desc) attachBindGroupAliasSummary(desc);
      }
      return ok;
    };
  }

  function summarizeActiveGroupDescs(groupDescriptors) {
    if (!Array.isArray(groupDescriptors)) return 0;
    let flags = FLAG_ALL_SUMMARIZED;
    for (let g = 0, len = groupDescriptors.length; g < len; g += 1) {
      const gd = groupDescriptors[g];
      if (!gd) continue;
      const summary = getBindGroupAliasSummary(gd);
      if (!summary) {
        flags &= ~FLAG_ALL_SUMMARIZED;
        continue;
      }
      if (summary.hasWritableBuffer) flags |= FLAG_HAS_WRITABLE_BUF;
      if (summary.hasWritableTexture) flags |= FLAG_HAS_WRITABLE_TEX;
      if (summary.texEntryIndices.length > 0) flags |= FLAG_HAS_TEX_ENTRIES;
    }
    return flags;
  }

  const api = Object.freeze({
    EMPTY_INDICES,
    FLAG_HAS_WRITABLE_BUF,
    FLAG_HAS_WRITABLE_TEX,
    FLAG_HAS_TEX_ENTRIES,
    FLAG_ALL_SUMMARIZED,
    buildBindGroupAliasSummary,
    attachBindGroupAliasSummary,
    getBindGroupAliasSummary,
    wrapCreateBindGroup,
    summarizeActiveGroupDescs,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuBindGroupAliasSummary = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
