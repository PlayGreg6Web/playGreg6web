'use strict';

// Lazy bind-group records for the device-loss replay log (#2419), used by wgpu_device_recovery.js.
//
// In game the worker creates ~5k bind groups and destroys ~6k resources per present. Recording
// every CreateBindGroup in the replay log eagerly (string key, log entry, id index, forward and
// reverse dependency edges, then the same work undone on destroy) was ~11% of worker time. Here a
// CreateBindGroup is only staged in processor._replayBgPending (id -> log-shaped entry with a
// payload copy) and enters the real log when a reader needs it (device-loss replay, stats, trim)
// or when the stage is full (oldest quarter first). A group destroyed while staged costs one Map
// set and delete. Readers that take single groups (budget rebuilds) get the staged entry directly.
//
// Eager pruning is replaced by epochs: a destroy or re-create of a resource stamps the current
// stage sequence, and a staged group recorded at or before that stamp that depends on the
// resource is dead, i.e. exactly the groups the eager dependency index would have pruned.
// Off with worker option `replayLazyBindGroups: false` (or `?bgFastPath=0`), and for bind-group
// caps under 512 (the stage holds at most half the cap).
//
// UMD: classic workers (importScripts -> globalThis.PlayGta6ReplayBindGroupStage) and Node CommonJS.
(function initPlayGta6ReplayBindGroupStage(root) {
  // Dependency key encoding; must match wgpu_device_recovery.js (`depKind * 2^32 + resourceId`).
  const DEP_KEY_STRIDE = 0x100000000;
  const DEP_KIND_BUFFER = 1;
  const DEP_KIND_TEXTURE = 2;
  const DEP_KIND_SAMPLER = 3;
  const DEP_KIND_LAYOUT = 4;
  const DEP_KIND_PIPELINE = 5;
  const PENDING_MAX = 32768;
  const PENDING_MIN = 256;
  // Resource kind re-created -> dependency kinds of the bind groups it kills (eager prune parity).
  const RECREATE_DEP_KINDS = new Map([
    ['buffer', [DEP_KIND_BUFFER]],
    ['texture', [DEP_KIND_TEXTURE]],
    ['sampler', [DEP_KIND_SAMPLER]],
    ['bindGroupLayout', [DEP_KIND_LAYOUT, DEP_KIND_PIPELINE]],
    ['renderPipeline', [DEP_KIND_PIPELINE]],
    ['computePipeline', [DEP_KIND_PIPELINE]],
  ]);

  function makeDepKey(depKind, resourceId) {
    return depKind * DEP_KEY_STRIDE + (resourceId >>> 0);
  }

  // The replay log's CreateBindGroup(2) dependency parser and its scratch list, from init().
  let collectBindGroupDeps = null;
  let depScratch = null;
  let cachedSlabMod = null;

  function resolveSlabModule() {
    if (cachedSlabMod !== null) return cachedSlabMod;
    if (typeof globalThis !== 'undefined' && globalThis.PlayGta6ReplayBgSlab) {
      return (cachedSlabMod = globalThis.PlayGta6ReplayBgSlab);
    }
    if (root && root.PlayGta6ReplayBgSlab) {
      return (cachedSlabMod = root.PlayGta6ReplayBgSlab);
    }
    if (typeof importScripts === 'function') {
      try { importScripts('./replay_bg_slab.js'); } catch (_) {}
      const loaded = (typeof globalThis !== 'undefined' && globalThis.PlayGta6ReplayBgSlab) || (root && root.PlayGta6ReplayBgSlab) || null;
      if (loaded) return (cachedSlabMod = loaded);
    }
    if (typeof require === 'function') {
      try { const m = require('./replay_bg_slab.js'); if (m) return (cachedSlabMod = m); } catch (_) {}
    }
    return null;
  }

  /** `collectDeps(opcode, view, offset, bytes)` fills `scratch[0..n)` with dependency keys, returns n. */
  function init(processor, opts, collectDeps, scratch) {
    collectBindGroupDeps = collectDeps;
    depScratch = scratch;
    processor._replayBgPending = new Map();
    processor._replayBgPendingBytes = 0;
    processor._replayBgPendingSeq = 0;
    processor._replayForgetEpoch = new Map();
    processor._replayRecreateEpoch = new Map();
    processor._replayMaterializing = false;
    const slabMod = resolveSlabModule();
    processor._replayBgSlab =
      slabMod && typeof slabMod.ReplayBgSlab === 'function'
        ? new slabMod.ReplayBgSlab(opts ? opts.replayBgSlabBytes : undefined)
        : null;
    const v = opts ? opts.replayLazyBindGroups : undefined;
    processor._replayBgLazyOpt = v !== false && v !== 0 && v !== '0';
    applyCap(processor, null);
  }

  /** Re-derives the stage size from `_replayLogMaxBindGroups` (perf profile changes). */
  function applyCap(processor, recovery) {
    processor._replayBgPendingMax = Math.min(PENDING_MAX, Math.floor(processor._replayLogMaxBindGroups / 2));
    processor._replayBgLazy = processor._replayBgLazyOpt !== false && processor._replayBgPendingMax >= PENDING_MIN;
    if (recovery) materialize(processor, recovery, processor._replayBgLazy ? processor._replayBgPendingMax : 0);
  }

  function clear(processor) {
    if (!processor._replayBgPending) return;
    processor._replayBgPending.clear();
    processor._replayBgPendingBytes = 0;
    if (processor._replayBgSlab) processor._replayBgSlab.clear();
    processor._replayForgetEpoch.clear();
    processor._replayRecreateEpoch.clear();
  }

  function dropStaged(processor, id) {
    const staged = processor._replayBgPending.get(id);
    if (staged === undefined) return false;
    processor._replayBgPending.delete(id);
    processor._replayBgPendingBytes -=
      staged.payloadBytes !== undefined ? staged.payloadBytes : staged.payload.byteLength;
    if (staged.slabOwned && processor._replayBgSlab) {
      processor._replayBgSlab.free(staged);
    }
    return true;
  }

  /**
   * Stages a CreateBindGroup(2) record when the lazy path applies; false = record it eagerly.
   * Also drops a staged record that an eager bind-group record with the same id supersedes.
   */
  function stageCreate(processor, recovery, kind, id, opcode, phase, view, payloadOffset, payloadBytes) {
    const pending = processor._replayBgPending;
    if (
      !processor._replayBgLazy ||
      processor._replayMaterializing ||
      processor._replayAsyncActive ||
      payloadBytes > processor._replayLogMaxBytes ||
      processor._replayBindGroupKeys.has(id)
    ) {
      if (pending.size > 0) dropStaged(processor, id);
      return false;
    }
    if (pending.size > 0) dropStaged(processor, id);
    processor._replayBgPendingSeq += 1;
    processor._replayBgPendingBytes += payloadBytes;
    const entry = {
      kind,
      id,
      opcode,
      phase,
      payload: null,
      payloadBytes,
      slabOwned: false,
      slabOffset: 0,
      slabLen: 0,
      touched: false,
      seq: processor._replayBgPendingSeq,
    };
    const slab = processor._replayBgSlab;
    if (slab) {
      slab.alloc(entry, view, payloadOffset, payloadBytes, pending);
    } else {
      entry.payload = new Uint8Array(view.buffer, view.byteOffset + payloadOffset, payloadBytes).slice();
    }
    pending.set(id, entry);
    if (pending.size > processor._replayBgPendingMax) {
      materialize(processor, recovery, (processor._replayBgPendingMax * 3) >> 2);
    }
    return true;
  }

  /** DestroyResource: true when the id was only a staged bind group (nothing else to forget). */
  function onDestroy(processor, id) {
    if (processor._replayBgPending.size === 0) return false;
    processor._replayForgetEpoch.set(id, processor._replayBgPendingSeq);
    return dropStaged(processor, id) && !(processor._replayKeysById && processor._replayKeysById.has(id));
  }

  /** A logged resource was re-created under the same id: staged groups on the old one die. */
  function onRecreate(processor, kind, id) {
    if (processor._replayBgPending.size === 0) return;
    const depKinds = RECREATE_DEP_KINDS.get(kind);
    for (let i = 0; depKinds !== undefined && i < depKinds.length; i += 1) {
      processor._replayRecreateEpoch.set(makeDepKey(depKinds[i], id), processor._replayBgPendingSeq);
    }
  }

  function isAlive(processor, entry) {
    const forget = processor._replayForgetEpoch;
    const recreate = processor._replayRecreateEpoch;
    if (forget.size === 0 && recreate.size === 0) {
      return true;
    }
    let n;
    if (entry.slabOwned && processor._replayBgSlab) {
      n = collectBindGroupDeps(
        entry.opcode,
        processor._replayBgSlab.getDataView(),
        entry.slabOffset,
        entry.payloadBytes
      );
    } else {
      const payload = entry.payload;
      const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
      n = collectBindGroupDeps(entry.opcode, view, 0, payload.byteLength);
    }
    for (let i = 0; i < n; i += 1) {
      const depKey = depScratch[i];
      const r = recreate.size > 0 ? recreate.get(depKey) : undefined;
      if (r !== undefined && r >= entry.seq) return false;
      const f = forget.size > 0 ? forget.get(depKey % DEP_KEY_STRIDE) : undefined;
      if (f !== undefined && f >= entry.seq) return false;
    }
    return true;
  }

  /** Staged entry for `id`: the entry, null when staged but dead, undefined when not staged. */
  function getStaged(processor, id) {
    const pending = processor._replayBgPending;
    const staged = pending && pending.size > 0 ? pending.get(id) : undefined;
    if (staged === undefined) return undefined;
    if (!isAlive(processor, staged)) return null;
    if (staged.payload === null && staged.slabOwned && processor._replayBgSlab) {
      staged.payload = processor._replayBgSlab.sliceEntry(staged);
    }
    return staged;
  }

  function touch(processor, id) {
    const staged = processor._replayBgPending.size > 0 ? processor._replayBgPending.get(id) : undefined;
    if (staged === undefined) return false;
    staged.touched = true;
    return true;
  }

  /**
   * Moves staged records (oldest first) into the replay log through `recovery.recordReplayPacket`
   * until at most `keep` remain; dead ones count as pruned. Returns the number moved.
   */
  function materialize(processor, recovery, keep) {
    const pending = processor._replayBgPending;
    if (!pending || pending.size <= keep) {
      return 0;
    }
    const budget = processor._bindGroupBudget || null;
    const slab = processor._replayBgSlab || null;
    let moved = 0;
    processor._replayMaterializing = true;
    try {
      for (const entry of pending.values()) {
        if (pending.size <= keep) break;
        pending.delete(entry.id);
        processor._replayBgPendingBytes -=
          entry.payloadBytes !== undefined ? entry.payloadBytes : entry.payload.byteLength;
        const alive = isAlive(processor, entry);
        if (!alive) {
          if (entry.slabOwned && slab) slab.free(entry);
          processor._replayBindGroupPrunedCount = (processor._replayBindGroupPrunedCount || 0) + 1;
          if (budget && typeof budget.forgetEvicted === 'function') budget.forgetEvicted(entry.id);
          continue;
        }
        if (entry.slabOwned && slab) {
          recovery.recordReplayPacket(
            processor,
            entry.opcode,
            slab.getDataView(),
            entry.slabOffset,
            entry.payloadBytes
          );
          slab.free(entry);
        } else {
          const p = entry.payload;
          recovery.recordReplayPacket(
            processor,
            entry.opcode,
            new DataView(p.buffer, p.byteOffset, p.byteLength),
            0,
            p.byteLength
          );
        }
        if (entry.touched) {
          const storedKey = processor._replayBindGroupKeys ? processor._replayBindGroupKeys.get(entry.id) : undefined;
          const stored = storedKey !== undefined ? processor._replayLog.get(storedKey) : processor._replayLog.get(`${entry.kind}:${entry.id}`);
          if (stored) stored.touched = true;
        }
        moved += 1;
      }
    } finally {
      processor._replayMaterializing = false;
    }
    if (pending.size === 0) {
      processor._replayForgetEpoch.clear();
      processor._replayRecreateEpoch.clear();
    } else {
      // Stamps older than every remaining staged record can no longer kill anything.
      const oldestSeq = pending.values().next().value.seq;
      for (const [k, e] of processor._replayForgetEpoch) {
        if (e < oldestSeq) processor._replayForgetEpoch.delete(k);
      }
      for (const [k, e] of processor._replayRecreateEpoch) {
        if (e < oldestSeq) processor._replayRecreateEpoch.delete(k);
      }
    }
    return moved;
  }

  const api = {
    init,
    applyCap,
    clear,
    stageCreate,
    onDestroy,
    onRecreate,
    isAlive,
    getStaged,
    touch,
    materialize,
    PENDING_MAX,
    PENDING_MIN,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.PlayGta6ReplayBindGroupStage = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
