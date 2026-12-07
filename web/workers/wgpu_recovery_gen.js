'use strict';

// Worker -> runtime WebGPU device-loss recovery generation counter (PR #3141).
// Tracks a monotonic uint32 `deviceRecoveryGeneration` incremented on every
// successful WebGPU device-loss recovery, publishes it atomically into the
// attached GpuRingBuffer SAB header slot (word 8 / byte offset 32, mapping to
// `GpuRingHeader::padding[0]` in `runtime/gpu/gpu_ring.h`) and/or an optional
// external atomic slot, and notifies registered JS recovery listeners.
//
// Zero external dependencies; UMD export for classic Web Workers
// (`importScripts` + `globalThis.PlayGta6WgpuRecoveryGen`) and Node CommonJS.
// Zero top-level lexical bindings (idempotent double-load).
(function initPlayGta6WgpuRecoveryGen(root) {
  if (root && typeof root === 'object' && root.PlayGta6WgpuRecoveryGen) {
    if (typeof module !== 'undefined' && module.exports) {
      module.exports = root.PlayGta6WgpuRecoveryGen;
    }
    return;
  }

  // Matches `GpuRingBuffer.HEADER_INDEX.DEVICE_RECOVERY_GEN` (word index 8,
  // byte offset 32 = `GpuRingHeader::padding[0]` in `runtime/gpu/gpu_ring.h`).
  // C++ runtime (#3141) lock-free read hook (without modifying the v1 64-byte header):
  //   reinterpret_cast<const std::atomic<uint32_t>*>(&header->padding[0])
  //       ->load(std::memory_order_acquire)
  const GPU_RING_DEVICE_RECOVERY_GEN_INDEX = 8;
  const GPU_RING_DEVICE_RECOVERY_GEN_BYTE_OFFSET = 32;

  function normalizeAtomicSlot(slot, index) {
    if (!slot) return null;
    if (slot instanceof Uint32Array || slot instanceof Int32Array) {
      const idx = Number.isInteger(index) && index >= 0 && index < slot.length ? index : 0;
      if (idx >= slot.length) return null;
      return { view: slot, index: idx };
    }
    if (
      typeof slot === 'object' &&
      (slot.view instanceof Uint32Array || slot.view instanceof Int32Array)
    ) {
      const idx = Number.isInteger(slot.index) && slot.index >= 0 ? slot.index : 0;
      if (idx >= slot.view.length) return null;
      return { view: slot.view, index: idx };
    }
    return null;
  }

  function storeAtomicU32(view, index, value) {
    if (!view || index < 0 || index >= view.length) return false;
    const u32 = value >>> 0;
    const storedVal = view instanceof Int32Array ? u32 | 0 : u32;
    if (typeof Atomics !== 'undefined' && typeof Atomics.store === 'function') {
      try {
        Atomics.store(view, index, storedVal);
        return true;
      } catch (_) {
        // Non-shared ArrayBuffer view fallback for unit-test mocks.
      }
    }
    view[index] = storedVal;
    return true;
  }

  function publishToRing(ring, generation) {
    if (!ring || typeof ring !== 'object') return false;
    const gen = generation >>> 0;
    if (typeof ring.setDeviceRecoveryGeneration === 'function') {
      try {
        ring.setDeviceRecoveryGeneration(gen);
        return true;
      } catch (_) {
        return false;
      }
    }
    const hdr = ring._headerU32 || ring.headerU32 || null;
    if (hdr && hdr.length > GPU_RING_DEVICE_RECOVERY_GEN_INDEX) {
      return storeAtomicU32(hdr, GPU_RING_DEVICE_RECOVERY_GEN_INDEX, gen);
    }
    return false;
  }

  function publishDeviceRecoveryGeneration(processor, generation) {
    if (!processor || typeof processor !== 'object') return false;
    const gen = generation >>> 0;
    let published = false;
    if (processor.ring) {
      published = publishToRing(processor.ring, gen) || published;
    }
    const slot = processor._deviceRecoveryGenSlot;
    if (slot && slot.view) {
      published = storeAtomicU32(slot.view, slot.index, gen) || published;
    }
    return published;
  }

  function initDeviceRecoveryGenState(processor, options) {
    if (!processor || typeof processor !== 'object') return;
    const opts = options && typeof options === 'object' ? options : null;
    if (typeof processor._deviceRecoveryGeneration !== 'number') {
      processor._deviceRecoveryGeneration = 0;
    }
    if (!(processor._deviceRecoveryListeners instanceof Set)) {
      processor._deviceRecoveryListeners = new Set();
    }
    if (opts) {
      const listener =
        typeof opts.onDeviceRecovered === 'function'
          ? opts.onDeviceRecovered
          : typeof opts.deviceRecoveryListener === 'function'
            ? opts.deviceRecoveryListener
            : null;
      if (listener) {
        processor._deviceRecoveryListeners.add(listener);
      }
      if (opts.deviceRecoveryGenSlot !== undefined && opts.deviceRecoveryGenSlot !== null) {
        processor._deviceRecoveryGenSlot = normalizeAtomicSlot(
          opts.deviceRecoveryGenSlot,
          opts.deviceRecoveryGenIndex
        );
      } else if (processor._deviceRecoveryGenSlot === undefined) {
        processor._deviceRecoveryGenSlot = null;
      }
    } else if (processor._deviceRecoveryGenSlot === undefined) {
      processor._deviceRecoveryGenSlot = null;
    }
  }

  function addDeviceRecoveryListener(processor, callback) {
    if (typeof callback !== 'function') {
      throw new TypeError('addDeviceRecoveryListener requires a callback function');
    }
    if (!processor || typeof processor !== 'object') {
      return () => {};
    }
    if (!(processor._deviceRecoveryListeners instanceof Set)) {
      processor._deviceRecoveryListeners = new Set();
    }
    processor._deviceRecoveryListeners.add(callback);
    return () => {
      if (processor._deviceRecoveryListeners instanceof Set) {
        processor._deviceRecoveryListeners.delete(callback);
      }
    };
  }

  function setDeviceRecoveryGenSlot(processor, slot, index = 0) {
    if (!processor || typeof processor !== 'object') return null;
    const normalized = normalizeAtomicSlot(slot, index);
    processor._deviceRecoveryGenSlot = normalized;
    if (normalized) {
      storeAtomicU32(normalized.view, normalized.index, (processor._deviceRecoveryGeneration || 0) >>> 0);
    }
    return normalized;
  }

  function syncDeviceRecoveryGenerationOnRingAttach(processor, ring) {
    if (!processor || !ring) return false;
    const gen = (processor._deviceRecoveryGeneration || 0) >>> 0;
    if (gen === 0) return false;
    return publishToRing(ring, gen);
  }

  function recordSuccessfulDeviceRecovery(processor) {
    if (!processor || typeof processor !== 'object') return 0;
    const nextGen = ((processor._deviceRecoveryGeneration || 0) + 1) >>> 0;
    processor._deviceRecoveryGeneration = nextGen;
    publishDeviceRecoveryGeneration(processor, nextGen);
    const listeners = processor._deviceRecoveryListeners;
    if (listeners && listeners.size > 0) {
      const event = {
        deviceRecoveryGeneration: nextGen,
        deviceGeneration: (processor._deviceGeneration || 0) >>> 0,
        deviceRecoveredCount: (processor._deviceRecoveredCount || 0) >>> 0,
        deviceRecoveryCount: (processor._deviceRecoveredCount || 0) >>> 0,
      };
      for (const cb of Array.from(listeners)) {
        try {
          cb(event);
        } catch (_) {
          // Listener failures must never disrupt device-loss recovery.
        }
      }
    }
    return nextGen;
  }

  function getDeviceRecoveryGeneration(processor) {
    return processor && typeof processor._deviceRecoveryGeneration === 'number'
      ? processor._deviceRecoveryGeneration >>> 0
      : 0;
  }

  function installDeviceRecoveryGenApi(TargetProto) {
    if (!TargetProto || typeof TargetProto !== 'object') return;
    if (!Object.prototype.hasOwnProperty.call(TargetProto, 'deviceGeneration')) {
      Object.defineProperty(TargetProto, 'deviceGeneration', {
        configurable: true,
        enumerable: false,
        get() {
          return typeof this._deviceGeneration === 'number' ? this._deviceGeneration >>> 0 : 0;
        },
      });
    }
    if (!Object.prototype.hasOwnProperty.call(TargetProto, 'deviceRecoveryGeneration')) {
      Object.defineProperty(TargetProto, 'deviceRecoveryGeneration', {
        configurable: true,
        enumerable: false,
        get() {
          return getDeviceRecoveryGeneration(this);
        },
      });
    }
    if (!Object.prototype.hasOwnProperty.call(TargetProto, 'deviceRecoveryCount')) {
      Object.defineProperty(TargetProto, 'deviceRecoveryCount', {
        configurable: true,
        enumerable: false,
        get() {
          return typeof this._deviceRecoveredCount === 'number' ? this._deviceRecoveredCount >>> 0 : 0;
        },
      });
    }
    if (typeof TargetProto.addDeviceRecoveryListener !== 'function') {
      TargetProto.addDeviceRecoveryListener = function addDeviceRecoveryListenerMethod(callback) {
        return addDeviceRecoveryListener(this, callback);
      };
    }
    if (typeof TargetProto.setDeviceRecoveryGenSlot !== 'function') {
      TargetProto.setDeviceRecoveryGenSlot = function setDeviceRecoveryGenSlotMethod(slot, index = 0) {
        return setDeviceRecoveryGenSlot(this, slot, index);
      };
    }
  }

  const api = Object.freeze({
    GPU_RING_DEVICE_RECOVERY_GEN_INDEX,
    GPU_RING_DEVICE_RECOVERY_GEN_BYTE_OFFSET,
    initDeviceRecoveryGenState,
    addDeviceRecoveryListener,
    setDeviceRecoveryGenSlot,
    publishDeviceRecoveryGeneration,
    syncDeviceRecoveryGenerationOnRingAttach,
    recordSuccessfulDeviceRecovery,
    getDeviceRecoveryGeneration,
    installDeviceRecoveryGenApi,
  });

  if (root && typeof root === 'object') {
    root.PlayGta6WgpuRecoveryGen = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
