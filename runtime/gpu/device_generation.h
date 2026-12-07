#pragma once

// WebGPU device generation: the GPU worker bumps a recovery generation after each successful device-loss
// recovery (GpuRing header word 8, web/workers/wgpu_recovery_gen.js), which recreates the device's objects
// from its replay log and every buffer zeroed. Runtime caches that hold GPU objects or assumptions about
// what the worker has (eager_pso's speculative pipelines, ...) register a listener here and are told once
// per bump. Device::submit_parts polls it, so a bump is seen at the next submit after the recovery.
//
// The raw value comes from os::wgpu_device_generation() (0 without a ring and on native builds). It is
// monotonic: a value at or below the highest one seen is not a bump.

#include <cstdint>

namespace playgta6::gpu::device_generation {

using Listener = void (*)(uint32_t generation);

// Adds `fn` (once: adding it again does nothing). Listeners run on the submitting thread, outside any lock.
void add_listener(Listener fn);
// The highest generation seen (0 before any bump).
uint32_t current() noexcept;
// Feeds a raw read: when it is above current(), records it and calls every listener once. True on a bump.
bool note(uint32_t raw);
// note(os::wgpu_device_generation()).
bool poll();
// Tests: forgets the generation and the listeners.
void reset_for_tests();

}  // namespace playgta6::gpu::device_generation
