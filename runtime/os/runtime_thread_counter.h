#pragma once

// Exact lock-free counter of live Wasm64-equivalent runtime helper threads (#2419, #663).
//
// On native Windows, Dawn's statically-linked WorkerTaskPool (typically `os.cpu_count()` threads)
// lives inside the same executable via ucrtbase.dll's std::thread trampoline, whereas in Chrome
// Dawn runs in the separate GPU process and does NOT consume Wasm64's 64-worker `em-pthread` pool.
// Every Wasm64-equivalent helper thread spawned by `runtime/os` or `runtime/gpu` holds a
// `ScopedRuntimeWasmThread` guard for its lifetime so the live browser-parity monitor can compute
// the exact Chrome `em-pthread` count (`1 main guest + live guest spawned + live runtime helpers
// + kUntrackedRuntimeWasmThreadAllowance`) without false-triggering on Dawn's GPU-process workers.

#include <atomic>
#include <cstdint>

namespace playgta6::os {

// Allowance for uninstrumented Wasm64-equivalent runtime helper threads. Zero now that every
// Wasm64-equivalent runtime helper thread (`XTaskQueue` shared/dedicated pools, delay timer,
// DirectStorage workers, XMA worker, MMDevice pacer, lag fence publisher, readback poller,
// frame events, `ComparePool`, and `GameInputSampler`) is directly instrumented with
// `ScopedRuntimeWasmThread`.
inline constexpr uint32_t kUntrackedRuntimeWasmThreadAllowance = 0u;

inline std::atomic<uint32_t>& runtime_wasm_thread_counter() noexcept {
    static std::atomic<uint32_t> counter{0u};
    return counter;
}

inline std::atomic<uint32_t>& runtime_wasm_thread_peak_counter() noexcept {
    static std::atomic<uint32_t> peak{0u};
    return peak;
}

inline uint32_t live_runtime_wasm_thread_count() noexcept {
    return runtime_wasm_thread_counter().load(std::memory_order_acquire);
}

inline uint32_t peak_runtime_wasm_thread_count() noexcept {
    return runtime_wasm_thread_peak_counter().load(std::memory_order_acquire);
}

inline void reset_runtime_wasm_thread_peak() noexcept {
    const uint32_t live = live_runtime_wasm_thread_count();
    runtime_wasm_thread_peak_counter().store(live, std::memory_order_release);
}

// Exact Chrome Wasm64 `em-pthread` Web Worker count during guest boot:
//   1 (main guest thread) + live_guest_spawned + live_runtime_wasm_thread_count()
//   + kUntrackedRuntimeWasmThreadAllowance.
inline uint32_t exact_wasm_equivalent_threads(uint32_t live_guest_spawned) noexcept {
    return 1u + live_guest_spawned + live_runtime_wasm_thread_count() +
           kUntrackedRuntimeWasmThreadAllowance;
}

// RAII scope guard placed at the top of every Wasm64-equivalent runtime helper thread body.
// Lock-free: increments the live counter and updates the high-water peak via CAS on construction,
// and decrements the live counter on destruction.
class ScopedRuntimeWasmThread {
public:
    ScopedRuntimeWasmThread() noexcept {
        const uint32_t current =
            runtime_wasm_thread_counter().fetch_add(1u, std::memory_order_acq_rel) + 1u;
        auto& peak = runtime_wasm_thread_peak_counter();
        uint32_t prev = peak.load(std::memory_order_acquire);
        while (current > prev &&
               !peak.compare_exchange_weak(prev, current, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
        }
    }

    ~ScopedRuntimeWasmThread() noexcept {
        runtime_wasm_thread_counter().fetch_sub(1u, std::memory_order_acq_rel);
    }

    ScopedRuntimeWasmThread(const ScopedRuntimeWasmThread&) = delete;
    ScopedRuntimeWasmThread& operator=(const ScopedRuntimeWasmThread&) = delete;
    ScopedRuntimeWasmThread(ScopedRuntimeWasmThread&&) = delete;
    ScopedRuntimeWasmThread& operator=(ScopedRuntimeWasmThread&&) = delete;
};

}  // namespace playgta6::os
