#pragma once

// Blocking wait / wake on a 32-bit atomic word that a notify actually wakes, on every target.
//
// std::atomic<T>::wait has no platform wait in Emscripten's libc++ (atomic.cpp's "other operating
// systems" branch): it polls the word with __libcpp_timed_backoff_policy, which yields, then sleeps
// half the time already waited, then 8 ms per poll, and notify_one / notify_all wake nobody. A
// waiter whose lock is released a moment later still sleeps out its backoff. In the browser that
// turned the guest arena's RW lock into a convoy once the world streamed in: ~17 s of 23 s of thread
// time asleep in VirtualMemoryArena readers and writers (run t3pc, #2419). On the pthreads build
// these go to emscripten_futex_wait / emscripten_futex_wake (Atomics.wait / Atomics.notify);
// elsewhere libc++ / MSVC already use a real futex / WaitOnAddress.

#include <atomic>
#include <climits>
#include <cstdint>

#if defined(__EMSCRIPTEN_PTHREADS__)
#include <cmath>
#include <emscripten/threading.h>
#endif

namespace playgta6::os {

static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "futex word must be a plain uint32_t");

// Blocks while `word` still holds `old` (returns at once if it does not). Spurious returns are
// possible, so callers re-check their condition in a loop, as with std::atomic::wait.
inline void futex_wait(const std::atomic<uint32_t>& word, uint32_t old) noexcept {
#if defined(__EMSCRIPTEN_PTHREADS__)
    emscripten_futex_wait(const_cast<std::atomic<uint32_t>*>(&word), old, INFINITY);
#else
    word.wait(old, std::memory_order_relaxed);
#endif
}

inline void futex_wake_all(const std::atomic<uint32_t>& word) noexcept {
#if defined(__EMSCRIPTEN_PTHREADS__)
    emscripten_futex_wake(const_cast<std::atomic<uint32_t>*>(&word), INT_MAX);
#else
    const_cast<std::atomic<uint32_t>&>(word).notify_all();
#endif
}

}  // namespace playgta6::os
