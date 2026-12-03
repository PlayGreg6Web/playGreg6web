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
#include <type_traits>

#if defined(__EMSCRIPTEN_PTHREADS__)
#include <cmath>
#include <emscripten/threading.h>
#endif

namespace playgta6::os {

static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "futex word must be a plain uint32_t");

#if defined(__EMSCRIPTEN_PTHREADS__)
namespace futex_detail {

// Atomics.wait only takes 32-bit words. A wait on a 64-bit word parks on a per-address-hash epoch
// instead: the waker bumps the epoch after changing the word, the waiter reads the epoch before it
// re-checks the word, so a change it missed always moves the epoch it sleeps on. Words sharing a slot
// only cost spurious wakes, so a 64-bit wake always wakes every waiter of the slot.
struct alignas(64) Epoch {
    std::atomic<uint32_t> value{0};
};
inline Epoch g_epochs[256];

inline std::atomic<uint32_t>& epoch_for(const void* word) noexcept {
    const auto a = reinterpret_cast<uintptr_t>(word) >> 3;
    return g_epochs[(a ^ (a >> 8) ^ (a >> 16)) & 255u].value;
}

}  // namespace futex_detail
#endif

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

// The same for any 32- or 64-bit integral word, as drop-in replacements for wait(old) /
// notify_all() / notify_one(): pass a std::atomic<T>, or the plain T a std::atomic_ref<T> refers to.
// Returns with relaxed ordering: callers re-load the word with the ordering they need.
namespace futex_detail {

template <class T>
inline T& plain(std::atomic<T>& word) noexcept {
    static_assert(sizeof(std::atomic<T>) == sizeof(T), "lock-free atomic layout");
    return *reinterpret_cast<T*>(&word);
}
template <class T>
inline T& plain(T& word) noexcept {
    return word;
}

template <class T>
inline constexpr bool kIsAtomic = false;
template <class T>
inline constexpr bool kIsAtomic<std::atomic<T>> = true;

}  // namespace futex_detail

template <class Word, class T>
inline void futex_wait_value(Word& word, T old) noexcept {
    auto& w = futex_detail::plain(word);
    using U = std::remove_reference_t<decltype(w)>;
    static_assert(std::is_integral_v<U> && (sizeof(U) == 4 || sizeof(U) == 8), "futex words are 32 or 64 bits");
#if defined(__EMSCRIPTEN_PTHREADS__)
    if constexpr (sizeof(U) == 4) {
        emscripten_futex_wait(&w, static_cast<uint32_t>(old), INFINITY);
    } else {
        std::atomic<uint32_t>& epoch = futex_detail::epoch_for(&w);
        const uint32_t seen = epoch.load(std::memory_order_acquire);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (std::atomic_ref<U>(w).load(std::memory_order_relaxed) != static_cast<U>(old)) {
            return;
        }
        emscripten_futex_wait(&epoch, seen, INFINITY);
    }
#else
    if constexpr (futex_detail::kIsAtomic<Word>) {
        word.wait(static_cast<U>(old), std::memory_order_relaxed);
    } else {
        std::atomic_ref<U>(w).wait(static_cast<U>(old), std::memory_order_relaxed);
    }
#endif
}

template <class Word>
inline void futex_wake_all_value(Word& word) noexcept {
    auto& w = futex_detail::plain(word);
    using U = std::remove_reference_t<decltype(w)>;
#if defined(__EMSCRIPTEN_PTHREADS__)
    if constexpr (sizeof(U) == 4) {
        emscripten_futex_wake(&w, INT_MAX);
    } else {
        std::atomic<uint32_t>& epoch = futex_detail::epoch_for(&w);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        epoch.fetch_add(1u, std::memory_order_release);
        emscripten_futex_wake(&epoch, INT_MAX);
    }
#else
    if constexpr (futex_detail::kIsAtomic<Word>) {
        word.notify_all();
    } else {
        std::atomic_ref<U>(w).notify_all();
    }
#endif
}

template <class Word>
inline void futex_wake_one_value(Word& word) noexcept {
    auto& w = futex_detail::plain(word);
    using U = std::remove_reference_t<decltype(w)>;
#if defined(__EMSCRIPTEN_PTHREADS__)
    if constexpr (sizeof(U) == 4) {
        emscripten_futex_wake(&w, 1);
    } else {
        futex_wake_all_value(w);  // the epoch slot may be shared: one wake could pick another word's waiter
    }
#else
    if constexpr (futex_detail::kIsAtomic<Word>) {
        word.notify_one();
    } else {
        std::atomic_ref<U>(w).notify_one();
    }
#endif
}

}  // namespace playgta6::os
