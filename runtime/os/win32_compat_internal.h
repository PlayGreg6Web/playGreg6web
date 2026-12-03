#pragma once

// Private helpers shared by the win32_compat_*.cpp files (task O15). Not part of the runtime API.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>

#include "os/futex_wait.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#include "os/win32_compat.h"
#include "os/win32_kernel.h"

namespace playgta6::os::win32::compat_detail {

// Starvation-free, futex-backed atomic reader-writer lock (zero std::mutex overhead on
// uncontended reads, avoiding Emscripten libc++ std::shared_mutex reader serialization across
// 52+ pthreads, and parking contended waiters with C++20 atomic::wait instead of burning CPU in
// sched_yield loops).
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
class AtomicRwLock {
public:
    void lock_shared() noexcept {
        uint32_t s = state_.load(std::memory_order_relaxed);
        if ((s & kWriterMask) == 0u && (s & kReaderMask) < kReaderMask) [[likely]] {
            if (state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                             std::memory_order_relaxed)) [[likely]] {
                return;
            }
        }
        lock_shared_slow();
    }

    void unlock_shared() noexcept {
        const uint32_t prev = state_.fetch_sub(1u, std::memory_order_release);
        if ((prev & kReaderMask) == 1u && (prev & kWaiters) != 0u) [[unlikely]] {
            state_.fetch_and(~kWaiters, std::memory_order_release);
            futex_wake_all_value(state_);
        }
    }

    void lock_exclusive() noexcept {
        uint32_t expected = 0u;
        if (state_.compare_exchange_strong(expected, kWriterActive, std::memory_order_acquire,
                                           std::memory_order_relaxed)) [[likely]] {
            return;
        }
        lock_exclusive_slow();
    }

    void unlock_exclusive() noexcept {
        uint32_t expected = kWriterActive;
        if (state_.compare_exchange_strong(expected, 0u, std::memory_order_release,
                                           std::memory_order_relaxed)) [[likely]] {
            return;
        }
        if ((state_.fetch_and(~(kWriterActive | kWaiters), std::memory_order_release) & kWaiters) != 0u) {
            futex_wake_all_value(state_);
        }
    }

private:
    static constexpr uint32_t kWriterActive = 1u << 31;
    static constexpr uint32_t kWaiters = 1u << 30;
    static constexpr uint32_t kWriterWaitUnit = 1u << 16;
    static constexpr uint32_t kWriterWaitMask = 0x3FFF'0000u;
    static constexpr uint32_t kWriterMask = kWriterActive | kWriterWaitMask;
    static constexpr uint32_t kReaderMask = 0x0000'FFFFu;
    static constexpr uint32_t kSpinIters = 32u;

    static void cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_pause();
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
        __yield();
#else
        __asm__ __volatile__("yield");
#endif
#endif
    }

    void lock_shared_slow() noexcept {
        for (uint32_t spin = 0; spin < kSpinIters; ++spin) {
            uint32_t s = state_.load(std::memory_order_relaxed);
            if ((s & kWriterMask) == 0u && (s & kReaderMask) < kReaderMask) {
                if (state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
                    return;
                }
            }
            cpu_pause();
        }
        for (;;) {
            uint32_t s = state_.load(std::memory_order_acquire);
            if ((s & kWriterMask) == 0u && (s & kReaderMask) < kReaderMask) {
                if (state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
                    return;
                }
                continue;
            }
            if ((s & kWaiters) == 0u) {
                if (!state_.compare_exchange_weak(s, s | kWaiters, std::memory_order_relaxed,
                                                  std::memory_order_relaxed)) {
                    continue;
                }
                s |= kWaiters;
            }
            futex_wait_value(state_, s);
        }
    }

    void lock_exclusive_slow() noexcept {
        for (uint32_t spin = 0; spin < kSpinIters; ++spin) {
            uint32_t s = state_.load(std::memory_order_relaxed);
            if ((s & (kWriterActive | kReaderMask)) == 0u) {
                if (state_.compare_exchange_weak(s, s | kWriterActive, std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
                    return;
                }
            }
            cpu_pause();
        }
        state_.fetch_add(kWriterWaitUnit, std::memory_order_relaxed);
        for (;;) {
            uint32_t s = state_.load(std::memory_order_acquire);
            if ((s & (kWriterActive | kReaderMask)) == 0u) {
                const uint32_t desired = (s - kWriterWaitUnit) | kWriterActive;
                if (state_.compare_exchange_weak(s, desired, std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
                    return;
                }
                continue;
            }
            if ((s & kWaiters) == 0u) {
                if (!state_.compare_exchange_weak(s, s | kWaiters, std::memory_order_relaxed,
                                                  std::memory_order_relaxed)) {
                    continue;
                }
                s |= kWaiters;
            }
            futex_wait_value(state_, s);
        }
    }

    alignas(64) std::atomic<uint32_t> state_{0};
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

class SharedRwGuard {
public:
    explicit SharedRwGuard(AtomicRwLock& lock) noexcept : lock_(&lock) { lock_->lock_shared(); }
    ~SharedRwGuard() {
        if (lock_ != nullptr) {
            lock_->unlock_shared();
        }
    }
    void unlock() noexcept {
        if (lock_ != nullptr) {
            lock_->unlock_shared();
            lock_ = nullptr;
        }
    }
    SharedRwGuard(const SharedRwGuard&) = delete;
    SharedRwGuard& operator=(const SharedRwGuard&) = delete;

private:
    AtomicRwLock* lock_;
};

class UniqueRwGuard {
public:
    explicit UniqueRwGuard(AtomicRwLock& lock) noexcept : lock_(&lock) { lock_->lock_exclusive(); }
    ~UniqueRwGuard() {
        if (lock_ != nullptr) {
            lock_->unlock_exclusive();
        }
    }
    void unlock() noexcept {
        if (lock_ != nullptr) {
            lock_->unlock_exclusive();
            lock_ = nullptr;
        }
    }
    UniqueRwGuard(const UniqueRwGuard&) = delete;
    UniqueRwGuard& operator=(const UniqueRwGuard&) = delete;

private:
    AtomicRwLock* lock_;
};

// Handle-table tags for insert_opaque_object.
inline constexpr uint32_t kTagFind = 0x444E4946u;      // 'FIND'
inline constexpr uint32_t kTagRegKey = 0x5947454Bu;    // 'KEGY' (registry key)

// Lenient UTF-8 -> UTF-16 (ill-formed sequences become U+FFFD). Used for file names.
std::u16string utf8_to_utf16(std::string_view utf8);

// A path resolved against the virtual roots of os/win32_kernel.cpp.
struct ResolvedPath {
    std::string key;            // normalized: "/userdata/..." or a relative game-data path
    bool is_userdata = false;   // lives in the writable /userdata overlay
    bool is_root = false;       // the (empty) game-data root, e.g. "G:\\"
};

// ERROR_SUCCESS, or ERROR_INVALID_PARAMETER (null) / ERROR_PATH_NOT_FOUND (empty).
uint32_t resolve_path(const char16_t* path, ResolvedPath* out);
uint32_t resolve_path_utf8(std::string_view path, ResolvedPath* out);

// Probes a read-only game-data file through the bounded HTTPFS stat cache (with direct fallback).
// Returns ERROR_SUCCESS (writing *size when non-null) or a Win32 error code.
uint32_t probe_game_file(std::string_view key, uint64_t* size);

// Simple case folding for name comparison: ASCII, Latin-1, basic Greek and Cyrillic.
inline char16_t fold_char(char16_t c) {
    if (c >= u'A' && c <= u'Z') {
        return static_cast<char16_t>(c + 0x20);
    }
    if (c < 0x80) {
        return c;
    }
    if ((c >= 0xC0 && c <= 0xDE && c != 0xD7) || (c >= 0x391 && c <= 0x3A9) ||
        (c >= 0x410 && c <= 0x42F)) {
        return static_cast<char16_t>(c + 0x20);
    }
    if (c >= 0x400 && c <= 0x40F) {
        return static_cast<char16_t>(c + 0x50);
    }
    return c;
}

// Current time as FILETIME ticks.
uint64_t now_ticks();

// FILETIME ticks <-> SYSTEMTIME (UTC). The first fails for ticks beyond the SYSTEMTIME range, the
// second for out-of-range fields (year 1601..30827, valid month/day/time, milliseconds < 1000).
bool ticks_to_system_time(uint64_t ticks, Pg6SystemTime* out);
bool system_time_to_ticks(const Pg6SystemTime& st, uint64_t* out);

// Fills `size` bytes from the platform CSPRNG (std::random_device). False if unavailable.
bool secure_random(void* dst, size_t size);

// Adaptive cooperative yield for Sleep(0) / SwitchToThread() spin loops.
// Under Emscripten Wasm64, std::this_thread::yield() / sched_yield() is a no-op, so tight
// busy-spin loops starve Chrome's pthread pool, audio pacer, and GPU workers. Detects sustained
// tight yield bursts on the calling thread and returns a bounded sub-millisecond pause (in us)
// so Wasm64 can briefly park via Atomics.wait while single/periodic yields stay zero-overhead.
uint32_t compute_spin_yield_pause_us(uint32_t& streak,
                                     int64_t& window_start_ns,
                                     int64_t now_ns) noexcept;
void cooperative_yield_for_spin() noexcept;

}  // namespace playgta6::os::win32::compat_detail
