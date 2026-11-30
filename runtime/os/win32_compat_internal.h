#pragma once

// Private helpers shared by the win32_compat_*.cpp files (task O15). Not part of the runtime API.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>

#include "os/win32_compat.h"
#include "os/win32_kernel.h"

namespace playgta6::os::win32::compat_detail {

// Starvation-free atomic reader-writer lock (zero std::mutex overhead on uncontended reads,
// avoiding Emscripten libc++ std::shared_mutex reader serialization across 52+ pthreads).
class AtomicRwLock {
public:
    void lock_shared() noexcept {
        const uint32_t prev = state_.fetch_add(1u, std::memory_order_acquire);
        if ((prev & kWriterMask) == 0u) [[likely]] {
            return;
        }
        state_.fetch_sub(1u, std::memory_order_relaxed);
        lock_shared_slow();
    }

    void unlock_shared() noexcept { state_.fetch_sub(1u, std::memory_order_release); }

    void lock_exclusive() noexcept {
        uint32_t s = state_.fetch_add(kWriterWaitUnit, std::memory_order_relaxed) + kWriterWaitUnit;
        uint32_t spins = 0;
        for (;;) {
            if ((s & (kWriterActive | kReaderMask)) == 0u) {
                const uint32_t desired = (s - kWriterWaitUnit) | kWriterActive;
                if (state_.compare_exchange_weak(s, desired, std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
                    return;
                }
                continue;
            }
            backoff(spins);
            s = state_.load(std::memory_order_relaxed);
        }
    }

    void unlock_exclusive() noexcept { state_.fetch_sub(kWriterActive, std::memory_order_release); }

private:
    static constexpr uint32_t kWriterActive = 1u << 31;
    static constexpr uint32_t kWriterWaitUnit = 1u << 16;
    static constexpr uint32_t kWriterWaitMask = 0x7FFF'0000u;
    static constexpr uint32_t kWriterMask = kWriterActive | kWriterWaitMask;
    static constexpr uint32_t kReaderMask = 0x0000'FFFFu;

    static void backoff(uint32_t& spins) noexcept {
        if (spins < 64u) {
            ++spins;
        } else {
            std::this_thread::yield();
        }
    }

    void lock_shared_slow() noexcept {
        uint32_t spins = 0;
        uint32_t s = state_.load(std::memory_order_relaxed);
        for (;;) {
            if ((s & kWriterMask) == 0u) {
                if (state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
                    return;
                }
                continue;
            }
            backoff(spins);
            s = state_.load(std::memory_order_relaxed);
        }
    }

    alignas(64) std::atomic<uint32_t> state_{0};
};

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

}  // namespace playgta6::os::win32::compat_detail
