#pragma once

// Per-thread wait bookkeeping for the boot report's thread inventory (`threads[]`): what the thread is
// parked on right now and its longest single park. Only the slow (parking) paths touch it, two clock
// reads and a few relaxed stores per park; the owning win32 ThreadInfo (os/win32_sync.cpp) holds the
// ThreadWaitStats and binds it to the thread, a thread without one is skipped.

#include <atomic>
#include <chrono>
#include <cstdint>

#include "os/thread_state_table.h"

namespace playgta6::os::win32 {

struct ThreadWaitStats {
    std::atomic<const char*> kind{nullptr};  // static string of the wait being parked in (null: not parked)
    std::atomic<int64_t> since_ns{0};        // steady clock, when that park began
    std::atomic<uint64_t> longest_ns{0};     // longest completed park
    std::atomic<const char*> longest_kind{nullptr};
};

inline thread_local ThreadWaitStats* t_wait_stats = nullptr;

inline int64_t thread_wait_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// `kind` must be a static string ("event", "semaphore", "mutex", "thread", "cs", "srw_excl", "srw_shared",
// "cv_cs", "cv_srw", "init_once", "addr", "sleep", "pool_work"). `object` / `caller` (the waited key or
// handle, the guest return address) only feed the stall poller's thread table (os/thread_state_table.h).
class ScopedThreadWait {
public:
    explicit ScopedThreadWait(const char* kind, uint64_t object = 0, uint64_t caller = 0) noexcept
        : state_(thread_state::State::Wait, kind, object, caller), stats_(t_wait_stats) {
        if (stats_ == nullptr || kind == nullptr) {
            stats_ = nullptr;
            return;
        }
        stats_->since_ns.store(thread_wait_now_ns(), std::memory_order_relaxed);
        stats_->kind.store(kind, std::memory_order_release);
    }

    ~ScopedThreadWait() noexcept {
        if (stats_ == nullptr) {
            return;
        }
        const char* kind = stats_->kind.load(std::memory_order_relaxed);
        const int64_t span = thread_wait_now_ns() - stats_->since_ns.load(std::memory_order_relaxed);
        const uint64_t ns = span > 0 ? static_cast<uint64_t>(span) : 0;
        if (ns > stats_->longest_ns.load(std::memory_order_relaxed)) {  // only the owning thread writes
            stats_->longest_kind.store(kind, std::memory_order_relaxed);
            stats_->longest_ns.store(ns, std::memory_order_relaxed);
        }
        stats_->kind.store(nullptr, std::memory_order_release);
    }

    ScopedThreadWait(const ScopedThreadWait&) = delete;
    ScopedThreadWait& operator=(const ScopedThreadWait&) = delete;

private:
    const thread_state::Scope state_;
    ThreadWaitStats* stats_;
};

}  // namespace playgta6::os::win32
