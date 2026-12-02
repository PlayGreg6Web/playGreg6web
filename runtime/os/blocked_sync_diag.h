#pragma once

// Lightweight, zero-allocation census of active non-WaitFor* Win32 synchronization waits
// (CriticalSection, SRWLock, ConditionVariable, InitOnce) for live diagnostics.
//
// Zero overhead on uncontended fast paths: callers construct ScopedBlockedSync ONLY on the
// contended/blocking slow path right before parking. Up to 64 concurrent waits are tracked in
// a cache-line-padded, lock-free seqlock table (zero heap allocations, trivially destructible,
// safe to read concurrently from any diagnostic thread without deadlocking).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>

#include "os/thread_wait_stats.h"

namespace playgta6::os::win32 {

// win32_sync.cpp (set_wait_diag_hooks): the waiter's guest caller and its symbol.
uint64_t guest_wait_caller();
std::string guest_wait_symbol(uint64_t va);

namespace detail {

inline constexpr size_t kBlockedSyncMaxSlots = 64;
inline constexpr size_t kBlockedSyncInvalidSlot = kBlockedSyncMaxSlots;

inline int64_t blocked_sync_steady_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // structure was padded due to alignment specifier
#endif
struct alignas(64) BlockedSyncSlot {
    std::atomic<uint32_t> claimed{0};
    std::atomic<uint32_t> active{0};
    std::atomic<uint64_t> seq{0};
    std::atomic<uint32_t> tid{0};
    std::atomic<const char*> kind{nullptr};
    std::atomic<uint64_t> key{0};
    std::atomic<int64_t> since_ns{0};
    std::atomic<uint64_t> caller{0};  // guest return address of the blocking import (0: none)
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

struct BlockedSyncTable {
    std::array<BlockedSyncSlot, kBlockedSyncMaxSlots> slots{};
};

static_assert(std::is_trivially_destructible_v<BlockedSyncTable>,
              "BlockedSyncTable must be trivially destructible for process-exit safety");

inline BlockedSyncTable& blocked_sync_table() noexcept {
    static BlockedSyncTable table;
    return table;
}

}  // namespace detail

// Zero-allocation RAII guard registering the calling thread in the fixed-slot blocked-sync
// census while parked on a contended non-WaitFor* wait. `kind` must be a static string literal
// ("cs", "srw_excl", "srw_shared", "cv_cs", "cv_srw", "init_once").
class ScopedBlockedSync {
public:
    ScopedBlockedSync(uint32_t tid, const char* kind, uint64_t key) noexcept
        : caller_(kind != nullptr ? guest_wait_caller() : 0), wait_(kind, key, caller_) {
        if (kind == nullptr) {
            return;
        }
        const uint64_t caller = caller_;
        auto& slots = detail::blocked_sync_table().slots;
        const size_t start = static_cast<size_t>((tid >> 2) & (detail::kBlockedSyncMaxSlots - 1));
        for (size_t i = 0; i < detail::kBlockedSyncMaxSlots; ++i) {
            const size_t idx = (start + i) & (detail::kBlockedSyncMaxSlots - 1);
            uint32_t expected = 0;
            if (slots[idx].claimed.compare_exchange_strong(
                    expected, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
                auto& slot = slots[idx];
                const uint64_t s = slot.seq.load(std::memory_order_relaxed);
                slot.seq.store(s + 1, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_release);
                slot.tid.store(tid, std::memory_order_relaxed);
                slot.kind.store(kind, std::memory_order_relaxed);
                slot.key.store(key, std::memory_order_relaxed);
                slot.since_ns.store(detail::blocked_sync_steady_ns(), std::memory_order_relaxed);
                slot.caller.store(caller, std::memory_order_relaxed);
                slot.active.store(1, std::memory_order_relaxed);
                slot.seq.store(s + 2, std::memory_order_release);
                slot_index_ = idx;
                return;
            }
        }
    }

    ~ScopedBlockedSync() noexcept {
        if (slot_index_ >= detail::kBlockedSyncMaxSlots) {
            return;
        }
        auto& slot = detail::blocked_sync_table().slots[slot_index_];
        const uint64_t s = slot.seq.load(std::memory_order_relaxed);
        slot.seq.store(s + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        slot.active.store(0, std::memory_order_relaxed);
        slot.seq.store(s + 2, std::memory_order_release);
        slot.claimed.store(0, std::memory_order_release);
    }

    ScopedBlockedSync(const ScopedBlockedSync&) = delete;
    ScopedBlockedSync& operator=(const ScopedBlockedSync&) = delete;

private:
    const uint64_t caller_;
    ScopedThreadWait wait_;  // thread inventory: what this thread is parked on and for how long
    size_t slot_index_ = detail::kBlockedSyncInvalidSlot;
};

// Sanitized JSON array of active non-WaitFor* sync waits blocked for at least `min_blocked_ms`:
// [{"tid":12,"kind":"cs","key":"0x...","blocked_ms":15.2,"caller":"0x...","caller_fn":"sub_..+0x.."}, ...]
inline std::string blocked_sync_json(uint32_t min_blocked_ms = 0) {
    struct SnapshotEntry {
        uint32_t tid = 0;
        const char* kind = nullptr;
        uint64_t key = 0;
        int64_t since_ns = 0;
        uint64_t caller = 0;
    };

    std::array<SnapshotEntry, detail::kBlockedSyncMaxSlots> entries{};
    size_t count = 0;
    const auto& slots = detail::blocked_sync_table().slots;
    for (size_t i = 0; i < detail::kBlockedSyncMaxSlots; ++i) {
        const auto& slot = slots[i];
        if (slot.active.load(std::memory_order_acquire) == 0) {
            continue;
        }
        for (int attempt = 0; attempt < 8; ++attempt) {
            const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
            if ((s1 & 1u) != 0) {
                continue;
            }
            if (slot.active.load(std::memory_order_relaxed) == 0) {
                break;
            }
            SnapshotEntry e;
            e.tid = slot.tid.load(std::memory_order_relaxed);
            e.kind = slot.kind.load(std::memory_order_relaxed);
            e.key = slot.key.load(std::memory_order_relaxed);
            e.since_ns = slot.since_ns.load(std::memory_order_relaxed);
            e.caller = slot.caller.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = slot.seq.load(std::memory_order_relaxed);
            if (s1 == s2 && e.kind != nullptr) {
                entries[count++] = e;
                break;
            }
        }
    }

    std::sort(entries.begin(), entries.begin() + static_cast<std::ptrdiff_t>(count),
              [](const SnapshotEntry& a, const SnapshotEntry& b) {
                  if (a.tid != b.tid) {
                      return a.tid < b.tid;
                  }
                  return a.key < b.key;
              });

    const int64_t now_ns = detail::blocked_sync_steady_ns();
    const double min_ms = static_cast<double>(min_blocked_ms);
    std::string out = "[";
    bool first = true;
    char buf[192];
    for (size_t i = 0; i < count; ++i) {
        const SnapshotEntry& e = entries[i];
        const int64_t delta_ns = now_ns > e.since_ns ? (now_ns - e.since_ns) : 0;
        const double blocked_ms = static_cast<double>(delta_ns) / 1e6;
        if (blocked_ms < min_ms) {
            continue;
        }
        std::snprintf(buf, sizeof(buf),
                      "%s{\"tid\":%u,\"kind\":\"%s\",\"key\":\"0x%" PRIx64
                      "\",\"blocked_ms\":%.1f,\"caller\":\"0x%" PRIx64 "\"",
                      first ? "" : ",", e.tid, e.kind, e.key, blocked_ms, e.caller);
        out += buf;
        // Symbols are "sub_<hex>+0x<hex>" (no characters that need escaping).
        const std::string fn = guest_wait_symbol(e.caller);
        if (!fn.empty()) {
            out += ",\"caller_fn\":\"" + fn + "\"";
        }
        out += "}";
        first = false;
    }
    out += "]";
    return out;
}

}  // namespace playgta6::os::win32
